use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use arrow_flight::CancelStatus;
use arrow_flight::error::FlightError;
use datafusion::common::{DataFusionError, Result};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use quail::Session;
use tokio::sync::Semaphore;
use tonic::Status;

use crate::queue::Queue;
use crate::statement::Statement;

pub(crate) type Rows = BoxStream<'static, Result<RecordBatch, FlightError>>;

const MAX_HELD: usize = 1024;
const SUBMISSION_WAIT: Duration = Duration::from_secs(1);

static PLANNERS: LazyLock<Arc<Semaphore>> = LazyLock::new(|| {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    Arc::new(Semaphore::new((cores / 2).max(1)))
});

pub(crate) async fn planned<T: Send + 'static>(
    session: &Arc<Session>,
    plan: impl FnOnce(&Session) -> Result<T> + Send + 'static,
) -> Result<T, Status> {
    let planner = Arc::clone(&PLANNERS).acquire_owned().await;
    let session = Arc::clone(session);
    tokio::task::spawn_blocking(move || {
        let _planner = planner;
        plan(&session)
    })
    .await
    .map_err(|error| Status::internal(error.to_string()))?
    .map_err(crate::query_status)
}

#[derive(Clone, Copy)]
enum Stop {
    Cancelled,
    Shutdown,
}

enum Stage {
    Waiting,
    Running,
    Stopped(Stop),
    Ended,
}

enum Ticket {
    Unread(Statement),
    Ran,
    Cancelled,
}

struct Held<T>(VecDeque<(u128, T)>);

impl<T> Default for Held<T> {
    fn default() -> Self {
        Self(VecDeque::new())
    }
}

fn key(handle: &[u8]) -> Option<u128> {
    Some(u128::from_be_bytes(handle.try_into().ok()?))
}

impl<T> Held<T> {
    fn hold(&mut self, value: T) -> Vec<u8> {
        let mut handle = [0; 16];
        getrandom::fill(&mut handle).expect("random bytes of the system");
        self.0.push_back((u128::from_be_bytes(handle), value));
        if self.0.len() > MAX_HELD {
            self.0.pop_front();
        }
        handle.to_vec()
    }

    fn get_mut(&mut self, handle: &[u8]) -> Option<&mut T> {
        let key = key(handle)?;
        let held = self.0.iter_mut().find(|(held, _)| *held == key);
        held.map(|(_, value)| value)
    }

    fn take(&mut self, handle: &[u8]) -> Option<T> {
        let key = key(handle)?;
        let position = self.0.iter().position(|(held, _)| *held == key)?;
        self.0.remove(position).map(|(_, value)| value)
    }
}

#[derive(Default)]
struct State {
    statements: Held<Statement>,
    tickets: Held<Ticket>,
    reads: HashMap<u128, Arc<Mutex<Stage>>>,
    running: Option<Arc<Mutex<Stage>>>,
    shutdown: bool,
}

fn locked<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

fn stop(session: &Session, stage: &Mutex<Stage>, stop: Stop) -> bool {
    let mut stage = locked(stage);
    let running = matches!(*stage, Stage::Running);
    if running {
        session.interrupt();
    }
    if running || matches!(*stage, Stage::Waiting) {
        *stage = Stage::Stopped(stop);
    }
    running
}

fn stopped() -> Status {
    Status::cancelled("the query was stopped")
}

fn shutting_down() -> Status {
    Status::unavailable("the query was stopped: the server is shutting down")
}

fn empty() -> (SchemaRef, Rows) {
    (Arc::new(Schema::empty()), futures::stream::empty().boxed())
}

struct Reading {
    session: Arc<Session>,
    stage: Arc<Mutex<Stage>>,
}

impl Drop for Reading {
    fn drop(&mut self) {
        stop(&self.session, &self.stage, Stop::Cancelled);
    }
}

struct Read {
    state: Arc<Mutex<State>>,
    ticket: u128,
}

impl Drop for Read {
    fn drop(&mut self) {
        locked(&self.state).reads.remove(&self.ticket);
    }
}

struct Turn {
    session: Arc<Session>,
    state: Arc<Mutex<State>>,
    stage: Arc<Mutex<Stage>>,
    _turn: crate::queue::Turn,
    _read: Option<Read>,
}

impl Turn {
    fn status(&self, error: DataFusionError) -> Status {
        match *locked(&self.stage) {
            Stage::Stopped(Stop::Cancelled) => stopped(),
            Stage::Stopped(Stop::Shutdown) => shutting_down(),
            _ => crate::query_status(error),
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        {
            let mut stage = locked(&self.stage);
            if matches!(*stage, Stage::Stopped(_)) {
                self.session.resume();
            }
            *stage = Stage::Ended;
        }
        let mut state = locked(&self.state);
        let ours = |stage: &Arc<Mutex<Stage>>| Arc::ptr_eq(stage, &self.stage);
        if state.running.as_ref().is_some_and(ours) {
            state.running = None;
        }
    }
}

fn produced(
    idle: Duration,
    queue: Arc<Queue>,
    produce: impl FnOnce(&mut dyn FnMut(Result<RecordBatch, FlightError>) -> bool) + Send + 'static,
) -> Rows {
    let (mut sender, received) = futures::channel::mpsc::channel(2);
    let runtime = tokio::runtime::Handle::current();
    let unread = Arc::new(AtomicBool::new(false));
    let waited = Arc::clone(&unread);
    tokio::task::spawn_blocking(move || {
        produce(&mut |batch| {
            let sent = runtime.block_on(async {
                let sent = tokio::time::timeout(idle, futures::SinkExt::send(&mut sender, batch));
                tokio::select! {
                    sent = sent => Some(sent),
                    () = queue.closed() => None,
                }
            });
            waited.store(matches!(sent, Some(Err(_))), Ordering::SeqCst);
            matches!(sent, Some(Ok(Ok(()))))
        });
    });
    let stopped = futures::stream::once(async move {
        let stopped = Status::deadline_exceeded("the query was stopped: no client read its rows");
        (unread.load(Ordering::SeqCst)).then(|| Err(FlightError::Tonic(Box::new(stopped))))
    });
    received
        .chain(stopped.filter_map(std::future::ready))
        .boxed()
}

pub(crate) struct Runs {
    session: Arc<Session>,
    queue: Arc<Queue>,
    state: Arc<Mutex<State>>,
    idle: Duration,
}

impl Runs {
    pub(crate) fn new(session: Arc<Session>, queue: Arc<Queue>, idle: Duration) -> Self {
        Self {
            session,
            queue,
            state: Arc::default(),
            idle,
        }
    }

    pub(crate) fn prepare(&self, statement: Statement) -> Vec<u8> {
        locked(&self.state).statements.hold(statement)
    }

    pub(crate) fn prepared(&self, handle: &[u8]) -> Result<Statement, Status> {
        let mut state = locked(&self.state);
        let held = state.statements.get_mut(handle).map(|held| held.clone());
        held.ok_or_else(|| Status::not_found("the handle names no prepared statement"))
    }

    pub(crate) fn bind(
        &self,
        handle: &[u8],
        parameters: Option<(SchemaRef, Vec<RecordBatch>)>,
    ) -> Result<(), Status> {
        let mut state = locked(&self.state);
        let held = state.statements.get_mut(handle);
        let held =
            held.ok_or_else(|| Status::not_found("the handle names no prepared statement"))?;
        *held = held.clone().bound(parameters);
        Ok(())
    }

    pub(crate) fn close(&self, handle: &[u8]) {
        locked(&self.state).statements.take(handle);
    }

    async fn turn(
        &self,
        read: Option<(Read, Arc<Mutex<Stage>>)>,
    ) -> Result<(Turn, Reading), Status> {
        let (read, stage) = match read {
            Some((read, stage)) => (Some(read), stage),
            None => (None, Arc::new(Mutex::new(Stage::Waiting))),
        };
        let reading = Reading {
            session: Arc::clone(&self.session),
            stage: Arc::clone(&stage),
        };
        let turn = self.queue.turn().await.ok_or_else(shutting_down)?;
        let mut state = locked(&self.state);
        if state.shutdown {
            return Err(shutting_down());
        }
        match &mut *locked(&stage) {
            waiting @ Stage::Waiting => *waiting = Stage::Running,
            _ => return Err(stopped()),
        }
        state.running = Some(Arc::clone(&stage));
        let turn = Turn {
            session: Arc::clone(&self.session),
            state: Arc::clone(&self.state),
            stage,
            _turn: turn,
            _read: read,
        };
        Ok((turn, reading))
    }

    pub(crate) async fn alone<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Session) -> Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let (turn, _reading) = self.turn(None).await?;
        let session = Arc::clone(&self.session);
        tokio::task::spawn_blocking(move || {
            let turn = turn;
            work(&session).map_err(|error| turn.status(error))
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
    }

    pub(crate) async fn open(&self, statement: Statement) -> Result<(SchemaRef, Vec<u8>), Status> {
        let (statement, schema) =
            planned(&self.session, move |session| statement.planned(session)).await?;
        let ticket = match schema {
            Some(_) => Ticket::Unread(statement),
            None => {
                self.alone(move |session| statement.count(session)).await?;
                Ticket::Ran
            }
        };
        let handle = locked(&self.state).tickets.hold(ticket);
        Ok((schema.unwrap_or_else(|| empty().0), handle))
    }

    pub(crate) async fn read(&self, handle: &[u8]) -> Result<(SchemaRef, Rows), Status> {
        let (statement, read) = {
            let mut state = locked(&self.state);
            let statement = match state.tickets.take(handle) {
                None => {
                    return Err(Status::not_found(
                        "the ticket names no statement the server holds; a ticket reads once",
                    ));
                }
                Some(Ticket::Cancelled) => return Err(stopped()),
                Some(Ticket::Ran) => return Ok(empty()),
                Some(Ticket::Unread(statement)) => statement,
            };
            let ticket = key(handle).expect("the key of a held ticket");
            let stage = Arc::new(Mutex::new(Stage::Waiting));
            state.reads.insert(ticket, Arc::clone(&stage));
            let state = Arc::clone(&self.state);
            (statement, (Read { state, ticket }, stage))
        };
        let running = self.turn(Some(read)).await?;
        self.streamed(statement, running).await
    }

    pub(crate) async fn stream(&self, statement: Statement) -> Result<(SchemaRef, Rows), Status> {
        let running = self.turn(None).await?;
        self.streamed(statement, running).await
    }

    async fn streamed(
        &self,
        statement: Statement,
        (turn, reading): (Turn, Reading),
    ) -> Result<(SchemaRef, Rows), Status> {
        let session = Arc::clone(&self.session);
        let (started, schema) = tokio::sync::oneshot::channel();
        let batches = produced(self.idle, Arc::clone(&self.queue), move |send| {
            let turn = turn;
            let rows = match statement.rows(Arc::clone(&session)) {
                Ok((schema, rows)) => {
                    let _ = started.send(Ok(schema));
                    rows
                }
                Err(error) => {
                    let _ = started.send(Err(turn.status(error)));
                    return;
                }
            };
            let (mut read, mut failed) = (true, None);
            for batch in rows {
                match batch {
                    Ok(batch) => {
                        if read && !send(Ok(batch)) {
                            read = false;
                            stop(&session, &turn.stage, Stop::Cancelled);
                        }
                    }
                    Err(error) => {
                        failed = Some(FlightError::Tonic(Box::new(turn.status(error))));
                        break;
                    }
                }
            }
            drop(turn);
            if let Some(error) = failed.filter(|_| read) {
                send(Err(error));
            }
        });
        let schema = schema
            .await
            .map_err(|_| Status::internal("the query ended before its schema"))??;
        let batches = batches.map(move |batch| {
            let _reading = &reading;
            batch
        });
        Ok((schema, batches.boxed()))
    }

    pub(crate) async fn submission(&self, id: String) -> Result<(SchemaRef, Rows), Status> {
        if self.queue.status(&id).is_none() {
            return Err(Status::not_found(format!("no submission {id}")));
        }
        let num_rows = |batches: &[RecordBatch]| batches.iter().map(RecordBatch::num_rows).sum();
        let sent = |batches: Vec<RecordBatch>| futures::stream::iter(batches.into_iter().map(Ok));
        let mut changed = self.queue.changes();
        let mut patience = None;
        let (schema, first, done) = loop {
            let now = tokio::time::Instant::now();
            match self.queue.rows_past(&id, 0).map_err(Status::aborted)? {
                (Some(schema), batches, done)
                    if done || !batches.is_empty() || patience.is_some_and(|end| now >= end) =>
                {
                    break (schema, batches, done);
                }
                (Some(_), _, _) => {
                    let end = *patience.get_or_insert(now + SUBMISSION_WAIT);
                    let _ = tokio::time::timeout_at(end, changed.changed()).await;
                }
                _ => tokio::select! {
                    changed = changed.changed() => changed.map_err(|_| shutting_down())?,
                    () = self.queue.closed() => return Err(shutting_down()),
                },
            }
        };
        let read = (Arc::clone(&self.queue), changed, id, num_rows(&first), done);
        let rest = futures::stream::try_unfold(read, move |read| async move {
            let (queue, mut changed, id, after, mut done) = read;
            while !done {
                let (_, batches, ended) = (queue.rows_past(&id, after))
                    .map_err(|error| FlightError::Tonic(Box::new(Status::aborted(error))))?;
                done = ended;
                if !batches.is_empty() || done {
                    let after = after + num_rows(&batches);
                    let read = (queue, changed, id, after, done);
                    return Ok::<_, FlightError>(Some((sent(batches), read)));
                }
                if changed.changed().await.is_err() {
                    break;
                }
            }
            Ok(None)
        });
        Ok((schema, sent(first).chain(rest.try_flatten()).boxed()))
    }

    pub(crate) fn cancel(&self, handle: &[u8]) -> Result<CancelStatus, Status> {
        let mut state = locked(&self.state);
        if let Some(ticket) = state.tickets.get_mut(handle) {
            return Ok(match ticket {
                Ticket::Ran => CancelStatus::NotCancellable,
                Ticket::Unread(_) | Ticket::Cancelled => {
                    *ticket = Ticket::Cancelled;
                    CancelStatus::Cancelled
                }
            });
        }
        match key(handle).and_then(|ticket| state.reads.get(&ticket)) {
            Some(stage) if stop(&self.session, stage, Stop::Cancelled) => {
                Ok(CancelStatus::Cancelling)
            }
            Some(_) => Ok(CancelStatus::Cancelled),
            None => Err(Status::not_found(
                "the ticket names no statement the server holds",
            )),
        }
    }

    pub(crate) fn until_shutdown(&self, rows: Rows) -> Rows {
        let queue = Arc::clone(&self.queue);
        let closed = Box::pin(async move { queue.closed().await });
        let rows = futures::stream::unfold(Some((rows, closed)), |reading| async move {
            let (mut rows, mut closed) = reading?;
            tokio::select! {
                batch = rows.next() => batch.map(|batch| (batch, Some((rows, closed)))),
                () = &mut closed => {
                    Some((Err(FlightError::Tonic(Box::new(shutting_down()))), None))
                }
            }
        });
        rows.boxed()
    }

    pub(crate) async fn ended(&self, wait: Duration) {
        let end = tokio::time::Instant::now() + wait;
        while locked(&self.state).running.is_some() && tokio::time::Instant::now() < end {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    pub(crate) fn stop(&self) {
        let mut state = locked(&self.state);
        state.shutdown = true;
        if let Some(stage) = &state.running {
            stop(&self.session, stage, Stop::Shutdown);
        }
    }
}
