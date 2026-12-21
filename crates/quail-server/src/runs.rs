use std::collections::BTreeMap;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use arrow_flight::CancelStatus;
use arrow_flight::error::FlightError;
use datafusion::common::{DataFusionError, Result};
use futures::StreamExt;
use futures::stream::BoxStream;
use quail::Session;
use tonic::Status;

use crate::queue::Queue;
use crate::statement::Statement;

pub(crate) type Rows = BoxStream<'static, Result<RecordBatch, FlightError>>;

const MAX_HELD: usize = 1024;
const SUBMISSION_WAIT: Duration = Duration::from_secs(1);

#[derive(Clone, Copy)]
enum Stop {
    Cancelled,
    Shutdown,
}

enum Stage {
    Running,
    Stopped(Stop),
    Ended,
}

enum Held {
    Waiting(Statement),
    Ran,
    Cancelled,
}

#[derive(Default)]
struct State {
    num_held: u64,
    statements: BTreeMap<u64, Statement>,
    results: BTreeMap<u64, Held>,
    running: Option<(Option<u64>, Arc<Mutex<Stage>>)>,
}

fn locked<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

fn hold<T>(num_held: &mut u64, held: &mut BTreeMap<u64, T>, value: T) -> u64 {
    *num_held += 1;
    held.insert(*num_held, value);
    if held.len() > MAX_HELD {
        held.pop_first();
    }
    *num_held
}

fn stop(session: &Session, stage: &Mutex<Stage>, stop: Stop) -> bool {
    let mut stage = locked(stage);
    let running = matches!(*stage, Stage::Running);
    if running {
        session.interrupt();
        *stage = Stage::Stopped(stop);
    }
    running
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

struct Turn {
    session: Arc<Session>,
    state: Arc<Mutex<State>>,
    stage: Arc<Mutex<Stage>>,
    _turn: tokio::sync::OwnedMutexGuard<()>,
}

impl Turn {
    fn status(&self, error: DataFusionError) -> Status {
        match *locked(&self.stage) {
            Stage::Stopped(Stop::Cancelled) => Status::cancelled("the query was stopped"),
            Stage::Stopped(Stop::Shutdown) => {
                Status::unavailable("the query was stopped: the server is shutting down")
            }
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
        let ours = |(_, stage): &(Option<u64>, Arc<Mutex<Stage>>)| Arc::ptr_eq(stage, &self.stage);
        if state.running.as_ref().is_some_and(ours) {
            state.running = None;
        }
    }
}

fn produced(
    idle: Duration,
    produce: impl FnOnce(&mut dyn FnMut(Result<RecordBatch, FlightError>) -> bool) + Send + 'static,
) -> Rows {
    let (mut sender, received) = futures::channel::mpsc::channel(2);
    let runtime = tokio::runtime::Handle::current();
    let unread = Arc::new(AtomicBool::new(false));
    let waited = Arc::clone(&unread);
    tokio::task::spawn_blocking(move || {
        produce(&mut |batch| {
            let sent = tokio::time::timeout(idle, futures::SinkExt::send(&mut sender, batch));
            let sent = runtime.block_on(sent);
            waited.store(sent.is_err(), Ordering::SeqCst);
            matches!(sent, Ok(Ok(())))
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
    salt: u64,
    idle: Duration,
}

impl Runs {
    pub(crate) fn new(session: Arc<Session>, queue: Arc<Queue>, idle: Duration) -> Self {
        Self {
            session,
            queue,
            state: Arc::default(),
            salt: std::hash::RandomState::new().build_hasher().finish(),
            idle,
        }
    }

    fn handle(&self, id: u64) -> Vec<u8> {
        [self.salt.to_be_bytes(), id.to_be_bytes()].concat()
    }

    fn id(&self, handle: &[u8]) -> Option<u64> {
        let (salt, id) = handle.split_first_chunk::<8>()?;
        let id = <[u8; 8]>::try_from(id).ok()?;
        (*salt == self.salt.to_be_bytes()).then(|| u64::from_be_bytes(id))
    }

    pub(crate) fn prepare(&self, statement: Statement) -> Vec<u8> {
        let mut state = locked(&self.state);
        let State {
            num_held,
            statements,
            ..
        } = &mut *state;
        self.handle(hold(num_held, statements, statement))
    }

    pub(crate) fn prepared(&self, handle: &[u8]) -> Result<Statement, Status> {
        let held = self.id(handle);
        let held = held.and_then(|id| locked(&self.state).statements.get(&id).cloned());
        held.ok_or_else(|| Status::not_found("the handle names no prepared statement"))
    }

    pub(crate) fn bind(
        &self,
        handle: &[u8],
        parameters: Option<(SchemaRef, Vec<RecordBatch>)>,
    ) -> Result<(), Status> {
        let bound = self.prepared(handle)?.bound(parameters);
        let id = self.id(handle).expect("the handle of a prepared statement");
        if let Some(held) = locked(&self.state).statements.get_mut(&id) {
            *held = bound;
        }
        Ok(())
    }

    pub(crate) fn close(&self, handle: &[u8]) {
        if let Some(id) = self.id(handle) {
            locked(&self.state).statements.remove(&id);
        }
    }

    fn running(
        &self,
        state: &mut State,
        id: Option<u64>,
        turn: tokio::sync::OwnedMutexGuard<()>,
    ) -> (Turn, Reading) {
        let stage = Arc::new(Mutex::new(Stage::Running));
        state.running = Some((id, Arc::clone(&stage)));
        let turn = Turn {
            session: Arc::clone(&self.session),
            state: Arc::clone(&self.state),
            stage: Arc::clone(&stage),
            _turn: turn,
        };
        let reading = Reading {
            session: Arc::clone(&self.session),
            stage,
        };
        (turn, reading)
    }

    pub(crate) async fn alone<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Session) -> Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let turn = self.queue.turn().await;
        let (turn, _reading) = self.running(&mut locked(&self.state), None, turn);
        let session = Arc::clone(&self.session);
        tokio::task::spawn_blocking(move || {
            let turn = turn;
            work(&session).map_err(|error| turn.status(error))
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
    }

    pub(crate) async fn open(&self, statement: Statement) -> Result<(SchemaRef, Vec<u8>), Status> {
        let (session, planned) = (Arc::clone(&self.session), statement.clone());
        let schema = tokio::task::spawn_blocking(move || planned.schema(&session))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map_err(crate::query_status)?;
        let held = match schema {
            Some(_) => Held::Waiting(statement),
            None => {
                self.alone(move |session| statement.count(session)).await?;
                Held::Ran
            }
        };
        let mut state = locked(&self.state);
        let State {
            num_held, results, ..
        } = &mut *state;
        let handle = self.handle(hold(num_held, results, held));
        Ok((schema.unwrap_or_else(|| empty().0), handle))
    }

    pub(crate) async fn read(&self, handle: &[u8]) -> Result<(SchemaRef, Rows), Status> {
        let id = self.id(handle);
        let waiting = |state: &State| match id.and_then(|id| state.results.get(&id)) {
            None => Err(Status::not_found(
                "the ticket names no statement the server holds",
            )),
            Some(Held::Cancelled) => Err(Status::cancelled("the query was stopped")),
            Some(Held::Ran) => Ok(None),
            Some(Held::Waiting(statement)) => Ok(Some(statement.clone())),
        };
        if waiting(&locked(&self.state))?.is_none() {
            return Ok(empty());
        }
        let turn = self.queue.turn().await;
        let (statement, running) = {
            let mut state = locked(&self.state);
            let Some(statement) = waiting(&state)? else {
                return Ok(empty());
            };
            (statement, self.running(&mut state, id, turn))
        };
        self.streamed(statement, running).await
    }

    pub(crate) async fn stream(&self, statement: Statement) -> Result<(SchemaRef, Rows), Status> {
        let turn = self.queue.turn().await;
        let running = self.running(&mut locked(&self.state), None, turn);
        self.streamed(statement, running).await
    }

    async fn streamed(
        &self,
        statement: Statement,
        (turn, reading): (Turn, Reading),
    ) -> Result<(SchemaRef, Rows), Status> {
        let session = Arc::clone(&self.session);
        let (started, schema) = tokio::sync::oneshot::channel();
        let batches = produced(self.idle, move |send| {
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
            let mut read = true;
            for batch in rows {
                let failed = batch.is_err();
                let batch = batch.map_err(|error| FlightError::Tonic(Box::new(turn.status(error))));
                if read && !send(batch) {
                    read = false;
                    stop(&session, &turn.stage, Stop::Cancelled);
                }
                if failed {
                    break;
                }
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
        let (queue, asked) = (Arc::clone(&self.queue), id.clone());
        let schema = tokio::task::spawn_blocking(move || {
            loop {
                if let (Some(schema), _, _) = queue.rows_after(&asked, 0, SUBMISSION_WAIT)? {
                    return Ok::<_, String>(schema);
                }
            }
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(Status::aborted)?;
        let queue = Arc::clone(&self.queue);
        let rows = produced(self.idle, move |send| {
            let mut sent = 0;
            loop {
                let (batches, done) = match queue.rows_after(&id, sent, SUBMISSION_WAIT) {
                    Ok((_, batches, done)) => (batches, done),
                    Err(error) => {
                        send(Err(FlightError::ExternalError(error.into())));
                        return;
                    }
                };
                for batch in batches {
                    sent += batch.num_rows();
                    if !send(Ok(batch)) {
                        return;
                    }
                }
                if done {
                    return;
                }
            }
        });
        Ok((schema, rows))
    }

    pub(crate) fn cancel(&self, handle: &[u8]) -> CancelStatus {
        let Some(id) = self.id(handle) else {
            return CancelStatus::NotCancellable;
        };
        let mut state = locked(&self.state);
        if let Some(held @ Held::Waiting(_)) = state.results.get_mut(&id) {
            *held = Held::Cancelled;
        }
        match &state.running {
            Some((running, stage))
                if *running == Some(id) && stop(&self.session, stage, Stop::Cancelled) =>
            {
                CancelStatus::Cancelling
            }
            _ => CancelStatus::Cancelled,
        }
    }

    pub(crate) fn stop(&self) {
        if let Some((_, stage)) = &locked(&self.state).running {
            stop(&self.session, stage, Stop::Shutdown);
        }
    }
}
