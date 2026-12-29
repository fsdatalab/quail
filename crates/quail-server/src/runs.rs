use std::collections::HashMap;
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
    Read(Statement),
    Ran,
    Cancelled,
}

type Key = [u8; 16];

#[derive(Default)]
struct State {
    num_held: u64,
    statements: HashMap<Key, (u64, Statement)>,
    results: HashMap<Key, (u64, Held)>,
    reading: Vec<Key>,
    running: Option<(Option<Key>, Arc<Mutex<Stage>>)>,
}

fn locked<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

fn hold<T>(
    num_held: &mut u64,
    held: &mut HashMap<Key, (u64, T)>,
    value: T,
    in_use: &[Key],
) -> Vec<u8> {
    let mut key = Key::default();
    getrandom::fill(&mut key).expect("random bytes from the operating system");
    *num_held += 1;
    held.insert(key, (*num_held, value));
    if held.len() > MAX_HELD {
        let unused = held.iter().filter(|(key, _)| !in_use.contains(key));
        let oldest = unused.min_by_key(|(_, (number, _))| *number);
        if let Some(oldest) = oldest.map(|(key, _)| *key) {
            held.remove(&oldest);
        }
    }
    key.to_vec()
}

fn unknown_ticket() -> Status {
    Status::not_found("the ticket names no statement the server holds")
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

struct Reader {
    state: Arc<Mutex<State>>,
    key: Key,
}

impl Drop for Reader {
    fn drop(&mut self) {
        let reading = &mut locked(&self.state).reading;
        if let Some(index) = reading.iter().position(|key| *key == self.key) {
            reading.swap_remove(index);
        }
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
        let finished = {
            let mut stage = locked(&self.stage);
            if matches!(*stage, Stage::Stopped(_)) {
                self.session.resume();
            }
            let finished = matches!(*stage, Stage::Running);
            *stage = Stage::Ended;
            finished
        };
        let mut state = locked(&self.state);
        let ours = |(_, stage): &(Option<Key>, Arc<Mutex<Stage>>)| Arc::ptr_eq(stage, &self.stage);
        let Some((key, _)) = state.running.take_if(|running| ours(running)) else {
            return;
        };
        let held = key.and_then(|key| state.results.get_mut(&key));
        if let Some((_, held)) = held
            && let Held::Waiting(statement) = held
            && finished
        {
            *held = Held::Read(statement.clone());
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
        let mut state = locked(&self.state);
        let State {
            num_held,
            statements,
            ..
        } = &mut *state;
        hold(num_held, statements, statement, &[])
    }

    pub(crate) fn prepared(&self, handle: &[u8]) -> Result<Statement, Status> {
        let held = locked(&self.state).statements.get(handle).cloned();
        let held = held.map(|(_, statement)| statement);
        held.ok_or_else(|| Status::not_found("the handle names no prepared statement"))
    }

    pub(crate) fn bind(
        &self,
        handle: &[u8],
        parameters: Option<(SchemaRef, Vec<RecordBatch>)>,
    ) -> Result<(), Status> {
        let bound = self.prepared(handle)?.bound(parameters);
        if let Some((_, held)) = locked(&self.state).statements.get_mut(handle) {
            *held = bound;
        }
        Ok(())
    }

    pub(crate) fn close(&self, handle: &[u8]) {
        locked(&self.state).statements.remove(handle);
    }

    fn running(
        &self,
        state: &mut State,
        id: Option<Key>,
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
        session: Arc<Session>,
        work: impl FnOnce(&Session) -> Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let turn = self.queue.turn().await;
        let (turn, _reading) = self.running(&mut locked(&self.state), None, turn);
        tokio::task::spawn_blocking(move || {
            let turn = turn;
            work(&session).map_err(|error| turn.status(error))
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
    }

    pub(crate) async fn open(&self, statement: Statement) -> Result<(SchemaRef, Vec<u8>), Status> {
        let schema = self.schema(&statement).await?;
        let held = match schema {
            Some(_) => Held::Waiting(statement),
            None => {
                self.execute(statement, true).await?;
                Held::Ran
            }
        };
        let mut state = locked(&self.state);
        let State {
            num_held,
            results,
            reading,
            ..
        } = &mut *state;
        let handle = hold(num_held, results, held, reading);
        Ok((schema.unwrap_or_else(|| empty().0), handle))
    }

    pub(crate) async fn read(&self, handle: &[u8]) -> Result<(SchemaRef, Rows), Status> {
        let key = Key::try_from(handle).map_err(|_| unknown_ticket())?;
        let waiting = |state: &State| match state.results.get(&key) {
            None => Err(unknown_ticket()),
            Some((_, Held::Cancelled)) => Err(Status::cancelled("the query was stopped")),
            Some((_, Held::Ran)) => Ok(None),
            Some((_, Held::Waiting(statement) | Held::Read(statement))) => {
                Ok(Some(statement.clone()))
            }
        };
        let asked = waiting(&locked(&self.state))?;
        if let Some(statement) = asked
            && let Some(plan) = self.explained(statement).await?
        {
            return Ok(plan);
        }
        let reader = {
            let mut state = locked(&self.state);
            if waiting(&state)?.is_none() {
                return Ok(empty());
            }
            state.reading.push(key);
            Reader {
                state: Arc::clone(&self.state),
                key,
            }
        };
        let turn = self.queue.turn().await;
        let (statement, running) = {
            let mut state = locked(&self.state);
            let Some(statement) = waiting(&state)? else {
                return Ok(empty());
            };
            (statement, self.running(&mut state, Some(key), turn))
        };
        let (schema, rows) = self.streamed(statement, running).await?;
        let rows = rows.map(move |batch| {
            let _reader = &reader;
            batch
        });
        Ok((schema, rows.boxed()))
    }

    pub(crate) async fn direct(&self, statement: Statement) -> Result<(SchemaRef, Rows), Status> {
        if let Some(plan) = self.explained(statement.clone()).await? {
            return Ok(plan);
        }
        let session = statement.session()?;
        if statement.attaches(&session) {
            self.execute(statement, true).await?;
            return Ok(empty());
        }
        let turn = self.queue.turn().await;
        let running = self.running(&mut locked(&self.state), None, turn);
        self.streamed(statement, running).await
    }

    pub(crate) async fn schema(&self, statement: &Statement) -> Result<Option<SchemaRef>, Status> {
        let session = statement.session()?;
        let statement = statement.clone();
        crate::blocking(&session, move |session| statement.schema(session)).await
    }

    pub(crate) async fn count(&self, statement: Statement) -> Result<i64, Status> {
        let counts = self.schema(&statement).await?.is_none();
        self.execute(statement, counts).await
    }

    async fn execute(&self, statement: Statement, counts: bool) -> Result<i64, Status> {
        let session = statement.session()?;
        let attaches = statement.attaches(&session);
        let count = move |session: &Session| statement.count(session, counts);
        match attaches {
            true => crate::blocking(&session, count).await,
            false => self.alone(session, count).await,
        }
    }

    async fn explained(&self, statement: Statement) -> Result<Option<(SchemaRef, Rows)>, Status> {
        let session = statement.session()?;
        let explain = move || {
            if !statement.explains(&session) {
                return Ok(None);
            }
            let (schema, plan) = statement.rows(session)?;
            Ok(Some((schema, plan.collect::<Result<Vec<_>>>()?)))
        };
        let explained = tokio::task::spawn_blocking(explain)
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map_err(crate::query_status)?;
        Ok(explained.map(|(schema, plan)| {
            let plan = futures::stream::iter(plan.into_iter().map(Ok));
            (schema, plan.boxed())
        }))
    }

    async fn streamed(
        &self,
        statement: Statement,
        (turn, reading): (Turn, Reading),
    ) -> Result<(SchemaRef, Rows), Status> {
        let session = statement.session()?;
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

    pub(crate) fn cancel(&self, handle: &[u8]) -> Result<CancelStatus, Status> {
        let mut state = locked(&self.state);
        let (_, held) = state.results.get_mut(handle).ok_or_else(unknown_ticket)?;
        if matches!(held, Held::Ran | Held::Read(_)) {
            return Ok(CancelStatus::NotCancellable);
        }
        *held = Held::Cancelled;
        Ok(match &state.running {
            Some((Some(running), stage))
                if running.as_slice() == handle && stop(&self.session, stage, Stop::Cancelled) =>
            {
                CancelStatus::Cancelling
            }
            _ => CancelStatus::Cancelled,
        })
    }

    pub(crate) fn stop(&self) {
        if let Some((_, stage)) = &locked(&self.state).running {
            stop(&self.session, stage, Stop::Shutdown);
        }
    }
}
