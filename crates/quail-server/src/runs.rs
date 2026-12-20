use std::sync::{Arc, Mutex};

use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use arrow_flight::CancelStatus;
use arrow_flight::error::FlightError;
use datafusion::common::Result;
use futures::StreamExt;
use futures::stream::BoxStream;
use quail::{RowStream, Session};
use tonic::Status;

use crate::queue::Queue;

pub(crate) type Rows = BoxStream<'static, Result<RecordBatch, FlightError>>;

const MAX_CANCELLED: usize = 1024;

enum Stage {
    Running,
    Stopped,
    Ended,
}

struct Statement {
    ticket: Vec<u8>,
    stage: Arc<Mutex<Stage>>,
}

struct Reading {
    session: Arc<Session>,
    stage: Arc<Mutex<Stage>>,
}

impl Drop for Reading {
    fn drop(&mut self) {
        stop(&self.session, &self.stage);
    }
}

fn stop(session: &Session, stage: &Mutex<Stage>) -> bool {
    let mut stage = stage.lock().expect("the stage lock");
    let running = matches!(*stage, Stage::Running);
    if running {
        session.interrupt();
        *stage = Stage::Stopped;
    }
    running
}

fn finish(session: &Session, stage: &Mutex<Stage>) {
    let mut stage = stage.lock().expect("the stage lock");
    if matches!(*stage, Stage::Stopped) {
        session.resume();
    }
    *stage = Stage::Ended;
}

pub(crate) fn produced(
    produce: impl FnOnce(&mut dyn FnMut(Result<RecordBatch, FlightError>) -> bool) + Send + 'static,
) -> Rows {
    let (mut sender, received) = futures::channel::mpsc::channel(2);
    tokio::task::spawn_blocking(move || {
        produce(&mut |batch| {
            futures::executor::block_on(futures::SinkExt::send(&mut sender, batch)).is_ok()
        });
    });
    received.boxed()
}

pub(crate) struct Runs {
    session: Arc<Session>,
    queue: Arc<Queue>,
    reading: Mutex<Option<Statement>>,
    cancelled: Mutex<Vec<Vec<u8>>>,
}

impl Runs {
    pub(crate) fn new(session: Arc<Session>, queue: Arc<Queue>) -> Self {
        Self {
            session,
            queue,
            reading: Mutex::new(None),
            cancelled: Mutex::new(Vec::new()),
        }
    }

    pub(crate) async fn alone<T: Send + 'static>(
        &self,
        work: impl FnOnce(&Session) -> Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let turn = self.queue.turn().await;
        let stage = Arc::new(Mutex::new(Stage::Running));
        let _reading = Reading {
            session: Arc::clone(&self.session),
            stage: Arc::clone(&stage),
        };
        let session = Arc::clone(&self.session);
        tokio::task::spawn_blocking(move || {
            let _turn = turn;
            let found = work(&session);
            finish(&session, &stage);
            found
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(crate::query_status)
    }

    pub(crate) async fn read(
        &self,
        ticket: Vec<u8>,
        rows: impl FnOnce(&Session) -> Result<RowStream> + Send + 'static,
    ) -> Result<(SchemaRef, Rows), Status> {
        let turn = self.queue.turn().await;
        let was_cancelled = {
            let mut cancelled = self.cancelled.lock().expect("the cancelled lock");
            let found = cancelled.iter().position(|cancelled| cancelled == &ticket);
            found.map(|index| cancelled.remove(index)).is_some()
        };
        if was_cancelled {
            return Err(Status::cancelled("the query was stopped"));
        }
        let stage = Arc::new(Mutex::new(Stage::Running));
        *self.reading.lock().expect("the reading lock") = Some(Statement {
            ticket,
            stage: Arc::clone(&stage),
        });
        let reading = Reading {
            session: Arc::clone(&self.session),
            stage: Arc::clone(&stage),
        };
        let session = Arc::clone(&self.session);
        let (started, schema) = tokio::sync::oneshot::channel();
        let batches = produced(move |send| {
            let _turn = turn;
            match rows(&session) {
                Ok(rows) => {
                    let mut read = started.send(Ok(rows.schema())).is_ok();
                    for batch in rows {
                        let batch =
                            batch.map_err(|error| FlightError::ExternalError(Box::new(error)));
                        read = read && send(batch);
                    }
                }
                Err(error) => {
                    let _ = started.send(Err(error));
                }
            }
            finish(&session, &stage);
        });
        let schema = schema
            .await
            .map_err(|_| Status::internal("the query ended before its schema"))?
            .map_err(crate::query_status)?;
        let batches = batches.map(move |batch| {
            let _reading = &reading;
            batch
        });
        Ok((schema, batches.boxed()))
    }

    pub(crate) fn cancel(&self, ticket: &[u8]) -> CancelStatus {
        let reading = self.reading.lock().expect("the reading lock");
        match reading.as_ref() {
            Some(statement) if statement.ticket.as_slice() == ticket => {
                match stop(&self.session, &statement.stage) {
                    true => CancelStatus::Cancelling,
                    false => CancelStatus::Cancelled,
                }
            }
            _ => {
                let mut cancelled = self.cancelled.lock().expect("the cancelled lock");
                if cancelled.len() == MAX_CANCELLED {
                    cancelled.remove(0);
                }
                cancelled.push(ticket.to_vec());
                CancelStatus::Cancelled
            }
        }
    }
}
