mod flight_sql;
pub mod queue;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use arrow::array::RecordBatch;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::FlightService;
use arrow_flight::sql::{ActionCancelQueryRequest, ActionCancelQueryResult, Any, ProstMessageExt};
use arrow_flight::{
    Action, ActionType, CancelFlightInfoRequest, CancelFlightInfoResult, CancelStatus, Criteria,
    Empty, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest,
    HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket,
};
use base64::Engine;
use datafusion::common::DataFusionError;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use prost::Message;
use quail::Session;
use tonic::{Request, Response, Status, Streaming};

pub struct QuailService {
    session: Arc<Session>,
    queue: Arc<queue::Queue>,
    num_uploads: AtomicUsize,
    num_statements: AtomicUsize,
    reading: Mutex<Option<Statement>>,
}

impl QuailService {
    pub fn new(session: Arc<Session>, queue: Arc<queue::Queue>) -> Self {
        QuailService {
            session,
            queue,
            num_uploads: AtomicUsize::new(0),
            num_statements: AtomicUsize::new(0),
            reading: Mutex::new(None),
        }
    }

    async fn blocking<T: Send + 'static>(
        &self,
        call: impl FnOnce(&Session) -> datafusion::common::Result<T> + Send + 'static,
    ) -> Result<T, Status> {
        let session = Arc::clone(&self.session);
        tokio::task::spawn_blocking(move || call(&session))
            .await
            .map_err(|error| Status::internal(error.to_string()))?
            .map_err(query_status)
    }
}

impl QuailService {
    async fn planned(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<(arrow::datatypes::SchemaRef, Vec<u8>, FlightDescriptor), Status> {
        let dialect = dialect(&request);
        let descriptor = request.into_inner();
        let asked = descriptor.cmd.clone();
        let (schema, ticket) = self
            .blocking(move |session| flight_sql::planned(session, &asked, &dialect))
            .await?
            .ok_or_else(|| Status::unimplemented("the server lacks the Flight SQL command"))?;
        Ok((schema, ticket, descriptor))
    }

    fn cancel(&self, info: Option<FlightInfo>) -> CancelStatus {
        let asked = info
            .and_then(|info| info.endpoint.into_iter().next())
            .and_then(|endpoint| endpoint.ticket);
        let reading = self.reading.lock().expect("the reading lock");
        match (asked, reading.as_ref()) {
            (Some(asked), Some(statement)) if asked.ticket == statement.ticket.as_slice() => {
                match stop(&self.session, &statement.stage) {
                    true => CancelStatus::Cancelling,
                    false => CancelStatus::Cancelled,
                }
            }
            _ => CancelStatus::NotCancellable,
        }
    }

    async fn streamed_submission(
        &self,
        id: String,
    ) -> Result<(arrow::datatypes::SchemaRef, Rows), Status> {
        if self.queue.status(&id).is_none() {
            return Err(Status::not_found(format!("no submission {id}")));
        }
        let queue = Arc::clone(&self.queue);
        let asked = id.clone();
        let schema = tokio::task::spawn_blocking(move || {
            loop {
                if let (Some(schema), _, _) = queue.rows_after(&asked, 0, STREAM_WAIT)? {
                    return Ok::<_, String>(schema);
                }
            }
        })
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(Status::aborted)?;
        let queue = Arc::clone(&self.queue);
        let rows = produced(move |send| {
            let mut sent = 0;
            loop {
                let (batches, done) = match queue.rows_after(&id, sent, STREAM_WAIT) {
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
}

type Rows = BoxStream<'static, Result<RecordBatch, FlightError>>;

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

fn stop(session: &Session, stage: &Mutex<Stage>) -> bool {
    let mut stage = stage.lock().expect("the stage lock");
    let running = matches!(*stage, Stage::Running);
    if running {
        session.interrupt();
        *stage = Stage::Stopped;
    }
    running
}

impl Drop for Reading {
    fn drop(&mut self) {
        stop(&self.session, &self.stage);
    }
}

const STREAM_WAIT: std::time::Duration = std::time::Duration::from_secs(1);

fn produced(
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

fn query_status(error: DataFusionError) -> Status {
    match error.find_root() {
        DataFusionError::Plan(_)
        | DataFusionError::SQL(_, _)
        | DataFusionError::SchemaError(_, _) => Status::invalid_argument(error.to_string()),
        DataFusionError::NotImplemented(_) => Status::unimplemented(error.to_string()),
        _ => Status::internal(error.to_string()),
    }
}

pub fn check_token<T>(token: Option<&str>, request: Request<T>) -> Result<Request<T>, Status> {
    let Some(token) = token else {
        return Ok(request);
    };
    match sent_token(&request).as_deref() == Some(token) {
        true => Ok(request),
        false => Err(Status::unauthenticated("this server needs its token")),
    }
}

fn sent_token<T>(request: &Request<T>) -> Option<String> {
    let sent = request.metadata().get("authorization")?.to_str().ok()?;
    if let Some(token) = sent.strip_prefix("Bearer ") {
        return Some(token.to_string());
    }
    let pair = base64::engine::general_purpose::STANDARD
        .decode(sent.strip_prefix("Basic ")?)
        .ok()?;
    let (_, password) = std::str::from_utf8(&pair).ok()?.split_once(':')?;
    Some(password.to_string())
}

fn dialect<T>(request: &Request<T>) -> String {
    let sent = request.metadata().get(flight_sql::DIALECT_HEADER);
    let sent = sent.and_then(|sent| sent.to_str().ok());
    sent.unwrap_or(flight_sql::DIALECT).to_string()
}

const ACTIONS: [(&str, &str); 9] = [
    (
        "schema",
        "Return a query's row schema as an Arrow IPC message; the body is JSON with sql, dialect",
    ),
    (
        "attach",
        "Attach a database the server reads; the body is JSON with name, database",
    ),
    (
        "explain",
        "Return a query's plan; the body is JSON with sql, dialect",
    ),
    (
        "submit",
        "Queue a query; the body is JSON with sql, dialect, id, timeout_s",
    ),
    (
        "status",
        "Return a submission's status, by id or JSON with id, after, wait_s",
    ),
    (
        "answers",
        "Return a run's answer events; the body is JSON with id, after, limit",
    ),
    (
        "report",
        "Return each region's report of a submission, by id",
    ),
    ("cancel", "Stop a submission, by id"),
    ("list", "Return every submission"),
];

fn text(bytes: &[u8], what: &str) -> Result<String, Status> {
    String::from_utf8(bytes.to_vec())
        .map_err(|_| Status::invalid_argument(format!("{what} is not UTF-8 text")))
}

fn asked_query(body: &str) -> Result<(String, Option<String>), Status> {
    let asked: serde_json::Value =
        serde_json::from_str(body).map_err(|error| Status::invalid_argument(error.to_string()))?;
    let sql =
        (asked["sql"].as_str()).ok_or_else(|| Status::invalid_argument("a query needs sql"))?;
    let dialect = asked["dialect"].as_str().map(str::to_string);
    Ok((sql.to_string(), dialect))
}

#[tonic::async_trait]
impl FlightService for QuailService {
    type HandshakeStream = BoxStream<'static, Result<HandshakeResponse, Status>>;
    type ListFlightsStream = BoxStream<'static, Result<FlightInfo, Status>>;
    type DoGetStream = BoxStream<'static, Result<FlightData, Status>>;
    type DoPutStream = BoxStream<'static, Result<PutResult, Status>>;
    type DoActionStream = BoxStream<'static, Result<arrow_flight::Result, Status>>;
    type ListActionsStream = BoxStream<'static, Result<ActionType, Status>>;
    type DoExchangeStream = BoxStream<'static, Result<FlightData, Status>>;

    async fn do_get(
        &self,
        request: Request<Ticket>,
    ) -> Result<Response<Self::DoGetStream>, Status> {
        let asked = request.into_inner().ticket;
        if let Some(command) = flight_sql::command(&asked) {
            let batch = self
                .blocking(move |session| flight_sql::metadata(session, command))
                .await?
                .ok_or_else(|| Status::unimplemented("the server lacks the Flight SQL command"))?;
            let rows = FlightDataEncoderBuilder::new()
                .with_schema(batch.schema())
                .build(stream::once(async { Ok(batch) }))
                .map_err(Status::from);
            return Ok(Response::new(rows.boxed()));
        }
        let query = text(&asked, "the ticket")?;
        let ticket = serde_json::from_str::<serde_json::Value>(&query).unwrap_or_default();
        let submitted = ticket["query_id"].as_str().map(|id| {
            let streams = ticket["stream"].as_bool() == Some(true);
            (id.to_string(), ticket["table"].as_u64(), streams)
        });
        let (query, dialect) = match ticket["sql"].as_str() {
            Some(sql) => (
                sql.to_string(),
                ticket["dialect"].as_str().map(str::to_string),
            ),
            None => (query, None),
        };
        if ticket["ran"].as_bool() == Some(true) {
            let rows = FlightDataEncoderBuilder::new()
                .with_schema(Arc::new(arrow::datatypes::Schema::empty()))
                .build(stream::empty())
                .map_err(Status::from);
            return Ok(Response::new(rows.boxed()));
        }
        let (schema, batches) = match submitted {
            Some((id, _, true)) => self.streamed_submission(id).await?,
            Some((id, None, false)) => {
                let (schema, batches) = self.queue.rows(&id).map_err(Status::not_found)?;
                (schema, stream::iter(batches.into_iter().map(Ok)).boxed())
            }
            Some((id, Some(index), false)) => {
                let (schema, batches) = (self.queue)
                    .table(&id, index as usize)
                    .map_err(Status::not_found)?;
                (schema, stream::iter(batches.into_iter().map(Ok)).boxed())
            }
            None => {
                let turn = self.queue.turn().await;
                let rows = self
                    .blocking(move |session| session.sql_stream(&query, dialect.as_deref()))
                    .await?;
                let schema = rows.schema();
                let stage = Arc::new(Mutex::new(Stage::Running));
                *self.reading.lock().expect("the reading lock") = Some(Statement {
                    ticket: asked.to_vec(),
                    stage: Arc::clone(&stage),
                });
                let reading = Reading {
                    session: Arc::clone(&self.session),
                    stage: Arc::clone(&stage),
                };
                let session = Arc::clone(&self.session);
                let batches = produced(move |send| {
                    let _turn = turn;
                    let mut read = true;
                    for batch in rows {
                        let batch =
                            batch.map_err(|error| FlightError::ExternalError(Box::new(error)));
                        read = read && send(batch);
                    }
                    let mut stage = stage.lock().expect("the stage lock");
                    if matches!(*stage, Stage::Stopped) {
                        session.resume();
                    }
                    *stage = Stage::Ended;
                });
                let batches = batches.map(move |batch| {
                    let _reading = &reading;
                    batch
                });
                (schema, batches.boxed())
            }
        };
        let rows = FlightDataEncoderBuilder::new()
            .with_schema(schema)
            .build(batches)
            .map_err(Status::from);
        Ok(Response::new(rows.boxed()))
    }

    async fn do_put(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoPutStream>, Status> {
        let dialect = dialect(&request);
        let mut uploaded = request.into_inner();
        let first = uploaded
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the upload is empty"))?;
        let descriptor = first.flight_descriptor.clone().unwrap_or_default();
        let first = (!first.data_header.is_empty()).then_some(Ok(first));
        let messages = stream::iter(first)
            .chain(uploaded.map_err(FlightError::from))
            .boxed();
        let mut decoded = FlightRecordBatchStream::new_from_flight_data(messages);
        let mut batches: Vec<RecordBatch> = Vec::new();
        while let Some(batch) = decoded.try_next().await.map_err(Status::from)? {
            batches.push(batch);
        }
        let uploaded = decoded.schema().cloned().map(|schema| (schema, batches));
        let identity = format!(
            "upload:{}",
            self.num_uploads.fetch_add(1, Ordering::Relaxed)
        );
        let app_metadata = match flight_sql::command(&descriptor.cmd) {
            Some(command) => {
                let _turn = match flight_sql::runs_a_query(&command) {
                    true => Some(self.queue.turn().await),
                    false => None,
                };
                self.blocking(move |session| {
                    flight_sql::put(session, command, &dialect, uploaded, &identity)
                })
                .await?
            }
            None => {
                let [name, id_column @ ..] = descriptor.path.as_slice() else {
                    return Err(Status::invalid_argument(
                        "an upload's descriptor path names its table",
                    ));
                };
                let (name, id_column) = (name.clone(), id_column.first().cloned());
                let (schema, batches) =
                    uploaded.ok_or_else(|| Status::invalid_argument("the upload has no schema"))?;
                if let Some(column) = &id_column
                    && schema.index_of(column).is_err()
                {
                    return Err(Status::invalid_argument(format!(
                        "the table has no id column {column}"
                    )));
                }
                let table = datafusion::datasource::MemTable::try_new(schema, vec![batches])
                    .map_err(query_status)?;
                self.session
                    .register_scanned_table(
                        &name,
                        Arc::new(table),
                        id_column.as_deref(),
                        &format!("{identity}:{name}"),
                    )
                    .map_err(query_status)?;
                Vec::new()
            }
        };
        let found = PutResult {
            app_metadata: app_metadata.into(),
        };
        Ok(Response::new(stream::once(async { Ok(found) }).boxed()))
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> Result<Response<Self::DoActionStream>, Status> {
        let dialect = dialect(&request);
        let action = request.into_inner();
        let invalid = |_: prost::DecodeError| {
            Status::invalid_argument("the action's body is no such request")
        };
        let answered = match action.r#type.as_str() {
            "CreatePreparedStatement" => {
                let asked = action.body.clone();
                let prepared = self
                    .blocking(move |session| flight_sql::prepared(session, &asked, &dialect))
                    .await?;
                Some(Some(prepared))
            }
            "ClosePreparedStatement" => Some(None),
            "CancelFlightInfo" => {
                let asked = CancelFlightInfoRequest::decode(&*action.body).map_err(invalid)?;
                let found = CancelFlightInfoResult::new(self.cancel(asked.info));
                Some(Some(found.encode_to_vec()))
            }
            "CancelQuery" => {
                let asked: ActionCancelQueryRequest = Any::decode(&*action.body)
                    .ok()
                    .and_then(|asked| asked.unpack().ok().flatten())
                    .ok_or_else(|| {
                        Status::invalid_argument("the action's body is no such request")
                    })?;
                let info = FlightInfo::decode(&*asked.info).map_err(invalid)?;
                let found = ActionCancelQueryResult {
                    result: self.cancel(Some(info)) as i32,
                };
                Some(Some(found.as_any().encode_to_vec()))
            }
            _ => None,
        };
        if let Some(answered) = answered {
            let found = answered.map(|body| Ok(arrow_flight::Result { body: body.into() }));
            return Ok(Response::new(stream::iter(found).boxed()));
        }
        let body = text(&action.body, "the action's body")?;
        let json = |value: serde_json::Value| value.to_string();
        let answer = match action.r#type.as_str() {
            "attach" => {
                let invalid =
                    |error: serde_json::Error| Status::invalid_argument(error.to_string());
                let mut asked: serde_json::Value = serde_json::from_str(&body).map_err(invalid)?;
                let name = (asked["name"].as_str())
                    .ok_or_else(|| Status::invalid_argument("an attached database needs a name"))?
                    .to_string();
                let source: quail_database::Source =
                    serde_json::from_value(asked["database"].take()).map_err(invalid)?;
                let attached = self
                    .blocking(move |session| {
                        let (tables, schemas) = source.open()?;
                        session.attach_database(&name, tables, schemas)?;
                        Ok(name)
                    })
                    .await?;
                json(serde_json::json!(attached))
            }
            "schema" => {
                let (sql, dialect) = asked_query(&body)?;
                let schema = self
                    .blocking(move |session| {
                        flight_sql::schema_message(&session.schema(&sql, dialect.as_deref())?)
                    })
                    .await?;
                let found = arrow_flight::Result {
                    body: schema.into(),
                };
                return Ok(Response::new(stream::once(async { Ok(found) }).boxed()));
            }
            "explain" => {
                let (sql, dialect) = asked_query(&body)?;
                self.blocking(move |session| {
                    let rows = session.explain(&sql, dialect.as_deref(), false)?;
                    let sections: Vec<String> = (rows.iter())
                        .map(|(kind, plan)| format!("{kind}:\n{plan}"))
                        .collect();
                    Ok(sections.join("\n\n"))
                })
                .await?
            }
            "submit" => {
                let (sql, dialect) = asked_query(&body)?;
                let asked: serde_json::Value = serde_json::from_str(&body)
                    .map_err(|error| Status::invalid_argument(error.to_string()))?;
                let id = asked["id"].as_str().map(str::to_string);
                let found = (self.queue)
                    .submit(&sql, dialect, id, asked["timeout_s"].as_f64())
                    .map_err(Status::invalid_argument)?;
                json(serde_json::json!(found))
            }
            "status" => {
                let asked = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .filter(serde_json::Value::is_object);
                let found = match asked {
                    None => self.queue.status(&body),
                    Some(asked) => {
                        let queue = Arc::clone(&self.queue);
                        let wait = asked["wait_s"].as_f64().unwrap_or(0.0).clamp(0.0, 60.0);
                        tokio::task::spawn_blocking(move || {
                            queue.status_after(
                                asked["id"].as_str().unwrap_or_default(),
                                asked["after"].as_u64().unwrap_or(0),
                                std::time::Duration::from_secs_f64(wait),
                            )
                        })
                        .await
                        .map_err(|error| Status::internal(error.to_string()))?
                    }
                };
                json(found.ok_or_else(|| Status::not_found("no such submission"))?)
            }
            "answers" => {
                let asked: serde_json::Value = serde_json::from_str(&body)
                    .map_err(|error| Status::invalid_argument(error.to_string()))?;
                let found = self.queue.answers(
                    asked["id"].as_str().unwrap_or_default(),
                    asked["after"].as_u64().unwrap_or(0) as usize,
                    asked["limit"].as_u64().unwrap_or(1000) as usize,
                );
                json(found.map_err(Status::not_found)?)
            }
            "report" => self.queue.report(&body).map_err(Status::not_found)?,
            "cancel" => json(serde_json::json!(
                self.queue.cancel(&body).map_err(Status::not_found)?
            )),
            "list" => json(serde_json::json!(self.queue.list())),
            other => {
                return Err(Status::unimplemented(format!(
                    "unknown action {other}; the server has {}",
                    ACTIONS.map(|(name, _)| name).join(", ")
                )));
            }
        };
        let found = arrow_flight::Result {
            body: answer.into_bytes().into(),
        };
        Ok(Response::new(stream::once(async { Ok(found) }).boxed()))
    }

    async fn list_actions(
        &self,
        _request: Request<Empty>,
    ) -> Result<Response<Self::ListActionsStream>, Status> {
        let actions = ACTIONS.map(|(name, description)| {
            Ok(ActionType {
                r#type: name.into(),
                description: description.into(),
            })
        });
        Ok(Response::new(stream::iter(actions).boxed()))
    }

    async fn handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> Result<Response<Self::HandshakeStream>, Status> {
        let token = sent_token(&request).unwrap_or_default();
        let bearer = (format!("Bearer {token}").parse())
            .map_err(|_| Status::invalid_argument("the token is no header value"))?;
        let found = HandshakeResponse {
            protocol_version: 0,
            payload: token.into_bytes().into(),
        };
        let mut response: Response<Self::HandshakeStream> =
            Response::new(stream::once(async { Ok(found) }).boxed());
        response.metadata_mut().insert("authorization", bearer);
        Ok(response)
    }

    async fn list_flights(
        &self,
        _request: Request<Criteria>,
    ) -> Result<Response<Self::ListFlightsStream>, Status> {
        Err(Status::unimplemented("the server lists no flights"))
    }

    async fn get_flight_info(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<FlightInfo>, Status> {
        let (schema, ticket, descriptor) = self.planned(request).await?;
        let ticket = match serde_json::from_slice::<serde_json::Value>(&ticket) {
            Ok(mut statement) if statement.is_object() => {
                if schema.fields().is_empty() {
                    let (sql, dialect) = asked_query(&statement.to_string())?;
                    let _turn = self.queue.turn().await;
                    self.blocking(move |session| session.sql_in_dialect(&sql, dialect.as_deref()))
                        .await?;
                    statement["ran"] = serde_json::json!(true);
                }
                let call = self.num_statements.fetch_add(1, Ordering::Relaxed);
                statement["call"] = serde_json::json!(call);
                statement.to_string().into_bytes()
            }
            _ => ticket,
        };
        let info = FlightInfo::new()
            .try_with_schema(&schema)
            .map_err(|error| Status::internal(error.to_string()))?
            .with_descriptor(descriptor)
            .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(ticket)));
        Ok(Response::new(info))
    }

    async fn poll_flight_info(
        &self,
        _request: Request<FlightDescriptor>,
    ) -> Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("run a query with DoGet"))
    }

    async fn get_schema(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        let (schema, _, _) = self.planned(request).await?;
        let schema = flight_sql::schema_message(&schema).map_err(query_status)?;
        Ok(Response::new(SchemaResult {
            schema: schema.into(),
        }))
    }

    async fn do_exchange(
        &self,
        _request: Request<Streaming<FlightData>>,
    ) -> Result<Response<Self::DoExchangeStream>, Status> {
        Err(Status::unimplemented("the server has no exchange"))
    }
}

const MAX_UPLOAD_MESSAGE_BYTES: usize = 1 << 30;

pub const USAGE: &str = "usage: quail-server --model <model> --device <device> \
[--gpus <n>] [--backend <backend>] [--listen <address>] [--data <directory>] \
[--tls-cert <file> --tls-key <file>]";

pub fn run(
    arguments: impl IntoIterator<Item = String>,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut options = std::collections::HashMap::new();
    let mut arguments = arguments.into_iter();
    while let Some(name) = arguments.next() {
        let name = name.strip_prefix("--").ok_or(USAGE)?.to_string();
        options.insert(name, arguments.next().ok_or(USAGE)?);
    }
    let mut take = |name: &str| options.remove(name);
    let mut config =
        quail::EngineConfig::new(take("model").ok_or(USAGE)?, take("device").ok_or(USAGE)?);
    if let Some(gpus) = take("gpus") {
        config.gpus = gpus.parse()?;
    }
    if let Some(backend) = take("backend") {
        config.backend = backend;
    }
    let listen = take("listen").unwrap_or_else(|| "127.0.0.1:50051".to_string());
    let data = take("data").unwrap_or_else(|| "quail-server-data".to_string());
    let identity = match (take("tls-cert"), take("tls-key")) {
        (Some(certificate), Some(key)) => Some(tonic::transport::Identity::from_pem(
            std::fs::read(certificate)?,
            std::fs::read(key)?,
        )),
        (None, None) => None,
        _ => return Err(USAGE.into()),
    };
    if !options.is_empty() {
        return Err(USAGE.into());
    }
    let address = listen.parse()?;
    let token = std::env::var("QUAIL_SERVER_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let session = Arc::new(Session::new(&config)?);
    let queue = queue::Queue::open(std::path::Path::new(&data), Arc::clone(&session))?;
    let service = QuailService::new(session, Arc::clone(&queue));
    let mut server = tonic::transport::Server::builder();
    let encrypted = identity.is_some();
    if let Some(identity) = identity {
        server = server.tls_config(tonic::transport::ServerTlsConfig::new().identity(identity))?;
    }
    println!(
        "Quail Server: {} on {}, at {listen}{}",
        config.model,
        config.device,
        if encrypted { ", with TLS" } else { "" }
    );
    quail::runtime()?.block_on(
        server
            .add_service(tonic::service::interceptor::InterceptedService::new(
                arrow_flight::flight_service_server::FlightServiceServer::new(service)
                    .max_decoding_message_size(MAX_UPLOAD_MESSAGE_BYTES),
                move |request| check_token(token.as_deref(), request),
            ))
            .serve_with_shutdown(address, stopped()),
    )?;
    queue.close();
    Ok(())
}

async fn stopped() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate()).expect("a SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
    }
}
