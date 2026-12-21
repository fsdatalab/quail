mod flight_sql;
pub mod queue;
mod runs;
mod statement;
mod uploads;

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{AsArray, RecordBatch};
use arrow::datatypes::Schema;
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::flight_service_server::FlightService;
use arrow_flight::sql::{
    ActionCancelQueryRequest, ActionCancelQueryResult, Any, Command, CommandStatementIngest,
    DoPutPreparedStatementResult, DoPutUpdateResult, ProstMessageExt,
};
use arrow_flight::{
    Action, ActionType, CancelFlightInfoRequest, CancelFlightInfoResult, CancelStatus, Criteria,
    Empty, FlightData, FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest,
    HandshakeResponse, PollInfo, PutResult, SchemaResult, Ticket,
};
use base64::Engine;
use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use datafusion::prelude::SessionContext;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use prost::Message;
use quail::Session;

use crate::runs::{Rows, Runs, planned};
use crate::statement::{Statement, plain_batch, plain_schema};
use tonic::{Request, Response, Status, Streaming};

pub struct QuailService {
    session: Arc<Session>,
    queue: Arc<queue::Queue>,
    runs: Arc<Runs>,
    max_statement_bytes: usize,
}

enum Put {
    Table(String, Option<String>),
    Ingest(CommandStatementIngest),
    Update(Statement),
    Bind(Vec<u8>),
}

fn lacks() -> Status {
    Status::unimplemented("the server lacks the Flight SQL command")
}

async fn blocking<T: Send + 'static>(
    session: &Arc<Session>,
    call: impl FnOnce(&Session) -> datafusion::common::Result<T> + Send + 'static,
) -> Result<T, Status> {
    let session = Arc::clone(session);
    tokio::task::spawn_blocking(move || call(&session))
        .await
        .map_err(|error| Status::internal(error.to_string()))?
        .map_err(query_status)
}

impl QuailService {
    pub fn new(
        session: Arc<Session>,
        queue: Arc<queue::Queue>,
        idle: Duration,
        max_statement_bytes: usize,
    ) -> Self {
        let runs = Runs::new(Arc::clone(&session), Arc::clone(&queue), idle);
        QuailService {
            runs: Arc::new(runs),
            session,
            queue,
            max_statement_bytes,
        }
    }

    fn sized(&self, sql: String) -> Result<String, Status> {
        match sql.len() > self.max_statement_bytes {
            false => Ok(sql),
            true => Err(Status::invalid_argument(format!(
                "the statement has {} bytes, and the server takes {} at most; \
                 start the server with a larger --max-statement-bytes",
                sql.len(),
                self.max_statement_bytes
            ))),
        }
    }

    fn asked_query(&self, body: &str) -> Result<(String, Option<String>), Status> {
        let asked: serde_json::Value = serde_json::from_str(body)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let sql =
            (asked["sql"].as_str()).ok_or_else(|| Status::invalid_argument("a query needs sql"))?;
        let dialect = asked["dialect"].as_str().map(str::to_string);
        Ok((self.sized(sql.to_string())?, dialect))
    }

    fn statement(&self, command: &Command, dialect: String) -> Result<Option<Statement>, Status> {
        Ok(match command {
            Command::CommandStatementQuery(asked) => Some(Statement::new(
                self.sized(asked.query.clone())?,
                Some(dialect),
            )),
            Command::CommandPreparedStatementQuery(asked) => {
                Some(self.runs.prepared(&asked.prepared_statement_handle)?)
            }
            _ => None,
        })
    }

    async fn put(&self, descriptor: &FlightDescriptor, dialect: String) -> Result<Put, Status> {
        Ok(match flight_sql::command(&descriptor.cmd) {
            None => {
                let [name, id_column @ ..] = descriptor.path.as_slice() else {
                    return Err(Status::invalid_argument(
                        "an upload's descriptor path names its table",
                    ));
                };
                Put::Table(name.clone(), id_column.first().cloned())
            }
            Some(Command::CommandStatementIngest(asked)) => {
                let checked = asked.clone();
                let check = move |session: &Session| uploads::ingest(session, &checked, None);
                blocking(&self.session, check).await?;
                Put::Ingest(asked)
            }
            Some(Command::CommandStatementUpdate(asked)) => {
                Put::Update(Statement::new(self.sized(asked.query)?, Some(dialect)))
            }
            Some(Command::CommandPreparedStatementUpdate(asked)) => {
                Put::Update(self.runs.prepared(&asked.prepared_statement_handle)?)
            }
            Some(Command::CommandPreparedStatementQuery(asked)) => {
                self.runs.prepared(&asked.prepared_statement_handle)?;
                Put::Bind(asked.prepared_statement_handle.to_vec())
            }
            Some(_) => return Err(Status::unimplemented("Quail Server takes no such upload")),
        })
    }

    fn cancel(&self, info: Option<FlightInfo>) -> Result<CancelStatus, Status> {
        let ticket = info
            .and_then(|info| info.endpoint.into_iter().next())
            .and_then(|endpoint| endpoint.ticket);
        match ticket.and_then(|ticket| flight_sql::command(&ticket.ticket)) {
            Some(Command::TicketStatementQuery(ticket)) => {
                self.runs.cancel(&ticket.statement_handle)
            }
            _ => Ok(CancelStatus::NotCancellable),
        }
    }
}

pub(crate) fn query_status(error: DataFusionError) -> Status {
    let text = error.to_string();
    match error.find_root() {
        DataFusionError::External(found) => match found.downcast_ref::<quail::CatalogError>() {
            Some(quail::CatalogError::Exists(_)) => Status::already_exists(text),
            Some(quail::CatalogError::Missing(_)) => Status::not_found(text),
            None => Status::internal(text),
        },
        DataFusionError::Plan(_)
        | DataFusionError::SQL(_, _)
        | DataFusionError::SchemaError(_, _)
        | DataFusionError::Configuration(_) => Status::invalid_argument(text),
        DataFusionError::ArrowError(error, _)
            if matches!(
                **error,
                ArrowError::CastError(_)
                    | ArrowError::ParseError(_)
                    | ArrowError::ComputeError(_)
                    | ArrowError::InvalidArgumentError(_)
                    | ArrowError::ArithmeticOverflow(_)
                    | ArrowError::DivideByZero
            ) =>
        {
            Status::invalid_argument(text)
        }
        DataFusionError::NotImplemented(_) => Status::unimplemented(text),
        DataFusionError::ResourcesExhausted(_) => Status::resource_exhausted(text),
        _ => Status::internal(text),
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
    let (scheme, sent) = sent.split_once(' ')?;
    if scheme.eq_ignore_ascii_case("bearer") {
        return Some(sent.to_string());
    }
    if !scheme.eq_ignore_ascii_case("basic") {
        return None;
    }
    let pair = base64::engine::general_purpose::STANDARD
        .decode(sent)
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

fn encoded(schema: &Schema, batches: Rows) -> BoxStream<'static, Result<FlightData, Status>> {
    let schema = plain_schema(schema);
    let sent = Arc::clone(&schema);
    let batches = batches.map(move |batch| {
        let plain = plain_batch(&sent, batch?);
        plain.map_err(|error| FlightError::Tonic(Box::new(query_status(error))))
    });
    let rows = FlightDataEncoderBuilder::new()
        .with_schema(schema)
        .build(batches);
    rows.map_err(Status::from).boxed()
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
        let (schema, batches) = match flight_sql::command(&asked) {
            Some(Command::TicketStatementQuery(ticket)) => {
                self.runs.read(&ticket.statement_handle).await?
            }
            Some(command) => {
                let limit = self.max_statement_bytes;
                let metadata =
                    move |session: &Session| flight_sql::metadata(session, command, limit);
                let batch = blocking(&self.session, metadata).await?;
                let batch = batch.ok_or_else(lacks)?;
                (batch.schema(), stream::once(async { Ok(batch) }).boxed())
            }
            None => {
                let query = text(&asked, "the ticket")?;
                let ticket = serde_json::from_str::<serde_json::Value>(&query).unwrap_or_default();
                let streams = ticket["stream"].as_bool() == Some(true);
                match (ticket["query_id"].as_str(), ticket["table"].as_u64()) {
                    (Some(id), _) if streams => self.runs.submission(id.to_string()).await?,
                    (Some(id), None) => {
                        let (schema, batches) = self.queue.rows(id).map_err(Status::not_found)?;
                        (schema, stream::iter(batches.into_iter().map(Ok)).boxed())
                    }
                    (Some(id), Some(index)) => {
                        let (schema, batches) = (self.queue)
                            .table(id, index as usize)
                            .map_err(Status::not_found)?;
                        (schema, stream::iter(batches.into_iter().map(Ok)).boxed())
                    }
                    (None, _) => {
                        let statement = Statement::new(self.sized(query)?, None);
                        self.runs.stream(statement).await?
                    }
                }
            }
        };
        Ok(Response::new(encoded(
            &schema,
            self.runs.until_shutdown(batches),
        )))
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
        let put = self.put(&descriptor, dialect).await?;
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
        let counted = |record_count: i64| DoPutUpdateResult { record_count }.encode_to_vec();
        let app_metadata = match put {
            Put::Table(name, id_column) => {
                let uploaded =
                    uploaded.ok_or_else(|| Status::invalid_argument("the upload has no schema"))?;
                let register = move |session: &Session| {
                    uploads::register(session, &name, id_column.as_deref(), uploaded)
                };
                self.runs.alone(register).await?;
                Vec::new()
            }
            Put::Ingest(asked) => {
                let uploaded =
                    uploaded.ok_or_else(|| Status::invalid_argument("the ingest sent no table"))?;
                let ingest =
                    move |session: &Session| uploads::ingest(session, &asked, Some(uploaded));
                counted(self.runs.alone(ingest).await?)
            }
            Put::Update(statement) => {
                let statement = statement.bound(uploaded);
                let update = move |session: &Session| statement.count(session);
                counted(self.runs.alone(update).await?)
            }
            Put::Bind(handle) => {
                self.runs.bind(&handle, uploaded)?;
                let found = DoPutPreparedStatementResult {
                    prepared_statement_handle: Some(handle.into()),
                };
                found.encode_to_vec()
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
                let asked = flight_sql::prepare(&action.body).map_err(query_status)?;
                let (asked, runs) = (self.sized(asked)?, Arc::clone(&self.runs));
                let prepare = move |session: &Session| {
                    let hold = |statement| runs.prepare(statement);
                    flight_sql::prepared(session, &asked, &dialect, hold)
                };
                Some(Some(planned(&self.session, prepare).await?))
            }
            "ClosePreparedStatement" => {
                let handle = flight_sql::closed(&action.body).map_err(query_status)?;
                self.runs.close(&handle);
                Some(None)
            }
            "CancelFlightInfo" => {
                let asked = CancelFlightInfoRequest::decode(&*action.body).map_err(invalid)?;
                let found = CancelFlightInfoResult::new(self.cancel(asked.info)?);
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
                    result: self.cancel(Some(info))? as i32,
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
                let attached = blocking(&self.session, move |session| {
                    session.attach_database(&name, || source.open())?;
                    Ok(name)
                })
                .await?;
                json(serde_json::json!(attached))
            }
            "schema" => {
                let (sql, dialect) = self.asked_query(&body)?;
                let schema = planned(&self.session, move |session| {
                    let schema = session.schema(&sql, dialect.as_deref(), None)?;
                    let schema = schema.unwrap_or_else(|| Arc::new(Schema::empty()));
                    flight_sql::schema_message(&schema)
                })
                .await?;
                let found = arrow_flight::Result {
                    body: schema.into(),
                };
                return Ok(Response::new(stream::once(async { Ok(found) }).boxed()));
            }
            "explain" => {
                let (sql, dialect) = self.asked_query(&body)?;
                let explained =
                    move |session: &Session| Statement::explained(session, sql, dialect);
                let statement = planned(&self.session, explained).await?;
                let (_, batches) = self.runs.stream(statement).await?;
                let batches: Vec<RecordBatch> = batches.try_collect().await?;
                let mut sections = Vec::new();
                for batch in &batches {
                    let texts = |column: usize| batch.column(column).as_string::<i32>().iter();
                    for (kind, plan) in texts(0).zip(texts(1)) {
                        let (kind, plan) = (kind.unwrap_or_default(), plan.unwrap_or_default());
                        sections.push(format!("{kind}:\n{plan}"));
                    }
                }
                sections.join("\n\n")
            }
            "submit" => {
                let (sql, dialect) = self.asked_query(&body)?;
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
                        let wait = asked["wait_s"].as_f64().unwrap_or(0.0).clamp(0.0, 60.0);
                        let id = asked["id"].as_str().unwrap_or_default();
                        let after = asked["after"].as_u64().unwrap_or(0);
                        (self.queue)
                            .status_after(id, after, Duration::from_secs_f64(wait))
                            .await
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
        let dialect = dialect(&request);
        let descriptor = request.into_inner();
        let command = flight_sql::command(&descriptor.cmd).ok_or_else(lacks)?;
        let (schema, ticket) = match self.statement(&command, dialect)? {
            Some(statement) => {
                let (schema, handle) = self.runs.open(statement).await?;
                (schema, flight_sql::ticket(handle))
            }
            None => {
                let schema = flight_sql::metadata_schema(command).map_err(query_status)?;
                (schema.ok_or_else(lacks)?, descriptor.cmd.to_vec())
            }
        };
        let info = FlightInfo::new()
            .try_with_schema(&plain_schema(&schema))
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
        let dialect = dialect(&request);
        let command = flight_sql::command(&request.into_inner().cmd).ok_or_else(lacks)?;
        let schema = match self.statement(&command, dialect)? {
            Some(statement) => {
                let schema = move |session: &Session| statement.schema(session, false);
                let schema = planned(&self.session, schema).await?;
                schema.unwrap_or_else(|| Arc::new(Schema::empty()))
            }
            None => {
                let schema = flight_sql::metadata_schema(command).map_err(query_status)?;
                schema.ok_or_else(lacks)?
            }
        };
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
const MAX_STATEMENT_BYTES: usize = 1 << 20;

fn machine_memory_bytes() -> Option<usize> {
    let read = |file: &str| std::fs::read_to_string(file).ok();
    let total = read("/proc/meminfo")?.lines().find_map(|line| {
        let kilobytes = line.strip_prefix("MemTotal:")?.trim().strip_suffix("kB")?;
        Some(kilobytes.trim().parse::<usize>().ok()? * 1024)
    })?;
    let granted = read("/sys/fs/cgroup/memory.max").and_then(|bytes| bytes.trim().parse().ok());
    Some(total.min(granted.unwrap_or(total)))
}
const IDLE_SECONDS: f64 = 300.0;
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);
const SHUTDOWN_GRACE: Duration = Duration::from_millis(250);

pub const USAGE: &str = "usage: quail-server --model <model> --device <device> \
[--gpus <n>] [--backend <backend>] [--listen <address>] [--data <directory>] \
[--tls-cert <file> --tls-key <file>] [--idle-timeout <seconds>] \
[--max-statement-bytes <bytes>] [--memory-limit <bytes>]";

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
    let read =
        |file: String| std::fs::read(&file).map_err(|error| format!("cannot read {file}: {error}"));
    let identity = match (take("tls-cert"), take("tls-key")) {
        (Some(certificate), Some(key)) => Some(tonic::transport::Identity::from_pem(
            read(certificate)?,
            read(key)?,
        )),
        (None, None) => None,
        _ => return Err(USAGE.into()),
    };
    let idle = match take("idle-timeout") {
        Some(seconds) => seconds.parse()?,
        None => IDLE_SECONDS,
    };
    if idle <= 0.0 {
        return Err("--idle-timeout takes a positive number of seconds".into());
    }
    let idle = Duration::try_from_secs_f64(idle)?;
    let max_statement_bytes = match take("max-statement-bytes") {
        Some(bytes) => bytes.parse()?,
        None => MAX_STATEMENT_BYTES,
    };
    let memory_limit = match take("memory-limit") {
        Some(limit) => Some(match limit.parse() {
            Ok(bytes) => bytes,
            Err(_) => SessionContext::parse_capacity_limit("--memory-limit", &limit)?,
        }),
        None => machine_memory_bytes().map(|bytes| bytes / 2),
    };
    if !options.is_empty() {
        return Err(USAGE.into());
    }
    let address = listen.parse()?;
    let token = std::env::var("QUAIL_SERVER_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let session = Arc::new(Session::new(&config)?);
    let spill = std::path::Path::new(&data).join(".spill");
    let _ = std::fs::remove_dir_all(&spill);
    std::fs::create_dir_all(&spill)?;
    let spill = spill
        .to_str()
        .ok_or("the --data directory is no UTF-8 path")?;
    session
        .limit_memory(memory_limit, spill)
        .map_err(|error| format!("--memory-limit: {error}"))?;
    let queue = queue::Queue::open(std::path::Path::new(&data), Arc::clone(&session))?;
    let service = QuailService::new(session, Arc::clone(&queue), idle, max_statement_bytes);
    let (runs, stopping) = (Arc::clone(&service.runs), Arc::clone(&queue));
    let reading = Arc::clone(&runs);
    let mut server = tonic::transport::Server::builder();
    let encrypted = identity.is_some();
    if let Some(identity) = identity {
        let tls = tonic::transport::ServerTlsConfig::new().identity(identity);
        server = (server.tls_config(tls))
            .map_err(|error| format!("cannot serve with the certificate and key: {error}"))?;
    }
    println!(
        "Quail Server: {} on {}, at {listen}{}",
        config.model,
        config.device,
        if encrypted { ", with TLS" } else { "" }
    );
    let service = tonic::service::interceptor::InterceptedService::new(
        arrow_flight::flight_service_server::FlightServiceServer::new(service)
            .max_decoding_message_size(MAX_UPLOAD_MESSAGE_BYTES),
        move |request| check_token(token.as_deref(), request),
    );
    let runtime = quail::runtime()?;
    let signalled = Arc::new(std::sync::OnceLock::new());
    let seen = Arc::clone(&signalled);
    let served = runtime.block_on(async {
        let ending = Arc::new(tokio::sync::Notify::new());
        let ended = Arc::clone(&ending);
        let serve = server
            .add_service(service)
            .serve_with_shutdown(address, async move {
                stopped().await;
                let _ = seen.set(std::time::Instant::now());
                stopping.stop();
                runs.stop();
                ended.notify_one();
            });
        let stopped = async {
            ending.notified().await;
            reading.ended(SHUTDOWN_WAIT).await;
            tokio::time::sleep(SHUTDOWN_GRACE).await;
        };
        tokio::select! {
            served = serve => served,
            () = stopped => Ok(()),
        }
    });
    runtime.shutdown_background();
    let waited = signalled
        .get()
        .map_or(Duration::ZERO, |seen| seen.elapsed());
    queue.close(SHUTDOWN_WAIT.saturating_sub(waited));
    Ok(served?)
}

async fn stopped() {
    use tokio::signal::unix::{SignalKind, signal};
    let mut terminate = signal(SignalKind::terminate()).expect("a SIGTERM handler");
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = terminate.recv() => {}
    }
}
