mod flight_sql;
mod polling;
pub mod queue;
mod runs;
mod sessions;
mod statement;
mod uploads;

use std::sync::Arc;
use std::time::Duration;

use arrow::array::RecordBatch;
use arrow::datatypes::{Schema, SchemaRef};
use arrow_flight::decode::FlightRecordBatchStream;
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::sql::server::{DoPutError, FlightSqlService, PeekableFlightDataStream};
use arrow_flight::sql::{
    ActionClosePreparedStatementRequest, ActionCreatePreparedStatementRequest,
    ActionCreatePreparedStatementResult, Any, Command, CommandGetCatalogs, CommandGetDbSchemas,
    CommandGetSqlInfo, CommandGetTableTypes, CommandGetTables, CommandPreparedStatementQuery,
    CommandPreparedStatementUpdate, CommandStatementIngest, CommandStatementQuery,
    CommandStatementUpdate, DoPutPreparedStatementResult, SqlInfo, TicketStatementQuery,
};
use arrow_flight::{
    Action, ActionType, CancelFlightInfoRequest, CancelFlightInfoResult, CancelStatus, FlightData,
    FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest, HandshakeResponse, PollInfo,
    PutResult, SchemaResult, Ticket,
};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, STANDARD_NO_PAD};
use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use prost::Message;
use quail::Session;

use crate::runs::{Rows, Runs};
use crate::sessions::Sessions;
use crate::statement::Statement;
use crate::uploads::{Uploaded, Uploads};
use tonic::{Request, Response, Status, Streaming};

type Sent<T> = Result<Response<BoxStream<'static, Result<T, Status>>>, Status>;
type Described = Result<Response<FlightInfo>, Status>;

pub struct QuailService {
    sessions: Sessions,
    queue: Arc<queue::Queue>,
    runs: Arc<Runs>,
    uploads: Arc<Uploads>,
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
    fn new(session: Arc<Session>, queue: Arc<queue::Queue>, runs: Arc<Runs>) -> Self {
        QuailService {
            runs,
            sessions: Sessions::new(session),
            queue,
            uploads: Arc::default(),
        }
    }

    async fn opened(&self, statement: Statement, request: Request<FlightDescriptor>) -> Described {
        let (schema, handle) = self.runs.open(statement).await?;
        described(&schema, flight_sql::ticket(handle), request)
    }

    fn metadata_info(&self, asked: Command, request: Request<FlightDescriptor>) -> Described {
        let ticket = request.get_ref().cmd.to_vec();
        let schema = flight_sql::metadata_schema(asked).map_err(query_status)?;
        described(&schema, ticket, request)
    }

    async fn metadata(&self, asked: Command, request: Request<Ticket>) -> Sent<FlightData> {
        let metadata = move |session: &Session| flight_sql::metadata(session, asked);
        let batch = blocking(&self.sessions.of(&request)?, metadata).await?;
        sent((batch.schema(), stream::once(async { Ok(batch) }).boxed()))
    }

    async fn updated(&self, statement: Statement) -> Result<i64, Status> {
        self.runs.count(statement).await
    }

    async fn polled(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<PollInfo>, Status> {
        let (dialect, timeout_s) = (dialect(&request), timeout_s(&request)?);
        let session = self.sessions.of(&request)?;
        let asked = request.into_inner();
        let (id, after) = match names(&asked)[..] {
            [SUBMISSION, id, AFTER, after] => {
                let after = after.parse().map_err(|_| no_submission(id))?;
                (id.to_string(), Some(after))
            }
            _ => {
                let asked = Any::decode(&*asked.cmd).ok();
                let asked = asked.and_then(|asked| Command::try_from(asked).ok());
                let statement = match asked {
                    Some(Command::CommandStatementQuery(asked)) => {
                        Statement::new(&session, asked.query, dialect)
                    }
                    Some(Command::CommandPreparedStatementQuery(asked)) => {
                        self.runs.prepared(&asked.prepared_statement_handle)?
                    }
                    _ => return Err(Status::unimplemented("a poll takes a SQL query")),
                };
                let (session, sql, dialect) = statement.into_submission()?;
                let id = self
                    .queue
                    .submit(session, &sql, dialect, timeout_s)
                    .map_err(Status::invalid_argument)?;
                (id, None)
            }
        };
        let status = self.submission(&id, after.unwrap_or(0)).await?;
        if let (Some(_), Some(ended)) = (after, ended_without_rows(&status)) {
            return Err(ended);
        }
        let found = PollInfo::new().with_info(submission_info(&id, &status));
        Ok(Response::new(match status["state"] == "succeeded" {
            true => found,
            false => {
                let revision = status["revision"].to_string();
                found.with_descriptor(submission_path(&[&id, AFTER, &revision]))
            }
        }))
    }

    pub(crate) async fn described_schema(
        &self,
        request: Request<FlightDescriptor>,
    ) -> Result<Response<SchemaResult>, Status> {
        let session = self.sessions.of(&request)?;
        let dialect = dialect(&request);
        let descriptor = request.into_inner();
        let statement = match names(&descriptor)[..] {
            [QUERY, sql] => Statement::new(&session, sql.to_string(), dialect),
            _ => {
                let asked = Any::decode(&*descriptor.cmd).ok();
                let asked = asked.and_then(|asked| Command::try_from(asked).ok());
                match asked {
                    Some(Command::CommandStatementQuery(asked)) => {
                        Statement::new(&session, asked.query, dialect)
                    }
                    Some(Command::CommandPreparedStatementQuery(asked)) => {
                        self.runs.prepared(&asked.prepared_statement_handle)?
                    }
                    _ => {
                        return Err(Status::unimplemented(
                            "the server lacks the Flight SQL command",
                        ));
                    }
                }
            }
        };
        let schema = self
            .runs
            .schema(&statement)
            .await?
            .unwrap_or_else(|| Arc::new(Schema::empty()));
        let bytes = flight_sql::schema_message(&schema).map_err(query_status)?;
        Ok(Response::new(SchemaResult {
            schema: bytes.into(),
        }))
    }

    async fn submission(&self, id: &str, after: u64) -> Result<serde_json::Value, Status> {
        let (queue, id) = (Arc::clone(&self.queue), id.to_string());
        let status = move || {
            let status = queue.status_after(&id, after, POLL_WAIT);
            status.ok_or_else(|| no_submission(&id))
        };
        (tokio::task::spawn_blocking(status).await)
            .map_err(|error| Status::internal(error.to_string()))?
    }

    async fn finished(&self, id: &str) -> Result<(), Status> {
        let mut after = 0;
        loop {
            let status = self.submission(id, after).await?;
            if let Some(ended) = ended_without_rows(&status) {
                return Err(ended);
            }
            if status["state"] == "succeeded" {
                return Ok(());
            }
            after = status["revision"].as_u64().unwrap_or(after);
        }
    }

    fn cancel(&self, info: Option<FlightInfo>) -> Result<CancelStatus, Status> {
        let submitted = (info.as_ref()).and_then(|info| info.flight_descriptor.as_ref());
        if let Some([SUBMISSION, id, ..]) = submitted.map(names).as_deref() {
            return (self.queue.cancel(id)).ok_or_else(|| no_submission(id));
        }
        let ticket = info
            .and_then(|info| info.endpoint.into_iter().next())
            .and_then(|endpoint| endpoint.ticket);
        let ticket = ticket.and_then(|ticket| Any::decode(&*ticket.ticket).ok());
        match ticket.and_then(|ticket| ticket.unpack::<TicketStatementQuery>().ok().flatten()) {
            Some(ticket) => self.runs.cancel(&ticket.statement_handle),
            None => Ok(CancelStatus::NotCancellable),
        }
    }
}

fn client_code(message: &str) -> Option<tonic::Code> {
    let message = message.trim_end_matches('.');
    if message.ends_with("already exists") {
        return Some(tonic::Code::AlreadyExists);
    }
    if message.ends_with("doesn't exist") {
        return Some(tonic::Code::NotFound);
    }
    message
        .contains("does not support")
        .then_some(tonic::Code::InvalidArgument)
}

pub(crate) fn query_status(error: DataFusionError) -> Status {
    let text = error.to_string();
    let root = error.find_root();
    if let DataFusionError::Execution(message) = root
        && let Some(code) = client_code(message)
    {
        return Status::new(code, text);
    }
    match root {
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
    let pair = STANDARD
        .decode(sent)
        .or_else(|_| STANDARD_NO_PAD.decode(sent))
        .ok()?;
    let (_, password) = std::str::from_utf8(&pair).ok()?.split_once(':')?;
    Some(password.to_string())
}

fn dialect<T>(request: &Request<T>) -> String {
    let sent = request.metadata().get(flight_sql::DIALECT_HEADER);
    let sent = sent.and_then(|sent| sent.to_str().ok());
    sent.unwrap_or(flight_sql::DIALECT).to_string()
}

fn id_column<T>(request: &Request<T>) -> Result<Option<String>, Status> {
    let Some(sent) = request.metadata().get(flight_sql::ID_COLUMN_HEADER) else {
        return Ok(None);
    };
    let name = percent_encoding::percent_decode(sent.as_bytes()).decode_utf8();
    let name = name.map_err(|_| Status::invalid_argument("the id column is not UTF-8 text"))?;
    Ok(Some(name.into_owned()))
}

fn timeout_s<T>(request: &Request<T>) -> Result<Option<f64>, Status> {
    let Some(sent) = request.metadata().get(flight_sql::TIMEOUT_HEADER) else {
        return Ok(None);
    };
    let seconds = sent.to_str().ok().and_then(|sent| sent.parse().ok());
    seconds
        .filter(|seconds| Duration::try_from_secs_f64(*seconds).is_ok())
        .map(Some)
        .ok_or_else(|| Status::invalid_argument("the timeout is no number of seconds"))
}

fn names(descriptor: &FlightDescriptor) -> Vec<&str> {
    descriptor.path.iter().map(String::as_str).collect()
}

fn no_submission(id: &str) -> Status {
    Status::not_found(format!("no submission {id}"))
}

fn ended_without_rows(status: &serde_json::Value) -> Option<Status> {
    let text = |name: &str| status[name].as_str().unwrap_or_default();
    let ended = format!("the submission {} ended: {}", text("id"), text("error"));
    match text("state") {
        "failed" => Some(Status::internal(ended)),
        "cancelled" => Some(Status::cancelled(ended)),
        _ => None,
    }
}

fn submission_path(names: &[&str]) -> FlightDescriptor {
    let path = [&[SUBMISSION], names].concat();
    FlightDescriptor::new_path(path.into_iter().map(str::to_string).collect())
}

fn submission_info(id: &str, status: &serde_json::Value) -> FlightInfo {
    saved_info(submission_path(&[id]), id.to_string()).with_app_metadata(status.to_string())
}

fn saved_info(descriptor: FlightDescriptor, saved: String) -> FlightInfo {
    let ticket = Any {
        type_url: SUBMISSION.to_string(),
        value: saved.into_bytes().into(),
    };
    let endpoint = FlightEndpoint::new().with_ticket(Ticket::new(ticket.encode_to_vec()));
    FlightInfo::new()
        .with_descriptor(descriptor)
        .with_endpoint(endpoint)
}

const ACTIONS: [(&str, &str); 5] = [
    (
        "CloseSession",
        "Drop the temporary tables of the client's session",
    ),
    (
        "CancelFlightInfo",
        "Stop a query; the body is a CancelFlightInfoRequest",
    ),
    (
        "answers",
        "Return a run's answer events; the body is JSON with id, after, limit",
    ),
    (
        "report",
        "Return each region's report of a submission, by id",
    ),
    ("list", "Return every submission"),
];

fn text(bytes: &[u8], what: &str) -> Result<String, Status> {
    String::from_utf8(bytes.to_vec())
        .map_err(|_| Status::invalid_argument(format!("{what} is not UTF-8 text")))
}

fn described(schema: &SchemaRef, ticket: Vec<u8>, request: Request<FlightDescriptor>) -> Described {
    let info = FlightInfo::new()
        .try_with_schema(schema)
        .map_err(|error| Status::internal(error.to_string()))?
        .with_descriptor(request.into_inner())
        .with_endpoint(FlightEndpoint::new().with_ticket(Ticket::new(ticket)));
    Ok(Response::new(info))
}

fn sent((schema, batches): (SchemaRef, Rows)) -> Sent<FlightData> {
    let rows = FlightDataEncoderBuilder::new()
        .with_schema(schema)
        .build(batches);
    Ok(Response::new(rows.map_err(Status::from).boxed()))
}

fn acted(body: Vec<u8>) -> Sent<arrow_flight::Result> {
    let found = arrow_flight::Result { body: body.into() };
    Ok(Response::new(stream::once(async { Ok(found) }).boxed()))
}

async fn uploaded(request: Request<PeekableFlightDataStream>) -> Result<Option<Uploaded>, Status> {
    let messages = (request.into_inner())
        .try_filter(|message| std::future::ready(!message.data_header.is_empty()))
        .map_err(FlightError::from);
    let mut decoded = FlightRecordBatchStream::new_from_flight_data(messages);
    let mut batches: Vec<RecordBatch> = Vec::new();
    while let Some(batch) = decoded.try_next().await.map_err(Status::from)? {
        batches.push(batch);
    }
    Ok(decoded.schema().cloned().map(|schema| (schema, batches)))
}

#[tonic::async_trait]
impl FlightSqlService for QuailService {
    type FlightService = Self;

    async fn do_handshake(
        &self,
        request: Request<Streaming<HandshakeRequest>>,
    ) -> Sent<HandshakeResponse> {
        let token = sent_token(&request).unwrap_or_default();
        let bearer = (format!("Bearer {token}").parse())
            .map_err(|_| Status::invalid_argument("the token is no header value"))?;
        let found = HandshakeResponse {
            protocol_version: 0,
            payload: token.into_bytes().into(),
        };
        let mut response = Response::new(stream::once(async { Ok(found) }).boxed());
        response.metadata_mut().insert("authorization", bearer);
        Ok(response)
    }

    async fn get_flight_info_statement(
        &self,
        asked: CommandStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Described {
        let session = self.sessions.of(&request)?;
        let statement = Statement::new(&session, asked.query, dialect(&request));
        self.opened(statement, request).await
    }

    async fn get_flight_info_prepared_statement(
        &self,
        asked: CommandPreparedStatementQuery,
        request: Request<FlightDescriptor>,
    ) -> Described {
        let statement = self.runs.prepared(&asked.prepared_statement_handle)?;
        self.opened(statement, request).await
    }

    async fn get_flight_info_fallback(
        &self,
        _asked: Command,
        request: Request<FlightDescriptor>,
    ) -> Described {
        let descriptor = request.into_inner();
        let info = match names(&descriptor)[..] {
            [SUBMISSION, id] => submission_info(id, &self.submission(id, 0).await?),
            [SUBMISSION, id, index] => {
                let saved = format!("{id}/{index}");
                saved_info(descriptor, saved)
            }
            _ => {
                return Err(Status::unimplemented(
                    "the server lacks the Flight SQL command",
                ));
            }
        };
        Ok(Response::new(info))
    }

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        sent(self.runs.read(&ticket.statement_handle).await?)
    }

    async fn do_get_fallback(&self, request: Request<Ticket>, asked: Any) -> Sent<FlightData> {
        let unknown = || Status::invalid_argument("the server made no such ticket");
        if asked.type_url == QUERY {
            let sql = text(&asked.value, "the query")?;
            let session = self.sessions.of(&request)?;
            let statement = Statement::new(&session, sql, dialect(&request));
            return sent(self.runs.direct(statement).await?);
        }
        if asked.type_url != SUBMISSION {
            return Err(unknown());
        }
        let ticket = text(&asked.value, "the ticket")?;
        let saved = match ticket.split_once('/') {
            Some((id, index)) => {
                let index = index.parse().map_err(|_| unknown())?;
                self.queue.table(id, index)
            }
            None => {
                self.finished(&ticket).await?;
                self.queue.rows(&ticket)
            }
        };
        let (schema, batches) = saved.map_err(Status::not_found)?;
        sent((schema, stream::iter(batches.into_iter().map(Ok)).boxed()))
    }

    async fn get_flight_info_catalogs(
        &self,
        asked: CommandGetCatalogs,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetCatalogs(asked), request)
    }

    async fn do_get_catalogs(
        &self,
        asked: CommandGetCatalogs,
        request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetCatalogs(asked), request)
            .await
    }

    async fn get_flight_info_schemas(
        &self,
        asked: CommandGetDbSchemas,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetDbSchemas(asked), request)
    }

    async fn do_get_schemas(
        &self,
        asked: CommandGetDbSchemas,
        request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetDbSchemas(asked), request)
            .await
    }

    async fn get_flight_info_tables(
        &self,
        asked: CommandGetTables,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetTables(asked), request)
    }

    async fn do_get_tables(
        &self,
        asked: CommandGetTables,
        request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetTables(asked), request)
            .await
    }

    async fn get_flight_info_table_types(
        &self,
        asked: CommandGetTableTypes,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetTableTypes(asked), request)
    }

    async fn do_get_table_types(
        &self,
        asked: CommandGetTableTypes,
        request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetTableTypes(asked), request)
            .await
    }

    async fn get_flight_info_sql_info(
        &self,
        asked: CommandGetSqlInfo,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetSqlInfo(asked), request)
    }

    async fn do_get_sql_info(
        &self,
        asked: CommandGetSqlInfo,
        request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetSqlInfo(asked), request)
            .await
    }

    async fn do_put_statement_update(
        &self,
        asked: CommandStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let session = self.sessions.of(&request)?;
        let statement = Statement::new(&session, asked.query, dialect(&request));
        self.updated(statement).await
    }

    async fn do_put_prepared_statement_update(
        &self,
        asked: CommandPreparedStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let statement = self.runs.prepared(&asked.prepared_statement_handle)?;
        self.updated(statement.bound(uploaded(request).await?))
            .await
    }

    async fn do_put_prepared_statement_query(
        &self,
        asked: CommandPreparedStatementQuery,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<DoPutPreparedStatementResult, Status> {
        let handle = asked.prepared_statement_handle;
        self.runs.bind(&handle, uploaded(request).await?)?;
        Ok(DoPutPreparedStatementResult {
            prepared_statement_handle: Some(handle),
        })
    }

    async fn do_put_statement_ingest(
        &self,
        asked: CommandStatementIngest,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let id_column = id_column(&request)?;
        let session = match asked.temporary {
            true => self.sessions.of(&request)?,
            false => self.sessions.shared(),
        };
        let (checked, checked_column) = (asked.clone(), id_column.clone());
        let check =
            move |session: &Session| Uploads::check(session, &checked, checked_column.as_deref());
        blocking(&session, check).await?;
        let rows = (uploaded(request).await?)
            .ok_or_else(|| Status::invalid_argument("the ingest sent no table"))?;
        let uploads = Arc::clone(&self.uploads);
        let ingest = move |session: &Session| uploads.ingest(session, &asked, id_column, rows);
        blocking(&session, ingest).await
    }

    async fn do_put_error_callback(
        &self,
        _request: Request<PeekableFlightDataStream>,
        error: DoPutError,
    ) -> Sent<PutResult> {
        Err(Status::invalid_argument(match error {
            DoPutError::MissingCommand => "the upload is empty",
            DoPutError::MissingFlightDescriptor => "the upload has no descriptor",
        }))
    }

    async fn do_action_create_prepared_statement(
        &self,
        asked: ActionCreatePreparedStatementRequest,
        request: Request<Action>,
    ) -> Result<ActionCreatePreparedStatementResult, Status> {
        let (dialect, runs) = (dialect(&request), Arc::clone(&self.runs));
        let session = self.sessions.of(&request)?;
        let prepare = move || {
            let hold = |statement| runs.prepare(statement);
            flight_sql::prepared(&session, &asked.query, &dialect, hold)
        };
        (tokio::task::spawn_blocking(prepare).await)
            .map_err(|error| Status::internal(error.to_string()))?
            .map_err(query_status)
    }

    async fn do_action_close_prepared_statement(
        &self,
        asked: ActionClosePreparedStatementRequest,
        _request: Request<Action>,
    ) -> Result<(), Status> {
        self.runs.close(&asked.prepared_statement_handle);
        Ok(())
    }

    async fn list_custom_actions(&self) -> Option<Vec<Result<ActionType, Status>>> {
        let actions = ACTIONS.iter().map(|(name, description)| {
            Ok(ActionType {
                r#type: name.to_string(),
                description: description.to_string(),
            })
        });
        Some(actions.collect())
    }

    async fn do_action_fallback(&self, request: Request<Action>) -> Sent<arrow_flight::Result> {
        if request.get_ref().r#type == "CloseSession" {
            self.sessions.close(&request)?;
            return acted(SESSION_CLOSED.to_vec());
        }
        let action = request.into_inner();
        if action.r#type == "CancelFlightInfo" {
            let asked = CancelFlightInfoRequest::decode(&*action.body)
                .map_err(|error| Status::invalid_argument(error.to_string()))?;
            let found = CancelFlightInfoResult::new(self.cancel(asked.info)?);
            return acted(found.encode_to_vec());
        }
        let body = text(&action.body, "the action's body")?;
        let json = |value: serde_json::Value| value.to_string();
        let answer = match action.r#type.as_str() {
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
            "list" => json(serde_json::json!(self.queue.list())),
            other => {
                return Err(Status::unimplemented(format!(
                    "unknown action {other}; the server has {}",
                    ACTIONS.map(|(name, _)| name).join(", ")
                )));
            }
        };
        acted(answer.into_bytes())
    }

    async fn register_sql_info(&self, _id: i32, _info: &SqlInfo) {}
}

const QUERY: &str = "query";
const SUBMISSION: &str = "submission";
const SESSION_CLOSED: [u8; 2] = [0x08, 0x01];
const AFTER: &str = "after";
const MAX_MESSAGE_BYTES: usize = 1 << 30;
const IDLE_SECONDS: f64 = 300.0;
const POLL_WAIT: Duration = Duration::from_secs(1);
const KEEPALIVE: Duration = Duration::from_secs(30);
const SHUTDOWN_WAIT: Duration = Duration::from_secs(5);

pub const USAGE: &str = "usage: quail-server --model <model> --device <device> \
[--gpus <n>] [--backend <backend>] [--listen <address>] [--data <directory>] \
[--tls-cert <file> --tls-key <file>] [--idle-timeout <seconds>]";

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
    if idle.is_nan() || idle <= 0.0 {
        return Err("--idle-timeout takes a positive number of seconds".into());
    }
    let idle = Duration::try_from_secs_f64(idle)?;
    if !options.is_empty() {
        return Err(USAGE.into());
    }
    let address = listen.parse()?;
    let token = std::env::var("QUAIL_SERVER_TOKEN")
        .ok()
        .filter(|token| !token.is_empty());
    let session = Arc::new(Session::new(&config)?);
    quail_database::configure(session.context());
    let queue = queue::Queue::open(std::path::Path::new(&data), Arc::clone(&session))?;
    let runs = Runs::new(Arc::clone(&session), Arc::clone(&queue), idle);
    let runs = Arc::new(runs);
    let service = QuailService::new(session, Arc::clone(&queue), Arc::clone(&runs));
    let mut server = tonic::transport::Server::builder().http2_keepalive_interval(Some(KEEPALIVE));
    let encrypted = identity.is_some();
    if let Some(identity) = identity {
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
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
        arrow_flight::flight_service_server::FlightServiceServer::new(polling::Polling(service))
            .max_decoding_message_size(MAX_MESSAGE_BYTES),
        move |request| check_token(token.as_deref(), request),
    );
    let runtime = quail::runtime()?;
    let served = runtime.block_on(async {
        let ending = Arc::new(tokio::sync::Notify::new());
        let ended = Arc::clone(&ending);
        let serve = server
            .add_service(service)
            .serve_with_shutdown(address, async move {
                stopped().await;
                runs.stop();
                ended.notify_one();
            });
        tokio::select! {
            served = serve => served,
            _ = async { ending.notified().await; tokio::time::sleep(SHUTDOWN_WAIT).await } => Ok(()),
        }
    });
    runtime.shutdown_background();
    queue.close();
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
