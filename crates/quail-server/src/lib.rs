mod flight_sql;
pub mod queue;
mod runs;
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
    ActionCancelQueryRequest, ActionCancelQueryResult, ActionClosePreparedStatementRequest,
    ActionCreatePreparedStatementRequest, ActionCreatePreparedStatementResult, Any, Command,
    CommandGetCatalogs, CommandGetCrossReference, CommandGetDbSchemas, CommandGetExportedKeys,
    CommandGetImportedKeys, CommandGetPrimaryKeys, CommandGetSqlInfo, CommandGetTableTypes,
    CommandGetTables, CommandGetXdbcTypeInfo, CommandPreparedStatementQuery,
    CommandPreparedStatementUpdate, CommandStatementIngest, CommandStatementQuery,
    CommandStatementUpdate, DoPutPreparedStatementResult, SqlInfo, TicketStatementQuery,
};
use arrow_flight::{
    Action, ActionType, CancelFlightInfoRequest, CancelFlightInfoResult, CancelStatus, FlightData,
    FlightDescriptor, FlightEndpoint, FlightInfo, HandshakeRequest, HandshakeResponse, PutResult,
    Ticket,
};
use base64::Engine;
use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use prost::Message;
use quail::Session;

use crate::runs::{Rows, Runs};
use crate::statement::Statement;
use crate::uploads::{Uploaded, Uploads};
use tonic::{Request, Response, Status, Streaming};

type Sent<T> = Result<Response<BoxStream<'static, Result<T, Status>>>, Status>;
type Described = Result<Response<FlightInfo>, Status>;

pub struct QuailService {
    session: Arc<Session>,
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
    pub fn new(session: Arc<Session>, queue: Arc<queue::Queue>, idle: Duration) -> Self {
        let runs = Runs::new(Arc::clone(&session), Arc::clone(&queue), idle);
        QuailService {
            runs: Arc::new(runs),
            session,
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

    async fn metadata(&self, asked: Command) -> Sent<FlightData> {
        let metadata = move |session: &Session| flight_sql::metadata(session, asked);
        let batch = blocking(&self.session, metadata).await?;
        sent((batch.schema(), stream::once(async { Ok(batch) }).boxed()))
    }

    async fn updated(&self, statement: Statement) -> Result<i64, Status> {
        let update = move |session: &Session| {
            statement.check_bound(session)?;
            statement.count(session)
        };
        self.runs.alone(update).await
    }

    fn cancel(&self, info: Option<FlightInfo>) -> Result<CancelStatus, Status> {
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

const ACTIONS: [(&str, &str); 13] = [
    (
        "CancelFlightInfo",
        "Stop a Flight SQL statement; the body is a CancelFlightInfoRequest",
    ),
    (
        "SetSessionOptions",
        "Choose the catalog datafusion and the schema public, the only ones of the shared session",
    ),
    (
        "GetSessionOptions",
        "Return the session's catalog and schema",
    ),
    ("CloseSession", "End a client's session"),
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
        let statement = Statement::new(asked.query, Some(dialect(&request)));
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

    async fn do_get_statement(
        &self,
        ticket: TicketStatementQuery,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        sent(self.runs.read(&ticket.statement_handle).await?)
    }

    async fn do_get_fallback(&self, _request: Request<Ticket>, asked: Any) -> Sent<FlightData> {
        if asked.type_url != SUBMISSION_TICKET {
            return Err(Status::invalid_argument("the server made no such ticket"));
        }
        let ticket: serde_json::Value = serde_json::from_slice(&asked.value)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        let id = ticket["query_id"].as_str().unwrap_or_default();
        if ticket["stream"].as_bool() == Some(true) {
            return sent(self.runs.submission(id.to_string()).await?);
        }
        let saved = match ticket["table"].as_u64() {
            Some(index) => self.queue.table(id, index as usize),
            None => self.queue.rows(id),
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
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetCatalogs(asked)).await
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
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetDbSchemas(asked)).await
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
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetTables(asked)).await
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
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetTableTypes(asked)).await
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
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetSqlInfo(asked)).await
    }

    async fn get_flight_info_primary_keys(
        &self,
        asked: CommandGetPrimaryKeys,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetPrimaryKeys(asked), request)
    }

    async fn do_get_primary_keys(
        &self,
        asked: CommandGetPrimaryKeys,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetPrimaryKeys(asked)).await
    }

    async fn get_flight_info_exported_keys(
        &self,
        asked: CommandGetExportedKeys,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetExportedKeys(asked), request)
    }

    async fn do_get_exported_keys(
        &self,
        asked: CommandGetExportedKeys,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetExportedKeys(asked)).await
    }

    async fn get_flight_info_imported_keys(
        &self,
        asked: CommandGetImportedKeys,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetImportedKeys(asked), request)
    }

    async fn do_get_imported_keys(
        &self,
        asked: CommandGetImportedKeys,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetImportedKeys(asked)).await
    }

    async fn get_flight_info_cross_reference(
        &self,
        asked: CommandGetCrossReference,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetCrossReference(asked), request)
    }

    async fn do_get_cross_reference(
        &self,
        asked: CommandGetCrossReference,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetCrossReference(asked))
            .await
    }

    async fn get_flight_info_xdbc_type_info(
        &self,
        asked: CommandGetXdbcTypeInfo,
        request: Request<FlightDescriptor>,
    ) -> Described {
        self.metadata_info(Command::CommandGetXdbcTypeInfo(asked), request)
    }

    async fn do_get_xdbc_type_info(
        &self,
        asked: CommandGetXdbcTypeInfo,
        _request: Request<Ticket>,
    ) -> Sent<FlightData> {
        self.metadata(Command::CommandGetXdbcTypeInfo(asked)).await
    }

    async fn do_put_statement_update(
        &self,
        asked: CommandStatementUpdate,
        request: Request<PeekableFlightDataStream>,
    ) -> Result<i64, Status> {
        let statement = Statement::new(asked.query, Some(dialect(&request)));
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
        let checked = asked.clone();
        let check = move |session: &Session| Uploads::check(session, &checked);
        blocking(&self.session, check).await?;
        let rows = (uploaded(request).await?)
            .ok_or_else(|| Status::invalid_argument("the ingest sent no table"))?;
        let uploads = Arc::clone(&self.uploads);
        let ingest = move |session: &Session| uploads.ingest(session, &asked, rows);
        blocking(&self.session, ingest).await
    }

    async fn do_put_fallback(
        &self,
        mut request: Request<PeekableFlightDataStream>,
        _asked: Any,
    ) -> Sent<PutResult> {
        let first = std::pin::Pin::new(request.get_mut()).peek().await.cloned();
        let descriptor = first.transpose()?.and_then(|first| first.flight_descriptor);
        let path = descriptor.unwrap_or_default().path;
        let [name, id_column @ ..] = path.as_slice() else {
            return Err(Status::invalid_argument(
                "an upload's descriptor path names its table",
            ));
        };
        let (name, id_column) = (name.clone(), id_column.first().cloned());
        let rows = (uploaded(request).await?)
            .ok_or_else(|| Status::invalid_argument("the upload has no schema"))?;
        let uploads = Arc::clone(&self.uploads);
        let register =
            move |session: &Session| uploads.register(session, &name, id_column.as_deref(), rows);
        blocking(&self.session, register).await?;
        Ok(Response::new(
            stream::once(async { Ok(PutResult::default()) }).boxed(),
        ))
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
        let prepare = move |session: &Session| {
            let hold = |statement| runs.prepare(statement);
            flight_sql::prepared(session, &asked.query, &dialect, hold)
        };
        blocking(&self.session, prepare).await
    }

    async fn do_action_close_prepared_statement(
        &self,
        asked: ActionClosePreparedStatementRequest,
        _request: Request<Action>,
    ) -> Result<(), Status> {
        self.runs.close(&asked.prepared_statement_handle);
        Ok(())
    }

    async fn do_action_cancel_query(
        &self,
        asked: ActionCancelQueryRequest,
        _request: Request<Action>,
    ) -> Result<ActionCancelQueryResult, Status> {
        let info = FlightInfo::decode(&*asked.info)
            .map_err(|error| Status::invalid_argument(error.to_string()))?;
        Ok(ActionCancelQueryResult {
            result: self.cancel(Some(info))? as i32,
        })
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
        let action = request.into_inner();
        match action.r#type.as_str() {
            "CancelFlightInfo" => {
                let asked = CancelFlightInfoRequest::decode(&*action.body)
                    .map_err(|error| Status::invalid_argument(error.to_string()))?;
                let found = CancelFlightInfoResult::new(self.cancel(asked.info)?);
                return acted(found.encode_to_vec());
            }
            "SetSessionOptions" => {
                let refused = flight_sql::set_session_options(&action.body);
                return acted(refused.map_err(query_status)?);
            }
            "GetSessionOptions" => return acted(flight_sql::session_options()),
            "CloseSession" => return acted(flight_sql::closed_session()),
            _ => {}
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
                    let (tables, schemas) = source.open()?;
                    session.attach_database(&name, tables, schemas)?;
                    Ok(name)
                })
                .await?;
                json(serde_json::json!(attached))
            }
            "schema" => {
                let (sql, dialect) = asked_query(&body)?;
                let schema = blocking(&self.session, move |session| {
                    let schema = session.schema(&sql, dialect.as_deref(), &[])?;
                    let schema = schema.unwrap_or_else(|| Arc::new(Schema::empty()));
                    flight_sql::schema_message(&schema)
                })
                .await?;
                return acted(schema);
            }
            "explain" => {
                let (sql, dialect) = asked_query(&body)?;
                blocking(&self.session, move |session| {
                    let rows = session.explain(&sql, dialect.as_deref(), &[], false)?;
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
        acted(answer.into_bytes())
    }

    async fn register_sql_info(&self, _id: i32, _info: &SqlInfo) {}
}

const SUBMISSION_TICKET: &str = "quail/submission";
const MAX_UPLOAD_MESSAGE_BYTES: usize = 1 << 30;
const IDLE_SECONDS: f64 = 300.0;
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
    let queue = queue::Queue::open(std::path::Path::new(&data), Arc::clone(&session))?;
    let service = QuailService::new(session, Arc::clone(&queue), idle);
    let runs = Arc::clone(&service.runs);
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
