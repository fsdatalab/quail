use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};

use adbc_core::error::Status;
use adbc_core::options::{AdbcVersion, InfoCode, OptionConnection, OptionDatabase, OptionValue};
use adbc_core::{
    Connection as _, Database as _, Driver as _, LOAD_FLAG_DEFAULT, Optionable as _, Statement as _,
};
use adbc_driver_manager::{ManagedConnection, ManagedDatabase, ManagedDriver};
use arrow::array::{
    Array, ArrayRef, AsArray, BinaryArray, Float64Array, Int64Array, RecordBatch, StringArray,
};
use arrow::compute::{BatchCoalescer, CastOptions, cast_with_options};
use arrow::datatypes::{
    ArrowNativeTypeOp, ArrowPrimitiveType, DataType, Date32Type, Decimal128Type, Field, Int32Type,
    Int64Type, Schema, SchemaRef, TimeUnit, TimestampMicrosecondType, UInt32Type,
};
use arrow::error::ArrowError;
use arrow::util::display::{FormatOptions, array_value_to_string};
use arrow_odbc::arrow_schema_from;
use arrow_odbc::odbc_api::buffers::{AnyColumnBufferSlice, BufferDesc, ColumnarDynBuffer};
use arrow_odbc::odbc_api::{self, Connection, Cursor as _, ResultSetMetadata};
use async_trait::async_trait;
use datafusion::catalog::{CatalogProvider, SchemaProvider, Session, TableProvider};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    Column, DataFusionError, Result, TableReference, exec_datafusion_err, exec_err, plan_err,
};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::expr::InList;
use datafusion::logical_expr::{
    BinaryExpr, Expr, LogicalPlanBuilder, LogicalTableSource, Operator,
    TableProviderFilterPushDown, TableType,
};
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::limit::LimitStream;
use datafusion::physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet, MetricsSet};
use datafusion::physical_plan::stream::{
    RecordBatchReceiverStreamBuilder, RecordBatchStreamAdapter,
};
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion::sql::sqlparser::ast::Ident;
use datafusion::sql::unparser::Unparser;
use datafusion::sql::unparser::dialect::{DefaultDialect, Dialect};
use datafusion_table_providers_adbc::conn::AdbcDbConnection;
use datafusion_table_providers_adbc::pool::{ADBCPool, AdbcConnectionPoolBuilder};
use datafusion_table_providers_common::arrow_bridge::arrow60::array::{Array as _, AsArray as _};
use datafusion_table_providers_common::arrow_bridge::schema_from_60;
use datafusion_table_providers_common::sql::db_connection_pool::dbconnection::{
    GenericError, SyncDbConnection as _,
};
use datafusion_table_providers_odbc::{
    conn::{ODBCConnection, ODBCDbConnectionPool},
    pool::ODBCPool,
};
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt, lock::OwnedMutexGuard};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use tokio::task::spawn_blocking;

const SHORTEST_SECRET_BYTES: usize = 4;
const BACKTICK_VENDORS: [&str; 4] = ["MySQL", "MariaDB", "BigQuery", "Databricks"];
const PUSHED_FILTER_NODES: usize = 1000;
const ODBC_CONNECTION_STRING_BYTES: usize = i16::MAX as usize;
const ODBC_VALUE_BYTES: usize = 1 << 20;
const ODBC_TRANSIT_BYTES: usize = 16 << 20;
const ODBC_TEXT_BYTES: usize = 64;
const ADBC_POOL_CONNECTIONS: u32 = 1024;
const SQLITE_SAMPLE_ROWS: usize = 1024;
const POSTGRESQL_EPOCH_DAYS: i32 = 10_957;
const POSTGRESQL_EPOCH_MICROSECONDS: i64 = 946_684_800_000_000;
const YEAR: &str = "quail:year";
const REJECTED_STATES: [&str; 3] = ["22", "42", "HY000"];
const STRICT: CastOptions<'static> = CastOptions {
    safe: false,
    format_options: FormatOptions::new(),
};

type AdbcPool = ADBCPool<ManagedDatabase>;
type OdbcPool = ODBCDbConnectionPool<'static>;
type Driven<T> = std::result::Result<T, GenericError>;

#[derive(Deserialize)]
#[serde(remote = "Self")]
pub struct Source {
    connection_string: Option<String>,
    uri: Option<String>,
    driver: Option<String>,
    db_kwargs: Option<HashMap<String, String>>,
}

impl<'de> Deserialize<'de> for Source {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        Self::deserialize(deserializer).map_err(|_| {
            D::Error::custom(
                "An attached database takes text for connection_string, uri, driver, and each \
                 value of db_kwargs",
            )
        })
    }
}

impl Source {
    pub fn open(self) -> Result<(Arc<dyn SchemaProvider>, Arc<dyn CatalogProvider>)> {
        let adbc = self.uri.is_some() || self.driver.is_some();
        let database = match (self.connection_string, adbc, self.db_kwargs) {
            (Some(connection_string), false, None) => Database::odbc(connection_string)?,
            (None, true, db_kwargs) => {
                Database::adbc(self.uri, self.driver, db_kwargs.unwrap_or_default())?
            }
            (connection_string, ..) => {
                return plan_err!(
                    "An attached database is an ODBC connection_string, or an ADBC uri or \
                     driver with its db_kwargs; this one has {}",
                    if connection_string.is_some() {
                        "both"
                    } else {
                        "neither"
                    }
                );
            }
        };
        let database = Arc::new(database);
        let tables = DatabaseSchema {
            database: Arc::clone(&database),
            name: None,
        };
        Ok((Arc::new(tables), Arc::new(DatabaseCatalog(database))))
    }
}

struct Secrets {
    values: Vec<String>,
    hidden: Option<String>,
}

impl Secrets {
    fn new<'a>(settings: impl IntoIterator<Item = (&'a str, &'a str)>) -> Self {
        let (mut values, mut addresses, mut profile) = (Vec::new(), Vec::new(), false);
        for (name, value) in settings {
            if name.eq_ignore_ascii_case("uri") {
                profile |= value.starts_with("profile:/");
                addresses.push(value.to_string());
            }
            values.extend(secret_name(name).then(|| value.to_string()));
            values.extend(embedded_secrets(value));
        }
        let mut values: Vec<String> = (values.into_iter())
            .flat_map(|value| [percent_decoded(&value), value])
            .collect();
        let short = (values.iter()).any(|value| (1..SHORTEST_SECRET_BYTES).contains(&value.len()));
        let hidden = match (profile, short) {
            (true, _) => Some("for a connection profile".to_string()),
            (false, true) => Some(format!(
                "because it cannot remove a credential under {SHORTEST_SECRET_BYTES} bytes from it"
            )),
            (false, false) => None,
        };
        values.extend(addresses);
        values.retain(|value| !value.is_empty());
        values.sort_by_key(|value| std::cmp::Reverse(value.len()));
        Self { values, hidden }
    }

    fn error(&self, action: &str, error: &GenericError) -> DataFusionError {
        let (code, message) = causes(error)
            .find_map(|cause| {
                if let Some(adbc) = cause.downcast_ref::<adbc_core::error::Error>() {
                    return Some((format!(" ({:?})", adbc.status), adbc.message.clone()));
                }
                match cause.downcast_ref::<odbc_api::Error>() {
                    Some(odbc_api::Error::Diagnostics { record, .. }) => Some((
                        format!(" (SQLSTATE {})", record.state.as_str()),
                        error.to_string(),
                    )),
                    _ => None,
                }
            })
            .unwrap_or_else(|| (String::new(), error.to_string()));
        DataFusionError::Execution(match &self.hidden {
            Some(reason) => format!("{action}{code}: Quail hides the driver's message {reason}"),
            None => (self.values.iter())
                .fold(format!("{action}{code}: {message}"), |text, secret| {
                    text.replace(secret, "***")
                }),
        })
    }
}

fn causes(error: &GenericError) -> impl Iterator<Item = &(dyn std::error::Error + 'static)> {
    let first: &(dyn std::error::Error + 'static) = error.as_ref();
    std::iter::successors(Some(first), |cause| cause.source())
}

fn rejected(error: &GenericError) -> bool {
    causes(error).any(|cause| {
        let adbc = cause.downcast_ref::<adbc_core::error::Error>();
        let state: String = match (adbc, cause.downcast_ref()) {
            (Some(adbc), _) => (adbc.sqlstate.iter())
                .map(|byte| *byte as u8 as char)
                .collect(),
            (_, Some(odbc_api::Error::Diagnostics { record, .. })) => record.state.as_str().into(),
            _ => return false,
        };
        match state.trim_matches(['\0', '0']).is_empty() {
            true => adbc.is_some_and(|adbc| {
                matches!(
                    adbc.status,
                    Status::InvalidArguments | Status::NotImplemented
                )
            }),
            false => REJECTED_STATES.iter().any(|class| state.starts_with(class)),
        }
    })
}

fn secret_name(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    (["pwd", "password", "token", "secret", "key"].iter()).any(|word| name.contains(word))
}

fn percent_decoded(text: &str) -> String {
    let mut bytes = Vec::new();
    let mut rest = text.as_bytes();
    while let [first, tail @ ..] = rest {
        let escaped = (tail.get(..2).and_then(|hex| std::str::from_utf8(hex).ok()))
            .and_then(|hex| u8::from_str_radix(hex, 16).ok())
            .filter(|_| *first == b'%');
        bytes.push(escaped.unwrap_or(*first));
        rest = &tail[escaped.map_or(0, |_| 2)..];
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn embedded_secrets(text: &str) -> Vec<String> {
    let address = text.split_once("://").map(|(_, address)| address);
    let credential = address.and_then(|address| match address.rsplit_once('@') {
        Some((user, _)) => Some(user.split_once(':').map_or(user, |(_, password)| password)),
        None => (address.split(['/', '?', '#']).next())
            .and_then(|authority| authority.rsplit_once(':'))
            .map(|(_, port)| port)
            .filter(|port| !port.bytes().all(|byte| byte.is_ascii_digit())),
    });
    let mut secret = false;
    let named = text.split(['?', '&', ';', ' ', '#']).filter_map(|word| {
        let setting = word.split_once('=');
        secret = setting.map_or(secret, |(name, _)| secret_name(name));
        let value = setting.map_or(word, |(_, value)| value);
        secret.then(|| value.trim_matches('\''))
    });
    (credential.iter().copied())
        .chain(
            credential
                .iter()
                .flat_map(|credential| credential.split(['/', '@', ':', '?', '#'])),
        )
        .chain(named)
        .map(str::to_string)
        .collect()
}

fn odbc_settings(connection_string: &str) -> Vec<(String, String)> {
    let text = connection_string.replace("}}", "\0");
    let mut rest = text.as_str();
    let mut settings = Vec::new();
    while let Some((name, tail)) = rest.split_once('=') {
        let braced = (tail.strip_prefix('{')).and_then(|braced| braced.split_once('}'));
        let (value, tail) = match braced {
            Some((value, tail)) => (value.replace('\0', "}"), tail),
            None => {
                let (value, tail) = tail.split_once(';').unwrap_or((tail, ""));
                (value.replace('\0', "}}"), tail)
            }
        };
        settings.push((name.to_string(), value.trim().to_string()));
        rest = tail;
    }
    settings
}

#[derive(Clone, Copy, PartialEq)]
enum Vendor {
    PostgreSql,
    MySql,
    Sqlite,
    Other,
}

impl Vendor {
    fn named(name: &str) -> Self {
        match name {
            "PostgreSQL" => Self::PostgreSql,
            "MySQL" | "MariaDB" => Self::MySql,
            "SQLite" => Self::Sqlite,
            _ => Self::Other,
        }
    }
}

struct Quoted {
    quote: Option<char>,
    always: bool,
}

impl Dialect for Quoted {
    fn identifier_quote_style(&self, identifier: &str) -> Option<char> {
        let needed = self.always
            || (DefaultDialect {})
                .identifier_quote_style(identifier)
                .is_some();
        self.quote.filter(|_| needed)
    }
}

#[derive(Clone)]
struct Adbc {
    database: ManagedDatabase,
    pool: Arc<Mutex<Arc<AdbcPool>>>,
}

impl Adbc {
    fn new(database: ManagedDatabase) -> Driven<Self> {
        let pool = Arc::new(Mutex::new(Self::pool(&database)?));
        Ok(Self { database, pool })
    }

    fn pool(database: &ManagedDatabase) -> Driven<Arc<AdbcPool>> {
        let pool = AdbcConnectionPoolBuilder::new(database.clone())
            .with_min_idle(Some(0))
            .with_max_size(Some(ADBC_POOL_CONNECTIONS))
            .build()?;
        Ok(Arc::new(pool))
    }

    fn run<T>(
        &self,
        action: impl Fn(&AdbcDbConnection<ManagedDatabase>) -> Driven<T>,
    ) -> Driven<T> {
        let attempt = || {
            let pool = Arc::clone(&self.pool.lock().expect("the pool lock"));
            let connection = pool.connect_sync()?;
            let connection = connection.as_any().downcast_ref();
            action(connection.ok_or("Expected an ADBC connection")?)
        };
        attempt().or_else(|error| {
            let lost = causes(&error)
                .filter_map(|cause| cause.downcast_ref::<adbc_core::error::Error>())
                .any(|cause| cause.status == Status::IO);
            if !lost {
                return Err(error);
            }
            *self.pool.lock().expect("the pool lock") = Self::pool(&self.database)?;
            attempt()
        })
    }
}

enum Driver {
    Adbc(Adbc),
    Odbc(Arc<OdbcPool>),
}

struct Database {
    driver: Driver,
    secrets: Secrets,
    quote: Option<char>,
    vendor: Vendor,
    default_schema: String,
    money_scale: i8,
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Database")
    }
}

impl Database {
    fn adbc(
        uri: Option<String>,
        driver: Option<String>,
        db_kwargs: HashMap<String, String>,
    ) -> Result<Self> {
        let (version, flags) = (AdbcVersion::V110, LOAD_FLAG_DEFAULT);
        let addresses = [("uri", uri.as_deref()), ("driver", driver.as_deref())];
        let options = (db_kwargs.iter()).map(|(name, value)| (name.as_str(), value.as_str()));
        let secrets = Secrets::new(
            (addresses.into_iter())
                .filter_map(|(name, value)| Some((name, value?)))
                .chain(options),
        );
        let options = (db_kwargs.into_iter()).map(|(key, value)| {
            (
                OptionDatabase::from(key.as_str()),
                OptionValue::String(value),
            )
        });
        let opened = match driver {
            Some(driver) => ManagedDriver::load_from_name(driver, None, version, flags, None)
                .and_then(|mut driver| {
                    let uri = uri.map(|uri| (OptionDatabase::Uri, OptionValue::String(uri)));
                    driver.new_database_with_opts(uri.into_iter().chain(options))
                }),
            None => {
                let uri = uri.unwrap_or_default();
                ManagedDatabase::from_uri_with_opts(&uri, None, version, flags, None, options)
            }
        }
        .map_err(GenericError::from)
        .and_then(|database| {
            let mut connection = database.new_connection()?;
            let name = vendor_name(&connection).unwrap_or_default();
            let money_scale = match Vendor::named(&name) {
                Vendor::PostgreSql => postgresql_money_scale(&mut connection)?,
                _ => 0,
            };
            Ok((connection, name, money_scale, Adbc::new(database)?))
        });
        let (connection, name, money_scale, adbc) =
            opened.map_err(|error| secrets.error("Cannot open ADBC database", &error))?;
        let quote = match BACKTICK_VENDORS.contains(&name.as_str()) {
            true => '`',
            false => '"',
        };
        Ok(Self {
            driver: Driver::Adbc(adbc),
            secrets,
            quote: Some(quote),
            vendor: Vendor::named(&name),
            default_schema: (connection.get_option_string(OptionConnection::CurrentSchema))
                .unwrap_or_default(),
            money_scale,
        })
    }

    fn odbc(mut connection_string: String) -> Result<Self> {
        let settings = odbc_settings(&connection_string);
        let secrets =
            Secrets::new((settings.iter()).map(|(name, value)| (name.as_str(), value.as_str())));
        if !connection_string.ends_with(';') {
            connection_string.push(';');
        }
        if connection_string.len() > ODBC_CONNECTION_STRING_BYTES {
            return plan_err!(
                "An ODBC connection string holds at most {ODBC_CONNECTION_STRING_BYTES} bytes; \
                 this one has {}",
                connection_string.len()
            );
        }
        let settings = [("connection_string".into(), connection_string.into())];
        let pool: Arc<OdbcPool> = Arc::new(
            ODBCPool::new(settings.into())
                .map_err(|error| secrets.error("Cannot open ODBC connection", &error.into()))?,
        );
        let described: Driven<_> = quail::runtime()?.block_on(async {
            let connection = odbc_connection(&pool).await?;
            let name = connection.database_management_system_name()?;
            Ok((name, connection.identifier_quote_char()?))
        });
        let (name, quote) =
            described.map_err(|error| secrets.error("Cannot open ODBC connection", &error))?;
        Ok(Self {
            driver: Driver::Odbc(pool),
            secrets,
            quote: quote.filter(|quote| ['"', '`', '['].contains(quote)),
            vendor: Vendor::named(&name),
            default_schema: String::new(),
            money_scale: 0,
        })
    }

    async fn schema(self: &Arc<Self>, table: &TableReference) -> Result<SchemaRef> {
        let found: Driven<SchemaRef> = async {
            let (vendor, quoted) = (self.vendor, self.quoted(table));
            match &self.driver {
                Driver::Adbc(adbc) => {
                    let (adbc, named, money_scale) =
                        (adbc.clone(), table.clone(), self.money_scale);
                    let inferred = spawn_blocking(move || {
                        adbc.run(|connection| {
                            let inferred = connection.get_schema(&named)?;
                            match vendor {
                                Vendor::PostgreSql => {
                                    let sql = format!("SELECT * FROM {quoted}");
                                    postgresql_declared(connection, &sql, &inferred, money_scale)
                                }
                                _ => Ok(inferred),
                            }
                        })
                    })
                    .await??;
                    match vendor {
                        Vendor::Sqlite => self.sqlite_declared(table, &inferred).await,
                        _ => Ok(inferred),
                    }
                }
                Driver::Odbc(pool) => {
                    let sql = format!("SELECT * FROM {quoted} WHERE 1 = 0");
                    let connection = odbc_connection(pool).await?;
                    spawn_blocking(move || odbc_schema(&mut connection.prepare(&sql)?, vendor))
                        .await?
                }
            }
        }
        .await;
        found.map_err(|error| (self.secrets).error(&format!("Cannot read table {table}"), &error))
    }

    async fn sqlite_declared(
        self: &Arc<Self>,
        table: &TableReference,
        inferred: &SchemaRef,
    ) -> Driven<SchemaRef> {
        let name = table.table().replace('\'', "''");
        let counts: Vec<String> = (inferred.fields().iter())
            .map(|field| format!("count({})", Ident::with_quote('"', field.name())))
            .collect();
        let sampled = format!(
            "SELECT {} FROM (SELECT * FROM {} LIMIT {SQLITE_SAMPLE_ROWS})",
            counts.join(", "),
            self.quoted(table)
        );
        let read = |sql: String| self.read(&sql, Arc::clone(inferred), SQLITE_SAMPLE_ROWS);
        let columns: Vec<RecordBatch> = read(format!(
            "SELECT name, type FROM pragma_table_info('{name}')"
        ))
        .try_collect()
        .await?;
        let sampled: Vec<RecordBatch> = read(sampled).try_collect().await?;
        let mut declared = HashMap::new();
        for batch in &columns {
            for row in 0..batch.num_rows() {
                let kind = array_value_to_string(batch.column(1), row)?;
                let name = array_value_to_string(batch.column(0), row)?;
                declared.insert(name, kind.to_ascii_uppercase());
            }
        }
        let fields = (inferred.fields().iter().enumerate()).map(|(index, field)| {
            let kind = declared.get(field.name()).map_or("", String::as_str);
            let sampled = sampled.iter().any(|counts| {
                let counts = counts.column(index).as_primitive_opt::<Int64Type>();
                counts.is_none_or(|counts| counts.iter().flatten().any(|count| count > 0))
            });
            let planned = match field.data_type() {
                DataType::Int64 => sqlite_type(kind, sampled),
                inferred => inferred.clone(),
            };
            Arc::new(field.as_ref().clone().with_data_type(planned))
        });
        Ok(Arc::new(Schema::new(fields.collect::<Vec<_>>())))
    }

    fn dialect(&self) -> Quoted {
        Quoted {
            quote: self.quote,
            always: self.vendor != Vendor::Other,
        }
    }

    fn quoted(&self, table: &TableReference) -> String {
        let parts = table.to_vec().into_iter().map(|part| {
            match self.dialect().identifier_quote_style(&part) {
                Some(quote) => Ident::with_quote(quote, part).to_string(),
                None => part,
            }
        });
        parts.collect::<Vec<_>>().join(".")
    }

    fn limits(&self) -> bool {
        matches!(self.driver, Driver::Adbc(_)) || self.vendor != Vendor::Other
    }

    fn names(&self, schema: Option<&str>) -> Result<Vec<String>> {
        let found = match &self.driver {
            Driver::Adbc(adbc) => adbc.run(|connection| match schema {
                Some(schema) => Ok(connection.tables(schema)?),
                None => Ok(connection.schemas()?),
            }),
            Driver::Odbc(pool) => std::thread::scope(|scope| {
                let listing = scope.spawn(|| {
                    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
                    runtime.block_on(odbc_names(pool))
                });
                let names = (listing.join()).map_err(|_| "The listing thread panicked")??;
                let found: std::collections::BTreeSet<String> = (names.into_iter())
                    .filter(|(found, _)| schema.is_none_or(|schema| schema == found))
                    .map(|(found, table)| if schema.is_some() { table } else { found })
                    .collect();
                Ok(found.into_iter().collect())
            }),
        };
        found.map_err(|error| self.secrets.error("Cannot list the database", &error))
    }

    fn read(
        self: &Arc<Self>,
        sql: &str,
        schema: SchemaRef,
        batch_rows: usize,
    ) -> BoxStream<'static, Driven<RecordBatch>> {
        match &self.driver {
            Driver::Adbc(adbc) => {
                let (adbc, sql) = (adbc.clone(), sql.to_string());
                let opened = async move {
                    spawn_blocking(move || {
                        adbc.run(|connection| connection.query_arrow(&sql, &[], None))
                    })
                    .await?
                };
                futures::stream::once(opened)
                    .map_ok(|rows| rows.map_err(driver_error))
                    .try_flatten()
                    .boxed()
            }
            Driver::Odbc(pool) => odbc_rows(pool, sql, schema, batch_rows, self.vendor)
                .map_err(driver_error)
                .boxed(),
        }
    }

    fn planned(&self, schema: &SchemaRef, batch: Driven<RecordBatch>) -> Result<RecordBatch> {
        let batch =
            batch.map_err(|error| self.secrets.error("Cannot read the database", &error))?;
        let fields = schema.fields();
        if fields.is_empty() {
            return Ok(batch.project(&[])?);
        }
        if batch.num_columns() != fields.len() {
            return exec_err!(
                "The database returned {} columns where Quail planned {}",
                batch.num_columns(),
                fields.len()
            );
        }
        let columns = (fields.iter().zip(batch.columns())).map(|(field, column)| {
            let (planned, returned) = (field.data_type(), column.data_type());
            let sent = (self.vendor == Vendor::PostgreSql)
                .then(|| postgresql_value(column, planned))
                .flatten();
            let read = sent.unwrap_or_else(|| match returned {
                returned if returned == planned => Ok(Arc::clone(column)),
                DataType::Utf8 if planned.is_temporal() => parsed(column, planned),
                DataType::Utf8
                    if matches!(planned, DataType::Decimal128(..) | DataType::Decimal256(..)) =>
                {
                    cast_with_options(column, planned, &STRICT)
                }
                _ => exact(column, planned),
            });
            read.map_err(|error| {
                exec_datafusion_err!(
                    "Cannot read column {} as {planned}, the type Quail planned: the database \
                     returned {returned} ({error})",
                    field.name()
                )
            })
        });
        Ok(RecordBatch::try_new(
            Arc::clone(schema),
            columns.collect::<Result<_>>()?,
        )?)
    }
}

fn sqlite_type(declared: &str, sampled: bool) -> DataType {
    let has = |words: &[&str]| words.iter().any(|word| declared.contains(word));
    match () {
        () if has(&["INT"]) => DataType::Int64,
        () if has(&["CHAR", "CLOB", "TEXT"]) => DataType::Utf8,
        () if has(&["REAL", "FLOA", "DOUB"]) => DataType::Float64,
        () if sampled => DataType::Int64,
        () if has(&["BLOB"]) => DataType::Binary,
        () if declared.is_empty() || has(&["DATE", "TIME"]) => DataType::Utf8,
        () => DataType::Float64,
    }
}

fn statement_schema(
    connection: &AdbcDbConnection<ManagedDatabase>,
    sql: &str,
) -> Driven<SchemaRef> {
    let connection = (connection.conn.lock()).map_err(|_| "The connection lock is poisoned")?;
    let mut statement = connection.borrow_mut().new_statement()?;
    statement.set_sql_query(sql)?;
    Ok(Arc::new(schema_from_60(&statement.execute_schema()?)?))
}

fn postgresql_money_scale(connection: &mut ManagedConnection) -> Driven<i8> {
    let mut statement = connection.new_statement()?;
    statement.set_sql_query("SELECT scale(1::money::numeric)::text")?;
    let batch = (statement.execute()?.next()).ok_or("PostgreSQL returned no money scale")??;
    let scale = batch.column(0).as_string_opt::<i32>();
    let scale = scale.and_then(|scale| scale.iter().next().flatten());
    Ok(scale.ok_or("Expected the money scale as text")?.parse()?)
}

fn postgresql_declared(
    connection: &AdbcDbConnection<ManagedDatabase>,
    sql: &str,
    inferred: &Schema,
    money_scale: i8,
) -> Driven<SchemaRef> {
    let noted = |field: &Field, key: &str| field.metadata().get(key).cloned();
    let kind = |field: &Field| noted(field, "POSTGRESQL:type").unwrap_or_default();
    let numeric = inferred
        .fields()
        .iter()
        .any(|field| kind(field) == "numeric");
    let described = match numeric {
        true => Some(statement_schema(connection, sql)?),
        false => None,
    };
    let fields = inferred.fields().iter().map(|field| {
        let modifier = (described.as_ref())
            .and_then(|described| described.field_with_name(field.name()).ok())
            .and_then(|described| noted(described, "POSTGRESQL:typmod")?.parse::<i32>().ok());
        let (precision, scale) = modifier.map_or((0, 0), |modifier| {
            ((modifier - 4) >> 16, (modifier - 4) & 0xffff)
        });
        let planned = match kind(field).as_str() {
            "numeric" if (1..=38).contains(&precision) && scale <= precision => {
                DataType::Decimal128(precision as u8, scale as i8)
            }
            "numeric" if (39..=76).contains(&precision) && scale <= precision => {
                DataType::Decimal256(precision as u8, scale as i8)
            }
            "oid" => DataType::UInt32,
            "money" => DataType::Decimal128(19, money_scale),
            _ => return Arc::clone(field),
        };
        Arc::new(Field::new(field.name(), planned, field.is_nullable()))
    });
    Ok(Arc::new(Schema::new(fields.collect::<Vec<_>>())))
}

fn postgresql_value(column: &ArrayRef, planned: &DataType) -> Option<Result<ArrayRef, ArrowError>> {
    match (column.data_type(), planned) {
        (DataType::Date32, DataType::Date32) => {
            Some(finite::<Date32Type>(column, POSTGRESQL_EPOCH_DAYS))
        }
        (DataType::Timestamp(TimeUnit::Microsecond, _), planned)
            if column.data_type() == planned =>
        {
            Some(finite::<TimestampMicrosecondType>(
                column,
                POSTGRESQL_EPOCH_MICROSECONDS,
            ))
        }
        (DataType::Int32, DataType::UInt32) => {
            let oids = column.as_primitive::<Int32Type>();
            Some(Ok(Arc::new(oids.unary::<_, UInt32Type>(|oid| oid as u32))))
        }
        (DataType::Int64, DataType::Decimal128(precision, scale)) => {
            let units = column.as_primitive::<Int64Type>();
            let money = units.unary::<_, Decimal128Type>(i128::from);
            Some(
                money
                    .with_precision_and_scale(*precision, *scale)
                    .map(|money| Arc::new(money) as ArrayRef),
            )
        }
        _ => None,
    }
}

fn finite<T: ArrowPrimitiveType>(
    column: &ArrayRef,
    epoch: T::Native,
) -> Result<ArrayRef, ArrowError> {
    let (earliest, latest) = (T::Native::MIN_TOTAL_ORDER, T::Native::MAX_TOTAL_ORDER);
    let (first, wrapped) = (earliest.add_wrapping(epoch), latest.add_wrapping(epoch));
    let values = column
        .as_primitive::<T>()
        .try_unary::<_, T, _>(|value| match value {
            value if value == wrapped => Ok(latest),
            value if value == first => Ok(earliest),
            value if value < first => Err(ArrowError::CastError(
                "the value is later than Arrow holds".to_string(),
            )),
            value => Ok(value),
        })?;
    Ok(Arc::new(values.with_data_type(column.data_type().clone())))
}

fn exact(column: &ArrayRef, planned: &DataType) -> Result<ArrayRef, ArrowError> {
    let cast = cast_with_options(column, planned, &STRICT)?;
    let same = cast_with_options(&cast, column.data_type(), &STRICT)?.as_ref() == column.as_ref();
    (same.then_some(cast))
        .ok_or_else(|| ArrowError::CastError("the cast changes a value".to_string()))
}

fn parsed(column: &ArrayRef, planned: &DataType) -> Result<ArrayRef, ArrowError> {
    let finest = DataType::Time64(TimeUnit::Nanosecond);
    match planned {
        DataType::Time32(_) | DataType::Time64(_) => {
            exact(&cast_with_options(column, &finest, &STRICT)?, planned)
        }
        _ => cast_with_options(column, planned, &STRICT),
    }
}

fn driver_error(error: DataFusionError) -> GenericError {
    match error {
        DataFusionError::External(error) => error,
        other => other.message().into_owned().into(),
    }
}

fn vendor_name(connection: &ManagedConnection) -> Option<String> {
    let mut info = (connection.get_info(Some([InfoCode::VendorName].into()))).ok()?;
    let batch = info.next()?.ok()?;
    let values = batch.columns().get(1)?.as_union_opt()?;
    let name = (!values.is_empty()).then(|| values.value(0))?;
    Some(name.as_string_opt::<i32>()?.value(0).to_string())
}

async fn odbc_connection(pool: &Arc<OdbcPool>) -> Driven<OwnedMutexGuard<Connection<'static>>> {
    let connection = pool.connect().await?;
    let connection = connection.as_any().downcast_ref::<ODBCConnection>();
    let connection = connection.ok_or("Expected an ODBC connection")?;
    Ok(Arc::clone(&connection.conn).lock_owned().await)
}

async fn odbc_names(pool: &Arc<OdbcPool>) -> Driven<Vec<(String, String)>> {
    let connection = odbc_connection(pool).await?;
    spawn_blocking(move || {
        let text = |found: std::result::Result<Option<&str>, std::str::Utf8Error>| {
            found.ok().flatten().unwrap_or_default().to_string()
        };
        let rows = connection.tables("", "", "", "")?;
        rows.map(|row| {
            let row = row?;
            Ok((text(row.schema.as_str()), text(row.table.as_str())))
        })
        .collect()
    })
    .await?
}

fn odbc_schema(cursor: &mut impl ResultSetMetadata, vendor: Vendor) -> Driven<SchemaRef> {
    let schema = arrow_schema_from(cursor, None, false)?;
    let fields = (schema.fields().iter().zip(1..)).map(|(field, number)| {
        let unsigned = field.data_type().is_integer() && cursor.column_is_unsigned(number)?;
        let kind = match (field.data_type(), unsigned) {
            (DataType::FixedSizeBinary(_), _) => DataType::Binary,
            (DataType::Float32, _) => DataType::Float64,
            (DataType::Time32(_), _) => DataType::Time64(TimeUnit::Microsecond),
            (DataType::Timestamp(TimeUnit::Second | TimeUnit::Millisecond, zone), _) => {
                DataType::Timestamp(TimeUnit::Microsecond, zone.clone())
            }
            (DataType::Int16, true) => DataType::Int32,
            (DataType::Int32, true) => DataType::Int64,
            (DataType::Int64, true) => DataType::Decimal128(20, 0),
            (kind, _) => kind.clone(),
        };
        let year = vendor == Vendor::MySql && unsigned && *field.data_type() == DataType::Int16;
        let noted = year.then(|| (YEAR.to_string(), String::new()));
        let field = field.as_ref().clone().with_data_type(kind);
        Ok(Arc::new(field.with_metadata(noted.into_iter().collect())))
    });
    Ok(Arc::new(Schema::new(fields.collect::<Driven<Vec<_>>>()?)))
}

fn odbc_transit(planned: &Schema) -> SchemaRef {
    let fields = planned.fields().iter().map(|field| {
        let kind = match field.data_type() {
            DataType::Float64 | DataType::Binary => field.data_type().clone(),
            kind if kind.is_integer() || *kind == DataType::Boolean => DataType::Int64,
            _ => DataType::Utf8,
        };
        Arc::new(field.as_ref().clone().with_data_type(kind))
    });
    Arc::new(Schema::new(fields.collect::<Vec<_>>()))
}

fn odbc_buffer(
    cursor: &mut impl ResultSetMetadata,
    number: u16,
    transit: &DataType,
) -> Driven<BufferDesc> {
    let bounded = |bytes: Option<NonZeroUsize>| {
        bytes
            .map_or(usize::MAX, NonZeroUsize::get)
            .min(ODBC_VALUE_BYTES + 1)
    };
    Ok(match transit {
        DataType::Int64 => BufferDesc::I64 { nullable: true },
        DataType::Float64 => BufferDesc::F64 { nullable: true },
        DataType::Binary => BufferDesc::Binary {
            max_bytes: bounded(cursor.col_data_type(number)?.column_size()),
        },
        _ => {
            let bytes = match cursor.col_data_type(number)?.utf8_len() {
                Some(bytes) => Some(bytes),
                None => cursor.col_display_size(number)?,
            };
            BufferDesc::Text {
                max_str_len: bounded(bytes).max(ODBC_TEXT_BYTES),
            }
        }
    })
}

fn odbc_array(values: AnyColumnBufferSlice<'_>, transit: &DataType) -> Driven<ArrayRef> {
    let other = "The ODBC buffer holds another type than Quail bound";
    Ok(match transit {
        DataType::Int64 => {
            let values = values.as_nullable_slice::<i64>().ok_or(other)?;
            Arc::new(Int64Array::from_iter(values.map(|value| value.copied())))
        }
        DataType::Float64 => {
            let values = values.as_nullable_slice::<f64>().ok_or(other)?;
            Arc::new(Float64Array::from_iter(values.map(|value| value.copied())))
        }
        DataType::Binary => Arc::new(BinaryArray::from_iter(
            values.as_binary().ok_or(other)?.iter(),
        )),
        _ => {
            let values = values.as_text().ok_or(other)?;
            let texts = (values.iter()).map(|value| value.map(std::str::from_utf8).transpose());
            Arc::new(texts.collect::<std::result::Result<StringArray, _>>()?)
        }
    })
}

fn odbc_rows(
    pool: &Arc<OdbcPool>,
    sql: &str,
    schema: SchemaRef,
    batch_rows: usize,
    vendor: Vendor,
) -> SendableRecordBatchStream {
    let mut stream = RecordBatchReceiverStreamBuilder::new(schema, 1);
    let (sender, pool, sql) = (stream.tx(), Arc::clone(pool), sql.to_string());
    stream.spawn(async move {
        let connection = odbc_connection(&pool).await?;
        let read = spawn_blocking(move || {
            let cursor = connection.execute(&sql, (), None)?;
            let mut cursor = cursor.ok_or("ODBC returned no result set")?;
            let schema = odbc_transit(&*odbc_schema(&mut cursor, vendor)?);
            let buffers = (schema.fields().iter().zip(1..))
                .map(|(field, number)| odbc_buffer(&mut cursor, number, field.data_type()))
                .collect::<Driven<Vec<_>>>()?;
            let row_bytes: usize = buffers.iter().map(BufferDesc::bytes_per_row).sum();
            let block_rows = (ODBC_TRANSIT_BYTES / row_bytes.max(1))
                .min(batch_rows)
                .max(1);
            let block = ColumnarDynBuffer::try_from_descs(block_rows, buffers)?;
            let mut blocks = cursor.bind_buffer(block)?;
            let mut merged = BatchCoalescer::new(Arc::clone(&schema), batch_rows);
            loop {
                let block = blocks.fetch_with_truncation_check(true);
                let Some(block) = block.map_err(|error| too_long(&schema, error.into()))? else {
                    break;
                };
                let columns = (schema.fields().iter().enumerate())
                    .map(|(index, field)| odbc_array(block.column(index), field.data_type()))
                    .collect::<Driven<Vec<_>>>()?;
                let longest = columns.iter().position(|column| {
                    let lengths = match column.data_type() {
                        DataType::Utf8 => column.as_string::<i32>().offsets().lengths().max(),
                        DataType::Binary => column.as_binary::<i32>().offsets().lengths().max(),
                        _ => None,
                    };
                    lengths.is_some_and(|longest| longest > ODBC_VALUE_BYTES)
                });
                if let Some(column) = longest {
                    return Err(too_long_message(&schema, column).into());
                }
                merged.push_batch(RecordBatch::try_new(Arc::clone(&schema), columns)?)?;
                while let Some(batch) = merged.next_completed_batch() {
                    if sender.blocking_send(Ok(batch)).is_err() {
                        return Ok(());
                    }
                }
            }
            merged.finish_buffered_batch()?;
            if let Some(batch) = merged.next_completed_batch() {
                let _ = sender.blocking_send(Ok(batch));
            }
            Driven::Ok(())
        });
        Ok(read.await.map_err(GenericError::from)??)
    });
    stream.build()
}

fn too_long(schema: &Schema, error: GenericError) -> GenericError {
    let column = causes(&error).find_map(|cause| match cause.downcast_ref() {
        Some(odbc_api::Error::TooLargeValueForBuffer { buffer_index, .. }) => Some(*buffer_index),
        _ => None,
    });
    match column {
        Some(column) => too_long_message(schema, column).into(),
        None => error,
    }
}

fn too_long_message(schema: &Schema, column: usize) -> String {
    format!(
        "Column {} holds a value longer than its ODBC driver declares, or longer than the \
         {ODBC_VALUE_BYTES} bytes Quail reads for one text or binary value",
        schema.field(column).name()
    )
}

fn unlisted(error: DataFusionError) -> Vec<String> {
    eprintln!("quail: an attached database lists no names: {error}");
    Vec::new()
}

#[derive(Debug)]
struct DatabaseCatalog(Arc<Database>);

impl CatalogProvider for DatabaseCatalog {
    fn schema_names(&self) -> Vec<String> {
        let schemas = self.0.names(None).unwrap_or_else(unlisted);
        (schemas.into_iter())
            .filter(|schema| !schema.is_empty())
            .collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        Some(Arc::new(DatabaseSchema {
            database: Arc::clone(&self.0),
            name: Some(name.to_string()),
        }))
    }
}

#[derive(Debug)]
struct DatabaseSchema {
    database: Arc<Database>,
    name: Option<String>,
}

#[async_trait]
impl SchemaProvider for DatabaseSchema {
    fn table_names(&self) -> Vec<String> {
        let schema = (self.name.as_deref()).unwrap_or(&self.database.default_schema);
        self.database.names(Some(schema)).unwrap_or_else(unlisted)
    }

    async fn table_type(&self, _name: &str) -> Result<Option<TableType>> {
        Ok(Some(TableType::Base))
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let table = match &self.name {
            Some(schema) => TableReference::partial(schema.as_str(), name),
            None => TableReference::bare(name),
        };
        Ok(Some(Arc::new(DatabaseTable {
            schema: self.database.schema(&table).await?,
            database: Arc::clone(&self.database),
            table,
        })))
    }

    fn table_exist(&self, _name: &str) -> bool {
        false
    }
}

#[derive(Debug)]
struct DatabaseTable {
    database: Arc<Database>,
    table: TableReference,
    schema: SchemaRef,
}

#[async_trait]
impl TableProvider for DatabaseTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok((filters.iter())
            .map(|filter| match self.same_in_the_database(filter) {
                true => TableProviderFilterPushDown::Inexact,
                false => TableProviderFilterPushDown::Unsupported,
            })
            .collect())
    }

    async fn scan(
        &self,
        _state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let filters = (filters.iter().cloned())
            .map(|filter| {
                filter.transform(|expr| match expr {
                    Expr::Column(column) => Ok(Transformed::yes(Expr::Column(
                        Column::new_unqualified(column.name),
                    ))),
                    other => Ok(Transformed::no(other)),
                })
            })
            .map(|filter| Ok(filter?.data))
            .collect::<Result<Vec<_>>>()?;
        let pushed_limit = limit.filter(|_| self.database.limits());
        let unfiltered = match filters.is_empty() {
            true => None,
            false => Some(self.sql(projection, &[], pushed_limit)?),
        };
        let schema = match projection {
            Some(columns) => Arc::new(self.schema().project(columns)?),
            None => self.schema(),
        };
        Ok(Arc::new(DatabaseScanExec::new(
            DatabaseScan {
                database: Arc::clone(&self.database),
                sql: self.sql(projection, &filters, pushed_limit)?,
                unfiltered,
            },
            limit,
            schema,
        )))
    }
}

impl DatabaseTable {
    fn sql(
        &self,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<String> {
        let source = Arc::new(LogicalTableSource::new(self.schema()));
        let plan = LogicalPlanBuilder::scan_with_filters(
            self.table.clone(),
            source,
            projection.cloned(),
            filters.to_vec(),
        )?
        .limit(0, limit)?
        .build()?;
        let dialect = self.database.dialect();
        Ok(Unparser::new(&dialect).plan_to_sql(&plan)?.to_string())
    }

    fn same_in_the_database(&self, filter: &Expr) -> bool {
        let mut nodes = 0;
        let counted = filter.apply(|_| {
            nodes += 1;
            Ok(TreeNodeRecursion::Continue)
        });
        counted.is_ok() && nodes <= PUSHED_FILTER_NODES && self.compares_alike(filter)
    }

    fn compares_alike(&self, filter: &Expr) -> bool {
        let compares = |column: &Expr, op: &Operator, value: &Expr| {
            let (Expr::Column(column), Expr::Literal(value, _)) = (column, value) else {
                return false;
            };
            let Ok(field) = self.schema.field_with_name(&column.name) else {
                return false;
            };
            let kind = field.data_type();
            let shown = value.to_string();
            let text = matches!(kind, DataType::Utf8 | DataType::LargeUtf8)
                && *op == Operator::Eq
                && self.database.vendor != Vendor::Sqlite
                && !shown.contains(['\\', '\0'])
                && !shown.contains("''");
            let year = field.metadata().contains_key(YEAR);
            *kind == value.data_type() && (kind.is_integer() && !year || text)
        };
        match filter {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And | Operator::Or,
                right,
            }) => self.compares_alike(left) && self.compares_alike(right),
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                let comparison = matches!(
                    op,
                    Operator::Eq
                        | Operator::NotEq
                        | Operator::Lt
                        | Operator::LtEq
                        | Operator::Gt
                        | Operator::GtEq
                );
                comparison && compares(left, op, right)
            }
            Expr::InList(InList {
                expr,
                list,
                negated: false,
            }) => list
                .iter()
                .all(|value| compares(expr, &Operator::Eq, value)),
            _ => false,
        }
    }
}

#[derive(Debug, Clone)]
struct DatabaseScan {
    database: Arc<Database>,
    sql: String,
    unfiltered: Option<String>,
}

#[derive(Debug)]
struct DatabaseScanExec {
    scan: DatabaseScan,
    fetch: Option<usize>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DatabaseScanExec {
    fn new(scan: DatabaseScan, fetch: Option<usize>, schema: SchemaRef) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Self {
            scan,
            fetch,
            properties: Arc::new(properties),
            metrics: ExecutionPlanMetricsSet::new(),
        }
    }
}

impl DisplayAs for DatabaseScanExec {
    fn fmt_as(&self, format: DisplayFormatType, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if !matches!(format, DisplayFormatType::TreeRender) {
            write!(f, "DatabaseScanExec: ")?;
        }
        write!(f, "sql={}", self.scan.sql)?;
        match self.fetch {
            Some(fetch) => write!(f, ", fetch={fetch}"),
            None => Ok(()),
        }
    }
}

impl ExecutionPlan for DatabaseScanExec {
    fn name(&self) -> &'static str {
        "DatabaseScanExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        Vec::new()
    }

    fn apply_expressions(
        &self,
        _f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn fetch(&self) -> Option<usize> {
        self.fetch
    }

    fn with_fetch(&self, fetch: Option<usize>) -> Option<Arc<dyn ExecutionPlan>> {
        Some(Arc::new(Self::new(self.scan.clone(), fetch, self.schema())))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let (scan, schema) = (self.scan.clone(), self.schema());
        let batch_rows = context.session_config().batch_size();
        let rows = futures::stream::once(async move {
            let database = scan.database;
            let mut rows = database.read(&scan.sql, Arc::clone(&schema), batch_rows);
            let first = rows.next().await;
            let rows = match (&first, &scan.unfiltered) {
                (Some(Err(error)), Some(unfiltered)) if rejected(error) => {
                    database.read(unfiltered, Arc::clone(&schema), batch_rows)
                }
                _ => futures::stream::iter(first).chain(rows).boxed(),
            };
            rows.map(move |batch| database.planned(&schema, batch))
        })
        .flatten();
        let rows = Box::pin(RecordBatchStreamAdapter::new(self.schema(), rows));
        Ok(Box::pin(LimitStream::new(
            rows,
            0,
            self.fetch,
            BaselineMetrics::new(&self.metrics, partition),
        )))
    }
}
