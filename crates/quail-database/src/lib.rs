mod iceberg;

use std::collections::HashMap;
use std::sync::Arc;

use adbc_core::options::{AdbcVersion, OptionDatabase, OptionValue};
use adbc_core::{Database as _, Driver, LOAD_FLAG_DEFAULT};
use adbc_driver_manager::{ManagedDatabase, ManagedDriver};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow_odbc::{
    OdbcReaderBuilder, arrow_schema_from,
    odbc_api::{self, Connection, ResultSetMetadata},
};
use async_trait::async_trait;
use datafusion::catalog::{CatalogProvider, SchemaProvider, Session, TableProvider};
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{
    Column, Result, TableReference, exec_datafusion_err, internal_datafusion_err, plan_err,
};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::expr::InList;
use datafusion::logical_expr::{
    BinaryExpr, Expr, Operator, TableProviderFilterPushDown, TableType,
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
    SendableRecordBatchStream, displayable,
};
use datafusion::sql::sqlparser::ast::Ident;
use datafusion::sql::unparser::dialect::{DefaultDialect, Dialect};
use datafusion_table_providers_adbc::{
    AdbcTableFactory,
    pool::{ADBCPool, AdbcConnectionPoolBuilder},
};
use datafusion_table_providers_common::sql::sql_provider_datafusion::{
    SqlTable, to_execution_error,
};
use datafusion_table_providers_odbc::{
    conn::{ODBCConnection, ODBCDbConnectionPool, ODBCParameter},
    pool::ODBCPool,
};
use futures::{StreamExt, TryStreamExt, lock::OwnedMutexGuard};

pub fn configure(context: &datafusion::prelude::SessionContext) {
    iceberg::configure_session(context);
    quail::open_databases_with(context, open);
}

pub fn open(name: &str, uri: String, options: quail::Options) -> Result<quail::Attached> {
    let mut options: HashMap<String, String> = options.into_iter().collect();
    let driver = options.remove("type");
    if let Some(kind) = driver
        .as_deref()
        .and_then(|value| value.strip_prefix("iceberg_"))
    {
        return iceberg::open(name, kind, uri, options);
    }
    let database = if driver.as_deref() == Some("odbc") {
        if !options.is_empty() {
            return plan_err!("an ODBC database takes its options in the connection string");
        }
        let (pool, secrets) = odbc_pool(uri)?;
        quail::runtime()?.block_on(odbc_connection(&pool, Some(&secrets)))?;
        Database::Odbc(pool, secrets)
    } else {
        let uri = Some(uri).filter(|uri| !uri.is_empty());
        Database::Adbc(adbc_pool(uri, driver, options)?)
    };
    let database = Arc::new(database);
    let tables = DatabaseSchema {
        database: Arc::clone(&database),
        name: None,
    };
    Ok(quail::Attached {
        tables: Some(Arc::new(tables)),
        schemas: Arc::new(DatabaseCatalog(database)),
        versioned: None,
    })
}

type AdbcPool = ADBCPool<ManagedDatabase>;
type OdbcPool = ODBCDbConnectionPool<'static>;

enum Database {
    Adbc(Arc<AdbcPool>),
    Odbc(Arc<OdbcPool>, Vec<String>),
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Database")
    }
}

impl Database {
    async fn table(&self, table: TableReference) -> Result<DatabaseTable> {
        let (provider, schema) = match self {
            Self::Adbc(pool) => adbc_table(pool, table).await?,
            Self::Odbc(pool, secrets) => odbc_table(pool, secrets, table).await?,
        };
        Ok(DatabaseTable { provider, schema })
    }

    fn names(&self, schema: Option<&str>) -> Result<Vec<String>> {
        match self {
            Self::Adbc(pool) => {
                let connection = (Arc::clone(pool).connect_sync()).map_err(to_execution_error)?;
                let connection = connection.as_sync().ok_or_else(|| {
                    internal_datafusion_err!("Expected a blocking ADBC connection")
                })?;
                match schema {
                    Some(schema) => connection.tables(schema),
                    None => connection.schemas(),
                }
                .map_err(to_execution_error)
            }
            Self::Odbc(pool, secrets) => {
                let names = std::thread::scope(|scope| {
                    let listing = scope.spawn(|| {
                        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
                        runtime.block_on(odbc_names(pool, secrets))
                    });
                    (listing.join())
                        .map_err(|_| exec_datafusion_err!("Cannot list the ODBC tables"))?
                })?;
                let found: std::collections::BTreeSet<String> = (names.into_iter())
                    .filter(|(found, _)| schema.is_none_or(|schema| schema == found))
                    .map(|(found, table)| if schema.is_some() { table } else { found })
                    .collect();
                Ok(found.into_iter().collect())
            }
        }
    }
}

#[derive(Debug)]
struct DatabaseCatalog(Arc<Database>);

impl CatalogProvider for DatabaseCatalog {
    fn schema_names(&self) -> Vec<String> {
        let schemas = self.0.names(None).unwrap_or_default();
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
        let schema = self.name.as_deref().unwrap_or_default();
        self.database.names(Some(schema)).unwrap_or_default()
    }

    async fn table_type(&self, _name: &str) -> Result<Option<TableType>> {
        Ok(Some(TableType::Base))
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let table = match &self.name {
            Some(schema) => TableReference::partial(schema.as_str(), name),
            None => TableReference::bare(name),
        };
        Ok(Some(Arc::new(self.database.table(table).await?)))
    }

    fn table_exist(&self, _name: &str) -> bool {
        false
    }
}

type OdbcTable = SqlTable<Connection<'static>, ODBCParameter>;

#[derive(Debug)]
enum Provider {
    Adbc(Arc<dyn TableProvider>),
    Odbc(Arc<OdbcTable>),
}

fn adbc_pool(
    uri: Option<String>,
    driver: Option<String>,
    db_kwargs: HashMap<String, String>,
) -> Result<Arc<AdbcPool>> {
    let (version, flags) = (AdbcVersion::V110, LOAD_FLAG_DEFAULT);
    let profile = (uri.as_deref()).is_some_and(|uri| uri.starts_with("profile://"));
    let password = uri.as_deref().and_then(|uri| {
        let (user, _) = uri.split_once("://")?.1.rsplit_once('@')?;
        Some(user.split_once(':')?.1.to_string())
    });
    let secrets: Vec<String> = (uri.iter().cloned())
        .chain(password)
        .chain(db_kwargs.get("password").cloned())
        .collect();
    let options = (db_kwargs.into_iter()).map(|(key, value)| {
        (
            OptionDatabase::from(key.as_str()),
            OptionValue::String(value),
        )
    });
    let database = match driver {
        Some(driver) => ManagedDriver::load_from_name(driver, None, version, flags, None).and_then(
            |mut driver| {
                let uri = uri.map(|uri| (OptionDatabase::Uri, OptionValue::String(uri)));
                driver.new_database_with_opts(uri.into_iter().chain(options))
            },
        ),
        None => {
            let uri = uri.unwrap_or_default();
            ManagedDatabase::from_uri_with_opts(&uri, None, version, flags, None, options)
        }
    }
    .and_then(|database| database.new_connection().map(|_| database))
    .map_err(|error| {
        let message = match profile {
            true => "Quail hides the driver's message for a connection profile".to_string(),
            false => without(&error.message, &secrets),
        };
        exec_datafusion_err!("Cannot open ADBC database ({:?}): {message}", error.status)
    })?;
    let pool = AdbcConnectionPoolBuilder::new(database)
        .with_min_idle(Some(0))
        .build()
        .map_err(to_execution_error)?;
    Ok(Arc::new(pool))
}

async fn adbc_table(pool: &Arc<AdbcPool>, table: TableReference) -> Result<(Provider, SchemaRef)> {
    let provider = AdbcTableFactory::new(Arc::clone(pool))
        .table_provider(table.clone(), None)
        .await
        .map_err(|error| exec_datafusion_err!("Cannot read ADBC table {table}: {error}"))?;
    let schema = provider.schema();
    Ok((Provider::Adbc(provider), schema))
}

fn odbc_pool(connection_string: String) -> Result<(Arc<OdbcPool>, Vec<String>)> {
    let secrets: Vec<String> = (connection_string.split(';'))
        .filter_map(|setting| setting.split_once('='))
        .filter(|(name, _)| {
            let name = name.to_ascii_lowercase();
            name.contains("pwd") || name.contains("password")
        })
        .map(|(_, value)| value.to_string())
        .collect();
    let pool = ODBCPool::new([("connection_string".into(), connection_string.into())].into())
        .map_err(to_execution_error)?;
    Ok((Arc::new(pool), secrets))
}

async fn odbc_table(
    pool: &Arc<OdbcPool>,
    secrets: &[String],
    table: TableReference,
) -> Result<(Provider, SchemaRef)> {
    let sql = schema_query(&table);
    let connection = odbc_connection(pool, Some(secrets)).await?;
    let schema = tokio::task::spawn_blocking(move || {
        let mut statement = connection.prepare(&sql).map_err(to_execution_error)?;
        odbc_schema(&mut statement)
    })
    .await
    .map_err(to_execution_error)??;
    let provider = SqlTable::new_with_schema("odbc", pool, Arc::clone(&schema), table);
    Ok((Provider::Odbc(Arc::new(provider)), schema))
}

fn schema_query(table: &TableReference) -> String {
    let name = table
        .to_vec()
        .into_iter()
        .map(
            |part| match (DefaultDialect {}).identifier_quote_style(&part) {
                Some(quote) => Ident::with_quote(quote, part).to_string(),
                None => part,
            },
        )
        .collect::<Vec<_>>()
        .join(".");
    format!("SELECT * FROM {name} WHERE 1 = 0")
}

fn without(message: &str, secrets: &[String]) -> String {
    (secrets.iter().filter(|secret| !secret.is_empty()))
        .fold(message.to_string(), |text, secret| {
            text.replace(secret, "***")
        })
}

async fn odbc_connection(
    pool: &Arc<OdbcPool>,
    secrets: Option<&[String]>,
) -> Result<OwnedMutexGuard<Connection<'static>>> {
    let connection = pool.connect().await.map_err(|error| match secrets {
        Some(secrets) => exec_datafusion_err!(
            "Cannot open ODBC connection: {}",
            without(&error.to_string(), secrets)
        ),
        None => {
            let state = match error.downcast_ref::<odbc_api::Error>() {
                Some(odbc_api::Error::Diagnostics { record, .. }) => record.state.as_str(),
                _ => "unknown",
            };
            exec_datafusion_err!("Cannot open ODBC connection (SQLSTATE {state}).")
        }
    })?;
    let connection = connection
        .as_any()
        .downcast_ref::<ODBCConnection>()
        .ok_or_else(|| internal_datafusion_err!("Expected an ODBC connection"))?;
    Ok(Arc::clone(&connection.conn).lock_owned().await)
}

async fn odbc_names(pool: &Arc<OdbcPool>, secrets: &[String]) -> Result<Vec<(String, String)>> {
    let connection = odbc_connection(pool, Some(secrets)).await?;
    tokio::task::spawn_blocking(move || {
        let text = |found: std::result::Result<Option<&str>, std::str::Utf8Error>| {
            found.ok().flatten().unwrap_or_default().to_string()
        };
        let rows = (connection.tables("", "", "", "")).map_err(to_execution_error)?;
        rows.map(|row| {
            let row = row.map_err(to_execution_error)?;
            Ok((text(row.schema.as_str()), text(row.table.as_str())))
        })
        .collect()
    })
    .await
    .map_err(to_execution_error)?
}

fn odbc_schema(cursor: &mut impl ResultSetMetadata) -> Result<SchemaRef> {
    let schema = arrow_schema_from(cursor, None, false).map_err(to_execution_error)?;
    let fields = schema
        .fields()
        .iter()
        .map(|field| {
            if matches!(field.data_type(), DataType::FixedSizeBinary(_)) {
                Arc::new(field.as_ref().clone().with_data_type(DataType::Binary))
            } else {
                Arc::clone(field)
            }
        })
        .collect::<Vec<_>>();
    Ok(Arc::new(Schema::new(fields)))
}

#[derive(Debug)]
struct DatabaseTable {
    provider: Provider,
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
        state: &dyn Session,
        projection: Option<&[usize]>,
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
        let (scan, sql) = match &self.provider {
            Provider::Adbc(table) => {
                let plan = table.scan(state, projection, &filters, limit).await?;
                let shown = displayable(plan.as_ref()).one_line().to_string();
                let sql = shown
                    .split_once("sql=")
                    .map_or(shown.as_str(), |(_, sql)| sql);
                (Scan::Adbc(plan), sql.trim_end().to_string())
            }
            Provider::Odbc(table) => {
                let sql = table.scan_to_sql(projection, &filters, None)?;
                (Scan::Odbc(Arc::clone(table), sql.clone()), sql)
            }
        };
        let schema = match projection {
            Some(columns) => Arc::new(self.schema().project(columns)?),
            None => self.schema(),
        };
        Ok(Arc::new(DatabaseScanExec::new(scan, sql, limit, schema)))
    }
}

impl DatabaseTable {
    fn same_in_the_database(&self, filter: &Expr) -> bool {
        let compares = |column: &Expr, op: &Operator, value: &Expr| {
            let (Expr::Column(column), Expr::Literal(value, _)) = (column, value) else {
                return false;
            };
            let Ok(field) = self.schema.field_with_name(&column.name) else {
                return false;
            };
            let kind = field.data_type();
            let text = matches!(kind, DataType::Utf8 | DataType::LargeUtf8)
                && *op == Operator::Eq
                && !value.to_string().contains('\\');
            *kind == value.data_type() && (kind.is_integer() || text)
        };
        match filter {
            Expr::BinaryExpr(BinaryExpr {
                left,
                op: Operator::And | Operator::Or,
                right,
            }) => self.same_in_the_database(left) && self.same_in_the_database(right),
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
enum Scan {
    Adbc(Arc<dyn ExecutionPlan>),
    Odbc(Arc<OdbcTable>, String),
}

#[derive(Debug)]
struct DatabaseScanExec {
    scan: Scan,
    sql: String,
    fetch: Option<usize>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl DatabaseScanExec {
    fn new(scan: Scan, sql: String, fetch: Option<usize>, schema: SchemaRef) -> Self {
        let properties = PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Incremental,
            Boundedness::Bounded,
        );
        Self {
            scan,
            sql,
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
        write!(f, "sql={}", self.sql)?;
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
        Some(Arc::new(Self::new(
            self.scan.clone(),
            self.sql.clone(),
            fetch,
            self.schema(),
        )))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let schema = self.schema();
        let result = match &self.scan {
            Scan::Adbc(plan) => {
                datafusion::physical_plan::execute_stream(Arc::clone(plan), context)
            }
            Scan::Odbc(table, sql) => {
                Ok(self.read_odbc(table, sql, context.session_config().batch_size()))
            }
        };
        let stream = futures::stream::iter([result])
            .try_flatten()
            .map(move |batch| {
                let batch = batch?;
                if schema.fields().is_empty() {
                    return Ok(batch.project(&[])?);
                }
                let actual = batch.schema();
                let changed = (schema.fields().iter().zip(actual.fields()))
                    .find(|(was, is)| was.name() != is.name() || was.data_type() != is.data_type());
                match changed {
                    Some((was, is)) => datafusion::common::exec_err!(
                        "Database schema changed since registration: column {} {} is now {} {}",
                        was.name(),
                        was.data_type(),
                        is.name(),
                        is.data_type()
                    ),
                    None => Ok(batch),
                }
            });
        let rows = Box::pin(RecordBatchStreamAdapter::new(self.schema(), stream));
        Ok(Box::pin(LimitStream::new(
            rows,
            0,
            self.fetch,
            BaselineMetrics::new(&self.metrics, partition),
        )))
    }
}

impl DatabaseScanExec {
    fn read_odbc(
        &self,
        table: &OdbcTable,
        sql: &str,
        batch_rows: usize,
    ) -> SendableRecordBatchStream {
        let mut stream = RecordBatchReceiverStreamBuilder::new(self.schema(), 1);
        let sender = stream.tx();
        let pool = table.clone_pool();
        let sql = sql.to_string();
        stream.spawn(async move {
            let connection = odbc_connection(&pool, None).await?;
            tokio::task::spawn_blocking(move || {
                let mut cursor = connection
                    .execute(&sql, (), None)
                    .map_err(to_execution_error)?
                    .ok_or_else(|| exec_datafusion_err!("ODBC returned no result set"))?;
                let schema = odbc_schema(&mut cursor)?;
                let reader = OdbcReaderBuilder::new()
                    .with_schema(schema)
                    .with_fallibale_allocations(true)
                    .with_max_num_rows_per_batch(batch_rows)
                    .build(cursor)
                    .map_err(to_execution_error)?;
                for batch in reader {
                    if sender.blocking_send(Ok(batch?)).is_err() {
                        break;
                    }
                }
                Ok(())
            })
            .await
            .map_err(to_execution_error)?
        });
        stream.build()
    }
}
