use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, TimeUnit};
use datafusion::catalog::{CatalogProvider, SchemaProvider, TableProvider};
use datafusion::common::{
    DFSchema, Result, ScalarValue, exec_datafusion_err, plan_datafusion_err, plan_err,
};
use datafusion::datasource::{provider_as_source, source_as_provider};
use datafusion::execution::context::ExecutionProps;
use datafusion::logical_expr::planner::{
    PlannedRelation, RelationPlanner, RelationPlannerContext, RelationPlanning,
};
use datafusion::logical_expr::{Expr, LogicalPlanBuilder, TableType};
use datafusion::optimizer::simplify_expressions::{ExprSimplifier, SimplifyContext};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, TableFactor, TableVersion};
use iceberg::inspect::MetadataTableType;
use iceberg::io::StorageFactory;
use iceberg::table::Table;
use iceberg::util::snapshot::snapshot_id_as_of_time;
use iceberg::{Catalog, CatalogBuilder, ErrorKind, NamespaceIdent, TableIdent};
use iceberg_datafusion::metadata::IcebergMetadataTableProvider;
use iceberg_datafusion::{
    DataFileConcurrencyLimit, IcebergDataFusionConfig, IcebergTableProvider, IcebergTableSource,
};
use iceberg_storage_opendal::OpenDalResolvingStorageFactory;

const DEFAULT_CACHE_TTL_MS: u64 = 30_000;
const DEFAULT_DATA_FILE_CONCURRENCY_LIMIT: usize = 2;
const MAX_CACHED_TABLES: usize = 256;
const CACHE_TTL_PROPERTY: &str = "metadata-cache-ttl-ms";

pub fn configure_session(context: &SessionContext) {
    let state = context.state_ref();
    let mut state = state.write();
    let config = state.config_mut();
    if config
        .options()
        .extensions
        .get::<IcebergDataFusionConfig>()
        .is_none()
    {
        let mut iceberg = IcebergDataFusionConfig::default();
        iceberg.execution.data_file_concurrency_limit =
            DataFileConcurrencyLimit::Fixed(DEFAULT_DATA_FILE_CONCURRENCY_LIMIT);
        config.options_mut().extensions.insert(iceberg);
    }
    let _ = state.register_relation_planner(Arc::new(IcebergTimeTravelPlanner));
}

pub(crate) fn open(
    name: &str,
    kind: &str,
    uri: String,
    mut options: HashMap<String, String>,
) -> Result<quail::Attached> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let cache_ttl = parse_cache_ttl(options.remove(CACHE_TTL_PROPERTY))?;
    let secrets = collect_secrets(&uri, &options);
    if !uri.is_empty() && !options.contains_key("uri") {
        options.insert("uri".to_string(), uri);
    }
    if let Some(warehouse) = options.get_mut("warehouse")
        && warehouse.starts_with('/')
    {
        *warehouse = format!("file://{warehouse}");
    }
    let runtime = Arc::new(quail::runtime()?);
    let handle = runtime.handle().clone();
    let iceberg_runtime = iceberg::Runtime::new(&runtime);
    let catalog_name = name.to_string();
    let kind_owned = kind.to_string();
    let catalog = block_on_handle(&handle, async move {
        load_catalog(&kind_owned, catalog_name, options, iceberg_runtime).await
    })
    .map_err(|error| {
        let message = crate::without(&error.to_string(), &secrets);
        exec_datafusion_err!("Cannot open Iceberg {kind} catalog: {message}")
    })?;
    let schemas = Arc::new(IcebergCatalog {
        catalog,
        runtime: Some(runtime),
        cache: Arc::new(TableCache::new(cache_ttl)),
        secrets: Arc::new(secrets),
    });
    Ok(quail::Attached {
        tables: None,
        schemas,
    })
}

async fn load_catalog(
    kind: &str,
    name: String,
    options: HashMap<String, String>,
    runtime: iceberg::Runtime,
) -> Result<Arc<dyn Catalog>> {
    let storage: Arc<dyn StorageFactory> = Arc::new(OpenDalResolvingStorageFactory::new());
    let build = |error: iceberg::Error| exec_datafusion_err!("{error}");
    match kind {
        #[cfg(feature = "iceberg-rest")]
        "rest" => {
            let catalog = iceberg_catalog_rest::RestCatalogBuilder::default()
                .with_storage_factory(storage)
                .with_runtime(runtime)
                .load(name, options)
                .await
                .map_err(build)?;
            Ok(Arc::new(catalog))
        }
        #[cfg(feature = "iceberg-sql")]
        "sql" => {
            sqlx::any::install_default_drivers();
            let catalog = iceberg_catalog_sql::SqlCatalogBuilder::default()
                .with_storage_factory(storage)
                .with_runtime(runtime)
                .load(name, options)
                .await
                .map_err(build)?;
            Ok(Arc::new(catalog))
        }
        #[cfg(feature = "iceberg-glue")]
        "glue" => {
            let catalog = iceberg_catalog_glue::GlueCatalogBuilder::default()
                .with_storage_factory(storage)
                .with_runtime(runtime)
                .load(name, options)
                .await
                .map_err(build)?;
            Ok(Arc::new(catalog))
        }
        #[cfg(feature = "iceberg-s3tables")]
        "s3tables" => {
            let catalog = iceberg_catalog_s3tables::S3TablesCatalogBuilder::default()
                .with_storage_factory(storage)
                .with_runtime(runtime)
                .load(name, options)
                .await
                .map_err(build)?;
            Ok(Arc::new(catalog))
        }
        #[cfg(feature = "iceberg-hms")]
        "hms" => {
            let catalog = iceberg_catalog_hms::HmsCatalogBuilder::default()
                .with_storage_factory(storage)
                .with_runtime(runtime)
                .load(name, options)
                .await
                .map_err(build)?;
            Ok(Arc::new(catalog))
        }
        other if matches!(other, "rest" | "sql" | "glue" | "s3tables" | "hms") => plan_err!(
            "Iceberg catalog type {other:?} is not enabled in this build; \
             rebuild with Cargo feature `iceberg-{other}`"
        ),
        other => plan_err!("Unsupported Iceberg catalog type {other:?}"),
    }
}

fn parse_cache_ttl(value: Option<String>) -> Result<Duration> {
    let Some(value) = value else {
        return Ok(Duration::from_millis(DEFAULT_CACHE_TTL_MS));
    };
    let ms = value.parse::<u64>().map_err(|_| {
        plan_datafusion_err!(
            "Invalid {CACHE_TTL_PROPERTY} value {value:?}; expected non-negative milliseconds"
        )
    })?;
    Ok(Duration::from_millis(ms))
}

fn collect_secrets(uri: &str, options: &HashMap<String, String>) -> Vec<String> {
    let mut secrets = Vec::new();
    if let Some((_, rest)) = uri.split_once("://")
        && let Some((userinfo, _)) = rest.rsplit_once('@')
        && let Some((_, password)) = userinfo.split_once(':')
        && !password.is_empty()
    {
        secrets.push(password.to_string());
    }
    for (key, value) in options {
        if value.is_empty() {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        let sensitive = lower.contains("secret")
            || lower.contains("token")
            || lower.contains("password")
            || lower.contains("pwd")
            || lower.contains("credential")
            || lower.contains("auth")
            || lower.ends_with("-key")
            || lower.ends_with(".key");
        if sensitive {
            secrets.push(value.clone());
        }
    }
    secrets
}

fn block_on_handle<F>(handle: &tokio::runtime::Handle, future: F) -> F::Output
where
    F: std::future::Future + Send,
    F::Output: Send,
{
    if tokio::runtime::Handle::try_current().is_ok() {
        std::thread::scope(|scope| {
            scope
                .spawn(|| handle.block_on(future))
                .join()
                .expect("iceberg catalog lookup thread")
        })
    } else {
        handle.block_on(future)
    }
}

#[derive(Debug)]
struct TableCache {
    ttl: Duration,
    entries: RwLock<HashMap<TableIdent, (Instant, Table)>>,
}

impl TableCache {
    fn new(ttl: Duration) -> Self {
        Self {
            ttl,
            entries: RwLock::default(),
        }
    }

    fn get(&self, ident: &TableIdent) -> Option<Table> {
        if self.ttl.is_zero() {
            return None;
        }
        let entries = self.entries.read().unwrap_or_else(PoisonError::into_inner);
        entries
            .get(ident)
            .filter(|(inserted, _)| inserted.elapsed() < self.ttl)
            .map(|(_, table)| table.clone())
    }

    fn insert(&self, ident: TableIdent, table: Table) {
        if self.ttl.is_zero() {
            return;
        }
        let mut entries = self.entries.write().unwrap_or_else(PoisonError::into_inner);
        if entries.len() >= MAX_CACHED_TABLES && !entries.contains_key(&ident) {
            entries.retain(|_, (inserted, _)| inserted.elapsed() < self.ttl);
            if entries.len() >= MAX_CACHED_TABLES
                && let Some(oldest) = entries
                    .iter()
                    .min_by_key(|(_, (inserted, _))| *inserted)
                    .map(|(key, _)| key.clone())
            {
                entries.remove(&oldest);
            }
        }
        entries.insert(ident, (Instant::now(), table));
    }
}

#[derive(Debug)]
struct IcebergCatalog {
    catalog: Arc<dyn Catalog>,
    runtime: Option<Arc<tokio::runtime::Runtime>>,
    cache: Arc<TableCache>,
    secrets: Arc<Vec<String>>,
}

impl Drop for IcebergCatalog {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take().and_then(Arc::into_inner) {
            runtime.shutdown_background();
        }
    }
}

impl CatalogProvider for IcebergCatalog {
    fn schema_names(&self) -> Vec<String> {
        let Some(runtime) = self.runtime.as_ref() else {
            return Vec::new();
        };
        let catalog = Arc::clone(&self.catalog);
        let found = block_on_handle(runtime.handle(), async move {
            catalog.list_namespaces(None).await
        });
        found
            .unwrap_or_default()
            .into_iter()
            .map(|namespace| namespace.to_string())
            .collect()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        let runtime = Arc::clone(self.runtime.as_ref()?);
        Some(Arc::new(IcebergNamespace {
            catalog: Arc::clone(&self.catalog),
            runtime,
            cache: Arc::clone(&self.cache),
            secrets: Arc::clone(&self.secrets),
            namespace: NamespaceIdent::new(name.to_string()),
        }))
    }
}

#[derive(Debug)]
struct IcebergNamespace {
    catalog: Arc<dyn Catalog>,
    runtime: Arc<tokio::runtime::Runtime>,
    cache: Arc<TableCache>,
    secrets: Arc<Vec<String>>,
    namespace: NamespaceIdent,
}

impl IcebergNamespace {
    async fn load_table(&self, table_name: &str) -> Result<Option<Table>> {
        let ident = TableIdent::new(self.namespace.clone(), table_name.to_string());
        if let Some(cached) = self.cache.get(&ident) {
            return Ok(Some(cached));
        }
        let table = match self.catalog.load_table(&ident).await {
            Ok(table) => table,
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::TableNotFound | ErrorKind::NamespaceNotFound
                ) =>
            {
                return Ok(None);
            }
            Err(error) => {
                let message = crate::without(&error.to_string(), &self.secrets);
                return Err(exec_datafusion_err!(
                    "Cannot read Iceberg table {ident}: {message}"
                ));
            }
        };
        let table = table.with_runtime(iceberg::Runtime::new(&self.runtime));
        self.cache.insert(ident, table.clone());
        Ok(Some(table))
    }
}

#[async_trait]
impl SchemaProvider for IcebergNamespace {
    fn table_names(&self) -> Vec<String> {
        let catalog = Arc::clone(&self.catalog);
        let namespace = self.namespace.clone();
        let found = block_on_handle(self.runtime.handle(), async move {
            catalog.list_tables(&namespace).await
        });
        found
            .unwrap_or_default()
            .into_iter()
            .map(|table| table.name)
            .collect()
    }

    async fn table_type(&self, _name: &str) -> Result<Option<TableType>> {
        Ok(Some(TableType::Base))
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let (table_name, metadata_kind) = match name.split_once('$') {
            Some((table_name, metadata_name)) => {
                let kind = MetadataTableType::try_from(metadata_name)
                    .map_err(|error| plan_datafusion_err!("{error}"))?;
                (table_name, Some(kind))
            }
            None => (name, None),
        };
        let Some(table) = self.load_table(table_name).await? else {
            return Ok(None);
        };
        let provider: Arc<dyn TableProvider> = match metadata_kind {
            Some(kind) => Arc::new(IcebergMetadataTableProvider::try_new(table, kind)?),
            None => Arc::new(IcebergTableProvider::from_table(table, None)?),
        };
        Ok(Some(provider))
    }

    fn table_exist(&self, _name: &str) -> bool {
        false
    }

    fn register_table(
        &self,
        _name: String,
        _table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        plan_err!("Attached Iceberg catalogs are read-only")
    }

    fn deregister_table(&self, _name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        plan_err!("Attached Iceberg catalogs are read-only")
    }
}

#[derive(Debug)]
struct IcebergTimeTravelPlanner;

impl RelationPlanner for IcebergTimeTravelPlanner {
    fn plan_relation(
        &self,
        relation: TableFactor,
        context: &mut dyn RelationPlannerContext,
    ) -> Result<RelationPlanning> {
        let TableFactor::Table {
            name,
            alias,
            version: Some(version),
            ..
        } = relation
        else {
            return Ok(RelationPlanning::Original(Box::new(relation)));
        };
        let table_ref = context.object_name_to_table_reference(name)?;
        if context.get_cte(&table_ref).is_some() {
            return plan_err!(
                "Time-travel clauses ({version}) are only supported for attached Iceberg tables; \
                 {table_ref} is a CTE"
            );
        }
        let source = context
            .context_provider()
            .get_table_source(table_ref.clone())?;
        let provider = source_as_provider(&source)?;
        let Some(iceberg) = provider.downcast_ref::<IcebergTableProvider>() else {
            return plan_err!(
                "Time-travel clauses ({version}) are only supported for attached Iceberg tables; \
                 {table_ref} is not an Iceberg table"
            );
        };
        let IcebergTableSource::Static { table, .. } = iceberg.source() else {
            return plan_err!("Time-travel clauses ({version}) require a loaded Iceberg table");
        };
        let snapshot_id = resolve_table_version(table, version, context)?;
        let pinned = IcebergTableProvider::from_table(table.clone(), Some(snapshot_id))?;
        let scan = LogicalPlanBuilder::scan(table_ref, provider_as_source(Arc::new(pinned)), None)?
            .build()?;
        Ok(RelationPlanning::Planned(Box::new(PlannedRelation::new(
            scan, alias,
        ))))
    }
}

fn evaluate_constant(
    expr: SqlExpr,
    context: &mut dyn RelationPlannerContext,
) -> Result<ScalarValue> {
    let empty = Arc::new(DFSchema::empty());
    let logical = context.sql_to_expr(expr, &empty)?;
    let props = ExecutionProps::new();
    let simplify = SimplifyContext::builder()
        .with_schema(Arc::clone(&empty))
        .with_config_options(Arc::new(context.context_provider().options().clone()))
        .with_query_execution_start_time(props.query_execution_start_time)
        .build();
    let simplifier = ExprSimplifier::new(simplify);
    let coerced = simplifier.coerce(logical, &empty)?;
    match simplifier.simplify(coerced)? {
        Expr::Literal(scalar, _) => Ok(scalar),
        other => plan_err!("Time-travel expression must evaluate to a constant, got {other}"),
    }
}

fn resolve_table_version(
    table: &Table,
    version: TableVersion,
    context: &mut dyn RelationPlannerContext,
) -> Result<i64> {
    let metadata = table.metadata();
    match version {
        TableVersion::VersionAsOf(expr) => {
            let scalar = evaluate_constant(expr, context)?;
            let id = match scalar {
                ScalarValue::Int8(Some(value)) => i64::from(value),
                ScalarValue::Int16(Some(value)) => i64::from(value),
                ScalarValue::Int32(Some(value)) => i64::from(value),
                ScalarValue::Int64(Some(value)) => value,
                ScalarValue::UInt8(Some(value)) => i64::from(value),
                ScalarValue::UInt16(Some(value)) => i64::from(value),
                ScalarValue::UInt32(Some(value)) => i64::from(value),
                ScalarValue::UInt64(Some(value)) => i64::try_from(value).map_err(|_| {
                    plan_datafusion_err!("VERSION AS OF snapshot id out of range: {value}")
                })?,
                other => {
                    return plan_err!("VERSION AS OF expects an integer snapshot id, got {other}");
                }
            };
            if metadata.snapshot_by_id(id).is_none() {
                return plan_err!(
                    "Snapshot id {id} not found in Iceberg table {}",
                    table.identifier()
                );
            }
            Ok(id)
        }
        TableVersion::TimestampAsOf(expr) | TableVersion::ForSystemTimeAsOf(expr) => {
            let scalar = evaluate_constant(expr, context)?;
            let timestamp_ms = scalar_to_timestamp_ms(scalar)?;
            let id = snapshot_id_as_of_time(&table.metadata_ref(), timestamp_ms).map_err(|_| {
                plan_datafusion_err!(
                    "No snapshot found in Iceberg table {} at or before timestamp {timestamp_ms} ms",
                    table.identifier()
                )
            })?;
            if metadata.snapshot_by_id(id).is_none() {
                return plan_err!(
                    "Snapshot id {id} resolved from timestamp {timestamp_ms} ms has expired in \
                     Iceberg table {}",
                    table.identifier()
                );
            }
            Ok(id)
        }
        other => plan_err!(
            "Unsupported time-travel clause ({other}); use VERSION AS OF or TIMESTAMP AS OF"
        ),
    }
}

fn scalar_to_timestamp_ms(scalar: ScalarValue) -> Result<i64> {
    if scalar.is_null() {
        return plan_err!("TIMESTAMP AS OF expression evaluated to NULL");
    }
    if scalar.data_type().is_integer() {
        let ScalarValue::Int64(Some(seconds)) = scalar.cast_to(&DataType::Int64)? else {
            return plan_err!("TIMESTAMP AS OF epoch seconds out of range");
        };
        return seconds.checked_mul(1_000).ok_or_else(|| {
            plan_datafusion_err!("TIMESTAMP AS OF epoch seconds out of range: {seconds}")
        });
    }
    if scalar.data_type().is_numeric() {
        let ScalarValue::Float64(Some(seconds)) = scalar.cast_to(&DataType::Float64)? else {
            return plan_err!("TIMESTAMP AS OF numeric value is invalid");
        };
        if !seconds.is_finite() {
            return plan_err!("TIMESTAMP AS OF numeric value must be finite");
        }
        let ms = (seconds * 1_000.0).round();
        if ms < i64::MIN as f64 || ms > i64::MAX as f64 {
            return plan_err!("TIMESTAMP AS OF epoch seconds out of range: {seconds}");
        }
        return Ok(ms as i64);
    }
    let target = DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()));
    match scalar.cast_to(&target)? {
        ScalarValue::TimestampMillisecond(Some(ms), _) => Ok(ms),
        other => plan_err!("Invalid TIMESTAMP AS OF value: {other}"),
    }
}
