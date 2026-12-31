use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use bytes::Bytes;
use datafusion::catalog::{CatalogProvider, SchemaProvider, TableProvider};
use datafusion::common::{Result, exec_datafusion_err, plan_datafusion_err, plan_err};
use datafusion::logical_expr::TableType;
use datafusion::prelude::SessionContext;
use futures::StreamExt;
use futures::stream::BoxStream;
use iceberg::inspect::MetadataTableType;
use iceberg::io::{
    FileMetadata, FileRead, FileWrite, InputFile, OutputFile, Storage, StorageConfig,
    StorageFactory,
};
use iceberg::table::Table;
use iceberg::util::snapshot::snapshot_id_as_of_time;
use iceberg::{Catalog, ErrorKind, NamespaceIdent, TableIdent};
use iceberg_catalog_loader::CatalogLoader;
use iceberg_datafusion::metadata::IcebergMetadataTableProvider;
use iceberg_datafusion::{DataFileConcurrencyLimit, IcebergDataFusionConfig, IcebergTableProvider};
use iceberg_storage_opendal::OpenDalResolvingStorageFactory;
use serde::{Deserialize, Serialize};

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
}

pub(crate) fn open(
    name: &str,
    kind: &str,
    uri: String,
    mut options: HashMap<String, String>,
) -> Result<quail::Attached> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    sqlx::any::install_default_drivers();
    let cache_ttl = parse_cache_ttl(options.remove(CACHE_TTL_PROPERTY))?;
    let secrets = collect_secrets(&uri, &options);
    if !uri.is_empty() && !options.contains_key("uri") {
        options.insert("uri".to_string(), uri);
    }
    let runtime = Arc::new(quail::runtime()?);
    let handle = runtime.handle().clone();
    let iceberg_runtime = iceberg::Runtime::new(&runtime);
    let catalog_name = name.to_string();
    let kind_owned = kind.to_string();
    let catalog = block_on_handle(&handle, async move {
        CatalogLoader::from(kind_owned.as_str())
            .with_storage_factory(Arc::new(ResolvingStorageFactory))
            .with_runtime(iceberg_runtime)
            .load(catalog_name, options)
            .await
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
    let versioned = Arc::clone(&schemas) as Arc<dyn quail::VersionedCatalog>;
    Ok(quail::Attached {
        tables: None,
        schemas,
        versioned: Some(versioned),
    })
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

    fn invalidate(&self, ident: &TableIdent) {
        let mut entries = self.entries.write().unwrap_or_else(PoisonError::into_inner);
        entries.remove(ident);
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

#[async_trait]
impl quail::VersionedCatalog for IcebergCatalog {
    async fn table_at(
        &self,
        schema: &str,
        table: &str,
        version: &quail::SnapshotSpec,
    ) -> Result<(i64, Arc<dyn TableProvider>)> {
        if table.contains('$') {
            return plan_err!(
                "Time-travel clauses are not supported on Iceberg metadata tables ({table})"
            );
        }
        let runtime = Arc::clone(
            self.runtime
                .as_ref()
                .ok_or_else(|| exec_datafusion_err!("Iceberg catalog runtime is closed"))?,
        );
        let namespace = IcebergNamespace {
            catalog: Arc::clone(&self.catalog),
            runtime,
            cache: Arc::clone(&self.cache),
            secrets: Arc::clone(&self.secrets),
            namespace: NamespaceIdent::new(schema.to_string()),
        };
        let ident = TableIdent::new(namespace.namespace.clone(), table.to_string());
        let (loaded, from_cache) = match self.cache.get(&ident) {
            Some(cached) => (cached, true),
            None => match namespace.load_fresh_table(&ident).await? {
                Some(fresh) => (fresh, false),
                None => return plan_err!("table '{schema}.{table}' not found"),
            },
        };
        let (resolved_table, snapshot_id) = match resolve_snapshot(&loaded, version) {
            Ok(snapshot_id) => (loaded, snapshot_id),
            Err(_) if from_cache => {
                self.cache.invalidate(&ident);
                let fresh = namespace
                    .load_fresh_table(&ident)
                    .await?
                    .ok_or_else(|| plan_datafusion_err!("table '{schema}.{table}' not found"))?;
                let snapshot_id = resolve_snapshot(&fresh, version)?;
                (fresh, snapshot_id)
            }
            Err(error) => return Err(error),
        };
        let provider = Arc::new(IcebergTableProvider::from_table(
            resolved_table,
            Some(snapshot_id),
        )?);
        Ok((snapshot_id, provider))
    }
}

fn resolve_snapshot(table: &Table, version: &quail::SnapshotSpec) -> Result<i64> {
    let metadata = table.metadata();
    match version {
        quail::SnapshotSpec::Id(id) => {
            if metadata.snapshot_by_id(*id).is_some() {
                Ok(*id)
            } else {
                plan_err!(
                    "Snapshot id {id} not found in Iceberg table {}",
                    table.identifier()
                )
            }
        }
        quail::SnapshotSpec::Ref(name) => {
            if let Some(snapshot) = metadata.snapshot_for_ref(name) {
                return Ok(snapshot.snapshot_id());
            }
            if let Ok(id) = name.parse::<i64>()
                && metadata.snapshot_by_id(id).is_some()
            {
                return Ok(id);
            }
            plan_err!(
                "Snapshot ref {name:?} not found in Iceberg table {}",
                table.identifier()
            )
        }
        quail::SnapshotSpec::TimestampMs(timestamp_ms) => {
            let id = snapshot_id_as_of_time(&table.metadata_ref(), *timestamp_ms).map_err(
                |_| {
                    plan_datafusion_err!(
                        "No snapshot found in Iceberg table {} at or before timestamp {timestamp_ms} ms",
                        table.identifier()
                    )
                },
            )?;
            if metadata.snapshot_by_id(id).is_none() {
                return plan_err!(
                    "Snapshot id {id} resolved from timestamp {timestamp_ms} ms has expired in Iceberg table {}",
                    table.identifier()
                );
            }
            Ok(id)
        }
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
        self.load_fresh_table(&ident).await
    }

    async fn load_fresh_table(&self, ident: &TableIdent) -> Result<Option<Table>> {
        let table = match self.catalog.load_table(ident).await {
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
        self.cache.insert(ident.clone(), table.clone());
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

fn normalize_path(path: &str) -> Cow<'_, str> {
    if path.contains("://") || path.starts_with("file:") || path.starts_with("memory:") {
        Cow::Borrowed(path)
    } else if path.starts_with('/') {
        Cow::Owned(format!("file://{path}"))
    } else {
        Cow::Borrowed(path)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ResolvingStorageFactory;

#[typetag::serde]
impl StorageFactory for ResolvingStorageFactory {
    fn build(&self, config: &StorageConfig) -> iceberg::Result<Arc<dyn Storage>> {
        let inner = OpenDalResolvingStorageFactory::new().build(config)?;
        Ok(Arc::new(ResolvingStorage { inner }))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct ResolvingStorage {
    inner: Arc<dyn Storage>,
}

#[async_trait]
#[typetag::serde]
impl Storage for ResolvingStorage {
    async fn exists(&self, path: &str) -> iceberg::Result<bool> {
        let path = normalize_path(path);
        self.inner.exists(&path).await
    }

    async fn metadata(&self, path: &str) -> iceberg::Result<FileMetadata> {
        let path = normalize_path(path);
        self.inner.metadata(&path).await
    }

    async fn read(&self, path: &str) -> iceberg::Result<Bytes> {
        let path = normalize_path(path);
        self.inner.read(&path).await
    }

    async fn reader(&self, path: &str) -> iceberg::Result<Box<dyn FileRead>> {
        let path = normalize_path(path);
        self.inner.reader(&path).await
    }

    async fn write(&self, path: &str, bs: Bytes) -> iceberg::Result<()> {
        let path = normalize_path(path);
        self.inner.write(&path, bs).await
    }

    async fn writer(&self, path: &str) -> iceberg::Result<Box<dyn FileWrite>> {
        let path = normalize_path(path);
        self.inner.writer(&path).await
    }

    async fn delete(&self, path: &str) -> iceberg::Result<()> {
        let path = normalize_path(path);
        self.inner.delete(&path).await
    }

    async fn delete_prefix(&self, path: &str) -> iceberg::Result<()> {
        let path = normalize_path(path);
        self.inner.delete_prefix(&path).await
    }

    async fn delete_stream(&self, paths: BoxStream<'static, String>) -> iceberg::Result<()> {
        let normalized = paths.map(|path| normalize_path(&path).into_owned()).boxed();
        self.inner.delete_stream(normalized).await
    }

    fn new_input(&self, path: &str) -> iceberg::Result<InputFile> {
        let path = normalize_path(path);
        self.inner.new_input(&path)
    }

    fn new_output(&self, path: &str) -> iceberg::Result<OutputFile> {
        let path = normalize_path(path);
        self.inner.new_output(&path)
    }
}
