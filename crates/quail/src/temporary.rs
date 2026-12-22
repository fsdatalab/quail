use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use datafusion::catalog::{CatalogProvider, CatalogProviderList, SchemaProvider, TableProvider};
use datafusion::common::{ResolvedTableReference, Result};
use datafusion::logical_expr::TableType;

type Held = HashMap<ResolvedTableReference, Arc<dyn TableProvider>>;

#[derive(Debug, Clone, Default)]
pub(crate) struct TemporaryTables(Arc<Mutex<Held>>);

impl TemporaryTables {
    fn held(&self) -> MutexGuard<'_, Held> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn table(&self, name: &ResolvedTableReference) -> Option<Arc<dyn TableProvider>> {
        self.held().get(name).cloned()
    }

    pub(crate) fn replace(&self, name: ResolvedTableReference, table: Arc<dyn TableProvider>) {
        self.held().insert(name, table);
    }

    pub(crate) fn over(
        &self,
        shared: Arc<dyn CatalogProviderList>,
    ) -> Arc<dyn CatalogProviderList> {
        Arc::new(Catalogs {
            shared,
            temporary: self.clone(),
        })
    }
}

#[derive(Debug)]
struct Catalogs {
    shared: Arc<dyn CatalogProviderList>,
    temporary: TemporaryTables,
}

impl CatalogProviderList for Catalogs {
    fn register_catalog(
        &self,
        name: String,
        catalog: Arc<dyn CatalogProvider>,
    ) -> Option<Arc<dyn CatalogProvider>> {
        self.shared.register_catalog(name, catalog)
    }

    fn catalog_names(&self) -> Vec<String> {
        self.shared.catalog_names()
    }

    fn catalog(&self, name: &str) -> Option<Arc<dyn CatalogProvider>> {
        Some(Arc::new(Catalog {
            name: name.into(),
            shared: self.shared.catalog(name)?,
            temporary: self.temporary.clone(),
        }))
    }
}

#[derive(Debug)]
struct Catalog {
    name: Arc<str>,
    shared: Arc<dyn CatalogProvider>,
    temporary: TemporaryTables,
}

impl CatalogProvider for Catalog {
    fn schema_names(&self) -> Vec<String> {
        self.shared.schema_names()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        Some(Arc::new(Schema {
            catalog: Arc::clone(&self.name),
            name: name.into(),
            shared: self.shared.schema(name)?,
            temporary: self.temporary.clone(),
        }))
    }

    fn register_schema(
        &self,
        name: &str,
        schema: Arc<dyn SchemaProvider>,
    ) -> Result<Option<Arc<dyn SchemaProvider>>> {
        self.shared.register_schema(name, schema)
    }

    fn deregister_schema(
        &self,
        name: &str,
        cascade: bool,
    ) -> Result<Option<Arc<dyn SchemaProvider>>> {
        self.shared.deregister_schema(name, cascade)
    }
}

#[derive(Debug)]
struct Schema {
    catalog: Arc<str>,
    name: Arc<str>,
    shared: Arc<dyn SchemaProvider>,
    temporary: TemporaryTables,
}

impl Schema {
    fn named(&self, table: &str) -> ResolvedTableReference {
        ResolvedTableReference {
            catalog: Arc::clone(&self.catalog),
            schema: Arc::clone(&self.name),
            table: table.into(),
        }
    }
}

#[async_trait]
impl SchemaProvider for Schema {
    fn owner_name(&self) -> Option<&str> {
        self.shared.owner_name()
    }

    fn table_names(&self) -> Vec<String> {
        let mut names = self.shared.table_names();
        for table in self.temporary.held().keys() {
            let here = table.catalog == self.catalog && table.schema == self.name;
            if here && !names.iter().any(|name| **name == *table.table) {
                names.push(table.table.to_string());
            }
        }
        names
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        match self.temporary.table(&self.named(name)) {
            Some(table) => Ok(Some(table)),
            None => self.shared.table(name).await,
        }
    }

    async fn table_type(&self, name: &str) -> Result<Option<TableType>> {
        match self.temporary.table(&self.named(name)) {
            Some(table) => Ok(Some(table.table_type())),
            None => self.shared.table_type(name).await,
        }
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        self.shared.register_table(name, table)
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        let temporary = self.temporary.held().remove(&self.named(name));
        match temporary {
            Some(table) => Ok(Some(table)),
            None => self.shared.deregister_table(name),
        }
    }

    fn table_exist(&self, name: &str) -> bool {
        self.temporary.table(&self.named(name)).is_some() || self.shared.table_exist(name)
    }
}
