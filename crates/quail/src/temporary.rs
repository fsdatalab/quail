use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use datafusion::catalog::{
    CatalogProvider, CatalogProviderList, MemorySchemaProvider, SchemaProvider, TableProvider,
};
use datafusion::common::{ResolvedTableReference, Result};
use datafusion::logical_expr::TableType;

type Schemas = HashMap<(Arc<str>, Arc<str>), Arc<MemorySchemaProvider>>;

#[derive(Debug, Clone, Default)]
pub(crate) struct TemporaryTables(Arc<Mutex<Schemas>>);

impl TemporaryTables {
    fn schema(&self, catalog: &Arc<str>, schema: &Arc<str>) -> Arc<MemorySchemaProvider> {
        let mut schemas = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let named = (Arc::clone(catalog), Arc::clone(schema));
        Arc::clone(schemas.entry(named).or_default())
    }

    pub(crate) async fn table(
        &self,
        name: &ResolvedTableReference,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        let schema = self.schema(&name.catalog, &name.schema);
        schema.table(&name.table).await
    }

    pub(crate) fn replace(
        &self,
        name: &ResolvedTableReference,
        table: Arc<dyn TableProvider>,
    ) -> Result<()> {
        let schema = self.schema(&name.catalog, &name.schema);
        schema.deregister_table(&name.table)?;
        schema.register_table(name.table.to_string(), table)?;
        Ok(())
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
            shared: self.shared.schema(name)?,
            temporary: self.temporary.schema(&self.name, &name.into()),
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
    shared: Arc<dyn SchemaProvider>,
    temporary: Arc<MemorySchemaProvider>,
}

impl Schema {
    fn holding(&self, table: &str) -> &dyn SchemaProvider {
        match self.temporary.table_exist(table) {
            true => self.temporary.as_ref(),
            false => self.shared.as_ref(),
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
        names.retain(|name| !self.temporary.table_exist(name));
        names.extend(self.temporary.table_names());
        names
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        self.holding(name).table(name).await
    }

    async fn table_type(&self, name: &str) -> Result<Option<TableType>> {
        self.holding(name).table_type(name).await
    }

    fn register_table(
        &self,
        name: String,
        table: Arc<dyn TableProvider>,
    ) -> Result<Option<Arc<dyn TableProvider>>> {
        self.shared.register_table(name, table)
    }

    fn deregister_table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        self.holding(name).deregister_table(name)
    }

    fn table_exist(&self, name: &str) -> bool {
        self.holding(name).table_exist(name)
    }
}
