use std::collections::HashMap;
use std::error::Error;
use std::sync::Arc;

use adbc_core::options::{AdbcVersion, OptionDatabase, OptionValue};
use adbc_core::{Driver, LOAD_FLAG_DEFAULT};
use adbc_driver_manager::ManagedDriver;
use datafusion::catalog::TableProvider;
use datafusion::common::{DataFusionError, Result};
use datafusion_table_providers_adbc::AdbcTableFactory;
use datafusion_table_providers_adbc::pool::AdbcConnectionPoolBuilder;
use datafusion_table_providers_odbc::ODBCTableFactory;
use datafusion_table_providers_odbc::pool::ODBCPool;
use pyo3::FromPyObject;

#[derive(FromPyObject)]
pub enum DatabaseTable {
    Adbc {
        driver: String,
        uri: Option<String>,
        table: String,
        db_kwargs: HashMap<String, String>,
    },
    Odbc {
        connection_string: String,
        table: String,
    },
}

fn external(error: impl Into<Box<dyn Error + Send + Sync>>) -> DataFusionError {
    DataFusionError::External(error.into())
}

impl DatabaseTable {
    pub async fn provider(self) -> Result<Arc<dyn TableProvider>> {
        match self {
            Self::Adbc {
                driver,
                uri,
                table,
                db_kwargs,
            } => {
                let mut driver = ManagedDriver::load_from_name(
                    driver,
                    None,
                    AdbcVersion::V110,
                    LOAD_FLAG_DEFAULT,
                    None,
                )
                .map_err(external)?;
                let options = (uri.into_iter().map(|uri| (OptionDatabase::Uri, uri)))
                    .chain((db_kwargs.into_iter()).map(|(key, value)| (key.as_str().into(), value)))
                    .map(|(key, value)| (key, OptionValue::String(value)));
                let database = driver.new_database_with_opts(options).map_err(external)?;
                let pool = AdbcConnectionPoolBuilder::new(database)
                    .with_min_idle(Some(0))
                    .build()
                    .map_err(external)?;
                AdbcTableFactory::new(Arc::new(pool))
                    .table_provider(table.into(), None)
                    .await
            }
            Self::Odbc {
                connection_string,
                table,
            } => {
                let key = "connection_string".to_string();
                let pool = ODBCPool::new(HashMap::from([(key, connection_string.into())]))
                    .map_err(external)?;
                ODBCTableFactory::new(Arc::new(pool))
                    .table_provider(table.into(), None)
                    .await
            }
        }
        .map_err(external)
    }
}
