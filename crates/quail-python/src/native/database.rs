use std::sync::Arc;

use adbc_core::options::{AdbcVersion, OptionDatabase};
use adbc_core::{Driver, LOAD_FLAG_DEFAULT};
use adbc_driver_manager::{ManagedDatabase, ManagedDriver};
use arrow::datatypes::SchemaRef;
use arrow_odbc::{OdbcReaderBuilder, odbc_api::Connection};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{DataFusionError, Result};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::{
    RecordBatchReceiverStreamBuilder, RecordBatchStreamAdapter,
};
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::SessionContext;
use datafusion_table_providers_adbc::{AdbcTableFactory, pool::AdbcConnectionPoolBuilder};
use datafusion_table_providers_common::sql::sql_provider_datafusion::{
    SqlExec, to_execution_error,
};
use datafusion_table_providers_odbc::{
    ODBCTableFactory,
    conn::{ODBCConnection, ODBCParameter},
    pool::ODBCPool,
};
use futures::{StreamExt, TryStreamExt};
use pyo3::FromPyObject;

#[derive(FromPyObject)]
pub(super) enum Source {
    Adbc {
        uri: String,
        table: String,
        driver: Option<String>,
    },
    Odbc {
        connection_string: String,
        table: String,
    },
}

impl Source {
    pub(super) fn register(
        self,
        context: &SessionContext,
        name: &str,
        id_column: Option<&str>,
    ) -> Result<()> {
        let odbc = matches!(self, Self::Odbc { .. });
        let provider = quail::runtime()?
            .block_on(self.provider())
            .map_err(DataFusionError::External)?;
        let table = Arc::new(DatabaseTable { provider, odbc });
        let table = quail::ScannedTable::with_id_column(context, table, id_column)?;
        quail::register_table(context, name, Arc::new(table))
    }

    async fn provider(
        self,
    ) -> Result<Arc<dyn TableProvider>, Box<dyn std::error::Error + Send + Sync>> {
        match self {
            Self::Adbc { uri, table, driver } => {
                let database = match driver {
                    Some(driver) => ManagedDriver::load_from_name(
                        driver,
                        None,
                        AdbcVersion::V110,
                        LOAD_FLAG_DEFAULT,
                        None,
                    )?
                    .new_database_with_opts([(OptionDatabase::Uri, uri.into())])?,
                    None => ManagedDatabase::from_uri(
                        &uri,
                        None,
                        AdbcVersion::V110,
                        LOAD_FLAG_DEFAULT,
                        None,
                    )?,
                };
                let pool = AdbcConnectionPoolBuilder::new(database)
                    .with_min_idle(Some(0))
                    .build()?;
                AdbcTableFactory::new(Arc::new(pool))
                    .table_provider(table.into(), None)
                    .await
            }
            Self::Odbc {
                connection_string,
                table,
            } => {
                let pool =
                    ODBCPool::new([("connection_string".into(), connection_string.into())].into())?;
                ODBCTableFactory::new(Arc::new(pool))
                    .table_provider(table.into(), None)
                    .await
            }
        }
    }
}

#[derive(Debug)]
struct DatabaseTable {
    provider: Arc<dyn TableProvider>,
    odbc: bool,
}

#[async_trait]
impl TableProvider for DatabaseTable {
    fn schema(&self) -> SchemaRef {
        self.provider.schema()
    }

    fn table_type(&self) -> TableType {
        TableType::Base
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let plan = self
            .provider
            .scan(state, projection, filters, limit)
            .await?;
        let schema = match projection {
            Some(columns) => Arc::new(self.schema().project(columns)?),
            None => self.schema(),
        };
        let scan = DatabaseScan {
            schema: Arc::clone(&schema),
            plan,
            odbc: self.odbc,
        };
        Ok(Arc::new(StreamingTableExec::try_new(
            schema,
            vec![Arc::new(scan)],
            None,
            [],
            false,
            limit,
        )?))
    }
}

#[derive(Debug)]
struct DatabaseScan {
    schema: SchemaRef,
    plan: Arc<dyn ExecutionPlan>,
    odbc: bool,
}

impl PartitionStream for DatabaseScan {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        let result = if self.odbc {
            Ok(self.read_odbc())
        } else {
            datafusion::physical_plan::execute_stream(Arc::clone(&self.plan), context)
        };
        let stream = futures::stream::iter([result])
            .try_flatten()
            .map(move |batch| {
                let batch = batch?;
                if schema.fields().is_empty() {
                    return Ok(batch.project(&[])?);
                }
                if schema.fields().len() != batch.num_columns()
                    || schema.fields().iter().zip(batch.schema().fields()).any(
                        |(expected, actual)| {
                            expected.name() != actual.name()
                                || expected.data_type() != actual.data_type()
                        },
                    )
                {
                    return datafusion::common::exec_err!(
                        "Database schema changed since registration"
                    );
                }
                Ok(batch)
            });
        Box::pin(RecordBatchStreamAdapter::new(
            Arc::clone(&self.schema),
            stream,
        ))
    }
}

impl DatabaseScan {
    fn read_odbc(&self) -> SendableRecordBatchStream {
        let mut stream = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 2);
        let sender = stream.tx();
        let plan = Arc::clone(&self.plan);
        stream.spawn(async move {
            let query = plan
                .downcast_ref::<SqlExec<Connection<'static>, ODBCParameter>>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!("Expected an ODBC query")
                })?;
            let sql = query.sql().map_err(to_execution_error)?;
            let connection = query
                .clone_pool()
                .connect()
                .await
                .map_err(to_execution_error)?;
            let connection = connection
                .as_any()
                .downcast_ref::<ODBCConnection>()
                .ok_or_else(|| {
                    datafusion::common::internal_datafusion_err!("Expected an ODBC connection")
                })?;
            let connection = Arc::clone(&connection.conn).lock_owned().await;
            tokio::task::spawn_blocking(move || {
                let cursor = connection
                    .execute(&sql, (), None)
                    .map_err(to_execution_error)?
                    .ok_or_else(|| {
                        datafusion::common::exec_datafusion_err!("ODBC returned no result set")
                    })?;
                let reader = OdbcReaderBuilder::new()
                    .with_max_num_rows_per_batch(4000)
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
