use std::sync::Arc;

use adbc_core::options::{AdbcVersion, OptionDatabase};
use adbc_core::{Driver, LOAD_FLAG_DEFAULT};
use adbc_driver_manager::{ManagedDatabase, ManagedDriver};
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow_odbc::{
    OdbcReaderBuilder, arrow_schema_from,
    odbc_api::{Connection, ResultSetMetadata},
};
use async_trait::async_trait;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::{
    Constraint, Constraints, Result, TableReference, exec_datafusion_err, internal_datafusion_err,
};
use datafusion::execution::TaskContext;
use datafusion::logical_expr::{Expr, TableType};
use datafusion::physical_plan::stream::{
    RecordBatchReceiverStreamBuilder, RecordBatchStreamAdapter,
};
use datafusion::physical_plan::streaming::{PartitionStream, StreamingTableExec};
use datafusion::physical_plan::{ExecutionPlan, SendableRecordBatchStream};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::Ident;
use datafusion_table_providers_adbc::{AdbcTableFactory, pool::AdbcConnectionPoolBuilder};
use datafusion_table_providers_common::sql::sql_provider_datafusion::{
    SqlTable, get_stream, to_execution_error,
};
use datafusion_table_providers_odbc::{
    conn::{ODBCConnection, ODBCDbConnectionPool, ODBCParameter},
    pool::ODBCPool,
};
use futures::{StreamExt, TryStreamExt, lock::OwnedMutexGuard};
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
        let (provider, schema) = quail::runtime()?.block_on(self.open())?;
        let constraints = match id_column {
            Some(column) => Constraints::new_unverified(vec![Constraint::PrimaryKey(vec![
                schema.index_of(column)?,
            ])]),
            None => Constraints::default(),
        };
        let table = DatabaseTable {
            provider,
            schema,
            constraints,
        };
        quail::register_table(context, name, Arc::new(table))
    }

    async fn open(self) -> Result<(Provider, SchemaRef)> {
        match self {
            Self::Adbc { uri, table, driver } => {
                let table = TableReference::parse_str_normalized(&table, true);
                adbc_table(uri, driver, table).await
            }
            Self::Odbc {
                connection_string,
                table,
            } => {
                let table = TableReference::parse_str_normalized(&table, true);
                odbc_table(connection_string, table).await
            }
        }
    }
}

type OdbcTable = SqlTable<Connection<'static>, ODBCParameter>;

#[derive(Debug)]
enum Provider {
    Adbc(Arc<dyn TableProvider>),
    Odbc(Arc<OdbcTable>),
}

async fn adbc_table(
    uri: String,
    driver: Option<String>,
    table: TableReference,
) -> Result<(Provider, SchemaRef)> {
    let database = match driver {
        Some(driver) => {
            ManagedDriver::load_from_name(driver, None, AdbcVersion::V110, LOAD_FLAG_DEFAULT, None)
                .and_then(|mut driver| {
                    driver.new_database_with_opts([(OptionDatabase::Uri, uri.into())])
                })
        }
        None => ManagedDatabase::from_uri(&uri, None, AdbcVersion::V110, LOAD_FLAG_DEFAULT, None),
    }
    .map_err(|error| {
        exec_datafusion_err!(
            "Cannot open ADBC database ({:?}). Check the driver, URI or connection profile.",
            error.status
        )
    })?;
    let pool = AdbcConnectionPoolBuilder::new(database)
        .with_min_idle(Some(0))
        .build()
        .map_err(to_execution_error)?;
    let pool = Arc::new(pool);
    let provider = AdbcTableFactory::new(Arc::clone(&pool))
        .table_provider(table.clone(), None)
        .await
        .map_err(|_| {
            exec_datafusion_err!(
                "Cannot read the ADBC schema for {table}. Check the connection and table name."
            )
        })?;
    let mut schema = provider.schema();
    if schema
        .fields()
        .iter()
        .any(|field| field.metadata().contains_key("CLICKHOUSE:type"))
    {
        let mut rows = get_stream(pool, schema_query(&table), schema).await?;
        schema = rows.schema();
        while rows.try_next().await?.is_some() {}
    }
    Ok((Provider::Adbc(provider), schema))
}

async fn odbc_table(
    connection_string: String,
    table: TableReference,
) -> Result<(Provider, SchemaRef)> {
    let pool = ODBCPool::new([("connection_string".into(), connection_string.into())].into())
        .map_err(to_execution_error)?;
    let pool: Arc<ODBCDbConnectionPool<'static>> = Arc::new(pool);
    let sql = schema_query(&table);
    let connection = odbc_connection(&pool).await?;
    let schema = tokio::task::spawn_blocking(move || {
        let mut statement = connection.prepare(&sql).map_err(to_execution_error)?;
        odbc_schema(&mut statement)
    })
    .await
    .map_err(to_execution_error)??;
    let provider = SqlTable::new_with_schema("odbc", &pool, Arc::clone(&schema), table);
    Ok((Provider::Odbc(Arc::new(provider)), schema))
}

fn schema_query(table: &TableReference) -> String {
    let name = table
        .to_vec()
        .into_iter()
        .map(|part| Ident::with_quote('"', part).to_string())
        .collect::<Vec<_>>()
        .join(".");
    format!("SELECT * FROM {name} WHERE 1 = 0")
}

async fn odbc_connection(
    pool: &Arc<ODBCDbConnectionPool<'static>>,
) -> Result<OwnedMutexGuard<Connection<'static>>> {
    let connection = pool.connect().await.map_err(|_| {
        exec_datafusion_err!("Cannot open ODBC connection. Check the driver and connection string.")
    })?;
    let connection = connection
        .as_any()
        .downcast_ref::<ODBCConnection>()
        .ok_or_else(|| internal_datafusion_err!("Expected an ODBC connection"))?;
    Ok(Arc::clone(&connection.conn).lock_owned().await)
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
    constraints: Constraints,
}

#[async_trait]
impl TableProvider for DatabaseTable {
    fn schema(&self) -> SchemaRef {
        Arc::clone(&self.schema)
    }

    fn constraints(&self) -> Option<&Constraints> {
        Some(&self.constraints)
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
        let plan = match &self.provider {
            Provider::Adbc(table) => {
                Scan::Adbc(table.scan(state, projection, filters, limit).await?)
            }
            Provider::Odbc(table) => {
                let sql = table.scan_to_sql(projection, filters, None)?;
                Scan::Odbc(Arc::clone(table), sql)
            }
        };
        let schema = match projection {
            Some(columns) => Arc::new(self.schema().project(columns)?),
            None => self.schema(),
        };
        let scan = DatabaseScan {
            schema: Arc::clone(&schema),
            plan,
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
enum Scan {
    Adbc(Arc<dyn ExecutionPlan>),
    Odbc(Arc<OdbcTable>, String),
}

#[derive(Debug)]
struct DatabaseScan {
    schema: SchemaRef,
    plan: Scan,
}

impl PartitionStream for DatabaseScan {
    fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    fn execute(&self, context: Arc<TaskContext>) -> SendableRecordBatchStream {
        let schema = Arc::clone(&self.schema);
        let result = match &self.plan {
            Scan::Adbc(plan) => {
                datafusion::physical_plan::execute_stream(Arc::clone(plan), context)
            }
            Scan::Odbc(table, sql) => Ok(self.read_odbc(table, sql)),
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
    fn read_odbc(&self, table: &OdbcTable, sql: &str) -> SendableRecordBatchStream {
        let mut stream = RecordBatchReceiverStreamBuilder::new(Arc::clone(&self.schema), 2);
        let sender = stream.tx();
        let pool = table.clone_pool();
        let sql = sql.to_string();
        stream.spawn(async move {
            let connection = odbc_connection(&pool).await?;
            tokio::task::spawn_blocking(move || {
                let mut cursor = connection
                    .execute(&sql, (), None)
                    .map_err(to_execution_error)?
                    .ok_or_else(|| exec_datafusion_err!("ODBC returned no result set"))?;
                let schema = odbc_schema(&mut cursor)?;
                let reader = OdbcReaderBuilder::new()
                    .with_schema(schema)
                    .with_fallibale_allocations(true)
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
