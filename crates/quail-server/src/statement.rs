use std::sync::{Arc, Weak};

use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::{Result, ScalarValue, plan_err};
use quail::Session;
use tonic::Status;

use crate::queue::Queue;

pub(crate) type Batches = Box<dyn Iterator<Item = Result<RecordBatch>> + Send>;

#[derive(Clone)]
pub(crate) struct Statement {
    session: Weak<Session>,
    sql: String,
    dialect: Option<String>,
    parameters: Option<(SchemaRef, Vec<RecordBatch>)>,
}

fn plain(kind: &DataType) -> DataType {
    match kind {
        DataType::Utf8View => DataType::Utf8,
        DataType::BinaryView => DataType::Binary,
        DataType::Dictionary(_, values) => plain(values),
        DataType::List(field) | DataType::LargeList(field) => DataType::List(plain_field(field)),
        DataType::FixedSizeList(field, size) => DataType::FixedSizeList(plain_field(field), *size),
        DataType::Map(field, sorted) => DataType::Map(plain_field(field), *sorted),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(plain_field).collect()),
        kind => kind.clone(),
    }
}

fn plain_field(field: &FieldRef) -> FieldRef {
    let kind = plain(field.data_type());
    Arc::new(match kind {
        DataType::Union(..) => Field::new(field.name(), kind, false),
        kind => field.as_ref().clone().with_data_type(kind),
    })
}

pub(crate) fn plain_schema(schema: &Schema, nullable: bool) -> SchemaRef {
    let fields: Vec<FieldRef> = (schema.fields().iter())
        .map(|field| {
            let nullable = nullable || field.is_nullable();
            plain_field(&Arc::new(field.as_ref().clone().with_nullable(nullable)))
        })
        .collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

fn plain_batch(schema: &SchemaRef, batch: RecordBatch) -> Result<RecordBatch> {
    if batch.schema_ref() == schema {
        return Ok(batch);
    }
    let columns = (batch.columns().iter().zip(schema.fields()))
        .map(|(column, field)| arrow::compute::cast(column, field.data_type()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(RecordBatch::try_new(Arc::clone(schema), columns)?)
}

fn affected(batch: &RecordBatch) -> i64 {
    let counts = batch.columns().first();
    let counts = counts.and_then(|counts| counts.as_any().downcast_ref::<UInt64Array>());
    counts.map_or(0, |counts| counts.iter().flatten().sum::<u64>() as i64)
}

impl Statement {
    pub(crate) fn new(session: &Arc<Session>, sql: String, dialect: String) -> Self {
        Self {
            session: Arc::downgrade(session),
            sql,
            dialect: Some(dialect),
            parameters: None,
        }
    }

    pub(crate) fn session(&self) -> Result<Arc<Session>, Status> {
        let session = self.session.upgrade();
        session.ok_or_else(|| Status::not_found("the statement's session is closed"))
    }

    pub(crate) fn prepared(
        session: &Arc<Session>,
        query: &str,
        dialect: &str,
    ) -> Result<(Self, Schema)> {
        let sql = session.number_parameters(query, Some(dialect))?;
        let kinds = session.parameter_types(&sql, Some(dialect))?;
        let parameters: Vec<Field> = (kinds.into_iter().enumerate())
            .map(|(index, kind)| {
                let kind = kind.map_or(DataType::Utf8, |kind| plain(&kind));
                Field::new(format!("${}", index + 1), kind, true)
            })
            .collect();
        let statement = Self::new(session, sql, dialect.to_string());
        Ok((statement, Schema::new(parameters)))
    }

    pub(crate) fn bound(mut self, parameters: Option<(SchemaRef, Vec<RecordBatch>)>) -> Self {
        self.parameters = parameters.filter(|(schema, _)| !schema.fields().is_empty());
        self
    }

    fn values(&self) -> impl Iterator<Item = Result<Vec<ScalarValue>>> + Send + use<> {
        let unbound = self.parameters.is_none().then(|| Ok(Vec::new()));
        let batches = (self.parameters.clone()).map_or_else(Vec::new, |(_, batches)| batches);
        let bound = batches.into_iter().flat_map(|batch| {
            (0..batch.num_rows()).map(move |row| {
                let values = batch.columns().iter();
                values
                    .map(|column| ScalarValue::try_from_array(column, row))
                    .collect()
            })
        });
        unbound.into_iter().chain(bound)
    }

    fn first_values(&self) -> Result<Vec<ScalarValue>> {
        self.values().next().unwrap_or_else(|| Ok(Vec::new()))
    }

    fn sent_schema(&self, schema: &Schema) -> SchemaRef {
        let batches = self.parameters.iter().flat_map(|(_, batches)| batches);
        plain_schema(
            schema,
            batches.map(RecordBatch::num_rows).sum::<usize>() > 1,
        )
    }

    pub(crate) fn schema(&self, session: &Session) -> Result<Option<SchemaRef>> {
        let schema = session.schema(&self.sql, self.dialect.as_deref(), &self.first_values()?)?;
        Ok(schema.map(|schema| self.sent_schema(&schema)))
    }

    pub(crate) fn check_bound(&self, session: &Session) -> Result<()> {
        if self.parameters.is_some() || !self.sql.contains(['?', '$']) {
            return Ok(());
        }
        let sql = session.number_parameters(&self.sql, self.dialect.as_deref())?;
        let wanted = session
            .parameter_types(&sql, self.dialect.as_deref())?
            .len();
        if wanted > 0 {
            return plan_err!("the statement takes {wanted} parameters, and none is bound");
        }
        Ok(())
    }

    pub(crate) fn submitted(self, queue: &Queue, timeout_s: Option<f64>) -> Result<String, Status> {
        if self.parameters.is_some() {
            return Err(Status::invalid_argument(
                "the server saves a submitted query without parameters",
            ));
        }
        let submitted = queue.submit(self.session()?, &self.sql, self.dialect, timeout_s);
        submitted.map_err(Status::invalid_argument)
    }

    pub(crate) fn attaches(&self, session: &Session) -> bool {
        session.attaches(&self.sql)
    }

    pub(crate) fn explains(&self, session: &Session) -> bool {
        let asked = session.explain_statement(&self.sql, self.dialect.as_deref());
        matches!(asked, Ok(Some((false, _))))
    }

    pub(crate) fn rows(self, session: Arc<Session>) -> Result<(SchemaRef, Batches)> {
        let mut values = self.values();
        let Some(first) = values.next() else {
            let schema = self.schema(&session)?;
            let schema = schema.unwrap_or_else(|| Arc::new(Schema::empty()));
            return Ok((schema, Box::new(std::iter::empty())));
        };
        let first = session.sql_stream(&self.sql, self.dialect.as_deref(), &first?)?;
        let schema = self.sent_schema(&first.schema());
        let rest = values.flat_map(move |values| -> Batches {
            let rows = values
                .and_then(|values| session.sql_stream(&self.sql, self.dialect.as_deref(), &values));
            match rows {
                Ok(rows) => Box::new(rows),
                Err(error) => Box::new(std::iter::once(Err(error))),
            }
        });
        let sent = Arc::clone(&schema);
        let rows = (first.chain(rest)).map(move |batch| plain_batch(&sent, batch?));
        Ok((schema, Box::new(rows)))
    }

    pub(crate) fn count(&self, session: &Session) -> Result<i64> {
        let counts = self.schema(session)?.is_none();
        let mut count = 0;
        for values in self.values() {
            let (_, batches) =
                session.sql_in_dialect(&self.sql, self.dialect.as_deref(), &values?)?;
            if counts {
                count += batches.iter().map(affected).sum::<i64>();
            }
        }
        Ok(count)
    }
}
