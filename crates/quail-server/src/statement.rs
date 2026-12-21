use std::sync::Arc;

use arrow::array::{Array, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, FieldRef, Schema, SchemaRef};
use datafusion::common::{Result, ScalarValue};
use quail::Session;

pub(crate) type Batches = Box<dyn Iterator<Item = Result<RecordBatch>> + Send>;

#[derive(Clone)]
pub(crate) struct Statement {
    sql: String,
    dialect: Option<String>,
    parameters: Option<(SchemaRef, Vec<RecordBatch>)>,
}

fn plain(kind: &DataType) -> DataType {
    match kind {
        DataType::Utf8View => DataType::Utf8,
        DataType::BinaryView => DataType::Binary,
        DataType::Dictionary(_, values) => plain(values),
        DataType::RunEndEncoded(_, values) => plain(values.data_type()),
        DataType::List(field)
        | DataType::LargeList(field)
        | DataType::ListView(field)
        | DataType::LargeListView(field) => DataType::List(plain_field(field)),
        DataType::FixedSizeList(field, size) => DataType::FixedSizeList(plain_field(field), *size),
        DataType::Map(field, sorted) => DataType::Map(plain_field(field), *sorted),
        DataType::Struct(fields) => DataType::Struct(fields.iter().map(plain_field).collect()),
        DataType::Union(fields, mode) => {
            let fields = fields.iter().map(|(id, field)| (id, plain_field(field)));
            DataType::Union(fields.collect(), *mode)
        }
        kind => kind.clone(),
    }
}

fn plain_field(field: &FieldRef) -> FieldRef {
    let kind = plain(field.data_type());
    let nullable = field.is_nullable() && !matches!(kind, DataType::Union(_, _));
    let field = field.as_ref().clone().with_data_type(kind);
    Arc::new(field.with_nullable(nullable))
}

pub(crate) fn plain_schema(schema: &Schema) -> SchemaRef {
    let fields: Vec<FieldRef> = schema.fields().iter().map(plain_field).collect();
    Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
}

pub(crate) fn plain_batch(schema: &SchemaRef, batch: RecordBatch) -> Result<RecordBatch> {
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
    pub(crate) fn new(sql: String, dialect: Option<String>) -> Self {
        Self {
            sql,
            dialect,
            parameters: None,
        }
    }

    pub(crate) fn explained(
        session: &Session,
        sql: String,
        dialect: Option<String>,
    ) -> Result<Self> {
        let sql = match session.explain_statement(&sql, dialect.as_deref())? {
            Some(_) => sql,
            None => format!("EXPLAIN {sql}"),
        };
        Ok(Self::new(sql, dialect))
    }

    pub(crate) fn prepared(
        session: &Session,
        query: &str,
        dialect: &str,
    ) -> Result<(Self, Schema)> {
        let sql = session.number_parameters(query, Some(dialect))?;
        let kinds = session.parameter_types(&sql, Some(dialect))?;
        let parameters: Vec<Field> = (kinds.into_iter().enumerate())
            .map(|(index, kind)| {
                Field::new(
                    format!("${}", index + 1),
                    kind.unwrap_or(DataType::Utf8),
                    true,
                )
            })
            .collect();
        let statement = Self::new(sql, Some(dialect.to_string()));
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

    fn shown(&self, schema: &Schema) -> SchemaRef {
        let bound = self.parameters.iter().flat_map(|(_, batches)| batches);
        if bound.map(RecordBatch::num_rows).sum::<usize>() < 2 {
            return Arc::new(schema.clone());
        }
        let fields = schema.fields().iter();
        let fields: Vec<Field> = fields
            .map(|field| field.as_ref().clone().with_nullable(true))
            .collect();
        Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone()))
    }

    pub(crate) fn schema(&self, session: &Session, executed: bool) -> Result<Option<SchemaRef>> {
        let values = match executed || self.parameters.is_some() {
            true => self.values().next().transpose()?,
            false => None,
        };
        let schema = session.schema(&self.sql, self.dialect.as_deref(), values.as_deref())?;
        Ok(schema.map(|schema| self.shown(&schema)))
    }

    pub(crate) fn rows(self, session: Arc<Session>) -> Result<(SchemaRef, Batches)> {
        let mut values = self.values();
        let Some(first) = values.next() else {
            let schema = self.schema(&session, false)?;
            let schema = schema.unwrap_or_else(|| Arc::new(Schema::empty()));
            return Ok((schema, Box::new(std::iter::empty())));
        };
        let first = session.sql_stream(&self.sql, self.dialect.as_deref(), &first?)?;
        let schema = self.shown(&first.schema());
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
        let mut count = 0;
        for values in self.values() {
            let rows = session.sql_stream(&self.sql, self.dialect.as_deref(), &values?)?;
            let counts = !rows.returns_rows();
            for batch in rows {
                count += i64::from(counts) * affected(&batch?);
            }
        }
        Ok(count)
    }
}
