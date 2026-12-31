use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use async_trait::async_trait;
use datafusion::arrow::datatypes::{DataType, Schema, TimeUnit};
use datafusion::catalog::{
    CatalogProvider, CatalogProviderList, MemoryCatalogProvider, MemorySchemaProvider,
    SchemaProvider, TableProvider,
};
use datafusion::common::{
    DataFusionError, Result, ScalarValue, internal_datafusion_err, plan_datafusion_err, plan_err,
};
use datafusion::execution::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::TableType;
use datafusion::prelude::SessionContext;
use datafusion::sql::parser::Statement as DfStatement;
use datafusion::sql::sqlparser::dialect::DuckDbDialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::Token;
use sqlparser::ast::{
    DataType as SqlDataType, Expr as SqlExpr, FunctionArg, FunctionArgExpr, FunctionArguments,
    Ident, ObjectName, ObjectNamePart, Statement as SqlStatement, TableAlias, TableFactor,
    TableVersion, UnaryOperator, Value, Visit, VisitMut, Visitor, VisitorMut,
};

pub type Options = Vec<(String, String)>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotSpec {
    Id(i64),
    Ref(String),
    TimestampMs(i64),
}

#[async_trait]
pub trait VersionedCatalog: std::fmt::Debug + Send + Sync {
    async fn table_at(
        &self,
        schema: &str,
        table: &str,
        version: &SnapshotSpec,
    ) -> Result<(i64, Arc<dyn TableProvider>)>;
}

pub struct Attached {
    pub tables: Option<Arc<dyn SchemaProvider>>,
    pub schemas: Arc<dyn CatalogProvider>,
    pub versioned: Option<Arc<dyn VersionedCatalog>>,
}

pub type OpenDatabase = fn(&str, String, Options) -> Result<Attached>;

struct Opener {
    open: OpenDatabase,
    attaching: Mutex<()>,
}

#[derive(Default)]
struct VersionedCatalogs {
    catalogs: RwLock<HashMap<String, Arc<dyn VersionedCatalog>>>,
}

pub fn open_databases_with(context: &SessionContext, open: OpenDatabase) {
    let state = context.state_ref();
    let mut state = state.write();
    let config = state.config_mut();
    config.set_extension(Arc::new(Opener {
        open,
        attaching: Mutex::default(),
    }));
    if config.get_extension::<VersionedCatalogs>().is_none() {
        config.set_extension(Arc::new(VersionedCatalogs::default()));
    }
}

fn versioned_catalog(state: &SessionState, catalog: &str) -> Option<Arc<dyn VersionedCatalog>> {
    let registry = state.config().get_extension::<VersionedCatalogs>()?;
    let catalogs = registry
        .catalogs
        .read()
        .unwrap_or_else(PoisonError::into_inner);
    catalogs.get(catalog).cloned()
}

pub(crate) struct Attach {
    uri: String,
    name: String,
    if_not_exists: bool,
    options: Options,
}

fn folded(name: Ident) -> String {
    match name.quote_style {
        None => name.value.to_lowercase(),
        Some(_) => name.value,
    }
}

fn option(parser: &mut Parser) -> Result<(String, String), ParserError> {
    let name = folded(parser.parse_identifier()?);
    let value = parser.parse_identifier()?;
    let value = match name.as_str() {
        "type" => folded(value),
        _ => value.value,
    };
    Ok((name, value))
}

fn attach(parser: &mut Parser) -> Result<Attach, ParserError> {
    let _ = parser.parse_keyword(Keyword::DATABASE);
    let if_not_exists = parser.parse_keywords(&[Keyword::IF, Keyword::NOT, Keyword::EXISTS]);
    let uri = parser.parse_literal_string()?;
    parser.expect_keyword(Keyword::AS)?;
    let name = folded(parser.parse_identifier()?);
    let mut options = Vec::new();
    if parser.consume_token(&Token::LParen) {
        options = parser.parse_comma_separated(option)?;
        parser.expect_token(&Token::RParen)?;
    }
    while parser.consume_token(&Token::SemiColon) {}
    parser.expect_token(&Token::EOF)?;
    Ok(Attach {
        uri,
        name,
        if_not_exists,
        options,
    })
}

impl Attach {
    pub(crate) fn parsed(query: &str) -> Result<Option<Self>> {
        let Ok(mut parser) = Parser::new(&DuckDbDialect {}).try_with_sql(query) else {
            return Ok(None);
        };
        if !parser.parse_keyword(Keyword::ATTACH) {
            return Ok(None);
        }
        let attach = attach(&mut parser).map_err(DataFusionError::from)?;
        let mut names: Vec<&String> = attach.options.iter().map(|(name, _)| name).collect();
        names.sort();
        if let Some(pair) = names.windows(2).find(|pair| pair[0] == pair[1]) {
            return plan_err!("ATTACH has the option {} twice", pair[0]);
        }
        Ok(Some(attach))
    }

    pub(crate) fn planned_as(&self) -> String {
        format!("CREATE DATABASE {}", Ident::with_quote('"', &self.name))
    }

    pub(crate) fn run(self, context: &SessionContext) -> Result<Arc<Schema>> {
        let state = context.state();
        let default = &state.config_options().catalog.default_catalog;
        let default = (context.catalog(default))
            .ok_or_else(|| internal_datafusion_err!("Expected a default catalog"))?;
        let Some(opener) = state.config().get_extension::<Opener>() else {
            return plan_err!("the session opens no databases");
        };
        let _attaching = opener
            .attaching
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let name = self.name;
        if context.catalog(&name).is_none() && default.schema(&name).is_none() {
            let attached = (opener.open)(&name, self.uri, self.options)?;
            if let Some(tables) = attached.tables {
                default.register_schema(&name, tables)?;
            }
            if let Some(versioned) = attached.versioned
                && let Some(registry) = state.config().get_extension::<VersionedCatalogs>()
            {
                let mut catalogs = registry
                    .catalogs
                    .write()
                    .unwrap_or_else(PoisonError::into_inner);
                catalogs.insert(name.clone(), versioned);
            }
            context.register_catalog(name, attached.schemas);
        } else if !self.if_not_exists {
            return plan_err!("The name {name} is already attached");
        }
        Ok(Arc::new(Schema::empty()))
    }
}

const TIME_TRAVEL_CATALOG: &str = "__quail_time_travel";
const VERSION_REF_MARKER: &str = "__quail_version_ref";
const VERSION_ID_MARKER: &str = "__quail_version_id";

pub(crate) async fn resolve_time_travel(
    state: SessionState,
    mut statement: DfStatement,
) -> Result<(SessionState, DfStatement)> {
    if !has_version(&statement) {
        return Ok((state, statement));
    }
    let occurrences = collect_tables(&state, &statement);
    let mut resolved_versions: Vec<Option<ResolvedSnapshot>> =
        Vec::with_capacity(occurrences.len());
    let mut versions_by_table: HashMap<ResolvedName, HashSet<Option<i64>>> = HashMap::new();

    for occurrence in &occurrences {
        let Some(version) = &occurrence.version else {
            if let Some(resolved) = &occurrence.resolved {
                versions_by_table
                    .entry(resolved.clone())
                    .or_default()
                    .insert(None);
            }
            resolved_versions.push(None);
            continue;
        };
        let (spec, shown) = parse_version(&state, version).await?;
        let Some(resolved) = &occurrence.resolved else {
            return plan_err!(
                "Time-travel clauses ({shown}) require a valid table name, got {}",
                occurrence.raw_name
            );
        };
        let Some(catalog) = versioned_catalog(&state, &resolved.catalog) else {
            return plan_err!(
                "Time-travel clauses ({shown}) are only supported for attached Iceberg tables; \
                 {} is not an Iceberg table",
                occurrence.raw_name
            );
        };
        let (snapshot_id, provider) = catalog
            .table_at(&resolved.schema, &resolved.table, &spec)
            .await?;
        versions_by_table
            .entry(resolved.clone())
            .or_default()
            .insert(Some(snapshot_id));
        resolved_versions.push(Some(ResolvedSnapshot {
            resolved: resolved.clone(),
            snapshot_id,
            provider,
        }));
    }

    let mut direct_overrides: HashMap<ResolvedName, Arc<dyn TableProvider>> = HashMap::new();
    let hidden_catalog = Arc::new(MemoryCatalogProvider::new());
    let mut hidden_schemas: HashMap<String, Arc<MemorySchemaProvider>> = HashMap::new();
    let mut rewrites: Vec<Option<Option<ObjectName>>> = Vec::with_capacity(occurrences.len());

    for (index, entry) in resolved_versions.into_iter().enumerate() {
        let Some(ResolvedSnapshot {
            resolved,
            snapshot_id,
            provider,
        }) = entry
        else {
            rewrites.push(None);
            continue;
        };
        let versions = versions_by_table.get(&resolved);
        let single_version = versions.is_some_and(|set| set.len() == 1);
        if single_version {
            direct_overrides.entry(resolved).or_insert(provider);
            rewrites.push(Some(None));
        } else {
            let synthetic = format!(
                "{table}__snapshot_{snapshot_id}_{index}",
                table = resolved.table
            );
            let schema = hidden_schemas
                .entry(resolved.schema.clone())
                .or_insert_with(|| {
                    let provider = Arc::new(MemorySchemaProvider::new());
                    let _ = hidden_catalog
                        .register_schema(&resolved.schema, Arc::clone(&provider) as _);
                    provider
                });
            schema.register_table(synthetic.clone(), provider)?;
            let target = ObjectName(vec![
                ObjectNamePart::Identifier(Ident::with_quote('"', TIME_TRAVEL_CATALOG)),
                ObjectNamePart::Identifier(Ident::with_quote('"', &resolved.schema)),
                ObjectNamePart::Identifier(Ident::with_quote('"', synthetic)),
            ]);
            rewrites.push(Some(Some(target)));
        }
    }

    rewrite_statement(&mut statement, &rewrites);
    let catalogs = Arc::new(OverlayCatalogList {
        base: Arc::clone(state.catalog_list()),
        direct: Arc::new(direct_overrides),
        hidden: (!hidden_schemas.is_empty()).then_some(hidden_catalog),
    });
    let overlaid = SessionStateBuilder::new_from_existing(state)
        .with_catalog_list(catalogs)
        .build();
    Ok((overlaid, statement))
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ResolvedName {
    catalog: String,
    schema: String,
    table: String,
}

struct ResolvedSnapshot {
    resolved: ResolvedName,
    snapshot_id: i64,
    provider: Arc<dyn TableProvider>,
}

struct TableOccurrence {
    raw_name: String,
    resolved: Option<ResolvedName>,
    version: Option<TableVersion>,
}

fn sql_statement(statement: &DfStatement) -> Option<&SqlStatement> {
    match statement {
        DfStatement::Statement(sql) => Some(sql),
        DfStatement::Explain(explain) => sql_statement(&explain.statement),
        _ => None,
    }
}

fn sql_statement_mut(statement: &mut DfStatement) -> Option<&mut SqlStatement> {
    match statement {
        DfStatement::Statement(sql) => Some(sql),
        DfStatement::Explain(explain) => sql_statement_mut(&mut explain.statement),
        _ => None,
    }
}

fn has_version(statement: &DfStatement) -> bool {
    struct Finder;

    impl Visitor for Finder {
        type Break = ();

        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
            match factor {
                TableFactor::Table {
                    version: Some(_), ..
                } => ControlFlow::Break(()),
                _ => ControlFlow::Continue(()),
            }
        }
    }

    sql_statement(statement).is_some_and(|sql| sql.visit(&mut Finder).is_break())
}

fn fold_ident(ident: &Ident, normalize: bool) -> String {
    if normalize && ident.quote_style.is_none() {
        ident.value.to_lowercase()
    } else {
        ident.value.clone()
    }
}

fn resolve_object_name(state: &SessionState, name: &ObjectName) -> Option<ResolvedName> {
    let normalize = state.config_options().sql_parser.enable_ident_normalization;
    let defaults = &state.config_options().catalog;
    let parts: Option<Vec<String>> = name
        .0
        .iter()
        .map(|part| part.as_ident().map(|ident| fold_ident(ident, normalize)))
        .collect();
    let parts = parts?;
    match parts.as_slice() {
        [table] => Some(ResolvedName {
            catalog: defaults.default_catalog.clone(),
            schema: defaults.default_schema.clone(),
            table: table.clone(),
        }),
        [schema, table] => Some(ResolvedName {
            catalog: defaults.default_catalog.clone(),
            schema: schema.clone(),
            table: table.clone(),
        }),
        [catalog, schema, table] => Some(ResolvedName {
            catalog: catalog.clone(),
            schema: schema.clone(),
            table: table.clone(),
        }),
        _ => None,
    }
}

fn collect_tables(state: &SessionState, statement: &DfStatement) -> Vec<TableOccurrence> {
    struct Collector<'a> {
        state: &'a SessionState,
        found: Vec<TableOccurrence>,
    }

    impl Visitor for Collector<'_> {
        type Break = ();

        fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<Self::Break> {
            if let TableFactor::Table { name, version, .. } = factor {
                self.found.push(TableOccurrence {
                    raw_name: name.to_string(),
                    resolved: resolve_object_name(self.state, name),
                    version: version.clone(),
                });
            }
            ControlFlow::Continue(())
        }
    }

    let mut collector = Collector {
        state,
        found: Vec::new(),
    };
    if let Some(sql) = sql_statement(statement) {
        let _ = sql.visit(&mut collector);
    }
    collector.found
}

fn rewrite_statement(statement: &mut DfStatement, rewrites: &[Option<Option<ObjectName>>]) {
    struct Rewriter<'a> {
        rewrites: &'a [Option<Option<ObjectName>>],
        index: usize,
    }

    impl VisitorMut for Rewriter<'_> {
        type Break = ();

        fn pre_visit_table_factor(&mut self, factor: &mut TableFactor) -> ControlFlow<Self::Break> {
            if let TableFactor::Table {
                name,
                alias,
                version,
                ..
            } = factor
            {
                let current = self.index;
                self.index += 1;
                if let Some(Some(replacement)) = self.rewrites.get(current) {
                    *version = None;
                    if let Some(new_name) = replacement {
                        if alias.is_none()
                            && let Some(original) = name.0.last().and_then(ObjectNamePart::as_ident)
                        {
                            *alias = Some(TableAlias {
                                explicit: true,
                                name: original.clone(),
                                columns: Vec::new(),
                                at: None,
                            });
                        }
                        *name = new_name.clone();
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }

    if let Some(sql) = sql_statement_mut(statement) {
        let mut rewriter = Rewriter { rewrites, index: 0 };
        let _ = sql.visit(&mut rewriter);
    }
}

async fn parse_version(
    state: &SessionState,
    version: &TableVersion,
) -> Result<(SnapshotSpec, String)> {
    match version {
        TableVersion::VersionAsOf(expr) => {
            let id = parse_snapshot_id(expr)?;
            Ok((SnapshotSpec::Id(id), format!("VERSION AS OF {id}")))
        }
        TableVersion::TimestampAsOf(expr) => {
            let ms = evaluate_timestamp_ms(state, expr).await?;
            Ok((
                SnapshotSpec::TimestampMs(ms),
                format!("TIMESTAMP AS OF {expr}"),
            ))
        }
        TableVersion::ForSystemTimeAsOf(expr) => {
            let ms = evaluate_timestamp_ms(state, expr).await?;
            Ok((
                SnapshotSpec::TimestampMs(ms),
                format!("FOR SYSTEM_TIME AS OF {expr}"),
            ))
        }
        TableVersion::Function(expr) => {
            if let Some(spec) = extract_synthetic_version(expr)? {
                return Ok(spec);
            }
            plan_err!(
                "Unsupported time-travel clause ({version}); \
                 use VERSION AS OF or TIMESTAMP AS OF"
            )
        }
        other => plan_err!(
            "Unsupported time-travel clause ({other}); \
             use VERSION AS OF or TIMESTAMP AS OF"
        ),
    }
}

fn single_function_arg(expr: &SqlExpr) -> Option<(&str, &SqlExpr)> {
    let SqlExpr::Function(func) = expr else {
        return None;
    };
    let name = func.name.0.last()?.as_ident()?.value.as_str();
    let FunctionArguments::List(list) = &func.args else {
        return None;
    };
    let [FunctionArg::Unnamed(FunctionArgExpr::Expr(arg))] = list.args.as_slice() else {
        return None;
    };
    Some((name, arg))
}

fn extract_synthetic_version(expr: &SqlExpr) -> Result<Option<(SnapshotSpec, String)>> {
    let Some((outer, inner)) = single_function_arg(expr) else {
        return Ok(None);
    };
    if !outer.eq_ignore_ascii_case("at") {
        return Ok(None);
    }
    let Some((marker, value)) = single_function_arg(inner) else {
        return Ok(None);
    };
    if marker == VERSION_REF_MARKER {
        if let SqlExpr::Value(val) = value
            && let Value::SingleQuotedString(ref_name) = &val.value
        {
            return Ok(Some((
                SnapshotSpec::Ref(ref_name.clone()),
                format!("VERSION AS OF '{ref_name}'"),
            )));
        }
    } else if marker == VERSION_ID_MARKER {
        let id = parse_snapshot_id(value)?;
        return Ok(Some((SnapshotSpec::Id(id), format!("VERSION AS OF {id}"))));
    }
    Ok(None)
}

fn parse_snapshot_id(expr: &SqlExpr) -> Result<i64> {
    match expr {
        SqlExpr::Value(val) => match &val.value {
            Value::Number(raw, false) => raw.parse::<i64>().map_err(|_| {
                plan_datafusion_err!(
                    "VERSION AS OF expects an integer snapshot id or quoted ref name, got {raw}"
                )
            }),
            Value::SingleQuotedString(ref_name) => {
                plan_err!("Invalid VERSION AS OF value {ref_name:?}")
            }
            other => plan_err!(
                "VERSION AS OF expects an integer snapshot id or quoted ref name, got {other}"
            ),
        },
        SqlExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => {
            if let SqlExpr::Value(val) = expr.as_ref()
                && let Value::Number(raw, false) = &val.value
            {
                let negative = format!("-{raw}");
                return negative.parse::<i64>().map_err(|_| {
                    plan_datafusion_err!(
                        "VERSION AS OF expects an integer snapshot id, got {negative}"
                    )
                });
            }
            plan_err!(
                "VERSION AS OF expects an integer snapshot id or quoted ref name, got -{expr}"
            )
        }
        other => plan_err!(
            "VERSION AS OF expects an integer snapshot id or quoted ref name, got {other}"
        ),
    }
}

async fn evaluate_timestamp_ms(state: &SessionState, expr: &SqlExpr) -> Result<i64> {
    if let Some(ms) = parse_epoch_seconds_literal(expr)? {
        return Ok(ms);
    }
    if let Some(text) = extract_timestamp_string(expr) {
        return parse_timestamp_text(&text);
    }
    evaluate_timestamp_expr(state, expr).await
}

fn parse_epoch_seconds_literal(expr: &SqlExpr) -> Result<Option<i64>> {
    let (negative, raw) = match expr {
        SqlExpr::Value(val) => match &val.value {
            Value::Number(raw, false) => (false, raw.as_str()),
            _ => return Ok(None),
        },
        SqlExpr::UnaryOp { op, expr }
            if matches!(op, UnaryOperator::Minus | UnaryOperator::Plus) =>
        {
            match expr.as_ref() {
                SqlExpr::Value(val) => match &val.value {
                    Value::Number(raw, false) => (matches!(op, UnaryOperator::Minus), raw.as_str()),
                    _ => return Ok(None),
                },
                _ => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    let signed = if negative {
        format!("-{raw}")
    } else {
        raw.to_string()
    };
    if let Ok(seconds) = signed.parse::<i64>() {
        let ms = seconds.checked_mul(1_000).ok_or_else(|| {
            plan_datafusion_err!("TIMESTAMP AS OF epoch seconds out of range: {signed}")
        })?;
        return Ok(Some(ms));
    }
    let seconds = signed
        .parse::<f64>()
        .map_err(|_| plan_datafusion_err!("Invalid TIMESTAMP AS OF numeric value: {signed}"))?;
    if !seconds.is_finite() {
        return plan_err!("TIMESTAMP AS OF numeric value must be finite, got {signed}");
    }
    let ms = (seconds * 1_000.0).round();
    if ms < i64::MIN as f64 || ms > i64::MAX as f64 {
        return plan_err!("TIMESTAMP AS OF epoch seconds out of range: {signed}");
    }
    Ok(Some(ms as i64))
}

fn extract_timestamp_string(expr: &SqlExpr) -> Option<String> {
    match expr {
        SqlExpr::Value(val) => match &val.value {
            Value::SingleQuotedString(text) => Some(text.clone()),
            _ => None,
        },
        SqlExpr::TypedString(typed)
            if matches!(
                typed.data_type,
                SqlDataType::Date | SqlDataType::Timestamp(..) | SqlDataType::Datetime(..)
            ) =>
        {
            typed.value.value.clone().into_string()
        }
        _ => None,
    }
}

fn parse_timestamp_text(text: &str) -> Result<i64> {
    let target = DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()));
    let value = ScalarValue::Utf8(Some(text.to_string()))
        .cast_to(&target)
        .map_err(|error| plan_datafusion_err!("Invalid TIMESTAMP AS OF value {text:?}: {error}"))?;
    match value {
        ScalarValue::TimestampMillisecond(Some(ms), _) => Ok(ms),
        _ => plan_err!("Invalid TIMESTAMP AS OF value {text:?}"),
    }
}

async fn evaluate_timestamp_expr(state: &SessionState, expr: &SqlExpr) -> Result<i64> {
    let sql = format!("SELECT CAST(({expr}) AS TIMESTAMP) AS __quail_ts");
    let context = SessionContext::new_with_state(state.clone());
    let frame = context.sql(&sql).await.map_err(|error| {
        plan_datafusion_err!("Invalid TIMESTAMP AS OF expression ({expr}): {error}")
    })?;
    let batches = frame.collect().await.map_err(|error| {
        plan_datafusion_err!("Invalid TIMESTAMP AS OF expression ({expr}): {error}")
    })?;
    let batch = batches
        .first()
        .filter(|batch| batch.num_rows() == 1 && batch.num_columns() == 1)
        .ok_or_else(|| {
            plan_datafusion_err!(
                "TIMESTAMP AS OF expression ({expr}) must evaluate to one timestamp"
            )
        })?;
    let scalar = ScalarValue::try_from_array(batch.column(0), 0)?;
    let target = DataType::Timestamp(TimeUnit::Millisecond, Some("UTC".into()));
    match scalar.cast_to(&target)? {
        ScalarValue::TimestampMillisecond(Some(ms), _) => Ok(ms),
        _ => plan_err!("TIMESTAMP AS OF expression ({expr}) evaluated to NULL"),
    }
}

#[derive(Debug)]
struct OverlayCatalogList {
    base: Arc<dyn CatalogProviderList>,
    direct: Arc<HashMap<ResolvedName, Arc<dyn TableProvider>>>,
    hidden: Option<Arc<MemoryCatalogProvider>>,
}

impl CatalogProviderList for OverlayCatalogList {
    fn register_catalog(
        &self,
        name: String,
        catalog: Arc<dyn CatalogProvider>,
    ) -> Option<Arc<dyn CatalogProvider>> {
        self.base.register_catalog(name, catalog)
    }

    fn catalog_names(&self) -> Vec<String> {
        self.base.catalog_names()
    }

    fn catalog(&self, name: &str) -> Option<Arc<dyn CatalogProvider>> {
        if name == TIME_TRAVEL_CATALOG
            && let Some(hidden) = &self.hidden
        {
            return Some(Arc::clone(hidden) as Arc<dyn CatalogProvider>);
        }
        let base = self.base.catalog(name)?;
        if self.direct.keys().any(|resolved| resolved.catalog == name) {
            Some(Arc::new(OverlayCatalog {
                catalog_name: name.to_string(),
                base,
                direct: Arc::clone(&self.direct),
            }))
        } else {
            Some(base)
        }
    }
}

#[derive(Debug)]
struct OverlayCatalog {
    catalog_name: String,
    base: Arc<dyn CatalogProvider>,
    direct: Arc<HashMap<ResolvedName, Arc<dyn TableProvider>>>,
}

impl CatalogProvider for OverlayCatalog {
    fn schema_names(&self) -> Vec<String> {
        self.base.schema_names()
    }

    fn schema(&self, name: &str) -> Option<Arc<dyn SchemaProvider>> {
        let base = self.base.schema(name)?;
        let overrides: HashMap<String, Arc<dyn TableProvider>> = self
            .direct
            .iter()
            .filter(|(resolved, _)| {
                resolved.catalog == self.catalog_name && resolved.schema == name
            })
            .map(|(resolved, provider)| (resolved.table.clone(), Arc::clone(provider)))
            .collect();
        if overrides.is_empty() {
            Some(base)
        } else {
            Some(Arc::new(OverlaySchema { base, overrides }))
        }
    }
}

#[derive(Debug)]
struct OverlaySchema {
    base: Arc<dyn SchemaProvider>,
    overrides: HashMap<String, Arc<dyn TableProvider>>,
}

#[async_trait]
impl SchemaProvider for OverlaySchema {
    fn table_names(&self) -> Vec<String> {
        self.base.table_names()
    }

    async fn table_type(&self, name: &str) -> Result<Option<TableType>> {
        if self.overrides.contains_key(name) {
            return Ok(Some(TableType::Base));
        }
        self.base.table_type(name).await
    }

    async fn table(&self, name: &str) -> Result<Option<Arc<dyn TableProvider>>> {
        if let Some(provider) = self.overrides.get(name) {
            return Ok(Some(Arc::clone(provider)));
        }
        self.base.table(name).await
    }

    fn table_exist(&self, name: &str) -> bool {
        self.overrides.contains_key(name) || self.base.table_exist(name)
    }
}
