use std::sync::{Arc, Mutex, PoisonError};

use datafusion::arrow::datatypes::Schema;
use datafusion::catalog::{CatalogProvider, SchemaProvider};
use datafusion::common::{DataFusionError, Result, internal_datafusion_err, plan_err};
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::Ident;
use datafusion::sql::sqlparser::dialect::DuckDbDialect;
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::Token;

pub type Options = Vec<(String, String)>;

pub struct Attached {
    pub tables: Option<Arc<dyn SchemaProvider>>,
    pub schemas: Arc<dyn CatalogProvider>,
}

pub type OpenDatabase = fn(&str, String, Options) -> Result<Attached>;

struct Opener {
    open: OpenDatabase,
    attaching: Mutex<()>,
}

pub fn open_databases_with(context: &SessionContext, open: OpenDatabase) {
    let state = context.state_ref();
    let mut state = state.write();
    state.config_mut().set_extension(Arc::new(Opener {
        open,
        attaching: Mutex::default(),
    }));
}

pub fn attach_database(context: &SessionContext, statement: &str) -> Result<()> {
    let Some(attach) = Attach::parsed(statement)? else {
        return plan_err!("Expected an ATTACH statement");
    };
    attach.run(context)?;
    Ok(())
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
            context.register_catalog(name, attached.schemas);
        } else if !self.if_not_exists {
            return plan_err!("The name {name} is already attached");
        }
        Ok(Arc::new(Schema::empty()))
    }
}
