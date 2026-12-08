//! AI queries over the tables of `tests/helpers/generated.py`.
//!
//! A query renders each AI call as a macro, such as `IF2(r.body)`. The
//! server expands a macro to its AI call for Quail and to SQL over the
//! document's text for plain DataFusion. Each type lists its simplest
//! variant first, which is where Ephyra shrinks a counterexample to.

use ephyra::{Arbitrary, gens};

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Table {
    R,
    T,
}

impl Table {
    fn name(self) -> &'static str {
        match self {
            Table::R => "r",
            Table::T => "t",
        }
    }
}

/// The expression an AI call reads from a table.
#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Document {
    Body,
    Lower,
    WithId,
}

#[derive(Clone, Copy)]
struct Column {
    table: Table,
    document: Document,
}

impl Column {
    fn name(self) -> &'static str {
        self.table.name()
    }

    fn text(self) -> String {
        let name = self.name();
        match self.document {
            Document::Body => format!("{name}.body"),
            Document::Lower => format!("lower({name}.body)"),
            Document::WithId => format!("{name}.body || ' ' || {name}.id"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Key {
    One,
    Two,
    Three,
}

impl Key {
    fn number(self) -> u8 {
        match self {
            Key::One => 1,
            Key::Two => 2,
            Key::Three => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Name {
    Acme,
    AcmeLower,
    Globex,
    Hooli,
}

impl Name {
    fn text(self) -> &'static str {
        match self {
            Name::Acme => "Acme",
            Name::AcmeLower => "acme",
            Name::Globex => "Globex",
            Name::Hooli => "Hooli",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Label {
    A,
    B,
    C,
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Pattern {
    Prefix,
    Contains,
    Letter,
}

impl Pattern {
    fn text(self) -> &'static str {
        match self {
            Pattern::Prefix => "A%",
            Pattern::Contains => "%acme%",
            Pattern::Letter => "%o%",
        }
    }
}

/// An AI call that returns text: `AI.MAP`, `AI.EXTRACT`, or `AI.CLASSIFY`.
#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Text {
    Classify(Key),
    Map(Key),
    Extract(Key),
}

impl Text {
    fn sql(self, column: &str) -> String {
        let (name, key) = match self {
            Text::Classify(key) => ("CL", key),
            Text::Map(key) => ("MP", key),
            Text::Extract(key) => ("EX", key),
        };
        format!("{name}{}({column})", key.number())
    }
}

/// A predicate over one document column and its table's `stars`.
#[derive(Clone, Debug, PartialEq, Arbitrary)]
#[ephyra(max_depth = 3)]
pub enum Test {
    Stars {
        above: bool,
        #[ephyra(gen = gens::int(1u8..=3))]
        bound: u8,
    },
    If(Key),
    NotIf(Key),
    IfIsFalse(Key),
    Label {
        key: Key,
        equal: bool,
        label: Label,
    },
    LabelIn {
        key: Key,
        negated: bool,
    },
    Score {
        key: Key,
        above: bool,
    },
    Like {
        key: Key,
        negated: bool,
        pattern: Pattern,
    },
    Lower {
        key: Key,
        name: Name,
    },
    Longer {
        key: Key,
        #[ephyra(gen = gens::int(4u8..=5))]
        length: u8,
    },
    Extracted {
        key: Key,
        negated: bool,
    },
    Initial {
        key: Key,
        name: Name,
    },
    Not(Box<Test>),
    And(Box<Test>, Box<Test>),
    Or(Box<Test>, Box<Test>),
}

impl Test {
    fn sql(&self, scope: Column) -> String {
        let table = scope.table;
        let column = scope.text();
        let call = |name: &str, key: &Key| format!("{name}{}({column})", key.number());
        match self {
            Test::Stars { above, bound } => {
                let operator = if *above { ">" } else { "<=" };
                format!("{}.stars {operator} {bound}", table.name())
            }
            Test::If(key) => call("IF", key),
            Test::NotIf(key) => format!("NOT {}", call("IF", key)),
            Test::IfIsFalse(key) => format!("{} = FALSE", call("IF", key)),
            Test::Label { key, equal, label } => {
                let operator = if *equal { "=" } else { "<>" };
                let label = format!("{label:?}").to_lowercase();
                format!("{} {operator} '{label}'", call("CL", key))
            }
            Test::LabelIn { key, negated } => {
                let operator = if *negated { "NOT IN" } else { "IN" };
                format!("{} {operator} ('a', 'c')", call("CL", key))
            }
            Test::Score { key, above } => {
                let operator = if *above { ">" } else { "<=" };
                format!("{} {operator} 0.5", call("SC", key))
            }
            Test::Like {
                key,
                negated,
                pattern,
            } => {
                let operator = if *negated { "NOT LIKE" } else { "ILIKE" };
                format!("{} {operator} '{}'", call("MP", key), pattern.text())
            }
            Test::Lower { key, name } => {
                let name = name.text().to_lowercase();
                format!("lower({}) = '{name}'", call("MP", key))
            }
            Test::Longer { key, length } => format!("length({}) > {length}", call("MP", key)),
            Test::Extracted { key, negated } => {
                let not = if *negated { "NOT " } else { "" };
                format!("{} IS {not}NULL", call("EX", key))
            }
            Test::Initial { key, name } => {
                format!("left({}, 1) = '{}'", call("EX", key), &name.text()[..1])
            }
            Test::Not(test) => format!("NOT ({})", test.sql(scope)),
            Test::And(left, right) => format!("({} AND {})", left.sql(scope), right.sql(scope)),
            Test::Or(left, right) => format!("({} OR {})", left.sql(scope), right.sql(scope)),
        }
    }
}

/// A selected expression over one document column.
#[derive(Clone, Debug, PartialEq, Arbitrary)]
pub enum Value {
    Text(Text),
    Score(Key),
    If(Key),
    Lower(Text),
    Case(Test, Text),
}

impl Value {
    fn sql(&self, scope: Column) -> String {
        let column = scope.text();
        match self {
            Value::Text(text) => text.sql(&column),
            Value::Score(key) => format!("SC{}({column})", key.number()),
            Value::If(key) => format!("IF{}({column})", key.number()),
            Value::Lower(text) => format!("lower({})", text.sql(&column)),
            Value::Case(test, text) => format!(
                "CASE WHEN {} THEN {} ELSE 'none' END",
                test.sql(scope),
                text.sql(&column)
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum KeyJoin {
    Inner,
    Left,
    Right,
    Full,
    LeftSemi,
    LeftAnti,
}

impl KeyJoin {
    fn sql(self) -> &'static str {
        match self {
            KeyJoin::Inner => "JOIN",
            KeyJoin::Left => "LEFT JOIN",
            KeyJoin::Right => "RIGHT JOIN",
            KeyJoin::Full => "FULL JOIN",
            KeyJoin::LeftSemi => "LEFT SEMI JOIN",
            KeyJoin::LeftAnti => "LEFT ANTI JOIN",
        }
    }

    fn keeps_both_sides(self) -> bool {
        !matches!(self, KeyJoin::LeftSemi | KeyJoin::LeftAnti)
    }
}

/// A second term of a key join's ON clause.
#[derive(Clone, Debug, PartialEq, Arbitrary)]
pub enum KeyTerm {
    None,
    Id,
    Name(Key),
    Test(Test),
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum PairJoin {
    Inner,
    Left,
    Right,
    Full,
}

/// A second term of a pair join's ON clause.
#[derive(Clone, Debug, PartialEq, Arbitrary)]
pub enum PairTerm {
    None,
    Stars,
    Test(Test),
}

#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum SetOperator {
    UnionAll,
    Intersect,
    Except,
}

impl SetOperator {
    fn sql(self) -> &'static str {
        match self {
            SetOperator::UnionAll => "UNION ALL",
            SetOperator::Intersect => "INTERSECT",
            SetOperator::Except => "EXCEPT",
        }
    }
}

/// The rows a query keeps, in the order of its unique first column.
#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub struct RowLimit {
    descending: bool,
    #[ephyra(gen = gens::int(1u8..=4))]
    count: u8,
    #[ephyra(gen = gens::int(0u8..=2))]
    offset: u8,
}

impl RowLimit {
    fn sql(limit: &Option<RowLimit>, key: &str) -> String {
        let Some(limit) = limit else {
            return String::new();
        };
        let order = if limit.descending { " DESC" } else { "" };
        let offset = match limit.offset {
            0 => String::new(),
            offset => format!(" OFFSET {offset}"),
        };
        format!(" ORDER BY {key}{order} LIMIT {}{offset}", limit.count)
    }
}

/// An AI call that returns open-ended text: `AI.MAP` or `AI.EXTRACT`.
///
/// Quail rejects a comparison of an `AI.CLASSIFY` answer with a value
/// outside its labels, so a comparison with a name reads one of these.
#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum OpenText {
    Map(Key),
    Extract(Key),
}

impl OpenText {
    fn text(self) -> Text {
        match self {
            OpenText::Map(key) => Text::Map(key),
            OpenText::Extract(key) => Text::Extract(key),
        }
    }
}

/// A predicate over the answer a derived table computed.
#[derive(Clone, Copy, Debug, PartialEq, Arbitrary)]
pub enum Outer {
    Equals(Name),
    Differs(Name),
    Absent,
    Present,
}

#[derive(Clone, Debug, PartialEq, Arbitrary)]
pub enum Query {
    OneTable {
        table: Table,
        #[ephyra(gen = gens::vec(ephyra::any::<Value>()).len(0..=2))]
        values: Vec<Value>,
        test: Test,
        row_limit: Option<RowLimit>,
    },
    KeyJoin {
        table: Table,
        answer: Text,
        join: KeyJoin,
        term: KeyTerm,
        selects_answer: bool,
        filter: Option<Test>,
    },
    PairJoin {
        key: Key,
        join: PairJoin,
        term: PairTerm,
        filter: Option<(Table, Test)>,
    },
    InNames {
        table: Table,
        answer: Text,
        negated: bool,
    },
    ExistsName {
        table: Table,
        answer: Text,
        negated: bool,
    },
    ExistsDocument {
        table: Table,
        test: Test,
        negated: bool,
    },
    CountNames {
        table: Table,
        answer: Text,
    },
    ExistsPair(Key),
    CountByAnswer {
        table: Table,
        answer: Text,
        filter: Option<Test>,
        #[ephyra(gen = gens::int(0u8..=2))]
        more_than: u8,
    },
    SumByStars {
        table: Table,
        test: Test,
        filter: Option<Test>,
    },
    Distinct {
        table: Table,
        value: Value,
        filter: Option<Test>,
    },
    SetOperation {
        table: Table,
        answer: Text,
        operator: SetOperator,
        filter: Option<Test>,
    },
    TopScores {
        table: Table,
        key: Key,
        #[ephyra(gen = gens::int(1u8..=4))]
        row_limit: u8,
        filter: Option<Test>,
    },
    Derived {
        table: Table,
        answer: OpenText,
        filter: Option<Test>,
        outer: Outer,
    },
    Aggregates {
        table: Table,
        key: Key,
        answer: Text,
        filter: Option<Test>,
    },
    Ranked {
        table: Table,
        answer: Text,
        filter: Option<Test>,
    },
}

fn filtered(filter: &Option<Test>, scope: Column) -> String {
    filter
        .as_ref()
        .map(|test| format!(" WHERE {}", test.sql(scope)))
        .unwrap_or_default()
}

impl Query {
    fn sql(&self, document: Document) -> String {
        let scope = |table: &Table| Column {
            table: *table,
            document,
        };
        match self {
            Query::OneTable {
                table,
                values,
                test,
                row_limit,
            } => {
                let scope = scope(table);
                let name = scope.name();
                let values: String = values
                    .iter()
                    .enumerate()
                    .map(|(index, value)| format!(", {} AS c{index}", value.sql(scope)))
                    .collect();
                format!(
                    "SELECT {name}.id{values} FROM {name} WHERE {}{}",
                    test.sql(scope),
                    RowLimit::sql(row_limit, &format!("{name}.id"))
                )
            }
            Query::KeyJoin {
                table,
                answer,
                join,
                term,
                selects_answer,
                filter,
            } => {
                let scope = scope(table);
                let name = scope.name();
                let answer = answer.sql(&scope.text());
                let term = match term {
                    KeyTerm::None => String::new(),
                    KeyTerm::Id => format!(" AND v.rid = {name}.id"),
                    KeyTerm::Name(key) => format!(" AND IF{}(v.name)", key.number()),
                    KeyTerm::Test(test) => format!(" AND {}", test.sql(scope)),
                };
                let selected = match (join.keeps_both_sides(), selects_answer) {
                    (false, _) => format!("{name}.id"),
                    (true, false) => format!("{name}.id, v.id"),
                    (true, true) => format!("{name}.id, v.id, {answer} AS c0"),
                };
                format!(
                    "SELECT {selected} FROM {name} {} v ON v.name = {answer}{term}{}",
                    join.sql(),
                    filtered(filter, scope)
                )
            }
            Query::PairJoin {
                key,
                join,
                term,
                filter,
            } => {
                let join = match join {
                    PairJoin::Inner => "JOIN",
                    PairJoin::Left => "LEFT JOIN",
                    PairJoin::Right => "RIGHT JOIN",
                    PairJoin::Full => "FULL JOIN",
                };
                let term = match term {
                    PairTerm::None => String::new(),
                    PairTerm::Stars => " AND r.stars = t.stars".to_string(),
                    PairTerm::Test(test) => format!(" AND {}", test.sql(scope(&Table::R))),
                };
                let filter = filter
                    .as_ref()
                    .map(|(table, test)| format!(" WHERE {}", test.sql(scope(table))))
                    .unwrap_or_default();
                format!(
                    "SELECT r.id, t.id FROM r {join} t ON JN{}({}, {}){term}{filter}",
                    key.number(),
                    scope(&Table::R).text(),
                    scope(&Table::T).text()
                )
            }
            Query::InNames {
                table,
                answer,
                negated,
            } => {
                let name = table.name();
                let operator = if *negated { "NOT IN" } else { "IN" };
                format!(
                    "SELECT {name}.id FROM {name} WHERE {} {operator} \
                     (SELECT v.name FROM v WHERE v.name IS NOT NULL)",
                    answer.sql(&scope(table).text())
                )
            }
            Query::ExistsName {
                table,
                answer,
                negated,
            } => {
                let name = table.name();
                let not = if *negated { "NOT " } else { "" };
                format!(
                    "SELECT {name}.id FROM {name} WHERE {not}EXISTS \
                     (SELECT 1 FROM v WHERE v.name = {})",
                    answer.sql(&scope(table).text())
                )
            }
            Query::ExistsDocument {
                table,
                test,
                negated,
            } => {
                let name = table.name();
                let not = if *negated { "NOT " } else { "" };
                format!(
                    "SELECT v.id FROM v WHERE {not}EXISTS \
                     (SELECT 1 FROM {name} WHERE {name}.id = v.rid AND {})",
                    test.sql(scope(table))
                )
            }
            Query::CountNames { table, answer } => {
                let name = table.name();
                format!(
                    "SELECT {name}.id, (SELECT COUNT(*) FROM v WHERE v.name = {}) AS n FROM {name}",
                    answer.sql(&scope(table).text())
                )
            }
            Query::ExistsPair(key) => format!(
                "SELECT r.id FROM r WHERE EXISTS \
                 (SELECT 1 FROM v WHERE JN{}({}, v.name))",
                key.number(),
                scope(&Table::R).text()
            ),
            Query::CountByAnswer {
                table,
                answer,
                filter,
                more_than,
            } => {
                let having = match more_than {
                    0 => String::new(),
                    more_than => format!(" HAVING COUNT(*) > {more_than}"),
                };
                format!(
                    "SELECT {} AS g, COUNT(*) AS n FROM {}{} GROUP BY 1{having}",
                    answer.sql(&scope(table).text()),
                    table.name(),
                    filtered(filter, scope(table))
                )
            }
            Query::SumByStars {
                table,
                test,
                filter,
            } => {
                let name = table.name();
                format!(
                    "SELECT {name}.stars, SUM(CASE WHEN {} THEN 1 ELSE 0 END) AS n \
                     FROM {name}{} GROUP BY {name}.stars",
                    test.sql(scope(table)),
                    filtered(filter, scope(table))
                )
            }
            Query::Distinct {
                table,
                value,
                filter,
            } => format!(
                "SELECT DISTINCT {} AS c0 FROM {}{}",
                value.sql(scope(table)),
                table.name(),
                filtered(filter, scope(table))
            ),
            Query::SetOperation {
                table,
                answer,
                operator,
                filter,
            } => {
                let name = table.name();
                format!(
                    "SELECT {name}.id, {} AS c0 FROM {name}{} {} SELECT v.rid, v.name FROM v",
                    answer.sql(&scope(table).text()),
                    filtered(filter, scope(table)),
                    operator.sql()
                )
            }
            Query::TopScores {
                table,
                key,
                row_limit,
                filter,
            } => {
                let name = table.name();
                format!(
                    "SELECT {name}.id, SC{}({}) AS c0 FROM {name}{} \
                     ORDER BY c0 DESC, {name}.id LIMIT {row_limit}",
                    key.number(),
                    scope(table).text(),
                    filtered(filter, scope(table))
                )
            }
            Query::Derived {
                table,
                answer,
                filter,
                outer,
            } => {
                let name = table.name();
                let outer = match outer {
                    Outer::Equals(name) => format!("s.c0 = '{}'", name.text()),
                    Outer::Differs(name) => format!("s.c0 <> '{}'", name.text()),
                    Outer::Absent => "s.c0 IS NULL".to_string(),
                    Outer::Present => "s.c0 IS NOT NULL".to_string(),
                };
                format!(
                    "SELECT s.id, s.c0 FROM (SELECT {name}.id, {} AS c0 FROM {name}{}) s \
                     WHERE {outer}",
                    answer.text().sql(&scope(table).text()),
                    filtered(filter, scope(table))
                )
            }
            Query::Aggregates {
                table,
                key,
                answer,
                filter,
            } => {
                let answer = answer.sql(&scope(table).text());
                format!(
                    "SELECT MAX(SC{}({})) AS high, MIN({answer}) AS low, \
                     COUNT(DISTINCT {answer}) AS n FROM {}{}",
                    key.number(),
                    scope(table).text(),
                    table.name(),
                    filtered(filter, scope(table))
                )
            }
            Query::Ranked {
                table,
                answer,
                filter,
            } => {
                let name = table.name();
                format!(
                    "SELECT {name}.id, ROW_NUMBER() OVER \
                     (PARTITION BY {} ORDER BY {name}.id) AS n FROM {name}{}",
                    answer.sql(&scope(table).text()),
                    filtered(filter, scope(table))
                )
            }
        }
    }
}

/// One query, the expression its AI calls read, and the seed of its tables.
#[derive(Clone, Debug, PartialEq, Arbitrary)]
pub struct Case {
    #[ephyra(gen = gens::int(0u8..=7))]
    pub seed: u8,
    document: Document,
    query: Query,
}

impl Case {
    /// Returns the query with each AI call as a macro.
    pub fn sql(&self) -> String {
        self.query.sql(self.document)
    }
}
