use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[macro_export]
macro_rules! tagged_struct {
    (
        $(#[$doc:meta])*
        $name:ident($body:ident, $wrapper:ident) = $tag:literal $(| $old:literal)* {
            $($(#[$field_doc:meta])* $field:ident: $field_type:ty $(= $absent:ident)?),* $(,)?
        }
    ) => {
        $(#[$doc])*
        #[derive(Debug, Clone, PartialEq)]
        pub struct $name {
            $($(#[$field_doc])* pub $field: $field_type,)*
        }

        #[derive(serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct $body {
            $($(#[serde($absent)])? $field: $field_type,)*
        }

        #[derive(serde::Serialize, serde::Deserialize)]
        #[serde(tag = "type")]
        enum $wrapper {
            #[serde(rename = $tag $(, alias = $old)*)]
            Value($body),
        }

        impl serde::Serialize for $name {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serde::Serialize::serialize(&$wrapper::Value($body {
                    $($field: self.$field.clone(),)*
                }), serializer)

            }
        }

        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let $wrapper::Value(body) = <$wrapper as serde::Deserialize>::deserialize(deserializer)?;
                Ok($name {
                    $($field: body.$field,)*
                })
            }
        }
    };
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ValueExpression {
    #[serde(
        rename = "quail.common.expressions.ColumnRef",
        alias = "quail.logical.expressions.ColumnRef"
    )]
    ColumnRef(ColumnRef),
    #[serde(
        rename = "quail.common.expressions.GetField",
        alias = "quail.logical.expressions.GetField"
    )]
    GetField(GetField),
    #[serde(rename = "quail.common.expressions.Expression")]
    Value(Expression),
    #[serde(
        rename = "quail.common.expressions.Alias",
        alias = "quail.logical.expressions.Alias"
    )]
    Alias(Alias),
    #[serde(
        rename = "quail.common.expressions.ModelCall",
        alias = "quail.logical.expressions.ModelCall"
    )]
    ModelCall(ModelCall),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ColumnRef {
    pub alias: String,
    pub provider: String,
    pub column: String,
}

impl ColumnRef {
    pub fn name(&self, qualified: bool) -> String {
        if qualified && !self.alias.is_empty() {
            format!("{}.{}", self.alias, self.column)
        } else {
            self.column.clone()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GetField {
    pub input: Box<ValueExpression>,
    pub field: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expression {
    pub encoded: String,
    pub columns: Vec<ColumnRef>,
    #[serde(default)]
    pub types: Vec<String>,
    pub text: String,
}

impl Expression {
    pub fn text_with(&self, qualified: bool) -> String {
        let mut out = String::new();
        let mut chars = self.text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '{' if chars.peek() == Some(&'{') => {
                    chars.next();
                    out.push('{');
                }
                '}' if chars.peek() == Some(&'}') => {
                    chars.next();
                    out.push('}');
                }
                '{' => {
                    let mut digits = String::new();
                    for digit in chars.by_ref() {
                        if digit == '}' {
                            break;
                        }
                        digits.push(digit);
                    }
                    match digits
                        .parse::<usize>()
                        .ok()
                        .and_then(|at| self.columns.get(at))
                    {
                        Some(column) => out.push_str(&column.name(qualified)),
                        None => out.push_str(&format!("{{{digits}}}")),
                    }
                }
                other => out.push(other),
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Alias {
    pub expression: Box<ValueExpression>,
    pub name: String,
}

tagged_struct! {
    Prompt(PromptFields, PromptTagged) = "quail.common.expressions.Prompt" | "quail.logical.expressions.Prompt" {
        template: String,
        args: Vec<ValueExpression>,
        preamble: String,
        tail: String,
        frame: String,
        frame_text: String,
        kind: String,
        layout: String,
        tail_segments: Vec<String>,
        label_texts: Vec<(String, String, String)>,
        label_prefix: String,
        categories: Vec<String>,
        descriptions: Vec<String>,
        task_description: String,
        turn: (String, String),
        source: String,
        letters: Vec<String>,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelCall {
    pub prompt: Box<Prompt>,
    pub kind: String,
    pub labels: Value,
    pub descriptions: Value,
    pub probabilities: bool,
    pub question: String,
    pub pooling: String,
    pub max_answer_tokens: i64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreTest {
    pub call: ModelCall,
    pub test: ValueExpression,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Projected {
    Name(String),
    Expression(ValueExpression),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TaggedModelCall {
    #[serde(
        rename = "quail.common.expressions.ModelCall",
        alias = "quail.logical.expressions.ModelCall"
    )]
    Call(ModelCall),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Asked {
    #[serde(
        rename = "quail.common.expressions.ModelCall",
        alias = "quail.logical.expressions.ModelCall"
    )]
    Call(ModelCall),
    #[serde(rename = "quail.common.expressions.ScoreTest")]
    Compare(ScoreTest),
}

tagged_struct! {
    FilterPredicate(FilterPredicateFields, FilterPredicateTagged) = "quail.common.expressions.FilterPredicate" | "quail.logical.expressions.FilterPredicate" {
        expression: Asked,
        selectivity: Option<f64>,
        precondition: Option<ValueExpression>,
        alternative: Option<ValueExpression>,
        answer: Option<String>,
        precondition_selectivity: Option<f64>,
        negated: bool = default,
        disjunction: Option<String>,
        short_circuit: bool = default,
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct AskedRows {
    precondition: Option<ValueExpression>,
    alternative: Option<ValueExpression>,
    disjunction: Option<String>,
    short_circuit: bool,
    keeps_unasked: bool,
}

impl AskedRows {
    pub fn of_column(precondition: Option<&ValueExpression>) -> Self {
        AskedRows {
            precondition: precondition.cloned(),
            keeps_unasked: true,
            ..AskedRows::default()
        }
    }

    pub fn of_filter(
        precondition: Option<&ValueExpression>,
        alternative: Option<&ValueExpression>,
        answer: Option<&String>,
        disjunction: Option<&String>,
        short_circuit: bool,
    ) -> Self {
        AskedRows {
            precondition: precondition.cloned(),
            alternative: alternative.cloned(),
            disjunction: disjunction.cloned(),
            short_circuit,
            keeps_unasked: answer.is_some(),
        }
    }

    fn undecided(&self) -> (Option<&ValueExpression>, Option<&String>) {
        if self.short_circuit {
            (self.alternative.as_ref(), self.disjunction.as_ref())
        } else {
            (None, None)
        }
    }

    fn within(&self, read: &AskedRows) -> bool {
        let same = |theirs: Option<&ValueExpression>, ours: Option<&ValueExpression>| {
            theirs.is_none_or(|theirs| Some(theirs) == ours)
        };
        let (theirs, ours) = (read.undecided(), self.undecided());
        same(read.precondition.as_ref(), self.precondition.as_ref())
            && same(theirs.0, ours.0)
            && theirs.1.is_none_or(|name| Some(name) == ours.1)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ReadRows {
    document_head: Option<Vec<i64>>,
    every: bool,
    asked: Vec<AskedRows>,
    split: Vec<String>,
}

impl ReadRows {
    pub fn read(&mut self, document_head: &[i64], asked: &AskedRows, closes_or: bool) -> bool {
        if self.document_head.as_deref() != Some(document_head) {
            let mut split = std::mem::take(&mut self.split);
            split.extend(
                self.asked
                    .iter()
                    .filter_map(|read| read.disjunction.clone()),
            );
            *self = ReadRows {
                document_head: Some(document_head.to_vec()),
                split,
                ..ReadRows::default()
            };
        }
        let resident = self.every || self.asked.iter().any(|read| asked.within(read));
        let whole = asked
            .disjunction
            .as_ref()
            .is_none_or(|name| !self.split.contains(name));
        let opens = !self
            .asked
            .iter()
            .any(|read| read.disjunction.is_some() && read.disjunction == asked.disjunction);
        let asks_every = asked.precondition.is_none()
            && (!asked.short_circuit || (asked.alternative.is_none() && whole && opens));
        let returns_asked = !asked.keeps_unasked
            && asked.alternative.is_none()
            && whole
            && (closes_or || asked.disjunction.is_none());
        self.every |= asks_every || returns_asked;
        self.asked.push(asked.clone());
        resident
    }
}

impl FilterPredicate {
    pub fn asked_rows(&self) -> AskedRows {
        AskedRows::of_filter(
            self.precondition.as_ref(),
            self.alternative.as_ref(),
            self.answer.as_ref(),
            self.disjunction.as_ref(),
            self.short_circuit,
        )
    }
}

tagged_struct! {
    Equality(EqualityFields, EqualityTagged) = "quail.common.expressions.Equality" | "quail.logical.expressions.Equality" {
        left: ValueExpression,
        right: ValueExpression,
    }
}

tagged_struct! {
    ExtractStruct(ExtractStructFields, ExtractStructTagged) = "quail.common.expressions.ExtractStruct" | "quail.logical.expressions.ExtractStruct" {
        name: String,
        fields: Vec<String>,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueType {
    FilterAnswers,
    JoinAnswers,
    LabelAnswers,
    ExtractAnswers,
    Pairs,
    Rows,
    Any,
}

tagged_struct! {
    PortRef(PortRefFields, PortRefTagged) = "quail.physical.base.PortRef" {
        node_id: String,
        port: String,
    }
}

tagged_struct! {
    InputPort(InputPortFields, InputPortTagged) = "quail.physical.base.InputPort" {
        name: String,
        value_type: ValueType,
        source: PortRef,
        schema: Vec<String>,
    }
}

tagged_struct! {
    AnswerOutput(AnswerOutputFields, AnswerOutputTagged) = "quail.physical.base.AnswerOutput" {
        kind: String,
        name: String,
        columns: Vec<String>,
    }
}

tagged_struct! {
    OutputPort(OutputPortFields, OutputPortTagged) = "quail.physical.base.OutputPort" {
        name: String,
        value_type: ValueType,
        schema: Vec<String>,
        answer: Option<AnswerOutput>,
    }
}

pub type TokenIds = Vec<i64>;

tagged_struct! {
    ScoreSpec(ScoreSpecFields, ScoreSpecTagged) = "quail.physical.nodes.inference.ScoreSpec" {
        name: String,
        aliases: Vec<String>,
        query_template: String,
        arguments: Vec<(String, String)>,
        expected_rows: f64,
        estimated_seconds: f64,
        estimated_work: Vec<f64> = default,
        prompt_token_parts: Vec<TokenIds>,
        share_prefixes: bool,
        pair_fraction: f64,
        draws: i64,
        state_tail_tokens: i64,
        question_header_token_ids: TokenIds,
    }
}

tagged_struct! {
    ClassifySpec(ClassifySpecFields, ClassifySpecTagged) = "quail.physical.nodes.classify.ClassifySpec" {
        name: String,
        aliases: Vec<String>,
        query_template: String,
        arguments: Vec<(String, String)>,
        expected_rows: f64,
        estimated_seconds: f64,
        estimated_work: Vec<f64> = default,
        prompt_token_parts: Vec<TokenIds>,
        share_prefixes: bool,
        pair_fraction: f64,
        draws: i64,
        labels: Vec<String>,
        label_token_ids: Vec<TokenIds>,
        scoring: String,
        probabilities: bool,
        join_layout: Option<(Vec<Value>, Vec<Value>)>,
        frame_tokens: i64,
        state_tail_tokens: i64,
        question_header_token_ids: TokenIds,
        separator_tokens: i64,
    }
}

tagged_struct! {
    ExtractSpec(ExtractSpecFields, ExtractSpecTagged) = "quail.physical.nodes.extract.ExtractSpec" {
        name: String,
        aliases: Vec<String>,
        query_template: String,
        arguments: Vec<(String, String)>,
        expected_rows: f64,
        estimated_seconds: f64,
        estimated_work: Vec<f64> = default,
        prompt_token_parts: Vec<TokenIds>,
        share_prefixes: bool,
        question: String,
        max_answer_tokens: i64,
        draft_tokens: i64,
        draft_policy: String,
        expected_answer_tokens: i64,
        round_cost_per_token: f64,
        top_tokens: i64,
        first_window_chars: i64,
        window_chars: i64,
        state_tail_tokens: i64,
        question_header_token_ids: TokenIds,
        read_slots: Vec<i64>,
    }
}

tagged_struct! {
    MapSpec(MapSpecFields, MapSpecTagged) = "quail.physical.nodes.map.MapSpec" {
        name: String,
        aliases: Vec<String>,
        query_template: String,
        arguments: Vec<(String, String)>,
        expected_rows: f64,
        estimated_seconds: f64,
        estimated_work: Vec<f64> = default,
        prompt_token_parts: Vec<TokenIds>,
        share_prefixes: bool,
        max_answer_tokens: i64,
        expected_answer_tokens: i64,
    }
}

tagged_struct! {
    SaeFeaturesSpec(SaeFeaturesSpecFields, SaeFeaturesSpecTagged) = "quail.physical.nodes.sae_features.SaeFeaturesSpec" {
        name: String,
        aliases: Vec<String>,
        query_template: String,
        arguments: Vec<(String, String)>,
        expected_rows: f64,
        estimated_seconds: f64,
        estimated_work: Vec<f64> = default,
        prompt_token_parts: Vec<TokenIds>,
        share_prefixes: bool,
        pooling: String,
    }
}

tagged_struct! {
    RequestFilterSpec(RequestFilterSpecFields, RequestFilterSpecTagged) = "quail.baselines.nodes.RequestFilterSpec" {
        alias: String,
        written_positions: Vec<i64>,
        question_token_ids: Vec<TokenIds>,
        question_texts: Vec<String>,
    }
}

tagged_struct! {
    RequestClassifySpec(RequestClassifySpecFields, RequestClassifySpecTagged) = "quail.baselines.nodes.RequestClassifySpec" {
        alias: String,
        output: String,
        tail_token_ids: TokenIds,
        labels: Vec<String>,
        label_token_ids: Vec<TokenIds>,
        tests: Vec<(i64, Value)>,
        partner: Option<String>,
        join_layout_token_ids: Vec<TokenIds>,
        join_written_position: Option<i64>,
        option_offsets: Vec<i64>,
    }
}

tagged_struct! {
    RequestJoinSpec(RequestJoinSpecFields, RequestJoinSpecTagged) = "quail.baselines.nodes.RequestJoinSpec" {
        written_position: i64,
        aliases: Vec<String>,
        outer_aliases: Vec<String>,
        anchor: Option<String>,
        semantics: String,
        selectivity: Option<f64>,
        label_token_ids: Vec<(String, TokenIds)>,
        frame_token_ids: Vec<(String, TokenIds)>,
        tail_token_ids: TokenIds,
        label_texts: Vec<(String, String)>,
        frame_texts: Vec<(String, String)>,
        tail_text: String,
    }
}

tagged_struct! {
    RequestExtractSpec(RequestExtractSpecFields, RequestExtractSpecTagged) = "quail.baselines.nodes.RequestExtractSpec" {
        alias: String,
        output: String,
        tail_token_ids: TokenIds,
        tail_text: String,
        preamble_token_ids: TokenIds,
        preamble_text: String,
        max_answer_tokens: i64,
        question: String,
    }
}

tagged_struct! {
    RequestMapSpec(RequestMapSpecFields, RequestMapSpecTagged) = "quail.baselines.nodes.RequestMapSpec" {
        alias: String,
        output: String,
        tail_token_ids: TokenIds,
        tail_text: String,
        preamble_token_ids: TokenIds,
        preamble_text: String,
        max_answer_tokens: i64,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Node<A> {
    pub id: String,
    pub inputs: Vec<InputPort>,
    pub attributes: A,
}

macro_rules! physical_nodes {
    ($(
        $(#[$doc:meta])*
        $variant:ident($attributes:ident) = $type_name:literal {
            $($(#[$field_attr:meta])* $field:ident: $field_type:ty),* $(,)?
        }
    )*) => {
        $(
            $(#[$doc])*
            #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
            #[serde(deny_unknown_fields)]
            pub struct $attributes {
                $($(#[$field_attr])* pub $field: $field_type,)*
            }
        )*

        #[derive(Debug, Clone, PartialEq)]
        pub enum PhysicalNode {
            $($variant(Node<$attributes>),)*
            Extension(ExtensionNode),
        }

        #[derive(Serialize)]
        #[serde(tag = "type")]
        enum KnownRef<'a> {
            $(#[serde(rename = $type_name)] $variant(&'a Node<$attributes>),)*
        }

        #[derive(Deserialize)]
        #[serde(tag = "type")]
        enum Known {
            $(#[serde(rename = $type_name)] $variant(Node<$attributes>),)*
        }

        pub const NODE_TYPES: &[&str] = &[$($type_name,)*];

        impl Serialize for PhysicalNode {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                match self {
                    $(PhysicalNode::$variant(node) => KnownRef::$variant(node).serialize(serializer),)*
                    PhysicalNode::Extension(node) => node.serialize(serializer),
                }
            }
        }

        impl<'de> Deserialize<'de> for PhysicalNode {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                use serde::de::Error;
                let value = Value::deserialize(deserializer)?;
                let known = value
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|tag| NODE_TYPES.contains(&tag));
                if !known {
                    return serde_json::from_value(value)
                        .map(PhysicalNode::Extension)
                        .map_err(D::Error::custom);
                }
                Ok(match serde_json::from_value(value).map_err(D::Error::custom)? {
                    $(Known::$variant(node) => PhysicalNode::$variant(node),)*
                })
            }
        }

        impl PhysicalNode {
            pub fn id(&self) -> &str {
                match self {
                    $(PhysicalNode::$variant(node) => &node.id,)*
                    PhysicalNode::Extension(node) => &node.id,
                }
            }

            pub fn inputs(&self) -> &[InputPort] {
                match self {
                    $(PhysicalNode::$variant(node) => &node.inputs,)*
                    PhysicalNode::Extension(node) => &node.inputs,
                }
            }

            pub fn inputs_mut(&mut self) -> &mut Vec<InputPort> {
                match self {
                    $(PhysicalNode::$variant(node) => &mut node.inputs,)*
                    PhysicalNode::Extension(node) => &mut node.inputs,
                }
            }

            pub fn type_name(&self) -> &str {
                match self {
                    $(PhysicalNode::$variant(_) => $type_name,)*
                    PhysicalNode::Extension(node) => &node.type_name,
                }
            }
        }
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Location {
    Coordinator,
    GpuExecutor,
}

fn coordinator() -> Location {
    Location::Coordinator
}

fn one() -> i64 {
    1
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtensionNode {
    #[serde(rename = "type")]
    pub type_name: String,
    pub id: String,
    pub inputs: Vec<InputPort>,
    pub attributes: Map<String, Value>,
    pub outputs: Vec<OutputPort>,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default = "coordinator")]
    pub location: Location,
}

physical_nodes! {
    Scan(ScanAttributes) = "quail.scan" {
        alias: String,
        input_id: String,
        num_documents: i64,
        total_tokens: i64,
        predicates: Vec<ValueExpression>,
        expected_rows: Option<f64>,
    }
    AiFilter(AiFilterAttributes) = "quail.ai_filter" {
        alias: String,
        arena_writes: bool,
        keep_kv: bool,
        written_position: i64,
        question_tokens: i64,
        preamble_tokens: i64,
        selectivity: Option<f64>,
        expected_rows: f64,
        question_token_ids: TokenIds,
        document_head: TokenIds,
        share_prefixes: bool,
        attention: String,
        stop_key: Vec<String>,
        pass_group: i64,
        state_tail_tokens: i64,
        question_header_token_ids: TokenIds,
        document_ends: Value,
        #[serde(default = "one")]
        num_key_survivors: i64,
        #[serde(default)]
        precondition: Option<ValueExpression>,
        #[serde(default)]
        alternative: Option<ValueExpression>,
        #[serde(default)]
        answer: Option<String>,
        #[serde(default)]
        negated: bool,
        #[serde(default)]
        disjunction: Option<String>,
        #[serde(default)]
        short_circuit: bool,
        #[serde(default)]
        closes_disjunction: bool,
    }
    AiScore(AiScoreAttributes) = "quail.ai_score" {
        backend_name: String,
        model: String,
        spec: Option<ScoreSpec>,
        keep_kv: bool,
        pass_group: i64,
        document_ends: Value,
        #[serde(default)]
        precondition: Option<ValueExpression>,
    }
    Filter(FilterAttributes) = "quail.filter" {
        predicate: Option<ValueExpression>,
        aliases: Vec<String>,
        selectivity: Option<f64>,
        written_position: i64,
    }
    AiClassify(AiClassifyAttributes) = "quail.ai_classify" {
        backend_name: String,
        model: String,
        spec: Option<ClassifySpec>,
        keep_kv: bool,
        pass_group: i64,
        document_ends: Value,
        #[serde(default)]
        precondition: Option<ValueExpression>,
    }
    AiExtract(AiExtractAttributes) = "quail.ai_extract" {
        backend_name: String,
        model: String,
        spec: Option<ExtractSpec>,
        keep_kv: bool,
        pass_group: i64,
        document_ends: Value,
        attention: String,
        #[serde(default)]
        precondition: Option<ValueExpression>,
        #[serde(default)]
        stop_tests: Vec<ValueExpression>,
        #[serde(default)]
        stop_when_true: bool,
    }
    AiMap(AiMapAttributes) = "quail.ai_map" {
        backend_name: String,
        model: String,
        spec: Option<MapSpec>,
        keep_kv: bool,
        pass_group: i64,
        document_ends: Value,
        attention: String,
        #[serde(default)]
        precondition: Option<ValueExpression>,
        #[serde(default)]
        stop_tests: Vec<ValueExpression>,
        #[serde(default)]
        stop_when_true: bool,
    }
    AiSaeFeatures(AiSaeFeaturesAttributes) = "quail.ai_sae_features" {
        backend_name: String,
        model: String,
        spec: Option<SaeFeaturesSpec>,
        keep_kv: bool,
        pass_group: i64,
        document_ends: Value,
        #[serde(default)]
        precondition: Option<ValueExpression>,
    }
    Barrier(BarrierAttributes) = "quail.barrier" {
        next_anchor: String,
        aliases: Vec<String>,
    }
    HashJoin(HashJoinAttributes) = "quail.hash_join" {
        left: String,
        right: String,
        on: Vec<(ValueExpression, ValueExpression)>,
        #[serde(default)]
        filter: Option<ValueExpression>,
        written_position: i64,
        pair_fraction: f64,
    }
    AiJoin(AiJoinAttributes) = "quail.ai_join" {
        anchor: String,
        anchor_resident: String,
        keep_kv: bool,
        written_position: i64,
        exec_index: i64,
        partners: Vec<String>,
        semantics: String,
        selectivity: Option<f64>,
        expected_rows: f64,
        anchor_documents: f64,
        anchor_frame_tokens: i64,
        pair_tail_tokens: i64,
        tuple_tokens: f64,
        pairs_from: String,
        frame_token_ids: TokenIds,
        label_token_ids: Vec<(String, TokenIds)>,
        tail_token_ids: TokenIds,
        document_head: TokenIds,
        attention: String,
        share_prefixes: bool,
        separator_tokens: i64,
        question_header_token_ids: TokenIds,
        document_ends: Value,
    }
    Limit(LimitAttributes) = "quail.limit" {
        count: i64,
    }
    RequestExecution(RequestExecutionAttributes) = "quail.request_execution" {
        backend_name: String,
        aliases: Vec<String>,
        preamble_token_ids: TokenIds,
        preamble_text: String,
        filters: Vec<RequestFilterSpec>,
        joins: Vec<RequestJoinSpec>,
        classifies: Vec<RequestClassifySpec>,
        extracts: Vec<RequestExtractSpec>,
        maps: Vec<RequestMapSpec>,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PhysicalGraph {
    pub nodes: Vec<PhysicalNode>,
    pub root: PortRef,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanEnvelope {
    pub backend: String,
    pub model: String,
    pub device: String,
    pub gpus: i64,
    pub settings: Map<String, Value>,
    pub graph: PhysicalGraph,
}

pub fn read_plan(text: &str) -> serde_json::Result<PlanEnvelope> {
    serde_json::from_str(text)
}

pub fn write_plan(plan: &PlanEnvelope) -> serde_json::Result<String> {
    serde_json::to_string(plan)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_schema_payloads_return_errors() {
        use crate::operators::Schema;
        for (ipc, message) in [
            ("not base64!", "invalid schema base64"),
            ("", "invalid IPC schema"),
            ("AAAAAA==", "invalid IPC schema"),
        ] {
            let schema = Schema { ipc: ipc.into() };
            assert!(schema.names().unwrap_err().message().starts_with(message));
        }
    }

    fn column(name: &str) -> ValueExpression {
        let tag = "quail.common.expressions.ColumnRef";
        let text =
            format!(r#"{{"type":"{tag}","alias":"r","provider":"reviews","column":"{name}"}}"#);
        serde_json::from_str(&text).unwrap()
    }

    fn or_term(alternative: Option<&ValueExpression>) -> AskedRows {
        AskedRows::of_filter(None, alternative, None, Some(&"or".to_string()), true)
    }

    #[test]
    fn a_member_reads_resident_rows_only_under_a_precondition_an_earlier_member_asked() {
        let (long, short) = (column("long"), column("short"));
        let mut read = ReadRows::default();
        assert!(!read.read(&[1], &AskedRows::of_column(Some(&long)), false));
        assert!(read.read(&[1], &AskedRows::of_column(Some(&long)), false));
        assert!(!read.read(&[1], &AskedRows::of_column(Some(&short)), false));
        assert!(!read.read(&[1], &AskedRows::of_column(None), false));
        assert!(read.read(&[1], &AskedRows::of_column(Some(&column("new"))), false));
    }

    #[test]
    fn the_rows_a_preconditioned_filter_returns_are_resident_for_every_later_member() {
        let long = column("long");
        let answer = "answer".to_string();
        let returns = AskedRows::of_filter(Some(&long), None, None, None, false);
        let keeps = AskedRows::of_filter(Some(&long), None, Some(&answer), None, false);
        for (filter, resident) in [(returns, true), (keeps, false)] {
            let mut read = ReadRows::default();
            assert!(!read.read(&[1], &filter, false));
            assert_eq!(
                read.read(&[1], &AskedRows::of_column(None), false),
                resident
            );
        }
    }

    #[test]
    fn a_later_or_term_reads_resident_rows_and_a_closed_or_leaves_every_row_read() {
        let mut read = ReadRows::default();
        assert!(!read.read(&[1], &or_term(None), false));
        assert!(read.read(&[1], &or_term(None), true));
        assert!(read.read(&[1], &AskedRows::of_column(None), false));

        let long = column("long");
        let mut read = ReadRows::default();
        assert!(!read.read(&[1], &or_term(Some(&long)), false));
        assert!(read.read(&[1], &or_term(Some(&long)), true));
        assert!(!read.read(&[1], &AskedRows::of_column(None), false));
    }

    #[test]
    fn a_new_document_head_reads_fresh_rows_and_an_or_split_across_heads_stays_unread() {
        let mut read = ReadRows::default();
        assert!(!read.read(&[1], &or_term(None), false));
        assert!(!read.read(&[2], &or_term(None), true));
        assert!(!read.read(&[2], &AskedRows::of_column(None), false));
        assert!(read.read(&[2], &AskedRows::of_column(None), false));
    }

    #[test]
    fn a_tagged_struct_reads_and_writes_its_tag() {
        let text = r#"{"type":"quail.physical.base.PortRef","node_id":"scan:r","port":"rows:r"}"#;
        let port: PortRef = serde_json::from_str(text).unwrap();
        assert_eq!(port.node_id, "scan:r");
        assert_eq!(serde_json::to_string(&port).unwrap(), text);
    }

    #[test]
    fn a_struct_with_another_class_tag_is_refused() {
        let text = r#"{"type":"quail.physical.base.InputPort","node_id":"a","port":"b"}"#;
        assert!(serde_json::from_str::<PortRef>(text).is_err());
    }

    #[test]
    fn an_expression_saved_before_the_move_reads() {
        let text = r#"{"type":"quail.logical.expressions.ColumnRef","alias":"r","provider":"reviews","column":"id"}"#;
        let expression: ValueExpression = serde_json::from_str(text).unwrap();
        assert!(matches!(expression, ValueExpression::ColumnRef(_)));
    }

    #[test]
    fn a_plan_saved_before_preconditions_and_key_survivors_reads_with_their_defaults() {
        let filter = PhysicalNode::AiFilter(Node {
            id: "ai_filter:r".into(),
            inputs: Vec::new(),
            attributes: AiFilterAttributes {
                alias: "r".into(),
                arena_writes: false,
                keep_kv: false,
                written_position: 0,
                question_tokens: 4,
                preamble_tokens: 2,
                selectivity: None,
                expected_rows: 6.0,
                question_token_ids: Vec::new(),
                document_head: Vec::new(),
                share_prefixes: false,
                attention: String::new(),
                stop_key: Vec::new(),
                pass_group: -1,
                state_tail_tokens: 0,
                question_header_token_ids: Vec::new(),
                document_ends: serde_json::Value::Array(Vec::new()),
                num_key_survivors: 1,
                precondition: None,
                alternative: None,
                answer: None,
                negated: false,
                disjunction: None,
                short_circuit: false,
                closes_disjunction: false,
            },
        });
        let map = PhysicalNode::AiMap(Node {
            id: "ai-map:0".into(),
            inputs: Vec::new(),
            attributes: AiMapAttributes {
                backend_name: "quail".into(),
                model: String::new(),
                spec: None,
                keep_kv: false,
                pass_group: -1,
                document_ends: serde_json::Value::Array(Vec::new()),
                attention: String::new(),
                precondition: None,
                stop_tests: Vec::new(),
                stop_when_true: false,
            },
        });
        let added = [
            "num_key_survivors",
            "precondition",
            "alternative",
            "answer",
            "negated",
            "disjunction",
            "short_circuit",
            "closes_disjunction",
            "stop_tests",
            "stop_when_true",
        ];
        for node in [filter, map] {
            let mut saved = serde_json::to_value(&node).unwrap();
            let attributes = saved["attributes"].as_object_mut().unwrap();
            for name in added {
                attributes.remove(name);
            }
            let read: PhysicalNode = serde_json::from_value(saved).unwrap();
            assert_eq!(read, node);
        }
        let predicate = r#"{"type":"quail.common.expressions.FilterPredicate","expression":
            {"type":"quail.common.expressions.ModelCall","prompt":{"type":
            "quail.common.expressions.Prompt","template":"t","args":[],"preamble":"",
            "tail":"","frame":"","frame_text":"","kind":"boolean","layout":"",
            "tail_segments":[],"label_texts":[],"label_prefix":"","categories":[],
            "descriptions":[],"task_description":"","turn":["",""],"source":"",
            "letters":[]},"kind":"boolean","labels":null,"descriptions":null,
            "probabilities":false,"question":"","pooling":"","max_answer_tokens":0},
            "selectivity":null}"#;
        let predicate: FilterPredicate = serde_json::from_str(predicate).unwrap();
        assert_eq!(
            (
                predicate.precondition,
                predicate.alternative,
                predicate.answer
            ),
            (None, None, None)
        );
        assert_eq!(predicate.precondition_selectivity, None);
        let text = r#"{"type":"quail.common.expressions.Expression","encoded":"",
            "columns":[],"text":"TRUE"}"#;
        let ValueExpression::Value(expression) = serde_json::from_str(text).unwrap() else {
            panic!("an expression");
        };
        assert!(expression.types.is_empty());
    }

    #[test]
    fn an_expression_names_its_columns_in_its_text() {
        let column = |alias: &str, name: &str| ColumnRef {
            alias: alias.into(),
            provider: String::new(),
            column: name.into(),
        };
        let expression = Expression {
            encoded: String::new(),
            columns: vec![column("r", "stars"), column("", "label")],
            types: vec!["Int64".into(), "Utf8".into()],
            text: "{0} > 3 AND {1} = '{{x}}'".into(),
        };
        assert_eq!(expression.text_with(true), "r.stars > 3 AND label = '{x}'");
        assert_eq!(expression.text_with(false), "stars > 3 AND label = '{x}'");
    }
}
