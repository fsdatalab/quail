use crate::budgets::{
    POOL_FRACTION, arena_bytes, chunk_budget, chunk_memory_bytes, graph_memory_bytes,
    minimum_weight_gpus, sliding_kv_fits, transient_sliding_pages,
};
use crate::physical::{Asked, Prompt, ValueExpression};
use crate::specs::{DeviceSpec, ModelSpec};

use crate::context::PlanningContext;
use crate::error::{CompileError, Refusal};
use crate::expressions::asked_call;
use crate::expressions::{aliased_call, call_aliases, repr_str};
use crate::operators::Operators;
use crate::pricing::plan_statistics::plan_prompts;
use crate::pricing::scores::prompt_aliases;
use crate::pricing::search::label_calls;
use crate::prompts::lowering::score_token_parts;
use crate::prompts::prompt_layout;

fn refusal(reason: impl Into<String>, constraint: &str) -> Refusal {
    Refusal::new(reason, constraint, 1.0, 0.0, "queries")
}

pub fn is_score(asked: &Asked) -> bool {
    asked_call(asked).kind == "score"
}

pub fn has_score(found: &Operators) -> bool {
    found
        .filters
        .iter()
        .any(|(_, predicates)| predicates.iter().any(|p| is_score(&p.expression)))
        || found.joins.iter().any(|join| is_score(&join.predicate))
        || !found.scores.is_empty()
        || found
            .projections
            .iter()
            .any(|expression| aliased_call(expression, &["score"]).is_some())
}

pub fn score_projections(found: &Operators) -> Vec<(String, crate::physical::ModelCall)> {
    found
        .projection
        .columns
        .iter()
        .filter_map(|column| match column {
            crate::physical::Projected::Expression(expression @ ValueExpression::Alias(alias)) => {
                aliased_call(expression, &["score"]).map(|call| (alias.name.clone(), call.clone()))
            }
            _ => None,
        })
        .collect()
}

pub fn columns_above_joins(found: &Operators) -> Vec<(String, String)> {
    let mut above: Vec<(String, String)> = Vec::new();
    for column in found.columns().filter(|column| column.above_joins) {
        let aliases = call_aliases(&column.call);
        if aliases.len() != 1 {
            continue;
        }
        let entry = (aliases[0].clone(), column.call.kind.clone());
        if !above.contains(&entry) {
            above.push(entry);
        }
    }
    above
}

fn sae_features_refusal(found: &Operators, model: &ModelSpec, scored: bool) -> Option<Refusal> {
    let constraint = "unsupported_sae_features_query";
    let features = !found.sae_features.is_empty();
    let others = !found.filters.is_empty()
        || !found.joins.is_empty()
        || scored
        || !label_calls(found).is_empty()
        || !found.extracts.is_empty();
    if features && !model.has_sae() {
        return Some(refusal(
            format!(
                "AI.SAE_FEATURES needs a model loaded with an SAE; {} has none",
                repr_str(&model.name)
            ),
            constraint,
        ));
    }
    if features && others {
        return Some(refusal(
            "AI.SAE_FEATURES does not mix with other AI operators in one session: the model \
             stops at the SAE's layer, so its KV cannot serve a full-depth operator",
            constraint,
        ));
    }
    if !features && model.has_sae() {
        return Some(refusal(
            format!(
                "{} reads the residual stream for AI.SAE_FEATURES only; run other operators on \
                 a full-depth model",
                repr_str(&model.name)
            ),
            constraint,
        ));
    }
    None
}

fn score_refusal(found: &Operators, model: &ModelSpec) -> Option<Refusal> {
    let constraint = "unsupported_score_query";
    let projected = score_projections(found);
    let mut prompts: Vec<&Prompt> = Vec::new();
    for (_, predicates) in &found.filters {
        prompts.extend(
            predicates
                .iter()
                .map(|p| asked_call(&p.expression).prompt.as_ref()),
        );
    }
    prompts.extend(
        found
            .joins
            .iter()
            .map(|join| asked_call(&join.predicate).prompt.as_ref()),
    );
    prompts.extend(projected.iter().map(|(_, call)| call.prompt.as_ref()));
    if prompts
        .iter()
        .any(|prompt| prompt_aliases(prompt).len() > 2)
    {
        return Some(refusal(
            "AI.SCORE supports one document or one document pair",
            constraint,
        ));
    }
    let all_scores = found
        .filters
        .iter()
        .all(|(_, predicates)| predicates.iter().all(|p| is_score(&p.expression)))
        && found.joins.iter().all(|join| is_score(&join.predicate));
    let pairs = found.joins.iter().any(|join| is_score(&join.predicate))
        || projected
            .iter()
            .any(|(_, call)| call_aliases(call).len() == 2);
    let score_joins = found.joins.iter().any(|join| is_score(&join.predicate));
    if !all_scores && (score_joins || model.role == "reranker") {
        return Some(refusal(
            "AI.SCORE cannot be mixed with generative AI predicates",
            constraint,
        ));
    }
    if !pairs {
        return None;
    }
    if score_joins && found.joins.iter().any(|join| join.semantics != "full") {
        return Some(refusal("AI.SCORE supports full joins only", constraint));
    }
    if columns_above_joins(found)
        .iter()
        .any(|(_, kind)| kind == "label")
        && score_joins
    {
        return Some(refusal(
            "classification after a score join is unsupported",
            constraint,
        ));
    }
    let mut pairs: Vec<&Prompt> = Vec::new();
    for prompt in found
        .joins
        .iter()
        .filter(|join| is_score(&join.predicate))
        .map(|join| asked_call(&join.predicate).prompt.as_ref())
        .chain(
            projected
                .iter()
                .filter(|(_, call)| call_aliases(call).len() == 2)
                .map(|(_, call)| call.prompt.as_ref()),
        )
    {
        if !pairs.contains(&prompt) {
            pairs.push(prompt);
        }
    }
    if pairs.len() > 1 {
        return Some(refusal(
            "AI.SCORE currently supports one document pair expression",
            constraint,
        ));
    }
    if found.joins.iter().any(|join| {
        is_score(&join.predicate)
            && join.anchor.as_ref().is_some_and(|anchor| {
                *anchor != prompt_aliases(&asked_call(&join.predicate).prompt)[0]
            })
    }) {
        return Some(refusal(
            "AI.SCORE anchors on its first prompt document",
            constraint,
        ));
    }
    None
}

pub(crate) fn extraction_refusal_reason(
    model: &ModelSpec,
    function: &str,
) -> Result<Option<String>, CompileError> {
    if model.is_decider() && function == "AI.EXTRACT" {
        return Ok(None);
    }
    let named = repr_str(&model.name);
    Ok(Some(
        if model.role == "reranker" || model.role == "decision" || model.canvas_tokens != 0 {
            format!("{function} decodes the model's next tokens, which {named} does not give")
        } else if prompt_layout(&model.prompt_layout)?.read_end.is_some() {
            if function == "AI.EXTRACT" {
                return Ok(None);
            }
            format!("{function} writes text, and {named} answers only by scoring options")
        } else if model.arch == "gemma4" && function != "AI.MAP" {
            format!(
                "{function} copies the document's text by token, and the tokens of {named} do \
                 not keep the document's bytes"
            )
        } else {
            return Ok(None);
        },
    ))
}

fn extraction_refusal(model: &ModelSpec, function: &str) -> Result<Option<Refusal>, CompileError> {
    let constraint = format!(
        "unsupported_{}_query",
        function.trim_start_matches("AI.").to_lowercase()
    );
    Ok(extraction_refusal_reason(model, function)?.map(|reason| refusal(reason, &constraint)))
}

fn attention_device_refusal(model: &ModelSpec, device: &DeviceSpec) -> Option<Refusal> {
    let unsupported = match device.name.as_str() {
        "l40s" => ["diffusion_gemma", "gemma4", "qwen3_5"].contains(&model.arch.as_str()),
        "rtx-4090" => ["diffusion_gemma", "gemma4"].contains(&model.arch.as_str()),
        _ => false,
    };
    if !unsupported {
        return None;
    }
    Some(Refusal::new(
        format!(
            "{} does not run on {}: FlashAttention 4 does not run on this GPU",
            model.name, device.name
        ),
        "flash_attention_4_unsupported",
        4.0,
        2.0,
        "version",
    ))
}

fn bidirectional_refusal(
    found: &Operators,
    context: &PlanningContext,
) -> Result<Option<Refusal>, CompileError> {
    let (model, device) = (&context.model, &context.device);
    if !model.bidirectional() {
        return Ok(None);
    }
    let two_tables = !found.joins.is_empty()
        || plan_prompts(found)
            .iter()
            .any(|prompt| prompt_aliases(prompt).len() > 1)
        || found
            .columns()
            .any(|column| call_aliases(&column.call).len() > 1);
    if two_tables {
        return Ok(Some(Refusal::new(
            format!(
                "{} reads one document per prompt; joins and prompts over two tables are not \
                 supported",
                model.name
            ),
            "unsupported_bidirectional_query",
            1.0,
            2.0,
            "documents per prompt",
        )));
    }
    if !["h100-sxm", "b200"].contains(&device.name.as_str()) {
        return Ok(Some(Refusal::new(
            format!(
                "{} runs on h100-sxm and b200 only; its non-causal attention is not checked \
                 on {}",
                model.name, device.name
            ),
            "bidirectional_device_unchecked",
            1.0,
            0.0,
            "checked devices",
        )));
    }
    let close = prompt_layout(&model.prompt_layout)?.document_close;
    let close_tokens = if close.is_empty() {
        0
    } else {
        (context.tokenizer)(close)?.len() as i64
    };
    let mut longest_pass = 0;
    for prompt in plan_prompts(found) {
        let Some(alias) = prompt_aliases(&prompt).into_iter().next() else {
            continue;
        };
        let document = context
            .document_tokens
            .get(&alias)
            .and_then(|lengths| lengths.iter().copied().max())
            .unwrap_or(0);
        let fixed = if prompt.kind == "score" {
            score_token_parts(&prompt, &context.prompt_model(), context.tokenizer)?
                .iter()
                .map(|part| part.len() as i64)
                .sum()
        } else {
            let lowered = context.lowered(&prompt)?;
            (lowered.preamble_token_ids.len() + lowered.tail_token_ids.len()) as i64
        };
        longest_pass = longest_pass.max(document + close_tokens + fixed);
    }
    if model.is_decider() && !found.extracts.is_empty() {
        let prefix_tokens = (context.tokenizer)(&model.turn_prefix)?.len() as i64;
        for column in &found.extracts {
            let Some(alias) = call_aliases(&column.call).into_iter().next() else {
                continue;
            };
            let document = context
                .document_tokens
                .get(&alias)
                .and_then(|lengths| lengths.iter().copied().max())
                .unwrap_or(0);
            let question = crate::prompts::locate_question_prompt(&column.call.question);
            let question_tokens = (context.tokenizer)(&question)?.len() as i64 + 1;
            longest_pass =
                longest_pass.max(prefix_tokens + document + close_tokens + question_tokens);
        }
    }
    let chunk = chunk_budget(model, device);
    if longest_pass > chunk {
        return Ok(Some(Refusal::new(
            format!(
                "{} computes each document and its first question in one pass of {longest_pass} \
                 tokens, more than the {chunk}-token chunk",
                model.name
            ),
            "bidirectional_document_exceeds_chunk",
            longest_pass as f64,
            chunk as f64,
            "tokens",
        )));
    }
    Ok(None)
}

const CLAIRIC_EXTRACT_PROMPT: &str = "Extract the requested value from the supplied input, \
    following the field instructions and scope.";
const CLAIRIC_FIELD_TEMPLATE: &str = " Return exactly one JSON scalar matching the field schema: \
    quote and escape strings, write numbers without digit-group separators, and use null only \
    when the value is unavailable and null is allowed. Zero is a present number. Preserve \
    repeated source words and list entries. End immediately after the value.\nField: ";
const CLAIRIC_SCHEMA_TEMPLATE: &str = "\nSchema: {\"type\":[\"string\",\"null\"]}\nInstructions: ";

fn clairic_prompt_refusal(
    found: &Operators,
    context: &PlanningContext,
) -> Result<Option<Refusal>, CompileError> {
    let (model, device) = (&context.model, &context.device);
    if model.readout != "clairic" || found.extracts.is_empty() {
        return Ok(None);
    }
    let suffix_tokens = (context.tokenizer)(&model.turn_suffix)?.len() as i64;
    let limit = chunk_budget(model, device).min(65_273);
    let mut longest = 0_i64;
    for column in &found.extracts {
        let Some(alias) = call_aliases(&column.call).into_iter().next() else {
            continue;
        };
        let document = context
            .document_tokens
            .get(&alias)
            .and_then(|lengths| lengths.iter().copied().max())
            .unwrap_or(0);
        let field_name = column
            .name
            .split_once('.')
            .map_or(column.name.as_str(), |(_, field)| field);
        let header = format!(
            "{}{CLAIRIC_EXTRACT_PROMPT}{CLAIRIC_FIELD_TEMPLATE}{field_name}\
             {CLAIRIC_SCHEMA_TEMPLATE}{}\n\nDocument:\n",
            model.turn_prefix, column.call.question
        );
        let header_tokens = (context.tokenizer)(&header)?.len() as i64;
        longest = longest.max(header_tokens + document + suffix_tokens);
    }
    if longest > limit {
        return Ok(Some(Refusal::new(
            format!(
                "{} needs {longest} prompt tokens, more than its {limit}-token batch budget",
                model.name
            ),
            "clairic_document_exceeds_chunk",
            longest as f64,
            limit as f64,
            "tokens",
        )));
    }
    Ok(None)
}

pub fn validate_query(
    found: &Operators,
    context: &PlanningContext,
) -> Result<Option<Refusal>, CompileError> {
    let (model, device) = (&context.model, &context.device);
    if let Some(refused) = bidirectional_refusal(found, context)? {
        return Ok(Some(refused));
    }
    if let Some(refused) = clairic_prompt_refusal(found, context)? {
        return Ok(Some(refused));
    }
    let scored = has_score(found);
    if model.attention_mask == "set" && found.joins.iter().any(|join| is_score(&join.predicate)) {
        return Ok(Some(refusal(
            format!(
                "{} answers a join's partners as questions, but Quail does not score them yet, \
                 so AI.SCORE reads one table",
                repr_str(&model.name)
            ),
            "unsupported_set_attention_query",
        )));
    }
    if (!found.sae_features.is_empty() || model.has_sae())
        && let Some(refused) = sae_features_refusal(found, model, scored)
    {
        return Ok(Some(refused));
    }
    if scored && let Some(refused) = score_refusal(found, model) {
        return Ok(Some(refused));
    }
    let labels = label_calls(found);
    if model.role == "extractor"
        && (scored
            || !labels.is_empty()
            || !found.classifies.is_empty()
            || !found.maps.is_empty()
            || !found.filters.is_empty()
            || !found.joins.is_empty())
    {
        return Ok(Some(refusal(
            format!(
                "{} supports only AI.EXTRACT and AI.EXTRACT_SPAN",
                model.name
            ),
            "unsupported_extractor_query",
        )));
    }
    if !labels.is_empty() {
        let constraint = "unsupported_classify_query";
        if labels
            .iter()
            .any(|(call, _)| !matches!(call_aliases(call).len(), 1 | 2))
        {
            return Ok(Some(refusal(
                "AI.CLASSIFY reads one document, or one from each side of a join",
                constraint,
            )));
        }
        if model.canvas_tokens != 0 && !model.has_answer_canvas() {
            return Ok(Some(refusal(
                format!(
                    "{} names no answer canvas to read labels on",
                    repr_str(&model.name)
                ),
                constraint,
            )));
        }
    }
    for (function, present) in [
        ("AI.EXTRACT", !found.extracts.is_empty()),
        ("AI.MAP", !found.maps.is_empty()),
    ] {
        if present && let Some(refused) = extraction_refusal(model, function)? {
            return Ok(Some(refused));
        }
    }
    if let Some(refused) = attention_device_refusal(model, device) {
        return Ok(Some(refused));
    }
    let weight_gpus = minimum_weight_gpus(model, device);
    if weight_gpus > 1 {
        return Ok(Some(Refusal::new(
            format!(
                "the model needs {weight_gpus} GPUs of memory, but Quail loads one complete \
                 copy per GPU"
            ),
            "weights_need_more_cards",
            weight_gpus as f64,
            1.0,
            "cards",
        )));
    }
    let needed =
        chunk_memory_bytes(model, 1, device.page_tokens) + graph_memory_bytes(model) as f64;
    let available = device.mem_bytes * POOL_FRACTION;
    if needed > available {
        return Ok(Some(Refusal::new(
            format!(
                "{} does not fit {}: even a one-token chunk exceeds the memory available for \
                 weights, activations, and checkpoint reservations",
                model.name, device.name
            ),
            "execution_needs_more_memory",
            needed,
            available,
            "bytes",
        )));
    }
    if !sliding_kv_fits(model, device, None) {
        let chunk = chunk_budget(model, device);
        let free = arena_bytes(model, device, chunk, true);
        let floor = transient_sliding_pages(chunk, model.sliding_window, device.page_tokens);
        let needed = floor as f64 * model.kappa_sliding() * device.page_tokens as f64;
        return Ok(Some(Refusal::new(
            format!(
                "{} does not fit {}: a {chunk}-token chunk's sliding KV exceeds leftover GPU \
                 memory",
                model.name, device.name
            ),
            "sliding_kv_needs_more_memory",
            needed,
            free.max(0.0),
            "bytes",
        )));
    }
    Ok(None)
}
