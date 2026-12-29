use crate::cost::sol::unrounded_seconds;
use crate::cost::work::Quantity;
use crate::cost::work::packed;
use crate::specs::{DeviceSpec, ModelSpec};

pub fn pass_documents(rows: &[f64]) -> f64 {
    rows.iter().copied().fold(0.0, f64::max)
}

pub struct PassGroupInputs<'a> {
    pub question_tokens: &'a [i64],
    pub rows: &'a [f64],
    pub state_tokens: f64,
    pub longest_state: i64,
    pub model: &'a ModelSpec,
    pub device: &'a DeviceSpec,
    pub chunk_tokens: i64,
    pub set_size: usize,
    pub header: i64,
}

pub fn choose_pass_groups(inputs: &PassGroupInputs<'_>) -> Result<Vec<usize>, String> {
    let PassGroupInputs {
        question_tokens,
        rows,
        state_tokens,
        longest_state,
        model,
        device,
        chunk_tokens,
        set_size,
        header,
    } = *inputs;
    if question_tokens.len() != rows.len() {
        return Err("one row count is required per question".into());
    }
    if rows
        .iter()
        .chain([&state_tokens])
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err("rows and state_tokens must be finite and nonnegative".into());
    }
    if chunk_tokens <= 0 || set_size == 0 {
        return Err("chunk_tokens and set_size must be positive".into());
    }
    if longest_state < 0 || header < 0 || question_tokens.iter().any(|tokens| *tokens < 0) {
        return Err("question_tokens, longest_state and header must be nonnegative".into());
    }
    let m = question_tokens.len();
    let mut best = vec![f64::INFINITY; m + 1];
    best[0] = 0.0;
    let mut start = vec![0_usize; m + 1];
    let state = Quantity::Scalar(state_tokens);
    for b in 1..=m {
        for a in (1..=b).rev() {
            let tokens = i128::from(longest_state)
                + question_tokens[a - 1..b]
                    .iter()
                    .map(|tokens| i128::from(*tokens))
                    .sum::<i128>()
                + (b - a) as i128 * i128::from(header);
            if b - a + 1 > set_size || tokens > i128::from(chunk_tokens) {
                break;
            }
            let mut questions = vec![question_tokens[a - 1] as f64];
            questions.extend(
                question_tokens[a..b]
                    .iter()
                    .map(|tokens| (tokens + header) as f64),
            );
            let work =
                &packed(&state, &questions, model.sliding_window) * pass_documents(&rows[a - 1..b]);
            let cost = best[a - 1] + unrounded_seconds(&work, model, device, chunk_tokens);
            if !cost.is_finite() {
                return Err("pass-group cost must be finite".into());
            }
            if cost < best[b] {
                best[b] = cost;
                start[b] = a;
            }
        }
        if best[b] == f64::INFINITY {
            return Err(format!(
                "question {b} does not fit one {chunk_tokens}-token chunk with the longest document"
            ));
        }
    }
    let mut bounds = Vec::new();
    let mut b = m;
    while b != 0 {
        bounds.push((start[b], b));
        b = start[b] - 1;
    }
    let mut groups = vec![0_usize; m];
    for (index, (a, b)) in bounds.iter().rev().enumerate() {
        for group in groups.iter_mut().take(*b).skip(a - 1) {
            *group = index;
        }
    }
    Ok(groups)
}
