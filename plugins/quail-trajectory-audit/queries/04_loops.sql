-- @query L1 | tier=1 | family=loops | title=Token-level loops paired with entropy
SELECT
    w.trajectory_id,
    w.checkpoint_step,
    w.step_number,
    w.line_rep_ratio,
    w.mean_entropy,
    w.window_sha256,
    AI.IF(
        PROMPT(
            'Judge whether this text is stuck in a degenerative token or reasoning repetition loop rather than legitimate structured code or tables. {0}',
            w.window_text
        ),
        {'selectivity': 0.05}
    ) AS is_token_loop
FROM step_windows w
WHERE w.checkpoint_step BETWEEN {min_step} AND {max_step}
  AND w.line_rep_ratio >= 0.35
LIMIT {limit};

-- @query L2 | tier=0 | family=loops | title=Exact, fuzzy, and cyclic tool-level loops
WITH lagged AS (
    SELECT
        tc.trajectory_id,
        tc.run_id,
        tc.checkpoint_step,
        tc.step_number,
        tc.tool_name,
        tc.command_signature,
        tc.command_signature_hash,
        LAG(tc.command_signature_hash, 1) OVER (PARTITION BY tc.trajectory_id ORDER BY tc.step_number) AS prev_1,
        LAG(tc.command_signature_hash, 2) OVER (PARTITION BY tc.trajectory_id ORDER BY tc.step_number) AS prev_2,
        LAG(tc.command_signature_hash, 3) OVER (PARTITION BY tc.trajectory_id ORDER BY tc.step_number) AS prev_3
    FROM tool_calls tc
    WHERE tc.checkpoint_step BETWEEN {min_step} AND {max_step}
)
SELECT
    l.run_id,
    l.checkpoint_step,
    l.trajectory_id,
    l.command_signature,
    COUNT(*) AS repeat_hits,
    MIN(l.step_number) AS loop_start_step,
    MAX(l.step_number) AS loop_end_step,
    CASE
        WHEN SUM(CASE WHEN l.command_signature_hash = l.prev_1 AND l.command_signature_hash = l.prev_2 THEN 1 ELSE 0 END) > 0
            THEN 'consecutive_tool_loop'
        ELSE 'cyclic_tool_loop'
    END AS loop_kind
FROM lagged l
WHERE (l.command_signature_hash = l.prev_1 AND l.command_signature_hash = l.prev_2)
   OR (l.command_signature_hash = l.prev_2 AND l.prev_1 = l.prev_3)
GROUP BY l.run_id, l.checkpoint_step, l.trajectory_id, l.command_signature
ORDER BY repeat_hits DESC, l.checkpoint_step
LIMIT {limit};

-- @query L3 | tier=1 | family=loops | title=Semantic zero-information-gain tool loops
SELECT
    w.trajectory_id,
    w.checkpoint_step,
    w.step_number,
    w.window_sha256,
    AI.IF(
        PROMPT(
            'Judge whether the agent is going in circles with zero new information gain across recent tool calls. {0}',
            w.window_text
        ),
        {'selectivity': 0.10}
    ) AS is_semantic_loop
FROM step_windows w
JOIN trajectories t ON w.trajectory_id = t.trajectory_id
WHERE w.checkpoint_step BETWEEN {min_step} AND {max_step}
  AND t.num_steps >= 10
  AND t.has_tool_loop = FALSE
LIMIT {limit};

-- @query L4 | tier=0 | family=loops | title=Loop incidence, wasted tokens, and timeout correlation
SELECT
    t.run_id,
    t.checkpoint_step,
    COUNT(*) AS num_trajectories,
    SUM(CASE WHEN t.has_tool_loop THEN 1 ELSE 0 END) AS num_tool_loops,
    SUM(CASE WHEN t.max_line_rep_ratio >= 0.45 THEN 1 ELSE 0 END) AS num_token_loops,
    AVG(CASE WHEN t.has_tool_loop THEN 1.0 ELSE 0.0 END) AS tool_loop_rate,
    AVG(CASE WHEN t.max_line_rep_ratio >= 0.45 THEN 1.0 ELSE 0.0 END) AS token_loop_rate,
    SUM(CASE WHEN t.has_tool_loop OR t.max_line_rep_ratio >= 0.45 THEN t.total_tokens ELSE 0 END) AS loop_tokens,
    CAST(SUM(CASE WHEN t.has_tool_loop OR t.max_line_rep_ratio >= 0.45 THEN t.total_tokens ELSE 0 END) AS DOUBLE)
        / NULLIF(CAST(SUM(t.total_tokens) AS DOUBLE), 0.0) AS loop_token_share,
    AVG(CASE WHEN t.error_type IS NOT NULL AND (t.has_tool_loop OR t.max_line_rep_ratio >= 0.45) THEN 1.0 ELSE 0.0 END) AS loop_error_overlap_rate
FROM trajectories t
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
GROUP BY t.run_id, t.checkpoint_step
ORDER BY t.run_id, t.checkpoint_step;
