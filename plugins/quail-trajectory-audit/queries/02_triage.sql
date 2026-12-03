-- @query T1 | tier=0 | family=triage | title=Error trajectory queue
SELECT
    t.trajectory_id,
    t.run_id,
    t.checkpoint_step,
    t.task_id,
    t.reward,
    t.error_type,
    t.stop_reason,
    t.worker_host,
    t.total_tokens,
    t.num_steps,
    t.wall_seconds,
    t.has_tool_loop
FROM trajectories t
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
  AND t.error_type IS NOT NULL
ORDER BY t.total_tokens DESC, t.num_steps DESC
LIMIT {limit};

-- @query T2 | tier=0 | family=triage | title=Abnormally long trajectories above checkpoint p95
WITH stats AS (
    SELECT
        t.run_id,
        t.checkpoint_step,
        AVG(CAST(t.total_tokens AS DOUBLE)) AS mean_tokens,
        NULLIF(STDDEV_POP(CAST(t.total_tokens AS DOUBLE)), 0.0) AS std_tokens,
        APPROX_PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.total_tokens) AS p95_tokens
    FROM trajectories t
    WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
    GROUP BY t.run_id, t.checkpoint_step
)
SELECT
    t.trajectory_id,
    t.run_id,
    t.checkpoint_step,
    t.task_id,
    t.reward,
    t.total_tokens,
    t.num_steps,
    t.num_search_calls,
    t.has_tool_loop,
    t.max_line_rep_ratio,
    (CAST(t.total_tokens AS DOUBLE) - s.mean_tokens) / COALESCE(s.std_tokens, 1.0) AS token_z_score
FROM trajectories t
JOIN stats s
  ON t.run_id = s.run_id AND t.checkpoint_step = s.checkpoint_step
WHERE t.total_tokens >= s.p95_tokens
  AND t.total_tokens > s.mean_tokens
ORDER BY token_z_score DESC
LIMIT {limit};

-- @query T3 | tier=0 | family=triage | title=Inefficient winners (excess search calls over task median)
WITH winner_medians AS (
    SELECT
        t.task_id,
        APPROX_PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.num_search_calls) AS median_win_searches,
        APPROX_PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.total_tokens) AS median_win_tokens,
        COUNT(*) AS num_winners
    FROM trajectories t
    WHERE t.reward >= 0.5
    GROUP BY t.task_id
)
SELECT
    t.trajectory_id,
    t.run_id,
    t.checkpoint_step,
    t.task_id,
    t.reward,
    t.num_search_calls,
    w.median_win_searches,
    CAST(t.num_search_calls AS DOUBLE) / NULLIF(w.median_win_searches, 0.0) AS search_overhead_ratio,
    t.total_tokens,
    t.total_tokens - CAST(w.median_win_tokens AS BIGINT) AS wasted_tokens_est,
    t.has_tool_loop
FROM trajectories t
JOIN winner_medians w ON t.task_id = w.task_id
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
  AND t.reward >= 0.5
  AND w.num_winners >= 2
  AND t.num_search_calls >= 2 * GREATEST(w.median_win_searches, 1)
ORDER BY search_overhead_ratio DESC, t.total_tokens DESC
LIMIT {limit};

-- @query T4 | tier=0 | family=triage | title=Checkpoint transition pairs (0->1 gains and 1->0 regressions)
SELECT
    p.run_id,
    p.task_id,
    p.ckpt_a,
    p.ckpt_b,
    p.traj_a,
    p.traj_b,
    p.reward_a,
    p.reward_b,
    p.transition,
    p.delta_tokens,
    p.delta_searches,
    p.delta_edits
FROM checkpoint_pairs p
WHERE p.ckpt_a = {ckpt_a}
  AND p.ckpt_b = {ckpt_b}
  AND p.transition IN ('0->1', '1->0')
ORDER BY p.transition, ABS(p.delta_tokens) DESC
LIMIT {limit};

-- @query T5 | tier=0 | family=triage | title=Stratified plateau slice sampler
SELECT
    t.trajectory_id,
    t.run_id,
    t.checkpoint_step,
    t.task_id,
    t.reward,
    t.total_tokens,
    t.num_steps,
    t.stop_reason,
    t.has_tool_loop,
    t.max_line_rep_ratio
FROM trajectories t
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
ORDER BY t.checkpoint_step, t.trajectory_id
LIMIT {limit};
