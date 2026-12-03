-- @query M1 | tier=0 | family=monitoring | title=Training health timeseries
SELECT
    t.run_id,
    t.checkpoint_step,
    COUNT(*) AS num_trajectories,
    AVG(t.reward) AS mean_reward,
    AVG(CASE WHEN t.reward >= 0.5 THEN 1.0 ELSE 0.0 END) AS pass_at_1,
    AVG(t.format_reward) AS mean_format_reward,
    AVG(CAST(t.total_tokens AS DOUBLE)) AS mean_tokens,
    APPROX_PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY t.total_tokens) AS p50_tokens,
    APPROX_PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY t.total_tokens) AS p90_tokens,
    APPROX_PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY t.total_tokens) AS p95_tokens,
    APPROX_PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY t.total_tokens) AS p99_tokens,
    MAX(t.total_tokens) AS max_tokens,
    AVG(CAST(t.num_steps AS DOUBLE)) AS mean_steps,
    AVG(t.think_ratio) AS mean_think_ratio,
    AVG(t.mean_entropy) AS mean_entropy,
    AVG(t.kl_divergence) AS mean_kl,
    AVG(CASE WHEN t.error_type IS NOT NULL THEN 1.0 ELSE 0.0 END) AS error_rate,
    AVG(CASE WHEN t.has_tool_loop OR t.max_line_rep_ratio >= 0.45 THEN 1.0 ELSE 0.0 END) AS loop_rate
FROM trajectories t
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
GROUP BY t.run_id, t.checkpoint_step
ORDER BY t.run_id, t.checkpoint_step;

-- @query M2 | tier=0 | family=monitoring | title=Error and stop-reason breakdown over time
SELECT
    t.run_id,
    t.checkpoint_step,
    COALESCE(t.error_type, t.stop_reason, 'submitted') AS stop_category,
    COUNT(*) AS num_trajectories,
    AVG(CAST(t.total_tokens AS DOUBLE)) AS mean_tokens,
    AVG(t.wall_seconds) AS mean_wall_seconds
FROM trajectories t
WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
GROUP BY t.run_id, t.checkpoint_step, COALESCE(t.error_type, t.stop_reason, 'submitted')
ORDER BY t.run_id, t.checkpoint_step, num_trajectories DESC;

-- @query M3 | tier=0 | family=monitoring | title=Plateau and token-bloat detector
WITH per_step AS (
    SELECT
        t.run_id,
        t.checkpoint_step,
        COUNT(*) AS num_trajectories,
        AVG(t.reward) AS mean_reward,
        AVG(CAST(t.total_tokens AS DOUBLE)) AS mean_tokens,
        AVG(CASE WHEN t.has_tool_loop OR t.max_line_rep_ratio >= 0.45 THEN 1.0 ELSE 0.0 END) AS loop_rate
    FROM trajectories t
    WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
    GROUP BY t.run_id, t.checkpoint_step
),
deltas AS (
    SELECT
        p.*,
        p.mean_reward - LAG(p.mean_reward) OVER (PARTITION BY p.run_id ORDER BY p.checkpoint_step) AS delta_reward,
        (p.mean_tokens - LAG(p.mean_tokens) OVER (PARTITION BY p.run_id ORDER BY p.checkpoint_step))
            / NULLIF(LAG(p.mean_tokens) OVER (PARTITION BY p.run_id ORDER BY p.checkpoint_step), 0.0) AS pct_token_growth
    FROM per_step p
)
SELECT
    d.run_id,
    d.checkpoint_step,
    d.num_trajectories,
    d.mean_reward,
    d.mean_tokens,
    d.delta_reward,
    d.pct_token_growth,
    d.loop_rate,
    CASE
        WHEN d.delta_reward IS NOT NULL AND d.delta_reward <= 0.01 AND d.pct_token_growth >= 0.15 THEN 'plateau_bloat'
        WHEN d.delta_reward IS NOT NULL AND d.delta_reward <= -0.05 THEN 'reward_drop'
        ELSE 'normal'
    END AS alert_status
FROM deltas d
ORDER BY d.run_id, d.checkpoint_step;

-- @query M4 | tier=0 | family=monitoring | title=GRPO within-group advantage and zero-signal health
WITH groups AS (
    SELECT
        t.run_id,
        t.checkpoint_step,
        t.group_id,
        COUNT(*) AS group_size,
        AVG(t.reward) AS group_mean_reward,
        COALESCE(STDDEV_POP(t.reward), 0.0) AS group_reward_std,
        MAX(CASE WHEN t.has_tool_loop OR t.max_line_rep_ratio >= 0.45 THEN 1 ELSE 0 END) AS group_has_loop,
        SUM(t.total_tokens) AS group_tokens
    FROM trajectories t
    WHERE t.checkpoint_step BETWEEN {min_step} AND {max_step}
    GROUP BY t.run_id, t.checkpoint_step, t.group_id
)
SELECT
    g.run_id,
    g.checkpoint_step,
    COUNT(*) AS num_groups,
    AVG(g.group_reward_std) AS mean_group_std,
    SUM(CASE WHEN g.group_reward_std = 0.0 THEN 1 ELSE 0 END) AS zero_advantage_groups,
    AVG(CASE WHEN g.group_reward_std = 0.0 THEN 1.0 ELSE 0.0 END) AS zero_advantage_rate,
    AVG(CASE WHEN g.group_reward_std = 0.0 AND g.group_mean_reward < 0.5 THEN 1.0 ELSE 0.0 END) AS all_zero_rate,
    AVG(CASE WHEN g.group_reward_std = 0.0 AND g.group_mean_reward >= 0.5 THEN 1.0 ELSE 0.0 END) AS all_one_rate,
    AVG(CASE WHEN g.group_reward_std = 0.0 AND g.group_has_loop = 1 THEN 1.0 ELSE 0.0 END) AS zero_adv_with_loop_rate,
    1.0 - AVG(CASE WHEN g.group_reward_std = 0.0 THEN 1.0 ELSE 0.0 END) AS effective_pg_fraction
FROM groups g
GROUP BY g.run_id, g.checkpoint_step
ORDER BY g.run_id, g.checkpoint_step;
