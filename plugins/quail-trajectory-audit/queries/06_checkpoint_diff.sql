-- @query C1 | tier=0 | family=checkpoint_diff | title=Controlled before/after intervention scoreboard on matched tasks
WITH matched AS (
    SELECT
        p.run_id,
        p.task_id,
        p.ckpt_a,
        p.ckpt_b,
        p.reward_a,
        p.reward_b,
        p.transition,
        p.delta_tokens,
        p.delta_searches,
        p.delta_edits,
        ta.num_steps AS steps_a,
        tb.num_steps AS steps_b,
        ta.error_type AS error_a,
        tb.error_type AS error_b,
        ta.has_tool_loop AS loop_a,
        tb.has_tool_loop AS loop_b
    FROM checkpoint_pairs p
    JOIN trajectories ta ON p.traj_a = ta.trajectory_id
    JOIN trajectories tb ON p.traj_b = tb.trajectory_id
    WHERE p.ckpt_a = {ckpt_a}
      AND p.ckpt_b = {ckpt_b}
)
SELECT
    m.run_id,
    m.ckpt_a,
    m.ckpt_b,
    COUNT(*) AS matched_tasks,
    AVG(m.reward_a) AS reward_before,
    AVG(m.reward_b) AS reward_after,
    AVG(m.reward_b - m.reward_a) AS delta_reward,
    AVG(CASE WHEN m.transition = '0->1' THEN 1.0 ELSE 0.0 END) AS gain_0_to_1_rate,
    AVG(CASE WHEN m.transition = '1->0' THEN 1.0 ELSE 0.0 END) AS regression_1_to_0_rate,
    AVG(CAST(m.delta_tokens AS DOUBLE)) AS mean_delta_tokens,
    AVG(CAST(m.delta_searches AS DOUBLE)) AS mean_delta_searches,
    AVG(CASE WHEN m.error_a IS NOT NULL THEN 1.0 ELSE 0.0 END) AS error_rate_before,
    AVG(CASE WHEN m.error_b IS NOT NULL THEN 1.0 ELSE 0.0 END) AS error_rate_after,
    AVG(CASE WHEN m.loop_a THEN 1.0 ELSE 0.0 END) AS loop_rate_before,
    AVG(CASE WHEN m.loop_b THEN 1.0 ELSE 0.0 END) AS loop_rate_after,
    AVG(CASE WHEN m.reward_b < 0.5 AND m.steps_b <= 3 AND m.steps_a > 5 THEN 1.0 ELSE 0.0 END) AS early_stop_guardrail_rate
FROM matched m
GROUP BY m.run_id, m.ckpt_a, m.ckpt_b;

-- @query C2 | tier=2 | family=checkpoint_diff | title=Behavioral diff explanation on 0->1 and 1->0 pairs
SELECT
    p.run_id,
    p.task_id,
    p.ckpt_a,
    p.ckpt_b,
    p.traj_a,
    p.traj_b,
    p.transition,
    AI.MAP(
        p.pair_summary,
        'Explain in one concise sentence what changed between the two checkpoints in localization, edits, or verification.',
        80
    ) AS behavioral_diff
FROM checkpoint_pairs p
WHERE p.ckpt_a = {ckpt_a}
  AND p.ckpt_b = {ckpt_b}
  AND p.transition IN ('0->1', '1->0')
LIMIT {limit};
