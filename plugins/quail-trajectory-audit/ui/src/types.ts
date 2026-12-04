export interface TimeseriesRow {
  run_id: string;
  checkpoint_step: number;
  num_trajectories: number;
  mean_reward: number;
  pass_at_1: number;
  mean_format_reward: number;
  mean_tokens: number;
  p50_tokens: number;
  p90_tokens: number;
  p95_tokens: number;
  p99_tokens: number;
  max_tokens: number;
  mean_steps: number;
  mean_think_ratio: number;
  mean_entropy: number | null;
  mean_kl: number | null;
  error_rate: number;
  loop_rate: number;
}

export interface PlateauRow {
  run_id: string;
  checkpoint_step: number;
  mean_reward: number;
  mean_tokens: number;
  delta_reward: number | null;
  pct_token_growth: number | null;
  loop_rate: number;
  alert_status: "plateau_bloat" | "reward_drop" | "normal";
}

export interface GrpoRow {
  run_id: string;
  checkpoint_step: number;
  num_groups: number;
  mean_group_std: number;
  zero_advantage_groups: number;
  zero_advantage_rate: number;
  all_zero_rate: number;
  all_one_rate: number;
  zero_adv_with_loop_rate: number;
  effective_pg_fraction: number;
}

export interface ScatterColumns {
  trajectory_id: string[];
  task_id?: string[];
  repo?: string[];
  checkpoint_step: number[];
  reward: number[];
  total_tokens: number[];
  num_search_calls: number[];
  has_tool_loop: boolean[];
  max_line_rep_ratio: number[];
  error_type: (string | null)[];
  mean_entropy: (number | null)[];
}

export interface FindingItem {
  query_id: string;
  trajectory_id: string;
  task_id?: string;
  repo?: string;
  reward?: number;
  checkpoint_step: number;
  step_number: number;
  label: string;
  span_start: number;
  span_end: number;
  span_text: string;
}

export interface ToolCallItem {
  tool_call_id: string;
  tool_name: string;
  command: string;
  target_path: string;
  command_signature: string;
  stage_hint: string;
  exit_code?: number;
  is_error?: boolean;
  output?: string;
  output_chars?: number;
}

export interface StepItem {
  step_id: string;
  step_number: number;
  role: string;
  thinking: string;
  content: string;
  tokens: number;
  think_tokens: number;
  mean_entropy: number | null;
  line_rep_ratio: number;
  stage_hint: string;
  tool_calls: ToolCallItem[];
}

export interface TrajectoryRecord {
  trajectory_id: string;
  run_id: string;
  checkpoint_step: number;
  task_id: string;
  repo?: string;
  reward: number;
  stop_reason: string;
  exit_status_raw?: string;
  error_type: string | null;
  pred_passes_gen_tests?: number | null;
  worker_host: string;
  total_tokens: number;
  think_ratio: number;
  num_steps: number;
  mean_entropy: number | null;
  has_tool_loop: boolean;
  top_repeated_sig?: string;
  top_repeated_count?: number;
  max_line_rep_ratio: number;
  problem_statement?: string;
  model_patch?: string;
  fetch_ms?: number;
  steps: StepItem[];
}

export interface QueryCostItem {
  query_id: string;
  tier: number;
  backend: string;
  num_rows: number;
  wall_s: number;
  datafusion_s: number;
  from_aggregate_cache: boolean;
  ai_cache_hits: number;
  ai_cache_misses: number;
  ai_cache_hit_rate: number;
  fresh_tokens: number;
  cached_tokens: number;
  regret_tokens: number;
  usd_per_query: number;
}

export interface CalibrationSummary {
  num_labeled: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  tpr: number;
  tnr: number;
  precision: number;
  f1: number;
  cohen_kappa: number;
  ece?: number;
  labels: Array<{
    item_id: string;
    query_id: string;
    trajectory_id: string;
    human_label: string;
    notes: string;
    labeled_at: string;
  }>;
}

export interface RolloutIndexRow {
  trajectory_id: string;
  task_id: string;
  repo: string;
  reward: number;
  stop_reason: string;
  error_type: string | null;
  pred_passes_gen_tests: number | null;
  num_steps: number;
  total_tokens: number;
  num_search_calls: number;
  has_tool_loop: boolean;
  top_repeated_sig: string;
  top_repeated_count: number;
  has_patch: boolean;
  patch_lines: number;
  finding_label: string;
  finding_query_id: string;
  finding_step: number | null;
  finding_quote: string;
  sibling_trajectory_id: string | null;
  sibling_reward: number | null;
}

export interface SqlPreset {
  id: string;
  label: string;
  description: string;
  sql: string;
}

export interface DashboardBundle {
  schema_version: string;
  snapshot_id: string;
  kv_backend: string;
  meta: {
    run_id: string;
    dataset_source?: string;
    num_trajectories: number;
    num_steps: number;
    checkpoints: number[];
    ckpt_a: number;
    ckpt_b: number;
  };
  rollouts?: RolloutIndexRow[];
  sql_presets?: SqlPreset[];
  monitoring: {
    timeseries: TimeseriesRow[];
    errors: Array<Record<string, unknown>>;
    plateaus: PlateauRow[];
    grpo: GrpoRow[];
  };
  triage: {
    errors: Array<Record<string, unknown>>;
    long_outliers: Array<Record<string, unknown>>;
    inefficient_winners: Array<Record<string, unknown>>;
    flips: Array<Record<string, unknown>>;
    plateau_slice: Array<Record<string, unknown>>;
    scatter_points: ScatterColumns;
  };
  stages: {
    budget: Array<Record<string, unknown>>;
    planning: Array<Record<string, unknown>>;
    execution: Array<Record<string, unknown>>;
    verification: Array<Record<string, unknown>>;
  };
  loops: {
    tool_loops: Array<Record<string, unknown>>;
    trends: Array<Record<string, unknown>>;
    token_loops: Array<Record<string, unknown>>;
  };
  root_cause: {
    infra_bursts: Array<Record<string, unknown>>;
    matrix: Array<{
      behavior: string;
      bucket: string;
      count: number;
      sample_quote: string;
      sample_trajectory_id: string;
    }>;
    verifier_shortcuts: Array<Record<string, unknown>>;
    findings: FindingItem[];
  };
  checkpoint_diff: {
    scoreboard: Array<Record<string, unknown>>;
    pairs: Array<Record<string, unknown>>;
  };
  discovery: {
    clusters: Array<{
      label: string;
      count: number;
      trajectory_ids: string[];
    }>;
  };
  calibration: CalibrationSummary;
  query_costs: QueryCostItem[];
  layout: {
    title?: string;
    tabs?: string[];
  };
}
