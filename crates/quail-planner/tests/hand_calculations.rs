use std::collections::BTreeMap;
use std::path::Path;

use quail_planner::cost::dense_decoder_cost::CostComponent;
use quail_planner::cost::dense_decoder_cost::{dense_decoder_components, dense_params};
use quail_planner::cost::sol::speed_of_light;
use quail_planner::cost::work::Quantity;
use quail_planner::cost::work::{Work, ask, scan, stream};
use quail_planner::specs::{DeviceSpec, ModelSpec, Precision, read_devices, read_models};

fn data() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../quail/specs/data"
    ))
}

fn models() -> BTreeMap<String, ModelSpec> {
    read_models(&data().join("models")).expect("model specs")
}

fn h100() -> DeviceSpec {
    read_devices(&data().join("devices")).expect("device specs")["h100-sxm"].clone()
}

fn b200() -> DeviceSpec {
    read_devices(&data().join("devices")).expect("device specs")["b200"].clone()
}

fn value(quantity: &Quantity) -> f64 {
    quantity.total()
}

fn q(value: f64) -> Quantity {
    Quantity::Scalar(value)
}

fn mask_pairs(prefix: i64, suffix: i64, window: i64) -> f64 {
    (prefix..prefix + suffix)
        .map(|query| {
            (0..=query)
                .filter(|key| window == 0 || query - key < window)
                .count()
        })
        .sum::<usize>() as f64
}

#[test]
fn work_counts_the_pairs_the_attention_mask_allows() {
    for (window, prefix, suffix) in [
        (0, 2, 4),
        (1, 9, 3),
        (4, 0, 3),
        (4, 2, 4),
        (4, 4, 1),
        (4, 9, 3),
    ] {
        let (p, s) = (prefix as f64, suffix as f64);
        let first = scan(&q(p), &q(s), window);
        let continuation = ask(&q(p), &q(s), window);
        assert_eq!(value(&first.pairs), mask_pairs(0, prefix + suffix, 0));
        assert_eq!(value(&continuation.pairs), mask_pairs(prefix, suffix, 0));
        let sliding = |pairs: f64| if window == 0 { 0.0 } else { pairs };
        assert_eq!(
            value(&first.sliding_pairs),
            sliding(mask_pairs(0, prefix + suffix, window))
        );
        assert_eq!(
            value(&continuation.sliding_pairs),
            sliding(mask_pairs(prefix, suffix, window))
        );
        assert_eq!(
            value(&continuation.sliding_kv_read),
            if window == 0 {
                0.0
            } else {
                p.min((window - 1) as f64)
            }
        );
        let branches = stream(&q(p), &[q(s), q(s + 1.0)], window);
        assert_eq!(
            value(&branches.sliding_pairs),
            sliding(mask_pairs(prefix, suffix, window) + mask_pairs(prefix, suffix + 1, window))
        );
        assert_eq!(
            value(&branches.sliding_kv_read),
            value(&continuation.sliding_kv_read)
        );
    }
}

#[test]
fn qwen3_4b_reads_each_dense_weight_once_per_pass() {
    let models = models();
    let model = &models["qwen3-4b-fp8"];
    let work = &ask(&q(400.0), &q(50.0), 0) * 1000.0;
    let result = speed_of_light(&work, model, &h100(), 110_376, 0);
    let names: Vec<&str> = result
        .components
        .iter()
        .map(|component| component.component.name)
        .collect();
    assert_eq!(names, ["attn_proj", "mlp", "attention"]);
    let slower: f64 = result
        .components
        .iter()
        .map(|component| component.seconds())
        .sum();
    assert!((result.seconds() - slower).abs() <= 1e-12 * slower);
    assert!(result.seconds() > result.compute().max(result.memory()));
    let dense_bytes: f64 = result
        .components
        .iter()
        .filter(|component| component.component.name != "attention")
        .map(|component| value(&component.component.bytes_moved))
        .sum();
    assert_eq!(dense_bytes, (dense_params(model) * result.passes) as f64);
    let mut larger_copy = model.clone();
    larger_copy.w_mem_bytes = 150e9;
    let larger = speed_of_light(&work, &larger_copy, &h100(), 110_376, 0);
    assert!((larger.seconds() - result.seconds()).abs() <= 1e-12 * result.seconds());
}

#[test]
fn qwen3_8_nvfp4_runs_its_mlp_at_fp4_and_its_other_projections_at_fp8() {
    let models = models();
    let (fp8, nvfp4) = (&models["qwen3.8-27b-fp8"], &models["qwen3.8-27b-nvfp4"]);
    let work = &ask(&q(400.0), &q(50.0), 0) * 1000.0;
    let fp8_parts = dense_decoder_components(&work, fp8, 1.0);
    let nvfp4_parts = dense_decoder_components(&work, nvfp4, 1.0);
    let part = |parts: &[CostComponent], name: &str| {
        parts
            .iter()
            .find(|component| component.name == name)
            .expect(name)
            .clone()
    };
    let (fp8_mlp, nvfp4_mlp) = (part(&fp8_parts, "mlp"), part(&nvfp4_parts, "mlp"));
    assert_eq!(
        (fp8_mlp.precision, nvfp4_mlp.precision),
        (Precision::Fp8, Precision::Fp4)
    );
    assert_eq!(value(&nvfp4_mlp.flops), value(&fp8_mlp.flops));
    assert_eq!(
        value(&nvfp4_mlp.bytes_moved),
        0.5625 * value(&fp8_mlp.bytes_moved)
    );
    assert_eq!(
        part(&nvfp4_parts, "attn_proj"),
        part(&fp8_parts, "attn_proj")
    );
    let fp8_seconds = speed_of_light(&work, fp8, &b200(), 110_376, 0).seconds();
    let nvfp4_seconds = speed_of_light(&work, nvfp4, &b200(), 110_376, 0).seconds();
    assert!(
        nvfp4_seconds < fp8_seconds,
        "{nvfp4_seconds} >= {fp8_seconds}"
    );
}

#[test]
fn inkling_reads_its_24_weight_layers_once_per_pass_with_its_last_four_experts_in_bf16() {
    let models = models();
    let model = &models["inkling-2-mini"];
    let work = &ask(&q(400.0), &q(50.0), 0) * 1000.0;
    let parts = dense_decoder_components(&work, model, 1.0);
    let part = |name: &str| {
        parts
            .iter()
            .find(|component| component.name == name)
            .expect(name)
            .clone()
    };
    let router = part("router");
    assert_eq!(
        value(&router.bytes_moved),
        (2 * 24 * model.hidden * model.experts) as f64
    );
    let bf16 = part("mlp_bf16");
    assert_eq!(bf16.precision, Precision::Bf16);
    assert_eq!(
        value(&bf16.bytes_moved),
        (4 * 3 * model.hidden * model.experts * model.expert_intermediate * 2) as f64
    );
    assert_eq!(part("mlp").precision, Precision::Fp4);
}

#[test]
fn diffusion_gemma_attention_reads_full_and_sliding_kv() {
    let models = models();
    let model = &models["diffusion-gemma-26b-a4b-fp8"];
    let work = ask(&q(4096.0), &q(16.0), model.sliding_window);
    let attention = &dense_decoder_components(&work, model, 1.0)[2];
    assert_eq!(
        value(&attention.flops),
        4.0 * 16.0 * (5.0 * 512.0 * value(&work.pairs) + 25.0 * 256.0 * value(&work.sliding_pairs))
    );
    assert_eq!(
        value(&attention.bytes_moved),
        (5 * 2 * 2 * 512 * 2 * (16 + 4096) + 25 * 2 * 8 * 256 * 2 * (16 + 1023)) as f64
    );
}

#[test]
fn one_review_through_a_filter_and_a_join_matches_the_hand_calculation() {
    let models = models();
    let model = &models["qwen3.5-4b-bf16"];
    let checkpoint = Work {
        state_written: q(1.0),
        ..Work::default()
    };
    let work = &(&(&scan(&q(106.0), &q(56.0), 0) + &ask(&q(106.0), &q(43.0), 0)) + &checkpoint)
        + &stream(&q(149.0), &[q(15.0), q(16.0)], 0);
    assert_eq!(value(&work.tokens), 236.0);
    assert_eq!(value(&work.pairs), (13_203 + 5_504 + 4_875) as f64);
    assert_eq!(value(&work.kv_written), 236.0);
    assert_eq!(value(&work.kv_read), (106 + 149) as f64);
    assert_eq!(
        (value(&work.state_written), value(&work.state_read)),
        (2.0, 3.0)
    );
    let sol = speed_of_light(&work, model, &h100(), 116_508, 0);
    assert_eq!(sol.passes, 1);
    let names: Vec<&str> = sol
        .components
        .iter()
        .map(|component| component.component.name)
        .collect();
    assert_eq!(
        names,
        ["attn_proj", "mlp", "attention", "gdn_core", "state", "conv"]
    );
    let component = |name: &str| {
        sol.components
            .iter()
            .find(|component| component.component.name == name)
            .expect("component")
    };
    let projection = component("attn_proj");
    assert!(value(&projection.memory_seconds) > value(&projection.compute_seconds));
    assert_eq!(
        value(&component("state").component.bytes_moved),
        5.0 * 51_511_296.0
    );
    assert!((sol.seconds() / 2.2516e-3 - 1.0).abs() < 1e-3);
}
