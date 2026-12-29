pub mod answers;
pub mod classify;
pub mod decode;
pub mod dense_decoder_cost;
pub mod draft_policy;
pub mod extract;
pub mod joins;
pub mod packing;
pub mod retention;
pub mod sae_features;
pub mod score;
pub mod sol;
pub mod statistics;
pub mod work;

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use crate::specs::{ModelSpec, Precision, read_devices, read_models};

    fn data(kind: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../quail/specs/data")
            .join(kind)
    }

    fn spec_stems(directory: &Path) -> BTreeSet<String> {
        std::fs::read_dir(directory)
            .unwrap()
            .filter_map(|entry| {
                let path = entry.unwrap().path();
                (path.extension().and_then(|ext| ext.to_str()) == Some("toml")).then(|| {
                    path.file_stem()
                        .and_then(|stem| stem.to_str())
                        .unwrap()
                        .to_string()
                })
            })
            .collect()
    }

    fn is_commit_sha(revision: &str) -> bool {
        revision.len() == 40
            && revision
                .bytes()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
    }

    #[test]
    fn every_built_in_spec_reads() {
        let models = read_models(&data("models")).unwrap();
        let devices = read_devices(&data("devices")).unwrap();
        let expected_models = spec_stems(&data("models"));
        let expected_devices = spec_stems(&data("devices"));
        assert!(!expected_models.is_empty());
        assert!(!expected_devices.is_empty());
        assert_eq!(
            models.keys().cloned().collect::<BTreeSet<_>>(),
            expected_models,
        );
        assert_eq!(
            devices.keys().cloned().collect::<BTreeSet<_>>(),
            expected_devices,
        );
        for model in models.values() {
            let json = serde_json::to_value(model).unwrap();
            assert_eq!(serde_json::from_value::<ModelSpec>(json).unwrap(), *model);
            let toml = toml::to_string(model).unwrap();
            assert_eq!(toml::from_str::<ModelSpec>(&toml).unwrap(), *model);
        }
        let variant = &models["qwen3.5-4b-fp8"];
        assert_eq!(variant.layers, models["qwen3.5-4b-bf16"].layers);
        assert_eq!(variant.w_bytes, 1.0);
        assert_eq!(variant.weight_precision, Precision::Fp8);
        assert_eq!(variant.attention_precision, Precision::Bf16);
        assert_eq!(variant.gdn_weight_precision, Some(Precision::Bf16));
        let mammoth = &models["mammoth-1-bf16"];
        assert_eq!(mammoth.layers, models["qwen3.5-27b-fp8"].layers);
        assert_eq!(mammoth.weight_precision, Precision::Bf16);
        assert!(mammoth.bidirectional());
    }

    #[test]
    fn every_built_in_model_pins_a_commit_sha() {
        for (name, model) in read_models(&data("models")).unwrap() {
            assert!(
                !model.hf_name.is_empty(),
                "{name}: built-in model spec must set hf_name",
            );
            assert!(
                is_commit_sha(&model.revision),
                "{name}: built-in model spec must pin revision to a 40-char commit SHA, got {:?}",
                model.revision,
            );
            if let Some(sae) = &model.sae {
                assert!(
                    !sae.hf_name.is_empty(),
                    "{name}: built-in SAE spec must set hf_name",
                );
                assert!(
                    is_commit_sha(&sae.revision),
                    "{name}: built-in SAE spec must pin revision to a 40-char commit SHA, got {:?}",
                    sae.revision,
                );
            }
            let file = data("models").join(format!("{name}.toml"));
            let own: toml::Table = toml::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
            assert_eq!(
                own.contains_key("hf_name"),
                own.contains_key("revision"),
                "{name}: a spec file sets hf_name and revision together, never one from its base",
            );
        }
    }

    #[test]
    fn malformed_model_precisions_are_deserialization_errors() {
        let source = std::fs::read_to_string(data("models").join("qwen3-4b-fp8.toml")).unwrap();
        let model: ModelSpec = toml::from_str(&source).unwrap();
        for field in [
            "weight_precision",
            "attention_precision",
            "gdn_weight_precision",
            "mlp_weight_precision",
        ] {
            for malformed in ["\"fp16\"", "\"FP8\"", "\"\"", "8"] {
                let invalid = format!("{source}\n{field} = {malformed}\n");
                let error = toml::from_str::<ModelSpec>(&invalid)
                    .unwrap_err()
                    .to_string();
                assert!(error.contains(field), "{error}");

                let mut json = serde_json::to_value(&model).unwrap();
                json[field] = serde_json::from_str(malformed).unwrap();
                assert!(serde_json::from_value::<ModelSpec>(json).is_err());
            }
        }
    }

    #[test]
    fn precision_wire_strings_and_device_rates_are_preserved() {
        let devices = read_devices(&data("devices")).unwrap();
        for (precision, wire, bytes) in [
            (Precision::Fp4, "fp4", 0.5625),
            (Precision::Fp8, "fp8", 1.0),
            (Precision::Bf16, "bf16", 2.0),
            (Precision::Fp32, "fp32", 4.0),
        ] {
            assert_eq!(serde_json::to_value(precision).unwrap(), wire);
            assert_eq!(
                serde_json::from_value::<Precision>(serde_json::json!(wire)).unwrap(),
                precision,
            );
            assert_eq!(precision.bytes(), bytes);
            for device in devices.values() {
                let (peak, measured) = match precision {
                    Precision::Fp4 => (device.fp4_flops, 0.0),
                    Precision::Fp8 => (device.fp8_flops, device.mamf_fp8_flops),
                    Precision::Bf16 => (device.bf16_flops, device.mamf_bf16_flops),
                    Precision::Fp32 => (device.fp32_flops, 0.0),
                };
                assert_eq!(device.arithmetic_bandwidth(precision), peak);
                assert_eq!(
                    device.gemm_flops(precision),
                    if measured != 0.0 { measured } else { peak },
                );
            }
        }
    }
}
