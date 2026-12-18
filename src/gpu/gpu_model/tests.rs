use super::*;
use crate::gpu::gpu_instruction::{CLIP_BOUND_NONE, GpuInstruction, opcodes};
use serde_json::{Value, json};

fn info(v: Value) -> InstructionModelInfo {
    serde_json::from_value(v).unwrap()
}

fn dense_info() -> InstructionModelInfo {
    info(json!({"feature_size": 3, "buffer_sizes": [3, 2, 1],
        "instructions": [
            {"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "RELU"},
            {"type": "DOT", "input": 1, "output": 2, "weights": 1}],
        "weights": [[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], [[1.0, 2.0]]],
        "bias": [[0.1, 0.2], [0.5]]}))
}

fn weightless(buffer_sizes: Value, instruction: Value, parameters: Value) -> InstructionModelInfo {
    info(
        json!({"feature_size": buffer_sizes[0], "buffer_sizes": buffer_sizes,
        "instructions": [instruction], "weights": [], "bias": [], "parameters": parameters}),
    )
}

fn instruction_fields(gpu_model: &GpuModel, index: usize) -> Vec<u32> {
    let base = HEADER_SIZE_F32S + index * GpuInstruction::SIZE_U32S;
    gpu_model.as_f32_slice()[base..base + GpuInstruction::SIZE_U32S]
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

#[test]
fn header_and_theta_region() {
    let mut gpu_model = GpuModel::from_info(&dense_info()).unwrap();
    assert_eq!((gpu_model.feature_size(), gpu_model.output_size()), (3, 1));
    assert_eq!(
        (gpu_model.compute_buffer_size(), gpu_model.output_start()),
        (6, 5)
    );
    let header: Vec<u32> = gpu_model.as_f32_slice()[..HEADER_SIZE_F32S]
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(&header[..4], &[GPU_MODEL_MAGIC, GPU_MODEL_VERSION, 3, 1]);
    assert_eq!(header[7] as usize, gpu_model.weights_offset());
    assert_eq!(header[8] as usize, gpu_model.theta_len());
    assert_eq!(header[12] as usize, gpu_model.full_size());

    // Canonical order: per slot, row-major weights then bias.
    let mut theta = vec![0.0f32; 11];
    gpu_model.read_theta(&mut theta).unwrap();
    assert_eq!(
        theta,
        vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.2, 1.0, 2.0, 0.5]
    );
    let new_theta: Vec<f32> = (0..11).map(|v| v as f32).collect();
    gpu_model.write_theta(&new_theta).unwrap();
    let offset = gpu_model.weights_offset();
    assert_eq!(
        &gpu_model.as_f32_slice()[offset..offset + 11],
        &new_theta[..]
    );
    assert!(matches!(
        gpu_model.write_theta(&[1.0, 2.0]),
        Err(GpuModelError::ThetaLengthMismatch {
            expected: 11,
            got: 2
        })
    ));
}

#[test]
fn copy_masked_payload_holds_absolute_pointers() {
    let gpu_model = GpuModel::from_info(&weightless(
        json!([4, 2]),
        json!({"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": [3, 1]}),
        json!(null),
    ))
    .unwrap();
    let data = gpu_model.as_f32_slice();
    let params_offset = data[9].to_bits() as usize;
    assert_eq!(data[10].to_bits(), 2);
    assert_eq!(data[params_offset].to_bits(), 3);
    assert_eq!(data[params_offset + 1].to_bits(), 1);
    assert_eq!(
        instruction_fields(&gpu_model, 0)[..5],
        [opcodes::COPY_MASKED, 0, 4, 2, 0]
    );
}

#[test]
fn clip_missing_bound_uses_sentinel() {
    let gpu_model = GpuModel::from_info(&weightless(
        json!([2]),
        json!({"type": "CLIP_ELEMENTWISE", "input": 0, "parameters_max": 0}),
        json!([[1.0, 1.0]]),
    ))
    .unwrap();
    let fields = instruction_fields(&gpu_model, 0);
    assert_eq!(
        (fields[0], fields[4], fields[5]),
        (opcodes::CLIP_ELEMENTWISE, CLIP_BOUND_NONE, 0)
    );
}

#[test]
fn encodes_layer_norm_and_embedding() {
    let model = GpuModel::from_info(&info(json!({
        "feature_size": 2,
        "buffer_sizes": [2, 3, 3],
        "instructions": [
            {"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0, "internal_input_index": 1},
            {"type": "LAYER_NORM", "input": 1, "output": 2, "gain": 0, "bias": 1, "epsilon": 0.25}
        ],
        "weights": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
        "bias": [[0.0, 0.0]],
        "parameters": [[1.0, 1.0, 1.0], [0.0, 0.5, -0.5]]
    })))
    .unwrap();
    let emb = instruction_fields(&model, 0);
    assert_eq!(&emb[..6], &[opcodes::EMBEDDING, 1, 2, 3, 0, 2]);
    let ln = instruction_fields(&model, 1);
    assert_eq!(
        &ln[..7],
        &[opcodes::LAYER_NORM, 2, 5, 3, 0, 3, 0.25f32.to_bits()]
    );
}

#[test]
fn rejects_malformed_models() {
    use GpuModelError as E;
    type Case = (InstructionModelInfo, fn(&E) -> bool);
    let cases: Vec<Case> = vec![
        (
            weightless(
                json!([3, 3]),
                json!({"type": "ADD_ELEMENTWISE_BUFFERS", "input": [0], "output": 1}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([3, 2, 3]),
                json!({"type": "MULTIPLY_BUFFER_HEADS", "input": [0, 1], "output": 2}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, 3]),
                json!({"type": "COPY", "input": 0, "output": 1, "internal_index": 2}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, 3]),
                json!({"type": "COPY", "input": 0, "output": 1, "internal_index": u64::MAX}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, 2]),
                json!({"type": "COPY", "input": 0, "output": 5, "internal_index": 0}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([2]),
                json!({"type": "ADD_ELEMENTWISE", "input": 0, "parameters": 3}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::MissingParameters {
                        instruction_index: 0
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, 1]),
                json!({"type": "DOT", "input": 0, "output": 1, "weights": 0}),
                json!(null),
            ),
            |e| {
                matches!(
                    e,
                    E::MissingWeights {
                        instruction_index: 0
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, 2]),
                json!({"type": "ATTENTION", "input": 0, "key": 0, "output": 1, "weights": 0}),
                json!(null),
            ),
            |e| matches!(e, E::UnsupportedInstruction { .. }),
        ),
        (
            info(json!({
                "feature_size": 1, "buffer_sizes": [1, 1], "weights": [], "bias": [],
                "maps": [{"0": [1.0]}],
                "instructions": [{"type": "MAP_TRANSFORM", "input": 0, "output": 1,
                    "internal_input_index": 0, "internal_output_index": 0, "map": 0, "size": 1, "default": [0.0]}]
            })),
            |e| matches!(e, E::UnsupportedInstruction { .. }),
        ),
        (
            weightless(
                json!([1, 2]),
                json!({"type": "CAUSAL_ATTENTION", "input": 0, "output": 1, "heads": 1,
                       "kv_heads": 1, "slot": 0}),
                json!(null),
            ),
            |e| matches!(e, E::UnsupportedInstruction { .. }),
        ),
        (
            info(json!({
                "feature_size": 1, "buffer_sizes": [1, 2], "weights": [[]], "bias": [[]],
                "instructions": [{"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0}]
            })),
            |e| {
                matches!(
                    e,
                    E::InvalidInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
        (
            weightless(
                json!([2, u64::MAX, 2]),
                json!({"type": "COPY", "input": 0, "output": 2, "internal_index": 0}),
                json!(null),
            ),
            |e| matches!(e, E::ComputeBufferTooLarge { .. }),
        ),
        (
            info(
                json!({"feature_size": 1, "buffer_sizes": [], "instructions": [], "weights": [], "bias": []}),
            ),
            |e| matches!(e, E::InvalidModelBinary { .. }),
        ),
        (
            info(
                json!({"feature_size": 0, "buffer_sizes": [0, 2], "instructions": [], "weights": [], "bias": []}),
            ),
            |e| matches!(e, E::InvalidModelBinary { .. }),
        ),
        (
            info(json!({
                "feature_size": 1, "buffer_sizes": [1, 2, 1],
                "instructions": [
                    {"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0},
                    {"type": "DOT", "input": 1, "output": 2, "weights": 1}
                ],
                "weights": [[[1.0, 2.0], [3.0, 4.0]], [[0.5, -0.5]]],
                "bias": [[], [0.0]]
            })),
            |e| matches!(e, E::InvalidModelBinary { message } if message.contains("bias size")),
        ),
        (
            info(json!({
                "feature_size": 2, "buffer_sizes": [2, 2],
                "instructions": [{"type": "DOT", "input": 0, "output": 1, "weights": 0}],
                "weights": [[[1.0, 2.0], [3.0]]],
                "bias": [[0.0, 0.0]]
            })),
            |e| matches!(e, E::InvalidModelBinary { message } if message.contains("jagged")),
        ),
    ];
    for (model_info, check) in cases {
        let err = GpuModel::from_info(&model_info).unwrap_err();
        assert!(check(&err), "{:?}: {err}", model_info.instructions);
    }
}
