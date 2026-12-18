use super::*;
use crate::activation::Activation;
use crate::gpu::gpu_model::GpuModel;
use crate::instruction_model_info::{
    DotInstructionInfo, ElemWiseAddInstructionInfo, InstructionInfo, InstructionModelInfo,
};

fn small_info() -> InstructionModelInfo {
    InstructionModelInfo {
        features: None,
        feature_size: Some(2),
        computation_buffer_sizes: vec![2, 2, 1],
        instructions: vec![
            InstructionInfo::Dot(DotInstructionInfo {
                input: 0,
                output: 1,
                weights: 0,
                activation: Some(Activation::Tanh),
            }),
            InstructionInfo::ElemWiseAdd(ElemWiseAddInstructionInfo {
                input: 1,
                parameters: 0,
            }),
            InstructionInfo::Dot(DotInstructionInfo {
                input: 1,
                output: 2,
                weights: 1,
                activation: None,
            }),
        ],
        weights: vec![vec![vec![1.0, 2.0], vec![3.0, 4.0]], vec![vec![0.5, -0.5]]],
        bias: vec![vec![0.1, 0.2], vec![0.0]],
        parameters: Some(vec![vec![0.25, -1.5]]),
        ..InstructionModelInfo::default()
    }
}

#[test]
fn specializes_small_model() {
    let model = GpuModel::from_info(&small_info()).unwrap();
    let wgsl = get_specialized_wgsl_lanes(model.as_f32_slice(), 4).unwrap();

    assert!(wgsl.contains("fn predict(model_offset: u32, lane: u32)"));
    assert!(wgsl.contains("var<workgroup> compute_buffers: array<f32, 20u>;"));
    // Buffer 1 starts at element 2; with 4 lanes that is offset 8.
    assert!(wgsl.contains("compute_buffers[8u + lane]"));
    // Weight reads stay relative to the runtime candidate offset.
    assert!(wgsl.contains("model_data[model_offset + "));
    // The dot activation resolves to a direct call, no dispatch switch.
    assert!(wgsl.contains("activation_tanh("));
    assert!(!wgsl.contains("read_instruction_u32"));
    // Constant params are inlined as literals.
    assert!(wgsl.contains("+ 0.25;"));
    assert!(wgsl.contains("+ -1.5;"));
}

#[test]
fn rejects_bad_magic() {
    let model = GpuModel::from_info(&small_info()).unwrap();
    let mut blob = model.as_f32_slice().to_vec();
    blob[0] = f32::from_bits(0xDEADBEEF);
    let err = get_specialized_wgsl_lanes(&blob, 4).unwrap_err();
    assert!(matches!(err, GpuModelError::InvalidModelBinary { .. }));
}

#[test]
fn rejects_truncated_blob() {
    let model = GpuModel::from_info(&small_info()).unwrap();
    let blob = &model.as_f32_slice()[..8];
    let err = get_specialized_wgsl_lanes(blob, 4).unwrap_err();
    assert!(matches!(err, GpuModelError::InvalidModelBinary { .. }));
}

#[test]
fn specializes_layer_norm_and_embedding() {
    use crate::graph::{Constant, Graph};

    let g = Graph::new();
    let x = g.input(2, None);
    let emb = g.embedding(&x, 3, 2, 1);
    let ln = g.layer_norm(&emb, Constant::Scalar(1.0), Constant::Scalar(0.0), 1e-5);
    let info = g.model(vec![&x], &ln).compile_zeroed().unwrap();
    let model = GpuModel::from_info(&info).unwrap();
    let wgsl = get_specialized_wgsl_lanes(model.as_f32_slice(), 4).unwrap();
    assert!(wgsl.contains("emb_row"));
    assert!(wgsl.contains("ln_mean"));
    assert!(wgsl.contains("ln_inv"));
}
