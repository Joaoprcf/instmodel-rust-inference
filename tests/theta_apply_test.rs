mod common;

use instmodel_inference::errors::InstructionModelError;
use instmodel_inference::params::JaggedParams;
use instmodel_inference::{InstructionModel, InstructionModelInfo, ParamLayout};
use serde_json::{Value, json};

type Build = fn(JaggedParams) -> InstructionModelInfo;
type Shapes = &'static [[usize; 2]];

fn with_params(mut model: Value, params: JaggedParams) -> InstructionModelInfo {
    model["weights"] = json!(params.weights);
    model["bias"] = json!(params.bias);
    common::info(model)
}

/// 3 → 4 (Relu) → 2 MLP with two weight slots.
fn mlp(params: JaggedParams) -> InstructionModelInfo {
    with_params(
        json!({"buffer_sizes": [3, 4, 2], "instructions": [
            {"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "RELU"},
            {"type": "DOT", "input": 1, "output": 2, "weights": 1}]}),
        params,
    )
}

/// Two DOTs sharing weight slot 0.
fn shared_slot(params: JaggedParams) -> InstructionModelInfo {
    with_params(
        json!({"buffer_sizes": [2, 2, 2], "instructions": [
            {"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "TANH"},
            {"type": "DOT", "input": 1, "output": 2, "weights": 0}]}),
        params,
    )
}

fn attention(params: JaggedParams) -> InstructionModelInfo {
    with_params(
        json!({"feature_size": 4, "buffer_sizes": [2, 2, 2], "instructions": [
            {"type": "ATTENTION", "input": 0, "key": 1, "output": 2, "weights": 0}]}),
        params,
    )
}

/// Token table (slot 0) read by EMBEDDING and by the tied readout DOT, whose bias it is.
fn tied_table(params: JaggedParams) -> InstructionModelInfo {
    with_params(
        json!({"buffer_sizes": [1, 2, 2, 3], "parameters": [[1.5, 0.5], [0.25, -0.25]],
            "instructions": [
            {"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0},
            {"type": "LAYER_NORM", "input": 1, "output": 2, "gain": 0, "bias": 1, "epsilon": 1e-5},
            {"type": "DOT", "input": 2, "output": 3, "weights": 0}]}),
        params,
    )
}

const MLP_SHAPES: &[[usize; 2]] = &[[4, 3], [2, 4]];

/// Distinct, exactly-f32-representable θ.
fn theta_for(len: usize) -> Vec<f32> {
    (0..len).map(|k| k as f32 * 0.25 - 3.0).collect()
}

fn build(builder: Build, shapes: &[[usize; 2]], theta: &[f32]) -> InstructionModel {
    let layout = ParamLayout::from_shapes(shapes);
    InstructionModel::new(builder(layout.scatter_to_jagged(theta).unwrap())).unwrap()
}

fn zeroed(builder: Build, shapes: &[[usize; 2]]) -> InstructionModel {
    build(
        builder,
        shapes,
        &vec![0.0; ParamLayout::from_shapes(shapes).total],
    )
}

#[test]
fn apply_theta_matches_freshly_built_model_bitwise() {
    let cases: [(&str, Build, Shapes, &[&[f32]]); 4] = [
        (
            "mlp",
            mlp,
            MLP_SHAPES,
            &[
                &[0.0, 0.0, 0.0],
                &[1.0, -2.0, 3.0],
                &[0.5, 0.25, -0.125],
                &[-10.0, 7.0, 0.3],
            ],
        ),
        ("shared_slot", shared_slot, &[[2, 2]], &[&[0.7, -0.4]]),
        ("attention", attention, &[[2, 2]], &[&[1.0, 2.0, 0.5, -0.5]]),
        (
            "tied_table",
            tied_table,
            &[[3, 2]],
            &[&[0.0], &[1.0], &[2.0]],
        ),
    ];
    for (name, builder, shapes, inputs) in cases {
        let layout = ParamLayout::from_shapes(shapes);
        let theta = theta_for(layout.total);
        assert_eq!(
            ParamLayout::from_info(&builder(layout.scatter_to_jagged(&theta).unwrap())).unwrap(),
            layout,
            "{name}"
        );

        let mut mutated = zeroed(builder, shapes);
        assert_eq!(mutated.theta_len(), layout.total, "{name}");
        mutated.apply_theta(&theta).unwrap();
        let mut read_back = vec![0.0f32; layout.total];
        mutated.read_theta(&mut read_back).unwrap();
        assert_eq!(read_back, theta, "{name}");

        let rebuilt = build(builder, shapes, &theta);
        for input in inputs {
            assert_eq!(
                mutated.predict(input).unwrap(),
                rebuilt.predict(input).unwrap(),
                "{name}"
            );
        }
    }
}

#[test]
fn read_theta_recovers_construction_weights() {
    let layout = ParamLayout::from_shapes(MLP_SHAPES);
    let theta = theta_for(layout.total);
    let info = mlp(layout.scatter_to_jagged(&theta).unwrap());
    assert_eq!(ParamLayout::flatten_from_info(&info), theta);

    let model = InstructionModel::new(info).unwrap();
    let mut read_back = vec![0.0f32; model.theta_len()];
    model.read_theta(&mut read_back).unwrap();
    assert_eq!(read_back, theta);
}

#[test]
fn wrong_theta_length_is_rejected() {
    let mut model = zeroed(mlp, MLP_SHAPES);
    assert!(matches!(
        model.apply_theta(&[1.0, 2.0]),
        Err(InstructionModelError::ThetaLengthMismatch {
            expected: 26,
            got: 2
        })
    ));
    assert!(matches!(
        model.read_theta(&mut [0.0f32; 3]),
        Err(InstructionModelError::ThetaLengthMismatch {
            expected: 26,
            got: 3
        })
    ));
}

#[test]
fn test_built_models_have_no_binding() {
    let mut model = InstructionModel::new_for_test(vec![2, 2], vec![], 2).unwrap();
    assert_eq!(model.theta_len(), 0);
    assert!(model.param_layout().is_none());
    assert!(matches!(
        model.apply_theta(&[1.0]),
        Err(InstructionModelError::ThetaUnsupported { .. })
    ));
}

#[test]
fn try_clone_gives_independent_models() {
    let theta_a = theta_for(ParamLayout::from_shapes(MLP_SHAPES).total);
    let theta_b: Vec<f32> = theta_a.iter().map(|v| v * -2.0).collect();

    let mut original = zeroed(mlp, MLP_SHAPES);
    original.apply_theta(&theta_a).unwrap();
    let mut clone = original.try_clone().unwrap();
    clone.apply_theta(&theta_b).unwrap();

    let input = [0.3f32, -0.6, 0.9];
    assert_ne!(
        original.predict(&input).unwrap(),
        clone.predict(&input).unwrap()
    );
    let mut original_theta = vec![0.0f32; theta_a.len()];
    original.read_theta(&mut original_theta).unwrap();
    assert_eq!(original_theta, theta_a);
}

#[test]
fn jagged_weights_rejected_by_from_info() {
    let layout = ParamLayout::from_shapes(MLP_SHAPES);
    let mut info = mlp(layout.scatter_to_jagged(&vec![0.0; layout.total]).unwrap());
    info.weights[0][2].pop();
    assert!(matches!(
        ParamLayout::from_info(&info),
        Err(InstructionModelError::JaggedWeightsMatrix {
            slot: 0,
            row: 2,
            expected: 3,
            got: 2
        })
    ));
}

#[test]
fn from_topology_and_theta_round_trips_template_and_weightless_specs() {
    let cases: [(&str, Build, Shapes, &[f32]); 4] = [
        ("mlp", mlp, MLP_SHAPES, &[1.0, -2.0, 3.0]),
        ("shared_slot", shared_slot, &[[2, 2]], &[0.7, -0.4]),
        ("attention", attention, &[[2, 2]], &[1.0, 2.0, 0.5, -0.5]),
        ("tied_table", tied_table, &[[3, 2]], &[1.0]),
    ];
    for (name, builder, shapes, input) in cases {
        let layout = ParamLayout::from_shapes(shapes);
        let theta = theta_for(layout.total);
        let info = builder(layout.scatter_to_jagged(&theta).unwrap());
        let flat = ParamLayout::flatten_from_info(&info);
        assert_eq!(flat, theta, "{name}");

        let expected = InstructionModel::new(info.clone()).unwrap();
        let expected_out = expected.predict(input).unwrap();

        // Template weights present (zeros) + flat theta.
        let zero_info = builder(layout.scatter_to_jagged(&vec![0.0; layout.total]).unwrap());
        let from_template = InstructionModel::from_topology_and_theta(zero_info, &flat).unwrap();
        assert_eq!(
            from_template.predict(input).unwrap(),
            expected_out,
            "{name} template"
        );

        // Weightless topology (empty weights/bias) + flat theta (works even for tied EMBEDDING+DOT).
        let mut weightless = info;
        weightless.weights.clear();
        weightless.bias.clear();
        let from_weightless = InstructionModel::from_topology_and_theta(weightless, &flat).unwrap();
        let mut scratch = vec![f32::NAN; from_weightless.required_memory()];
        assert_eq!(
            from_weightless.predict_into(input, &mut scratch).unwrap(),
            expected_out.as_slice(),
            "{name} weightless"
        );
        let mut read_back = vec![0.0; from_weightless.theta_len()];
        from_weightless.read_theta(&mut read_back).unwrap();
        assert_eq!(read_back, flat, "{name} read_theta");
    }

    // Error paths: wrong theta length, untied EMBEDDING without template weights, slot gap.
    let mut weightless_mlp = mlp(JaggedParams {
        weights: vec![],
        bias: vec![],
    });
    weightless_mlp.weights.clear();
    weightless_mlp.bias.clear();
    assert!(matches!(
        InstructionModel::from_topology_and_theta(weightless_mlp, &[0.0; 5]),
        Err(InstructionModelError::ThetaLengthMismatch {
            expected: 26,
            got: 5
        })
    ));

    let untied_emb = common::info(json!({
        "buffer_sizes": [1, 2],
        "instructions": [{"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0}],
        "weights": [], "bias": []
    }));
    assert!(matches!(
        InstructionModel::from_topology_and_theta(untied_emb, &[]),
        Err(InstructionModelError::ThetaUnsupported { .. })
    ));

    let slot_gap = common::info(json!({
        "buffer_sizes": [2, 2],
        "instructions": [
            {"type": "COPY", "input": 0, "output": 1, "internal_index": 0},
            {"type": "DOT", "input": 0, "output": 1, "weights": 1}
        ],
        "weights": [], "bias": []
    }));
    assert!(matches!(
        InstructionModel::from_topology_and_theta(slot_gap, &[0.0; 6]),
        Err(InstructionModelError::UnusedWeights { index: 0 })
    ));

    let bad_shared = common::info(json!({
        "buffer_sizes": [2, 3, 2],
        "instructions": [
            {"type": "DOT", "input": 0, "output": 1, "weights": 0},
            {"type": "DOT", "input": 1, "output": 2, "weights": 0}
        ],
        "weights": [], "bias": []
    }));
    assert!(matches!(
        InstructionModel::from_topology_and_theta(bad_shared, &[0.0; 9]),
        Err(InstructionModelError::WeightsRowSizeMismatch { .. })
    ));

    struct NoClone;
    impl instmodel_inference::instructions::Instruction for NoClone {
        fn output_ptr(&self) -> usize {
            0
        }
        fn data_size(&self) -> usize {
            1
        }
        fn apply(&self, _buf: &mut [f32]) -> Result<(), InstructionModelError> {
            Ok(())
        }
    }
    let custom = InstructionModel::new_for_test(vec![1], vec![Box::new(NoClone)], 1).unwrap();
    assert!(matches!(
        custom.try_clone(),
        Err(InstructionModelError::CloneUnsupported {
            instruction_index: 0
        })
    ));
}

#[test]
fn predict_into_clears_unwritten_regions_and_validates_lengths() {
    let model = InstructionModel::new(common::info(json!({
        "feature_size": 2,
        "buffer_sizes": [2, 4],
        "instructions": [{"type": "COPY", "input": 0, "output": 1, "internal_index": 1}],
        "weights": [], "bias": []
    })))
    .unwrap();

    let mut scratch = vec![99.0; model.required_memory()];
    assert_eq!(
        model.predict_into(&[3.0, 4.0], &mut scratch).unwrap(),
        &[0.0, 3.0, 4.0, 0.0]
    );

    let mut short = vec![7.0; model.required_memory() - 1];
    assert!(matches!(
        model.predict_into(&[3.0, 4.0], &mut short),
        Err(InstructionModelError::ComputationBufferTooSmall { .. })
    ));
    assert_eq!(short, vec![7.0; model.required_memory() - 1]);

    assert!(matches!(
        model.predict_into(&[3.0], &mut scratch),
        Err(InstructionModelError::ValidationInputSizeMismatch {
            provided: 1,
            expected: 2
        })
    ));
}

#[test]
fn weightless_json_omitting_weights_and_bias_loads_with_theta() {
    let topology_json = r#"{
        "feature_size": 3,
        "buffer_sizes": [3, 4, 2],
        "instructions": [
            {"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "RELU"},
            {"type": "DOT", "input": 1, "output": 2, "weights": 1}
        ]
    }"#;
    let info: InstructionModelInfo = serde_json::from_str(topology_json).unwrap();
    assert!(info.weights.is_empty() && info.bias.is_empty());

    // InstructionModel::new still rejects referenced weights when omitted.
    assert!(matches!(
        InstructionModel::new(info.clone()),
        Err(InstructionModelError::WeightsIndexOutOfBounds { index: 0 })
    ));

    let layout = ParamLayout::from_shapes(MLP_SHAPES);
    let theta = theta_for(layout.total);
    let expected = build(mlp, MLP_SHAPES, &theta);
    let from_json = InstructionModel::from_topology_and_theta(info, &theta).unwrap();
    let input = [1.0, -2.0, 3.0];
    assert_eq!(
        from_json.predict(&input).unwrap(),
        expected.predict(&input).unwrap()
    );

    // Non-leading zero buffer size returns InvalidLayerSize before layout inference.
    let zero_out: InstructionModelInfo = serde_json::from_str(
        r#"{
            "feature_size": 2,
            "buffer_sizes": [2, 0],
            "instructions": [{"type": "DOT", "input": 0, "output": 1, "weights": 0}]
        }"#,
    )
    .unwrap();
    assert!(matches!(
        InstructionModel::from_topology_and_theta(zero_out, &[0.0]),
        Err(InstructionModelError::InvalidLayerSize)
    ));
}

#[test]
fn from_topology_and_theta_handles_untied_embedding_and_param_map_ops() {
    let layout = ParamLayout::from_shapes(&[[3, 2], [2, 2]]);
    let theta = theta_for(layout.total);
    let make = |params: JaggedParams| {
        with_params(
            json!({
                "feature_size": 2,
                "buffer_sizes": [2, 2, 2, 2],
                "parameters": [[0.5, -0.25], [2.0, 1.5], [-1.0, -1.0], [1.5, 1.5]],
                "maps": [{"1": [0.25, -0.5]}],
                "instructions": [
                    {"type": "EMBEDDING", "input": 0, "internal_input_index": 0, "output": 1, "weights": 0},
                    {"type": "ADD_ELEMENTWISE", "input": 1, "parameters": 0},
                    {"type": "MUL_ELEMENTWISE", "input": 1, "parameters": 1},
                    {"type": "CLIP_ELEMENTWISE", "input": 1, "parameters_min": 2, "parameters_max": 3},
                    {"type": "MAP_TRANSFORM", "input": 0, "output": 2,
                     "internal_input_index": 1, "internal_output_index": 0, "map": 0,
                     "size": 2, "default": [0.1, 0.2]},
                    {"type": "ADD_ELEMENTWISE_BUFFERS", "input": [1, 2], "output": 2},
                    {"type": "DOT", "input": 2, "output": 3, "weights": 1}
                ]
            }),
            params,
        )
    };
    let reference = InstructionModel::new(make(layout.scatter_to_jagged(&theta).unwrap())).unwrap();
    let template = make(layout.scatter_to_jagged(&vec![0.0; layout.total]).unwrap());
    let loaded = InstructionModel::from_topology_and_theta(template, &theta).unwrap();

    for input in [&[0.0, 1.0], &[2.0, 9.0]] {
        assert_eq!(
            loaded.predict(input).unwrap(),
            reference.predict(input).unwrap()
        );
    }
}
