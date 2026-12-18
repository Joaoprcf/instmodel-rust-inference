use super::*;
use crate::InstructionModel;
use serde_json::{Value, json};

fn info(v: Value) -> InstructionModelInfo {
    serde_json::from_value(v).unwrap()
}

fn features(names: &[&str], feature_size: Option<usize>) -> InstructionModelInfo {
    let mut v = json!({"features": names, "buffer_sizes": [1], "instructions": [],
                       "weights": [], "bias": []});
    if let Some(fs) = feature_size {
        v["feature_size"] = json!(fs);
    }
    info(v)
}

#[test]
fn feature_size_parsing() {
    assert_eq!(
        calculate_feature_size(&features(&["a", "b[3]", "c"], None)).unwrap(),
        5
    );
    assert_eq!(
        calculate_feature_size(&info(json!({"feature_size": 10, "buffer_sizes": [10],
        "instructions": [], "weights": [], "bias": []})))
        .unwrap(),
        10
    );
    let max = format!("a[{}]", usize::MAX);
    for bad in [
        "f[]",
        "f[[5]]",
        "f[5",
        "f[abc]",
        "f[0]",
        "[3]",
        "a]b[3]",
        "f]",
        max.as_str(),
    ] {
        let names = [bad, "x"];
        assert!(
            matches!(
                calculate_feature_size(&features(&names, None)),
                Err(InstructionModelError::InvalidFeatureFormat { .. })
            ),
            "{bad}"
        );
    }
    assert!(matches!(
        calculate_feature_size(&features(&["a", "b"], Some(5))),
        Err(InstructionModelError::FeatureSizeMismatch {
            expected: 5,
            actual: 2
        })
    ));
    assert!(matches!(
        validate_feature_size(5, &[2, 2]),
        Err(InvalidFeatureSizeError {
            expected: 5,
            actual: 4,
            ..
        })
    ));
}

#[test]
fn buffer_layout_errors() {
    let mut idx = Vec::new();
    assert!(matches!(
        calculate_computation_buffer_indexes(&[1, 0], &mut idx),
        Err(InstructionModelError::InvalidLayerSize)
    ));
    assert!(matches!(
        calculate_computation_buffer_indexes(&[0], &mut Vec::new()),
        Err(InstructionModelError::InvalidLayerSize)
    ));
    assert!(matches!(
        calculate_computation_buffer_indexes(&[0, 4], &mut Vec::new()),
        Err(InstructionModelError::InvalidLayerSize)
    ));
    assert!(matches!(
        calculate_computation_buffer_indexes(&[], &mut Vec::new()),
        Err(InstructionModelError::InvalidUnifiedBufferSize)
    ));
    assert_eq!(
        calculate_computation_buffer_indexes(&[1, usize::MAX, 2], &mut Vec::new()).unwrap(),
        usize::MAX
    );
    assert!(matches!(
        validate_buffer_index("test", 5, 3),
        Err(BufferIndexOutOfBoundsError { label, index: 5 }) if label == "test"
    ));
}

type Case = (Value, fn(&InstructionModelError) -> bool);

fn model(extra: Value) -> InstructionModelResult<InstructionModel> {
    let mut v = json!({"feature_size": 4, "buffer_sizes": [4, 2, 4], "weights": [], "bias": []});
    v.as_object_mut()
        .unwrap()
        .extend(extra.as_object().unwrap().clone());
    InstructionModel::new(info(v))
}

#[test]
fn model_level_errors() {
    use InstructionModelError as E;
    let copy = json!([{"type": "COPY", "input": 0, "output": 2, "internal_index": 0}]);
    let dot = json!([{"type": "DOT", "input": 0, "output": 1, "weights": 0}]);
    let cases: Vec<Case> = vec![
        (json!({"buffer_sizes": [], "instructions": copy}), |e| {
            matches!(e, E::NoLayersProvided)
        }),
        (json!({"instructions": []}), |e| {
            matches!(e, E::NoInstructionsProvided)
        }),
        (json!({"instructions": copy, "weights": [[[1.0]]]}), |e| {
            matches!(e, E::BiasWeightsMismatch)
        }),
        (
            json!({"instructions": copy, "weights": [[[1.0]], [[1.0]]], "bias": [[1.0], [1.0]]}),
            |e| matches!(e, E::TooManyWeightsForInstructions),
        ),
        (
            json!({"instructions": dot, "weights": [[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]], "bias": [[1.0]]}),
            |e| matches!(e, E::BiasWeightsSizeMismatch { index: 0, .. }),
        ),
        (
            json!({"instructions": copy, "validation_data": {"inputs": [[1.0, 1.0, 1.0, 1.0]], "expected_outputs": []}}),
            |e| matches!(e, E::ValidationInputOutputMismatch),
        ),
        (
            json!({"buffer_sizes": [4, usize::MAX, 4], "instructions": copy}),
            |e| matches!(e, E::ComputationBufferSizeExceedsLimit { .. }),
        ),
    ];
    for (extra, check) in cases {
        let err = model(extra.clone())
            .err()
            .unwrap_or_else(|| panic!("{extra} accepted"));
        assert!(check(&err), "{extra}: {err}");
    }
}

#[test]
fn instruction_reference_errors() {
    use InstructionModelError as E;
    let cases: Vec<Case> = vec![
        (
            json!({"type": "COPY", "input": 1, "output": 2, "internal_index": 3}),
            |e| {
                matches!(
                    e,
                    E::InternalIndexOutOfBounds {
                        internal_index: 3,
                        data_size: 2,
                        output_size: 4
                    }
                )
            },
        ),
        (
            json!({"type": "COPY", "input": 1, "output": 2, "internal_index": usize::MAX}),
            |e| matches!(e, E::InternalIndexOutOfBounds { .. }),
        ),
        (
            json!({"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": [0, 1, 2]}),
            |e| {
                matches!(
                    e,
                    E::TooManyInternalIndexes {
                        indexes_size: 3,
                        output_size: 2
                    }
                )
            },
        ),
        (
            json!({"type": "COPY_MASKED", "input": 1, "output": 2, "indexes": [2]}),
            |e| {
                matches!(
                    e,
                    E::InternalIndexOutOfInputBounds {
                        input_size: 2,
                        invalid_index: 2
                    }
                )
            },
        ),
        (
            json!({"type": "ADD_ELEMENTWISE", "input": 1, "parameters": 1}),
            |e| matches!(e, E::ParametersIndexOutOfBounds { index: 1 }),
        ),
        (
            json!({"type": "MUL_ELEMENTWISE", "input": 0, "parameters": 0}),
            |e| {
                matches!(
                    e,
                    E::ParametersSizeMismatch {
                        index: 0,
                        params_size: 2,
                        layer_size: 4
                    }
                )
            },
        ),
        (
            json!({"type": "CLIP_ELEMENTWISE", "input": 1, "parameters_max": 7}),
            |e| matches!(e, E::ParametersIndexOutOfBounds { index: 7 }),
        ),
        (
            json!({"type": "MAP_TRANSFORM", "input": 0, "output": 1, "internal_input_index": 0,
                "internal_output_index": 0, "map": 1, "size": 1, "default": [0.0]}),
            |e| matches!(e, E::MapIndexOutOfBounds { index: 1 }),
        ),
        (
            json!({"type": "MAP_TRANSFORM", "input": 0, "output": 1, "internal_input_index": 4,
                "internal_output_index": 0, "map": 0, "size": 1, "default": [0.0]}),
            |e| matches!(e, E::InternalInputIndexOutOfBounds { index: 4 }),
        ),
        (
            json!({"type": "MAP_TRANSFORM", "input": 0, "output": 1, "internal_input_index": 0,
                "internal_output_index": 1, "map": 0, "size": 2, "default": [0.0, 0.0]}),
            |e| matches!(e, E::InternalOutputIndexOutOfBounds { .. }),
        ),
        (
            json!({"type": "ADD_ELEMENTWISE_BUFFERS", "input": [0], "output": 2}),
            |e| matches!(e, E::InsufficientInputBuffers),
        ),
        (
            json!({"type": "MULTIPLY_ELEMENTWISE_BUFFERS", "input": [0, 1], "output": 2}),
            |e| {
                matches!(
                    e,
                    E::InputBufferSizeMismatch {
                        index: 1,
                        actual_size: 2,
                        expected_size: 4
                    }
                )
            },
        ),
        (
            json!({"type": "ADD_BUFFER_HEADS", "input": [0, 1], "output": 1}),
            |e| matches!(e, E::InputBufferSizeMismatch { index: 0, .. }),
        ),
        (
            json!({"type": "MULTIPLY_BUFFER_HEADS", "input": [0], "output": 2}),
            |e| matches!(e, E::InsufficientInputBuffers),
        ),
        (
            json!({"type": "ATTENTION", "input": 1, "key": 0, "output": 2, "weights": 0}),
            |e| matches!(e, E::InputBufferSizeMismatch { index: 1, .. }),
        ),
        (
            json!({"type": "ATTENTION", "input": 0, "key": 1, "output": 0, "weights": 0}),
            |e| matches!(e, E::SameInputOutputIndexes { instruction_type } if instruction_type == "ATTENTION"),
        ),
        (
            json!({"type": "COPY_MASKED", "input": 0, "output": 0, "indexes": [1, 0]}),
            |e| matches!(e, E::SameInputOutputIndexes { instruction_type } if instruction_type == "COPY_MASKED"),
        ),
        (
            json!({"type": "REDUCE_SUM", "input": 0, "output": 1}),
            |e| {
                matches!(
                    e,
                    E::OutputBufferSizeMismatch {
                        index: 1,
                        actual_size: 2,
                        expected_size: 1
                    }
                )
            },
        ),
        (
            json!({"type": "DOT", "input": 0, "output": 0, "weights": 0}),
            |e| matches!(e, E::SameInputOutputIndexes { .. }),
        ),
        (
            json!({"type": "DOT", "input": 0, "output": 3, "weights": 0}),
            |e| matches!(e, E::BufferIndexOutOfBounds { .. }),
        ),
        (
            json!({"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0}),
            |e| matches!(e, E::WeightsIndexOutOfBounds { index: 0 }),
        ),
        (
            json!({"type": "LAYER_NORM", "input": 1, "output": 1, "gain": 0, "bias": 5,
                   "epsilon": 1e-5}),
            |e| matches!(e, E::ParametersIndexOutOfBounds { index: 5 }),
        ),
        (
            json!({"type": "LAYER_NORM", "input": 0, "output": 2, "gain": 0, "bias": 0,
                   "epsilon": 1e-5}),
            |e| {
                matches!(
                    e,
                    E::ParametersSizeMismatch {
                        params_size: 2,
                        layer_size: 4,
                        ..
                    }
                )
            },
        ),
        (
            json!({"type": "LAYER_NORM", "input": 0, "output": 1, "gain": 0, "bias": 0,
                   "epsilon": 1e-5}),
            |e| matches!(e, E::OutputBufferSizeMismatch { index: 1, .. }),
        ),
        (
            json!({"type": "LAYER_NORM", "input": 1, "output": 1, "gain": 0, "bias": 0,
                   "epsilon": -1.0}),
            |e| matches!(e, E::InvalidEpsilon { .. }),
        ),
        (
            json!({"type": "SEGMENT_FEATURES", "input": 0, "output": 1, "members": [1],
                   "rows": 4, "scanner": 0}),
            |e| {
                matches!(
                    e,
                    E::StatefulInstruction {
                        instruction_index: 0,
                        ..
                    }
                )
            },
        ),
    ];
    for (instruction, check) in cases {
        let err = model(
            json!({"instructions": [instruction], "parameters": [[1.0, 1.0]],
                               "maps": [{"1": [1.0]}]}),
        )
        .err()
        .unwrap_or_else(|| panic!("{instruction} accepted"));
        assert!(check(&err), "{instruction}: {err}");
    }
}

#[test]
fn rejects_malformed_map_rows_and_defaults() {
    let model = |width: usize, default: &[f32]| {
        InstructionModel::new(info(json!({
            "feature_size": 1, "buffer_sizes": [1, 2], "weights": [], "bias": [],
            "maps": [{"1": [2.0]}],
            "instructions": [{"type":"MAP_TRANSFORM", "input":0, "output":1, "map":0,
                "internal_input_index":0, "internal_output_index":0, "size":width, "default":default}]
        })))
    };
    assert!(matches!(
        model(0, &[]),
        Err(InstructionModelError::InvalidMapSize)
    ));
    assert!(matches!(
        model(1, &[]),
        Err(InstructionModelError::DefaultValuesSizeMismatch { .. })
    ));
    assert!(matches!(
        model(2, &[1.0, 2.0]),
        Err(InstructionModelError::MapValuesSizeMismatch { .. })
    ));

    let bad_key = InstructionModel::new(info(json!({
        "feature_size": 1, "buffer_sizes": [1, 1], "weights": [], "bias": [],
        "maps": [{"not_an_int": [2.0]}],
        "instructions": [{"type": "MAP_TRANSFORM", "input": 0, "output": 1, "map": 0,
            "internal_input_index": 0, "internal_output_index": 0, "size": 1, "default": [0.0]}]
    })));
    assert!(matches!(
        bad_key,
        Err(InstructionModelError::InvalidMapKey { map_index: 0, key }) if key == "not_an_int"
    ));
}
