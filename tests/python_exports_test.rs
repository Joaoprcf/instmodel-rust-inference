use instmodel_inference::errors::{BundleError, InstructionModelError as E};
use instmodel_inference::instruction_model_info::{
    InstructionInfo, SequenceInfo, ValidationFeatureSequence,
};
use instmodel_inference::{
    BundleInfo, BundleModel, InstructionModel, InstructionModelInfo, ModelBundle, SequenceModel,
};
use serde_json::json;

const TORCH: &[u8] = include_bytes!("fixtures/exports/torch.json");
const TF: &[u8] = include_bytes!("fixtures/exports/tf.json");

fn spec(name: &str) -> InstructionModelInfo {
    let mut bundle: BundleInfo = serde_json::from_slice(TORCH).unwrap();
    bundle.models.remove(name).unwrap()
}

fn sequence<'a>(bundle: &'a ModelBundle, name: &str) -> &'a SequenceModel {
    let Some(BundleModel::Sequence(model)) = bundle.get(name) else {
        panic!("missing sequence {name}");
    };
    model
}

fn assert_close(outputs: &[f32], expected: &[Vec<f32>]) {
    assert_eq!(outputs.len(), expected.iter().map(Vec::len).sum::<usize>());
    for (i, (a, b)) in outputs.iter().zip(expected.iter().flatten()).enumerate() {
        assert!((a - b).abs() <= 2e-5, "element {i}: got {a}, expected {b}");
    }
}

#[test]
fn pytorch_and_tensorflow_bundles_match_every_reference_row() {
    for (backend, json) in [("torch", TORCH), ("tf", TF)] {
        let wire: BundleInfo = serde_json::from_slice(json).unwrap();
        let bundle = ModelBundle::from_reader(json).unwrap();
        assert_eq!(bundle.metadata.as_ref().unwrap()["backend"], backend);
        assert_eq!(bundle.models().len(), 3);
        assert!(bundle.get("absent").is_none());
        let Some(BundleModel::Stateless(graph)) = bundle.get("graph") else {
            panic!("missing graph")
        };
        let graph_info = &wire.models["graph"];
        let cases = graph_info.validation_data.as_ref().unwrap();
        let clone = graph.try_clone().unwrap();
        for (x, y) in cases.inputs.iter().zip(&cases.expected_outputs) {
            let prediction = graph.predict(x).unwrap();
            assert_close(&prediction, std::slice::from_ref(y));
            assert_eq!(
                graph.output_slice("policy", &prediction),
                Some(&prediction[..3])
            );
            assert_eq!(
                clone.output_slice("value", &prediction),
                Some(&prediction[3..])
            );
            assert_eq!(graph_info.output_slice("value", y), Some(&y[3..]));
            assert_eq!(graph.output_slice("absent", y), None);
            assert_eq!(graph.output_slice("value", &y[..3]), None);
        }

        let model = sequence(&bundle, "features");
        assert_eq!(model.input_size(), Some(3));
        assert_eq!(model.output_size(), 2);
        assert_eq!(model.output_names().unwrap(), ["left", "right"]);
        assert!(model.vocabulary().is_empty());
        assert!(model.rolling());
        let case = &wire.models["features"]
            .validation_feature_sequences
            .as_ref()
            .unwrap()[0];
        let features = case.features.concat();
        let mut output = vec![0.0; model.output_size() * case.outputs.len()];
        let mut state = model.new_state();
        model
            .run_features(&mut state, &features, &mut output)
            .unwrap();
        assert_close(&output, &case.outputs);
        assert_eq!(state.position(), 3 * model.max_positions());
        let mut fed = model.new_state();
        model.feed_features(&mut fed, &features).unwrap();
        assert_eq!(state.to_bytes(), fed.to_bytes());

        let model = sequence(&bundle, "tokens");
        assert_eq!(model.input_size(), None);
        assert_eq!(model.vocab_size(), 3);
        assert_eq!(model.output_size(), 2);
        assert_eq!(model.output_names().unwrap(), ["0", "1"]);
        let case = &wire.models["tokens"].validation_sequences.as_ref().unwrap()[0];
        let mut state = model.new_state();
        model.run(&mut state, &case.tokens, &mut output).unwrap();
        assert_close(&output, &case.logits);
        let mut fed = model.new_state();
        model.feed(&mut fed, &case.tokens).unwrap();
        assert_eq!(state.to_bytes(), fed.to_bytes());
    }
}

#[test]
fn rolling_history_is_bounded_and_restorable_including_scanners() {
    let bundle = ModelBundle::from_slice(TORCH).unwrap();
    let model = sequence(&bundle, "tokens");
    let mut stream = model.new_state();
    let tokens = [2, 1, 1, 0, 2, 1, 0, 1, 1, 2, 1];
    model.feed(&mut stream, &tokens[..2]).unwrap();
    stream.truncate(1).unwrap();
    model.feed(&mut stream, &tokens[1..]).unwrap();
    let saved = stream.to_bytes();
    let mut restored = model.state_from_bytes(&saved).unwrap();
    let mut cloned = stream.clone();
    for token in tokens.into_iter().cycle().take(100) {
        let expected = model.step(&mut stream, token).unwrap();
        assert_eq!(model.step(&mut restored, token).unwrap(), expected);
        assert_eq!(model.step(&mut cloned, token).unwrap(), expected);
    }
    assert_eq!(stream.to_bytes().len(), saved.len());
    assert_eq!(restored.to_bytes(), stream.to_bytes());
    let pos = stream.position();
    stream.truncate(pos).unwrap();
    assert!(matches!(
        stream.truncate(pos - 1),
        Err(E::SequenceHistoryEvicted { .. })
    ));
    assert_eq!(restored.to_bytes(), stream.to_bytes());
    stream.truncate(0).unwrap();
    restored.reset();
    assert_eq!(restored.to_bytes(), model.new_state().to_bytes());
    for state in [&mut stream, &mut restored] {
        model.feed(state, &tokens).unwrap();
        assert_eq!(state.to_bytes(), saved);
    }
    assert!(model.state_from_bytes(&saved[..saved.len() - 1]).is_err());
    let mut exhausted = saved.clone();
    exhausted[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
    if usize::BITS == 64 {
        let mut state = model.state_from_bytes(&exhausted).unwrap();
        assert!(matches!(
            model.step(&mut state, 1),
            Err(E::SequenceFull { .. })
        ));
        assert_eq!(state.to_bytes(), exhausted);
    } else {
        assert!(model.state_from_bytes(&exhausted).is_err());
    }
}

#[test]
fn rejected_inputs_and_output_lengths_do_not_advance_the_stream() {
    let bundle = ModelBundle::from_slice(TF).unwrap();
    let model = sequence(&bundle, "features");
    let mut stream = model.new_state();
    model.feed_features(&mut stream, &[0.25; 21]).unwrap();
    let saved = stream.to_bytes();
    assert!(matches!(
        model.step(&mut stream, 0),
        Err(E::SequenceInputMode { .. })
    ));
    assert!(matches!(
        model.feed(&mut stream, &[]),
        Err(E::SequenceInputMode { .. })
    ));
    for row in [&[][..], &[1.0], &[1.0; 6]] {
        assert!(matches!(
            model.step_features(&mut stream, row),
            Err(E::SequenceInputSize { .. })
        ));
    }
    assert!(matches!(
        model.feed_features(&mut stream, &[1.0; 5]),
        Err(E::SequenceInputSize { .. })
    ));
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut rows = [0.0; 9];
        rows[7] = bad;
        assert!(matches!(
            model.feed_features(&mut stream, &rows),
            Err(E::NonFiniteSequenceInput { index: 7 })
        ));
    }
    assert!(matches!(
        model.run_features(&mut stream, &[1.0; 6], &mut [0.0; 2]),
        Err(E::SequenceOutputSize { .. })
    ));
    model.run_features(&mut stream, &[], &mut []).unwrap();
    let tokens = sequence(&bundle, "tokens");
    assert!(matches!(
        tokens.step(&mut stream, 0),
        Err(E::SequenceStateModelMismatch { .. })
    ));
    assert_eq!(stream.to_bytes(), saved);
    let mut token_stream = tokens.new_state();
    assert!(matches!(
        tokens.feed_features(&mut token_stream, &[]),
        Err(E::SequenceInputMode { .. })
    ));
    assert!(matches!(
        tokens.step_features(&mut token_stream, &[1.0]),
        Err(E::SequenceInputMode { .. })
    ));
    assert_eq!(token_stream.position(), 0);
}

fn change_windows(model: &mut InstructionModelInfo, windows: [Option<usize>; 2]) {
    for instruction in &mut model.instructions {
        if let InstructionInfo::CausalAttention(ca) = instruction {
            ca.window = windows[ca.slot];
        }
    }
}

#[test]
fn each_attention_slot_uses_its_own_window_and_defaults_to_capacity() {
    let mut spec = spec("features");
    let case = spec.validation_feature_sequences.take().unwrap().remove(0);
    let inputs = case.features.concat();
    for windows in [
        [None, None],
        [Some(3), Some(1)],
        [Some(1), None],
        [Some(3), Some(3)],
    ] {
        let mut bounded = spec.clone();
        let info = bounded.sequence.as_mut().unwrap();
        info.max_positions = case.features.len();
        info.rolling = false;
        change_windows(&mut bounded, windows.map(|w| w.or(Some(4))));
        let fixed = SequenceModel::new(bounded).unwrap();
        change_windows(&mut spec, windows);
        let streaming = SequenceModel::new(spec.clone()).unwrap();
        let mut a = fixed.new_state();
        let mut b = streaming.new_state();
        let mut reference = vec![0.0; 24];
        let mut actual = vec![0.0; 24];
        fixed.run_features(&mut a, &inputs, &mut reference).unwrap();
        streaming
            .run_features(&mut b, &inputs, &mut actual)
            .unwrap();
        for (x, y) in actual.iter().zip(&reference) {
            assert!((x - y).abs() < 2e-6, "windows {windows:?} {x} vs {y}");
        }
        let full = a.to_bytes();
        assert!(matches!(
            fixed.step_features(&mut a, &inputs[..3]),
            Err(E::SequenceFull { .. })
        ));
        assert_eq!(a.to_bytes(), full);
        a.truncate(6).unwrap();
        fixed.feed_features(&mut a, &inputs[18..]).unwrap();
        assert_eq!(a.to_bytes(), full);
        let mut resumed = streaming.state_from_bytes(&b.to_bytes()).unwrap();
        assert_eq!(
            streaming.step_features(&mut resumed, &inputs[..3]).unwrap(),
            streaming.step_features(&mut b, &inputs[..3]).unwrap()
        );
        if windows == [Some(3), Some(3)] {
            assert_close(&reference, &case.outputs);
        }
    }
}

#[test]
fn state_fingerprints_cover_input_mode_rolling_and_windows() {
    let mut model = spec("features");
    model.validation_feature_sequences = None;
    let original = SequenceModel::new(model.clone()).unwrap();
    let bytes = original.new_state().to_bytes();
    model.sequence.as_mut().unwrap().rolling = false;
    assert!(matches!(
        SequenceModel::new(model.clone())
            .unwrap()
            .state_from_bytes(&bytes),
        Err(E::SequenceStateModelMismatch { .. })
    ));
    model.sequence.as_mut().unwrap().rolling = true;
    change_windows(&mut model, [Some(2), Some(3)]);
    assert!(matches!(
        SequenceModel::new(model).unwrap().state_from_bytes(&bytes),
        Err(E::SequenceStateModelMismatch { .. })
    ));
    let mut one: InstructionModelInfo = serde_json::from_value(json!({
        "feature_size":1, "format_version":2, "buffer_sizes":[1,1],
        "weights": [], "bias": [], "instructions":[{"type":"COPY", "input":0, "output":1, "internal_index":0}],
        "sequence":{"max_positions":3, "vocabulary":["a"]}
    })).unwrap();
    let bytes = SequenceModel::new(one.clone())
        .unwrap()
        .new_state()
        .to_bytes();
    let seq = one.sequence.as_mut().unwrap();
    seq.vocabulary.clear();
    seq.input_size = Some(1);
    assert!(matches!(
        SequenceModel::new(one).unwrap().state_from_bytes(&bytes),
        Err(E::SequenceStateModelMismatch { .. })
    ));
}

#[test]
fn rolling_batches_restore_evicted_keys_and_scanners_after_late_embedding_failure() {
    let model: InstructionModelInfo = serde_json::from_value(json!({
        "feature_size":1, "format_version":2, "buffer_sizes":[1,2,3,1,3],
        "instructions":[
            {"type":"SEGMENT_FEATURES","input":0,"output":1,"scanner":0,"rows":4,"members":[1]},
            {"type":"DOT","input":0,"output":2,"weights":0},
            {"type":"CAUSAL_ATTENTION","input":2,"output":3,"heads":1,"kv_heads":1,"slot":0},
            {"type":"EMBEDDING","input":0,"output":4,"weights":1}
        ],
        "weights":[[[1.0],[0.0],[1.0]],[[1.0,2.0,3.0],[0.0,1.0,2.0]]],
        "bias":[[0.0,0.0,0.0],[0.0,0.0]],
        "sequence":{"vocabulary":["a","b","c"], "max_positions":2,"rolling":true,"scanners":1,
            "kv_slots":[{"heads":1,"kv_heads":1,"head_dim":1}]}
    }))
    .unwrap();
    let model = SequenceModel::new(model).unwrap();
    for n in 0..7 {
        let mut state = model.new_state();
        model.feed(&mut state, &vec![1; n]).unwrap();
        let saved = state.to_bytes();
        assert!(matches!(
            model.feed(&mut state, &[0, 0, 1, 0, 2]),
            Err(E::EmbeddingIdOutOfRange { .. })
        ));
        assert_eq!(state.to_bytes(), saved);
        assert!(matches!(
            model.step(&mut state, 2),
            Err(E::EmbeddingIdOutOfRange { .. })
        ));
        assert_eq!(state.to_bytes(), saved);
        assert!(matches!(
            model.run(&mut state, &[0, 2], &mut [0.0; 6]),
            Err(E::EmbeddingIdOutOfRange { .. })
        ));
        assert_eq!(state.to_bytes(), saved);
        assert!(matches!(
            model.feed(&mut state, &[0, 3]),
            Err(E::TokenOutOfVocabulary { .. })
        ));
        assert_eq!(state.to_bytes(), saved);
        assert!(matches!(
            model.predict_tokens(&mut state, &[0, 0, 1, 2]),
            Err(E::EmbeddingIdOutOfRange { .. })
        ));
        assert_eq!(state.to_bytes(), saved);
    }

    // Non-rolling model also preserves state when predict_tokens fails mid-sequence.
    let mut fixed_info: InstructionModelInfo = serde_json::from_value(json!({
        "feature_size":1, "format_version":2, "buffer_sizes":[1,2,3,1,3],
        "instructions":[
            {"type":"SEGMENT_FEATURES","input":0,"output":1,"scanner":0,"rows":4,"members":[1]},
            {"type":"DOT","input":0,"output":2,"weights":0},
            {"type":"CAUSAL_ATTENTION","input":2,"output":3,"heads":1,"kv_heads":1,"slot":0},
            {"type":"EMBEDDING","input":0,"output":4,"weights":1}
        ],
        "weights":[[[1.0],[0.0],[1.0]],[[1.0,2.0,3.0],[0.0,1.0,2.0]]],
        "bias":[[0.0,0.0,0.0],[0.0,0.0]],
        "sequence":{"vocabulary":["a","b","c"], "max_positions":4,"rolling":false,"scanners":1,
            "kv_slots":[{"heads":1,"kv_heads":1,"head_dim":1}]}
    }))
    .unwrap();
    fixed_info.sequence.as_mut().unwrap().rolling = false;
    let fixed = SequenceModel::new(fixed_info).unwrap();
    let mut state = fixed.new_state();
    fixed.feed(&mut state, &[1, 0]).unwrap();
    let saved = state.to_bytes();
    assert!(matches!(
        fixed.predict_tokens(&mut state, &[0, 1, 2]),
        Err(E::EmbeddingIdOutOfRange { .. })
    ));
    assert_eq!(state.to_bytes(), saved);
    assert!(matches!(
        fixed.predict_tokens(&mut state, &[]),
        Err(E::SequenceInputSize {
            expected: 1,
            provided: 0
        })
    ));
    assert_eq!(state.to_bytes(), saved);
    assert!(matches!(
        fixed.predict_tokens(&mut state, &[0, 0, 0, 0, 0]),
        Err(E::SequenceFull { max_positions: 4 })
    ));
    assert_eq!(state.to_bytes(), saved);
    // Valid one-shot call succeeds even when state is already full, because it resets first.
    fixed.feed(&mut state, &[1, 1]).unwrap();
    assert_eq!(state.position(), 4);
    let one_shot = fixed
        .predict_tokens(&mut state, &[1, 0, 1])
        .unwrap()
        .to_vec();
    let mut ref_state = fixed.new_state();
    fixed.feed(&mut ref_state, &[1, 0]).unwrap();
    let expected = fixed.step(&mut ref_state, 1).unwrap();
    assert_eq!(one_shot, expected);
}

#[test]
fn one_shot_predict_tokens_and_features_match_feed_then_step() {
    for backend in [TF, TORCH] {
        let bundle = ModelBundle::from_slice(backend).unwrap();
        let Some(BundleModel::Sequence(features)) = bundle.get("features") else {
            panic!("expected features")
        };
        let Some(BundleModel::Sequence(tokens)) = bundle.get("tokens") else {
            panic!("expected tokens")
        };

        let frames = [0.1f32, -0.2, 0.3, 0.4, 0.5, -0.6, -0.1, 0.2, 0.8];
        let mut s_one = features.new_state();
        features
            .step_features(&mut s_one, &[9.0, 9.0, 9.0])
            .unwrap();
        let got_feat = features
            .predict_features(&mut s_one, &frames)
            .unwrap()
            .to_vec();
        let mut s_ref = features.new_state();
        features.feed_features(&mut s_ref, &frames[..6]).unwrap();
        let exp_feat = features.step_features(&mut s_ref, &frames[6..]).unwrap();
        assert_eq!(got_feat, exp_feat);
        assert_eq!(s_one.position(), 3);
        assert!(matches!(
            features.predict_features(&mut s_one, &[]),
            Err(E::SequenceInputSize {
                expected: 3,
                provided: 0
            })
        ));
        assert_eq!(s_one.position(), 3);

        let toks = [1u32, 2, 0, 1, 2];
        let mut t_one = tokens.new_state();
        tokens.step(&mut t_one, 0).unwrap();
        let got_tok = tokens.predict_tokens(&mut t_one, &toks).unwrap().to_vec();
        let mut t_ref = tokens.new_state();
        tokens.feed(&mut t_ref, &toks[..4]).unwrap();
        let exp_tok = tokens.step(&mut t_ref, toks[4]).unwrap();
        assert_eq!(got_tok, exp_tok);
        assert_eq!(t_one.position(), 5);
    }
}

#[test]
fn predict_features_rolls_back_on_mid_sequence_error() {
    for rolling in [false, true] {
        let info: InstructionModelInfo = serde_json::from_value(json!({
            "feature_size": 2,
            "format_version": 2,
            "buffer_sizes": [2, 3, 1, 2],
            "instructions": [
                {"type": "DOT", "input": 0, "output": 1, "weights": 0},
                {"type": "CAUSAL_ATTENTION", "input": 1, "output": 2, "heads": 1, "kv_heads": 1, "slot": 0},
                {"type": "EMBEDDING", "input": 0, "internal_input_index": 0, "output": 3, "weights": 1}
            ],
            "weights": [
                [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
                [[1.0, 2.0], [3.0, 4.0]]
            ],
            "bias": [[0.0, 0.0, 0.0], [0.0, 0.0]],
            "sequence": {
                "input_size": 2,
                "max_positions": 4,
                "rolling": rolling,
                "kv_slots": [{"heads": 1, "kv_heads": 1, "head_dim": 1}]
            }
        }))
        .unwrap();
        let model = SequenceModel::new(info).unwrap();

        // Non-empty state: row 0 and row 1 advance the cache, row 2 fails out-of-range embedding.
        let mut state = model.new_state();
        model
            .feed_features(&mut state, &[0.0, 1.0, 1.0, 2.0])
            .unwrap();
        let saved = state.to_bytes();
        let mut clone = model.state_from_bytes(&saved).unwrap();
        assert!(matches!(
            model.predict_features(&mut state, &[0.0, 0.5, 1.0, -0.5, 5.0, 0.2]),
            Err(E::EmbeddingIdOutOfRange { value, rows: 2 }) if value == 5.0
        ));
        assert_eq!(state.to_bytes(), saved, "rolling={rolling}");
        assert_eq!(
            model.step_features(&mut state, &[1.0, 0.25]).unwrap(),
            model.step_features(&mut clone, &[1.0, 0.25]).unwrap(),
            "rolling={rolling}"
        );

        // Empty state: mid-sequence failure leaves state cleanly reset to position 0.
        let mut empty = model.new_state();
        let empty_saved = empty.to_bytes();
        assert!(matches!(
            model.predict_features(&mut empty, &[0.0, 0.5, -2.0, 0.5]),
            Err(E::EmbeddingIdOutOfRange { rows: 2, .. })
        ));
        assert_eq!(empty.to_bytes(), empty_saved, "empty rolling={rolling}");
    }
}

#[test]
fn malformed_metadata_and_validation_rows_are_rejected() {
    for window in [0, 5, usize::MAX] {
        let mut info = spec("features");
        change_windows(&mut info, [Some(window), None]);
        assert!(matches!(
            SequenceModel::new(info),
            Err(E::InvalidSequenceInfo { .. })
        ));
    }
    for edit in [
        |s: &mut SequenceInfo| s.input_size = Some(2),
        |s: &mut SequenceInfo| s.output_names = Some(vec!["wrong".into()]),
        |s: &mut SequenceInfo| s.vocabulary.push("mixed".into()),
        |s: &mut SequenceInfo| s.config["output_size"] = json!(1),
        |s: &mut SequenceInfo| s.scanners = usize::MAX,
    ] {
        let mut info = spec("features");
        edit(info.sequence.as_mut().unwrap());
        assert!(matches!(
            SequenceModel::new(info),
            Err(E::InvalidSequenceInfo { .. })
        ));
    }
    for edit in [
        |v: &mut ValidationFeatureSequence| v.outputs[0].clear(),
        |v: &mut ValidationFeatureSequence| v.outputs.clear(),
        |v: &mut ValidationFeatureSequence| {
            v.outputs.clear();
            v.features.clear();
        },
    ] {
        let mut info = spec("features");
        edit(&mut info.validation_feature_sequences.as_mut().unwrap()[0]);
        assert!(matches!(
            SequenceModel::new(info),
            Err(E::ValidationSequenceShape { .. })
        ));
    }
    for bad in [f32::NAN, f32::INFINITY, 1e9] {
        let mut info = spec("features");
        info.validation_feature_sequences.as_mut().unwrap()[0].outputs[6][0] = bad;
        assert!(matches!(
            SequenceModel::new(info),
            Err(E::SequenceValidationMismatch { position: 6, .. })
        ));
    }
    let mut mixed = spec("tokens");
    mixed.validation_feature_sequences = spec("features").validation_feature_sequences;
    assert!(matches!(
        SequenceModel::new(mixed),
        Err(E::SequenceInputMode { .. })
    ));
}

#[test]
fn close_regression_outputs_do_not_require_a_matching_argmax() {
    let mut info: InstructionModelInfo = serde_json::from_value(json!({
        "feature_size":1,"format_version":2,"buffer_sizes":[1,2],
        "instructions":[{"type":"DOT","input":0,"output":1,"weights":0}],
        "weights":[[[0.0],[0.0]]],"bias":[[0.0001,0.0]],
        "sequence":{"vocabulary":["x","y"],"output_names":["a","b"],"max_positions":1,"config":{"output_size":2}},
        "validation_sequences":[{"tokens":[0],"logits":[[0.0,0.0001]]}]
    })).unwrap();
    assert!(SequenceModel::new(info.clone()).is_ok());
    info.sequence.as_mut().unwrap().config["output_size"] = json!(null);
    assert!(matches!(
        SequenceModel::new(info),
        Err(E::SequenceValidationMismatch { .. })
    ));
}

#[test]
fn malformed_bundles_identify_the_failing_model() {
    let mut wire: BundleInfo = serde_json::from_slice(TF).unwrap();
    wire.models.get_mut("features").unwrap().weights[0][0][0] += 10.0;
    assert!(
        matches!(ModelBundle::new(wire.clone()), Err(BundleError::Model{name,source:E::SequenceValidationMismatch{..}}) if name=="features")
    );
    wire.models.clear();
    assert!(matches!(
        ModelBundle::new(wire.clone()),
        Err(BundleError::Empty)
    ));
    wire.models.insert(String::new(), spec("graph"));
    assert!(matches!(
        ModelBundle::new(wire.clone()),
        Err(BundleError::EmptyName)
    ));
    wire.format = "unknown".into();
    assert!(matches!(
        ModelBundle::new(wire),
        Err(BundleError::Format { .. })
    ));
    assert!(matches!(
        ModelBundle::from_slice(br#"{"format": "instmodel-bundle-v1","models":{},"metadata":5}"#),
        Err(BundleError::Json(_))
    ));
}

#[test]
fn invalid_output_spans_cannot_escape_the_last_buffer() {
    for (name, span) in [
        ("", [0, 1]),
        ("a", [1, 0]),
        ("a", [2, 3]),
        ("a", [usize::MAX, 1]),
    ] {
        let mut graph = spec("graph");
        graph
            .output_slices
            .as_mut()
            .unwrap()
            .insert(name.into(), span);
        assert!(matches!(
            InstructionModel::new(graph),
            Err(E::InvalidOutputSlice { .. })
        ));
    }
    let mut info = spec("features");
    info.output_slices = Some([("pair".into(), [0, 2])].into());
    let model = SequenceModel::new(info).unwrap();
    let mut state = model.new_state();
    let output = model.step_features(&mut state, &[1.0; 3]).unwrap();
    assert_eq!(model.output_slice("pair", output), Some(output));
}

#[test]
fn rust_and_python_graphs_use_the_same_table_and_named_head_layout() {
    use instmodel_inference::{Constant, Graph, ParamLayout};
    for backend in [TF, TORCH] {
        let wire: BundleInfo = serde_json::from_slice(backend).unwrap();
        let exported = &wire.models["graph"];
        let params = exported.parameters.as_ref().unwrap();
        let graph = Graph::new();
        let input = graph.input(2, Some(vec!["ids[2]".into()]));
        let table = graph.embedding(&input, 4, 3, 1);
        let norm = graph.layer_norm(
            &table,
            Constant::PerElement(params[0].clone()),
            Constant::PerElement(params[1].clone()),
            1e-5,
        );
        let value = graph.dense(&norm, 1, None);
        let named = graph
            .named_model(vec![&input], &[("policy", &norm), ("value", &value)])
            .unwrap();
        assert_eq!(
            named.weights_map().unwrap(),
            ParamLayout::from_info(exported).unwrap()
        );
        let info = named
            .compile(&ParamLayout::flatten_from_info(exported))
            .unwrap();
        assert_eq!(info.feature_size, Some(2));
        assert_eq!(info.features.as_ref().unwrap(), &["ids[2]"]);
        assert_eq!(info.output_slices, exported.output_slices);
        let round_trip = serde_json::from_slice(&serde_json::to_vec(&info).unwrap()).unwrap();
        let model = InstructionModel::new(round_trip).unwrap();
        let reference = exported.validation_data.as_ref().unwrap();
        for (x, y) in reference.inputs.iter().zip(&reference.expected_outputs) {
            assert_close(&model.predict(x).unwrap(), std::slice::from_ref(y));
        }
    }
}

#[test]
fn restores_a_scanned_token_stream_written_by_version_1_3_1() {
    let info = serde_json::from_slice(include_bytes!("fixtures/sequence/features.json")).unwrap();
    let model = SequenceModel::new(info).unwrap();
    let saved = include_bytes!("fixtures/sequence/features-1.3.1.imsq");
    let mut restored = model.state_from_bytes(saved).unwrap();
    assert_eq!(restored.position(), 3);
    assert_eq!(restored.to_bytes(), *saved);
    let mut fresh = model.new_state();
    model.feed(&mut fresh, &[1, 2, 3]).unwrap();
    let expected = model.step(&mut fresh, 0).unwrap();
    let actual = model.step(&mut restored, 0).unwrap();
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 1e-4);
    }
}

#[test]
fn memory_limits_account_for_the_retained_window() {
    let mut info = spec("features");
    info.sequence.as_mut().unwrap().max_positions = 1 << 29;
    let model = SequenceModel::new(info.clone()).unwrap();
    let mut stream = model.new_state();
    model.feed_features(&mut stream, &[0.5; 60]).unwrap();
    assert!(stream.to_bytes().len() < 512);
    info.sequence.as_mut().unwrap().rolling = false;
    assert!(matches!(
        SequenceModel::new(info),
        Err(E::InvalidSequenceInfo { .. })
    ));
}

#[test]
fn round_trips_rust_specs_and_builder_extensions_in_a_bundle() {
    use instmodel_inference::instruction_model_info::CopyInstructionInfo;
    let input = InstructionModelInfo::builder()
        .feature_size(2)
        .computation_buffer_sizes(vec![2, 2])
        .format_version(2)
        .sequence(SequenceInfo {
            input_size: Some(2),
            max_positions: 1,
            rolling: true,
            ..Default::default()
        })
        .instructions(vec![InstructionInfo::Copy(CopyInstructionInfo {
            input: 0,
            output: 1,
            internal_index: 0,
        })])
        .output_slices([("tail".into(), [1, 1])].into())
        .validation_feature_sequences(vec![ValidationFeatureSequence {
            features: vec![vec![2.0, 3.0]],
            outputs: vec![vec![2.0, 3.0]],
        }])
        .build()
        .unwrap();
    let bundle = BundleInfo::new([("stream".into(), input)].into());
    let json = serde_json::to_value(&bundle).unwrap();
    let spec = &json["models"]["stream"];
    assert_eq!(spec["feature_size"], 2);
    assert!(spec["sequence"].get("vocabulary").is_none());
    assert!(spec.get("validation_sequences").is_none());
    let bundle = ModelBundle::from_slice(&serde_json::to_vec(&bundle).unwrap()).unwrap();
    let model = sequence(&bundle, "stream");
    let mut state = model.new_state();
    let row = model.step_features(&mut state, &[4.0, 5.0]).unwrap();
    assert_eq!(model.output_slice("tail", row), Some([5.0].as_slice()));
}

#[test]
fn present_extensions_require_valid_json_types() {
    let exported = serde_json::to_value(spec("features")).unwrap();
    for field in ["input_size", "rolling", "output_names"] {
        let mut bad = exported.clone();
        bad["sequence"][field] = json!(null);
        assert!(
            serde_json::from_value::<InstructionModelInfo>(bad).is_err(),
            "{field}"
        );
    }
    for value in [json!(false), json!(-1), json!(1.5), json!(null)] {
        let mut bad = exported.clone();
        let attention = bad["instructions"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|i| i["type"] == "CAUSAL_ATTENTION")
            .unwrap();
        attention["window"] = value;
        assert!(serde_json::from_value::<InstructionModelInfo>(bad).is_err());
    }
}

#[test]
fn custom_token_width_can_be_declared_without_names() {
    let mut info = spec("tokens");
    info.sequence.as_mut().unwrap().output_names = None;
    let model = SequenceModel::new(info).unwrap();
    assert_eq!(model.output_size(), 2);
    assert_eq!(model.vocab_size(), 3);
    assert_eq!(model.output_names(), None);
}

#[test]
fn partial_graph_heads_are_independent_across_reused_sample_buffers() {
    use instmodel_inference::PredictConfig;
    let info = serde_json::from_value(json!({
        "feature_size":1,"buffer_sizes":[1,2],"weights":[],"bias":[],
        "instructions":[
            {"type":"COPY","input":0,"output":1,"internal_index":0},
            {"type":"ACTIVATION","input":1,"activation":"SIGMOID"}
        ],
        "output_slices":{"score":[0,1],"other":[1,1]}
    }))
    .unwrap();
    let model = InstructionModel::new(info).unwrap();
    let batch = model
        .predict_parallel(&[1.0, 2.0], PredictConfig::new().with_threads(1))
        .unwrap();
    for index in 0..2 {
        assert_eq!(
            model.output_slice("other", batch.get_result(index).unwrap()),
            Some([0.5].as_slice())
        );
    }
    let mut dirty = [1.0, 2.0, 3.0];
    model
        .try_clone()
        .unwrap()
        .predict_with_buffer(&mut dirty)
        .unwrap();
    assert_eq!(dirty[2], 0.5);
}
