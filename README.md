# instmodel-rust-inference

This repo is meant to be used with coding agents, not read manually: point your agent at the
crate docs (`cargo doc --open`) and the tests, which are the authoritative reference.

Run neural networks exported as instmodel JSON (from `instmodel` / `instmodel-rust`) with a
small, validated, allocation-free CPU engine (SIMD dense layers, multi-threaded batches), or
author them in Rust with a weightless graph DSL, mutate weights in place for evolution
strategies, and evaluate whole populations on the GPU via WGSL/wgpu (`gpu-runtime` feature).
The flat parameter order is documented once, on `ParamLayout`.

## Install

```bash
cargo add instmodel_inference                          # CPU, graph DSL, ES, WGSL generation
cargo add instmodel_inference --features gpu-runtime   # + wgpu evaluation host
```

## Example

```rust
use instmodel_inference::{InstructionModel, InstructionModelInfo};

let info: InstructionModelInfo = serde_json::from_str(r#"{
    "feature_size": 2,
    "buffer_sizes": [2, 1],
    "instructions": [{"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "SIGMOID"}],
    "weights": [[[0.5, -0.25]]],
    "bias": [[0.1]]
}"#)?;
let model = InstructionModel::new(info)?;   // validates every index/size up front
let y = model.predict(&[1.0, 2.0])?;        // output = last buffer
// Zero-alloc hot loop: model.predict_into(&[1.0, 2.0], &mut scratch)?
// Flat binary load: InstructionModel::from_topology_and_theta(topology, &theta)?
```

## Named outputs and bundles

PyTorch and TensorFlow exports use the same JSON format. A graph may contain
`EMBEDDING`, `LAYER_NORM` and named outputs. Use `model.output_slice("value", &row)`
to borrow a head from one prediction. The offsets follow the order in which the
heads were declared. The Rust equivalents are `Graph::embedding`, `Graph::layer_norm`
and `Graph::named_model`. An input named `position[3]` occupies three columns.

`ModelBundle` loads an `instmodel-bundle-v1` file from Python's `save_bundle`.
Construction validates every model and replays its reference predictions.
Use `BundleInfo` with serde to assemble or serialize a bundle.

```rust
use instmodel_inference::{BundleModel, ModelBundle};

let bytes = std::fs::read("bundle.json")?;
let bundle = ModelBundle::from_slice(&bytes)?;
if let Some(BundleModel::Stateless(graph)) = bundle.get("graph") {
    let output = graph.predict(&[0.0, 1.0])?;
    if let Some(value) = graph.output_slice("value", &output) {
        println!("{value:?}");
    }
}
```

## Sequence models

A format-2 `SequenceModel` is immutable. Keep one `SequenceState` per stream.
`step` returns the current token's output, `run` writes every output into caller
storage, `feed` advances the stream without computing unused tail layers, and
`predict_tokens`/`predict_features` reset, feed the prefix, and return the final output.
Only token-generation models interpret the readout as next-token logits.

```rust
use instmodel_inference::{InstructionModelInfo, SequenceModel, argmax_allowed};

let info: InstructionModelInfo = serde_json::from_str(&std::fs::read_to_string("model.json")?)?;
let model = SequenceModel::new(info)?;      // validates, replays validation_sequences
let mut state = model.new_state();
let mut token = 3;
for _ in 0..10 {
    let logits = model.step(&mut state, token)?; // next-token logits
    token = argmax_allowed(logits, &[0, 1, 2]).unwrap_or(0);
}
let saved = state.to_bytes();
let restored = model.state_from_bytes(&saved)?; // continues bit-identically
```

For continuous models, `input_size()` returns the width of one feature vector.
Use `step_features` for one row or pass consecutive rows to `run_features` or
`feed_features`. The output width is `output_size()` for either input mode.
Optional `output_names()` label individual columns.

```rust
use instmodel_inference::{BundleModel, ModelBundle};

let bundle = ModelBundle::from_slice(&std::fs::read("bundle.json")?)?;
if let Some(BundleModel::Sequence(model)) = bundle.get("features") {
    let mut state = model.new_state();
    let rows = [0.1, 0.2, -0.5, 0.3, 0.0, 1.0];
    let mut outputs = vec![0.0; 2 * model.output_size()];
    model.run_features(&mut state, &rows, &mut outputs)?;
    let next = model.step_features(&mut state, &[0.4, 0.2, 0.1])?;
    println!("{next:?}");
}
```

Each attention window includes the current step. Fixed streams stop at
`max_positions`. Rolling streams retain each layer's window, defaulting to
`max_positions`, and keep an absolute position. After eviction, `truncate`
accepts only zero or the current position. Clone a state or save it with
`to_bytes` before a branch that may need the discarded history.

Steps and batches allocate no memory after state construction. On error the
stream can resume from its original position. Discard any partial batch output.
The sequence executor runs on CPU; `EMBEDDING` and `LAYER_NORM` also run on GPU
(GPU `EMBEDDING` clamps out-of-range or non-finite ids into `0..rows` rather than erroring).
`cargo run --release --bin sequence_benchmark` reports microseconds per token.

For Rust struct literals, use `..Default::default()` for omitted optional fields
of `InstructionModelInfo`, `SequenceInfo` and `CausalAttentionInstructionInfo`.

## License

MIT
