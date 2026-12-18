//! `SequenceModel::step` must not allocate once the state exists. This binary counts the
//! allocations made by the test thread through a wrapping global allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

use instmodel_inference::{InstructionModelInfo, SequenceModel};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards every call to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

#[test]
fn stepping_does_not_allocate() {
    for name in ["graph-w20", "looped-w28"] {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/sequence")
            .join(format!("{name}.json"));
        let text = std::fs::read_to_string(path).unwrap();
        let info: InstructionModelInfo = serde_json::from_str(&text).unwrap();
        let tokens = info.validation_sequences.as_ref().unwrap()[0]
            .tokens
            .clone();
        let model = SequenceModel::new(info).unwrap();
        let mut state = model.new_state();

        let before = ALLOCATIONS.with(Cell::get);
        assert!(
            before > 0,
            "the counter sees the allocations made while loading"
        );
        let mut checksum = 0.0f32;
        for &token in &tokens {
            checksum += model.step(&mut state, token).unwrap()[0];
        }
        state.truncate(10).unwrap();
        model
            .feed(&mut state, &tokens[10..tokens.len() - 1])
            .unwrap();
        checksum += model.step(&mut state, *tokens.last().unwrap()).unwrap()[0];
        let allocations = ALLOCATIONS.with(Cell::get) - before;
        assert_eq!(allocations, 0, "{name}: {} tokens", tokens.len());
        assert!(checksum.is_finite());
    }
}

#[test]
fn rolling_token_and_feature_paths_do_not_allocate() {
    use instmodel_inference::{BundleModel, ModelBundle};
    let bundle = ModelBundle::from_slice(include_bytes!("fixtures/exports/tf.json")).unwrap();
    let Some(BundleModel::Sequence(features)) = bundle.get("features") else {
        panic!("expected features")
    };
    let Some(BundleModel::Sequence(tokens)) = bundle.get("tokens") else {
        panic!("expected tokens")
    };
    let mut a = features.new_state();
    let mut b = tokens.new_state();
    let mut output = [0.0; 8];
    let before = ALLOCATIONS.with(Cell::get);
    for _ in 0..10 {
        features.step_features(&mut a, &[0.1; 3]).unwrap();
        features
            .run_features(&mut a, &[0.2; 12], &mut output)
            .unwrap();
        features.feed_features(&mut a, &[0.3; 12]).unwrap();
        tokens.step(&mut b, 0).unwrap();
        tokens.run(&mut b, &[1, 2, 1, 0], &mut output).unwrap();
        tokens.feed(&mut b, &[2, 1, 0, 1]).unwrap();
    }
    assert_eq!(ALLOCATIONS.with(Cell::get) - before, 0);
    assert_eq!((a.position(), b.position()), (90, 90));
}

#[test]
fn predict_into_and_one_shot_sequence_paths_do_not_allocate() {
    use instmodel_inference::{BundleModel, ModelBundle};

    let bundle = ModelBundle::from_slice(include_bytes!("fixtures/exports/torch.json")).unwrap();
    let Some(BundleModel::Stateless(graph)) = bundle.get("graph") else {
        panic!("expected graph")
    };
    let Some(BundleModel::Sequence(features)) = bundle.get("features") else {
        panic!("expected features")
    };
    let Some(BundleModel::Sequence(tokens)) = bundle.get("tokens") else {
        panic!("expected tokens")
    };

    let mut scratch = vec![f32::NAN; graph.required_memory()];
    let mut feat_state = features.new_state();
    let mut tok_state = tokens.new_state();

    let before = ALLOCATIONS.with(Cell::get);
    let mut sum = 0.0f32;
    for _ in 0..20 {
        let y = graph.predict_into(&[0.0, 2.0], &mut scratch).unwrap();
        sum += y[0];
        let fy = features
            .predict_features(&mut feat_state, &[0.1, -0.2, 0.3, 0.4, 0.5, -0.1])
            .unwrap();
        sum += fy[0];
        let ty = tokens
            .predict_tokens(&mut tok_state, &[1, 2, 0, 1])
            .unwrap();
        sum += ty[0];
    }
    assert_eq!(ALLOCATIONS.with(Cell::get) - before, 0);
    assert!(sum.is_finite());
    assert_eq!((feat_state.position(), tok_state.position()), (2, 4));
}
