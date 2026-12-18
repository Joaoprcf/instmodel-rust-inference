use super::*;
use crate::activation::Activation;
use crate::graph::Graph;

#[test]
fn single_consumer_in_place_op_fuses_onto_producer_buffer() {
    let graph = Graph::new();
    let x = graph.input(3, None);
    let hidden = graph.dense(&x, 4, Some(Activation::Relu));
    let squashed = graph.activation(&hidden, Activation::Tanh);
    let y = graph.dense(&squashed, 2, None);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    assert_eq!(plan.buffer_sizes, vec![3, 4, 2]);
    assert_eq!(plan.instructions.len(), 3);
    assert!(matches!(
        &plan.instructions[1],
        InstructionInfo::Activation(info) if info.input == 1
    ));
}

#[test]
fn fan_out_in_place_op_copies_before_mutating() {
    let graph = Graph::new();
    let x = graph.input(2, None);
    let hidden = graph.dense(&x, 2, None);
    let squashed = graph.activation(&hidden, Activation::Tanh);
    let y = graph.add(&[&hidden, &squashed]);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    assert_eq!(plan.buffer_sizes, vec![2, 2, 2, 2]);
    assert!(matches!(
        &plan.instructions[1],
        InstructionInfo::Copy(info) if info.input == 1 && info.output == 2
    ));
    assert!(matches!(
        &plan.instructions[2],
        InstructionInfo::Activation(info) if info.input == 2
    ));
    assert!(matches!(
        &plan.instructions[3],
        InstructionInfo::ElemWiseBuffersAdd(info) if info.input == vec![1, 2] && info.output == 3
    ));
}

#[test]
fn in_place_output_is_materialized_into_a_fresh_last_buffer() {
    let graph = Graph::new();
    let x = graph.input(2, None);
    let hidden = graph.dense(&x, 3, None);
    let y = graph.activation(&hidden, Activation::Sigmoid);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    assert_eq!(plan.buffer_sizes, vec![2, 3, 3]);
    assert!(matches!(
        &plan.instructions[1],
        InstructionInfo::Copy(info) if info.input == 1 && info.output == 2
    ));
    assert!(matches!(
        &plan.instructions[2],
        InstructionInfo::Activation(info) if info.input == 2
    ));
}

#[test]
fn in_place_op_on_declared_input_copies_first() {
    let graph = Graph::new();
    let x = graph.input(2, None);
    let shifted = graph.add_const(&x, Constant::Scalar(1.0));
    let y = graph.dense(&shifted, 1, None);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    assert_eq!(plan.buffer_sizes, vec![2, 2, 1]);
    assert!(matches!(
        &plan.instructions[0],
        InstructionInfo::Copy(info) if info.input == 0 && info.output == 1
    ));
    assert!(matches!(
        &plan.instructions[1],
        InstructionInfo::ElemWiseAdd(info) if info.input == 1
    ));
}

#[test]
fn chained_in_place_ops_fuse_into_one_buffer() {
    let graph = Graph::new();
    let x = graph.input(3, None);
    let normalized = graph.normalize(&x, vec![1.0, 2.0, 3.0], vec![2.0, 4.0, 8.0]);
    let y = graph.dense(&normalized, 1, None);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    // Copy(x → 1), AddConst(1), MulConst(1), Dot(1 → 2).
    assert_eq!(plan.buffer_sizes, vec![3, 3, 1]);
    assert_eq!(plan.instructions.len(), 4);
    assert!(matches!(
        &plan.instructions[2],
        InstructionInfo::ElemWiseMul(info) if info.input == 1
    ));
    assert_eq!(
        plan.parameters,
        vec![vec![-1.0, -2.0, -3.0], vec![0.5, 0.25, 0.125],]
    );
}

#[test]
fn input_passthrough_output_gets_a_trailing_copy() {
    let graph = Graph::new();
    let x = graph.input(3, None);
    let plan = plan(&graph.model(vec![&x], &x)).unwrap();

    assert_eq!(plan.buffer_sizes, vec![3, 3]);
    assert!(matches!(
        &plan.instructions[0],
        InstructionInfo::Copy(info) if info.input == 0 && info.output == 1
    ));
}

#[test]
fn fan_out_diamond_compiles_shared_node_once() {
    let graph = Graph::new();
    let x = graph.input(4, None);
    let shared = graph.dense(&x, 3, Some(Activation::Relu));
    let left = graph.dense(&shared, 2, None);
    let right = graph.dense(&shared, 2, None);
    let y = graph.add(&[&left, &right]);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    // shared emitted once: input, shared, left, right, add.
    assert_eq!(plan.buffer_sizes, vec![4, 3, 2, 2, 2]);
    let dot_count = plan
        .instructions
        .iter()
        .filter(|instruction| matches!(instruction, InstructionInfo::Dot(_)))
        .count();
    assert_eq!(dot_count, 3);
}

#[test]
fn deep_chain_plans_iteratively_without_stack_overflow() {
    let graph = Graph::new();
    let x = graph.input(1, None);
    let mut current = graph.dense(&x, 1, None);
    for _ in 0..20_000 {
        current = graph.activation(&current, Activation::Relu);
    }
    let plan = plan(&graph.model(vec![&x], &current)).unwrap();

    // All activations except the output one fuse onto the dense buffer;
    // the output activation materializes into a fresh last buffer.
    assert_eq!(plan.buffer_sizes, vec![1, 1, 1]);
    assert_eq!(plan.instructions.len(), 1 + 19_999 + 1 + 1);
}

#[test]
fn self_consuming_op_counts_two_edges_and_disables_fusion() {
    let graph = Graph::new();
    let x = graph.input(2, None);
    let hidden = graph.dense(&x, 2, None);
    let doubled = graph.add(&[&hidden, &hidden]);
    let y = graph.activation(&doubled, Activation::Relu);
    let plan = plan(&graph.model(vec![&x], &y)).unwrap();

    // `doubled` has one consumer (the output activation), so fusion is
    // disabled only because the activation IS the output.
    assert_eq!(plan.buffer_sizes, vec![2, 2, 2, 2]);
    assert!(matches!(
        &plan.instructions[1],
        InstructionInfo::ElemWiseBuffersAdd(info) if info.input == vec![1, 1]
    ));
}

#[test]
fn embedding_can_share_a_dense_readout_and_honor_column_offsets() {
    let graph = Graph::new();
    let x = graph.input(2, None);
    let id = graph.weight();
    let embedded = graph.embedding_shared(&x, 3, 2, 1, id);
    let y = graph.dense_shared(&embedded, 3, None, id);
    let named = graph.named_model(vec![&x], &[("scores", &y)]).unwrap();
    let theta = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.1, 0.2, 0.3];
    let info = named.compile(&theta).unwrap();
    assert_eq!(info.weights.len(), 1);
    assert_eq!(info.instructions.len(), 2);
    let mut model = named.to_model(&theta).unwrap();
    let output = model.predict(&[12.0, 1.0]).unwrap();
    assert_eq!(
        model.output_slice("scores", &output).unwrap(),
        [0.1, 1.2, 1.3]
    );
    model.apply_theta(&[0.0; 9]).unwrap();
    assert_eq!(model.predict(&[12.0, 1.0]).unwrap(), [0.0; 3]);
}

#[test]
fn invalid_table_dimensions_feature_names_and_heads_fail_before_allocation() {
    let graph = Graph::new();
    let x = graph.input(2, Some(vec!["position[2]".into()]));
    for (rows, width, column) in [
        (0, 2, 0),
        (2, 0, 1),
        (2, 2, 2),
        (usize::MAX, 2, 1),
        (2, usize::MAX, 1),
    ] {
        let y = graph.embedding(&x, rows, width, column);
        assert!(graph.model(vec![&x], &y).compile_zeroed().is_err());
    }
    let y = graph.layer_norm(&x, Constant::Scalar(1.0), Constant::Scalar(0.0), f32::NAN);
    assert!(matches!(
        graph.model(vec![&x], &y).compile_zeroed(),
        Err(GraphError::Model(
            InstructionModelError::InvalidEpsilon { .. }
        ))
    ));
    assert!(matches!(
        graph.named_model(vec![&x], &[]),
        Err(GraphError::NoOutputs)
    ));
    for heads in [[("a", &x), ("a", &x)], [("a", &x), ("", &x)]] {
        assert!(matches!(
            graph.named_model(vec![&x], &heads),
            Err(GraphError::InvalidOutputName { .. })
        ));
    }
    let malformed = graph.input(3, Some(vec!["v[+3]".into()]));
    assert!(matches!(
        graph.model(vec![&malformed], &malformed).weights_map(),
        Err(GraphError::InvalidFeatureName { .. })
    ));
}

#[test]
fn named_heads_keep_declaration_order_and_allow_passthrough() {
    let graph = Graph::new();
    let x = graph.input(2, Some(vec!["xy[2]".into()]));
    let sum = graph.reduce_sum(&x);
    let model = graph
        .named_model(vec![&x], &[("z", &sum), ("a", &x)])
        .unwrap()
        .to_model(&[])
        .unwrap();
    let row = model.predict(&[1.0, 2.0]).unwrap();
    assert_eq!(model.output_slice("z", &row).unwrap(), [3.0]);
    assert_eq!(model.output_slice("a", &row).unwrap(), [1.0, 2.0]);
}
