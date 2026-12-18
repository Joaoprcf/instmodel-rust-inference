use super::*;
use crate::instruction_model_info::{
    ActivationInstructionInfo, CopyInstructionInfo, DotInstructionInfo,
    ElemWiseBuffersAddInstructionInfo,
};

fn dot(input: usize, output: usize) -> InstructionInfo {
    InstructionInfo::Dot(DotInstructionInfo {
        input,
        output,
        weights: 0,
        activation: None,
    })
}

fn copy(input: usize, output: usize) -> InstructionInfo {
    copy_at(input, output, 0)
}

fn copy_at(input: usize, output: usize, internal_index: usize) -> InstructionInfo {
    InstructionInfo::Copy(CopyInstructionInfo {
        input,
        output,
        internal_index,
    })
}

fn relu(buffer: usize) -> InstructionInfo {
    InstructionInfo::Activation(ActivationInstructionInfo {
        input: buffer,
        activation: crate::activation::Activation::Relu,
    })
}

fn add(input: Vec<usize>, output: usize) -> InstructionInfo {
    InstructionInfo::ElemWiseBuffersAdd(ElemWiseBuffersAddInstructionInfo { input, output })
}

fn sorted(mut v: Vec<usize>) -> Vec<usize> {
    v.sort();
    v
}

struct Case {
    instructions: Vec<InstructionInfo>,
    buffers: usize,
    roots: Vec<usize>,
    dependency_counts: Vec<usize>,
    children: Vec<Vec<usize>>,
    last_writers: Vec<Vec<usize>>,
    parallel: bool,
}

#[test]
fn builds_dependency_graphs() {
    let cases = [
        Case {
            instructions: vec![],
            buffers: 1,
            roots: vec![],
            dependency_counts: vec![],
            children: vec![],
            last_writers: vec![vec![]],
            parallel: false,
        },
        Case {
            instructions: vec![dot(0, 1), dot(1, 2)],
            buffers: 3,
            roots: vec![0],
            dependency_counts: vec![1, 1],
            children: vec![vec![1], vec![]],
            last_writers: vec![vec![], vec![0], vec![1]],
            parallel: false,
        },
        Case {
            instructions: vec![relu(0), dot(0, 1)],
            buffers: 2,
            roots: vec![0],
            dependency_counts: vec![1, 1],
            children: vec![vec![1], vec![]],
            last_writers: vec![vec![0], vec![1]],
            parallel: false,
        },
        Case {
            instructions: vec![dot(0, 1), copy(1, 0), copy(1, 2)],
            buffers: 3,
            roots: vec![0],
            dependency_counts: vec![1, 1, 1],
            children: vec![vec![1, 2], vec![], vec![]],
            last_writers: vec![vec![1], vec![0], vec![2]],
            parallel: true,
        },
        Case {
            instructions: vec![dot(0, 1), dot(0, 2), add(vec![1, 2], 3)],
            buffers: 4,
            roots: vec![0, 1],
            dependency_counts: vec![1, 1, 2],
            children: vec![vec![2], vec![2], vec![]],
            last_writers: vec![vec![], vec![0], vec![1], vec![2]],
            parallel: true,
        },
        // Partial writers (COPY) into buffer 3 both feed the final DOT.
        Case {
            instructions: vec![
                dot(0, 1),
                dot(0, 2),
                add(vec![0, 1, 2], 0),
                copy(0, 3),
                copy(1, 3),
                dot(3, 4),
            ],
            buffers: 5,
            roots: vec![0, 1],
            dependency_counts: vec![1, 1, 2, 1, 1, 2],
            children: vec![vec![2, 4], vec![2], vec![3], vec![5], vec![5], vec![]],
            last_writers: vec![vec![2], vec![0], vec![1], vec![3, 4], vec![5]],
            parallel: true,
        },
        Case {
            instructions: vec![copy(0, 1), copy(0, 1)],
            buffers: 2,
            roots: vec![0, 1],
            dependency_counts: vec![1, 1],
            children: vec![vec![], vec![]],
            last_writers: vec![vec![], vec![0, 1]],
            parallel: true,
        },
    ];
    for (i, case) in cases.into_iter().enumerate() {
        let graph = ParallelExecutionGraph::build(&case.instructions, case.buffers).unwrap();
        assert_eq!(graph.len(), case.instructions.len(), "case {i}");
        assert_eq!(sorted(graph.root_indices.clone()), case.roots, "case {i}");
        let deps: Vec<usize> = graph.nodes.iter().map(|n| n.dependency_count).collect();
        assert_eq!(deps, case.dependency_counts, "case {i}");
        let children: Vec<Vec<usize>> = graph
            .nodes
            .iter()
            .map(|n| sorted(n.children.clone()))
            .collect();
        assert_eq!(children, case.children, "case {i}");
        assert_eq!(graph.buffer_last_nodes, case.last_writers, "case {i}");
        assert_eq!(graph.is_parallelizable(), case.parallel, "case {i}");
    }
}

#[test]
fn overwrite_before_read_is_unused_computation() {
    let err = ParallelExecutionGraph::build(&[dot(0, 1), dot(0, 1)], 2).unwrap_err();
    assert_eq!(
        (err.instruction_index, err.buffer_index, err.overwritten_by),
        (0, 1, 1)
    );
}

#[test]
fn builder_exposes_intermediate_state() {
    let instructions = [dot(0, 1), dot(0, 2), add(vec![0, 1, 2], 0), copy(0, 3)];
    let mut builder = ParallelExecutionGraphBuilder::new(&instructions, 4);
    assert_eq!(builder.current_index(), 0);
    let expected: [&[Vec<usize>]; 4] = [
        &[vec![], vec![0], vec![], vec![]],
        &[vec![], vec![0], vec![1], vec![]],
        &[vec![2], vec![0], vec![1], vec![]],
        &[vec![2], vec![0], vec![1], vec![3]],
    ];
    for (step, writers) in expected.iter().enumerate() {
        assert!(builder.step().unwrap());
        assert_eq!(builder.buffer_last_nodes(), *writers, "step {step}");
        assert_eq!(builder.nodes().len(), step + 1);
    }
    assert_eq!(builder.root_indices(), &[0, 1]);
    assert!(builder.is_complete());
    assert!(!builder.step().unwrap());
    assert!(builder.build().unwrap().is_parallelizable);
}

#[test]
fn adds_war_edges_without_masking_unused_outputs() {
    // Inst 0 reads buffer 0, inst 1 mutates buffer 0 in place: WAR edge 0 -> 1.
    let graph = ParallelExecutionGraph::build(&[dot(0, 1), relu(0)], 2).unwrap();
    assert_eq!(graph.root_indices, vec![0]);
    assert_eq!(graph.nodes[0].children, vec![1]);
    assert_eq!(graph.nodes[1].dependency_count, 1);
    assert!(!graph.is_parallelizable());

    // Parallel readers (1, 2) of buffer 1 must both finish before in-place overwrite 3.
    let graph =
        ParallelExecutionGraph::build(&[dot(0, 1), dot(1, 2), copy(1, 3), relu(1)], 4).unwrap();
    assert_eq!(graph.root_indices, vec![0]);
    assert_eq!(sorted(graph.nodes[0].children.clone()), vec![1, 2, 3]);
    assert_eq!(graph.nodes[1].children, vec![3]);
    assert_eq!(graph.nodes[2].children, vec![3]);
    assert_eq!(graph.nodes[3].dependency_count, 3);
    assert!(graph.is_parallelizable());

    // Overwriting an unread in-place result still triggers UnusedComputationError.
    let err = ParallelExecutionGraph::build(&[dot(0, 1), relu(1), dot(0, 1)], 2).unwrap_err();
    assert_eq!(
        (err.instruction_index, err.buffer_index, err.overwritten_by),
        (1, 1, 2)
    );

    // A WAR edge from reader 1 to overwrite 2 must not hide that inst 1's output (buf 2) is unread.
    let err = ParallelExecutionGraph::build(&[dot(0, 1), dot(1, 2), dot(0, 1), dot(0, 2)], 3)
        .unwrap_err();
    assert_eq!(
        (err.instruction_index, err.buffer_index, err.overwritten_by),
        (1, 2, 3)
    );
}

#[test]
fn adds_waw_edge_when_partial_writer_follows_full_writer() {
    // DOT(0->1) must finish before COPY(2->1) partially overwrites buffer 1.
    let graph =
        ParallelExecutionGraph::build(&[dot(0, 1), copy_at(2, 1, 0), dot(1, 3)], 4).unwrap();
    assert_eq!(graph.root_indices, vec![0]);
    assert_eq!(sorted(graph.nodes[0].children.clone()), vec![1, 2]);
    assert_eq!(graph.nodes[1].dependency_count, 1);
    assert_eq!(graph.nodes[1].children, vec![2]);
    assert_eq!(graph.nodes[2].dependency_count, 2);
    assert!(!graph.is_parallelizable());

    // WAW edge does not mark the full write as read: a later full overwrite still errors.
    let err =
        ParallelExecutionGraph::build(&[dot(0, 1), copy_at(2, 1, 0), dot(0, 1)], 3).unwrap_err();
    assert_eq!(
        (err.instruction_index, err.buffer_index, err.overwritten_by),
        (0, 1, 2)
    );

    // Multiple partial writers after a full writer all wait on it, yet stay parallel with each other.
    let graph = ParallelExecutionGraph::build(
        &[dot(0, 1), copy_at(2, 1, 0), copy_at(3, 1, 1), dot(1, 4)],
        5,
    )
    .unwrap();
    assert_eq!(graph.root_indices, vec![0]);
    assert_eq!(sorted(graph.nodes[0].children.clone()), vec![1, 2, 3]);
    assert_eq!(graph.nodes[1].children, vec![3]);
    assert_eq!(graph.nodes[2].children, vec![3]);
    assert!(graph.is_parallelizable());

    // Disjoint partial writers without a prior full writer (e.g. concat) remain parallel roots.
    let concat =
        ParallelExecutionGraph::build(&[copy_at(0, 2, 0), copy_at(1, 2, 1), dot(2, 3)], 4).unwrap();
    assert_eq!(sorted(concat.root_indices.clone()), vec![0, 1]);
    assert_eq!(concat.nodes[0].children, vec![2]);
    assert_eq!(concat.nodes[1].children, vec![2]);
    assert_eq!(concat.nodes[2].dependency_count, 2);
    assert!(concat.is_parallelizable());
}
