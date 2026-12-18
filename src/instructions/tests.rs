use std::collections::HashMap;

use super::*;

fn run(instruction: &dyn Instruction, mut buffer: Vec<f32>) -> Vec<f32> {
    instruction.apply(&mut buffer).unwrap();
    buffer
}

#[test]
fn small_instructions_compute_expected_buffers() {
    let map = HashMap::from([("2".to_string(), vec![7.0, 8.0])]);
    type Case = (Box<dyn Instruction>, Vec<f32>, Vec<f32>);
    let cases: Vec<Case> = vec![
        (
            Box::new(CopyInstruction::new(0, 3, 2)),
            vec![1.0, 2.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, 0.0, 1.0, 2.0],
        ),
        (
            Box::new(CopyMaskedInstruction::new(0, 3, &[2, 0])),
            vec![1.0, 2.0, 3.0, 0.0, 0.0],
            vec![1.0, 2.0, 3.0, 3.0, 1.0],
        ),
        (
            Box::new(ActivationInstruction::new(crate::Activation::Relu, 1, 2)),
            vec![-1.0, -2.0, 3.0],
            vec![-1.0, 0.0, 3.0],
        ),
        (
            Box::new(ElemWiseAddInstruction::new(0, 2, &[1.0, -1.0])),
            vec![1.0, 1.0, 9.0],
            vec![2.0, 0.0, 9.0],
        ),
        (
            Box::new(ElemWiseMulInstruction::new(1, 2, &[2.0, 3.0])),
            vec![9.0, 1.0, 2.0],
            vec![9.0, 2.0, 6.0],
        ),
        (
            Box::new(ClipElementwiseInstruction::new(
                0,
                3,
                Some(vec![0.0; 3]),
                Some(vec![1.0; 3]),
            )),
            vec![-1.0, 0.5, 2.0],
            vec![0.0, 0.5, 1.0],
        ),
        (
            Box::new(ClipElementwiseInstruction::new(
                0,
                2,
                None,
                Some(vec![1.0, 1.0]),
            )),
            vec![-5.0, 5.0],
            vec![-5.0, 1.0],
        ),
        (
            Box::new(MapTransformInstruction::new(0, 1, 2, &map, &[0.5, 0.5])),
            vec![2.2, 0.0, 0.0],
            vec![2.2, 7.0, 8.0],
        ),
        (
            Box::new(MapTransformInstruction::new(0, 1, 2, &map, &[0.5, 0.5])),
            vec![3.0, 0.0, 0.0],
            vec![3.0, 0.5, 0.5],
        ),
        (
            Box::new(ElemWiseBuffersAddInstruction::new(vec![0, 2, 4], 6, 2)),
            vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 0.0, 0.0],
            vec![1.0, 2.0, 10.0, 20.0, 100.0, 200.0, 111.0, 222.0],
        ),
        (
            Box::new(ElemWiseBuffersMulInstruction::new(vec![0, 2], 4, 2)),
            vec![2.0, 3.0, 4.0, 5.0, 0.0, 0.0],
            vec![2.0, 3.0, 4.0, 5.0, 8.0, 15.0],
        ),
        (
            Box::new(ReduceSumInstruction::new(1, 4, 3)),
            vec![9.0, -1.0, 2.0, 4.0, 0.0],
            vec![9.0, -1.0, 2.0, 4.0, 5.0],
        ),
        (
            Box::new(AddBufferHeadsInstruction::new(0, 4, 6, 4, 2).unwrap()),
            vec![1.0, 2.0, -3.0, 4.0, 10.0, -20.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, -3.0, 4.0, 10.0, -20.0, 11.0, 12.0, -23.0, -16.0],
        ),
        (
            Box::new(MultiplyBufferHeadsInstruction::new(0, 4, 5, 4, 1).unwrap()),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 10.0, 15.0, 20.0],
        ),
    ];
    for (i, (instruction, input, expected)) in cases.into_iter().enumerate() {
        assert_eq!(
            run(instruction.as_ref(), input.clone()),
            expected,
            "case {i}"
        );
        let cloned = instruction
            .clone_box()
            .expect("built-in instructions clone");
        assert_eq!(run(cloned.as_ref(), input), expected, "clone of case {i}");
    }
}

#[test]
fn construction_and_runtime_errors() {
    for (data, heads) in [(7, 3), (0, 0)] {
        assert!(matches!(
            AddBufferHeadsInstruction::new(0, 0, 0, data, heads),
            Err(InstructionModelError::InvalidBufferHeadsSize { .. })
        ));
        assert!(MultiplyBufferHeadsInstruction::new(0, 0, 0, data, heads).is_err());
    }
    assert!(matches!(
        ElemWiseBuffersAddInstruction::new(vec![0], 1, 1).apply(&mut [0.0; 2]),
        Err(InstructionModelError::InsufficientInputBuffers)
    ));
    assert!(matches!(
        CopyInstruction::new(0, 1, 1).set_dense_params(&[], &[]),
        Err(InstructionModelError::ThetaUnsupported { .. })
    ));
}
