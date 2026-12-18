use super::*;

#[test]
fn test_computation_buffer_too_small() {
    let model = InstructionModel::new_for_test(vec![2, 2], vec![], 2).unwrap();

    let mut small_buffer = vec![0.0; 2]; // Too small
    let result = model.predict_with_buffer(&mut small_buffer);
    assert!(result.is_err());
    assert!(matches!(
        result,
        Err(InstructionModelError::ComputationBufferTooSmall { .. })
    ));
}

#[test]
fn test_validation_input_size_mismatch() {
    let model = InstructionModel::new_for_test(vec![2, 2], vec![], 2).unwrap();

    let wrong_input = vec![1.0]; // Size 1, should be 2
    let result = model.predict(&wrong_input);
    assert!(result.is_err());
    assert!(matches!(
        result,
        Err(InstructionModelError::ValidationInputSizeMismatch {
            provided: 1,
            expected: 2
        })
    ));
}

#[test]
fn test_input_output_count_mismatch() {
    let mut model = InstructionModel::new_for_test(vec![1, 1], vec![], 1).unwrap();

    let inputs = vec![vec![1.0]]; // 1 input
    let outputs = vec![]; // 0 outputs
    let result = model.validate_model(&inputs, &outputs, 1e-5);
    assert!(result.is_err());
    assert!(matches!(
        result,
        Err(InstructionModelError::InputOutputCountMismatch)
    ));
}

#[test]
fn test_validation_output_size_mismatch() {
    let mut model = InstructionModel::new_for_test(
        vec![1, 2], // Output size is 2
        vec![],
        1,
    )
    .unwrap();

    let inputs = vec![vec![1.0]];
    let outputs = vec![vec![1.0]]; // Size 1, should be 2
    let result = model.validate_model(&inputs, &outputs, 1e-5);
    assert!(result.is_err());
    assert!(matches!(
        result,
        Err(InstructionModelError::ValidationOutputSizeMismatch {
            index: 0,
            provided: 1,
            expected: 2
        })
    ));
}
