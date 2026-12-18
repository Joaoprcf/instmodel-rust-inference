use super::*;

#[test]
fn test_gpu_instruction_size() {
    assert_eq!(
        std::mem::size_of::<GpuInstruction>(),
        GpuInstruction::SIZE_BYTES
    );
}

#[test]
fn test_dot_instruction() {
    let inst = GpuInstruction::dot(0, 10, 5, 100, 8, Some(Activation::Relu));
    assert_eq!(inst.opcode, opcodes::DOT);
    assert_eq!(inst.input_ptr, 0);
    assert_eq!(inst.output_ptr, 10);
    assert_eq!(inst.data_size, 5);
    assert_eq!(inst.param0, 100);
    assert_eq!(inst.param1, 8);
    assert_eq!(inst.param2, activation_types::RELU);
}

#[test]
fn test_activation_to_gpu() {
    assert_eq!(activation_to_gpu(None), activation_types::NONE);
    assert_eq!(
        activation_to_gpu(Some(Activation::Relu)),
        activation_types::RELU
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Sigmoid)),
        activation_types::SIGMOID
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Softmax)),
        activation_types::SOFTMAX
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Tanh)),
        activation_types::TANH
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Sqrt)),
        activation_types::SQRT
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Log)),
        activation_types::LOG
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Log10)),
        activation_types::LOG10
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Inverse)),
        activation_types::INVERSE
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Gelu)),
        activation_types::GELU
    );
    assert_eq!(
        activation_to_gpu(Some(Activation::Softplus)),
        activation_types::SOFTPLUS
    );
}

#[test]
fn test_copy_masked_instruction() {
    let inst = GpuInstruction::copy_masked(7, 5, 12);
    assert_eq!(inst.opcode, opcodes::COPY_MASKED);
    assert_eq!(inst.output_ptr, 12);
    assert_eq!(inst.data_size, 5);
    assert_eq!(inst.param0, 7);
}

#[test]
fn test_clip_elementwise_bound_encoding() {
    let both = GpuInstruction::clip_elementwise(3, 4, Some(0), Some(4));
    assert_eq!(both.opcode, opcodes::CLIP_ELEMENTWISE);
    assert_eq!(both.input_ptr, 3);
    assert_eq!(both.output_ptr, 3);
    assert_eq!(both.param0, 0);
    assert_eq!(both.param1, 4);

    let min_only = GpuInstruction::clip_elementwise(3, 4, Some(2), None);
    assert_eq!(min_only.param0, 2);
    assert_eq!(min_only.param1, CLIP_BOUND_NONE);

    let max_only = GpuInstruction::clip_elementwise(3, 4, None, Some(2));
    assert_eq!(max_only.param0, CLIP_BOUND_NONE);
    assert_eq!(max_only.param1, 2);
}

#[test]
fn test_elem_wise_buffers_instructions() {
    let add = GpuInstruction::elem_wise_buffers_add(9, 3, 6, 3);
    assert_eq!(add.opcode, opcodes::ELEM_WISE_BUFFERS_ADD);
    assert_eq!(add.output_ptr, 9);
    assert_eq!(add.data_size, 3);
    assert_eq!(add.param0, 6);
    assert_eq!(add.param1, 3);

    let mul = GpuInstruction::elem_wise_buffers_mul(9, 3, 6, 3);
    assert_eq!(mul.opcode, opcodes::ELEM_WISE_BUFFERS_MUL);
    assert_eq!(mul.param1, 3);
}

#[test]
fn test_buffer_heads_instructions() {
    let mul = GpuInstruction::multiply_buffer_heads(0, 8, 6, 6, 2);
    assert_eq!(mul.opcode, opcodes::MULTIPLY_BUFFER_HEADS);
    assert_eq!(mul.input_ptr, 0);
    assert_eq!(mul.output_ptr, 8);
    assert_eq!(mul.data_size, 6);
    assert_eq!(mul.param0, 6);
    assert_eq!(mul.param1, 2);

    let add = GpuInstruction::add_buffer_heads(0, 8, 6, 6, 2);
    assert_eq!(add.opcode, opcodes::ADD_BUFFER_HEADS);
}

#[test]
fn test_reduce_sum_layer_norm_and_embedding_instructions() {
    let sum = GpuInstruction::reduce_sum(2, 10, 5);
    assert_eq!(sum.opcode, opcodes::REDUCE_SUM);
    assert_eq!((sum.input_ptr, sum.output_ptr, sum.data_size), (2, 10, 5));

    let ln = GpuInstruction::layer_norm(4, 8, 4, 0, 4, 1e-5);
    assert_eq!(ln.opcode, opcodes::LAYER_NORM);
    assert_eq!((ln.input_ptr, ln.output_ptr, ln.data_size), (4, 8, 4));
    assert_eq!((ln.param0, ln.param1, ln.param2), (0, 4, 1e-5f32.to_bits()));

    let emb = GpuInstruction::embedding(1, 2, 3, 12, 5);
    assert_eq!(emb.opcode, opcodes::EMBEDDING);
    assert_eq!((emb.input_ptr, emb.output_ptr, emb.data_size), (1, 2, 3));
    assert_eq!((emb.param0, emb.param1), (12, 5));
}

#[test]
fn test_to_f32_array_roundtrip() {
    let inst = GpuInstruction::dot(42, 100, 16, 500, 32, Some(Activation::Sigmoid));
    let f32_array = inst.to_f32_array();

    assert_eq!(f32_array[0].to_bits(), opcodes::DOT);
    assert_eq!(f32_array[1].to_bits(), 42);
    assert_eq!(f32_array[2].to_bits(), 100);
    assert_eq!(f32_array[3].to_bits(), 16);
    assert_eq!(f32_array[4].to_bits(), 500);
    assert_eq!(f32_array[5].to_bits(), 32);
    assert_eq!(f32_array[6].to_bits(), activation_types::SIGMOID);
    assert_eq!(f32_array[7].to_bits(), 0);
}
