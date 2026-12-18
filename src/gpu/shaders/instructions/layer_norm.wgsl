// layer_norm.wgsl - Population layer normalization: (x - mean) / sqrt(var + eps) * gain + bias

fn execute_layer_norm(
    model_offset: u32,
    compute_buffer: ptr<function, array<f32, MAX_COMPUTE_BUFFER>>,
    input_ptr: u32,
    output_ptr: u32,
    data_size: u32,
    gain_offset: u32,
    bias_offset: u32,
    epsilon_bits: u32
) {
    let n = f32(data_size);
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < data_size; i = i + 1u) {
        mean = mean + (*compute_buffer)[input_ptr + i];
    }
    mean = mean / n;

    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < data_size; i = i + 1u) {
        let d = (*compute_buffer)[input_ptr + i] - mean;
        variance = variance + d * d;
    }
    variance = variance / n;

    let inv_scale = 1.0 / sqrt(variance + bitcast<f32>(epsilon_bits));
    for (var i: u32 = 0u; i < data_size; i = i + 1u) {
        let centered = (*compute_buffer)[input_ptr + i] - mean;
        let gain = model_data[model_offset + gain_offset + i];
        let bias = model_data[model_offset + bias_offset + i];
        (*compute_buffer)[output_ptr + i] = centered * inv_scale * gain + bias;
    }
}
