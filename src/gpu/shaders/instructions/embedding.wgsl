// embedding.wgsl - Table lookup: writes row round(input[id_ptr]) of weights[rows][dim] to output

fn execute_embedding(
    model_offset: u32,
    compute_buffer: ptr<function, array<f32, MAX_COMPUTE_BUFFER>>,
    id_ptr: u32,
    output_ptr: u32,
    dim: u32,
    weights_offset: u32,
    rows: u32
) {
    // WGSL round() uses round-to-nearest-even, matching Rust round_ties_even and NumPy rint.
    // Out-of-range ids clamp on GPU (< 0 or NaN -> 0, >= rows or +Inf -> rows - 1).
    let raw = round((*compute_buffer)[id_ptr]);
    let row = select(0u, min(u32(min(raw, f32(rows))), rows - 1u), raw >= 0.0);
    let row_offset = weights_offset + row * dim;
    for (var i: u32 = 0u; i < dim; i = i + 1u) {
        (*compute_buffer)[output_ptr + i] = model_data[model_offset + row_offset + i];
    }
}
