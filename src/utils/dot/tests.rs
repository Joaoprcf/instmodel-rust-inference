use super::*;

fn available_simd_kernels() -> Vec<DotKernel> {
    let mut kernels = Vec::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            kernels.push(DotKernel::Avx2Fma);
            if std::is_x86_feature_detected!("avx512f") {
                kernels.push(DotKernel::Avx512Fma);
            }
        }
    }
    kernels
}

#[test]
fn attend_weights_and_gelu_simd_preserve_nan() {
    let query = [1.0f32; 4];
    for nan_pos in [0usize, 3, 7, 9] {
        let len = 10;
        let mut keys = vec![0.25f32; len * 4];
        keys[nan_pos * 4] = f32::NAN;

        let mut scalar = vec![0.0; len];
        let sum_scalar = attend_weights(DotKernel::Scalar, &query, &keys, 4, 0, 0.5, &mut scalar);
        assert!(sum_scalar.is_nan());
        assert!(scalar[nan_pos].is_nan());

        for kernel in available_simd_kernels() {
            let mut simd = vec![0.0; len];
            let sum_simd = attend_weights(kernel, &query, &keys, 4, 0, 0.5, &mut simd);
            assert!(sum_simd.is_nan(), "pos {nan_pos} {kernel:?}");
            assert!(simd[nan_pos].is_nan(), "pos {nan_pos} {kernel:?}");
        }
    }

    let all_nan_keys = vec![f32::NAN; 8 * 4];
    for kernel in available_simd_kernels() {
        let mut scores = vec![0.0; 8];
        let sum = attend_weights(kernel, &query, &all_nan_keys, 4, 0, 0.5, &mut scores);
        assert!(sum.is_nan(), "{kernel:?}");
        assert!(scores.iter().all(|v| v.is_nan()), "{kernel:?}");
    }

    let mut values = [f32::NAN; 8];
    values[0] = 1.0;
    let handled = gelu_simd(&mut values);
    if handled == 8 {
        assert!(values[0].is_finite());
        assert!(values[1..].iter().all(|v| v.is_nan()));
    }
}
