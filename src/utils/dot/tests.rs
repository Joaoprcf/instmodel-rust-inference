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

#[test]
fn simd_kernels_match_scalar_across_small_and_odd_widths() {
    for (rows, cols) in [
        (1usize, 1usize),
        (1, 8),
        (3, 7),
        (5, 16),
        (16, 12),
        (16, 72),
        (24, 24),
        (9, 24),
        (17, 40),
    ] {
        let weights: Vec<Vec<f32>> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|c| (((r * 31 + c * 17) % 23) as f32 - 11.0) * 0.1)
                    .collect()
            })
            .collect();
        let bias: Vec<f32> = (0..rows).map(|r| (r as f32) * 0.05 - 0.2).collect();
        let input: Vec<f32> = (0..cols).map(|c| ((c % 13) as f32 - 6.0) * 0.15).collect();

        let mut scalar = Dense::new(&weights, &bias);
        scalar.kernel = DotKernel::Scalar;
        let mut expected = vec![0.0; rows];
        scalar.fill(&input, &mut expected);

        for kernel in available_simd_kernels() {
            let mut simd = Dense::new(&weights, &bias);
            simd.kernel = kernel;
            let mut actual = vec![0.0; rows];
            simd.fill(&input, &mut actual);
            for (r, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-5,
                    "shape ({rows},{cols}) {kernel:?} row {r}: {a} vs {e}"
                );
            }
        }
    }

    for dim in [1usize, 7, 8, 12, 16, 24, 40, 72] {
        let len = 11usize;
        let row = dim * 2;
        let offset = dim;
        let query: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let keys: Vec<f32> = (0..len * row)
            .map(|i| (((i * 13) % 19) as f32 - 9.0) * 0.07)
            .collect();
        let values: Vec<f32> = (0..len * row)
            .map(|i| (((i * 17) % 21) as f32 - 10.0) * 0.06)
            .collect();
        let scale = (dim as f32).powf(-0.5);

        let mut s_ref = vec![0.0; len];
        let sum_ref = attend_weights(
            DotKernel::Scalar,
            &query,
            &keys,
            row,
            offset,
            scale,
            &mut s_ref,
        );
        let mut out_ref = vec![0.0; dim];
        attend_values(
            DotKernel::Scalar,
            &s_ref,
            1.0 / sum_ref,
            &values,
            row,
            offset,
            &mut out_ref,
        );

        for kernel in available_simd_kernels() {
            let mut s_got = vec![0.0; len];
            let sum_got = attend_weights(kernel, &query, &keys, row, offset, scale, &mut s_got);
            let mut out_got = vec![0.0; dim];
            attend_values(
                kernel,
                &s_got,
                1.0 / sum_got,
                &values,
                row,
                offset,
                &mut out_got,
            );
            for (j, (a, e)) in out_got.iter().zip(&out_ref).enumerate() {
                assert!(
                    (a - e).abs() <= 1e-5,
                    "attend dim={dim} {kernel:?} j={j}: {a} vs {e}"
                );
            }
        }
    }
}

#[test]
#[should_panic(expected = "Dense::fill input length 3 < cols 4")]
fn dense_fill_panics_when_input_shorter_than_cols() {
    let dense = Dense::new(
        &[vec![1.0, 2.0, 3.0, 4.0], vec![5.0, 6.0, 7.0, 8.0]],
        &[0.0, 0.0],
    );
    let mut out = [0.0; 2];
    dense.fill(&[1.0, 2.0, 3.0], &mut out);
}

#[test]
fn gemv_slice_panics_when_weights_shorter_than_rows_times_cols() {
    let mut kernels = vec![DotKernel::Scalar];
    kernels.extend(available_simd_kernels());
    for kernel in kernels {
        let result = std::panic::catch_unwind(|| {
            let mut out = [0.0; 2];
            gemv_slice(
                kernel,
                &[1.0, 2.0, 3.0],
                &[0.0, 0.0],
                2,
                &[1.0, 1.0],
                &mut out,
            );
        });
        assert!(result.is_err(), "{kernel:?} should reject short weights");
    }
}

#[test]
fn attend_handles_overflowing_offset() {
    let query = [1.0, 2.0];
    let kv = [1.0; 8];
    let mut scores = [7.0; 4];
    let mut out = [9.0; 2];
    let mut kernels = vec![DotKernel::Scalar];
    kernels.extend(available_simd_kernels());
    for kernel in kernels {
        assert_eq!(
            attend_weights(kernel, &query, &kv, 4, usize::MAX, 1.0, &mut scores),
            0.0
        );
        attend_values(kernel, &scores, 1.0, &kv, 4, usize::MAX, &mut out);
        assert_eq!(out, [0.0, 0.0]);
    }
}
