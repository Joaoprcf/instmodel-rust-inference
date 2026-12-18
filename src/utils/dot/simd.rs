#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[target_feature(enable = "avx2")]
#[inline]
fn hsum256(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let shuf = _mm_movehdup_ps(s);
    let s = _mm_add_ps(s, shuf);
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(shuf, s)))
}

/// Cody-Waite + degree-6 polynomial `exp(x)` on `x <= 88.37` (rel. error < 2e-7, 0 for `x < -87.33`).
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_avx2(x: __m256) -> __m256 {
    let lo = _mm256_set1_ps(-87.336_54);
    let xc = _mm256_min_ps(_mm256_max_ps(x, lo), _mm256_set1_ps(88.376_26));
    let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(
        xc,
        _mm256_set1_ps(std::f32::consts::LOG2_E),
    ));
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693_145_75), xc);
    let r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.428_606_8e-6), r);
    let mut p = _mm256_fmadd_ps(_mm256_set1_ps(1.0 / 720.0), r, _mm256_set1_ps(1.0 / 120.0));
    for c in [1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
    }
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(
        _mm256_cvtps_epi32(k),
        _mm256_set1_epi32(127),
    )));
    let res = _mm256_and_ps(_mm256_mul_ps(p, pow2k), _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo));
    _mm256_blendv_ps(res, x, _mm256_cmp_ps::<_CMP_UNORD_Q>(x, x))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn softmax_exp_avx2(scores: *mut f32, len: usize, max: f32) -> f32 {
    let vmax = _mm256_set1_ps(max);
    let mut vsum = _mm256_setzero_ps();
    let mut t = 0usize;
    while t + 8 <= len {
        let e = unsafe { exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(scores.add(t)), vmax)) };
        unsafe { _mm256_storeu_ps(scores.add(t), e) };
        vsum = _mm256_add_ps(vsum, e);
        t += 8;
    }
    let mut sum = hsum256(vsum);
    while t < len {
        let e = unsafe { (*scores.add(t) - max).exp() };
        unsafe { *scores.add(t) = e };
        sum += e;
        t += 1;
    }
    sum
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn gelu_avx2(values: *mut f32, len: usize) -> usize {
    let (sign_mask, one, half) = (
        _mm256_set1_ps(-0.0),
        _mm256_set1_ps(1.0),
        _mm256_set1_ps(0.5),
    );
    let inv_sqrt2 = _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2);
    let p = _mm256_set1_ps(0.327_591_1);
    let mut i = 0usize;
    while i + 8 <= len {
        let x = unsafe { _mm256_loadu_ps(values.add(i)) };
        let u = _mm256_mul_ps(x, inv_sqrt2);
        let ax = _mm256_andnot_ps(sign_mask, u);
        let sign = _mm256_or_ps(one, _mm256_and_ps(sign_mask, u));
        let t = _mm256_div_ps(one, _mm256_fmadd_ps(p, ax, one));
        let mut poly = _mm256_set1_ps(1.061_405_4);
        for c in [-1.453_152_1, 1.421_413_8, -0.284_496_72, 0.254_829_6] {
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(c));
        }
        let e = unsafe { exp_avx2(_mm256_xor_ps(_mm256_mul_ps(ax, ax), sign_mask)) };
        let erf = _mm256_mul_ps(sign, _mm256_fnmadd_ps(_mm256_mul_ps(poly, t), e, one));
        let out = _mm256_mul_ps(_mm256_mul_ps(x, half), _mm256_add_ps(one, erf));
        unsafe { _mm256_storeu_ps(values.add(i), out) };
        i += 8;
    }
    i
}

macro_rules! simd_kernels {
    ($mod_name:ident, $feat:literal, $w:literal, $has_avx2_half:literal, $zero:ident, $set1:ident, $load:ident, $store:ident, $add:ident, $fmadd:ident, $hsum:expr) => {
        pub(super) mod $mod_name {
            use super::*;

            const HAS_AVX2_HALF: bool = $has_avx2_half;

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn dot(a: *const f32, b: *const f32, len: usize) -> f32 {
                if HAS_AVX2_HALF && len < $w {
                    return unsafe { super::avx2::dot(a, b, len) };
                }
                let (mut a0, mut a1) = ($zero(), $zero());
                let mut i = 0usize;
                while i + 2 * $w <= len {
                    unsafe {
                        a0 = $fmadd($load(a.add(i)), $load(b.add(i)), a0);
                        a1 = $fmadd($load(a.add(i + $w)), $load(b.add(i + $w)), a1);
                    }
                    i += 2 * $w;
                }
                if i + $w <= len {
                    unsafe { a0 = $fmadd($load(a.add(i)), $load(b.add(i)), a0) };
                    i += $w;
                }
                let mut sum = ($hsum)($add(a0, a1));
                if HAS_AVX2_HALF && i + 8 <= len {
                    let prod = unsafe {
                        _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)))
                    };
                    sum += hsum256(prod);
                    i += 8;
                }
                unsafe { super::super::tail(a, b, i, len, sum) }
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn gemv_rows<const N: usize>(
                weights: *const f32,
                bias: *const f32,
                input: *const f32,
                out: *mut f32,
                r: usize,
                cols: usize,
            ) {
                let w = std::array::from_fn::<_, N, _>(|k| unsafe { weights.add((r + k) * cols) });
                let mut a = [$zero(); N];
                let mut i = 0usize;
                while i + $w <= cols {
                    unsafe {
                        let x = $load(input.add(i));
                        for k in 0..N {
                            a[k] = $fmadd($load(w[k].add(i)), x, a[k]);
                        }
                    }
                    i += $w;
                }
                unsafe {
                    let mut s = std::array::from_fn::<_, N, _>(|k| ($hsum)(a[k]));
                    if HAS_AVX2_HALF && i + 8 <= cols {
                        let x8 = _mm256_loadu_ps(input.add(i));
                        for k in 0..N {
                            s[k] += hsum256(_mm256_mul_ps(_mm256_loadu_ps(w[k].add(i)), x8));
                        }
                        i += 8;
                    }
                    while i < cols {
                        let x = *input.add(i);
                        for k in 0..N {
                            s[k] = (*w[k].add(i)).mul_add(x, s[k]);
                        }
                        i += 1;
                    }
                    for (k, sum) in s.into_iter().enumerate() {
                        *out.add(r + k) = sum + *bias.add(r + k);
                    }
                }
            }

            #[target_feature(enable = $feat)]
            pub(in super::super) unsafe fn gemv(
                weights: *const f32,
                bias: *const f32,
                input: *const f32,
                out: *mut f32,
                rows: usize,
                cols: usize,
            ) {
                if HAS_AVX2_HALF && cols < $w {
                    return unsafe { super::avx2::gemv(weights, bias, input, out, rows, cols) };
                }
                let mut r = 0usize;
                while r + 8 <= rows {
                    unsafe { gemv_rows::<8>(weights, bias, input, out, r, cols) };
                    r += 8;
                }
                if r + 4 <= rows {
                    unsafe { gemv_rows::<4>(weights, bias, input, out, r, cols) };
                    r += 4;
                }
                while r < rows {
                    unsafe { *out.add(r) = dot(weights.add(r * cols), input, cols) + *bias.add(r) };
                    r += 1;
                }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(in super::super) unsafe fn attend_weights(
                q: *const f32,
                keys: *const f32,
                dim: usize,
                row: usize,
                offset: usize,
                scale: f32,
                scores: *mut f32,
                len: usize,
            ) -> f32 {
                let mut max = f32::NEG_INFINITY;
                for t in 0..len {
                    let v = unsafe { dot(q, keys.add(t * row + offset), dim) * scale };
                    unsafe { *scores.add(t) = v };
                    max = max.max(v);
                }
                unsafe { softmax_exp_avx2(scores, len, max) }
            }

            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(in super::super) unsafe fn attend_values(
                scores: *const f32,
                inv_sum: f32,
                values: *const f32,
                dim: usize,
                row: usize,
                offset: usize,
                out: *mut f32,
                len: usize,
            ) {
                if HAS_AVX2_HALF && dim < $w {
                    return unsafe {
                        super::avx2::attend_values(
                            scores, inv_sum, values, dim, row, offset, out, len,
                        )
                    };
                }
                let mut j = 0usize;
                while j + 3 * $w <= dim {
                    let mut o = [$zero(); 3];
                    for t in 0..len {
                        unsafe {
                            let vw = $set1(*scores.add(t) * inv_sum);
                            let vp = values.add(t * row + offset + j);
                            for k in 0..3 {
                                o[k] = $fmadd(vw, $load(vp.add(k * $w)), o[k]);
                            }
                        }
                    }
                    for (k, v) in o.into_iter().enumerate() {
                        unsafe { $store(out.add(j + k * $w), v) };
                    }
                    j += 3 * $w;
                }
                while j + $w <= dim {
                    let mut o0 = $zero();
                    for t in 0..len {
                        unsafe {
                            let vw = $set1(*scores.add(t) * inv_sum);
                            o0 = $fmadd(vw, $load(values.add(t * row + offset + j)), o0);
                        }
                    }
                    unsafe { $store(out.add(j), o0) };
                    j += $w;
                }
                if HAS_AVX2_HALF && j + 8 <= dim {
                    let mut o8 = _mm256_setzero_ps();
                    for t in 0..len {
                        unsafe {
                            let vw = _mm256_set1_ps(*scores.add(t) * inv_sum);
                            o8 = _mm256_fmadd_ps(
                                vw,
                                _mm256_loadu_ps(values.add(t * row + offset + j)),
                                o8,
                            );
                        }
                    }
                    unsafe { _mm256_storeu_ps(out.add(j), o8) };
                    j += 8;
                }
                if j < dim {
                    for t in 0..len {
                        let w = unsafe { *scores.add(t) * inv_sum };
                        let vp = unsafe { values.add(t * row + offset) };
                        for k in j..dim {
                            unsafe { *out.add(k) = w.mul_add(*vp.add(k), *out.add(k)) };
                        }
                    }
                }
            }
        }
    };
}

simd_kernels!(
    avx2,
    "avx2,fma",
    8,
    false,
    _mm256_setzero_ps,
    _mm256_set1_ps,
    _mm256_loadu_ps,
    _mm256_storeu_ps,
    _mm256_add_ps,
    _mm256_fmadd_ps,
    |v| hsum256(v)
);
simd_kernels!(
    avx512,
    "avx512f,avx2,fma",
    16,
    true,
    _mm512_setzero_ps,
    _mm512_set1_ps,
    _mm512_loadu_ps,
    _mm512_storeu_ps,
    _mm512_add_ps,
    _mm512_fmadd_ps,
    |v| _mm512_reduce_add_ps(v)
);
