//! SIMD kernels for dense layers, causal attention, softmax and GELU.

use crate::errors::InstructionModelError;
use crate::instructions::split_src_dst;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DotKernel {
    Scalar,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx2Fma,
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    Avx512Fma,
}

impl DotKernel {
    #[inline(always)]
    pub(crate) fn detect() -> Self {
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        {
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("fma") {
                return DotKernel::Avx512Fma;
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                return DotKernel::Avx2Fma;
            }
        }
        DotKernel::Scalar
    }
}

#[inline(always)]
unsafe fn tail(a: *const f32, b: *const f32, mut i: usize, len: usize, mut sum: f32) -> f32 {
    while i < len {
        sum = unsafe { (*a.add(i)).mul_add(*b.add(i), sum) };
        i += 1;
    }
    sum
}

#[inline(always)]
unsafe fn dot_scalar(a: *const f32, b: *const f32, len: usize) -> f32 {
    let mut s = [0.0f32; 4];
    let mut i = 0usize;
    while i + 4 <= len {
        for (lane, acc) in s.iter_mut().enumerate() {
            *acc = unsafe { (*a.add(i + lane)).mul_add(*b.add(i + lane), *acc) };
        }
        i += 4;
    }
    unsafe { tail(a, b, i, len, (s[0] + s[1]) + (s[2] + s[3])) }
}

unsafe fn gemv_scalar(
    weights: *const f32,
    bias: *const f32,
    input: *const f32,
    out: *mut f32,
    rows: usize,
    cols: usize,
) {
    let mut r = 0usize;
    while r + 4 <= rows {
        let w = [0, 1, 2, 3].map(|k| unsafe { weights.add((r + k) * cols) });
        let mut a = [0.0f32; 4];
        for i in 0..cols {
            let x = unsafe { *input.add(i) };
            for k in 0..4 {
                a[k] = unsafe { (*w[k].add(i)).mul_add(x, a[k]) };
            }
        }
        for (k, acc) in a.into_iter().enumerate() {
            unsafe { *out.add(r + k) = acc + *bias.add(r + k) };
        }
        r += 4;
    }
    while r < rows {
        unsafe { *out.add(r) = dot_scalar(weights.add(r * cols), input, cols) + *bias.add(r) };
        r += 1;
    }
}

/// Computes `scores[t] = exp(dot(q, k_t) * scale - max)` and returns `sum(scores)`.
pub(crate) fn attend_weights(
    kernel: DotKernel,
    query: &[f32],
    keys: &[f32],
    row: usize,
    offset: usize,
    scale: f32,
    scores: &mut [f32],
) -> f32 {
    let dim = query.len();
    let len = if dim == 0 || row == 0 || offset + dim > row {
        0
    } else {
        scores.len().min(keys.len() / row)
    };
    if len == 0 {
        return 0.0;
    }
    let (q, k, s) = (query.as_ptr(), keys.as_ptr(), scores.as_mut_ptr());
    // SAFETY: `len * row <= keys.len()`, `offset + dim <= row`, `len <= scores.len()`.
    unsafe {
        match kernel {
            DotKernel::Scalar => {
                let mut max = f32::NEG_INFINITY;
                for t in 0..len {
                    let v = dot_scalar(q, k.add(t * row + offset), dim) * scale;
                    *s.add(t) = v;
                    max = max.max(v);
                }
                let mut sum = 0.0f32;
                for t in 0..len {
                    let e = (*s.add(t) - max).exp();
                    *s.add(t) = e;
                    sum += e;
                }
                sum
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx2Fma => simd::avx2::attend_weights(q, k, dim, row, offset, scale, s, len),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx512Fma => {
                simd::avx512::attend_weights(q, k, dim, row, offset, scale, s, len)
            }
        }
    }
}

/// Computes `out[j] = sum_t (scores[t] * inv_sum) * values[t * row + offset + j]`.
pub(crate) fn attend_values(
    kernel: DotKernel,
    scores: &[f32],
    inv_sum: f32,
    values: &[f32],
    row: usize,
    offset: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    let dim = out.len();
    let len = if dim == 0 || row == 0 || offset + dim > row {
        0
    } else {
        scores.len().min(values.len() / row)
    };
    if len == 0 {
        return;
    }
    let (s, v, o) = (scores.as_ptr(), values.as_ptr(), out.as_mut_ptr());
    // SAFETY: `len * row <= values.len()`, `offset + dim <= row`, `len <= scores.len()`.
    unsafe {
        match kernel {
            DotKernel::Scalar => {
                for t in 0..len {
                    let w = *s.add(t) * inv_sum;
                    let vp = v.add(t * row + offset);
                    for j in 0..dim {
                        *o.add(j) = w.mul_add(*vp.add(j), *o.add(j));
                    }
                }
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx2Fma => {
                simd::avx2::attend_values(s, inv_sum, v, dim, row, offset, o, len)
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx512Fma => {
                simd::avx512::attend_values(s, inv_sum, v, dim, row, offset, o, len)
            }
        }
    }
}

/// Vectorized in-place GELU for chunks of 8; returns the number of elements handled.
#[inline(always)]
pub(crate) fn gelu_simd(values: &mut [f32]) -> usize {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if values.len() >= 8
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: CPU feature check succeeded; `gelu_avx2` processes full 8-float chunks in bounds.
        return unsafe { simd::gelu_avx2(values.as_mut_ptr(), values.len()) };
    }
    0
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod simd {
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
        let k = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
            _mm256_mul_ps(xc, _mm256_set1_ps(std::f32::consts::LOG2_E)),
        );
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
        _mm256_and_ps(_mm256_mul_ps(p, pow2k), _mm256_cmp_ps::<_CMP_GE_OQ>(x, lo))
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
        ($mod_name:ident, $feat:literal, $w:literal, $zero:ident, $set1:ident, $load:ident, $store:ident, $add:ident, $fmadd:ident, $hsum:expr) => {
            pub(super) mod $mod_name {
                use super::*;

                #[target_feature(enable = $feat)]
                unsafe fn dot(a: *const f32, b: *const f32, len: usize) -> f32 {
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
                    let sum = ($hsum)($add(a0, a1));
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
                    let w =
                        std::array::from_fn::<_, N, _>(|k| unsafe { weights.add((r + k) * cols) });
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
                        unsafe {
                            *out.add(r) = dot(weights.add(r * cols), input, cols) + *bias.add(r)
                        };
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
        "avx512f,fma",
        16,
        _mm512_setzero_ps,
        _mm512_set1_ps,
        _mm512_loadu_ps,
        _mm512_storeu_ps,
        _mm512_add_ps,
        _mm512_fmadd_ps,
        |v| _mm512_reduce_add_ps(v)
    );
}

/// Row-major weight matrix plus bias: `out[r] = dot(weights[r], input) + bias[r]`.
#[derive(Clone)]
pub(crate) struct Dense {
    weights: Vec<f32>,
    bias: Vec<f32>,
    cols: usize,
    kernel: DotKernel,
}

impl Dense {
    pub(crate) fn new(rows: &[Vec<f32>], bias: &[f32]) -> Self {
        Self {
            weights: rows.concat(),
            bias: bias.to_vec(),
            cols: rows.first().map_or(0, Vec::len),
            kernel: DotKernel::detect(),
        }
    }

    pub(crate) fn rows(&self) -> usize {
        self.bias.len()
    }

    /// Weights of row `r`, or `None` past the last row.
    pub(crate) fn row(&self, r: usize) -> Option<&[f32]> {
        let start = r.checked_mul(self.cols)?;
        self.weights.get(start..start.checked_add(self.cols)?)
    }

    /// Writes the layer output for `buf[src..src + cols]` into `buf[dst..dst + rows]`
    /// and returns the output slice. Overlapping ranges read a copy of the input.
    #[inline(always)]
    pub(crate) fn forward<'b>(&self, buf: &'b mut [f32], src: usize, dst: usize) -> &'b mut [f32] {
        let (cols, rows) = (self.cols, self.rows());
        if let Some((input, out)) = split_src_dst(buf, src, cols, dst, rows) {
            self.fill(input, out);
        } else {
            let input = buf[src..src + cols].to_vec();
            self.fill(&input, &mut buf[dst..dst + rows]);
        }
        &mut buf[dst..dst + rows]
    }

    #[inline(always)]
    pub(crate) fn fill(&self, input: &[f32], out: &mut [f32]) {
        let (rows, cols) = (out.len().min(self.bias.len()), self.cols.min(input.len()));
        if rows == 0 {
            return;
        }
        debug_assert!(self.weights.len() >= rows * cols);
        let (w, b, x, o) = (
            self.weights.as_ptr(),
            self.bias.as_ptr(),
            input.as_ptr(),
            out.as_mut_ptr(),
        );
        // SAFETY: `weights` holds `self.rows() * self.cols >= rows * cols` values; `bias`,
        // `input` and `out` hold at least `rows`, `cols` and `rows` values.
        unsafe {
            match self.kernel {
                DotKernel::Scalar => gemv_scalar(w, b, x, o, rows, cols),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                DotKernel::Avx2Fma => simd::avx2::gemv(w, b, x, o, rows, cols),
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                DotKernel::Avx512Fma => simd::avx512::gemv(w, b, x, o, rows, cols),
            }
        }
    }

    fn check_len(&self, weights: usize, bias: usize) -> Result<(), InstructionModelError> {
        if weights != self.weights.len() || bias != self.bias.len() {
            return Err(InstructionModelError::ThetaLengthMismatch {
                expected: self.weights.len() + self.bias.len(),
                got: weights + bias,
            });
        }
        Ok(())
    }

    pub(crate) fn set(
        &mut self,
        weights: &[f32],
        bias: &[f32],
    ) -> Result<(), InstructionModelError> {
        self.check_len(weights.len(), bias.len())?;
        self.weights.copy_from_slice(weights);
        self.bias.copy_from_slice(bias);
        Ok(())
    }

    pub(crate) fn read(
        &self,
        weights: &mut [f32],
        bias: &mut [f32],
    ) -> Result<(), InstructionModelError> {
        self.check_len(weights.len(), bias.len())?;
        weights.copy_from_slice(&self.weights);
        bias.copy_from_slice(&self.bias);
        Ok(())
    }
}
