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
            if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx2")
                && std::is_x86_feature_detected!("fma")
            {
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
    let len = if dim == 0 || row == 0 || offset.checked_add(dim).is_none_or(|end| end > row) {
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
    let len = if dim == 0 || row == 0 || offset.checked_add(dim).is_none_or(|end| end > row) {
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
mod simd;

/// Computes `out[r] = dot(weights[r * cols..(r + 1) * cols], input) + bias[r]`.
#[inline(always)]
pub(crate) fn gemv_slice(
    kernel: DotKernel,
    weights: &[f32],
    bias: &[f32],
    cols: usize,
    input: &[f32],
    out: &mut [f32],
) {
    assert!(
        input.len() >= cols,
        "Dense::fill input length {} < cols {}",
        input.len(),
        cols
    );
    let rows = out.len().min(bias.len());
    if rows == 0 {
        return;
    }
    assert!(
        rows.checked_mul(cols).is_some_and(|n| weights.len() >= n),
        "gemv_slice weights length {} < rows {} * cols {}",
        weights.len(),
        rows,
        cols
    );
    let (w, b, x, o) = (
        weights.as_ptr(),
        bias.as_ptr(),
        input.as_ptr(),
        out.as_mut_ptr(),
    );
    // SAFETY: `weights` holds at least `rows * cols` values; `bias`, `input` and `out`
    // hold at least `rows`, `cols` and `rows` values.
    unsafe {
        match kernel {
            DotKernel::Scalar => gemv_scalar(w, b, x, o, rows, cols),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx2Fma => simd::avx2::gemv(w, b, x, o, rows, cols),
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            DotKernel::Avx512Fma => simd::avx512::gemv(w, b, x, o, rows, cols),
        }
    }
}

/// Writes `buf[src..src + cols] @ W^T + bias` into `buf[dst..dst + bias.len()]`.
#[inline(always)]
pub(crate) fn gemv_forward<'b>(
    kernel: DotKernel,
    weights: &[f32],
    bias: &[f32],
    cols: usize,
    buf: &'b mut [f32],
    src: usize,
    dst: usize,
) -> &'b mut [f32] {
    let rows = bias.len();
    if let Some((input, out)) = split_src_dst(buf, src, cols, dst, rows) {
        gemv_slice(kernel, weights, bias, cols, input, out);
    } else {
        let input = buf[src..src + cols].to_vec();
        gemv_slice(
            kernel,
            weights,
            bias,
            cols,
            &input,
            &mut buf[dst..dst + rows],
        );
    }
    &mut buf[dst..dst + rows]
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
    pub(crate) fn try_new(rows: &[Vec<f32>], bias: &[f32]) -> Result<Self, InstructionModelError> {
        if bias.len() != rows.len() {
            return Err(InstructionModelError::BiasWeightsSizeMismatch {
                index: 0,
                bias_size: bias.len(),
                weights_size: rows.len(),
            });
        }
        let cols = rows.first().map_or(0, Vec::len);
        for (row, values) in rows.iter().enumerate() {
            if values.len() != cols {
                return Err(InstructionModelError::JaggedWeightsMatrix {
                    slot: 0,
                    row,
                    expected: cols,
                    got: values.len(),
                });
            }
        }
        Ok(Self {
            weights: rows.concat(),
            bias: bias.to_vec(),
            cols,
            kernel: DotKernel::detect(),
        })
    }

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

    /// Flat row-major weights (`rows * cols`).
    pub(crate) fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// Writes the layer output for `buf[src..src + cols]` into `buf[dst..dst + rows]`
    /// and returns the output slice. Overlapping ranges read a copy of the input.
    #[inline(always)]
    pub(crate) fn forward<'b>(&self, buf: &'b mut [f32], src: usize, dst: usize) -> &'b mut [f32] {
        gemv_forward(
            self.kernel,
            &self.weights,
            &self.bias,
            self.cols,
            buf,
            src,
            dst,
        )
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn fill(&self, input: &[f32], out: &mut [f32]) {
        gemv_slice(
            self.kernel,
            &self.weights,
            &self.bias,
            self.cols,
            input,
            out,
        );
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

#[cfg(test)]
mod tests;
