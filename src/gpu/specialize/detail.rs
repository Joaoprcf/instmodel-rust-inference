use super::*;

impl Emitter<'_> {
    fn cb(&self, base: u32, i: u32, idx: usize) -> Result<String, GpuModelError> {
        let index = in_range(base, i, self.cb_size, "buffer index", idx)?;
        Ok(format!("compute_buffers[{}u + lane]", index * self.lanes))
    }

    fn weight(&self, base: u32, i: u32, idx: usize) -> Result<String, GpuModelError> {
        let offset = in_range(base, i, self.full_size, "weight offset", idx)?;
        Ok(format!("model_data[model_offset + {offset}u]"))
    }

    fn param_f32(&self, base: u32, i: u32, idx: usize) -> Result<f32, GpuModelError> {
        let rel = base.saturating_add(i);
        let pos = in_range(
            self.params_offset,
            rel,
            self.full_size,
            "params offset",
            idx,
        )?;
        self.blob.f32_at(pos as usize)
    }

    fn param_u32(&self, base: u32, i: u32, idx: usize) -> Result<u32, GpuModelError> {
        Ok(self.param_f32(base, i, idx)?.to_bits())
    }

    fn line(&mut self, text: &str) {
        self.out.push_str("    ");
        self.out.push_str(text);
        self.out.push('\n');
    }

    fn check_elementwise_size(&self, size: u32, idx: usize) -> Result<(), GpuModelError> {
        if size > ELEMENTWISE_UNROLL_LIMIT {
            return Err(inst_err(
                idx,
                format!(
                    "element-wise size {size} exceeds the specialization limit \
                     {ELEMENTWISE_UNROLL_LIMIT}; use get_instmodel_wgsl_lanes instead"
                ),
            ));
        }
        Ok(())
    }

    pub(super) fn emit_instruction(
        &mut self,
        idx: usize,
        inst: &Inst,
    ) -> Result<(), GpuModelError> {
        self.line(&format!(
            "// [{idx}] opcode {} in={} out={} size={}",
            inst.opcode, inst.input_ptr, inst.output_ptr, inst.data_size
        ));
        match inst.opcode {
            opcodes::DOT => self.emit_dot(idx, inst),
            opcodes::ACTIVATION => self.emit_activation(idx, inst),
            opcodes::ELEM_WISE_ADD => self.emit_elem_wise_const(idx, inst, "+"),
            opcodes::ELEM_WISE_MUL => self.emit_elem_wise_const(idx, inst, "*"),
            opcodes::COPY => self.emit_copy(idx, inst),
            opcodes::COPY_MASKED => self.emit_copy_masked(idx, inst),
            opcodes::CLIP_ELEMENTWISE => self.emit_clip(idx, inst),
            opcodes::ELEM_WISE_BUFFERS_ADD => self.emit_elem_wise_buffers(idx, inst, "+"),
            opcodes::ELEM_WISE_BUFFERS_MUL => self.emit_elem_wise_buffers(idx, inst, "*"),
            opcodes::MULTIPLY_BUFFER_HEADS => self.emit_buffer_heads(idx, inst, "*"),
            opcodes::ADD_BUFFER_HEADS => self.emit_buffer_heads(idx, inst, "+"),
            opcodes::REDUCE_SUM => self.emit_reduce_sum(idx, inst),
            opcodes::LAYER_NORM => self.emit_layer_norm(idx, inst),
            opcodes::EMBEDDING => self.emit_embedding(idx, inst),
            other => Err(inst_err(idx, format!("unknown opcode {other}"))),
        }
    }

    fn emit_dot(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        let output_size = inst.data_size;
        let input_size = inst.param1;
        let activation = inst.param2;
        let weights_base = self.weights_offset.saturating_add(inst.param0);
        let terms = output_size.saturating_mul(input_size);
        let bias_base = weights_base.saturating_add(terms);
        if terms <= DOT_UNROLL_TERM_LIMIT {
            for out_idx in 0..output_size {
                let row = weights_base.saturating_add(out_idx * input_size);
                let mut products = Vec::with_capacity(input_size as usize);
                for i in 0..input_size {
                    products.push(format!(
                        "{} * {}",
                        self.weight(row, i, idx)?,
                        self.cb(inst.input_ptr, i, idx)?
                    ));
                }
                let sum = format!(
                    "{} + {}",
                    balanced_tree(products, "+"),
                    self.weight(bias_base, out_idx, idx)?
                );
                let value = if activation == activation_types::SOFTMAX {
                    sum
                } else {
                    activation_expr(activation, sum, idx)?
                };
                let store = self.cb(inst.output_ptr, out_idx, idx)?;
                self.line(&format!("{store} = {value};"));
            }
        } else {
            self.emit_dot_loop(idx, inst, weights_base, bias_base)?;
        }

        if activation == activation_types::SOFTMAX {
            self.line(&format!(
                "apply_softmax(lane, {}u, {}u);",
                inst.output_ptr, output_size
            ));
        }
        Ok(())
    }

    fn emit_dot_loop(
        &mut self,
        idx: usize,
        inst: &Inst,
        weights_base: u32,
        bias_base: u32,
    ) -> Result<(), GpuModelError> {
        let (output_size, input_size, activation) = (inst.data_size, inst.param1, inst.param2);
        let last_weight = bias_base.saturating_add(output_size.saturating_sub(1));
        self.weight(last_weight, 0, idx)?;
        self.cb(inst.input_ptr, input_size.saturating_sub(1), idx)?;
        self.cb(inst.output_ptr, output_size.saturating_sub(1), idx)?;

        let unroll_end = input_size & !3u32;
        let store_value = if activation == activation_types::SOFTMAX {
            "s".to_string()
        } else {
            activation_expr(activation, "s".to_string(), idx)?
        };
        let (lanes, input_ptr, output_ptr) = (self.lanes, inst.input_ptr, inst.output_ptr);
        self.line(&format!(
            "for (var o: u32 = 0u; o < {output_size}u; o = o + 1u) {{"
        ));
        self.line(&format!(
            "    let row = model_offset + {weights_base}u + o * {input_size}u;"
        ));
        for k in 0..4u32 {
            self.line(&format!("    var s{k}: f32 = 0.0;"));
        }
        self.line("    var i: u32 = 0u;");
        self.line(&format!("    for (; i < {unroll_end}u; i = i + 4u) {{"));
        for k in 0..4u32 {
            self.line(&format!(
                "        s{k} = s{k} + model_data[row + i + {k}u] * \
                 compute_buffers[({input_ptr}u + i + {k}u) * {lanes}u + lane];"
            ));
        }
        self.line("    }");
        self.line("    var s: f32 = (s0 + s2) + (s1 + s3);");
        self.line(&format!("    for (; i < {input_size}u; i = i + 1u) {{"));
        self.line(&format!(
            "        s = s + model_data[row + i] * \
             compute_buffers[({input_ptr}u + i) * {lanes}u + lane];"
        ));
        self.line("    }");
        self.line(&format!(
            "    s = s + model_data[model_offset + {bias_base}u + o];"
        ));
        self.line(&format!(
            "    compute_buffers[({output_ptr}u + o) * {lanes}u + lane] = {store_value};"
        ));
        self.line("}");
        Ok(())
    }

    fn emit_activation(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        let activation = inst.param2;
        if activation == activation_types::NONE {
            return Ok(());
        }
        if activation == activation_types::SOFTMAX {
            self.line(&format!(
                "apply_softmax(lane, {}u, {}u);",
                inst.input_ptr, inst.data_size
            ));
            return Ok(());
        }
        self.check_elementwise_size(inst.data_size, idx)?;
        for i in 0..inst.data_size {
            let slot = self.cb(inst.input_ptr, i, idx)?;
            let value = activation_expr(activation, slot.clone(), idx)?;
            self.line(&format!("{slot} = {value};"));
        }
        Ok(())
    }

    fn emit_elem_wise_const(
        &mut self,
        idx: usize,
        inst: &Inst,
        op: &str,
    ) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        for i in 0..inst.data_size {
            let slot = self.cb(inst.input_ptr, i, idx)?;
            let constant = f32_literal(self.param_f32(inst.param0, i, idx)?, idx)?;
            self.line(&format!("{slot} = {slot} {op} {constant};"));
        }
        Ok(())
    }

    fn emit_copy(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        for i in 0..inst.data_size {
            let dst = self.cb(inst.output_ptr, i, idx)?;
            let src = self.cb(inst.input_ptr, i, idx)?;
            self.line(&format!("{dst} = {src};"));
        }
        Ok(())
    }

    fn emit_copy_masked(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        for i in 0..inst.data_size {
            let pointer = self.param_u32(inst.param0, i, idx)?;
            let dst = self.cb(inst.output_ptr, i, idx)?;
            let src = self.cb(pointer, 0, idx)?;
            self.line(&format!("{dst} = {src};"));
        }
        Ok(())
    }

    fn emit_clip(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        for i in 0..inst.data_size {
            let slot = self.cb(inst.input_ptr, i, idx)?;
            let lower = if inst.param0 == CLIP_BOUND_NONE {
                None
            } else {
                Some(f32_literal(self.param_f32(inst.param0, i, idx)?, idx)?)
            };
            let upper = if inst.param1 == CLIP_BOUND_NONE {
                None
            } else {
                Some(f32_literal(self.param_f32(inst.param1, i, idx)?, idx)?)
            };
            match (lower, upper) {
                (Some(lo), Some(hi)) => {
                    self.line(&format!("{slot} = clamp({slot}, {lo}, {hi});"));
                }
                (Some(lo), None) => self.line(&format!("{slot} = max({slot}, {lo});")),
                (None, Some(hi)) => self.line(&format!("{slot} = min({slot}, {hi});")),
                (None, None) => {}
            }
        }
        Ok(())
    }

    fn emit_elem_wise_buffers(
        &mut self,
        idx: usize,
        inst: &Inst,
        op: &str,
    ) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        let input_count = inst.param1;
        if input_count == 0 {
            return Err(inst_err(idx, "element-wise buffers op with zero inputs"));
        }
        let mut sources = Vec::with_capacity(input_count as usize);
        for j in 0..input_count {
            sources.push(self.param_u32(inst.param0, j, idx)?);
        }
        for i in 0..inst.data_size {
            let mut terms = Vec::with_capacity(sources.len());
            for source in &sources {
                terms.push(self.cb(*source, i, idx)?);
            }
            let dst = self.cb(inst.output_ptr, i, idx)?;
            self.line(&format!("{dst} = {};", balanced_tree(terms, op)));
        }
        Ok(())
    }

    fn emit_buffer_heads(
        &mut self,
        idx: usize,
        inst: &Inst,
        op: &str,
    ) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        let num_heads = inst.param1;
        if num_heads == 0 || !inst.data_size.is_multiple_of(num_heads) {
            return Err(inst_err(
                idx,
                format!(
                    "buffer-heads size {} is not divisible into {num_heads} heads",
                    inst.data_size
                ),
            ));
        }
        let head_dim = inst.data_size / num_heads;
        for i in 0..inst.data_size {
            let dst = self.cb(inst.output_ptr, i, idx)?;
            let data = self.cb(inst.input_ptr, i, idx)?;
            let head = self.cb(inst.param0, i / head_dim, idx)?;
            self.line(&format!("{dst} = {data} {op} {head};"));
        }
        Ok(())
    }

    fn emit_reduce_sum(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        let terms: Vec<String> = (0..inst.data_size)
            .map(|i| self.cb(inst.input_ptr, i, idx))
            .collect::<Result<_, _>>()?;
        let dst = self.cb(inst.output_ptr, 0, idx)?;
        self.line(&format!("{dst} = {};", balanced_tree(terms, "+")));
        Ok(())
    }

    fn emit_layer_norm(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        if inst.data_size == 0 {
            return Err(inst_err(idx, "LAYER_NORM size must be positive"));
        }
        let epsilon = f32::from_bits(inst.param2);
        if !(epsilon.is_finite() && epsilon >= 0.0) {
            return Err(inst_err(
                idx,
                format!("invalid LAYER_NORM epsilon {epsilon}"),
            ));
        }
        let n = f32_literal(inst.data_size as f32, idx)?;
        let eps = f32_literal(epsilon, idx)?;
        let inputs: Vec<String> = (0..inst.data_size)
            .map(|i| self.cb(inst.input_ptr, i, idx))
            .collect::<Result<_, _>>()?;
        let diffs: Vec<String> = inputs
            .iter()
            .map(|s| format!("(({s} - ln_mean) * ({s} - ln_mean))"))
            .collect();
        self.line("{");
        self.line(&format!(
            "    let ln_mean = ({}) / {n};",
            balanced_tree(inputs.clone(), "+")
        ));
        self.line(&format!(
            "    let ln_var = ({}) / {n};",
            balanced_tree(diffs, "+")
        ));
        self.line(&format!("    let ln_inv = 1.0 / sqrt(ln_var + {eps});"));
        for (i, src) in inputs.iter().enumerate() {
            let i = i as u32;
            let dst = self.cb(inst.output_ptr, i, idx)?;
            let gain = f32_literal(self.param_f32(inst.param0, i, idx)?, idx)?;
            let bias = f32_literal(self.param_f32(inst.param1, i, idx)?, idx)?;
            self.line(&format!(
                "    {dst} = ({src} - ln_mean) * ln_inv * {gain} + {bias};"
            ));
        }
        self.line("}");
        Ok(())
    }

    fn emit_embedding(&mut self, idx: usize, inst: &Inst) -> Result<(), GpuModelError> {
        self.check_elementwise_size(inst.data_size, idx)?;
        let (rows, dim) = (inst.param1, inst.data_size);
        if rows == 0 || dim == 0 {
            return Err(inst_err(idx, "EMBEDDING rows and dim must be positive"));
        }
        let weights_base = self.weights_offset.saturating_add(inst.param0);
        let last = rows
            .checked_mul(dim)
            .and_then(|n| n.checked_sub(1))
            .ok_or_else(|| inst_err(idx, "EMBEDDING table size overflow"))?;
        self.weight(weights_base, last, idx)?;
        let id_expr = self.cb(inst.input_ptr, 0, idx)?;
        let rows_f32 = f32_literal(rows as f32, idx)?;
        let max_row = rows - 1;
        self.line("{");
        self.line(&format!("    let emb_raw = round({id_expr});"));
        self.line(&format!(
            "    let emb_row = select(0u, min(u32(min(emb_raw, {rows_f32})), {max_row}u), emb_raw >= 0.0);"
        ));
        self.line(&format!(
            "    let emb_off = model_offset + {weights_base}u + emb_row * {dim}u;"
        ));
        for i in 0..dim {
            let dst = self.cb(inst.output_ptr, i, idx)?;
            self.line(&format!("    {dst} = model_data[emb_off + {i}u];"));
        }
        self.line("}");
        Ok(())
    }
}
