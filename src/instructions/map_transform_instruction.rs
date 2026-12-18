//! MAP_TRANSFORM.

use crate::errors::InstructionModelError;
use crate::instructions::Instruction;
use std::collections::HashMap;

/// Keys round to nearest, ties to even. Nonfinite and out-of-range keys use the default.
#[derive(Clone)]
pub struct MapTransformInstruction {
    input_ptr: usize,
    output_ptr: usize,
    data_size: usize,
    default_value: Vec<f32>,
    map: HashMap<i32, Vec<f32>>,
}

impl MapTransformInstruction {
    /// Keys that do not parse as `i32` are ignored.
    pub fn new(
        input_ptr: usize,
        output_ptr: usize,
        data_size: usize,
        map: &HashMap<String, Vec<f32>>,
        default_value: &[f32],
    ) -> Self {
        Self {
            input_ptr,
            output_ptr,
            data_size,
            default_value: default_value.to_vec(),
            map: map
                .iter()
                .filter_map(|(k, v)| k.parse::<i32>().ok().map(|key| (key, v.clone())))
                .collect(),
        }
    }
}

impl Instruction for MapTransformInstruction {
    super::instruction_common!();

    fn apply(&self, buffer: &mut [f32]) -> Result<(), InstructionModelError> {
        let key = buffer[self.input_ptr].round_ties_even();
        let values = if (-2147483648.0..2147483648.0).contains(&key) {
            self.map.get(&(key as i32)).unwrap_or(&self.default_value)
        } else {
            &self.default_value
        };
        for (i, &value) in values.iter().enumerate().take(self.data_size) {
            buffer[self.output_ptr + i] = value;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_like_numpy_and_rejects_nonfinite_or_overflowing_keys() {
        let map = HashMap::from([
            ("0".into(), vec![10.0]),
            ("2".into(), vec![12.0]),
            ("-2".into(), vec![8.0]),
            (i32::MIN.to_string(), vec![4.0]),
            (i32::MAX.to_string(), vec![3.0]),
        ]);
        let instruction = MapTransformInstruction::new(0, 1, 1, &map, &[7.0]);
        for (key, expected) in [
            (-0.5, 10.0),
            (0.5, 10.0),
            (1.5, 12.0),
            (2.5, 12.0),
            (-2.5, 8.0),
            (i32::MIN as f32, 4.0),
            (2147483648.0, 7.0),
            (-2147483904.0, 7.0),
            (f32::INFINITY, 7.0),
            (f32::NEG_INFINITY, 7.0),
            (f32::NAN, 7.0),
        ] {
            let mut buffer = [key, 0.0];
            instruction.apply(&mut buffer).unwrap();
            assert_eq!(buffer[1], expected, "key {key}");
        }
    }
}
