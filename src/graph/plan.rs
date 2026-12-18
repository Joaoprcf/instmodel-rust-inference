//! Weightless planning: DAG → ordered instruction list + buffer table +
//! [`ParamLayout`].
//!
//! Two iterative passes (explicit stacks, no recursion):
//!
//! 1. **Consumer-edge counting** from the output — an op consuming the same
//!    buffer twice counts two edges. The visited set doubles as the
//!    reachability set for the unused-input check.
//! 2. **Post-order emission** — declared inputs are pre-registered as buffers
//!    `0..n`; nodes are memoized on `Rc` address, so fan-out compiles once.
//!    In-place ops (activation / clip / add_const / mul_const) fuse onto their
//!    input's buffer iff that buffer has exactly one consumer edge, is not a
//!    declared input, and the node is not the graph output; otherwise a `COPY`
//!    into a fresh buffer precedes the in-place instruction. Post-order
//!    guarantees the output lands in the last computation buffer (the
//!    executor's output convention); a declared-input output gets a trailing
//!    `COPY`.

use std::collections::{HashMap, HashSet};

mod emit;

use crate::errors::GraphError;
use crate::instruction_model_info::{CopyInstructionInfo, InstructionInfo};
use crate::params::ParamLayout;

use super::ModelGraph;
use super::buffer::{Buffer, BufferId};
use super::op::{Constant, Op};
use super::weights::WeightId;

/// Everything about the compiled model except the parameter values.
pub(crate) struct Plan {
    pub(crate) layout: ParamLayout,
    pub(crate) instructions: Vec<InstructionInfo>,
    pub(crate) buffer_sizes: Vec<usize>,
    pub(crate) parameters: Vec<Vec<f32>>,
    pub(crate) maps: Vec<HashMap<String, Vec<f32>>>,
    pub(crate) features: Option<Vec<String>>,
    pub(crate) feature_size: usize,
}

#[derive(Clone, Copy)]
enum VisitState {
    InProgress,
    Done(usize),
}

struct Planner {
    buffer_sizes: Vec<usize>,
    instructions: Vec<InstructionInfo>,
    parameters: Vec<Vec<f32>>,
    maps: Vec<HashMap<String, Vec<f32>>>,
    /// Weight sharing: handle → slot (== DOT/ATTENTION `weights` index).
    visited_weights: HashMap<WeightId, usize>,
    /// `[out, in]` per slot, in first-seen (emission) order.
    weight_shapes: Vec<[usize; 2]>,
}

/// Weightless planning pass: traversal + structural validation + layout.
pub(crate) fn plan(graph: &ModelGraph) -> Result<Plan, GraphError> {
    if graph.inputs.is_empty() {
        return Err(GraphError::NoInputs);
    }

    let mut states: HashMap<BufferId, VisitState> = HashMap::new();
    let mut planner = Planner {
        buffer_sizes: Vec::new(),
        instructions: Vec::new(),
        parameters: Vec::new(),
        maps: Vec::new(),
        visited_weights: HashMap::new(),
        weight_shapes: Vec::new(),
    };

    // Declared inputs occupy buffers 0..n and seed the visited map so the
    // traversal resolves them as leaves.
    let mut features: Vec<String> = Vec::new();
    let mut feature_size = 0usize;
    for input in &graph.inputs {
        if input.size() == 0 {
            return Err(GraphError::ZeroSizedInput);
        }
        if states.contains_key(&input.id()) {
            return Err(GraphError::DuplicateInput);
        }
        let names = input.features();
        if !names.is_empty() {
            if names.len() != input.size() {
                return Err(GraphError::FeatureNamesLengthMismatch {
                    expected: input.size(),
                    got: names.len(),
                });
            }
            for name in names {
                if name.contains('[') || name.contains(']') {
                    return Err(GraphError::InvalidFeatureName { name: name.clone() });
                }
            }
        }
        let index = planner.buffer_sizes.len();
        planner.buffer_sizes.push(input.size());
        states.insert(input.id(), VisitState::Done(index));
        features.extend(names.iter().cloned());
        feature_size += input.size();
    }

    let (consumer_edges, reached) = count_consumer_edges(graph);
    for input in &graph.inputs {
        if !reached.contains(&input.id()) {
            return Err(GraphError::InputNotVisited);
        }
    }

    // Post-order emission. A node is expanded once (marked in-progress, left
    // on the stack, operands pushed above it); when it resurfaces every
    // operand is done, so it emits. Duplicate frames from fan-out resolve to
    // done and pop silently.
    let output_id = graph.output.id();
    let mut stack: Vec<Buffer> = vec![graph.output.clone()];
    while let Some(top) = stack.last().cloned() {
        match states.get(&top.id()).copied() {
            Some(VisitState::Done(_)) => {
                stack.pop();
            }
            Some(VisitState::InProgress) => {
                let index = planner.emit(&top, &states, &consumer_edges, output_id)?;
                states.insert(top.id(), VisitState::Done(index));
                stack.pop();
            }
            None => {
                // Declared inputs are pre-registered, so an unvisited
                // producerless buffer was never declared.
                if top.producer().is_none() {
                    return Err(GraphError::UndeclaredInput);
                }
                states.insert(top.id(), VisitState::InProgress);
                // Operands are pushed in reverse so the leftmost one is
                // processed first: buffer indices and weight slots follow
                // declaration order (left-to-right post-order).
                for input in top.inputs().iter().rev() {
                    match states.get(&input.id()).copied() {
                        Some(VisitState::Done(_)) => {}
                        Some(VisitState::InProgress) => {
                            // An in-progress operand means the operand is an
                            // ancestor on the DFS stack — impossible for the
                            // acyclic Rc graphs the builder produces.
                            return Err(GraphError::Internal {
                                message: "cycle detected during graph traversal".to_string(),
                            });
                        }
                        None => stack.push(input.clone()),
                    }
                }
            }
        }
    }

    let mut output_index = match states.get(&output_id).copied() {
        Some(VisitState::Done(index)) => index,
        _ => {
            return Err(GraphError::Internal {
                message: "output was not compiled".to_string(),
            });
        }
    };

    // A declared input as the output must still be materialized into a fresh
    // (last) buffer to satisfy the executor's output convention.
    if graph.output.is_input() {
        let copied = planner.alloc(planner.buffer_sizes[output_index], "output")?;
        planner
            .instructions
            .push(InstructionInfo::Copy(CopyInstructionInfo {
                input: output_index,
                output: copied,
                internal_index: 0,
            }));
        output_index = copied;
    }

    if output_index + 1 != planner.buffer_sizes.len() {
        return Err(GraphError::Internal {
            message: format!(
                "output buffer {} is not the last computation buffer {}",
                output_index,
                planner.buffer_sizes.len() - 1
            ),
        });
    }

    // Only expose feature names when every input scalar is named; a partial
    // list would disagree with `feature_size`.
    let features = if features.len() == feature_size {
        Some(features)
    } else {
        None
    };

    Ok(Plan {
        layout: ParamLayout::from_shapes(&planner.weight_shapes),
        instructions: planner.instructions,
        buffer_sizes: planner.buffer_sizes,
        parameters: planner.parameters,
        maps: planner.maps,
        features,
        feature_size,
    })
}

/// Iterative DFS from the output counting consumer edges per node (an op
/// consuming the same buffer twice counts two edges). Returns the edge counts
/// and the set of nodes reachable from the output.
fn count_consumer_edges(graph: &ModelGraph) -> (HashMap<BufferId, usize>, HashSet<BufferId>) {
    let mut edges: HashMap<BufferId, usize> = HashMap::new();
    let mut visited: HashSet<BufferId> = HashSet::new();
    let mut stack: Vec<Buffer> = vec![graph.output.clone()];
    visited.insert(graph.output.id());
    while let Some(node) = stack.pop() {
        for input in node.inputs() {
            *edges.entry(input.id()).or_insert(0) += 1;
            if visited.insert(input.id()) {
                stack.push(input.clone());
            }
        }
    }
    (edges, visited)
}

impl Planner {
    fn alloc(&mut self, size: usize, op: &'static str) -> Result<usize, GraphError> {
        if size == 0 {
            return Err(GraphError::ZeroSizedBuffer { op });
        }
        let index = self.buffer_sizes.len();
        self.buffer_sizes.push(size);
        Ok(index)
    }

    /// Returns the weight slot for `weight`, allocating one on first sight and
    /// validating shape agreement on reuse (sharing).
    fn weight_slot(&mut self, weight: WeightId, shape: [usize; 2]) -> Result<usize, GraphError> {
        if let Some(&slot) = self.visited_weights.get(&weight) {
            if self.weight_shapes[slot] != shape {
                return Err(GraphError::SharedWeightShapeMismatch {
                    weight: weight.0,
                    first: self.weight_shapes[slot],
                    again: shape,
                });
            }
            return Ok(slot);
        }
        let slot = self.weight_shapes.len();
        self.weight_shapes.push(shape);
        self.visited_weights.insert(weight, slot);
        Ok(slot)
    }

    /// Resolves a [`Constant`] to a parameters slot of exactly `size` values.
    fn push_constant(&mut self, value: &Constant, size: usize) -> Result<usize, GraphError> {
        let resolved = match value {
            Constant::Scalar(v) => vec![*v; size],
            Constant::PerElement(values) => {
                if values.len() != size {
                    return Err(GraphError::ConstantLengthMismatch {
                        expected: size,
                        got: values.len(),
                    });
                }
                values.clone()
            }
        };
        let index = self.parameters.len();
        self.parameters.push(resolved);
        Ok(index)
    }

    /// Buffer an in-place op should mutate: the input's own buffer when fusion
    /// is safe, otherwise a fresh copy of it.
    fn in_place_target(
        &mut self,
        node: &Buffer,
        input_index: usize,
        consumer_edges: &HashMap<BufferId, usize>,
        output_id: BufferId,
        op: &'static str,
    ) -> Result<usize, GraphError> {
        let input = &node.inputs()[0];
        let single_consumer = consumer_edges.get(&input.id()).copied().unwrap_or(0) == 1;
        if single_consumer && !input.is_input() && node.id() != output_id {
            return Ok(input_index);
        }
        let copied = self.alloc(self.buffer_sizes[input_index], op)?;
        self.instructions
            .push(InstructionInfo::Copy(CopyInstructionInfo {
                input: input_index,
                output: copied,
                internal_index: 0,
            }));
        Ok(copied)
    }
}

#[cfg(test)]
mod tests;
