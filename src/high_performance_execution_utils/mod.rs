//! Instruction dependency graph derived from buffer read/write patterns.

use std::collections::HashSet;

use crate::errors::UnusedComputationError;
use crate::instruction_model_info::InstructionInfo;

/// A node in the execution graph representing a single instruction.
#[derive(Debug, Clone)]
pub struct ExecutionNode {
    /// Index of this instruction in the instructions vector.
    pub instruction_index: usize,
    /// Number of parent nodes that must complete before this node can execute.
    pub dependency_count: usize,
    /// Indices of child nodes that depend on this node's output.
    pub children: Vec<usize>,
}

/// The parallel execution graph built from instruction dependencies.
#[derive(Debug, Clone)]
pub struct ParallelExecutionGraph {
    /// All nodes in the graph, one per instruction.
    pub nodes: Vec<ExecutionNode>,
    /// Indices of root nodes (nodes with no dependencies on other instructions).
    pub root_indices: Vec<usize>,
    /// Whether the graph has parallelization opportunities.
    pub is_parallelizable: bool,
    /// Per buffer, the nodes that last wrote to it.
    pub buffer_last_nodes: Vec<Vec<usize>>,
}

/// Step-by-step [`ParallelExecutionGraph`] construction (exposes intermediate state).
#[derive(Debug, Clone)]
pub struct ParallelExecutionGraphBuilder<'a> {
    instructions: &'a [InstructionInfo],
    buffer_last_nodes: Vec<Vec<usize>>,
    buffer_readers: Vec<Vec<usize>>,
    output_read: Vec<bool>,
    nodes: Vec<ExecutionNode>,
    root_indices: Vec<usize>,
    current_index: usize,
}

impl<'a> ParallelExecutionGraphBuilder<'a> {
    /// Creates a new builder for the given instructions and buffer count.
    pub fn new(instructions: &'a [InstructionInfo], num_buffers: usize) -> Self {
        Self {
            instructions,
            buffer_last_nodes: vec![Vec::new(); num_buffers],
            buffer_readers: vec![Vec::new(); num_buffers],
            output_read: Vec::with_capacity(instructions.len()),
            nodes: Vec::with_capacity(instructions.len()),
            root_indices: Vec::new(),
            current_index: 0,
        }
    }

    /// Returns the current buffer_last_nodes state.
    pub fn buffer_last_nodes(&self) -> &[Vec<usize>] {
        &self.buffer_last_nodes
    }

    /// Returns the current nodes.
    pub fn nodes(&self) -> &[ExecutionNode] {
        &self.nodes
    }

    /// Returns the current root indices.
    pub fn root_indices(&self) -> &[usize] {
        &self.root_indices
    }

    /// Returns the current instruction index (how many have been processed).
    pub fn current_index(&self) -> usize {
        self.current_index
    }

    /// Returns true if all instructions have been processed.
    pub fn is_complete(&self) -> bool {
        self.current_index >= self.instructions.len()
    }

    /// Processes the next instruction; `Ok(false)` once all are processed.
    pub fn step(&mut self) -> Result<bool, UnusedComputationError> {
        if self.is_complete() {
            return Ok(false);
        }

        let inst_index = self.current_index;
        let instruction_info = &self.instructions[inst_index];
        let inputs = instruction_info.get_inputs();
        let output_index = instruction_info.output();
        let mut parents = HashSet::new();
        for &input in &inputs {
            for &writer in &self.buffer_last_nodes[input] {
                parents.insert(writer);
                self.output_read[writer] = true;
            }
        }
        // WAR edges keep prior readers ahead of an overwrite of `output_index`.
        parents.extend(self.buffer_readers[output_index].iter().copied());
        if instruction_info.supports_partial_write() {
            // WAW edges order partial writes after any prior full writer on `output_index`.
            for &writer in &self.buffer_last_nodes[output_index] {
                if !self.instructions[writer].supports_partial_write() {
                    parents.insert(writer);
                }
            }
        }

        let new_node_idx = self.nodes.len();
        self.output_read.push(false);
        self.nodes.push(ExecutionNode {
            instruction_index: inst_index,
            // Roots count as having one dependency so execution can treat all nodes alike.
            dependency_count: parents.len().max(1),
            children: Vec::new(),
        });
        if parents.is_empty() {
            self.root_indices.push(new_node_idx);
        }
        for &parent_idx in &parents {
            self.nodes[parent_idx].children.push(new_node_idx);
        }

        if instruction_info.supports_partial_write() {
            self.buffer_last_nodes[output_index].push(new_node_idx);
        } else {
            if let Some(&prev) = self.buffer_last_nodes[output_index]
                .iter()
                .find(|&&prev| !self.output_read[prev])
            {
                return Err(UnusedComputationError {
                    instruction_index: prev,
                    buffer_index: output_index,
                    overwritten_by: inst_index,
                });
            }
            self.buffer_last_nodes[output_index] = vec![new_node_idx];
        }

        self.buffer_readers[output_index].clear();
        for &input in &inputs {
            if input != output_index && self.buffer_readers[input].last() != Some(&new_node_idx) {
                self.buffer_readers[input].push(new_node_idx);
            }
        }

        self.current_index += 1;
        Ok(true)
    }

    /// Processes all remaining instructions and builds the final graph.
    pub fn build(mut self) -> Result<ParallelExecutionGraph, UnusedComputationError> {
        while self.step()? {}

        let mut depth = vec![1usize; self.nodes.len()];
        for (idx, node) in self.nodes.iter().enumerate() {
            let next = depth[idx] + 1;
            for &child in &node.children {
                depth[child] = depth[child].max(next);
            }
        }
        let is_parallelizable = depth.into_iter().max().unwrap_or(0) < self.nodes.len();

        Ok(ParallelExecutionGraph {
            nodes: self.nodes,
            root_indices: self.root_indices,
            is_parallelizable,
            buffer_last_nodes: self.buffer_last_nodes,
        })
    }
}

impl ParallelExecutionGraph {
    /// Builds the dependency graph; partial writers (COPY, COPY_MASKED, MAP_TRANSFORM) accumulate
    /// as co-owners of their output buffer. Errors when a full write overwrites an unread result.
    pub fn build(
        instructions: &[InstructionInfo],
        num_buffers: usize,
    ) -> Result<Self, UnusedComputationError> {
        ParallelExecutionGraphBuilder::new(instructions, num_buffers).build()
    }

    /// Returns true if the graph can benefit from parallel execution.
    pub fn is_parallelizable(&self) -> bool {
        self.is_parallelizable
    }

    /// Returns the number of nodes in the graph.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns true if the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

#[cfg(test)]
mod tests;
