//! GPU vs CPU bulk inference benchmark
//!
//! Compares performance of:
//! - CPU inference (single-threaded and parallel)
//! - GPU bulk inference
//!
//! Run with: cargo run --release --bin gpu_benchmark

use instmodel_inference::activation::Activation;
use instmodel_inference::gpu::GpuModel;
use instmodel_inference::instruction_model::InstructionModel;
use instmodel_inference::instruction_model_info::{
    DotInstructionInfo, InstructionInfo, InstructionModelInfo,
};
use instmodel_inference::parallel_predict::PredictConfig;
use pollster::FutureExt;
use std::time::Instant;

mod runner;
use runner::benchmark_gpu;

const TOTAL_INPUTS: usize = 10_000_000;
const FEATURE_SIZE: usize = 40;
const OUTPUT_SIZE: usize = 2;
const HIDDEN_SIZE: usize = 300;

fn create_benchmark_model() -> InstructionModelInfo {
    // MLP: 40 -> 300 (relu) -> 32 (relu) -> 2 (sigmoid)
    // This is a bigger model to make GPU advantage more noticeable
    InstructionModelInfo {
        features: None,
        feature_size: Some(FEATURE_SIZE),
        computation_buffer_sizes: vec![FEATURE_SIZE, HIDDEN_SIZE, 32, OUTPUT_SIZE],
        instructions: vec![
            InstructionInfo::Dot(DotInstructionInfo {
                input: 0,
                output: 1,
                weights: 0,
                activation: Some(Activation::Relu),
            }),
            InstructionInfo::Dot(DotInstructionInfo {
                input: 1,
                output: 2,
                weights: 1,
                activation: Some(Activation::Relu),
            }),
            InstructionInfo::Dot(DotInstructionInfo {
                input: 2,
                output: 3,
                weights: 2,
                activation: Some(Activation::Sigmoid),
            }),
        ],
        weights: vec![
            // Layer 1: 40 -> 300
            (0..HIDDEN_SIZE)
                .map(|i| {
                    (0..FEATURE_SIZE)
                        .map(|j| ((i * FEATURE_SIZE + j) as f32 * 0.001) - 0.2)
                        .collect()
                })
                .collect(),
            // Layer 2: 300 -> 32
            (0..32)
                .map(|i| {
                    (0..HIDDEN_SIZE)
                        .map(|j| ((i * HIDDEN_SIZE + j) as f32 * 0.0005) - 0.15)
                        .collect()
                })
                .collect(),
            // Layer 3: 32 -> 2
            (0..OUTPUT_SIZE)
                .map(|i| {
                    (0..32)
                        .map(|j| ((i * 32 + j) as f32 * 0.02) - 0.3)
                        .collect()
                })
                .collect(),
        ],
        bias: vec![
            vec![0.1; HIDDEN_SIZE],
            vec![0.05; 32],
            vec![0.0; OUTPUT_SIZE],
        ],
        ..InstructionModelInfo::default()
    }
}

fn generate_random_inputs(count: usize, feature_size: usize) -> Vec<f32> {
    // Simple pseudo-random generation for reproducibility
    let mut data = Vec::with_capacity(count * feature_size);
    let mut seed: u64 = 12345;

    for _ in 0..(count * feature_size) {
        // LCG random number generator
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let val = ((seed >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0;
        data.push(val);
    }

    data
}

fn benchmark_cpu_parallel(
    model: &InstructionModel,
    inputs: &[f32],
    num_threads: usize,
) -> (Vec<f32>, f64) {
    let config = PredictConfig::new().with_threads(num_threads);

    let start = Instant::now();
    let result = model
        .predict_parallel(inputs, config)
        .expect("CPU parallel prediction failed");
    let elapsed = start.elapsed().as_secs_f64();

    (result.as_slice().to_vec(), elapsed)
}

fn verify_results(cpu_outputs: &[f32], gpu_outputs: &[f32], tolerance: f32) -> (bool, f32) {
    if cpu_outputs.len() != gpu_outputs.len() {
        return (false, f32::MAX);
    }

    let mut max_diff: f32 = 0.0;
    for (cpu, gpu) in cpu_outputs.iter().zip(gpu_outputs.iter()) {
        let diff = (cpu - gpu).abs();
        max_diff = max_diff.max(diff);
    }

    (max_diff < tolerance, max_diff)
}

fn main() {
    println!("=== GPU vs CPU Bulk Inference Benchmark ===\n");
    println!("Configuration:");
    println!("  Total inputs: {}", TOTAL_INPUTS);
    println!("  Feature size: {}", FEATURE_SIZE);
    println!("  Hidden size:  {}", HIDDEN_SIZE);
    println!("  Output size:  {}", OUTPUT_SIZE);
    println!(
        "  Model: MLP {} -> {} (relu) -> 32 (relu) -> {} (sigmoid)\n",
        FEATURE_SIZE, HIDDEN_SIZE, OUTPUT_SIZE
    );

    // Create model
    println!("Creating model...");
    let info = create_benchmark_model();
    let cpu_model = InstructionModel::new(info.clone()).expect("Failed to create CPU model");
    let gpu_model = GpuModel::from_info(&info).expect("Failed to create GPU model");
    println!("  Model data size: {} bytes\n", gpu_model.as_bytes().len());

    // Generate inputs
    println!("Generating {} random inputs...", TOTAL_INPUTS);
    let inputs = generate_random_inputs(TOTAL_INPUTS, FEATURE_SIZE);
    println!(
        "  Input data size: {:.2} MB\n",
        (inputs.len() * 4) as f64 / 1_000_000.0
    );

    // Get number of CPU cores
    let num_cores = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);

    // CPU single-threaded benchmark (using predict_parallel with 1 thread)
    println!("Running CPU single-threaded benchmark...");
    let (cpu_single_outputs, cpu_single_time) = benchmark_cpu_parallel(&cpu_model, &inputs, 1);
    let cpu_single_throughput = TOTAL_INPUTS as f64 / cpu_single_time;
    println!("  Time: {:.3} s", cpu_single_time);
    println!(
        "  Throughput: {:.0} inferences/sec\n",
        cpu_single_throughput
    );

    // CPU Parallel benchmark
    println!("Running CPU parallel benchmark ({} threads)...", num_cores);
    let (cpu_par_outputs, cpu_par_time) = benchmark_cpu_parallel(&cpu_model, &inputs, num_cores);
    let cpu_par_throughput = TOTAL_INPUTS as f64 / cpu_par_time;
    println!("  Time: {:.3} s", cpu_par_time);
    println!("  Throughput: {:.0} inferences/sec\n", cpu_par_throughput);

    // Verify CPU parallel matches CPU single-threaded
    let (cpu_match, cpu_diff) = verify_results(&cpu_single_outputs, &cpu_par_outputs, 1e-6);
    println!(
        "  CPU parallel matches single-threaded: {} (max diff: {:.2e})\n",
        if cpu_match { "YES" } else { "NO" },
        cpu_diff
    );

    // GPU benchmark
    println!("Running GPU benchmark...");
    let (gpu_outputs, gpu_time, read_time) = benchmark_gpu(&gpu_model, &inputs).block_on();
    let gpu_throughput = TOTAL_INPUTS as f64 / gpu_time;
    let gpu_total_time = gpu_time + read_time;
    let gpu_total_throughput = TOTAL_INPUTS as f64 / gpu_total_time;
    println!("  Compute time: {:.3} s", gpu_time);
    println!("  Read time:    {:.3} s", read_time);
    println!("  Total time:   {:.3} s", gpu_total_time);
    println!(
        "  Throughput (compute only): {:.0} inferences/sec",
        gpu_throughput
    );
    println!(
        "  Throughput (with readback): {:.0} inferences/sec\n",
        gpu_total_throughput
    );

    // Verify GPU matches CPU (use 1e-4 tolerance for GPU floating point differences)
    let (gpu_match, gpu_diff) = verify_results(&cpu_single_outputs, &gpu_outputs, 1e-4);
    println!(
        "GPU matches CPU: {} (max diff: {:.2e})\n",
        if gpu_match { "YES" } else { "NO" },
        gpu_diff
    );

    // Summary
    println!("=== Summary ===");
    println!(
        "CPU single-thread:  {:>10.0} inf/s (baseline)",
        cpu_single_throughput
    );
    println!(
        "CPU parallel ({}t): {:>10.0} inf/s ({:.1}x speedup)",
        num_cores,
        cpu_par_throughput,
        cpu_par_throughput / cpu_single_throughput
    );
    println!(
        "GPU (compute only): {:>10.0} inf/s ({:.1}x vs single, {:.1}x vs parallel)",
        gpu_throughput,
        gpu_throughput / cpu_single_throughput,
        gpu_throughput / cpu_par_throughput
    );
    println!(
        "GPU (with readback):{:>10.0} inf/s ({:.1}x vs single, {:.1}x vs parallel)",
        gpu_total_throughput,
        gpu_total_throughput / cpu_single_throughput,
        gpu_total_throughput / cpu_par_throughput
    );

    println!("\n=== Note ===");
    println!("This benchmark measures BULK inference with CPU<->GPU data transfer.");
    println!("The GPU library is designed for EMBEDDED inference within GPU kernels");
    println!("(e.g., RL simulations) where model data stays on GPU and no transfers occur.");
    println!("In embedded scenarios, GPU advantage would be significantly higher.");
}
