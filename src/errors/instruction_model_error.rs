use thiserror::Error;

mod detail;
pub use detail::*;

/// Errors from model construction, validation or execution (`#[non_exhaustive]`).
#[derive(Error, Debug)]
#[non_exhaustive]
pub enum InstructionModelError {
    #[error("Invalid feature format: {feature}")]
    InvalidFeatureFormat { feature: String },

    #[error("Feature size mismatch: expected {expected} but got {actual} from features")]
    FeatureSizeMismatch { expected: usize, actual: usize },

    #[error(
        "Invalid feature size: expected cumulative capacity {expected} but got {actual}: {capacities:?}"
    )]
    InvalidFeatureSize {
        expected: usize,
        actual: usize,
        capacities: Vec<usize>,
    },

    #[error("Features or feature size must be provided")]
    MissingFeatures,

    #[error("At least one layer is required")]
    NoLayersProvided,

    #[error("At least one instruction is required")]
    NoInstructionsProvided,

    #[error("The numbers of bias and weights must be the same")]
    BiasWeightsMismatch,

    #[error("The number of weights/bias must not exceed the number instructions")]
    TooManyWeightsForInstructions,

    #[error("The size of the weights exceeds the maximum allowed size: {actual} > {max}")]
    WeightSizeExceedsLimit { actual: usize, max: usize },

    #[error(
        "The computation buffer array size exceeds the maximum allowed elements: {actual} > {max}"
    )]
    ComputationBufferSizeExceedsLimit { actual: usize, max: usize },

    #[error("Feature size cannot be negative: {size}")]
    NegativeFeatureSize { size: isize },

    #[error("The size of the layer must be greater than 0")]
    InvalidLayerSize,

    #[error("The size of the unified computation buffer must be greater than 0")]
    InvalidUnifiedBufferSize,

    #[error("The size of the input layer must be greater than or equal to 0")]
    InvalidInputLayerSize,

    #[error("Computation buffer cannot be null")]
    NullComputationBuffer,

    #[error("Computation needs {required_size} values, received {buffer_size}")]
    ComputationBufferTooSmall {
        buffer_size: usize,
        required_size: usize,
    },

    #[error("{feature_size} features exceed buffer size {buffer_size}")]
    FeatureSizeExceedsBufferSize {
        feature_size: usize,
        buffer_size: usize,
    },

    #[error("The {label} {index} must be within the layer sizes")]
    BufferIndexOutOfBounds { label: String, index: usize },

    #[error("The weights {index} must be within the number of weights")]
    WeightsIndexOutOfBounds { index: usize },

    #[error("Expected {output_size} weight rows, received {weights_rows}")]
    WeightsRowSizeMismatch {
        weights_rows: usize,
        output_size: usize,
    },

    #[error(
        "The size of the bias in index {bias_index} must match the output layer size at index {output_index}: {bias_size} != {output_size}"
    )]
    BiasOutputSizeMismatch {
        bias_index: usize,
        output_index: usize,
        bias_size: usize,
        output_size: usize,
    },

    #[error(
        "The size of the columns of weights must match the input layer size at index {input_index}: {weights_columns} != {input_size}"
    )]
    WeightsColumnSizeMismatch {
        input_index: usize,
        weights_columns: usize,
        input_size: usize,
    },

    #[error("The input and output indexes must be different on a {instruction_type} instruction")]
    SameInputOutputIndexes { instruction_type: String },

    #[error("The internal index must be greater than or equal to 0")]
    NegativeInternalIndex,

    #[error(
        "The internal index {internal_index} plus the data size {data_size} must be less than or equal to the output size {output_size}"
    )]
    InternalIndexOutOfBounds {
        internal_index: usize,
        data_size: usize,
        output_size: usize,
    },

    #[error("The internal indexes must not be empty")]
    EmptyInternalIndexes,

    #[error("{indexes_size} indices exceed output size {output_size}")]
    TooManyInternalIndexes {
        indexes_size: usize,
        output_size: usize,
    },

    #[error("Index {invalid_index} exceeds input bounds for {input_size} inputs")]
    InternalIndexOutOfInputBounds {
        input_size: usize,
        invalid_index: usize,
    },

    #[error("The internal indexes on a masked copy instruction must be unique")]
    DuplicateInternalIndexes,

    #[error("The parameters index {index} must be within the number of parameters")]
    ParametersIndexOutOfBounds { index: usize },

    #[error(
        "The size of the parameters must match the target layer size at index {index}: {params_size} != {layer_size}"
    )]
    ParametersSizeMismatch {
        index: usize,
        params_size: usize,
        layer_size: usize,
    },

    #[error("The number of input buffers for elementwise operations must be at least 2")]
    InsufficientInputBuffers,

    #[error("Input {index} has size {actual_size}, expected {expected_size}")]
    InputBufferSizeMismatch {
        index: usize,
        actual_size: usize,
        expected_size: usize,
    },

    #[error("Data buffer size ({data_size}) must be divisible by heads buffer size ({heads_size})")]
    InvalidBufferHeadsSize { data_size: usize, heads_size: usize },

    #[error("MAP_TRANSFORM needs a positive output width")]
    InvalidMapSize,

    #[error("The map index {index} must be within the number of maps")]
    MapIndexOutOfBounds { index: usize },

    #[error("The internal input index {index} must be within the input size")]
    InternalInputIndexOutOfBounds { index: usize },

    #[error(
        "The internal output index {internal_output_index} plus the data size {data_size} must be less or equal than the output size {output_size}"
    )]
    InternalOutputIndexOutOfBounds {
        internal_output_index: usize,
        data_size: usize,
        output_size: usize,
    },

    #[error("MAP_TRANSFORM expected {data_size} defaults, received {default_size}")]
    DefaultValuesSizeMismatch {
        default_size: usize,
        data_size: usize,
    },

    #[error("The size of the map values must match the data size: {map_value_size} != {data_size}")]
    MapValuesSizeMismatch {
        map_value_size: usize,
        data_size: usize,
    },

    #[error("Map {map_index} contains non-integer key {key:?}")]
    InvalidMapKey { map_index: usize, key: String },

    #[error("The weights at index {index} are not used")]
    UnusedWeights { index: usize },

    #[error("The parameters at index {index} are not used")]
    UnusedParameters { index: usize },

    #[error("The map at index {index} is not used")]
    UnusedMap { index: usize },

    #[error("The instruction is not supported: {instruction}")]
    UnsupportedInstruction { instruction: String },

    #[error("Unexpected instruction type: {instruction_type}")]
    UnexpectedInstructionType { instruction_type: String },

    #[error("Null pointer exception: {message}")]
    NullPointer { message: String },

    #[error(
        "The number of rows in weights does not match bias size in index {index}: {bias_size} != {weights_size}"
    )]
    BiasWeightsSizeMismatch {
        index: usize,
        bias_size: usize,
        weights_size: usize,
    },

    #[error("The number of inputs must match the number of outputs in the validation data")]
    ValidationInputOutputMismatch,

    #[error("Expected {expected} inputs, received {provided}")]
    ValidationInputSizeMismatch { provided: usize, expected: usize },

    #[error("Row {index} has {provided} outputs, expected {expected}")]
    ValidationOutputSizeMismatch {
        index: usize,
        provided: usize,
        expected: usize,
    },

    #[error(
        "In validation case number {case_number}, applying inference on the following inputs: {inputs:?}, the expected outputs were: {expected:?}, the computed outputs were: {computed:?}"
    )]
    ValidationMismatch {
        case_number: usize,
        inputs: Vec<f32>,
        expected: Vec<f32>,
        computed: Vec<f32>,
    },

    #[error("The number of inputs must match the number of outputs")]
    InputOutputCountMismatch,

    #[error(
        "Instruction {instruction_index} wrote to buffer {buffer_index} but it was overwritten by instruction {overwritten_by} before being read"
    )]
    UnusedComputation {
        instruction_index: usize,
        buffer_index: usize,
        overwritten_by: usize,
    },

    #[error("Flat parameter vector length mismatch: expected {expected} but got {got}")]
    ThetaLengthMismatch { expected: usize, got: usize },

    #[error("Flat parameter operations are not supported: {reason}")]
    ThetaUnsupported { reason: String },

    #[error("Instruction {instruction_index} does not support cloning")]
    CloneUnsupported { instruction_index: usize },

    #[error(
        "Weights matrix {slot} is jagged: row {row} has {got} columns but row 0 has {expected}"
    )]
    JaggedWeightsMatrix {
        slot: usize,
        row: usize,
        expected: usize,
        got: usize,
    },

    #[error("Unsupported model format_version {version}")]
    UnsupportedFormatVersion { version: u32 },

    #[error("Instruction {instruction_index} ({instruction_type}) requires SequenceModel")]
    StatefulInstruction {
        instruction_index: usize,
        instruction_type: String,
    },

    #[error("{instruction_type} needs sequence state; run it through SequenceModel::step")]
    MissingSequenceState { instruction_type: String },

    #[error("Not a sequence model: {reason}")]
    NotSequenceModel { reason: String },

    #[error("Invalid sequence block: {reason}")]
    InvalidSequenceInfo { reason: String },

    #[error("The key/value slot {index} must be within the number of slots")]
    KvSlotIndexOutOfBounds { index: usize },

    #[error("The scanner {index} must be within the number of scanners")]
    ScannerIndexOutOfBounds { index: usize },

    #[error("The {state} {index} is referenced by more than one instruction")]
    SharedSequenceState { state: String, index: usize },

    #[error("The {state} {index} is not used by any instruction")]
    UnusedSequenceState { state: String, index: usize },

    #[error(
        "CAUSAL_ATTENTION uses {heads} heads and {kv_heads} key/value heads but slot {slot} declares {slot_heads} and {slot_kv_heads}"
    )]
    AttentionHeadsMismatch {
        slot: usize,
        heads: usize,
        kv_heads: usize,
        slot_heads: usize,
        slot_kv_heads: usize,
    },

    #[error("Output {index} has size {actual_size}, expected {expected_size}")]
    OutputBufferSizeMismatch {
        index: usize,
        actual_size: usize,
        expected_size: usize,
    },

    #[error("SEGMENT_FEATURES needs at least one row")]
    InvalidSegmentRows,

    #[error("LAYER_NORM epsilon must be finite and non-negative, got {epsilon}")]
    InvalidEpsilon { epsilon: f32 },

    #[error("EMBEDDING id {value} is outside the table of {rows} rows")]
    EmbeddingIdOutOfRange { value: f32, rows: usize },

    #[error("Token {token} is outside the vocabulary of {vocab_size} tokens")]
    TokenOutOfVocabulary { token: u32, vocab_size: usize },

    #[error("Expected {expected} sequence input, received {provided}")]
    SequenceInputMode {
        expected: &'static str,
        provided: &'static str,
    },

    #[error("Expected feature width {expected}, received {provided} values")]
    SequenceInputSize { expected: usize, provided: usize },

    #[error("Non-finite sequence input at offset {index}")]
    NonFiniteSequenceInput { index: usize },

    #[error("Expected {rows} output rows of width {width}, received {provided} values")]
    SequenceOutputSize {
        rows: usize,
        width: usize,
        provided: usize,
    },

    #[error("Invalid head {name:?} at {offset} of length {length} for width {width}")]
    InvalidOutputSlice {
        name: String,
        offset: usize,
        length: usize,
        width: usize,
    },

    #[error("Cannot rewind from {position} to {requested} after cache eviction")]
    SequenceHistoryEvicted { requested: usize, position: usize },

    #[error("The sequence already holds max_positions = {max_positions} tokens")]
    SequenceFull { max_positions: usize },

    #[error("Cannot truncate to position {requested}: the state holds {position} tokens")]
    TruncatePastPosition { requested: usize, position: usize },

    #[error("Sequence state belongs to model {found:#018x}, not {expected:#018x}")]
    SequenceStateModelMismatch { expected: u64, found: u64 },

    #[error("Invalid sequence state bytes: {reason}")]
    InvalidSequenceState { reason: String },

    #[error("Validation sequence {sequence} is malformed: {reason}")]
    ValidationSequenceShape { sequence: usize, reason: String },

    #[error(
        "Validation sequence {sequence} differs at step {position} by {max_error} with argmax {computed_argmax} (expected {expected_argmax})"
    )]
    SequenceValidationMismatch {
        sequence: usize,
        position: usize,
        max_error: f32,
        expected_argmax: usize,
        computed_argmax: usize,
    },
}
