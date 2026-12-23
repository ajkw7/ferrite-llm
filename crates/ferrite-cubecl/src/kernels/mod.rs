pub mod elementwise;
pub mod paged_attention;
pub mod quant_matmul;

/// Maximum workgroups in X dimension before spilling rows onto Y.
/// WebGPU caps each dispatch dimension at 65535, fewer than a large vocabulary.
pub const ROWS_X: u32 = 32768;

/// Threads per cube for reduction-heavy kernels (matvec and rmsnorm).
pub const WORKGROUP_SIZE: usize = 64;
