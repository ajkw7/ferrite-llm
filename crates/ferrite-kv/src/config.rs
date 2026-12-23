use thiserror::Error;

pub type BlockId = u32;
pub type BlockHash = [u8; 32];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    F32,
}

impl KvDtype {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheConfig {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub block_size: usize,
    pub num_blocks: usize,
    pub dtype: KvDtype,
    pub enable_prefix_cache: bool,
}

impl KvCacheConfig {
    /// Bytes consumed per physical KV block across all layers (both K and V).
    pub fn bytes_per_block(&self) -> usize {
        self.n_layers
            * 2
            * self.n_kv_heads
            * self.block_size
            * self.head_dim
            * self.dtype.elem_bytes()
    }

    /// Total pre-allocated KV pool memory in bytes.
    pub fn total_bytes(&self) -> usize {
        self.num_blocks * self.bytes_per_block()
    }

    /// Maximum token slots across the entire physical pool.
    pub fn total_token_slots(&self) -> usize {
        self.num_blocks * self.block_size
    }
}

#[derive(Debug, Error)]
pub enum KvCacheError {
    #[error("out of physical KV-cache blocks (total={total}, active={active})")]
    OutOfBlocks { total: usize, active: usize },

    #[error("invalid block index {logical_idx} (table len={table_len})")]
    InvalidLogicalBlock {
        logical_idx: usize,
        table_len: usize,
    },

    #[error("invalid position {pos} for block_size={block_size}")]
    InvalidPosition { pos: usize, block_size: usize },
}

/// Snapshot of paged KV-cache memory utilization and prefix cache effectiveness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KvCacheStats {
    pub total_blocks: usize,
    pub used_blocks: usize,
    pub cached_evictable_blocks: usize,
    pub free_blocks: usize,
    pub active_tokens: usize,
    pub allocated_slots: usize,
    pub utilization_ratio: f64,
    pub internal_fragmentation_ratio: f64,
    pub prefix_hits: u64,
    pub prefix_misses: u64,
    pub bytes_allocated: usize,
    pub bytes_used_logical: usize,
}
