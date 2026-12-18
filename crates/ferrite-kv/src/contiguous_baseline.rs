use crate::config::KvDtype;

/// Static contiguous KV-cache allocator baseline (pre-allocates `max_seq_len` per request)
/// used by `ferrite-bench` for apples-to-apples memory utilization & fragmentation comparison.
pub struct ContiguousKvBaseline {
    pub max_seq_len: usize,
    pub bytes_per_token: usize,
    pub active_seqs: Vec<usize>,
}

impl ContiguousKvBaseline {
    pub fn new(
        n_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_seq_len: usize,
        dtype: KvDtype,
    ) -> Self {
        let bytes_per_token = n_layers * 2 * n_kv_heads * head_dim * dtype.elem_bytes();
        Self {
            max_seq_len,
            bytes_per_token,
            active_seqs: Vec::new(),
        }
    }

    pub fn admit_sequence(&mut self, actual_tokens: usize) {
        self.active_seqs.push(actual_tokens);
    }

    pub fn allocated_slots(&self) -> usize {
        self.active_seqs.len() * self.max_seq_len
    }

    pub fn used_tokens(&self) -> usize {
        self.active_seqs.iter().sum()
    }

    pub fn utilization_ratio(&self) -> f64 {
        let alloc = self.allocated_slots();
        if alloc == 0 {
            0.0
        } else {
            self.used_tokens() as f64 / alloc as f64
        }
    }

    pub fn internal_fragmentation_ratio(&self) -> f64 {
        (1.0 - self.utilization_ratio()).max(0.0)
    }

    pub fn bytes_allocated(&self) -> usize {
        self.allocated_slots() * self.bytes_per_token
    }

    pub fn max_concurrent_in_budget(&self, budget_bytes: usize) -> usize {
        let bytes_per_seq = self.max_seq_len * self.bytes_per_token;
        budget_bytes.checked_div(bytes_per_seq).unwrap_or(0)
    }
}
