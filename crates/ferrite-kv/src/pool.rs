use half::f16;

use crate::config::{BlockId, KvCacheConfig, KvDtype};

enum Slab {
    F16(Vec<u16>),
    F32(Vec<f32>),
}

/// Pre-allocated contiguous physical KV-cache slab shared by all sequences.
///
/// Memory layout: `[block_id][layer][is_v (0=K, 1=V)][kv_head][slot][dim]`.
/// Zero heap allocations occur on `write_kv` or `read_kv`.
pub struct PhysicalBlockPool {
    slab: Slab,
    n_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    num_blocks: usize,
    stride_block: usize,
    stride_layer: usize,
    stride_kv: usize,
    stride_head: usize,
    stride_slot: usize,
}

impl PhysicalBlockPool {
    pub fn new(cfg: &KvCacheConfig) -> Self {
        let stride_slot = cfg.head_dim;
        let stride_head = cfg.block_size * stride_slot;
        let stride_kv = cfg.n_kv_heads * stride_head;
        let stride_layer = 2 * stride_kv;
        let stride_block = cfg.n_layers * stride_layer;
        let total_elems = cfg.num_blocks * stride_block;

        let slab = match cfg.dtype {
            KvDtype::F16 => Slab::F16(vec![0u16; total_elems]),
            KvDtype::F32 => Slab::F32(vec![0.0f32; total_elems]),
        };

        Self {
            slab,
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            block_size: cfg.block_size,
            num_blocks: cfg.num_blocks,
            stride_block,
            stride_layer,
            stride_kv,
            stride_head,
            stride_slot,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    fn base_offset(
        &self,
        block_id: BlockId,
        layer: usize,
        is_v: usize,
        kv_head: usize,
        slot: usize,
    ) -> usize {
        (block_id as usize) * self.stride_block
            + layer * self.stride_layer
            + is_v * self.stride_kv
            + kv_head * self.stride_head
            + slot * self.stride_slot
    }

    /// Write a single K or V vector of length `n_kv_heads * head_dim` into `(block_id, layer, slot)`.
    #[inline]
    pub fn write_kv(&mut self, block_id: BlockId, layer: usize, slot: usize, k: &[f32], v: &[f32]) {
        for kv_head in 0..self.n_kv_heads {
            let src_start = kv_head * self.head_dim;
            let k_src = &k[src_start..src_start + self.head_dim];
            let v_src = &v[src_start..src_start + self.head_dim];
            let k_off = self.base_offset(block_id, layer, 0, kv_head, slot);
            let v_off = self.base_offset(block_id, layer, 1, kv_head, slot);

            match &mut self.slab {
                Slab::F16(buf) => {
                    for d in 0..self.head_dim {
                        buf[k_off + d] = f16::from_f32(k_src[d]).to_bits();
                        buf[v_off + d] = f16::from_f32(v_src[d]).to_bits();
                    }
                }
                Slab::F32(buf) => {
                    buf[k_off..k_off + self.head_dim].copy_from_slice(k_src);
                    buf[v_off..v_off + self.head_dim].copy_from_slice(v_src);
                }
            }
        }
    }

    /// Compute the dot product between query head vector `q` and cached key vector at `(block_id, layer, kv_head, slot)`.
    #[inline]
    pub fn dot_k(
        &self,
        block_id: BlockId,
        layer: usize,
        kv_head: usize,
        slot: usize,
        q: &[f32],
    ) -> f32 {
        let off = self.base_offset(block_id, layer, 0, kv_head, slot);
        let mut sum = 0.0f32;
        match &self.slab {
            Slab::F16(buf) => {
                for d in 0..self.head_dim {
                    sum += q[d] * f16::from_bits(buf[off + d]).to_f32();
                }
            }
            Slab::F32(buf) => {
                for d in 0..self.head_dim {
                    sum += q[d] * buf[off + d];
                }
            }
        }
        sum
    }

    /// Accumulate `weight * cached_v[block_id, layer, kv_head, slot]` into `out`.
    #[inline]
    pub fn axpy_v(
        &self,
        block_id: BlockId,
        layer: usize,
        kv_head: usize,
        slot: usize,
        weight: f32,
        out: &mut [f32],
    ) {
        let off = self.base_offset(block_id, layer, 1, kv_head, slot);
        match &self.slab {
            Slab::F16(buf) => {
                for d in 0..self.head_dim {
                    out[d] += weight * f16::from_bits(buf[off + d]).to_f32();
                }
            }
            Slab::F32(buf) => {
                for d in 0..self.head_dim {
                    out[d] += weight * buf[off + d];
                }
            }
        }
    }

    /// Copy the full contents of `src_block` to `dst_block` (used for Copy-on-Write).
    pub fn copy_block(&mut self, src_block: BlockId, dst_block: BlockId) {
        if src_block == dst_block {
            return;
        }
        let s_off = (src_block as usize) * self.stride_block;
        let d_off = (dst_block as usize) * self.stride_block;
        let len = self.stride_block;
        match &mut self.slab {
            Slab::F16(buf) => buf.copy_within(s_off..s_off + len, d_off),
            Slab::F32(buf) => buf.copy_within(s_off..s_off + len, d_off),
        }
    }
}
