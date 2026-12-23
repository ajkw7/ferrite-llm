use cubecl::prelude::*;
use ferrite_kv::{BlockId, KvCacheConfig};

use crate::buffer::GpuBuf;
use crate::error::CubeError;
use crate::kernels::WORKGROUP_SIZE;
use crate::kernels::paged_attention::{
    kv_copy_block_kernel, kv_write_kernel, paged_gqa_attention_kernel,
};

/// Device-resident paged KV block pool mirroring a [`KvCacheConfig`].
pub struct CubeKvPool {
    cfg: KvCacheConfig,
    block_elems: usize,
    k_pool: GpuBuf<f32>,
    v_pool: GpuBuf<f32>,
}

impl CubeKvPool {
    pub fn new(client: &Client, cfg: &KvCacheConfig) -> Result<Self, CubeError> {
        let block_elems = cfg
            .n_layers
            .checked_mul(cfg.n_kv_heads)
            .and_then(|v| v.checked_mul(cfg.block_size))
            .and_then(|v| v.checked_mul(cfg.head_dim))
            .ok_or_else(|| CubeError::KvMismatch("block element count overflow".to_string()))?;
        let total_elems = cfg
            .num_blocks
            .checked_mul(block_elems)
            .ok_or_else(|| CubeError::KvMismatch("total KV pool element overflow".to_string()))?;
        let k_pool = GpuBuf::empty(client, total_elems);
        let v_pool = GpuBuf::empty(client, total_elems);
        Ok(Self {
            cfg: cfg.clone(),
            block_elems,
            k_pool,
            v_pool,
        })
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.cfg
    }

    pub fn matches(&self, cfg: &KvCacheConfig) -> bool {
        self.cfg.n_layers == cfg.n_layers
            && self.cfg.n_kv_heads == cfg.n_kv_heads
            && self.cfg.head_dim == cfg.head_dim
            && self.cfg.block_size == cfg.block_size
            && self.cfg.num_blocks == cfg.num_blocks
    }

    /// Mirror Copy-on-Write block copies `(src_block, dst_block)` in device memory.
    pub fn sync_cow_copies(
        &self,
        client: &Client,
        copies: &[(BlockId, BlockId)],
    ) -> Result<(), CubeError> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut pairs = Vec::with_capacity(copies.len() * 2);
        for &(src, dst) in copies {
            pairs.push(src);
            pairs.push(dst);
        }
        let pairs_buf = GpuBuf::from_slice(client, &pairs);
        kv_copy_block_kernel::launch(
            client,
            CubeCount::Static(copies.len() as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE as u32),
            self.k_pool.arg(),
            self.v_pool.arg(),
            pairs_buf.arg(),
            self.block_elems as u32,
        );
        Ok(())
    }

    /// Write batched K/V projections (`[n_tokens, kv_dim]`) for one layer into the pool.
    #[allow(clippy::too_many_arguments)]
    pub fn write_kv(
        &self,
        client: &Client,
        layer: usize,
        n_tokens: usize,
        k_src: &GpuBuf<f32>,
        v_src: &GpuBuf<f32>,
        phys_blocks: &GpuBuf<u32>,
        slots: &GpuBuf<u32>,
    ) -> Result<(), CubeError> {
        if n_tokens == 0 {
            return Ok(());
        }
        kv_write_kernel::launch(
            client,
            CubeCount::Static(n_tokens as u32, self.cfg.n_kv_heads as u32, 1),
            CubeDim::new_1d(WORKGROUP_SIZE as u32),
            self.k_pool.arg(),
            self.v_pool.arg(),
            k_src.arg(),
            v_src.arg(),
            phys_blocks.arg(),
            slots.arg(),
            layer as u32,
            self.cfg.n_layers as u32,
            self.cfg.n_kv_heads as u32,
            self.cfg.block_size as u32,
            self.cfg.head_dim as u32,
        );
        Ok(())
    }

    /// Run online-softmax paged GQA attention for one layer entirely on device.
    #[allow(clippy::too_many_arguments)]
    pub fn paged_gqa_attention(
        &self,
        client: &Client,
        layer: usize,
        n_tokens: usize,
        n_heads: usize,
        q: &GpuBuf<f32>,
        flat_block_tables: &GpuBuf<u32>,
        table_offsets: &GpuBuf<u32>,
        positions: &GpuBuf<u32>,
        attn_out: &GpuBuf<f32>,
    ) -> Result<(), CubeError> {
        if n_tokens == 0 {
            return Ok(());
        }
        if self.cfg.head_dim == 0 || self.cfg.n_kv_heads == 0 || self.cfg.block_size == 0 {
            return Err(CubeError::KvMismatch(
                "KV cache config dimensions must be non-zero".to_string(),
            ));
        }
        let head_chunks = self.cfg.head_dim.div_ceil(256) as u32;
        paged_gqa_attention_kernel::launch(
            client,
            CubeCount::Static(n_tokens as u32, n_heads as u32, head_chunks),
            CubeDim::new_1d(WORKGROUP_SIZE as u32),
            q.arg(),
            self.k_pool.arg(),
            self.v_pool.arg(),
            flat_block_tables.arg(),
            table_offsets.arg(),
            positions.arg(),
            attn_out.arg(),
            layer as u32,
            self.cfg.n_layers as u32,
            n_heads as u32,
            self.cfg.n_kv_heads as u32,
            self.cfg.block_size as u32,
            self.cfg.head_dim as u32,
        );
        Ok(())
    }
}
