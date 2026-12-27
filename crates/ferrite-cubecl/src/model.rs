use std::sync::Mutex;
use std::time::Instant;

use cubecl::prelude::*;
use ferrite_gguf::{GgmlType, RopeLayout};
use ferrite_kv::{BlockId, KvCacheConfig};

use crate::buffer::GpuBuf;
use crate::error::CubeError;
use crate::kernels::elementwise::{
    add_bias_batched_kernel, add_inplace_kernel, gather_rows_kernel, rmsnorm_kernel, rope_kernel,
    silu_mul_kernel,
};
use crate::kernels::quant_matmul::{
    TILE_T, matmul_f16_kernel, matmul_f16_tiled_kernel, matmul_f32_kernel, matmul_f32_tiled_kernel,
    matmul_q4_0_kernel, matmul_q4_0_tiled_kernel, matmul_q4_k_kernel, matmul_q4_k_tiled_kernel,
    matmul_q5_0_kernel, matmul_q5_0_tiled_kernel, matmul_q5_1_kernel, matmul_q5_1_tiled_kernel,
    matmul_q5_k_kernel, matmul_q5_k_tiled_kernel, matmul_q6_k_kernel, matmul_q6_k_tiled_kernel,
    matmul_q8_0_kernel, matmul_q8_0_tiled_kernel,
};
use crate::kernels::{ROWS_X, WORKGROUP_SIZE};
use crate::kv_pool::CubeKvPool;

/// Device-resident quantized weight matrix.
pub struct CubeWeight {
    buf: GpuBuf<u32>,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
}

impl CubeWeight {
    /// Upload a weight tensor directly to GPU memory in its native GGUF format.
    pub fn upload(
        client: &Client,
        ggml_type: GgmlType,
        bytes: &[u8],
        rows: usize,
        cols: usize,
    ) -> Result<Self, CubeError> {
        let buf = GpuBuf::<u32>::from_bytes_padded_u32(client, bytes);
        Ok(Self {
            buf,
            ggml_type,
            rows,
            cols,
        })
    }

    pub fn matmul(
        &self,
        client: &Client,
        xs: &GpuBuf<f32>,
        out: &GpuBuf<f32>,
        n_tokens: usize,
    ) -> Result<(), CubeError> {
        if n_tokens == 0 || self.rows == 0 {
            return Ok(());
        }
        let rows_u32 = self.rows as u32;
        let cols_u32 = self.cols as u32;
        let gx = rows_u32.min(ROWS_X);
        let gy = rows_u32.div_ceil(ROWS_X);
        let cube_dim = CubeDim::new_1d(WORKGROUP_SIZE as u32);
        let groups = (self.cols / 32) as u32;

        if n_tokens == 1 {
            let cube_count = CubeCount::Static(gx, gy, 1);
            return self.launch_single(
                client, cube_count, cube_dim, xs, out, rows_u32, cols_u32, groups,
            );
        }

        let n_tokens_u32 = n_tokens as u32;
        let gz = n_tokens_u32.div_ceil(TILE_T);
        let cube_count = CubeCount::Static(gx, gy, gz);
        self.launch_tiled(
            client,
            cube_count,
            cube_dim,
            xs,
            out,
            rows_u32,
            cols_u32,
            groups,
            n_tokens_u32,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_single(
        &self,
        client: &Client,
        cube_count: CubeCount,
        cube_dim: CubeDim,
        xs: &GpuBuf<f32>,
        out: &GpuBuf<f32>,
        rows: u32,
        cols: u32,
        groups: u32,
    ) -> Result<(), CubeError> {
        match self.ggml_type {
            GgmlType::Q8_0 => matmul_q8_0_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q4_0 => matmul_q4_0_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q5_0 => matmul_q5_0_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q5_1 => matmul_q5_1_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q4K => matmul_q4_k_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q5K => matmul_q5_k_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::Q6K => matmul_q6_k_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
            ),
            GgmlType::F32 => matmul_f32_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
            ),
            GgmlType::F16 => matmul_f16_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
            ),
        };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_tiled(
        &self,
        client: &Client,
        cube_count: CubeCount,
        cube_dim: CubeDim,
        xs: &GpuBuf<f32>,
        out: &GpuBuf<f32>,
        rows: u32,
        cols: u32,
        groups: u32,
        n_tokens: u32,
    ) -> Result<(), CubeError> {
        match self.ggml_type {
            GgmlType::Q8_0 => matmul_q8_0_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q4_0 => matmul_q4_0_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q5_0 => matmul_q5_0_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q5_1 => matmul_q5_1_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q4K => matmul_q4_k_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q5K => matmul_q5_k_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::Q6K => matmul_q6_k_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                groups,
                n_tokens,
            ),
            GgmlType::F32 => matmul_f32_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                n_tokens,
            ),
            GgmlType::F16 => matmul_f16_tiled_kernel::launch(
                client,
                cube_count,
                cube_dim,
                self.buf.arg(),
                xs.arg(),
                out.arg(),
                rows,
                cols,
                n_tokens,
            ),
        };
        Ok(())
    }
}

/// Device-resident weights for a single transformer layer.
pub struct CubeLayerWeights {
    pub attn_norm: GpuBuf<f32>,
    pub wq: CubeWeight,
    pub wk: CubeWeight,
    pub wv: CubeWeight,
    pub wo: CubeWeight,
    pub bq: Option<GpuBuf<f32>>,
    pub bk: Option<GpuBuf<f32>>,
    pub bv: Option<GpuBuf<f32>>,
    pub ffn_norm: GpuBuf<f32>,
    pub w_gate: CubeWeight,
    pub w_up: CubeWeight,
    pub w_down: CubeWeight,
}

/// Model hyperparameters needed for device-resident forward execution.
#[derive(Debug, Clone)]
pub struct CubeModelParams {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_layout: RopeLayout,
}

/// Per-batch device forward inputs (all CPU metadata prepared from `PagedKvCache`).
pub struct CubeForwardInput<'a> {
    pub hidden: &'a [f32],
    pub n_tokens: usize,
    pub positions: &'a [u32],
    pub phys_blocks: &'a [u32],
    pub slots: &'a [u32],
    pub flat_block_tables: &'a [u32],
    pub table_offsets: &'a [u32],
    pub cow_copies: &'a [(BlockId, BlockId)],
    pub logit_indices: &'a [u32],
    pub kv_config: &'a KvCacheConfig,
}

/// Full device-resident LLM executor backed by CubeCL (`wgpu` or `cuda`).
pub struct CubeExecutor {
    adapter: String,
    client: Client,
    params: CubeModelParams,
    layers: Vec<CubeLayerWeights>,
    output_norm: GpuBuf<f32>,
    output: CubeWeight,
    rope_freqs: GpuBuf<f32>,
    kv_pool: Mutex<Option<CubeKvPool>>,
}

/// Phase breakdown for a single [`CubeExecutor::forward_profiled`] call.
#[derive(Debug, Clone, Copy, Default)]
pub struct CubeForwardProfile {
    /// Time spent initializing the KV pool (when needed) and syncing CoW block copies.
    pub kv_setup_ms: f64,
    /// Time spent uploading host slices and allocating per-call intermediate GPU buffers.
    pub alloc_upload_ms: f64,
    /// Time spent dispatching all transformer layer kernels (async submit unless synced).
    pub layers_dispatch_ms: f64,
    /// Time spent launching gather/norm/output matmul and reading logits back to host.
    pub logits_readback_ms: f64,
    /// Total wall-clock time across all phases.
    pub total_ms: f64,
}

impl CubeExecutor {
    pub fn new(
        client: Client,
        adapter: String,
        params: CubeModelParams,
        layers: Vec<CubeLayerWeights>,
        output_norm: GpuBuf<f32>,
        output: CubeWeight,
        rope_freqs: GpuBuf<f32>,
    ) -> Self {
        Self {
            adapter,
            client,
            params,
            layers,
            output_norm,
            output,
            rope_freqs,
            kv_pool: Mutex::new(None),
        }
    }

    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Number of weight matrices held in GPU memory.
    pub fn weight_count(&self) -> usize {
        self.layers.len() * 7 + 1
    }

    /// Execute the entire transformer forward pass on GPU with zero host-device reads
    /// between layers. Returns logits flattened as `[logit_indices.len() * vocab_size]`.
    pub fn forward(&self, input: &CubeForwardInput<'_>) -> Result<Vec<f32>, CubeError> {
        self.forward_profiled(input).map(|(logits, _)| logits)
    }

    /// [`Self::forward`] with its coarse wall-clock phase timings, which cost only a few clock reads.
    pub fn forward_profiled(
        &self,
        input: &CubeForwardInput<'_>,
    ) -> Result<(Vec<f32>, CubeForwardProfile), CubeError> {
        let mut prof = CubeForwardProfile::default();
        let n = input.n_tokens;
        if n == 0 {
            return Ok((Vec::new(), prof));
        }
        let p = &self.params;
        let t_total = Instant::now();

        let t_kv = Instant::now();
        let mut kv_guard = self
            .kv_pool
            .lock()
            .map_err(|_| CubeError::KvMismatch("KV pool mutex poisoned".to_string()))?;
        let needs_new = kv_guard
            .as_ref()
            .is_none_or(|pool| !pool.matches(input.kv_config));
        if needs_new {
            *kv_guard = Some(CubeKvPool::new(&self.client, input.kv_config)?);
        }
        let kv_pool = kv_guard
            .as_ref()
            .ok_or_else(|| CubeError::KvMismatch("KV pool missing".to_string()))?;
        kv_pool.sync_cow_copies(&self.client, input.cow_copies)?;
        prof.kv_setup_ms = t_kv.elapsed().as_secs_f64() * 1000.0;

        let h = p.hidden_size;
        let q_dim = p.n_heads * p.head_dim;
        let kv_dim = p.n_kv_heads * p.head_dim;
        let inter = p.intermediate_size;
        let half_split = p.rope_layout == RopeLayout::HalfSplit;

        let t_alloc = Instant::now();
        let hidden = GpuBuf::from_slice(&self.client, input.hidden);
        let positions = GpuBuf::from_slice(&self.client, input.positions);
        let phys_blocks = GpuBuf::from_slice(&self.client, input.phys_blocks);
        let slots = GpuBuf::from_slice(&self.client, input.slots);
        let flat_tables = GpuBuf::from_slice(&self.client, input.flat_block_tables);
        let table_offsets = GpuBuf::from_slice(&self.client, input.table_offsets);

        let x_norm = GpuBuf::empty(&self.client, n * h);
        let q = GpuBuf::empty(&self.client, n * q_dim);
        let k = GpuBuf::empty(&self.client, n * kv_dim);
        let v = GpuBuf::empty(&self.client, n * kv_dim);
        let attn_out = GpuBuf::empty(&self.client, n * q_dim);
        let proj = GpuBuf::empty(&self.client, n * h);
        let gate = GpuBuf::empty(&self.client, n * inter);
        let up = GpuBuf::empty(&self.client, n * inter);
        let down = GpuBuf::empty(&self.client, n * h);
        prof.alloc_upload_ms = t_alloc.elapsed().as_secs_f64() * 1000.0;

        let t_layers = Instant::now();
        for (layer_idx, lw) in self.layers.iter().enumerate() {
            launch_rmsnorm(
                &self.client,
                &hidden,
                &lw.attn_norm,
                &x_norm,
                n,
                h,
                p.rms_norm_eps,
            )?;

            lw.wq.matmul(&self.client, &x_norm, &q, n)?;
            lw.wk.matmul(&self.client, &x_norm, &k, n)?;
            lw.wv.matmul(&self.client, &x_norm, &v, n)?;

            if let Some(bq) = &lw.bq {
                launch_add_bias(&self.client, &q, bq, n, q_dim)?;
            }
            if let Some(bk) = &lw.bk {
                launch_add_bias(&self.client, &k, bk, n, kv_dim)?;
            }
            if let Some(bv) = &lw.bv {
                launch_add_bias(&self.client, &v, bv, n, kv_dim)?;
            }

            launch_rope(
                &self.client,
                &q,
                &positions,
                &self.rope_freqs,
                n,
                p.n_heads,
                p.head_dim,
                half_split,
            )?;
            launch_rope(
                &self.client,
                &k,
                &positions,
                &self.rope_freqs,
                n,
                p.n_kv_heads,
                p.head_dim,
                half_split,
            )?;

            kv_pool.write_kv(&self.client, layer_idx, n, &k, &v, &phys_blocks, &slots)?;
            kv_pool.paged_gqa_attention(
                &self.client,
                layer_idx,
                n,
                p.n_heads,
                &q,
                &flat_tables,
                &table_offsets,
                &positions,
                &attn_out,
            )?;

            lw.wo.matmul(&self.client, &attn_out, &proj, n)?;
            launch_add_inplace(&self.client, &hidden, &proj, n * h)?;

            launch_rmsnorm(
                &self.client,
                &hidden,
                &lw.ffn_norm,
                &x_norm,
                n,
                h,
                p.rms_norm_eps,
            )?;
            lw.w_gate.matmul(&self.client, &x_norm, &gate, n)?;
            lw.w_up.matmul(&self.client, &x_norm, &up, n)?;
            launch_silu_mul(&self.client, &gate, &up, n * inter)?;
            lw.w_down.matmul(&self.client, &gate, &down, n)?;
            launch_add_inplace(&self.client, &hidden, &down, n * h)?;
        }
        prof.layers_dispatch_ms = t_layers.elapsed().as_secs_f64() * 1000.0;

        let n_logits = input.logit_indices.len();
        if n_logits == 0 {
            prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            return Ok((Vec::new(), prof));
        }

        let t_out = Instant::now();
        let indices = GpuBuf::from_slice(&self.client, input.logit_indices);
        let last_hidden = GpuBuf::empty(&self.client, n_logits * h);
        gather_rows_kernel::launch(
            &self.client,
            CubeCount::Static(n_logits as u32, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE as u32),
            hidden.arg(),
            indices.arg(),
            last_hidden.arg(),
            n_logits as u32,
            h as u32,
        );

        let last_norm = GpuBuf::empty(&self.client, n_logits * h);
        launch_rmsnorm(
            &self.client,
            &last_hidden,
            &self.output_norm,
            &last_norm,
            n_logits,
            h,
            p.rms_norm_eps,
        )?;

        let logits = GpuBuf::empty(&self.client, n_logits * p.vocab_size);
        self.output
            .matmul(&self.client, &last_norm, &logits, n_logits)?;
        let host_logits = logits.read_all(&self.client)?;
        prof.logits_readback_ms = t_out.elapsed().as_secs_f64() * 1000.0;
        prof.total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        Ok((host_logits, prof))
    }
}

pub(crate) fn launch_rmsnorm(
    client: &Client,
    x: &GpuBuf<f32>,
    weight: &GpuBuf<f32>,
    out: &GpuBuf<f32>,
    n_tokens: usize,
    hidden: usize,
    eps: f32,
) -> Result<(), CubeError> {
    rmsnorm_kernel::launch(
        client,
        CubeCount::Static(n_tokens as u32, 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE as u32),
        x.arg(),
        weight.arg(),
        out.arg(),
        hidden as u32,
        eps,
    );
    Ok(())
}

pub(crate) fn launch_add_inplace(
    client: &Client,
    dst: &GpuBuf<f32>,
    src: &GpuBuf<f32>,
    len: usize,
) -> Result<(), CubeError> {
    let groups = len.div_ceil(WORKGROUP_SIZE) as u32;
    add_inplace_kernel::launch(
        client,
        CubeCount::Static(groups.max(1), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE as u32),
        dst.arg(),
        src.arg(),
        len as u32,
    );
    Ok(())
}

pub(crate) fn launch_add_bias(
    client: &Client,
    dst: &GpuBuf<f32>,
    bias: &GpuBuf<f32>,
    n_tokens: usize,
    dim: usize,
) -> Result<(), CubeError> {
    let total = n_tokens * dim;
    let groups = total.div_ceil(WORKGROUP_SIZE) as u32;
    add_bias_batched_kernel::launch(
        client,
        CubeCount::Static(groups.max(1), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE as u32),
        dst.arg(),
        bias.arg(),
        n_tokens as u32,
        dim as u32,
    );
    Ok(())
}

pub(crate) fn launch_silu_mul(
    client: &Client,
    gate: &GpuBuf<f32>,
    up: &GpuBuf<f32>,
    len: usize,
) -> Result<(), CubeError> {
    let groups = len.div_ceil(WORKGROUP_SIZE) as u32;
    silu_mul_kernel::launch(
        client,
        CubeCount::Static(groups.max(1), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE as u32),
        gate.arg(),
        up.arg(),
        len as u32,
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_rope(
    client: &Client,
    vec: &GpuBuf<f32>,
    positions: &GpuBuf<u32>,
    rope_freqs: &GpuBuf<f32>,
    n_tokens: usize,
    n_heads: usize,
    head_dim: usize,
    half_split: bool,
) -> Result<(), CubeError> {
    rope_kernel::launch(
        client,
        CubeCount::Static(n_tokens as u32, n_heads as u32, 1),
        CubeDim::new_1d(WORKGROUP_SIZE as u32),
        vec.arg(),
        positions.arg(),
        rope_freqs.arg(),
        n_heads as u32,
        head_dim as u32,
        half_split,
    );
    Ok(())
}
