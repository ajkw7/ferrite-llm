#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;

#[cube]
fn reduce_sum_64(tid: u32, acc: f32) -> f32 {
    let mut smem = Shared::<[f32]>::new_slice(64usize);
    smem[tid as usize] = acc;
    sync_cube();
    let mut stride = 32u32;
    while stride > 0u32 {
        if tid < stride {
            smem[tid as usize] += smem[(tid + stride) as usize];
        }
        sync_cube();
        stride >>= 1u32;
    }
    smem[0]
}

/// Batched RMSNorm: one cube per token row (`CUBE_POS_X`), `CubeDim::new_1d(64)`.
#[cube(launch)]
pub fn rmsnorm_kernel(x: &[f32], weight: &[f32], out: &mut [f32], hidden: u32, eps: f32) {
    let tok = CUBE_POS_X;
    let tid = UNIT_POS_X;
    let base = tok * hidden;

    let mut ss = 0.0f32;
    let mut i = tid;
    while i < hidden {
        let v = x[(base + i) as usize];
        ss += v * v;
        i += 64u32;
    }
    let total_ss = reduce_sum_64(tid, ss);
    let inv_rms = 1.0f32 / (total_ss / f32::cast_from(hidden) + eps).sqrt();

    let mut j = tid;
    while j < hidden {
        let idx = (base + j) as usize;
        out[idx] = x[idx] * inv_rms * weight[j as usize];
        j += 64u32;
    }
}

/// Elementwise in-place residual add: `dst[i] += src[i]`.
#[cube(launch)]
pub fn add_inplace_kernel(dst: &mut [f32], src: &[f32], len: u32) {
    let idx = ABSOLUTE_POS as u32;
    if idx < len {
        dst[idx as usize] += src[idx as usize];
    }
}

/// Batched bias add: `dst[tok * dim + d] += bias[d]`.
#[cube(launch)]
pub fn add_bias_batched_kernel(dst: &mut [f32], bias: &[f32], n_tokens: u32, dim: u32) {
    let idx = ABSOLUTE_POS as u32;
    let total = n_tokens * dim;
    if idx < total {
        let d = idx % dim;
        dst[idx as usize] += bias[d as usize];
    }
}

/// SwiGLU activation in place: `gate[i] = silu(gate[i]) * up[i]`.
#[cube(launch)]
pub fn silu_mul_kernel(gate: &mut [f32], up: &[f32], len: u32) {
    let idx = ABSOLUTE_POS as u32;
    if idx < len {
        let i = idx as usize;
        let g = gate[i];
        let sig = 1.0f32 / (1.0f32 + (-g).exp());
        gate[i] = (g * sig) * up[i];
    }
}

/// Batched RoPE in place over `n_tokens` tokens and `n_heads` heads.
/// Grid: `CubeCount::Static(n_tokens, n_heads, 1)`, `CubeDim::new_1d(64)`.
#[cube(launch)]
pub fn rope_kernel(
    vec: &mut [f32],
    positions: &[u32],
    rope_freqs: &[f32],
    n_heads: u32,
    head_dim: u32,
    #[comptime] half_split: bool,
) {
    let tok = CUBE_POS_X;
    let head = CUBE_POS_Y;
    let tid = UNIT_POS_X;
    let half = head_dim / 2u32;
    let pos_f = f32::cast_from(positions[tok as usize]);
    let base = (tok * n_heads + head) * head_dim;

    let mut i = tid;
    while i < half {
        let angle = pos_f * rope_freqs[i as usize];
        let s = angle.sin();
        let c = angle.cos();
        let (a, b) = if comptime!(half_split) {
            (base + i, base + i + half)
        } else {
            (base + 2u32 * i, base + 2u32 * i + 1u32)
        };
        let x0 = vec[a as usize];
        let x1 = vec[b as usize];
        vec[a as usize] = x0 * c - x1 * s;
        vec[b as usize] = x0 * s + x1 * c;
        i += 64u32;
    }
}

/// Gather rows where `indices[out_row]` selects a token row in `src` (`[n_tokens, hidden]`).
#[cube(launch)]
pub fn gather_rows_kernel(src: &[f32], indices: &[u32], dst: &mut [f32], n_out: u32, hidden: u32) {
    let out_row = CUBE_POS_X;
    if out_row >= n_out {
        terminate!();
    }
    let src_row = indices[out_row as usize];
    let src_base = src_row * hidden;
    let dst_base = out_row * hidden;
    let mut i = UNIT_POS_X;
    while i < hidden {
        dst[(dst_base + i) as usize] = src[(src_base + i) as usize];
        i += 64u32;
    }
}
