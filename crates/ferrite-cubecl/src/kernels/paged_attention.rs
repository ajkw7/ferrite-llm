#![allow(clippy::too_many_arguments)]

use cubecl::prelude::*;

/// Copy full KV blocks for a list of `(src_block, dst_block)` Copy-on-Write pairs.
/// Grid: `CubeCount::Static(n_pairs, 1, 1)`, `CubeDim::new_1d(64)`.
#[cube(launch)]
pub fn kv_copy_block_kernel(
    k_pool: &mut [f32],
    v_pool: &mut [f32],
    pairs: &[u32],
    block_elems: u32,
) {
    let pair_idx = CUBE_POS_X;
    let src_block = pairs[(pair_idx * 2u32) as usize];
    let dst_block = pairs[(pair_idx * 2u32 + 1u32) as usize];
    let src_base = src_block * block_elems;
    let dst_base = dst_block * block_elems;

    let mut i = UNIT_POS_X;
    while i < block_elems {
        let s = (src_base + i) as usize;
        let d = (dst_base + i) as usize;
        k_pool[d] = k_pool[s];
        v_pool[d] = v_pool[s];
        i += 64u32;
    }
}

/// Scatter batched K and V projections (`[n_tokens, kv_dim]`) for one layer into the
/// paged physical block pool.
///
/// Pool layout per physical block:
/// `(((phys_id * n_layers + layer) * n_kv_heads + kv_head) * block_size + slot) * head_dim + d`
#[cube(launch)]
pub fn kv_write_kernel(
    k_pool: &mut [f32],
    v_pool: &mut [f32],
    k_src: &[f32],
    v_src: &[f32],
    phys_blocks: &[u32],
    slots: &[u32],
    layer: u32,
    n_layers: u32,
    n_kv_heads: u32,
    block_size: u32,
    head_dim: u32,
) {
    let tok = CUBE_POS_X;
    let kv_head = CUBE_POS_Y;
    let phys_id = phys_blocks[tok as usize];
    let slot = slots[tok as usize];
    let src_base = (tok * n_kv_heads + kv_head) * head_dim;
    let dst_base =
        (((phys_id * n_layers + layer) * n_kv_heads + kv_head) * block_size + slot) * head_dim;

    let mut d = UNIT_POS_X;
    while d < head_dim {
        let s = (src_base + d) as usize;
        let o = (dst_base + d) as usize;
        k_pool[o] = k_src[s];
        v_pool[o] = v_src[s];
        d += 64u32;
    }
}

/// Paged Grouped-Query Attention using online softmax (no dynamic scratch buffer).
/// Grid: `CubeCount::Static(n_tokens, n_heads, 1)`, `CubeDim::new_1d(64)`.
#[cube(launch)]
pub fn paged_gqa_attention_kernel(
    q: &[f32],
    k_pool: &[f32],
    v_pool: &[f32],
    flat_block_tables: &[u32],
    table_offsets: &[u32],
    positions: &[u32],
    attn_out: &mut [f32],
    layer: u32,
    n_layers: u32,
    n_heads: u32,
    n_kv_heads: u32,
    block_size: u32,
    head_dim: u32,
) {
    let mut smem = Shared::<[f32]>::new_slice(64usize);
    let tok = CUBE_POS_X;
    let q_head = CUBE_POS_Y;
    let tid = UNIT_POS_X;
    let group_size = n_heads / n_kv_heads;
    let kv_head = q_head / group_size;
    let scale = 1.0f32 / f32::cast_from(head_dim).sqrt();
    let seq_len = positions[tok as usize] + 1u32;
    let q_base = (tok * n_heads + q_head) * head_dim;
    let table_base = table_offsets[tok as usize];
    let layer_stride = n_layers * n_kv_heads * block_size * head_dim;
    let layer_head_off = (layer * n_kv_heads + kv_head) * block_size * head_dim;

    // Online softmax state (per-thread output accumulator for lanes `d = tid, tid + 64, ...`).
    let mut acc0 = f32::new(0.0f32);
    let mut acc1 = f32::new(0.0f32);
    let mut acc2 = f32::new(0.0f32);
    let mut acc3 = f32::new(0.0f32);
    let mut max_score = f32::new(-1.0e30f32);
    let mut sum_exp = f32::new(0.0f32);

    for t in 0..seq_len {
        let phys_id = flat_block_tables[(table_base + t / block_size) as usize];
        let slot = t % block_size;
        let kv_base = phys_id * layer_stride + layer_head_off + slot * head_dim;

        let mut dot_part = 0.0f32;
        let mut d = tid;
        while d < head_dim {
            dot_part += q[(q_base + d) as usize] * k_pool[(kv_base + d) as usize];
            d += 64u32;
        }
        smem[tid as usize] = dot_part;
        sync_cube();
        let mut stride = 32u32;
        while stride > 0u32 {
            if tid < stride {
                smem[tid as usize] += smem[(tid + stride) as usize];
            }
            sync_cube();
            stride >>= 1u32;
        }
        let score = smem[0] * scale;
        // Ensure all threads finish reading `smem[0]` before the next iteration overwrites it.
        sync_cube();

        let new_max = if score > max_score { score } else { max_score };
        let alpha = (max_score - new_max).exp();
        let beta = (score - new_max).exp();
        sum_exp = sum_exp * alpha + beta;
        max_score = new_max;

        let d0 = tid;
        if d0 < head_dim {
            acc0 = acc0 * alpha + beta * v_pool[(kv_base + d0) as usize];
        }
        let d1 = tid + 64u32;
        if d1 < head_dim {
            acc1 = acc1 * alpha + beta * v_pool[(kv_base + d1) as usize];
        }
        let d2 = tid + 128u32;
        if d2 < head_dim {
            acc2 = acc2 * alpha + beta * v_pool[(kv_base + d2) as usize];
        }
        let d3 = tid + 192u32;
        if d3 < head_dim {
            acc3 = acc3 * alpha + beta * v_pool[(kv_base + d3) as usize];
        }
    }

    let inv_sum = if sum_exp > 0.0f32 {
        1.0f32 / sum_exp
    } else {
        0.0f32
    };
    let d0 = tid;
    if d0 < head_dim {
        attn_out[(q_base + d0) as usize] = acc0 * inv_sum;
    }
    let d1 = tid + 64u32;
    if d1 < head_dim {
        attn_out[(q_base + d1) as usize] = acc1 * inv_sum;
    }
    let d2 = tid + 128u32;
    if d2 < head_dim {
        attn_out[(q_base + d2) as usize] = acc2 * inv_sum;
    }
    let d3 = tid + 192u32;
    if d3 < head_dim {
        attn_out[(q_base + d3) as usize] = acc3 * inv_sum;
    }
}
