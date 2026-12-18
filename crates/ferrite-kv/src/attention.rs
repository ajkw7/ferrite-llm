use crate::allocator::BlockTable;
use crate::pool::PhysicalBlockPool;

/// Numerically stable scaled dot-product Grouped-Query Attention (GQA)
/// reading directly from non-contiguous physical KV-cache blocks via `block_table`.
///
/// - `q`: length `n_heads * head_dim`
/// - `out`: length `n_heads * head_dim` (overwritten)
/// - `pos`: inclusive maximum sequence position attending to `[0..=pos]`
#[allow(clippy::too_many_arguments)]
pub fn paged_gqa_attention(
    q: &[f32],
    layer: usize,
    pos: usize,
    block_table: &BlockTable,
    pool: &PhysicalBlockPool,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    scores_scratch: &mut Vec<f32>,
    out: &mut [f32],
) {
    let group_size = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let seq_len = pos + 1;
    let bs = pool.block_size();

    if scores_scratch.len() < seq_len {
        scores_scratch.resize(seq_len, 0.0);
    }

    for h in 0..n_heads {
        let kv_head = h / group_size;
        let q_off = h * head_dim;
        let q_head = &q[q_off..q_off + head_dim];
        let out_head = &mut out[q_off..q_off + head_dim];
        out_head.fill(0.0);

        let mut max_score = f32::NEG_INFINITY;
        for (t, score_slot) in scores_scratch.iter_mut().take(seq_len).enumerate() {
            let phys_id = block_table.blocks[t / bs];
            let slot = t % bs;
            let s = pool.dot_k(phys_id, layer, kv_head, slot, q_head) * scale;
            *score_slot = s;
            if s > max_score {
                max_score = s;
            }
        }

        let mut sum_exp = 0.0f32;
        for s in scores_scratch.iter_mut().take(seq_len) {
            let e = (*s - max_score).exp();
            *s = e;
            sum_exp += e;
        }
        let inv_sum = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };

        for (t, &e) in scores_scratch.iter().take(seq_len).enumerate() {
            let w = e * inv_sum;
            let phys_id = block_table.blocks[t / bs];
            let slot = t % bs;
            pool.axpy_v(phys_id, layer, kv_head, slot, w, out_head);
        }
    }
}
