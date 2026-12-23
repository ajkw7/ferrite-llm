#![forbid(unsafe_code)]

pub mod allocator;
pub mod attention;
pub mod config;
pub mod contiguous_baseline;
pub mod hash;
pub mod pool;

pub use allocator::{BlockTable, PagedKvCache, PrefixMatch};
pub use attention::paged_gqa_attention;
pub use config::{BlockHash, BlockId, KvCacheConfig, KvCacheError, KvCacheStats, KvDtype};
pub use contiguous_baseline::ContiguousKvBaseline;
pub use hash::compute_block_hash;
pub use pool::PhysicalBlockPool;

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg(num_blocks: usize, dtype: KvDtype, enable_prefix_cache: bool) -> KvCacheConfig {
        KvCacheConfig {
            n_layers: 2,
            n_kv_heads: 2,
            head_dim: 4,
            block_size: 4,
            num_blocks,
            dtype,
            enable_prefix_cache,
        }
    }

    #[test]
    fn alloc_exhaustion_and_free() -> Result<(), KvCacheError> {
        let mut cache = PagedKvCache::new(test_cfg(3, KvDtype::F32, false));
        let mut t1 = BlockTable::new();
        let mut t2 = BlockTable::new();
        cache.ensure_capacity(&mut t1, 8)?; // 2 blocks
        cache.ensure_capacity(&mut t2, 4)?; // 1 block
        assert_eq!(cache.stats().used_blocks, 3);
        assert_eq!(cache.stats().free_blocks, 0);

        let mut t3 = BlockTable::new();
        let err = cache.ensure_capacity(&mut t3, 1);
        assert!(matches!(err, Err(KvCacheError::OutOfBlocks { .. })));

        cache.free_table(&mut t1);
        assert_eq!(cache.stats().used_blocks, 1);
        assert_eq!(cache.stats().free_blocks, 2);
        cache.ensure_capacity(&mut t3, 8)?;
        cache.free_table(&mut t2);
        cache.free_table(&mut t3);
        assert_eq!(cache.stats().used_blocks, 0);
        Ok(())
    }

    #[test]
    fn prefix_cache_hit_dedup_and_lru_eviction() -> Result<(), KvCacheError> {
        let mut cache = PagedKvCache::new(test_cfg(4, KvDtype::F32, true));
        let prompt = vec![10, 11, 12, 13, 20, 21, 22, 23, 99];

        let mut t1 = BlockTable::new();
        cache.ensure_capacity(&mut t1, prompt.len())?;
        cache.seal_block(&mut t1, 0, &prompt[0..4])?;
        cache.seal_block(&mut t1, 1, &prompt[4..8])?;
        cache.free_table(&mut t1);

        // Blocks stay cached & evictable with ref_count == 0
        assert_eq!(cache.stats().cached_evictable_blocks, 2);

        let m = cache.match_prefix(&prompt);
        assert_eq!(m.num_cached_tokens, 8);
        assert_eq!(m.table.blocks.len(), 2);
        assert_eq!(cache.stats().prefix_hits, 2);

        // Release and force eviction by allocating 4 fresh blocks
        let mut t_match = m.table;
        cache.free_table(&mut t_match);
        let mut t_big = BlockTable::new();
        cache.ensure_capacity(&mut t_big, 16)?; // 4 blocks -> evicts both cached blocks
        assert_eq!(cache.stats().used_blocks, 4);
        assert_eq!(cache.stats().cached_evictable_blocks, 0);
        cache.free_table(&mut t_big);
        Ok(())
    }

    #[test]
    fn cow_isolates_shared_block() -> Result<(), KvCacheError> {
        let mut cache = PagedKvCache::new(test_cfg(4, KvDtype::F32, true));
        let tokens = [1, 2, 3, 4];
        let mut t1 = BlockTable::new();
        cache.ensure_capacity(&mut t1, 4)?;
        let k1 = vec![1.0f32; 8];
        let v1 = vec![2.0f32; 8];
        cache.write_kv_for_pos(&mut t1, 0, 0, &k1, &v1)?;
        cache.seal_block(&mut t1, 0, &tokens)?;

        let mut t2 = cache.match_prefix(&tokens).table;
        assert_eq!(t1.blocks[0], t2.blocks[0]);

        let k2 = vec![9.0f32; 8];
        let v2 = vec![8.0f32; 8];
        cache.write_kv_for_pos(&mut t2, 0, 0, &k2, &v2)?;
        assert_ne!(t1.blocks[0], t2.blocks[0]);

        let d1 = cache.pool().dot_k(t1.blocks[0], 0, 0, 0, &[1.0; 4]);
        let d2 = cache.pool().dot_k(t2.blocks[0], 0, 0, 0, &[1.0; 4]);
        assert!((d1 - 4.0).abs() < 1e-5);
        assert!((d2 - 36.0).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn paged_gqa_matches_dense_attention() -> Result<(), KvCacheError> {
        for dtype in [KvDtype::F32, KvDtype::F16] {
            let mut cache = PagedKvCache::new(test_cfg(8, dtype, false));
            let n_heads = 4;
            let n_kv_heads = 2;
            let head_dim = 4;
            let seq_len = 7; // spans 2 blocks
            let mut table = BlockTable::new();
            cache.ensure_capacity(&mut table, seq_len)?;

            let mut ks = Vec::new();
            let mut vs = Vec::new();
            for t in 0..seq_len {
                let k: Vec<f32> = (0..(n_kv_heads * head_dim))
                    .map(|i| ((t * 7 + i * 3) as f32 * 0.1).sin())
                    .collect();
                let v: Vec<f32> = (0..(n_kv_heads * head_dim))
                    .map(|i| ((t * 5 + i * 11) as f32 * 0.1).cos())
                    .collect();
                cache.write_kv_for_pos(&mut table, 0, t, &k, &v)?;
                ks.push(k);
                vs.push(v);
            }

            let q: Vec<f32> = (0..(n_heads * head_dim))
                .map(|i| (i as f32 * 0.2).cos())
                .collect();
            let mut paged_out = vec![0.0f32; n_heads * head_dim];
            let mut scratch = Vec::new();
            paged_gqa_attention(
                &q,
                0,
                seq_len - 1,
                &table,
                cache.pool(),
                n_heads,
                n_kv_heads,
                head_dim,
                &mut scratch,
                &mut paged_out,
            );

            // Reference dense attention
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut dense_out = vec![0.0f32; n_heads * head_dim];
            for h in 0..n_heads {
                let kvh = h / (n_heads / n_kv_heads);
                let mut scores = Vec::with_capacity(seq_len);
                let mut max_s = f32::NEG_INFINITY;
                for k_t in &ks {
                    let mut s = 0.0f32;
                    for d in 0..head_dim {
                        s += q[h * head_dim + d] * k_t[kvh * head_dim + d];
                    }
                    s *= scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (t, v_t) in vs.iter().enumerate() {
                    let w = exps[t] / sum;
                    for d in 0..head_dim {
                        dense_out[h * head_dim + d] += w * v_t[kvh * head_dim + d];
                    }
                }
            }

            let tol = match dtype {
                KvDtype::F32 => 1e-5,
                KvDtype::F16 => 1e-3,
            };
            for (a, b) in paged_out.iter().zip(dense_out.iter()) {
                assert!(
                    (a - b).abs() < tol,
                    "dtype={dtype:?} diff={}",
                    (a - b).abs()
                );
            }
        }
        Ok(())
    }

    #[test]
    fn truncate_frees_trailing_blocks() -> Result<(), KvCacheError> {
        let mut cache = PagedKvCache::new(test_cfg(8, KvDtype::F32, false));
        let mut t = BlockTable::new();
        cache.ensure_capacity(&mut t, 10)?; // 3 blocks
        assert_eq!(cache.stats().used_blocks, 3);
        cache.truncate(&mut t, 4); // 1 block
        assert_eq!(t.blocks.len(), 1);
        assert_eq!(t.num_tokens, 4);
        assert_eq!(cache.stats().used_blocks, 1);
        cache.truncate(&mut t, 0);
        assert_eq!(cache.stats().used_blocks, 0);
        Ok(())
    }
}
