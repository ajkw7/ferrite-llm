use std::collections::HashMap;

use crate::config::{BlockHash, BlockId, KvCacheConfig, KvCacheError, KvCacheStats};
use crate::hash::compute_block_hash;
use crate::pool::PhysicalBlockPool;

/// Per-sequence logical-to-physical block mapping.
#[derive(Debug, Clone, Default)]
pub struct BlockTable {
    pub blocks: Vec<BlockId>,
    /// Number of logical tokens actually populated or reserved in this table.
    pub num_tokens: usize,
    /// Number of full leading blocks that are already sealed in the prefix cache.
    pub sealed_blocks: usize,
    /// Running chained hash of the last sealed block.
    pub last_hash: Option<BlockHash>,
}

impl BlockTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn physical_block(&self, logical_block_idx: usize) -> Option<BlockId> {
        self.blocks.get(logical_block_idx).copied()
    }
}

#[derive(Debug, Clone, Default)]
pub struct PrefixMatch {
    pub table: BlockTable,
    pub num_cached_tokens: usize,
    /// Whether the lookup ended at a block that is not cached.
    pub missed: bool,
}

struct BlockMeta {
    ref_count: u32,
    hash: Option<BlockHash>,
    last_used_tick: u64,
}

/// Paged KV-cache combining a vLLM-style physical block allocator, Copy-on-Write
/// sharing, and content-addressed Automatic Prefix Caching (APC) with LRU eviction.
pub struct PagedKvCache {
    cfg: KvCacheConfig,
    pool: PhysicalBlockPool,
    meta: Vec<BlockMeta>,
    free_list: Vec<BlockId>,
    prefix_index: HashMap<BlockHash, BlockId>,
    tick: u64,
    active_tokens_total: usize,
    prefix_hits: u64,
    prefix_misses: u64,
    pending_cow_copies: Vec<(BlockId, BlockId)>,
}

impl PagedKvCache {
    pub fn new(cfg: KvCacheConfig) -> Self {
        let pool = PhysicalBlockPool::new(&cfg);
        let mut meta = Vec::with_capacity(cfg.num_blocks);
        let mut free_list = Vec::with_capacity(cfg.num_blocks);
        for id in (0..cfg.num_blocks).rev() {
            free_list.push(id as BlockId);
        }
        for _ in 0..cfg.num_blocks {
            meta.push(BlockMeta {
                ref_count: 0,
                hash: None,
                last_used_tick: 0,
            });
        }
        Self {
            cfg,
            pool,
            meta,
            free_list,
            prefix_index: HashMap::new(),
            tick: 0,
            active_tokens_total: 0,
            prefix_hits: 0,
            prefix_misses: 0,
            pending_cow_copies: Vec::new(),
        }
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.cfg
    }

    pub fn pool(&self) -> &PhysicalBlockPool {
        &self.pool
    }

    pub fn pool_mut(&mut self) -> &mut PhysicalBlockPool {
        &mut self.pool
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn allocate_physical_block(&mut self) -> Result<BlockId, KvCacheError> {
        if let Some(id) = self.free_list.pop() {
            let tick = self.next_tick();
            let m = &mut self.meta[id as usize];
            m.ref_count = 1;
            m.hash = None;
            m.last_used_tick = tick;
            return Ok(id);
        }

        // Evict the LRU cached block whose ref_count == 0.
        let mut victim: Option<(BlockId, u64)> = None;
        for (idx, m) in self.meta.iter().enumerate() {
            if m.ref_count == 0 && m.hash.is_some() {
                match victim {
                    None => victim = Some((idx as BlockId, m.last_used_tick)),
                    Some((_, best_tick)) if m.last_used_tick < best_tick => {
                        victim = Some((idx as BlockId, m.last_used_tick));
                    }
                    _ => {}
                }
            }
        }

        let Some((id, _)) = victim else {
            let active = self.meta.iter().filter(|m| m.ref_count > 0).count();
            return Err(KvCacheError::OutOfBlocks {
                total: self.cfg.num_blocks,
                active,
            });
        };

        let tick = self.next_tick();
        if let Some(old_hash) = self.meta[id as usize].hash.take() {
            self.prefix_index.remove(&old_hash);
        }
        let m = &mut self.meta[id as usize];
        m.ref_count = 1;
        m.last_used_tick = tick;
        Ok(id)
    }

    fn release_physical_block(&mut self, id: BlockId) {
        let tick = self.next_tick();
        let m = &mut self.meta[id as usize];
        if m.ref_count > 0 {
            m.ref_count -= 1;
            m.last_used_tick = tick;
            if m.ref_count == 0 && m.hash.is_none() {
                self.free_list.push(id);
            }
        }
    }

    /// Look up the longest contiguous prefix of full blocks already cached for `prompt_tokens`.
    pub fn match_prefix(&mut self, prompt_tokens: &[u32]) -> PrefixMatch {
        if !self.cfg.enable_prefix_cache || prompt_tokens.len() < self.cfg.block_size {
            return PrefixMatch::default();
        }

        let mut table = BlockTable::new();
        let mut missed = false;
        let bs = self.cfg.block_size;
        let full_chunks = prompt_tokens.len() / bs;
        let mut parent_hash: Option<BlockHash> = None;

        for chunk_idx in 0..full_chunks {
            let start = chunk_idx * bs;
            let chunk = &prompt_tokens[start..start + bs];
            let h = compute_block_hash(parent_hash, chunk);
            if let Some(&phys_id) = self.prefix_index.get(&h) {
                let tick = self.next_tick();
                let m = &mut self.meta[phys_id as usize];
                m.ref_count += 1;
                m.last_used_tick = tick;
                table.blocks.push(phys_id);
                table.num_tokens += bs;
                table.sealed_blocks += 1;
                table.last_hash = Some(h);
                self.active_tokens_total += bs;
                self.prefix_hits += 1;
                parent_hash = Some(h);
            } else {
                self.prefix_misses += 1;
                missed = true;
                break;
            }
        }

        let num_cached_tokens = table.num_tokens;
        PrefixMatch {
            table,
            num_cached_tokens,
            missed,
        }
    }

    /// Give back a match that could not be used. The lookup will be repeated, so it does not count.
    pub fn undo_match(&mut self, mut m: PrefixMatch) {
        self.prefix_hits -= m.table.sealed_blocks as u64;
        self.prefix_misses -= u64::from(m.missed);
        self.free_table(&mut m.table);
    }

    /// Ensure `table` owns enough physical blocks to store `needed_tokens`.
    pub fn ensure_capacity(
        &mut self,
        table: &mut BlockTable,
        needed_tokens: usize,
    ) -> Result<(), KvCacheError> {
        let bs = self.cfg.block_size;
        let needed_blocks = needed_tokens.div_ceil(bs);
        while table.blocks.len() < needed_blocks {
            let phys_id = self.allocate_physical_block()?;
            table.blocks.push(phys_id);
        }
        if needed_tokens > table.num_tokens {
            self.active_tokens_total += needed_tokens - table.num_tokens;
            table.num_tokens = needed_tokens;
        }
        Ok(())
    }

    /// Seal a newly filled logical block into the content-addressed prefix cache.
    /// If another sequence already sealed an identical block, deduplicate in place.
    pub fn seal_block(
        &mut self,
        table: &mut BlockTable,
        logical_block_idx: usize,
        chunk_tokens: &[u32],
    ) -> Result<BlockHash, KvCacheError> {
        let current_phys =
            *table
                .blocks
                .get(logical_block_idx)
                .ok_or(KvCacheError::InvalidLogicalBlock {
                    logical_idx: logical_block_idx,
                    table_len: table.blocks.len(),
                })?;
        let h = compute_block_hash(table.last_hash, chunk_tokens);

        if self.cfg.enable_prefix_cache {
            if let Some(&existing_phys) = self.prefix_index.get(&h) {
                if existing_phys != current_phys {
                    let tick = self.next_tick();
                    self.meta[existing_phys as usize].ref_count += 1;
                    self.meta[existing_phys as usize].last_used_tick = tick;
                    table.blocks[logical_block_idx] = existing_phys;
                    self.release_physical_block(current_phys);
                }
            } else {
                self.meta[current_phys as usize].hash = Some(h);
                self.prefix_index.insert(h, current_phys);
            }
        }

        table.sealed_blocks = table.sealed_blocks.max(logical_block_idx + 1);
        table.last_hash = Some(h);
        Ok(h)
    }

    /// Copy-on-Write: if `table.blocks[logical_block_idx]` is shared (`ref_count > 1`),
    /// allocate a private copy so mutations do not corrupt other sequences.
    pub fn cow_if_shared(
        &mut self,
        table: &mut BlockTable,
        logical_block_idx: usize,
    ) -> Result<BlockId, KvCacheError> {
        let old_id =
            *table
                .blocks
                .get(logical_block_idx)
                .ok_or(KvCacheError::InvalidLogicalBlock {
                    logical_idx: logical_block_idx,
                    table_len: table.blocks.len(),
                })?;
        if self.meta[old_id as usize].ref_count <= 1 {
            return Ok(old_id);
        }
        let new_id = self.allocate_physical_block()?;
        self.pool.copy_block(old_id, new_id);
        self.pending_cow_copies.push((old_id, new_id));
        table.blocks[logical_block_idx] = new_id;
        self.release_physical_block(old_id);
        Ok(new_id)
    }

    /// Drain pending Copy-on-Write `(src_block, dst_block)` copies so a device-resident
    /// KV pool can mirror them on GPU.
    pub fn take_cow_copies(&mut self) -> Vec<(BlockId, BlockId)> {
        std::mem::take(&mut self.pending_cow_copies)
    }

    /// Resolve `(phys_id, slot)` for `pos` and run layer-0 Copy-on-Write if the block is shared,
    /// without writing to the CPU [`PhysicalBlockPool`].
    pub fn reserve_kv_pos(
        &mut self,
        table: &mut BlockTable,
        layer: usize,
        pos: usize,
    ) -> Result<(BlockId, usize), KvCacheError> {
        let bs = self.cfg.block_size;
        let logical_idx = pos / bs;
        let slot = pos % bs;
        let phys_id = if layer == 0 {
            self.cow_if_shared(table, logical_idx)?
        } else {
            *table
                .blocks
                .get(logical_idx)
                .ok_or(KvCacheError::InvalidLogicalBlock {
                    logical_idx,
                    table_len: table.blocks.len(),
                })?
        };
        Ok((phys_id, slot))
    }

    /// Write K and V for a token at logical position `pos` into `table`.
    pub fn write_kv_for_pos(
        &mut self,
        table: &mut BlockTable,
        layer: usize,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), KvCacheError> {
        let (phys_id, slot) = self.reserve_kv_pos(table, layer, pos)?;
        self.pool.write_kv(phys_id, layer, slot, k, v);
        Ok(())
    }

    /// Truncate `table` back to `new_len` tokens, releasing trailing blocks.
    /// Used by speculative decoding rollback on draft token rejection.
    pub fn truncate(&mut self, table: &mut BlockTable, new_len: usize) {
        if new_len >= table.num_tokens {
            return;
        }
        let removed = table.num_tokens - new_len;
        self.active_tokens_total = self.active_tokens_total.saturating_sub(removed);
        table.num_tokens = new_len;

        let bs = self.cfg.block_size;
        let keep_blocks = new_len.div_ceil(bs);
        while table.blocks.len() > keep_blocks {
            if let Some(id) = table.blocks.pop() {
                self.release_physical_block(id);
            }
        }
        if table.sealed_blocks > keep_blocks {
            table.sealed_blocks = keep_blocks;
            table.last_hash = None;
        }
    }

    /// Release all physical blocks held by `table`.
    /// Sealed blocks remain in the prefix cache (evictable under LRU) while unsealed blocks return immediately to `free_list`.
    pub fn free_table(&mut self, table: &mut BlockTable) {
        self.active_tokens_total = self.active_tokens_total.saturating_sub(table.num_tokens);
        table.num_tokens = 0;
        table.sealed_blocks = 0;
        table.last_hash = None;
        for id in table.blocks.drain(..) {
            self.release_physical_block(id);
        }
    }

    pub fn stats(&self) -> KvCacheStats {
        let total_blocks = self.cfg.num_blocks;
        let used_blocks = self.meta.iter().filter(|m| m.ref_count > 0).count();
        let cached_evictable_blocks = self
            .meta
            .iter()
            .filter(|m| m.ref_count == 0 && m.hash.is_some())
            .count();
        let free_blocks = total_blocks.saturating_sub(used_blocks + cached_evictable_blocks);
        let allocated_slots = used_blocks * self.cfg.block_size;
        let active_tokens = self.active_tokens_total;
        let utilization_ratio = if allocated_slots > 0 {
            (active_tokens as f64 / allocated_slots as f64).min(1.0)
        } else {
            0.0
        };
        let internal_fragmentation_ratio = if allocated_slots > 0 {
            (1.0 - utilization_ratio).max(0.0)
        } else {
            0.0
        };
        let bytes_per_token = self.cfg.n_layers
            * 2
            * self.cfg.n_kv_heads
            * self.cfg.head_dim
            * self.cfg.dtype.elem_bytes();

        KvCacheStats {
            total_blocks,
            used_blocks,
            cached_evictable_blocks,
            free_blocks,
            active_tokens,
            allocated_slots,
            utilization_ratio,
            internal_fragmentation_ratio,
            prefix_hits: self.prefix_hits,
            prefix_misses: self.prefix_misses,
            bytes_allocated: used_blocks * self.cfg.bytes_per_block(),
            bytes_used_logical: active_tokens * bytes_per_token,
        }
    }
}
