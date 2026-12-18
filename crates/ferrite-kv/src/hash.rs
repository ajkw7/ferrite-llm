use sha2::{Digest, Sha256};

use crate::config::BlockHash;

/// Compute a content-addressed chained block hash:
/// `SHA256(parent_hash || token_0_le || token_1_le || ... || token_{k-1}_le)`.
///
/// Chaining ensures that two blocks with identical tokens only share a prefix
/// cache entry when their entire preceding prompt prefix is also identical.
pub fn compute_block_hash(parent: Option<BlockHash>, tokens: &[u32]) -> BlockHash {
    let mut hasher = Sha256::new();
    match parent {
        Some(p) => {
            hasher.update([1u8]);
            hasher.update(p);
        }
        None => {
            hasher.update([0u8]);
        }
    }
    for &t in tokens {
        hasher.update(t.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}
