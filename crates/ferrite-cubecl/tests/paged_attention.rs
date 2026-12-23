#![cfg(any(feature = "wgpu", feature = "cuda"))]

use cubecl::client::Client;
use ferrite_cubecl::kernels::paged_attention::TILE_KV;
use ferrite_cubecl::{CubeKvPool, GpuBuf};
use ferrite_kv::{KvCacheConfig, KvDtype};

fn try_client() -> Option<(Client, String)> {
    #[cfg(feature = "cuda")]
    if let Ok(pair) = ferrite_cubecl::try_new_cuda_client() {
        return Some(pair);
    }
    #[cfg(feature = "wgpu")]
    if let Ok(pair) = ferrite_cubecl::try_new_wgpu_client() {
        return Some(pair);
    }
    None
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn cpu_paged_gqa_attention(
    q: &[f32],
    k_seqs: &[&[f32]],
    v_seqs: &[&[f32]],
    positions: &[u32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let n_tokens = positions.len();
    let group = n_heads / n_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; n_tokens * n_heads * head_dim];

    for tok in 0..n_tokens {
        let seq_len = positions[tok] as usize + 1;
        let k_all = k_seqs[tok];
        let v_all = v_seqs[tok];
        for h in 0..n_heads {
            let kvh = h / group;
            let q_off = (tok * n_heads + h) * head_dim;
            let qh = &q[q_off..q_off + head_dim];
            let mut scores = vec![0.0f32; seq_len];
            let mut max_s = f32::NEG_INFINITY;
            for (t, score_slot) in scores.iter_mut().enumerate().take(seq_len) {
                let kbase = (t * n_kv_heads + kvh) * head_dim;
                let s = qh
                    .iter()
                    .zip(&k_all[kbase..kbase + head_dim])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
                *score_slot = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for (t, &e) in exps.iter().enumerate().take(seq_len) {
                let w = e / sum_e;
                let vbase = (t * n_kv_heads + kvh) * head_dim;
                for d in 0..head_dim {
                    out[q_off + d] += w * v_all[vbase + d];
                }
            }
        }
    }
    out
}

fn gen_vec(len: usize, seed: f32, freq: f32, use_cos: bool) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = (i as f32 + seed) * freq;
            if use_cos { x.cos() } else { x.sin() }
        })
        .collect()
}

fn check_single_seq(
    client: &Client,
    head_dim: usize,
    seq_len: usize,
    block_size: usize,
    n_heads: usize,
    n_kv_heads: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let n_logical_blocks = seq_len.div_ceil(block_size);
    // Allocate extra physical blocks and map them in reversed/strided order.
    let num_blocks = n_logical_blocks * 2 + 1;
    let blocks: Vec<u32> = (0..n_logical_blocks)
        .map(|i| ((n_logical_blocks - 1 - i) * 2 + 1) as u32)
        .collect();

    let cfg = KvCacheConfig {
        n_layers: 2,
        n_kv_heads,
        head_dim,
        block_size,
        num_blocks,
        dtype: KvDtype::F32,
        enable_prefix_cache: false,
    };
    let pool = CubeKvPool::new(client, &cfg)?;
    let layer = 1usize;
    let kv_dim = n_kv_heads * head_dim;
    let q_dim = n_heads * head_dim;

    let k_all = gen_vec(seq_len * kv_dim, 0.5, 0.13, false);
    let v_all = gen_vec(seq_len * kv_dim, 1.2, 0.17, true);
    let phys: Vec<u32> = (0..seq_len).map(|t| blocks[t / block_size]).collect();
    let slots: Vec<u32> = (0..seq_len).map(|t| (t % block_size) as u32).collect();
    pool.write_kv(
        client,
        layer,
        seq_len,
        &GpuBuf::from_slice(client, &k_all),
        &GpuBuf::from_slice(client, &v_all),
        &GpuBuf::from_slice(client, &phys),
        &GpuBuf::from_slice(client, &slots),
    )?;

    let q = gen_vec(q_dim, 2.3, 0.07, false);
    let positions = [(seq_len - 1) as u32];
    let out_buf = GpuBuf::<f32>::empty(client, q_dim);
    pool.paged_gqa_attention(
        client,
        layer,
        1,
        n_heads,
        &GpuBuf::from_slice(client, &q),
        &GpuBuf::from_slice(client, &blocks),
        &GpuBuf::from_slice(client, &[0u32]),
        &GpuBuf::from_slice(client, &positions),
        &out_buf,
    )?;
    let got = out_buf.read_all(client)?;
    let expected = cpu_paged_gqa_attention(
        &q,
        &[&k_all],
        &[&v_all],
        &positions,
        n_heads,
        n_kv_heads,
        head_dim,
    );
    let diff = max_abs_diff(&expected, &got);
    assert!(
        diff < 1e-4,
        "head_dim={head_dim} seq_len={seq_len} block_size={block_size} diff={diff}"
    );
    Ok(())
}

#[test]
fn paged_attention_head_dims_and_seq_lengths() -> Result<(), Box<dyn std::error::Error>> {
    let Some((client, name)) = try_client() else {
        eprintln!("skipping paged_attention_head_dims_and_seq_lengths: no GPU/CUDA device");
        return Ok(());
    };
    eprintln!("running paged_attention_head_dims_and_seq_lengths on {name}");

    let tile = TILE_KV as usize;
    let head_dims = [64usize, 128, 256, 320, 512];
    let seq_lens = [1usize, tile - 3, tile, tile + 5, tile * 2 + 3];
    let block_size = 6usize;

    for &hd in &head_dims {
        for &sl in &seq_lens {
            check_single_seq(&client, hd, sl, block_size, 6, 2)?;
        }
    }
    Ok(())
}

#[test]
fn paged_attention_multitoken_gqa_noncontiguous() -> Result<(), Box<dyn std::error::Error>> {
    let Some((client, name)) = try_client() else {
        eprintln!("skipping paged_attention_multitoken_gqa_noncontiguous: no GPU/CUDA device");
        return Ok(());
    };
    eprintln!("running paged_attention_multitoken_gqa_noncontiguous on {name}");

    let block_size = 5usize;
    let n_heads = 8usize;
    let n_kv_heads = 2usize;

    for head_dim in [128usize, 320usize] {
        // Three independent sequences in one batch with lengths <, ==, and > TILE_KV.
        let seq_lens = [7usize, TILE_KV as usize, TILE_KV as usize + 9];
        let block_tables: Vec<Vec<u32>> = vec![vec![8, 2], vec![5, 0, 9, 3], vec![7, 1, 10, 4, 6]];
        let total_blocks = 12usize;

        let cfg = KvCacheConfig {
            n_layers: 1,
            n_kv_heads,
            head_dim,
            block_size,
            num_blocks: total_blocks,
            dtype: KvDtype::F32,
            enable_prefix_cache: false,
        };
        let pool = CubeKvPool::new(&client, &cfg)?;
        let kv_dim = n_kv_heads * head_dim;

        let mut k_seqs = Vec::with_capacity(seq_lens.len());
        let mut v_seqs = Vec::with_capacity(seq_lens.len());
        let mut flat_tables = Vec::new();
        let mut table_offsets = Vec::new();
        let mut positions = Vec::new();

        for (i, &sl) in seq_lens.iter().enumerate() {
            let k_seq = gen_vec(sl * kv_dim, (i + 1) as f32 * 3.1, 0.11, false);
            let v_seq = gen_vec(sl * kv_dim, (i + 1) as f32 * 5.7, 0.19, true);
            let phys: Vec<u32> = (0..sl).map(|t| block_tables[i][t / block_size]).collect();
            let slots: Vec<u32> = (0..sl).map(|t| (t % block_size) as u32).collect();
            pool.write_kv(
                &client,
                0,
                sl,
                &GpuBuf::from_slice(&client, &k_seq),
                &GpuBuf::from_slice(&client, &v_seq),
                &GpuBuf::from_slice(&client, &phys),
                &GpuBuf::from_slice(&client, &slots),
            )?;
            table_offsets.push(flat_tables.len() as u32);
            flat_tables.extend_from_slice(&block_tables[i]);
            positions.push((sl - 1) as u32);
            k_seqs.push(k_seq);
            v_seqs.push(v_seq);
        }

        let n_tokens = seq_lens.len();
        let q = gen_vec(n_tokens * n_heads * head_dim, 4.2, 0.09, false);
        let out_buf = GpuBuf::<f32>::empty(&client, q.len());
        pool.paged_gqa_attention(
            &client,
            0,
            n_tokens,
            n_heads,
            &GpuBuf::from_slice(&client, &q),
            &GpuBuf::from_slice(&client, &flat_tables),
            &GpuBuf::from_slice(&client, &table_offsets),
            &GpuBuf::from_slice(&client, &positions),
            &out_buf,
        )?;
        let got = out_buf.read_all(&client)?;
        let k_refs: Vec<&[f32]> = k_seqs.iter().map(Vec::as_slice).collect();
        let v_refs: Vec<&[f32]> = v_seqs.iter().map(Vec::as_slice).collect();
        let expected = cpu_paged_gqa_attention(
            &q,
            &k_refs,
            &v_refs,
            &positions,
            n_heads,
            n_kv_heads,
            head_dim,
        );
        let diff = max_abs_diff(&expected, &got);
        assert!(diff < 1e-4, "multitoken head_dim={head_dim} diff={diff}");
    }
    Ok(())
}
