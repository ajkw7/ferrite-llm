use ferrite_gguf::RopeLayout;
use half::f16;

#[inline]
pub fn dot_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w.as_chunks::<4>().0.iter().zip(x.iter()) {
        let wv = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        sum += wv * xv;
    }
    sum
}

#[inline]
pub fn dot_f16_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (chunk, &xv) in w.as_chunks::<2>().0.iter().zip(x.iter()) {
        let wv = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        sum += wv * xv;
    }
    sum
}

#[inline]
pub fn dot_q8_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in w
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut block_sum = 0.0f32;
        for i in 0..32 {
            block_sum += (block[2 + i] as i8 as f32) * xb[i];
        }
        sum += block_sum * scale;
    }
    sum
}

#[inline]
pub fn dot_q4_0_f32_scalar(w: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (block, xb) in w
        .as_chunks::<18>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let mut block_sum = 0.0f32;
        for i in 0..16 {
            let packed = block[2 + i];
            let lo = (packed & 0x0F) as i32 - 8;
            let hi = (packed >> 4) as i32 - 8;
            block_sum += (lo as f32) * xb[i] + (hi as f32) * xb[i + 16];
        }
        sum += block_sum * scale;
    }
    sum
}

/// Dot product of `B`-byte blocks of `N` weights with `x`, decoding one block at a time.
#[inline]
pub(crate) fn dot_unpacked<const B: usize, const N: usize>(
    w: &[u8],
    x: &[f32],
    unpack: impl Fn(&[u8; B], &mut [f32; N]),
) -> f32 {
    let mut values = [0.0f32; N];
    let mut sum = 0.0f32;
    for (block, xb) in w.as_chunks::<B>().0.iter().zip(x.as_chunks::<N>().0.iter()) {
        unpack(block, &mut values);
        sum += values.iter().zip(xb).map(|(w, x)| w * x).sum::<f32>();
    }
    sum
}

/// Root-mean-square layer normalization: `out[i] = x[i] / rms(x) * weight[i]`.
pub fn rmsnorm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv_rms = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

/// Rotation per position of each value pair `i`: `theta^(-2i / head_dim) * freq_scale / factors[i]`,
/// as in `ggml_rope_cache_init` and `rope_yarn` without YaRN (ggml `ops.cpp`).
pub fn rope_frequencies(
    head_dim: usize,
    theta: f32,
    freq_scale: f32,
    factors: Option<&[f32]>,
) -> Vec<f32> {
    (0..head_dim / 2)
        .map(|i| {
            let factor = factors.and_then(|f| f.get(i)).copied().unwrap_or(1.0);
            1.0 / theta.powf((2 * i) as f32 / head_dim as f32) / factor * freq_scale
        })
        .collect()
}

/// Apply Rotary Position Embeddings (RoPE) without scaling in place.
pub fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    theta: f32,
    layout: RopeLayout,
) {
    let freqs = rope_frequencies(head_dim, theta, 1.0, None);
    apply_rope_frequencies(vec, n_heads, head_dim, pos, &freqs, layout);
}

/// Apply RoPE in place with one rotation rate per value pair (see [`rope_frequencies`]).
pub fn apply_rope_frequencies(
    vec: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    freqs: &[f32],
    layout: RopeLayout,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for (i, &freq) in freqs.iter().enumerate().take(half) {
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let (a, b) = match layout {
                RopeLayout::Interleaved => (base + 2 * i, base + 2 * i + 1),
                RopeLayout::HalfSplit => (base + i, base + i + half),
            };
            let x0 = vec[a];
            let x1 = vec[b];
            vec[a] = x0 * cos_a - x1 * sin_a;
            vec[b] = x0 * sin_a + x1 * cos_a;
        }
    }
}

/// SwiGLU activation: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul(gate: &mut [f32], up: &[f32]) {
    for (g, &u) in gate.iter_mut().zip(up.iter()) {
        let sig = 1.0 / (1.0 + (-*g).exp());
        *g = (*g * sig) * u;
    }
}
