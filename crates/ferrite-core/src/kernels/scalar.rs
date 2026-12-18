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
    for (block, xb) in w.as_chunks::<34>().0.iter().zip(x.as_chunks::<32>().0.iter()) {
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
    for (block, xb) in w.as_chunks::<18>().0.iter().zip(x.as_chunks::<32>().0.iter()) {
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

/// Apply Rotary Position Embeddings (RoPE, Llama/NeoX half-split layout) in place.
pub fn apply_rope(vec: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    for h in 0..n_heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / head_dim as f32);
            let angle = pos_f * freq;
            let (sin_a, cos_a) = angle.sin_cos();
            let x0 = vec[base + i];
            let x1 = vec[base + i + half];
            vec[base + i] = x0 * cos_a - x1 * sin_a;
            vec[base + i + half] = x0 * sin_a + x1 * cos_a;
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
