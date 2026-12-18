use half::f16;

/// Quantize a slice of f32 values (length divisible by 32) into GGML `Q8_0` blocks.
/// Each block is 34 bytes: `[f16 scale (2B)][32 x i8 quants (32B)]`.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(32), "Q8_0 length must be divisible by 32");
    let mut out = Vec::with_capacity((src.len() / 32) * 34);
    for chunk in src.as_chunks::<32>().0 {
        let mut max_abs = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let scale = max_abs / 127.0;
        let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        for &v in chunk {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Dequantize GGML `Q8_0` blocks back into f32.
pub fn dequantize_q8_0(src: &[u8], dst: &mut [f32]) {
    let blocks = src.len() / 34;
    assert_eq!(dst.len(), blocks * 32);
    for (b, chunk) in src.as_chunks::<34>().0.iter().enumerate() {
        let scale = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..32 {
            out[i] = (chunk[2 + i] as i8 as f32) * scale;
        }
    }
}

/// Quantize a slice of f32 values (length divisible by 32) into GGML `Q4_0` blocks.
/// Each block is 18 bytes: `[f16 scale (2B)][16 bytes packed nibbles]`.
/// Low nibble holds element `i` (`0..16`), high nibble holds element `i + 16` (`16..32`), offset `-8`.
pub fn quantize_q4_0(src: &[f32]) -> Vec<u8> {
    assert!(src.len().is_multiple_of(32), "Q4_0 length must be divisible by 32");
    let mut out = Vec::with_capacity((src.len() / 32) * 18);
    for chunk in src.as_chunks::<32>().0 {
        let mut max_abs = 0.0f32;
        let mut max_val = 0.0f32;
        for &v in chunk {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
                max_val = v;
            }
        }
        let scale = max_val / -8.0;
        let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
        for i in 0..16 {
            let q0 = ((chunk[i] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
            let q1 = ((chunk[i + 16] * inv + 8.5).floor().clamp(0.0, 15.0)) as u8;
            out.push(q0 | (q1 << 4));
        }
    }
    out
}

/// Dequantize GGML `Q4_0` blocks back into f32.
pub fn dequantize_q4_0(src: &[u8], dst: &mut [f32]) {
    let blocks = src.len() / 18;
    assert_eq!(dst.len(), blocks * 32);
    for (b, chunk) in src.as_chunks::<18>().0.iter().enumerate() {
        let scale = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let packed = chunk[2 + i];
            let lo = (packed & 0x0F) as i32 - 8;
            let hi = (packed >> 4) as i32 - 8;
            out[i] = lo as f32 * scale;
            out[i + 16] = hi as f32 * scale;
        }
    }
}
