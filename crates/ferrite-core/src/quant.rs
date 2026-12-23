use ferrite_gguf::GgmlType;
use half::f16;

/// Quantize a slice of f32 values (length divisible by 32) into GGML `Q8_0` blocks.
/// Each block is 34 bytes: `[f16 scale (2B)][32 x i8 quants (32B)]`.
pub fn quantize_q8_0(src: &[f32]) -> Vec<u8> {
    assert!(
        src.len().is_multiple_of(32),
        "Q8_0 length must be divisible by 32"
    );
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
    assert!(
        src.len().is_multiple_of(32),
        "Q4_0 length must be divisible by 32"
    );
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

/// Elements in a K-quant block (`QK_K` in ggml).
pub(crate) const K_BLOCK: usize = 256;

#[inline]
fn f16_at(block: &[u8], at: usize) -> f32 {
    f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
}

// The K-quant layouts are those of `block_q4_K`, `block_q5_K` and `block_q6_K` in ggml's
// `ggml-common.h`, and the decoders follow `dequantize_row_*` in `ggml-quants.c`:
// <https://github.com/ggml-org/llama.cpp/tree/532f04bf68004eaa515dc6bce28000dec8f8a065/ggml/src>.

/// Scale and offset of the eight groups of 32 values in a `Q4_K` or `Q5_K` block. A value is
/// `scale * q - offset`.
#[inline]
pub(crate) fn k_scales(block: &[u8]) -> [(f32, f32); 8] {
    let (scale, offset_scale) = (f16_at(block, 0), f16_at(block, 2));
    // Six-bit numbers: the first four scales and offsets have a byte each, whose top two bits are
    // the high bits of the last four; the low bits of those share four more bytes.
    let (s, m, low) = (&block[4..8], &block[8..12], &block[12..16]);
    std::array::from_fn(|i| {
        let j = i % 4;
        let (a, b) = if i < 4 {
            (s[j] & 0x3F, m[j] & 0x3F)
        } else {
            (
                (low[j] & 0x0F) | ((s[j] >> 6) << 4),
                (low[j] >> 4) | ((m[j] >> 6) << 4),
            )
        };
        (scale * f32::from(a), offset_scale * f32::from(b))
    })
}

#[inline]
pub(crate) fn unpack_q4_k(block: &[u8; 144], out: &mut [f32; K_BLOCK]) {
    let scales = k_scales(block);
    for (g, (scale, offset)) in scales.into_iter().enumerate() {
        let packed = &block[16 + g / 2 * 32..][..32];
        for (o, &b) in out[g * 32..][..32].iter_mut().zip(packed) {
            let q = if g % 2 == 0 { b & 0x0F } else { b >> 4 };
            *o = scale * f32::from(q) - offset;
        }
    }
}

#[inline]
pub(crate) fn unpack_q5_k(block: &[u8; 176], out: &mut [f32; K_BLOCK]) {
    let scales = k_scales(block);
    let high = &block[16..48];
    for (g, (scale, offset)) in scales.into_iter().enumerate() {
        let packed = &block[48 + g / 2 * 32..][..32];
        for (j, o) in out[g * 32..][..32].iter_mut().enumerate() {
            let low = if g % 2 == 0 {
                packed[j] & 0x0F
            } else {
                packed[j] >> 4
            };
            let q = low | (((high[j] >> g) & 1) << 4);
            *o = scale * f32::from(q) - offset;
        }
    }
}

#[inline]
pub(crate) fn unpack_q6_k(block: &[u8; 210], out: &mut [f32; K_BLOCK]) {
    let scale = f16_at(block, 208);
    for (i, o) in out.iter_mut().enumerate() {
        // Each half of 128 values has 64 bytes of nibbles and 32 bytes of bit pairs.
        let (half, group, j) = (i / 128, i % 128 / 32, i % 32);
        let nibbles = block[half * 64 + (group % 2) * 32 + j];
        let low = if group < 2 {
            nibbles & 0x0F
        } else {
            nibbles >> 4
        };
        let high = (block[128 + half * 32 + j] >> (2 * group)) & 3;
        let sub_scale = f32::from(block[192 + i / 16].cast_signed());
        *o = scale * sub_scale * (f32::from(low | (high << 4)) - 32.0);
    }
}

/// `Q5_0` and, with an offset, `Q5_1`: `quantize.cpp` uses them for rows that are not a multiple
/// of 256, so `Q4_K_M` and `Q5_K_M` files contain them too.
#[inline]
fn unpack_q5(packed: &[u8], scale: f32, offset: f32, out: &mut [f32; 32]) {
    let high = u32::from_le_bytes([packed[0], packed[1], packed[2], packed[3]]);
    for (i, o) in out.iter_mut().enumerate() {
        let b = packed[4 + i % 16];
        let low = if i < 16 { b & 0x0F } else { b >> 4 };
        *o = scale * f32::from(low | (((high >> i) & 1) << 4) as u8) + offset;
    }
}

#[inline]
pub(crate) fn unpack_q5_0(block: &[u8; 22], out: &mut [f32; 32]) {
    let scale = f16_at(block, 0);
    unpack_q5(&block[2..], scale, -16.0 * scale, out);
}

#[inline]
pub(crate) fn unpack_q5_1(block: &[u8; 24], out: &mut [f32; 32]) {
    unpack_q5(&block[4..], f16_at(block, 0), f16_at(block, 2), out);
}

fn unpack_blocks<const B: usize, const N: usize>(
    src: &[u8],
    dst: &mut [f32],
    unpack: impl Fn(&[u8; B], &mut [f32; N]),
) {
    for (block, out) in src
        .as_chunks::<B>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<N>().0)
    {
        unpack(block, out);
    }
}

/// Decode one row of a tensor of any supported type. `dst` holds one value per element.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    assert_eq!(src.len(), dst.len() / ty.block_size() * ty.type_size());
    assert!(dst.len().is_multiple_of(ty.block_size()));
    match ty {
        GgmlType::F32 => unpack_blocks(src, dst, |b, out| *out = [f32::from_le_bytes(*b)]),
        GgmlType::F16 => unpack_blocks(src, dst, |b, out| *out = [f16::from_le_bytes(*b).to_f32()]),
        GgmlType::Q4_0 => dequantize_q4_0(src, dst),
        GgmlType::Q8_0 => dequantize_q8_0(src, dst),
        GgmlType::Q5_0 => unpack_blocks(src, dst, unpack_q5_0),
        GgmlType::Q5_1 => unpack_blocks(src, dst, unpack_q5_1),
        GgmlType::Q4K => unpack_blocks(src, dst, unpack_q4_k),
        GgmlType::Q5K => unpack_blocks(src, dst, unpack_q5_k),
        GgmlType::Q6K => unpack_blocks(src, dst, unpack_q6_k),
    }
}
