#![allow(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

use std::arch::x86_64::*;

use half::f16;

use crate::quant::k_scales;

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps::<1>(v);
    let lo = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(sums, sums);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// AVX2+FMA dot product between a raw little-endian `F32` weight row and an `f32` activation slice.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma` and that `w.len() == x.len() * 4`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    let n = x.len();
    let chunks = n / 8;
    let mut acc = _mm256_setzero_ps();
    let w_ptr = w.as_ptr();
    let x_ptr = x.as_ptr();

    for i in 0..chunks {
        let off = i * 8;
        // SAFETY: `off + 8 <= n`, so both loads stay within the validated slices.
        // `_mm256_loadu_ps` does not require alignment.
        let wv = unsafe { _mm256_loadu_ps(w_ptr.add(off * 4).cast::<f32>()) };
        let xv = unsafe { _mm256_loadu_ps(x_ptr.add(off)) };
        acc = _mm256_fmadd_ps(wv, xv, acc);
    }

    let mut sum = unsafe { hsum256_ps(acc) };
    for (i, &xv) in x.iter().enumerate().skip(chunks * 8) {
        let b = &w[i * 4..i * 4 + 4];
        sum += f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * xv;
    }
    sum
}

/// AVX2+FMA dot product between GGML `Q8_0` blocks and an `f32` activation slice.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma` and that
/// `w.len() == (x.len() / 32) * 34` and `x.len() % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q8_0_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();

    for (block, xb) in w
        .as_chunks::<34>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let scale_v = _mm256_set1_ps(scale);
        let q_ptr = block[2..].as_ptr();
        let x_ptr = xb.as_ptr();
        let mut block_acc = _mm256_setzero_ps();

        for i in 0..4 {
            let off = i * 8;
            // SAFETY: `q_ptr + off` has at least 8 bytes (block[2..34]) and `x_ptr + off`
            // has at least 8 f32 elements (xb[0..32]).
            let q8 = unsafe { _mm_loadl_epi64(q_ptr.add(off).cast::<__m128i>()) };
            let q32 = _mm256_cvtepi8_epi32(q8);
            let qf = _mm256_cvtepi32_ps(q32);
            let xf = unsafe { _mm256_loadu_ps(x_ptr.add(off)) };
            block_acc = _mm256_fmadd_ps(qf, xf, block_acc);
        }

        acc = _mm256_fmadd_ps(block_acc, scale_v, acc);
    }

    unsafe { hsum256_ps(acc) }
}

/// AVX2+FMA dot product between GGML `Q4_0` blocks and an `f32` activation slice.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma` and that
/// `w.len() == (x.len() / 32) * 18` and `x.len() % 32 == 0`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_0_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mask_low = _mm_set1_epi8(0x0F);
    let offset_8 = _mm256_set1_epi32(8);

    for (block, xb) in w
        .as_chunks::<18>()
        .0
        .iter()
        .zip(x.as_chunks::<32>().0.iter())
    {
        let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let scale_v = _mm256_set1_ps(scale);
        let q_ptr = block[2..].as_ptr();
        let x_ptr = xb.as_ptr();

        // SAFETY: `block[2..18]` contains exactly 16 packed bytes.
        let packed = unsafe { _mm_loadu_si128(q_ptr.cast::<__m128i>()) };
        let lo_u8 = _mm_and_si128(packed, mask_low);
        let hi_u8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_low);

        // Low half (elements 0..16)
        let lo_0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_u8), offset_8));
        let lo_1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo_u8)),
            offset_8,
        ));
        // High half (elements 16..32)
        let hi_0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_u8), offset_8));
        let hi_1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(
            _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi_u8)),
            offset_8,
        ));

        // SAFETY: `xb` has exactly 32 f32 elements.
        let mut block_acc = _mm256_mul_ps(lo_0, unsafe { _mm256_loadu_ps(x_ptr) });
        block_acc = _mm256_fmadd_ps(lo_1, unsafe { _mm256_loadu_ps(x_ptr.add(8)) }, block_acc);
        block_acc = _mm256_fmadd_ps(hi_0, unsafe { _mm256_loadu_ps(x_ptr.add(16)) }, block_acc);
        block_acc = _mm256_fmadd_ps(hi_1, unsafe { _mm256_loadu_ps(x_ptr.add(24)) }, block_acc);

        acc = _mm256_fmadd_ps(block_acc, scale_v, acc);
    }

    unsafe { hsum256_ps(acc) }
}

/// Lane sums of `q * x` for 16 signed bytes.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn mul_i8x16(q: __m128i, x: &[f32; 16]) -> __m256 {
    let lo = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
    let hi = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q)));
    // SAFETY: `x` has 16 elements and unaligned loads are allowed.
    let (x0, x1) = unsafe {
        (
            _mm256_loadu_ps(x.as_ptr()),
            _mm256_loadu_ps(x.as_ptr().add(8)),
        )
    };
    _mm256_fmadd_ps(hi, x1, _mm256_mul_ps(lo, x0))
}

/// AVX2+FMA dot product between GGML `Q4_K` blocks and an `f32` activation slice.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q4_k_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    let mask_low = _mm_set1_epi8(0x0F);
    let mut acc = _mm256_setzero_ps();
    for (block, xb) in w
        .as_chunks::<144>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let scales = k_scales(block);
        let packed = block[16..].as_chunks::<16>().0;
        let (x16, _) = xb.as_chunks::<16>();
        for (g, (scale, offset)) in scales.into_iter().enumerate() {
            let mut products = _mm256_setzero_ps();
            let mut plain = _mm256_setzero_ps();
            for half in 0..2 {
                let bytes: &[u8; 16] = &packed[g / 2 * 2 + half];
                let xs = &x16[g * 2 + half];
                // SAFETY: `bytes` has 16 elements and `xs` 16; unaligned loads are allowed.
                let (q, x0, x1) = unsafe {
                    (
                        _mm_loadu_si128(bytes.as_ptr().cast::<__m128i>()),
                        _mm256_loadu_ps(xs.as_ptr()),
                        _mm256_loadu_ps(xs.as_ptr().add(8)),
                    )
                };
                let q = if g % 2 == 0 {
                    q
                } else {
                    _mm_srli_epi16::<4>(q)
                };
                products = _mm256_add_ps(products, mul_i8x16(_mm_and_si128(q, mask_low), xs));
                plain = _mm256_add_ps(plain, _mm256_add_ps(x0, x1));
            }
            acc = _mm256_fmadd_ps(products, _mm256_set1_ps(scale), acc);
            acc = _mm256_fnmadd_ps(plain, _mm256_set1_ps(offset), acc);
        }
    }
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { hsum256_ps(acc) }
}

/// AVX2+FMA dot product between GGML `Q6_K` blocks and an `f32` activation slice.
///
/// # Safety
/// Caller must ensure the CPU supports `avx2` and `fma`.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot_q6_k_f32_avx2(w: &[u8], x: &[f32]) -> f32 {
    let mask_low = _mm_set1_epi8(0x0F);
    let mask_high = _mm_set1_epi8(0x30);
    let center = _mm_set1_epi8(32);
    let mut acc = _mm256_setzero_ps();
    for (block, xb) in w
        .as_chunks::<210>()
        .0
        .iter()
        .zip(x.as_chunks::<256>().0.iter())
    {
        let scale = f16::from_le_bytes([block[208], block[209]]).to_f32();
        let (low, _) = block[..128].as_chunks::<16>();
        let (high, _) = block[128..192].as_chunks::<16>();
        for (i, xs) in xb.as_chunks::<16>().0.iter().enumerate() {
            // Each half of 128 values has 64 bytes of nibbles and 32 bytes of bit pairs.
            let (half, group, part) = (i / 8, i % 8 / 2, i % 2);
            let low: &[u8; 16] = &low[half * 4 + (group % 2) * 2 + part];
            let high: &[u8; 16] = &high[half * 2 + part];
            // SAFETY: both arrays have 16 bytes and unaligned loads are allowed.
            let (low, high) = unsafe {
                (
                    _mm_loadu_si128(low.as_ptr().cast::<__m128i>()),
                    _mm_loadu_si128(high.as_ptr().cast::<__m128i>()),
                )
            };
            let low = if group < 2 {
                low
            } else {
                _mm_srli_epi16::<4>(low)
            };
            // Move the bit pair of this group to bits 4 and 5.
            let high = match group {
                0 => _mm_slli_epi16::<4>(high),
                1 => _mm_slli_epi16::<2>(high),
                2 => high,
                _ => _mm_srli_epi16::<2>(high),
            };
            let q = _mm_or_si128(_mm_and_si128(low, mask_low), _mm_and_si128(high, mask_high));
            let products = mul_i8x16(_mm_sub_epi8(q, center), xs);
            let sub_scale = f32::from(block[192 + i].cast_signed());
            acc = _mm256_fmadd_ps(products, _mm256_set1_ps(scale * sub_scale), acc);
        }
    }
    // SAFETY: the caller guarantees AVX2 support.
    unsafe { hsum256_ps(acc) }
}
