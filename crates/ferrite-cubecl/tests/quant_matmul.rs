//! Parity tests for CubeCL quantized and dense matmul kernels across single-token
//! decode and batched tiled execution (`wgpu` and `cuda`).
#![cfg(any(feature = "wgpu", feature = "cuda"))]

use cubecl::prelude::Client;
use ferrite_cubecl::{CubeWeight, GpuBuf};
use ferrite_gguf::GgmlType;
use half::f16;
use std::error::Error;

const TOKEN_COUNTS: [usize; 6] = [1, 3, 4, 7, 8, 13];

const ALL_FORMATS: [GgmlType; 9] = [
    GgmlType::Q8_0,
    GgmlType::Q4_0,
    GgmlType::Q4K,
    GgmlType::Q5K,
    GgmlType::Q6K,
    GgmlType::Q5_0,
    GgmlType::Q5_1,
    GgmlType::F16,
    GgmlType::F32,
];

struct Lcg(u32);

impl Lcg {
    fn next_byte(&mut self) -> u8 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.0 >> 24) as u8
    }
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn k_scale_min(block: &[u8], g: usize) -> (f32, f32) {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let dmin = f16::from_le_bytes([block[2], block[3]]).to_f32();
    let j = g & 3;
    let s = block[4 + j];
    let m = block[8 + j];
    let (a, b) = if g >= 4 {
        let low = block[12 + j];
        (
            (low & 0x0F) | ((s >> 6) << 4),
            (low >> 4) | ((m >> 6) << 4),
        )
    } else {
        (s & 0x3F, m & 0x3F)
    };
    (d * a as f32, dmin * b as f32)
}

fn dequant_row_q8_0(src: &[u8], dst: &mut [f32]) {
    for (b, c) in src.as_chunks::<34>().0.iter().enumerate() {
        let d = f16::from_le_bytes([c[0], c[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = c[2 + i] as i8 as f32 * d;
        }
    }
}

fn dequant_row_q4_0(src: &[u8], dst: &mut [f32]) {
    for (b, c) in src.as_chunks::<18>().0.iter().enumerate() {
        let d = f16::from_le_bytes([c[0], c[1]]).to_f32();
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let p = c[2 + i];
            out[i] = ((p & 0x0F) as i32 - 8) as f32 * d;
            out[i + 16] = ((p >> 4) as i32 - 8) as f32 * d;
        }
    }
}

fn dequant_row_q4_k(src: &[u8], dst: &mut [f32]) {
    for (b, block) in src.as_chunks::<144>().0.iter().enumerate() {
        let base = &mut dst[b * 256..(b + 1) * 256];
        for g in 0..8 {
            let (scale, min_v) = k_scale_min(block, g);
            let packed = 16 + (g / 2) * 32;
            let shift = 4 * (g & 1);
            for j in 0..32 {
                let q = ((block[packed + j] >> shift) & 0x0F) as f32;
                base[g * 32 + j] = scale * q - min_v;
            }
        }
    }
}

fn dequant_row_q5_k(src: &[u8], dst: &mut [f32]) {
    for (b, block) in src.as_chunks::<176>().0.iter().enumerate() {
        let base = &mut dst[b * 256..(b + 1) * 256];
        for g in 0..8 {
            let (scale, min_v) = k_scale_min(block, g);
            let packed = 48 + (g / 2) * 32;
            let shift = 4 * (g & 1);
            for j in 0..32 {
                let low = (block[packed + j] >> shift) & 0x0F;
                let high = (block[16 + j] >> g) & 1;
                let q = (low | (high << 4)) as f32;
                base[g * 32 + j] = scale * q - min_v;
            }
        }
    }
}

fn dequant_row_q6_k(src: &[u8], dst: &mut [f32]) {
    for (b, block) in src.as_chunks::<210>().0.iter().enumerate() {
        let base = &mut dst[b * 256..(b + 1) * 256];
        let d = f16::from_le_bytes([block[208], block[209]]).to_f32();
        for g in 0..8 {
            let half_idx = g / 4;
            let group = g & 3;
            let nibbles = half_idx * 64 + (group & 1) * 32;
            let pairs = 128 + half_idx * 32;
            let low_shift = 4 * (group >> 1);
            let high_shift = 2 * group;
            let s0 = block[192 + 2 * g] as i8 as f32;
            let s1 = block[193 + 2 * g] as i8 as f32;
            for j in 0..32 {
                let low = (block[nibbles + j] >> low_shift) & 0x0F;
                let high = (block[pairs + j] >> high_shift) & 3;
                let q = ((low | (high << 4)) as i32 - 32) as f32;
                let s = if j < 16 { s0 } else { s1 };
                base[g * 32 + j] = d * s * q;
            }
        }
    }
}

fn dequant_row_q5_0(src: &[u8], dst: &mut [f32]) {
    for (b, block) in src.as_chunks::<22>().0.iter().enumerate() {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let qh = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let q0 = ((block[6 + i] & 0x0F) as u32) | (((qh >> i) & 1) << 4);
            let q1 = ((block[6 + i] >> 4) as u32) | (((qh >> (i + 16)) & 1) << 4);
            out[i] = (q0 as i32 - 16) as f32 * d;
            out[i + 16] = (q1 as i32 - 16) as f32 * d;
        }
    }
}

fn dequant_row_q5_1(src: &[u8], dst: &mut [f32]) {
    for (b, block) in src.as_chunks::<24>().0.iter().enumerate() {
        let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
        let m = f16::from_le_bytes([block[2], block[3]]).to_f32();
        let qh = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
        let out = &mut dst[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let q0 = ((block[8 + i] & 0x0F) as u32) | (((qh >> i) & 1) << 4);
            let q1 = ((block[8 + i] >> 4) as u32) | (((qh >> (i + 16)) & 1) << 4);
            out[i] = q0 as f32 * d + m;
            out[i + 16] = q1 as f32 * d + m;
        }
    }
}

fn dequant_row_ref(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    match ty {
        GgmlType::Q8_0 => dequant_row_q8_0(src, dst),
        GgmlType::Q4_0 => dequant_row_q4_0(src, dst),
        GgmlType::Q4K => dequant_row_q4_k(src, dst),
        GgmlType::Q5K => dequant_row_q5_k(src, dst),
        GgmlType::Q6K => dequant_row_q6_k(src, dst),
        GgmlType::Q5_0 => dequant_row_q5_0(src, dst),
        GgmlType::Q5_1 => dequant_row_q5_1(src, dst),
        GgmlType::F16 => {
            for (i, c) in src.as_chunks::<2>().0.iter().enumerate() {
                dst[i] = f16::from_le_bytes([c[0], c[1]]).to_f32();
            }
        }
        GgmlType::F32 => {
            for (i, c) in src.as_chunks::<4>().0.iter().enumerate() {
                dst[i] = f32::from_le_bytes(*c);
            }
        }
    }
}

fn scale_offsets(ty: GgmlType) -> &'static [usize] {
    match ty {
        GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q5_0 => &[0],
        GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q5_1 => &[0, 2],
        GgmlType::Q6K => &[208],
        GgmlType::F16 | GgmlType::F32 => &[],
    }
}

fn build_weights(
    ty: GgmlType,
    rows: usize,
    cols: usize,
    seed: u32,
    subnormal_scales: bool,
) -> Result<Vec<u8>, Box<dyn Error>> {
    if ty == GgmlType::F32 {
        let vals: Vec<f32> = (0..rows * cols)
            .map(|i| ((i.wrapping_add(seed as usize) as f32) * 0.037).sin() * 0.5)
            .collect();
        return Ok(bytemuck::cast_slice(&vals).to_vec());
    }
    let mut rng = Lcg(seed);
    let total = rows * ty.byte_size_for_elements(cols)?;
    let mut bytes: Vec<u8> = (0..total).map(|_| rng.next_byte()).collect();
    let scales = scale_offsets(ty);
    if ty == GgmlType::F16 {
        for elem in bytes.as_chunks_mut::<2>().0 {
            elem[1] &= if subnormal_scales { 0x87 } else { 0x3B };
        }
    } else if subnormal_scales {
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            for &at in scales {
                // About 6e-5 or less: roughly half are subnormal f16 scales, some negative.
                block[at + 1] &= 0x87;
            }
        }
    } else {
        for block in bytes.chunks_exact_mut(ty.type_size()) {
            for &at in scales {
                block[at + 1] &= 0x3B;
            }
        }
    }
    Ok(bytes)
}

fn cpu_matmul_ref(
    ty: GgmlType,
    bytes: &[u8],
    rows: usize,
    cols: usize,
    xs: &[f32],
    n_tokens: usize,
) -> Vec<f32> {
    let row_bytes = bytes.len() / rows;
    let mut expected = vec![0.0f32; n_tokens * rows];
    let mut w_row = vec![0.0f32; cols];
    for r in 0..rows {
        dequant_row_ref(ty, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut w_row);
        for t in 0..n_tokens {
            let x_slice = &xs[t * cols..(t + 1) * cols];
            expected[t * rows + r] = w_row.iter().zip(x_slice).map(|(a, b)| a * b).sum();
        }
    }
    expected
}

fn check_case(
    client: &Client,
    backend: &str,
    ty: GgmlType,
    rows: usize,
    cols: usize,
    n_tokens: usize,
    subnormal: bool,
) -> Result<(), Box<dyn Error>> {
    let bytes = build_weights(ty, rows, cols, 0x1234_5678u32 ^ (ty as u32), subnormal)?;
    let xs: Vec<f32> = (0..n_tokens * cols)
        .map(|i| (i as f32 * 0.11).sin())
        .collect();
    let expected = cpu_matmul_ref(ty, &bytes, rows, cols, &xs, n_tokens);
    let size = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(size > 0.0, "{backend} {ty} {rows}x{cols} n={n_tokens}: zero ref");

    let w = CubeWeight::upload(client, ty, &bytes, rows, cols)?;
    let x_buf = GpuBuf::from_slice(client, &xs);
    let out_buf = GpuBuf::<f32>::empty(client, n_tokens * rows);
    w.matmul(client, &x_buf, &out_buf, n_tokens)?;
    let got = out_buf.read_all(client)?;

    let diff = max_abs_diff(&got, &expected);
    let tol = 1e-4f32.max(1e-4 * size);
    assert!(
        diff <= tol,
        "{backend} {ty} {rows}x{cols} n={n_tokens} subnormal={subnormal}: diff={diff} tol={tol} size={size}"
    );
    Ok(())
}

fn run_all_checks(client: &Client, backend: &str) -> Result<(), Box<dyn Error>> {
    // All 9 formats across decode (1), partial tile (3, 7), exact tile (4, 8), and multi-tile (13).
    for &ty in &ALL_FORMATS {
        for &n_tokens in &TOKEN_COUNTS {
            check_case(client, backend, ty, 5, 256, n_tokens, true)?;
        }
    }

    // Wide cols (> 64 * 32 = 2048) covering multiple loop iterations per thread.
    for &ty in &ALL_FORMATS {
        check_case(client, backend, ty, 3, 256 * 9, 1, true)?;
        check_case(client, backend, ty, 3, 256 * 9, 7, true)?;
    }

    // Rows exceeding ROWS_X (32768) to exercise CUBE_POS_Y spillover.
    for &ty in &[
        GgmlType::Q8_0,
        GgmlType::Q4_0,
        GgmlType::Q4K,
        GgmlType::Q6K,
        GgmlType::F16,
    ] {
        check_case(client, backend, ty, 33_000, 256, 1, true)?;
        check_case(client, backend, ty, 33_000, 256, 5, true)?;
    }

    Ok(())
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_quant_matmul_parity() -> Result<(), Box<dyn Error>> {
    let Ok((client, name)) = ferrite_cubecl::try_new_wgpu_client() else {
        eprintln!("skipped wgpu_quant_matmul_parity: no usable wgpu device");
        return Ok(());
    };
    eprintln!("running wgpu_quant_matmul_parity on {name}");
    run_all_checks(&client, "wgpu")
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_quant_matmul_parity() -> Result<(), Box<dyn Error>> {
    let Ok((client, name)) = ferrite_cubecl::try_new_cuda_client() else {
        eprintln!("skipped cuda_quant_matmul_parity: no usable CUDA device");
        return Ok(());
    };
    eprintln!("running cuda_quant_matmul_parity on {name}");
    run_all_checks(&client, "cuda")
}
