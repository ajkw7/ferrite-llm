#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use cubecl::prelude::*;

const ROWS_X: u32 = crate::kernels::ROWS_X;

/// Number of tokens processed per cube in batched tiled matmul kernels.
pub const TILE_T: u32 = 4;

#[cube]
fn read_byte(weights: &[u32], byte_idx: u32) -> u32 {
    let word = weights[(byte_idx >> 2u32) as usize];
    let shift = (byte_idx & 3u32) * 8u32;
    (word >> shift) & 0xFFu32
}

#[cube]
fn read_u32_le(weights: &[u32], byte_idx: u32) -> u32 {
    read_byte(weights, byte_idx)
        | (read_byte(weights, byte_idx + 1u32) << 8u32)
        | (read_byte(weights, byte_idx + 2u32) << 16u32)
        | (read_byte(weights, byte_idx + 3u32) << 24u32)
}

#[cube]
fn read_i8_f32(weights: &[u32], byte_idx: u32) -> f32 {
    let b = read_byte(weights, byte_idx);
    let s = ((b << 24u32) as i32) >> 24i32;
    f32::cast_from(s)
}

#[cube]
fn exp2_int(e: i32) -> f32 {
    let bits = ((e + 127i32) as u32) << 23u32;
    f32::from_bits(bits)
}

/// Subnormal-safe IEEE 754 binary16 little-endian decode.
/// Matches `crates/ferrite-core/src/shaders/k_quant_matvec.wgsl` so tiny block scales
/// are never flushed to zero.
#[cube]
fn read_f16_le(weights: &[u32], byte_idx: u32) -> f32 {
    let lo = read_byte(weights, byte_idx);
    let hi = read_byte(weights, byte_idx + 1u32);
    let bits = lo | (hi << 8u32);
    let exponent = (bits >> 10u32) & 0x1Fu32;
    let mantissa = f32::cast_from(bits & 0x3FFu32);
    let sign = if (bits & 0x8000u32) != 0u32 {
        -1.0f32
    } else {
        1.0f32
    };
    if exponent == 0u32 {
        sign * mantissa * 0.000000059604645f32
    } else {
        let e = i32::cast_from(exponent) - 15i32;
        sign * (1.0f32 + mantissa / 1024.0f32) * exp2_int(e)
    }
}

#[cube]
fn read_f32_le(weights: &[u32], elem_idx: u32) -> f32 {
    f32::from_bits(weights[elem_idx as usize])
}

#[cube]
fn group_scale_val(weights: &[u32], block: u32, g: u32) -> f32 {
    let j = g & 3u32;
    let s = read_byte(weights, block + 4u32 + j);
    let a = if g >= 4u32 {
        let low = read_byte(weights, block + 12u32 + j);
        (low & 0x0Fu32) | ((s >> 6u32) << 4u32)
    } else {
        s & 0x3Fu32
    };
    read_f16_le(weights, block) * f32::cast_from(a)
}

#[cube]
fn group_min_val(weights: &[u32], block: u32, g: u32) -> f32 {
    let j = g & 3u32;
    let m = read_byte(weights, block + 8u32 + j);
    let b = if g >= 4u32 {
        let low = read_byte(weights, block + 12u32 + j);
        (low >> 4u32) | ((m >> 6u32) << 4u32)
    } else {
        m & 0x3Fu32
    };
    read_f16_le(weights, block + 2u32) * f32::cast_from(b)
}

#[cube]
fn reduce_sum_64(tid: u32, acc: f32) -> f32 {
    let mut smem = Shared::<[f32]>::new_slice(64usize);
    smem[tid as usize] = acc;
    sync_cube();
    let mut stride = 32u32;
    while stride > 0u32 {
        if tid < stride {
            smem[tid as usize] += smem[(tid + stride) as usize];
        }
        sync_cube();
        stride >>= 1u32;
    }
    smem[0]
}

#[cube]
fn reduce_and_store_4(
    tid: u32,
    row: u32,
    rows: u32,
    t_base: u32,
    n_tokens: u32,
    a0: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    out: &mut [f32],
) {
    let mut smem = Shared::<[f32]>::new_slice(256usize);
    let t = tid as usize;
    smem[t] = a0;
    smem[t + 64usize] = a1;
    smem[t + 128usize] = a2;
    smem[t + 192usize] = a3;
    sync_cube();
    let mut stride = 32u32;
    while stride > 0u32 {
        if tid < stride {
            let s = stride as usize;
            smem[t] += smem[t + s];
            smem[t + 64usize] += smem[t + 64usize + s];
            smem[t + 128usize] += smem[t + 128usize + s];
            smem[t + 192usize] += smem[t + 192usize + s];
        }
        sync_cube();
        stride >>= 1u32;
    }
    if tid == 0u32 {
        out[(t_base * rows + row) as usize] = smem[0];
        if t_base + 1u32 < n_tokens {
            out[((t_base + 1u32) * rows + row) as usize] = smem[64usize];
        }
        if t_base + 2u32 < n_tokens {
            out[((t_base + 2u32) * rows + row) as usize] = smem[128usize];
        }
        if t_base + 3u32 < n_tokens {
            out[((t_base + 3u32) * rows + row) as usize] = smem[192usize];
        }
    }
}

#[cube]
fn clamped_token_offset(t_base: u32, offset: u32, n_tokens: u32, cols: u32) -> u32 {
    let tok = if t_base + offset < n_tokens {
        t_base + offset
    } else {
        t_base
    };
    tok * cols
}

#[cube(launch)]
pub fn matmul_q8_0_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * blocks_per_row * 34u32;
    let mut acc = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 34u32;
        let scale = read_f16_le(weights, block_off);
        let x_base = vec_base + b * 32u32;
        let mut bsum = 0.0f32;
        for i in 0..32u32 {
            bsum += read_i8_f32(weights, block_off + 2u32 + i) * xs[(x_base + i) as usize];
        }
        acc += bsum * scale;
        b += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q4_0_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * blocks_per_row * 18u32;
    let mut acc = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 18u32;
        let scale = read_f16_le(weights, block_off);
        let x_base = vec_base + b * 32u32;
        let mut bsum = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 2u32 + i);
            let lo = f32::cast_from(i32::cast_from(packed & 0x0Fu32) - 8i32);
            let hi = f32::cast_from(i32::cast_from(packed >> 4u32) - 8i32);
            bsum += lo * xs[(x_base + i) as usize] + hi * xs[(x_base + i + 16u32) as usize];
        }
        acc += bsum * scale;
        b += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q4_k_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * (groups_per_row / 8u32) * 144u32;
    let mut acc = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 144u32;
        let g = i & 7u32;
        let x_base = vec_base + i * 32u32;
        let scale = group_scale_val(weights, block, g);
        let min_v = group_min_val(weights, block, g);
        let packed = block + 16u32 + (g / 2u32) * 32u32;
        let shift = 4u32 * (g & 1u32);
        let mut products = 0.0f32;
        let mut x_sum = 0.0f32;
        for j in 0..32u32 {
            let q = (read_byte(weights, packed + j) >> shift) & 0x0Fu32;
            let x = xs[(x_base + j) as usize];
            products += f32::cast_from(q) * x;
            x_sum += x;
        }
        acc += scale * products - min_v * x_sum;
        i += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q5_k_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * (groups_per_row / 8u32) * 176u32;
    let mut acc = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 176u32;
        let g = i & 7u32;
        let x_base = vec_base + i * 32u32;
        let scale = group_scale_val(weights, block, g);
        let min_v = group_min_val(weights, block, g);
        let packed = block + 48u32 + (g / 2u32) * 32u32;
        let shift = 4u32 * (g & 1u32);
        let mut products = 0.0f32;
        let mut x_sum = 0.0f32;
        for j in 0..32u32 {
            let low = (read_byte(weights, packed + j) >> shift) & 0x0Fu32;
            let high = (read_byte(weights, block + 16u32 + j) >> g) & 1u32;
            let x = xs[(x_base + j) as usize];
            products += f32::cast_from(low | (high << 4u32)) * x;
            x_sum += x;
        }
        acc += scale * products - min_v * x_sum;
        i += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q6_k_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * (groups_per_row / 8u32) * 210u32;
    let mut acc = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 210u32;
        let g = i & 7u32;
        let x_base = vec_base + i * 32u32;
        let half_idx = g / 4u32;
        let group = g & 3u32;
        let nibbles = block + half_idx * 64u32 + (group & 1u32) * 32u32;
        let pairs = block + 128u32 + half_idx * 32u32;
        let low_shift = 4u32 * (group >> 1u32);
        let high_shift = 2u32 * group;
        let mut sum0 = 0.0f32;
        let mut sum1 = 0.0f32;
        for j in 0..32u32 {
            let low = (read_byte(weights, nibbles + j) >> low_shift) & 0x0Fu32;
            let high = (read_byte(weights, pairs + j) >> high_shift) & 3u32;
            let part = f32::cast_from(i32::cast_from(low | (high << 4u32)) - 32i32)
                * xs[(x_base + j) as usize];
            if j < 16u32 {
                sum0 += part;
            } else {
                sum1 += part;
            }
        }
        let s0 = read_i8_f32(weights, block + 192u32 + 2u32 * g);
        let s1 = read_i8_f32(weights, block + 193u32 + 2u32 * g);
        acc += read_f16_le(weights, block + 208u32) * (s0 * sum0 + s1 * sum1);
        i += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_f32_kernel(weights: &[u32], xs: &[f32], out: &mut [f32], rows: u32, cols: u32) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_base = row * cols;
    let mut acc = 0.0f32;

    let mut c = tid;
    while c < cols {
        acc += read_f32_le(weights, row_base + c) * xs[(vec_base + c) as usize];
        c += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_f16_kernel(weights: &[u32], xs: &[f32], out: &mut [f32], rows: u32, cols: u32) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * cols * 2u32;
    let mut acc = 0.0f32;

    let mut c = tid;
    while c < cols {
        acc += read_f16_le(weights, row_byte_base + c * 2u32) * xs[(vec_base + c) as usize];
        c += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q8_0_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * blocks_per_row * 34u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 34u32;
        let scale = read_f16_le(weights, block_off);
        let x_off = b * 32u32;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..32u32 {
            let w = read_i8_f32(weights, block_off + 2u32 + i);
            s0 += w * xs[(v0 + x_off + i) as usize];
            s1 += w * xs[(v1 + x_off + i) as usize];
            s2 += w * xs[(v2 + x_off + i) as usize];
            s3 += w * xs[(v3 + x_off + i) as usize];
        }
        a0 += s0 * scale;
        a1 += s1 * scale;
        a2 += s2 * scale;
        a3 += s3 * scale;
        b += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q4_0_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * blocks_per_row * 18u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 18u32;
        let scale = read_f16_le(weights, block_off);
        let x_off = b * 32u32;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 2u32 + i);
            let lo = f32::cast_from(i32::cast_from(packed & 0x0Fu32) - 8i32);
            let hi = f32::cast_from(i32::cast_from(packed >> 4u32) - 8i32);
            let o0 = x_off + i;
            let o1 = x_off + i + 16u32;
            s0 += lo * xs[(v0 + o0) as usize] + hi * xs[(v0 + o1) as usize];
            s1 += lo * xs[(v1 + o0) as usize] + hi * xs[(v1 + o1) as usize];
            s2 += lo * xs[(v2 + o0) as usize] + hi * xs[(v2 + o1) as usize];
            s3 += lo * xs[(v3 + o0) as usize] + hi * xs[(v3 + o1) as usize];
        }
        a0 += s0 * scale;
        a1 += s1 * scale;
        a2 += s2 * scale;
        a3 += s3 * scale;
        b += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q4_k_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * (groups_per_row / 8u32) * 144u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 144u32;
        let g = i & 7u32;
        let x_off = i * 32u32;
        let scale = group_scale_val(weights, block, g);
        let min_v = group_min_val(weights, block, g);
        let packed = block + 16u32 + (g / 2u32) * 32u32;
        let shift = 4u32 * (g & 1u32);
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        let mut p3 = 0.0f32;
        let mut x0s = 0.0f32;
        let mut x1s = 0.0f32;
        let mut x2s = 0.0f32;
        let mut x3s = 0.0f32;
        for j in 0..32u32 {
            let q = f32::cast_from((read_byte(weights, packed + j) >> shift) & 0x0Fu32);
            let oj = x_off + j;
            let x0 = xs[(v0 + oj) as usize];
            let x1 = xs[(v1 + oj) as usize];
            let x2 = xs[(v2 + oj) as usize];
            let x3 = xs[(v3 + oj) as usize];
            p0 += q * x0;
            p1 += q * x1;
            p2 += q * x2;
            p3 += q * x3;
            x0s += x0;
            x1s += x1;
            x2s += x2;
            x3s += x3;
        }
        a0 += scale * p0 - min_v * x0s;
        a1 += scale * p1 - min_v * x1s;
        a2 += scale * p2 - min_v * x2s;
        a3 += scale * p3 - min_v * x3s;
        i += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q5_k_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * (groups_per_row / 8u32) * 176u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 176u32;
        let g = i & 7u32;
        let x_off = i * 32u32;
        let scale = group_scale_val(weights, block, g);
        let min_v = group_min_val(weights, block, g);
        let packed = block + 48u32 + (g / 2u32) * 32u32;
        let shift = 4u32 * (g & 1u32);
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        let mut p2 = 0.0f32;
        let mut p3 = 0.0f32;
        let mut x0s = 0.0f32;
        let mut x1s = 0.0f32;
        let mut x2s = 0.0f32;
        let mut x3s = 0.0f32;
        for j in 0..32u32 {
            let low = (read_byte(weights, packed + j) >> shift) & 0x0Fu32;
            let high = (read_byte(weights, block + 16u32 + j) >> g) & 1u32;
            let q = f32::cast_from(low | (high << 4u32));
            let oj = x_off + j;
            let x0 = xs[(v0 + oj) as usize];
            let x1 = xs[(v1 + oj) as usize];
            let x2 = xs[(v2 + oj) as usize];
            let x3 = xs[(v3 + oj) as usize];
            p0 += q * x0;
            p1 += q * x1;
            p2 += q * x2;
            p3 += q * x3;
            x0s += x0;
            x1s += x1;
            x2s += x2;
            x3s += x3;
        }
        a0 += scale * p0 - min_v * x0s;
        a1 += scale * p1 - min_v * x1s;
        a2 += scale * p2 - min_v * x2s;
        a3 += scale * p3 - min_v * x3s;
        i += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q6_k_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    groups_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * (groups_per_row / 8u32) * 210u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut i = tid;
    while i < groups_per_row {
        let block = row_byte_base + (i / 8u32) * 210u32;
        let g = i & 7u32;
        let x_off = i * 32u32;
        let half_idx = g / 4u32;
        let group = g & 3u32;
        let nibbles = block + half_idx * 64u32 + (group & 1u32) * 32u32;
        let pairs = block + 128u32 + half_idx * 32u32;
        let low_shift = 4u32 * (group >> 1u32);
        let high_shift = 2u32 * group;
        let mut s0_lo = 0.0f32;
        let mut s1_lo = 0.0f32;
        let mut s2_lo = 0.0f32;
        let mut s3_lo = 0.0f32;
        let mut s0_hi = 0.0f32;
        let mut s1_hi = 0.0f32;
        let mut s2_hi = 0.0f32;
        let mut s3_hi = 0.0f32;
        for j in 0..16u32 {
            let low = (read_byte(weights, nibbles + j) >> low_shift) & 0x0Fu32;
            let high = (read_byte(weights, pairs + j) >> high_shift) & 3u32;
            let q = f32::cast_from(i32::cast_from(low | (high << 4u32)) - 32i32);
            let oj = x_off + j;
            s0_lo += q * xs[(v0 + oj) as usize];
            s1_lo += q * xs[(v1 + oj) as usize];
            s2_lo += q * xs[(v2 + oj) as usize];
            s3_lo += q * xs[(v3 + oj) as usize];
        }
        for j in 16..32u32 {
            let low = (read_byte(weights, nibbles + j) >> low_shift) & 0x0Fu32;
            let high = (read_byte(weights, pairs + j) >> high_shift) & 3u32;
            let q = f32::cast_from(i32::cast_from(low | (high << 4u32)) - 32i32);
            let oj = x_off + j;
            s0_hi += q * xs[(v0 + oj) as usize];
            s1_hi += q * xs[(v1 + oj) as usize];
            s2_hi += q * xs[(v2 + oj) as usize];
            s3_hi += q * xs[(v3 + oj) as usize];
        }
        let d = read_f16_le(weights, block + 208u32);
        let sc0 = read_i8_f32(weights, block + 192u32 + 2u32 * g);
        let sc1 = read_i8_f32(weights, block + 193u32 + 2u32 * g);
        a0 += d * (sc0 * s0_lo + sc1 * s0_hi);
        a1 += d * (sc0 * s1_lo + sc1 * s1_hi);
        a2 += d * (sc0 * s2_lo + sc1 * s2_hi);
        a3 += d * (sc0 * s3_lo + sc1 * s3_hi);
        i += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_f32_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_base = row * cols;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut c = tid;
    while c < cols {
        let w = read_f32_le(weights, row_base + c);
        a0 += w * xs[(v0 + c) as usize];
        a1 += w * xs[(v1 + c) as usize];
        a2 += w * xs[(v2 + c) as usize];
        a3 += w * xs[(v3 + c) as usize];
        c += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_f16_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * cols * 2u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut c = tid;
    while c < cols {
        let w = read_f16_le(weights, row_byte_base + c * 2u32);
        a0 += w * xs[(v0 + c) as usize];
        a1 += w * xs[(v1 + c) as usize];
        a2 += w * xs[(v2 + c) as usize];
        a3 += w * xs[(v3 + c) as usize];
        c += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q5_0_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * blocks_per_row * 22u32;
    let mut acc = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 22u32;
        let scale = read_f16_le(weights, block_off);
        let qh = read_u32_le(weights, block_off + 2u32);
        let x_base = vec_base + b * 32u32;
        let mut bsum = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 6u32 + i);
            let q0 = (packed & 0x0Fu32) | (((qh >> i) & 1u32) << 4u32);
            let q1 = (packed >> 4u32) | (((qh >> (i + 16u32)) & 1u32) << 4u32);
            let lo = f32::cast_from(i32::cast_from(q0) - 16i32);
            let hi = f32::cast_from(i32::cast_from(q1) - 16i32);
            bsum += lo * xs[(x_base + i) as usize] + hi * xs[(x_base + i + 16u32) as usize];
        }
        acc += bsum * scale;
        b += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q5_0_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * blocks_per_row * 22u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 22u32;
        let scale = read_f16_le(weights, block_off);
        let qh = read_u32_le(weights, block_off + 2u32);
        let x_off = b * 32u32;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 6u32 + i);
            let q0 = (packed & 0x0Fu32) | (((qh >> i) & 1u32) << 4u32);
            let q1 = (packed >> 4u32) | (((qh >> (i + 16u32)) & 1u32) << 4u32);
            let lo = f32::cast_from(i32::cast_from(q0) - 16i32);
            let hi = f32::cast_from(i32::cast_from(q1) - 16i32);
            let o0 = x_off + i;
            let o1 = x_off + i + 16u32;
            s0 += lo * xs[(v0 + o0) as usize] + hi * xs[(v0 + o1) as usize];
            s1 += lo * xs[(v1 + o0) as usize] + hi * xs[(v1 + o1) as usize];
            s2 += lo * xs[(v2 + o0) as usize] + hi * xs[(v2 + o1) as usize];
            s3 += lo * xs[(v3 + o0) as usize] + hi * xs[(v3 + o1) as usize];
        }
        a0 += s0 * scale;
        a1 += s1 * scale;
        a2 += s2 * scale;
        a3 += s3 * scale;
        b += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}

#[cube(launch)]
pub fn matmul_q5_1_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let vec_base = CUBE_POS_Z * cols;
    let row_byte_base = row * blocks_per_row * 24u32;
    let mut acc = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 24u32;
        let scale = read_f16_le(weights, block_off);
        let min_v = read_f16_le(weights, block_off + 2u32);
        let qh = read_u32_le(weights, block_off + 4u32);
        let x_base = vec_base + b * 32u32;
        let mut bsum = 0.0f32;
        let mut xsum = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 8u32 + i);
            let q0 = (packed & 0x0Fu32) | (((qh >> i) & 1u32) << 4u32);
            let q1 = (packed >> 4u32) | (((qh >> (i + 16u32)) & 1u32) << 4u32);
            let x0 = xs[(x_base + i) as usize];
            let x1 = xs[(x_base + i + 16u32) as usize];
            bsum += f32::cast_from(q0) * x0 + f32::cast_from(q1) * x1;
            xsum += x0 + x1;
        }
        acc += bsum * scale + xsum * min_v;
        b += 64u32;
    }

    let total = reduce_sum_64(tid, acc);
    if tid == 0u32 {
        out[(CUBE_POS_Z * rows + row) as usize] = total;
    }
}

#[cube(launch)]
pub fn matmul_q5_1_tiled_kernel(
    weights: &[u32],
    xs: &[f32],
    out: &mut [f32],
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    n_tokens: u32,
) {
    let row = CUBE_POS_Y * ROWS_X + CUBE_POS_X;
    if row >= rows {
        terminate!();
    }
    let tid = UNIT_POS_X;
    let t_base = CUBE_POS_Z * TILE_T;
    let v0 = clamped_token_offset(t_base, 0u32, n_tokens, cols);
    let v1 = clamped_token_offset(t_base, 1u32, n_tokens, cols);
    let v2 = clamped_token_offset(t_base, 2u32, n_tokens, cols);
    let v3 = clamped_token_offset(t_base, 3u32, n_tokens, cols);
    let row_byte_base = row * blocks_per_row * 24u32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;

    let mut b = tid;
    while b < blocks_per_row {
        let block_off = row_byte_base + b * 24u32;
        let scale = read_f16_le(weights, block_off);
        let min_v = read_f16_le(weights, block_off + 2u32);
        let qh = read_u32_le(weights, block_off + 4u32);
        let x_off = b * 32u32;
        let mut s0 = 0.0f32;
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        let mut s3 = 0.0f32;
        let mut xsum0 = 0.0f32;
        let mut xsum1 = 0.0f32;
        let mut xsum2 = 0.0f32;
        let mut xsum3 = 0.0f32;
        for i in 0..16u32 {
            let packed = read_byte(weights, block_off + 8u32 + i);
            let q0 = f32::cast_from((packed & 0x0Fu32) | (((qh >> i) & 1u32) << 4u32));
            let q1 = f32::cast_from((packed >> 4u32) | (((qh >> (i + 16u32)) & 1u32) << 4u32));
            let o0 = x_off + i;
            let o1 = x_off + i + 16u32;
            let e00 = xs[(v0 + o0) as usize];
            let e01 = xs[(v0 + o1) as usize];
            let e10 = xs[(v1 + o0) as usize];
            let e11 = xs[(v1 + o1) as usize];
            let e20 = xs[(v2 + o0) as usize];
            let e21 = xs[(v2 + o1) as usize];
            let e30 = xs[(v3 + o0) as usize];
            let e31 = xs[(v3 + o1) as usize];
            s0 += q0 * e00 + q1 * e01;
            s1 += q0 * e10 + q1 * e11;
            s2 += q0 * e20 + q1 * e21;
            s3 += q0 * e30 + q1 * e31;
            xsum0 += e00 + e01;
            xsum1 += e10 + e11;
            xsum2 += e20 + e21;
            xsum3 += e30 + e31;
        }
        a0 += s0 * scale + xsum0 * min_v;
        a1 += s1 * scale + xsum1 * min_v;
        a2 += s2 * scale + xsum2 * min_v;
        a3 += s3 * scale + xsum3 * min_v;
        b += 64u32;
    }

    reduce_and_store_4(tid, row, rows, t_base, n_tokens, a0, a1, a2, a3, out);
}
