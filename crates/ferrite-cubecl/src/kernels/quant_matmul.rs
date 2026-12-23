#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

use cubecl::prelude::*;

const ROWS_X: u32 = crate::kernels::ROWS_X;

#[cube]
fn read_byte(weights: &[u32], byte_idx: u32) -> u32 {
    let word = weights[(byte_idx >> 2u32) as usize];
    let shift = (byte_idx & 3u32) * 8u32;
    (word >> shift) & 0xFFu32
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
