// Matrix-vector product for K-quants. The file of the type comes after this one and has
// `BLOCK_BYTES` and `group_dot`. The block layouts are described in `quant.rs`.

struct Params {
    rows: u32,
    cols: u32,
    // Blocks of 32 values, as for the other types; a K-quant block has eight of these groups.
    blocks_per_row: u32,
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_vec: array<f32>;

// Rows go along x and then y, which can count to 65535 each; vectors go along z.
const ROWS_X: u32 = 32768u;

var<workgroup> wg_sum: array<f32, 64>;

fn read_byte(byte_idx: u32) -> u32 {
    let word = weights_u32[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn read_i8(byte_idx: u32) -> f32 {
    return f32(i32(read_byte(byte_idx) << 24u) >> 24u);
}

// Not `unpack2x16float`, which may turn subnormal numbers into zero: block scales are often that
// small.
fn read_f16_le(byte_idx: u32) -> f32 {
    let bits = read_byte(byte_idx) | (read_byte(byte_idx + 1u) << 8u);
    let exponent = (bits >> 10u) & 0x1Fu;
    let mantissa = f32(bits & 0x3FFu);
    let sign = select(1.0, -1.0, (bits & 0x8000u) != 0u);
    if (exponent == 0u) {
        return sign * mantissa * 0.000000059604644775390625;
    }
    return sign * (1.0 + mantissa / 1024.0) * exp2_int(i32(exponent) - 15);
}

fn exp2_int(e: i32) -> f32 {
    return bitcast<f32>(u32(e + 127) << 23u);
}

// Scale and offset of a group in a `Q4_K` or `Q5_K` block.
fn group_scale(block: u32, g: u32) -> vec2<f32> {
    let j = g & 3u;
    let s = read_byte(block + 4u + j);
    let m = read_byte(block + 8u + j);
    var a = s & 0x3Fu;
    var b = m & 0x3Fu;
    if (g >= 4u) {
        let low = read_byte(block + 12u + j);
        a = (low & 0x0Fu) | ((s >> 6u) << 4u);
        b = (low >> 4u) | ((m >> 6u) << 4u);
    }
    return vec2<f32>(read_f16_le(block) * f32(a), read_f16_le(block + 2u) * f32(b));
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wid.y * ROWS_X + wid.x;
    if (row >= params.rows) {
        return;
    }
    let tid = lid.x;
    let vec_base = wid.z * params.cols;
    let row_byte_base = row * (params.blocks_per_row / 8u) * BLOCK_BYTES;
    var acc: f32 = 0.0;

    var i = tid;
    loop {
        if (i >= params.blocks_per_row) {
            break;
        }
        acc = acc + group_dot(row_byte_base + (i / 8u) * BLOCK_BYTES, i % 8u, vec_base + i * 32u);
        i = i + 64u;
    }

    wg_sum[tid] = acc;
    workgroupBarrier();

    var stride: u32 = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            wg_sum[tid] = wg_sum[tid] + wg_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (tid == 0u) {
        out_vec[wid.z * params.rows + row] = wg_sum[0];
    }
}
