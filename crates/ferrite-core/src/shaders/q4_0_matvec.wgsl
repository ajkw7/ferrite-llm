struct Params {
    rows: u32,
    cols: u32,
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

fn read_f16_le(byte_idx: u32) -> f32 {
    let lo = read_byte(byte_idx);
    let hi = read_byte(byte_idx + 1u);
    let bits = lo | (hi << 8u);
    return unpack2x16float(bits).x;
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
    let row_byte_base = row * params.blocks_per_row * 18u;
    var acc: f32 = 0.0;

    var b = tid;
    loop {
        if (b >= params.blocks_per_row) {
            break;
        }
        let block_off = row_byte_base + b * 18u;
        let scale = read_f16_le(block_off);
        let x_base = vec_base + b * 32u;
        var bsum: f32 = 0.0;
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            let packed = read_byte(block_off + 2u + i);
            let lo = f32(i32(packed & 0x0Fu) - 8);
            let hi = f32(i32(packed >> 4u) - 8);
            bsum = bsum + lo * x_vec[x_base + i] + hi * x_vec[x_base + i + 16u];
        }
        acc = acc + bsum * scale;
        b = b + 64u;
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
