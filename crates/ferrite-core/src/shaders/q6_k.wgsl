const BLOCK_BYTES: u32 = 210u;

fn group_dot(block: u32, g: u32, x_base: u32) -> f32 {
    // Each half of a block has four groups, which share its nibbles and bit pairs.
    let half_idx = g / 4u;
    let group = g & 3u;
    let nibbles = block + half_idx * 64u + (group & 1u) * 32u;
    let pairs = block + 128u + half_idx * 32u;
    // One sub-scale for 16 values.
    var sums = vec2<f32>(0.0, 0.0);
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
        let low = (read_byte(nibbles + j) >> (4u * (group >> 1u))) & 0x0Fu;
        let high = (read_byte(pairs + j) >> (2u * group)) & 3u;
        let part = f32(i32(low | (high << 4u)) - 32) * x_vec[x_base + j];
        if (j < 16u) {
            sums.x = sums.x + part;
        } else {
            sums.y = sums.y + part;
        }
    }
    let sub_scales = vec2<f32>(read_i8(block + 192u + 2u * g), read_i8(block + 193u + 2u * g));
    return read_f16_le(block + 208u) * dot(sub_scales, sums);
}
