const BLOCK_BYTES: u32 = 176u;

fn group_dot(block: u32, g: u32, x_base: u32) -> f32 {
    let scale = group_scale(block, g);
    let packed = block + 48u + (g / 2u) * 32u;
    var products: f32 = 0.0;
    var x_sum: f32 = 0.0;
    for (var j: u32 = 0u; j < 32u; j = j + 1u) {
        let low = (read_byte(packed + j) >> (4u * (g & 1u))) & 0x0Fu;
        let high = (read_byte(block + 16u + j) >> g) & 1u;
        let x = x_vec[x_base + j];
        products = products + f32(low | (high << 4u)) * x;
        x_sum = x_sum + x;
    }
    return scale.x * products - scale.y * x_sum;
}
