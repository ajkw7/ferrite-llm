//! Pure-Rust GPU compute kernels and device-resident forward pass for `ferrite-llm`,
//! powered by CubeCL (`wgpu` and `cuda` backends from a single kernel set).

pub mod buffer;
pub mod error;
pub mod kernels;
pub mod kv_pool;
pub mod model;

pub use buffer::GpuBuf;
pub use error::CubeError;
pub use kv_pool::CubeKvPool;
pub use model::{
    CubeExecutor, CubeForwardInput, CubeForwardProfile, CubeLayerWeights, CubeModelParams,
    CubeWeight,
};

/// Initialize a CubeCL `wgpu` client on the default GPU device.
/// Refuses software/CPU rasterizers (such as WARP or llvmpipe) and adapters
/// that lack compute shader support.
#[cfg(feature = "wgpu")]
pub fn try_new_wgpu_client() -> Result<(cubecl::client::Client, String), CubeError> {
    use cubecl::device::{Device, WgpuDevice};
    use cubecl::wgpu::wgpu;

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = block_on_future(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..wgpu::RequestAdapterOptions::default()
    }))
    .map_err(|err| CubeError::NoDevice(format!("no wgpu adapter found: {err}")))?;
    let info = adapter.get_info();
    let flags = adapter.get_downlevel_capabilities().flags;
    if !is_usable_wgpu_adapter(info.device_type, flags) {
        return Err(CubeError::NoDevice(format!(
            "refusing unusable/software wgpu adapter '{}' ({:?}, {:?})",
            info.name, info.device_type, info.backend
        )));
    }

    let client = std::panic::catch_unwind(|| Device::Wgpu(WgpuDevice::default()).client())
        .map_err(|_| CubeError::NoDevice("failed to initialize wgpu device".to_string()))?;
    let name = format!(
        "cubecl-wgpu ({}, {:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    Ok((client, name))
}

#[cfg(feature = "wgpu")]
fn is_usable_wgpu_adapter(
    device_type: cubecl::wgpu::wgpu::DeviceType,
    flags: cubecl::wgpu::wgpu::DownlevelFlags,
) -> bool {
    device_type != cubecl::wgpu::wgpu::DeviceType::Cpu
        && flags.contains(cubecl::wgpu::wgpu::DownlevelFlags::COMPUTE_SHADERS)
}

#[cfg(feature = "wgpu")]
fn block_on_future<F: std::future::Future>(fut: F) -> F::Output {
    use std::task::{Context, Poll, Waker};

    let mut cx = Context::from_waker(Waker::noop());
    let mut pinned = std::pin::pin!(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}

/// Initialize a CubeCL `cuda` client on CUDA device 0.
#[cfg(feature = "cuda")]
pub fn try_new_cuda_client() -> Result<(cubecl::client::Client, String), CubeError> {
    use cubecl::device::{CudaDevice, Device};

    let client = std::panic::catch_unwind(|| Device::Cuda(CudaDevice::new(0)).client())
        .map_err(|_| CubeError::NoDevice("failed to initialize CUDA device 0".to_string()))?;
    let name = format!("cubecl-cuda ({})", client.name());
    Ok((client, name))
}

#[cfg(all(test, any(feature = "wgpu", feature = "cuda")))]
mod tests {
    use super::*;
    use ferrite_gguf::{GgmlType, RopeLayout};
    use ferrite_kv::KvCacheConfig;
    use half::f16;

    fn available_clients(test_name: &str) -> Vec<(cubecl::client::Client, String)> {
        let mut clients = Vec::new();
        #[cfg(feature = "wgpu")]
        match try_new_wgpu_client() {
            Ok(pair) => clients.push(pair),
            Err(err) => eprintln!("skipping wgpu in {test_name}: {err}"),
        }
        #[cfg(feature = "cuda")]
        match try_new_cuda_client() {
            Ok(pair) => clients.push(pair),
            Err(err) => eprintln!("skipping cuda in {test_name}: {err}"),
        }
        clients
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn quantize_q8_0_local(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 34);
        for chunk in src.as_chunks::<32>().0 {
            let max_abs = chunk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let scale = max_abs / 127.0;
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
            for &v in chunk {
                out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
            }
        }
        out
    }

    fn quantize_q4_0_local(src: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((src.len() / 32) * 18);
        for chunk in src.as_chunks::<32>().0 {
            let mut max_abs = 0.0f32;
            let mut max_val = 0.0f32;
            for &v in chunk {
                if v.abs() > max_abs {
                    max_abs = v.abs();
                    max_val = v;
                }
            }
            let scale = max_val / -8.0;
            let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(scale).to_le_bytes());
            for i in 0..16 {
                let q0 = (chunk[i] * inv + 8.5).floor().clamp(0.0, 15.0) as u8;
                let q1 = (chunk[i + 16] * inv + 8.5).floor().clamp(0.0, 15.0) as u8;
                out.push(q0 | (q1 << 4));
            }
        }
        out
    }

    fn dequant_row_ref(ty: GgmlType, bytes: &[u8], out: &mut [f32]) {
        match ty {
            GgmlType::Q8_0 => {
                for (b, c) in bytes.as_chunks::<34>().0.iter().enumerate() {
                    let d = f16::from_le_bytes([c[0], c[1]]).to_f32();
                    for i in 0..32 {
                        out[b * 32 + i] = c[2 + i] as i8 as f32 * d;
                    }
                }
            }
            GgmlType::Q4_0 => {
                for (b, c) in bytes.as_chunks::<18>().0.iter().enumerate() {
                    let d = f16::from_le_bytes([c[0], c[1]]).to_f32();
                    for i in 0..16 {
                        let p = c[2 + i];
                        out[b * 32 + i] = ((p & 0x0F) as i32 - 8) as f32 * d;
                        out[b * 32 + i + 16] = ((p >> 4) as i32 - 8) as f32 * d;
                    }
                }
            }
            GgmlType::F16 => {
                for (i, c) in bytes.as_chunks::<2>().0.iter().enumerate() {
                    out[i] = f16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
            GgmlType::F32 => {
                for (i, c) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    out[i] = f32::from_le_bytes(*c);
                }
            }
            _ => {}
        }
    }

    fn check_elementwise_for_client(
        client: &cubecl::client::Client,
        name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // RMSNorm
        let (n_tok, h, eps) = (3usize, 128usize, 1e-5f32);
        let x: Vec<f32> = (0..n_tok * h).map(|i| ((i as f32) * 0.031).sin()).collect();
        let w: Vec<f32> = (0..h)
            .map(|i| 0.5 + ((i as f32) * 0.07).cos() * 0.25)
            .collect();
        let mut expected_norm = vec![0.0f32; n_tok * h];
        for t in 0..n_tok {
            let xs = &x[t * h..(t + 1) * h];
            let ss: f32 = xs.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / h as f32 + eps).sqrt();
            for i in 0..h {
                expected_norm[t * h + i] = xs[i] * inv * w[i];
            }
        }
        let x_buf = GpuBuf::from_slice(client, &x);
        let w_buf = GpuBuf::from_slice(client, &w);
        let out_buf = GpuBuf::<f32>::empty(client, n_tok * h);
        model::launch_rmsnorm(client, &x_buf, &w_buf, &out_buf, n_tok, h, eps)?;
        let got_norm = out_buf.read_all(client)?;
        assert!(max_abs_diff(&expected_norm, &got_norm) < 1e-4, "{name}");

        // SiLU * up
        let gate: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.05).sin() * 2.0).collect();
        let up: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.04).cos()).collect();
        let expected_silu: Vec<f32> = gate
            .iter()
            .zip(up.iter())
            .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let g_buf = GpuBuf::from_slice(client, &gate);
        let u_buf = GpuBuf::from_slice(client, &up);
        model::launch_silu_mul(client, &g_buf, &u_buf, gate.len())?;
        let got_silu = g_buf.read_all(client)?;
        assert!(max_abs_diff(&expected_silu, &got_silu) < 1e-4, "{name}");

        // RoPE (Interleaved + HalfSplit)
        let (n_heads, head_dim) = (4usize, 16usize);
        let freqs: Vec<f32> = (0..head_dim / 2)
            .map(|i| 1.0 / 10000.0f32.powf((2 * i) as f32 / head_dim as f32))
            .collect();
        let positions = [2u32, 7u32];
        for layout in [RopeLayout::Interleaved, RopeLayout::HalfSplit] {
            let half_split = layout == RopeLayout::HalfSplit;
            let base: Vec<f32> = (0..positions.len() * n_heads * head_dim)
                .map(|i| ((i as f32) * 0.09).sin())
                .collect();
            let mut expected = base.clone();
            let half = head_dim / 2;
            for (tok, &pos) in positions.iter().enumerate() {
                for hd in 0..n_heads {
                    let off = (tok * n_heads + hd) * head_dim;
                    for (i, &freq) in freqs.iter().enumerate() {
                        let (s, c) = (pos as f32 * freq).sin_cos();
                        let (a, b) = if half_split {
                            (off + i, off + i + half)
                        } else {
                            (off + 2 * i, off + 2 * i + 1)
                        };
                        let (x0, x1) = (expected[a], expected[b]);
                        expected[a] = x0 * c - x1 * s;
                        expected[b] = x0 * s + x1 * c;
                    }
                }
            }
            let v_buf = GpuBuf::from_slice(client, &base);
            let p_buf = GpuBuf::from_slice(client, &positions);
            let f_buf = GpuBuf::from_slice(client, &freqs);
            model::launch_rope(
                client,
                &v_buf,
                &p_buf,
                &f_buf,
                positions.len(),
                n_heads,
                head_dim,
                half_split,
            )?;
            let got = v_buf.read_all(client)?;
            assert!(
                max_abs_diff(&expected, &got) < 1e-4,
                "{name} layout={layout:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn cubecl_elementwise_parity() -> Result<(), Box<dyn std::error::Error>> {
        let clients = available_clients("cubecl_elementwise_parity");
        for (client, name) in &clients {
            check_elementwise_for_client(client, name)?;
        }
        Ok(())
    }

    fn check_matmul_for_client(
        client: &cubecl::client::Client,
        name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (rows, cols, n_tok) = (12usize, 128usize, 2usize);
        let w_f32: Vec<f32> = (0..rows * cols)
            .map(|i| ((i as f32) * 0.017).sin() * 0.5)
            .collect();
        let xs: Vec<f32> = (0..n_tok * cols)
            .map(|i| ((i as f32) * 0.023).cos())
            .collect();
        let x_buf = GpuBuf::from_slice(client, &xs);
        let out_buf = GpuBuf::<f32>::empty(client, n_tok * rows);

        let cases = [
            (GgmlType::Q8_0, quantize_q8_0_local(&w_f32)),
            (GgmlType::Q4_0, quantize_q4_0_local(&w_f32)),
            (GgmlType::F32, bytemuck::cast_slice(&w_f32).to_vec()),
            (
                GgmlType::F16,
                w_f32
                    .iter()
                    .flat_map(|&v| f16::from_f32(v).to_le_bytes())
                    .collect(),
            ),
        ];
        for (ty, encoded) in cases {
            let row_bytes = encoded.len() / rows;
            let mut expected = vec![0.0f32; n_tok * rows];
            let mut w_row = vec![0.0f32; cols];
            for r in 0..rows {
                dequant_row_ref(ty, &encoded[r * row_bytes..(r + 1) * row_bytes], &mut w_row);
                for t in 0..n_tok {
                    expected[t * rows + r] = w_row
                        .iter()
                        .zip(&xs[t * cols..(t + 1) * cols])
                        .map(|(a, b)| a * b)
                        .sum();
                }
            }
            let w = CubeWeight::upload(client, ty, &encoded, rows, cols)?;
            w.matmul(client, &x_buf, &out_buf, n_tok)?;
            let got = out_buf.read_all(client)?;
            let tol = if ty == GgmlType::F32 { 1e-4 } else { 1e-2 };
            let diff = max_abs_diff(&expected, &got);
            assert!(diff < tol, "{name} ty={ty} diff={diff} tol={tol}");
        }
        Ok(())
    }

    #[test]
    fn cubecl_matmul_parity() -> Result<(), Box<dyn std::error::Error>> {
        let clients = available_clients("cubecl_matmul_parity");
        for (client, name) in &clients {
            check_matmul_for_client(client, name)?;
        }
        Ok(())
    }

    fn check_paged_attention_for_client(
        client: &cubecl::client::Client,
        name: &str,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let cfg = KvCacheConfig {
            n_layers: 1,
            n_kv_heads: 2,
            head_dim: 8,
            block_size: 4,
            num_blocks: 4,
            dtype: ferrite_kv::KvDtype::F32,
            enable_prefix_cache: false,
        };
        let n_heads = 4usize;
        let seq_len = 6usize;
        let pool = CubeKvPool::new(client, &cfg)?;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let q_dim = n_heads * cfg.head_dim;

        let k_all: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect();
        let v_all: Vec<f32> = (0..seq_len * kv_dim)
            .map(|i| ((i as f32) * 0.17).cos())
            .collect();
        // Write into non-contiguous physical blocks: [2, 0]
        let blocks = [2u32, 0u32];
        let phys: Vec<u32> = (0..seq_len).map(|t| blocks[t / 4]).collect();
        let slots: Vec<u32> = (0..seq_len).map(|t| (t % 4) as u32).collect();
        pool.write_kv(
            client,
            0,
            seq_len,
            &GpuBuf::from_slice(client, &k_all),
            &GpuBuf::from_slice(client, &v_all),
            &GpuBuf::from_slice(client, &phys),
            &GpuBuf::from_slice(client, &slots),
        )?;

        let q: Vec<f32> = (0..q_dim).map(|i| ((i as f32) * 0.07).sin()).collect();
        let out_buf = GpuBuf::<f32>::empty(client, q_dim);
        pool.paged_gqa_attention(
            client,
            0,
            1,
            n_heads,
            &GpuBuf::from_slice(client, &q),
            &GpuBuf::from_slice(client, &blocks),
            &GpuBuf::from_slice(client, &[0u32]),
            &GpuBuf::from_slice(client, &[(seq_len - 1) as u32]),
            &out_buf,
        )?;
        let got = out_buf.read_all(client)?;

        // CPU reference
        let group = n_heads / cfg.n_kv_heads;
        let scale = 1.0 / (cfg.head_dim as f32).sqrt();
        let mut expected = vec![0.0f32; q_dim];
        for h in 0..n_heads {
            let kvh = h / group;
            let qh = &q[h * cfg.head_dim..(h + 1) * cfg.head_dim];
            let mut scores = vec![0.0f32; seq_len];
            let mut m = f32::NEG_INFINITY;
            for (t, score_slot) in scores.iter_mut().enumerate().take(seq_len) {
                let kbase = (t * cfg.n_kv_heads + kvh) * cfg.head_dim;
                let s: f32 = qh
                    .iter()
                    .zip(&k_all[kbase..kbase + cfg.head_dim])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * scale;
                *score_slot = s;
                m = m.max(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - m).exp()).collect();
            let sum_e: f32 = exps.iter().sum();
            for (t, &e) in exps.iter().enumerate().take(seq_len) {
                let w = e / sum_e;
                let vbase = (t * cfg.n_kv_heads + kvh) * cfg.head_dim;
                for d in 0..cfg.head_dim {
                    expected[h * cfg.head_dim + d] += w * v_all[vbase + d];
                }
            }
        }
        assert!(max_abs_diff(&expected, &got) < 1e-4, "{name}");
        Ok(())
    }

    #[test]
    fn cubecl_paged_attention_parity() -> Result<(), Box<dyn std::error::Error>> {
        let clients = available_clients("cubecl_paged_attention_parity");
        for (client, name) in &clients {
            check_paged_attention_for_client(client, name)?;
        }
        Ok(())
    }

    #[cfg(feature = "wgpu")]
    #[test]
    fn software_adapters_are_not_gpus() {
        use cubecl::wgpu::wgpu;

        let all = wgpu::DownlevelFlags::all();
        assert!(is_usable_wgpu_adapter(wgpu::DeviceType::DiscreteGpu, all));
        assert!(is_usable_wgpu_adapter(wgpu::DeviceType::IntegratedGpu, all));
        assert!(!is_usable_wgpu_adapter(wgpu::DeviceType::Cpu, all));
        assert!(!is_usable_wgpu_adapter(
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DownlevelFlags::empty()
        ));
    }
}
