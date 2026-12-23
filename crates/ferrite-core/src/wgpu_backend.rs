use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use ferrite_gguf::GgmlType;
use wgpu::util::DeviceExt;

use crate::model::CoreError;

const K_QUANT_SHADER: &str = include_str!("shaders/k_quant_matvec.wgsl");

/// The types with a kernel and the parts of its source.
const SHADERS: &[(GgmlType, &[&str])] = &[
    (GgmlType::Q8_0, &[include_str!("shaders/q8_0_matvec.wgsl")]),
    (GgmlType::Q4_0, &[include_str!("shaders/q4_0_matvec.wgsl")]),
    (
        GgmlType::Q4K,
        &[K_QUANT_SHADER, include_str!("shaders/q4_k.wgsl")],
    ),
    (
        GgmlType::Q5K,
        &[K_QUANT_SHADER, include_str!("shaders/q5_k.wgsl")],
    ),
    (
        GgmlType::Q6K,
        &[K_QUANT_SHADER, include_str!("shaders/q6_k.wgsl")],
    ),
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
}

/// Workgroups per row of the dispatch grid; must match `ROWS_X` in the shaders. WebGPU allows at
/// most 65535 per dimension, fewer than a vocabulary has rows.
const ROWS_X: u32 = 32768;

/// Cross-platform GPU compute executor powered by `wgpu` WGSL shaders
/// for `Q8_0`, `Q4_0`, `Q4_K`, `Q5_K` and `Q6_K` quantized matrix-vector multiplication.
pub struct WgpuExecutor {
    adapter: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    pipelines: Vec<(GgmlType, wgpu::ComputePipeline)>,
}

/// A weight matrix in GPU memory.
pub struct GpuTensor {
    buffer: wgpu::Buffer,
    ggml_type: GgmlType,
    rows: usize,
    cols: usize,
}

impl WgpuExecutor {
    /// Attempt to initialize a `wgpu` device. Returns `None` gracefully if there is no GPU that can
    /// run compute shaders. A software adapter does not count: it computes on the CPU, more slowly
    /// than the CPU kernels.
    pub fn try_new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;
        let info = adapter.get_info();
        if !is_usable(info.device_type, adapter.get_downlevel_capabilities().flags) {
            return None;
        }

        let (device, queue) = pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ferrite-wgpu-device"),
            // The default limits allow buffers of 128 MB only.
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .ok()?;

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ferrite-matvec-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ferrite-matvec-layout"),
            bind_group_layouts: &[&bgl],
            push_constant_ranges: &[],
        });

        let pipelines = SHADERS
            .iter()
            .map(|(ggml_type, sources)| {
                let label = format!("{ggml_type}_matvec");
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(&label),
                    source: wgpu::ShaderSource::Wgsl(sources.concat().into()),
                });
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(&label),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                (*ggml_type, pipeline)
            })
            .collect();

        Some(Self {
            adapter: format!("{} ({:?}, {:?})", info.name, info.device_type, info.backend),
            device,
            queue,
            bgl,
            pipelines,
        })
    }

    /// Name, kind and driver interface of the device in use.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    pub fn matvec_q8_0(
        &self,
        weights: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        self.matvec(GgmlType::Q8_0, weights, rows, cols, x)
    }

    pub fn matvec_q4_0(
        &self,
        weights: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        self.matvec(GgmlType::Q4_0, weights, rows, cols, x)
    }

    fn matvec(
        &self,
        ggml_type: GgmlType,
        weights: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        let tensor = self.upload(ggml_type, weights, rows, cols)?;
        self.matmul(&[&tensor], x)?.pop()
    }

    fn pipeline(&self, ggml_type: GgmlType) -> Option<&wgpu::ComputePipeline> {
        self.pipelines
            .iter()
            .find(|(ty, _)| *ty == ggml_type)
            .map(|(_, pipeline)| pipeline)
    }

    /// Copy a weight matrix to the GPU. `None` if its type or size is not supported there.
    pub fn upload(
        &self,
        ggml_type: GgmlType,
        weights: &[u8],
        rows: usize,
        cols: usize,
    ) -> Option<GpuTensor> {
        self.pipeline(ggml_type)?;
        if !cols.is_multiple_of(ggml_type.block_size()) {
            return None;
        }
        // Pad to 4-byte alignment for `array<u32>` storage binding.
        let size = weights.len().next_multiple_of(4) as u64;
        let limits = self.device.limits();
        if size == 0
            || size > u64::from(limits.max_storage_buffer_binding_size)
            || size > limits.max_buffer_size
        {
            return None;
        }
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("weights"),
            size,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: true,
        });
        buffer.slice(..).get_mapped_range_mut()[..weights.len()].copy_from_slice(weights);
        buffer.unmap();
        Some(GpuTensor {
            buffer,
            ggml_type,
            rows,
            cols,
        })
    }

    /// Multiply each matrix with every vector in `xs`, which holds them one after the other. All
    /// matrices need the same number of columns. Returns the results of each matrix in the layout
    /// of [`crate::kernels::matmul_quantized`], or `None` if the device failed.
    pub fn matmul(&self, tensors: &[&GpuTensor], xs: &[f32]) -> Option<Vec<Vec<f32>>> {
        let cols = tensors.first()?.cols;
        if xs.is_empty() || !xs.len().is_multiple_of(cols) || tensors.iter().any(|t| t.cols != cols)
        {
            return None;
        }
        let n = xs.len() / cols;
        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x_vec"),
                contents: bytemuck::cast_slice(xs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ferrite-matvec-encoder"),
            });
        let total: usize = tensors.iter().map(|t| t.rows * n * 4).sum();
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: total as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut offset = 0u64;
        for tensor in tensors {
            offset += self.encode(&mut encoder, tensor, n, &x_buf, &staging_buf, offset)?;
        }
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let mut rest: &[f32] = bytemuck::cast_slice(&data);
        let mut results = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let (result, tail) = rest.split_at(tensor.rows * n);
            results.push(result.to_vec());
            rest = tail;
        }
        Some(results)
    }

    /// Add one multiplication and the copy of its result to `staging`; returns the result's size.
    fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        tensor: &GpuTensor,
        n: usize,
        x_buf: &wgpu::Buffer,
        staging: &wgpu::Buffer,
        offset: u64,
    ) -> Option<u64> {
        let params = MatvecParams {
            rows: u32::try_from(tensor.rows).ok()?,
            cols: u32::try_from(tensor.cols).ok()?,
            blocks_per_row: u32::try_from(tensor.cols / 32).ok()?,
            _pad: 0,
        };
        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out_bytes = (tensor.rows * n * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_vec"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ferrite-matvec-bg"),
            layout: &self.bgl,
            entries: &[
                entry(0, &params_buf),
                entry(1, &tensor.buffer),
                entry(2, x_buf),
                entry(3, &out_buf),
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ferrite-matvec-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(self.pipeline(tensor.ggml_type)?);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                params.rows.min(ROWS_X),
                params.rows.div_ceil(ROWS_X),
                u32::try_from(n).ok()?,
            );
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, staging, offset, out_bytes);
        Some(out_bytes)
    }
}

fn is_usable(device_type: wgpu::DeviceType, flags: wgpu::DownlevelFlags) -> bool {
    device_type != wgpu::DeviceType::Cpu && flags.contains(wgpu::DownlevelFlags::COMPUTE_SHADERS)
}

fn entry(binding: u32, buffer: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

/// The weights of a model that the GPU multiplies with, by tensor name.
pub(crate) struct GpuWeights {
    executor: WgpuExecutor,
    tensors: HashMap<String, GpuTensor>,
}

impl GpuWeights {
    /// `None` without a GPU.
    pub(crate) fn new() -> Option<Self> {
        Some(Self {
            executor: WgpuExecutor::try_new()?,
            tensors: HashMap::new(),
        })
    }

    /// Copy a matrix to the GPU if it can be used there; otherwise the CPU computes with it.
    pub(crate) fn add(
        &mut self,
        name: &str,
        ggml_type: GgmlType,
        weights: &[u8],
        rows: usize,
        cols: usize,
    ) {
        if let Some(tensor) = self.executor.upload(ggml_type, weights, rows, cols) {
            self.tensors.insert(name.to_string(), tensor);
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.tensors.len()
    }

    pub(crate) fn adapter(&self) -> &str {
        self.executor.adapter()
    }

    /// Multiply all named matrices with `xs`. `Ok(false)` if one of them is not on the GPU.
    pub(crate) fn matmul(
        &self,
        names: &[&str],
        xs: &[f32],
        outs: &mut [&mut [f32]],
    ) -> Result<bool, CoreError> {
        let tensors: Option<Vec<_>> = names.iter().map(|n| self.tensors.get(*n)).collect();
        let Some(tensors) = tensors else {
            return Ok(false);
        };
        let results = self
            .executor
            .matmul(&tensors, xs)
            .ok_or(CoreError::GpuFailed)?;
        for (out, result) in outs.iter_mut().zip(results) {
            out.copy_from_slice(&result);
        }
        Ok(true)
    }
}

/// Minimal single-future executor so `ferrite-core` avoids pulling in `pollster`.
fn pollster_block_on<F: std::future::Future>(fut: F) -> F::Output {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn software_adapters_are_not_gpus() {
        let all = wgpu::DownlevelFlags::all();
        assert!(is_usable(wgpu::DeviceType::DiscreteGpu, all));
        assert!(is_usable(wgpu::DeviceType::IntegratedGpu, all));
        assert!(!is_usable(wgpu::DeviceType::Cpu, all));
        assert!(!is_usable(
            wgpu::DeviceType::DiscreteGpu,
            wgpu::DownlevelFlags::empty()
        ));
    }
}
