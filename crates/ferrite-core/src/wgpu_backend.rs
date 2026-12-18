use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

const Q8_0_SHADER: &str = include_str!("shaders/q8_0_matvec.wgsl");
const Q4_0_SHADER: &str = include_str!("shaders/q4_0_matvec.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatvecParams {
    rows: u32,
    cols: u32,
    blocks_per_row: u32,
    _pad: u32,
}

/// Cross-platform GPU compute executor powered by `wgpu` WGSL shaders
/// for `Q8_0` and `Q4_0` quantized matrix-vector multiplication.
pub struct WgpuExecutor {
    device: wgpu::Device,
    queue: wgpu::Queue,
    bgl: wgpu::BindGroupLayout,
    q8_pipeline: wgpu::ComputePipeline,
    q4_pipeline: wgpu::ComputePipeline,
}

impl WgpuExecutor {
    /// Attempt to initialize a `wgpu` device. Returns `None` gracefully if no adapter is available.
    pub fn try_new() -> Option<Self> {
        let instance = wgpu::Instance::default();
        let adapter = pollster_block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .ok()?;

        let (device, queue) = pollster_block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("ferrite-wgpu-device"),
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

        let q8_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q8_0_matvec"),
            source: wgpu::ShaderSource::Wgsl(Q8_0_SHADER.into()),
        });
        let q4_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("q4_0_matvec"),
            source: wgpu::ShaderSource::Wgsl(Q4_0_SHADER.into()),
        });

        let q8_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q8_0_matvec_pipeline"),
            layout: Some(&pipeline_layout),
            module: &q8_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let q4_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("q4_0_matvec_pipeline"),
            layout: Some(&pipeline_layout),
            module: &q4_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        Some(Self {
            device,
            queue,
            bgl,
            q8_pipeline,
            q4_pipeline,
        })
    }

    pub fn matvec_q8_0(&self, weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Option<Vec<f32>> {
        self.dispatch(&self.q8_pipeline, weights, rows, cols, x)
    }

    pub fn matvec_q4_0(&self, weights: &[u8], rows: usize, cols: usize, x: &[f32]) -> Option<Vec<f32>> {
        self.dispatch(&self.q4_pipeline, weights, rows, cols, x)
    }

    fn dispatch(
        &self,
        pipeline: &wgpu::ComputePipeline,
        weights: &[u8],
        rows: usize,
        cols: usize,
        x: &[f32],
    ) -> Option<Vec<f32>> {
        let params = MatvecParams {
            rows: u32::try_from(rows).ok()?,
            cols: u32::try_from(cols).ok()?,
            blocks_per_row: u32::try_from(cols / 32).ok()?,
            _pad: 0,
        };

        // Pad weight slice to 4-byte alignment for `array<u32>` storage binding.
        let padded_len = weights.len().div_ceil(4) * 4;
        let mut w_padded = Vec::with_capacity(padded_len);
        w_padded.extend_from_slice(weights);
        w_padded.resize(padded_len, 0);

        let params_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let w_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("weights"),
                contents: &w_padded,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let x_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x_vec"),
                contents: bytemuck::cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_bytes = (rows * 4) as u64;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_vec"),
            size: out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ferrite-matvec-bg"),
            layout: &self.bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: w_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: x_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ferrite-matvec-encoder"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ferrite-matvec-pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(params.rows, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out_buf, 0, &staging_buf, 0, out_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = staging_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().ok()?.ok()?;

        let data = slice.get_mapped_range();
        let out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        staging_buf.unmap();
        Some(out)
    }
}

/// Minimal single-future executor so `ferrite-core` avoids pulling in `pollster`.
fn pollster_block_on<F: std::future::Future>(fut: F) -> F::Output {
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};

    struct NoopWake;
    impl Wake for NoopWake {
        fn wake(self: Arc<Self>) {}
    }

    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = std::pin::pin!(fut);
    loop {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(val) => return val,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}
