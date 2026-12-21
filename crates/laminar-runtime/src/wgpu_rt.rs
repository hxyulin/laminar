//! Portable `wgpu` compute execution runtime for Laminar WGSL 1.0 shaders.
//!
//! Runs the exact same Laminar-emitted WGSL 1.0 compute shaders across Apple Metal, Vulkan,
//! DirectX 12, and browser WebGPU (`wasm32-unknown-unknown`), validating every shader through
//! `naga` at pipeline creation time.

use anyhow::{Context, Result, anyhow};
pub use wgpu;
use wgpu::util::DeviceExt;

/// Compiled WebGPU compute pipeline created from Laminar-emitted WGSL 1.0 source.
pub struct WgpuPipeline {
    /// Entry-point label for diagnostics.
    pub label: String,
    /// Compiled `wgpu` compute pipeline.
    pub pipeline: wgpu::ComputePipeline,
    /// Auto-derived bind group layout for `@group(0)`.
    pub bind_group_layout: wgpu::BindGroupLayout,
}

/// In-process `wgpu` compute runtime for native (Metal / Vulkan / DX12) and WebGPU targets.
pub struct WgpuRuntime {
    /// Selected GPU adapter metadata string.
    pub adapter_name: String,
    /// Underlying `wgpu::Device`.
    pub device: wgpu::Device,
    /// Underlying `wgpu::Queue`.
    pub queue: wgpu::Queue,
}

impl WgpuRuntime {
    /// Initializes a `wgpu` compute device asynchronously (works on native and `wasm32`).
    pub async fn new_async() -> Result<Self> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| anyhow!("no compatible wgpu GPU adapter found"))?;

        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("laminar-wgpu-device"),
                    required_features: wgpu::Features::empty(),
                    required_limits: wgpu::Limits {
                        max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
                        max_buffer_size: limits.max_buffer_size,
                        max_storage_buffers_per_shader_stage: limits
                            .max_storage_buffers_per_shader_stage
                            .min(8),
                        ..wgpu::Limits::default()
                    },
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )
            .await
            .context("failed to request wgpu device")?;

        Ok(Self {
            adapter_name,
            device,
            queue,
        })
    }

    /// Blocking constructor for native hosts (macOS Metal, Linux Vulkan, Windows DX12).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new_blocking() -> Result<Self> {
        pollster::block_on(Self::new_async())
    }

    /// Compiles and validates a WGSL 1.0 compute shader into a [`WgpuPipeline`].
    #[must_use]
    pub fn compile_wgsl(&self, label: &str, wgsl_src: &str, entry_point: &str) -> WgpuPipeline {
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let bind_group_layout = pipeline.get_bind_group_layout(0);
        WgpuPipeline {
            label: label.to_owned(),
            pipeline,
            bind_group_layout,
        }
    }

    /// Creates a GPU storage buffer initialized from `bytes`.
    #[must_use]
    pub fn create_storage_init(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Creates a zeroed GPU storage buffer of `byte_len` bytes.
    #[must_use]
    pub fn create_storage_empty(&self, label: &str, byte_len: u64) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: byte_len.max(4),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Creates a GPU uniform buffer initialized from `bytes`.
    #[must_use]
    pub fn create_uniform_init(&self, label: &str, bytes: &[u8]) -> wgpu::Buffer {
        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
    }

    /// Dispatches one compute pipeline over `buffers` (in ascending `@binding(i)` order) and
    /// submits the command buffer immediately.
    pub fn dispatch_once(
        &self,
        pipe: &WgpuPipeline,
        buffers: &[&wgpu::Buffer],
        workgroups: [u32; 3],
    ) {
        let entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
            .iter()
            .enumerate()
            .map(|(idx, buf)| wgpu::BindGroupEntry {
                binding: idx as u32,
                resource: buf.as_entire_binding(),
            })
            .collect();
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(&pipe.label),
            layout: &pipe.bind_group_layout,
            entries: &entries,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(&pipe.label),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&pipe.label),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipe.pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
        }
        self.queue.submit(Some(enc.finish()));
    }

    /// Reads `byte_len` bytes back from a GPU storage buffer into host memory.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn read_buffer_blocking(&self, src: &wgpu::Buffer, byte_len: u64) -> Result<Vec<u8>> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("laminar-wgpu-readback"),
            size: byte_len,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("laminar-wgpu-readback"),
            });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, byte_len);
        self.queue.submit(Some(enc.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .context("wgpu map_async channel closed")?
            .context("wgpu buffer map_async failed")?;
        let data = slice.get_mapped_range().to_vec();
        staging.unmap();
        Ok(data)
    }
}
