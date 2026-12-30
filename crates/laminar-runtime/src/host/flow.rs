//! Device state for a single executable. Discovery, constructors and compilation
//! happen only when control reaches the corresponding statement.

use std::{collections::HashMap, rc::Rc};

use anyhow::{Context as _, bail, ensure};
use laminar_core::lang::{
    Span,
    host::{
        CpuJobCompiler, Device, FlowBackend, GpuCompletion, GpuTensor, HostIr, Launch, OpenDevice,
        ResidentCompletion, Stage,
    },
};

use super::{
    Backend, CpuMap,
    metal::{self, MetalMap},
};
use crate::{KernelCache, MetalRuntime};

struct Gpu {
    id: u64,
    runtime: Rc<MetalRuntime>,
    maps: HashMap<usize, Backend>,
}

#[derive(Default)]
pub(super) struct Devices {
    cpus: HashMap<usize, Backend>,
    gpus: HashMap<Span, Gpu>,
}

impl Devices {
    fn open_default(&mut self, site: Span, expected: Option<u64>) -> anyhow::Result<()> {
        let cache = KernelCache::default_dir()?;
        let id = MetalRuntime::default_registry_id(&cache)?
            .context("no default Metal adapter is available")?;
        ensure!(
            expected.is_none_or(|expected| expected == id),
            "Metal adapter changed since discovery"
        );
        if self.gpus.get(&site).is_none_or(|gpu| gpu.id != id) {
            // A different adapter must not reuse the previous queue or pipelines.
            let runtime = Rc::new(MetalRuntime::new_matching(&cache, Some(id))?);
            self.gpus.insert(
                site,
                Gpu {
                    id,
                    runtime,
                    maps: HashMap::new(),
                },
            );
        }
        Ok(())
    }
}

impl FlowBackend for Devices {
    fn discover(&mut self) -> anyhow::Result<Vec<u64>> {
        if !cfg!(target_os = "macos") {
            return Ok(Vec::new());
        }
        let id = MetalRuntime::default_registry_id(&KernelCache::default_dir()?)?;
        Ok(id.into_iter().collect())
    }

    fn open(&mut self, device: OpenDevice, expected_id: Option<u64>) -> anyhow::Result<()> {
        match device.device {
            Device::Cpu => Ok(()),
            Device::Gpu(0) => {
                self.open_default(device.span, expected_id)
                    .context(if expected_id.is_some() {
                        "opening GPU descriptor 0"
                    } else {
                        "Gpu::new(0)"
                    })
            }
            Device::Gpu(index) => bail!(
                "Gpu::new({index}) is unavailable, only the default Metal device (ordinal 0) is supported"
            ),
        }
    }

    fn open_queue(&mut self, parent: OpenDevice, queue: OpenDevice) -> anyhow::Result<()> {
        let id = self
            .gpus
            .get(&parent.span)
            .context("queue requires an open GPU")?
            .id;
        // Each constructor site gets a separate MTLCommandQueue. Recheck the
        // parent's registry identity before reusing its device or pipelines.
        self.open_default(queue.span, Some(id))
    }

    fn upload(&mut self, device: OpenDevice, input: &[f32]) -> anyhow::Result<GpuTensor> {
        metal::upload_resident(self.runtime(device)?, input)
    }

    fn download(&mut self, device: OpenDevice, input: &GpuTensor) -> anyhow::Result<Vec<f32>> {
        metal::download(self.runtime(device)?, input)
    }

    fn submit_resident(
        &mut self,
        stage: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&GpuTensor],
        captures: &[f32],
    ) -> anyhow::Result<ResidentCompletion> {
        ensure!(
            inputs.len() == ir.inputs.len()
                && captures.len() == ir.captures.len()
                && launch == ir.plan_for(launch.len as usize)?,
            "invalid resident GPU launch"
        );
        match self.stage(stage, ir, launch)? {
            Backend::Metal(map) => map.submit_resident(launch, inputs, captures),
            Backend::Cpu(_) => bail!("expected a GPU stage"),
        }
    }

    fn submit_gpu(
        &mut self,
        stage: usize,
        ir: &HostIr,
        launch: Launch,
        input: &[f32],
        captures: &[f32],
    ) -> anyhow::Result<GpuCompletion> {
        match self.stage(stage, ir, launch)? {
            Backend::Metal(map) => map.submit(launch, input, captures),
            Backend::Cpu(_) => bail!("expected a GPU stage"),
        }
    }

    fn max_buffer_length(&self, device: OpenDevice) -> anyhow::Result<usize> {
        Ok(self.runtime(device)?.max_buffer_length())
    }

    fn cpu_job_compiler(&self) -> Option<CpuJobCompiler> {
        Some(|ir| {
            let map = CpuMap::compile(ir)?;
            Ok(Box::new(move |cpu, launch, input, captures| {
                map.execute_on(cpu, launch, &[input], captures)
            }))
        })
    }

    fn dispatch_cpu(
        &mut self,
        cpu: &laminar_core::lang::host::Cpu,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        match self.stage(index, ir, launch)? {
            Backend::Cpu(map) => map.execute_on(cpu, launch, inputs, captures),
            Backend::Metal(_) => bail!("expected a CPU stage"),
        }
    }

    fn dispatch(
        &mut self,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
    ) -> anyhow::Result<Vec<f32>> {
        self.stage(index, ir, launch)?
            .execute(launch, inputs, captures)
    }

    fn dispatch_many(
        &mut self,
        index: usize,
        ir: &HostIr,
        launch: Launch,
        inputs: &[&[f32]],
        captures: &[f32],
        axes: [u32; 2],
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        match self.stage(index, ir, launch)? {
            Backend::Cpu(map) => map.execute_many(launch, inputs, captures, axes),
            Backend::Metal(map) => map.execute_many(launch, inputs, captures, axes),
        }
    }
}

impl Devices {
    fn runtime(&self, device: OpenDevice) -> anyhow::Result<&Rc<MetalRuntime>> {
        Ok(&self
            .gpus
            .get(&device.span)
            .context("expected an open Metal device")?
            .runtime)
    }

    fn stage(&mut self, index: usize, ir: &HostIr, launch: Launch) -> anyhow::Result<&Backend> {
        let (maps, runtime) = match ir.device() {
            Device::Cpu => (&mut self.cpus, None),
            Device::Gpu(_) => {
                let gpu = self
                    .gpus
                    .get_mut(&ir.open.span)
                    .context("dispatch requires an open Metal device")?;
                (&mut gpu.maps, Some(&gpu.runtime))
            }
        };
        let stage = match maps.entry(index) {
            std::collections::hash_map::Entry::Occupied(existing) => existing.into_mut(),
            std::collections::hash_map::Entry::Vacant(slot) => {
                let backend = if let Some(runtime) = runtime {
                    Backend::Metal(MetalMap::compile_on(ir, || Ok(Rc::clone(runtime)))?)
                } else {
                    Backend::Cpu(Box::new(CpuMap::compile(ir)?))
                };
                slot.insert(backend)
            }
        };
        stage.validate(launch)?;
        Ok(stage)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::{Device, Devices, FlowBackend, KernelCache, MetalRuntime, OpenDevice, Rc, Span};

    #[test]
    fn failed_probe_is_not_an_empty_snapshot() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = KernelCache::new(dir.path())?;
        let shims = cache.root().join("shims");
        std::fs::remove_dir(&shims)?;
        std::fs::write(shims, [])?;
        assert!(MetalRuntime::default_registry_id(&cache).is_err());
        Ok(())
    }

    #[test]
    fn matching_identity_reuses_the_queue_and_stale_identity_fails() -> anyhow::Result<()> {
        let cache = KernelCache::default_dir()?;
        let Some(id) = MetalRuntime::default_registry_id(&cache)? else {
            anyhow::ensure!(
                std::env::var("LAMINAR_REQUIRE_METAL").as_deref() != Ok("1"),
                "Metal required but unavailable"
            );
            return Ok(());
        };
        let stale = id ^ 1;
        let Err(error) = MetalRuntime::new_matching(&cache, Some(stale)) else {
            panic!("opened an unexpected Metal device");
        };
        assert!(error.to_string().contains("changed"), "{error:#}");

        let mut devices = Devices::default();
        let site = Span { line: 1, col: 1 };
        devices.open_default(site, Some(id))?;
        let first = Rc::clone(&devices.gpus[&site].runtime);
        assert!(devices.open_default(site, Some(stale)).is_err());
        devices.open_default(site, Some(id))?;
        assert!(Rc::ptr_eq(&first, &devices.gpus[&site].runtime));

        let parent = OpenDevice {
            device: Device::Gpu(0),
            span: site,
        };
        let left = OpenDevice {
            span: Span { line: 2, col: 1 },
            ..parent
        };
        let right = OpenDevice {
            span: Span { line: 3, col: 1 },
            ..parent
        };
        devices.open_queue(parent, left)?;
        devices.open_queue(parent, right)?;
        let queue = Rc::clone(&devices.gpus[&left.span].runtime);
        assert_eq!(devices.gpus[&left.span].id, id);
        assert_eq!(devices.gpus[&right.span].id, id);
        assert!(!Rc::ptr_eq(&first, &queue));
        assert!(!Rc::ptr_eq(&queue, &devices.gpus[&right.span].runtime));
        devices.open_queue(parent, left)?;
        assert!(Rc::ptr_eq(&queue, &devices.gpus[&left.span].runtime));
        Ok(())
    }
}
