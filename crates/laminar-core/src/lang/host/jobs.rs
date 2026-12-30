// Shared with standalone CPU Rust. Stage numbers are unique among live jobs.
// A loop must consume all jobs created in the iteration before its back edge.
use std::{collections::BTreeMap, sync::mpsc};

type Outcome = Result<Vec<f32>, String>;
type Owner = (usize, usize);
type Work<C> = Box<dyn FnOnce(&mut C) -> Outcome + Send>;
type Request<C> = (Work<C>, mpsc::Sender<Outcome>);

// The worker creates and drops its own cache. Only requests and results cross
// the channel, so even a thread-affine JIT can live here without Send or Sync.
struct Worker<C> {
    sender: Option<mpsc::Sender<Request<C>>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl<C: Default + 'static> Worker<C> {
    fn start() -> Result<Self, String> {
        let (sender, receiver) = mpsc::channel::<Request<C>>();
        let thread = std::thread::Builder::new()
            .name("laminar-cpu-job".into())
            .spawn(move || {
                let mut cache = C::default();
                for (work, reply) in receiver {
                    let outcome =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mut cache)))
                            .unwrap_or_else(|_| {
                                // A panicking backend may have left a partial image.
                                cache = C::default();
                                Err("CPU job panicked".into())
                            });
                    let _ = reply.send(outcome);
                }
            })
            .map_err(|err| format!("starting CPU job worker: {err}"))?;
        Ok(Self {
            sender: Some(sender),
            thread: Some(thread),
        })
    }
}

impl<C> Drop for Worker<C> {
    fn drop(&mut self) {
        // Closing the inbox lets the worker release its cache before we return.
        drop(self.sender.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

// One worker per reached CPU binding. Jobs on the same owner serialize, and
// separate partitions can progress even when the host waits for a result.
#[derive(Default)]
pub(crate) struct JobPool<C>(BTreeMap<Owner, Worker<C>>);

impl<C: Default + 'static> JobPool<C> {
    fn run<T>(&mut self, owner: Owner, work: Work<C>) -> Result<Pending<T>, String> {
        use std::collections::btree_map::Entry;
        let worker = match self.0.entry(owner) {
            Entry::Vacant(entry) => entry.insert(Worker::start()?),
            Entry::Occupied(entry) => entry.into_mut(),
        };
        let (reply, result) = mpsc::channel();
        if worker
            .sender
            .as_ref()
            .expect("live worker")
            .send((work, reply))
            .is_err()
        {
            self.0.remove(&owner);
            return Err("CPU job worker stopped".into());
        }
        Ok(Pending::Running(owner, result))
    }
}

// CPU results cross a worker channel as host vectors. GPU completions
// stay on the calling thread and can yield a backend-owned allocation.
enum Pending<T> {
    Gpu(Box<dyn FnOnce() -> Result<T, String>>),
    Running(Owner, mpsc::Receiver<Outcome>),
    Ready(Result<T, String>),
}

impl<T: From<Vec<f32>>> Pending<T> {
    fn wait(self) -> Result<T, String> {
        match self {
            Self::Gpu(wait) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(wait))
                .unwrap_or_else(|_| Err("GPU completion panicked".into())),
            Self::Running(_, result) => result
                .recv()
                .unwrap_or_else(|_| Err("CPU job worker stopped".into()))
                .map(T::from),
            Self::Ready(result) => result,
        }
    }
}

pub(crate) struct Jobs<T: From<Vec<f32>>>(BTreeMap<usize, Pending<T>>);

impl<T: From<Vec<f32>>> Default for Jobs<T> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<T: From<Vec<f32>>> Jobs<T> {
    // Each running stage may use the entire budget. Reclaim it before starting
    // another stage on this owner, keeping even a failed result private to join.
    pub(crate) fn wait_for(&mut self, owner: Owner) {
        for job in self.0.values_mut() {
            if matches!(job, Pending::Running(id, _) if *id == owner) {
                let running = std::mem::replace(job, Pending::Ready(Ok(T::from(Vec::new()))));
                *job = Pending::Ready(running.wait());
                break;
            }
        }
    }

    pub(crate) fn submit<C: Default + 'static>(
        &mut self,
        pool: &mut JobPool<C>,
        stage: usize,
        owner: Owner,
        cpu: &Cpu,
        len: usize,
        run: impl FnOnce(&Cpu, &mut C) -> Outcome + Send + 'static,
    ) -> Result<(), String> {
        if self.0.contains_key(&stage) {
            return Err(format!("stage {stage} already has a pending job"));
        }
        let job = if len == 0 {
            Pending::Ready(Ok(T::from(Vec::new())))
        } else {
            self.wait_for(owner);
            let budget = Cpu::with_threads(cpu.threads())?;
            pool.run(
                owner,
                Box::new(move |cache| {
                    let result = run(&budget, cache)?;
                    if result.len() != len {
                        return Err(format!("stage {stage} returned the wrong tensor length"));
                    }
                    Ok(result)
                }),
            )?
        };
        self.0.insert(stage, job);
        Ok(())
    }

    pub(crate) fn gpu(
        &mut self,
        stage: usize,
        wait: impl FnOnce() -> Result<T, String> + 'static,
    ) -> Result<(), String> {
        if self.0.contains_key(&stage) {
            return Err(format!("stage {stage} already has a pending job"));
        }
        self.0.insert(stage, Pending::Gpu(Box::new(wait)));
        Ok(())
    }

    pub(crate) fn join(&mut self, stage: usize) -> Result<T, String> {
        self.0
            .remove(&stage)
            .ok_or_else(|| format!("no pending job for stage {stage}"))?
            .wait()
    }

    pub(crate) fn drain(&mut self) -> String {
        use std::fmt::Write as _;
        let mut errors = String::new();
        for (stage, job) in std::mem::take(&mut self.0) {
            if let Err(err) = job.wait() {
                let _ = write!(errors, "\nwhile draining job {stage}: {err}");
            }
        }
        errors
    }
}

impl<T: From<Vec<f32>>> Drop for Jobs<T> {
    fn drop(&mut self) {
        // Also join workers if the enclosing host unwinds.
        self.drain();
    }
}
