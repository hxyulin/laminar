// Aggregate OS observations. A count never establishes per-core membership.

/// A native performance class within one snapshot.
#[derive(Debug, PartialEq, Eq)]
pub struct CpuClass {
    /// Native identifier, scoped to this snapshot.
    pub id: usize,
    /// OS label, preserved verbatim when available.
    pub name: Option<String>,
    /// Smaller ranks are faster. Unknown ranks cannot be ordered.
    pub rank: Option<usize>,
    /// System-wide physical count for this class, if available.
    pub physical_cores: Option<usize>,
    /// System-wide logical count for this class, if available.
    pub logical_cpus: Option<usize>,
}

/// Discovery without creating workers or reserving cores.
#[derive(Debug)]
pub struct CpuInfo {
    /// Process-available parallelism estimated by the standard library.
    pub parallelism: usize,
    /// System-wide physical count, if available.
    pub physical_cores: Option<usize>,
    /// System-wide logical count, if available.
    pub logical_cpus: Option<usize>,
    /// Aggregate native levels. No fixed set of class names is assumed.
    pub classes: Vec<CpuClass>,
    /// Whether this adapter can verify and enforce hard worker affinity.
    pub supports_affinity: bool,
    /// Whether this adapter supplies addressable per-core descriptors.
    pub has_core_topology: bool,
}

impl CpuInfo {
    /// Select all summaries with this exact native name.
    pub fn class(&self, name: &str) -> impl Iterator<Item = &CpuClass> {
        self.classes
            .iter()
            .filter(move |c| c.name.as_deref() == Some(name))
    }

    /// All classes tied at the highest known performance level.
    pub fn fastest(&self) -> Result<Vec<&CpuClass>, String> {
        if self.classes.iter().any(|c| c.rank.is_none()) {
            return Err("CPU class ranks are unavailable".into());
        }
        let rank = self
            .classes
            .iter()
            .filter_map(|c| c.rank)
            .min()
            .ok_or("CPU classes are unavailable")?;
        Ok(self
            .classes
            .iter()
            .filter(|c| c.rank == Some(rank))
            .collect())
    }

    #[cfg(any(target_os = "macos", test))]
    pub(super) fn read_levels(&mut self, read: impl Fn(&str) -> Option<String>) {
        let count = |key: &str| read(key)?.trim().parse::<usize>().ok().filter(|n| *n > 0);
        self.physical_cores = count("hw.physicalcpu");
        self.logical_cpus = count("hw.logicalcpu");
        for id in 0..count("hw.nperflevels").unwrap_or(0) {
            let key = format!("hw.perflevel{id}");
            self.classes.push(CpuClass {
                id,
                rank: Some(id),
                name: read(&format!("{key}.name")).filter(|name| !name.is_empty()),
                physical_cores: count(&format!("{key}.physicalcpu")),
                logical_cpus: count(&format!("{key}.logicalcpu")),
            });
        }
    }
}

impl Cpu {
    /// Inspect process capacity and any available aggregate topology.
    pub fn info() -> Result<CpuInfo, String> {
        let parallelism = std::thread::available_parallelism()
            .map_err(|e| e.to_string())?
            .get();
        let mut info = CpuInfo {
            parallelism,
            physical_cores: None,
            logical_cpus: None,
            classes: Vec::new(),
            supports_affinity: false,
            has_core_topology: false,
        };
        #[cfg(target_os = "macos")]
        info.read_levels(|name| {
            let output = std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", name])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            Some(String::from_utf8(output.stdout).ok()?.trim().to_owned())
        });
        #[cfg(target_os = "linux")]
        if let Ok(text) = std::fs::read_to_string("/proc/cpuinfo") {
            let mut cores = std::collections::BTreeSet::new();
            let mut logical = 0;
            let mut complete = true;
            for record in text.split("\n\n") {
                let field = |key: &str| {
                    record
                        .lines()
                        .filter_map(|l| l.split_once(':'))
                        .find(|(k, _)| k.trim() == key)?
                        .1
                        .trim()
                        .parse::<usize>()
                        .ok()
                };
                if field("processor").is_none() {
                    continue;
                }
                logical += 1;
                if let Some(core) = field("physical id").zip(field("core id")) {
                    cores.insert(core);
                } else {
                    complete = false;
                }
            }
            info.logical_cpus = (logical > 0).then_some(logical);
            info.physical_cores = (complete && !cores.is_empty()).then_some(cores.len());
        }
        Ok(info)
    }
}
