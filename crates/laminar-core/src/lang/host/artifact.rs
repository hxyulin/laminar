//! Versioned host artifacts deliberately share no cache keys with kernel ABI
//! manifests. Opening one rechecks the source without opening any devices.
use super::HostProgram;
use anyhow::ensure;
use serde::{Deserialize, Serialize};

const VERSION: u32 = 1;

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Dispatch {
    name: String,
    device: String,
    operation: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Wire {
    version: u32,
    entry: String,
    source: String,
    dispatches: Vec<Dispatch>,
    validator: Option<String>,
    bounded_metal: bool,
    bytecode: Option<Vec<u32>>,
}

/// One validated source snapshot, binding the selected entry and its checked plan.
pub struct HostPlan {
    wire: Wire,
    program: HostProgram,
}

impl HostPlan {
    /// Preserve the exact text so byte offsets survive export and import.
    pub fn new(source: String, entry: String) -> anyhow::Result<Self> {
        let program = HostProgram::parse(&source, &entry)?;
        let mut wire = Wire {
            version: VERSION,
            source,
            entry,
            dispatches: Vec::new(),
            validator: None,
            bounded_metal: false,
            bytecode: None,
        };
        if let Some(p) = program.integer() {
            wire.dispatches = p
                .stages()
                .iter()
                .map(|stage| Dispatch {
                    name: stage.name().into(),
                    device: format!("{:?}", stage.device()),
                    operation: if stage.primitive().is_some() {
                        "primitive"
                    } else {
                        "kernel"
                    }
                    .into(),
                })
                .collect();
            wire.validator = p.validator().map(str::to_owned);
            wire.bounded_metal = p.bounded_metal_plan();
            wire.bytecode = p.bytecode().map(super::WordProgram::words);
        } else {
            wire.dispatches = program
                .stages()
                .iter()
                .map(|stage| Dispatch {
                    name: stage.kernel_name().into(),
                    device: format!("{:?}", stage.device()),
                    operation: "kernel".into(),
                })
                .collect();
        }
        Ok(Self { wire, program })
    }

    /// Rebuild the typed program and reject unknown versions or stale derived data.
    pub fn from_json(text: &str) -> anyhow::Result<Self> {
        #[derive(Deserialize)]
        struct Header {
            version: u32,
        }
        let Header { version } = serde_json::from_str(text)?;
        ensure!(
            version == VERSION,
            "unsupported host plan version {version}"
        );
        let wire: Wire = serde_json::from_str(text)?;
        let plan = Self::new(wire.source.clone(), wire.entry.clone())?;
        ensure!(
            plan.wire == wire,
            "host plan does not match its source and entry"
        );
        Ok(plan)
    }
    /// Serialize a portable source plan. Runtime handles are excluded.
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string(&self.wire)
    }
    /// Selected function.
    #[must_use]
    pub fn entry(&self) -> &str {
        &self.wire.entry
    }
    /// Original source including comments.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.wire.source
    }
    /// Checked program ready for adapter selection.
    #[must_use]
    pub fn program(&self) -> &HostProgram {
        &self.program
    }
}
