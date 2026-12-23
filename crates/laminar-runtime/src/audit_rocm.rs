//! Native AMD ROCm / AMDGPU `.hsaco` ELF note & ISA spill auditor.
//!
//! Mirrors Laminar's CUDA PTX/SASS auditor ([`crate::audit`]) for AMD GPUs (`gfx1201` RDNA 4,
//! CDNA, RDNA 3):
//!
//! 1. **Zero-dependency pure-Rust ELF64 `.note` `NT_AMDGPU_METADATA` MsgPack parser**:
//!    - Parses `SHT_NOTE` sections (with `PT_NOTE` program-header fallback for stripped binaries)
//!      directly from `.hsaco` bytes — works offline on macOS/Linux with ZERO external tools.
//!    - Extracts per-kernel `.name`, `.vgpr_count`, `.sgpr_count`, `.agpr_count`,
//!      `.group_segment_fixed_size` (LDS bytes), `.private_segment_fixed_size` (scratch/stack bytes),
//!      `.vgpr_spill_count`, `.sgpr_spill_count`, `.wavefront_size`, `.max_flat_workgroup_size`,
//!      and `.uses_dynamic_stack` from HSA (`amdhsa.kernels`) or PAL (`amdpal.pipelines`) notes.
//! 2. **Optional `llvm-readelf --notes` fallback** for non-standard containers.
//! 3. **Optional `llvm-objdump -d` ISA spill pinpointing**:
//!    - When `llvm-objdump` is installed and spills/scratch > 0 (or `verbose` is requested),
//!      pinpoints every `scratch_load*` / `scratch_store*` instruction with exact PC address
//!      and collects AMDGPU instruction mix (`global_load*`, `ds_load*`, `v_wmma_*`, `s_barrier*`).
//! 4. **Unified [`CombinedAuditReport`] + [`PtxasStats`] mapping**:
//!    - Maps cleanly into `laminar audit`, `laminar jit --arch rocm-gfx1201`, and
//!      `laminar autotune --target rocm-rx9070xt` with identical `--max-spills`, `--max-stack`,
//!      `--max-regs`, `--json`, and `-v` semantics.

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Context as _, bail, ensure};
use laminar_core::dsl::TargetArch;
use serde::{Deserialize, Serialize};

use crate::{
    audit::{
        AuditConfig, AuditPolicy, AuditViolation, CombinedAuditReport, InstructionMix,
        LocalMemSite, SassAuditReport, SassKernelAudit, ViolationKind,
    },
    cache::KernelCache,
    cuda::PtxasStats,
    rocm::{
        CompiledRocmArtifacts, compile_rocm_jit_pipeline, find_llvm_objdump, find_llvm_readelf,
    },
};

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const SHT_NOTE: u32 = 7;
const PT_NOTE: u32 = 4;
const NT_AMDGPU_METADATA: u32 = 32;
const MAX_MSGPACK_DEPTH: usize = 64;

/// Per-kernel hardware resource metadata decoded from an AMDGPU `.hsaco` ELF note.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmKernelMetadata {
    /// Kernel entry symbol name (`.name`, or `.symbol` with `.kd` stripped).
    pub name: String,
    /// Vector general-purpose registers allocated per lane (`.vgpr_count`).
    pub vgpr_count: u32,
    /// Scalar general-purpose registers allocated per wave (`.sgpr_count`).
    pub sgpr_count: u32,
    /// Accumulation registers allocated per lane on CDNA GPUs (`.agpr_count`, `0` on RDNA).
    pub agpr_count: u32,
    /// Static LDS (local data share / shared memory) bytes per workgroup (`.group_segment_fixed_size`).
    pub group_segment_fixed_size: usize,
    /// Static scratch / private stack frame bytes per lane (`.private_segment_fixed_size`).
    pub private_segment_fixed_size: u32,
    /// Number of spilled VGPRs reported by LLVM AMDGPU backend (`.vgpr_spill_count`).
    pub vgpr_spill_count: u32,
    /// Number of spilled SGPRs reported by LLVM AMDGPU backend (`.sgpr_spill_count`).
    pub sgpr_spill_count: u32,
    /// Wavefront lane width (`32` on RDNA 4 `gfx1201`, `64` on CDNA).
    pub wavefront_size: u32,
    /// Optional `__launch_bounds__` workgroup thread limit (`.max_flat_workgroup_size`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_flat_workgroup_size: Option<u32>,
    /// Whether the kernel uses dynamic scratch stack allocation (`.uses_dynamic_stack`).
    #[serde(default)]
    pub uses_dynamic_stack: bool,
}

impl RocmKernelMetadata {
    /// Projects AMDGPU kernel metadata onto Laminar's unified [`PtxasStats`] resource summary.
    ///
    /// - `registers` = `vgpr_count` (primary occupancy-limiting per-lane register file)
    /// - `smem_bytes` = `group_segment_fixed_size` (LDS bytes)
    /// - `stack_frame_bytes` = `private_segment_fixed_size` (per-lane scratch stack bytes)
    /// - `spill_stores_bytes` / `spill_loads_bytes` = `(vgpr_spill_count + sgpr_spill_count) * 4`
    #[must_use]
    pub const fn to_ptxas_stats(&self) -> PtxasStats {
        let spill_bytes = self
            .vgpr_spill_count
            .saturating_add(self.sgpr_spill_count)
            .saturating_mul(4);
        PtxasStats {
            registers: self.vgpr_count,
            smem_bytes: self.group_segment_fixed_size,
            stack_frame_bytes: self.private_segment_fixed_size,
            spill_stores_bytes: spill_bytes,
            spill_loads_bytes: spill_bytes,
        }
    }

    /// Returns `true` if metadata indicates any VGPR/SGPR register spills or scratch stack usage.
    #[must_use]
    pub const fn has_spills_or_scratch(&self) -> bool {
        self.vgpr_spill_count > 0
            || self.sgpr_spill_count > 0
            || self.private_segment_fixed_size > 0
            || self.uses_dynamic_stack
    }
}

/// Per-kernel ISA disassembly summary parsed from `llvm-objdump -d`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmDisasmKernel {
    /// AMDGPU instruction-mix counters.
    pub mix: InstructionMix,
    /// Exact PCs and text of all `scratch_load*` / `scratch_store*` instructions.
    pub local_mem_sites: Vec<LocalMemSite>,
}

/// Complete ROCm audit bundle pairing the unified [`CombinedAuditReport`] with native
/// [`RocmKernelMetadata`] and aggregated [`PtxasStats`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RocmAuditOutput {
    /// Unified audit report compatible with `laminar audit`, `laminar jit`, and `laminar autotune`.
    pub report: CombinedAuditReport,
    /// Per-kernel AMDGPU metadata parsed from `.note` (`NT_AMDGPU_METADATA`).
    pub kernels: Vec<RocmKernelMetadata>,
    /// Aggregated resource stats (worst-case across kernels in the `.hsaco`).
    pub ptxas: PtxasStats,
}

// ================================================================================================
// Part 1: Pure-Rust MessagePack Decoder (zero external crates)
// ================================================================================================

#[derive(Clone, Debug, PartialEq)]
enum MsgPackVal {
    Nil,
    Bool(bool),
    UInt(u64),
    Int(i64),
    Float(f64),
    Str(String),
    Bin(Vec<u8>),
    Array(Vec<Self>),
    Map(Vec<(Self, Self)>),
}

impl MsgPackVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match self {
            Self::UInt(v) => Some(*v),
            Self::Int(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    fn as_map(&self) -> Option<&[(Self, Self)]> {
        match self {
            Self::Map(m) => Some(m.as_slice()),
            _ => None,
        }
    }

    fn map_get(&self, key: &str) -> Option<&Self> {
        self.as_map()?
            .iter()
            .find_map(|(k, v)| (k.as_str() == Some(key)).then_some(v))
    }
}

struct MsgPackReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> MsgPackReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_u8(&mut self) -> anyhow::Result<u8> {
        let b = *self
            .data
            .get(self.pos)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF in MsgPack at offset {}", self.pos))?;
        self.pos += 1;
        Ok(b)
    }

    fn read_exact(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("MsgPack length overflow"))?;
        let slice = self.data.get(self.pos..end).ok_or_else(|| {
            anyhow::anyhow!(
                "unexpected EOF in MsgPack: need {n} bytes at offset {} (len={})",
                self.pos,
                self.data.len()
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u16_be(&mut self) -> anyhow::Result<u16> {
        let b = self.read_exact(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32_be(&mut self) -> anyhow::Result<u32> {
        let b = self.read_exact(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_be(&mut self) -> anyhow::Result<u64> {
        let b = self.read_exact(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self, len: usize) -> anyhow::Result<MsgPackVal> {
        let bytes = self.read_exact(len)?;
        Ok(MsgPackVal::Str(String::from_utf8_lossy(bytes).into_owned()))
    }

    fn read_bin(&mut self, len: usize) -> anyhow::Result<MsgPackVal> {
        let bytes = self.read_exact(len)?;
        Ok(MsgPackVal::Bin(bytes.to_vec()))
    }

    fn read_array(&mut self, len: usize, depth: usize) -> anyhow::Result<MsgPackVal> {
        ensure!(
            depth < MAX_MSGPACK_DEPTH,
            "MsgPack nesting depth exceeded {MAX_MSGPACK_DEPTH}"
        );
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            out.push(self.read_value(depth + 1)?);
        }
        Ok(MsgPackVal::Array(out))
    }

    fn read_map(&mut self, len: usize, depth: usize) -> anyhow::Result<MsgPackVal> {
        ensure!(
            depth < MAX_MSGPACK_DEPTH,
            "MsgPack nesting depth exceeded {MAX_MSGPACK_DEPTH}"
        );
        let mut out = Vec::with_capacity(len.min(1024));
        for _ in 0..len {
            let k = self.read_value(depth + 1)?;
            let v = self.read_value(depth + 1)?;
            out.push((k, v));
        }
        Ok(MsgPackVal::Map(out))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Direct dispatch table covering all MessagePack wire-format tags."
    )]
    fn read_value(&mut self, depth: usize) -> anyhow::Result<MsgPackVal> {
        let tag = self.read_u8()?;
        match tag {
            0x00..=0x7f => Ok(MsgPackVal::UInt(u64::from(tag))),
            0x80..=0x8f => self.read_map(usize::from(tag & 0x0f), depth),
            0x90..=0x9f => self.read_array(usize::from(tag & 0x0f), depth),
            0xa0..=0xbf => self.read_str(usize::from(tag & 0x1f)),
            0xc0 => Ok(MsgPackVal::Nil),
            0xc2 => Ok(MsgPackVal::Bool(false)),
            0xc3 => Ok(MsgPackVal::Bool(true)),
            0xc4 => {
                let n = usize::from(self.read_u8()?);
                self.read_bin(n)
            }
            0xc5 => {
                let n = usize::from(self.read_u16_be()?);
                self.read_bin(n)
            }
            0xc6 => {
                let n = usize::try_from(self.read_u32_be()?).context("MsgPack bin32 len")?;
                self.read_bin(n)
            }
            0xc7 => {
                let n = usize::from(self.read_u8()?);
                let _ext_ty = self.read_u8()?;
                self.read_bin(n)
            }
            0xc8 => {
                let n = usize::from(self.read_u16_be()?);
                let _ext_ty = self.read_u8()?;
                self.read_bin(n)
            }
            0xc9 => {
                let n = usize::try_from(self.read_u32_be()?).context("MsgPack ext32 len")?;
                let _ext_ty = self.read_u8()?;
                self.read_bin(n)
            }
            0xca => Ok(MsgPackVal::Float(f64::from(f32::from_bits(
                self.read_u32_be()?,
            )))),
            0xcb => Ok(MsgPackVal::Float(f64::from_bits(self.read_u64_be()?))),
            0xcc => Ok(MsgPackVal::UInt(u64::from(self.read_u8()?))),
            0xcd => Ok(MsgPackVal::UInt(u64::from(self.read_u16_be()?))),
            0xce => Ok(MsgPackVal::UInt(u64::from(self.read_u32_be()?))),
            0xcf => Ok(MsgPackVal::UInt(self.read_u64_be()?)),
            0xd0 => Ok(MsgPackVal::Int(i64::from(self.read_u8()?.cast_signed()))),
            0xd1 => Ok(MsgPackVal::Int(i64::from(
                self.read_u16_be()?.cast_signed(),
            ))),
            0xd2 => Ok(MsgPackVal::Int(i64::from(
                self.read_u32_be()?.cast_signed(),
            ))),
            0xd3 => Ok(MsgPackVal::Int(self.read_u64_be()?.cast_signed())),
            0xd4 => {
                let _ty = self.read_u8()?;
                self.read_bin(1)
            }
            0xd5 => {
                let _ty = self.read_u8()?;
                self.read_bin(2)
            }
            0xd6 => {
                let _ty = self.read_u8()?;
                self.read_bin(4)
            }
            0xd7 => {
                let _ty = self.read_u8()?;
                self.read_bin(8)
            }
            0xd8 => {
                let _ty = self.read_u8()?;
                self.read_bin(16)
            }
            0xd9 => {
                let n = usize::from(self.read_u8()?);
                self.read_str(n)
            }
            0xda => {
                let n = usize::from(self.read_u16_be()?);
                self.read_str(n)
            }
            0xdb => {
                let n = usize::try_from(self.read_u32_be()?).context("MsgPack str32 len")?;
                self.read_str(n)
            }
            0xdc => {
                let n = usize::from(self.read_u16_be()?);
                self.read_array(n, depth)
            }
            0xdd => {
                let n = usize::try_from(self.read_u32_be()?).context("MsgPack array32 len")?;
                self.read_array(n, depth)
            }
            0xde => {
                let n = usize::from(self.read_u16_be()?);
                self.read_map(n, depth)
            }
            0xdf => {
                let n = usize::try_from(self.read_u32_be()?).context("MsgPack map32 len")?;
                self.read_map(n, depth)
            }
            0xe0..=0xff => Ok(MsgPackVal::Int(i64::from(tag.cast_signed()))),
            0xc1 => bail!("invalid MsgPack tag 0xc1 (never used)"),
        }
    }
}

// ================================================================================================
// Part 2: Pure-Rust ELF64 `.note` `NT_AMDGPU_METADATA` Parser
// ================================================================================================

const fn align4(v: usize) -> usize {
    (v + 3) & !3
}

fn read_u16_le(buf: &[u8], off: usize) -> anyhow::Result<u16> {
    let s = buf
        .get(off..off + 2)
        .ok_or_else(|| anyhow::anyhow!("ELF truncated reading u16 at 0x{off:x}"))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(buf: &[u8], off: usize) -> anyhow::Result<u32> {
    let s = buf
        .get(off..off + 4)
        .ok_or_else(|| anyhow::anyhow!("ELF truncated reading u32 at 0x{off:x}"))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(buf: &[u8], off: usize) -> anyhow::Result<u64> {
    let s = buf
        .get(off..off + 8)
        .ok_or_else(|| anyhow::anyhow!("ELF truncated reading u64 at 0x{off:x}"))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

#[expect(
    clippy::too_many_lines,
    reason = "Extracts all AMDGPU HSA and PAL metadata fields into RocmKernelMetadata."
)]
fn extract_kernels_from_msgpack(root: &MsgPackVal) -> Vec<RocmKernelMetadata> {
    let mut out = Vec::new();
    if let Some(kernels) = root
        .map_get("amdhsa.kernels")
        .and_then(MsgPackVal::as_array)
    {
        for k in kernels {
            let name = k
                .map_get(".name")
                .and_then(MsgPackVal::as_str)
                .map(str::to_owned)
                .or_else(|| {
                    k.map_get(".symbol")
                        .and_then(MsgPackVal::as_str)
                        .map(|s| s.strip_suffix(".kd").unwrap_or(s).to_owned())
                })
                .unwrap_or_else(|| "unknown_kernel".to_owned());
            let vgpr_count = k
                .map_get(".vgpr_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let sgpr_count = k
                .map_get(".sgpr_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let agpr_count = k
                .map_get(".agpr_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let group_segment_fixed_size = k
                .map_get(".group_segment_fixed_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            let private_segment_fixed_size = k
                .map_get(".private_segment_fixed_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let vgpr_spill_count = k
                .map_get(".vgpr_spill_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let sgpr_spill_count = k
                .map_get(".sgpr_spill_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let wavefront_size = k
                .map_get(".wavefront_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(32);
            let max_flat_workgroup_size = k
                .map_get(".max_flat_workgroup_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok());
            let uses_dynamic_stack = k
                .map_get(".uses_dynamic_stack")
                .and_then(MsgPackVal::as_bool)
                .unwrap_or(false);
            out.push(RocmKernelMetadata {
                name,
                vgpr_count,
                sgpr_count,
                agpr_count,
                group_segment_fixed_size,
                private_segment_fixed_size,
                vgpr_spill_count,
                sgpr_spill_count,
                wavefront_size,
                max_flat_workgroup_size,
                uses_dynamic_stack,
            });
        }
        return out;
    }

    // PAL metadata fallback (`amdpal.pipelines` -> `.hardware_stages` -> `.cs`).
    if let Some(pipes) = root
        .map_get("amdpal.pipelines")
        .and_then(MsgPackVal::as_array)
    {
        for (idx, pipe) in pipes.iter().enumerate() {
            let Some(cs) = pipe
                .map_get(".hardware_stages")
                .and_then(|hs| hs.map_get(".cs"))
            else {
                continue;
            };
            let name = cs
                .map_get(".entry_point_symbol")
                .or_else(|| cs.map_get(".entry_point"))
                .and_then(MsgPackVal::as_str)
                .map_or_else(|| format!("pal_cs_{idx}"), str::to_owned);
            let vgpr_count = cs
                .map_get(".vgpr_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let sgpr_count = cs
                .map_get(".sgpr_count")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let group_segment_fixed_size = cs
                .map_get(".lds_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(0);
            let private_segment_fixed_size = cs
                .map_get(".scratch_memory_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            let wavefront_size = cs
                .map_get(".wavefront_size")
                .and_then(MsgPackVal::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(32);
            out.push(RocmKernelMetadata {
                name,
                vgpr_count,
                sgpr_count,
                agpr_count: 0,
                group_segment_fixed_size,
                private_segment_fixed_size,
                vgpr_spill_count: 0,
                sgpr_spill_count: 0,
                wavefront_size,
                max_flat_workgroup_size: None,
                uses_dynamic_stack: false,
            });
        }
    }
    out
}

fn scan_elf_note_slice(notes: &[u8], out: &mut Vec<RocmKernelMetadata>) -> anyhow::Result<()> {
    let mut pos = 0usize;
    while pos + 12 <= notes.len() {
        let namesz = usize::try_from(read_u32_le(notes, pos)?).unwrap_or(0);
        let descsz = usize::try_from(read_u32_le(notes, pos + 4)?).unwrap_or(0);
        let note_type = read_u32_le(notes, pos + 8)?;
        let name_start = pos + 12;
        let Some(name_end) = name_start.checked_add(namesz) else {
            break;
        };
        let desc_start = align4(name_end);
        let Some(desc_end) = desc_start.checked_add(descsz) else {
            break;
        };
        if desc_end > notes.len() {
            break;
        }
        let name_bytes = &notes[name_start..name_end];
        let name = String::from_utf8_lossy(name_bytes);
        if name.trim_end_matches('\0') == "AMDGPU" && note_type == NT_AMDGPU_METADATA && descsz > 0
        {
            let mut reader = MsgPackReader::new(&notes[desc_start..desc_end]);
            let val = reader
                .read_value(0)
                .context("failed to decode AMDGPU NT_AMDGPU_METADATA MsgPack payload")?;
            out.extend(extract_kernels_from_msgpack(&val));
        }
        pos = align4(desc_end);
    }
    Ok(())
}

/// Parses AMDGPU HSA/PAL kernel metadata directly from raw `.hsaco` ELF64 bytes without
/// invoking any external tools.
pub fn parse_hsaco_metadata(elf: &[u8]) -> anyhow::Result<Vec<RocmKernelMetadata>> {
    ensure!(
        elf.len() >= 64,
        "input too small to be an ELF64 .hsaco ({} bytes)",
        elf.len()
    );
    ensure!(
        elf[0..4] == ELF_MAGIC,
        "invalid ELF magic (expected 0x7f 'E' 'L' 'F')"
    );
    ensure!(
        elf[4] == ELFCLASS64 && elf[5] == ELFDATA2LSB,
        "expected 64-bit little-endian ELF64 .hsaco (got class={}, data={})",
        elf[4],
        elf[5]
    );

    let prog_hdr_off = usize::try_from(read_u64_le(elf, 32)?).unwrap_or(0);
    let sect_hdr_off = usize::try_from(read_u64_le(elf, 40)?).unwrap_or(0);
    let prog_hdr_entsize = usize::from(read_u16_le(elf, 54)?);
    let prog_hdr_num = usize::from(read_u16_le(elf, 56)?);
    let sect_hdr_entsize = usize::from(read_u16_le(elf, 58)?);
    let sect_hdr_num = usize::from(read_u16_le(elf, 60)?);

    let mut kernels = Vec::new();

    // 1. Preferred: scan SHT_NOTE section headers.
    if sect_hdr_off > 0 && sect_hdr_entsize >= 64 && sect_hdr_num > 0 {
        for i in 0..sect_hdr_num {
            let Some(sh_base) = sect_hdr_off.checked_add(i.saturating_mul(sect_hdr_entsize)) else {
                break;
            };
            if sh_base + 64 > elf.len() {
                break;
            }
            let sh_type = read_u32_le(elf, sh_base + 4)?;
            if sh_type != SHT_NOTE {
                continue;
            }
            let sh_offset = usize::try_from(read_u64_le(elf, sh_base + 24)?).unwrap_or(0);
            let sh_size = usize::try_from(read_u64_le(elf, sh_base + 32)?).unwrap_or(0);
            if let Some(end) = sh_offset.checked_add(sh_size)
                && end <= elf.len()
            {
                scan_elf_note_slice(&elf[sh_offset..end], &mut kernels)?;
            }
        }
    }

    // 2. Fallback: scan PT_NOTE program headers (handles stripped section tables).
    if kernels.is_empty() && prog_hdr_off > 0 && prog_hdr_entsize >= 56 && prog_hdr_num > 0 {
        for i in 0..prog_hdr_num {
            let Some(ph_base) = prog_hdr_off.checked_add(i.saturating_mul(prog_hdr_entsize)) else {
                break;
            };
            if ph_base + 56 > elf.len() {
                break;
            }
            let p_type = read_u32_le(elf, ph_base)?;
            if p_type != PT_NOTE {
                continue;
            }
            let p_offset = usize::try_from(read_u64_le(elf, ph_base + 8)?).unwrap_or(0);
            let p_filesz = usize::try_from(read_u64_le(elf, ph_base + 32)?).unwrap_or(0);
            if let Some(end) = p_offset.checked_add(p_filesz)
                && end <= elf.len()
            {
                scan_elf_note_slice(&elf[p_offset..end], &mut kernels)?;
            }
        }
    }

    Ok(kernels)
}

// ================================================================================================
// Part 3: Fallback `llvm-readelf --notes` YAML-like Text Parser
// ================================================================================================

fn parse_yaml_u64(val: &str) -> Option<u64> {
    let trimmed = val.trim().trim_matches(|c| c == '\'' || c == '"');
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

fn apply_readelf_kv(cur: &mut RocmKernelMetadata, key: &str, raw_val: &str) {
    let val = raw_val.trim().trim_matches(|c| c == '\'' || c == '"');
    match key {
        ".name" => val.clone_into(&mut cur.name),
        ".symbol" if cur.name.is_empty() => {
            val.strip_suffix(".kd")
                .unwrap_or(val)
                .clone_into(&mut cur.name);
        }
        ".vgpr_count" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.vgpr_count = v;
            }
        }
        ".sgpr_count" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.sgpr_count = v;
            }
        }
        ".agpr_count" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.agpr_count = v;
            }
        }
        ".group_segment_fixed_size" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| usize::try_from(v).ok()) {
                cur.group_segment_fixed_size = v;
            }
        }
        ".private_segment_fixed_size" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.private_segment_fixed_size = v;
            }
        }
        ".vgpr_spill_count" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.vgpr_spill_count = v;
            }
        }
        ".sgpr_spill_count" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.sgpr_spill_count = v;
            }
        }
        ".wavefront_size" => {
            if let Some(v) = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok()) {
                cur.wavefront_size = v;
            }
        }
        ".max_flat_workgroup_size" => {
            cur.max_flat_workgroup_size = parse_yaml_u64(val).and_then(|v| u32::try_from(v).ok());
        }
        ".uses_dynamic_stack" => {
            cur.uses_dynamic_stack = val.eq_ignore_ascii_case("true") || val == "1";
        }
        _ => {}
    }
}

/// Parses kernel metadata from `llvm-readelf --notes <file.hsaco>` text output.
#[must_use]
pub fn parse_llvm_readelf_notes(text: &str) -> Vec<RocmKernelMetadata> {
    let mut out = Vec::new();
    let mut in_kernels = false;
    let mut kernels_indent: usize = 0;
    let mut item_indent: Option<usize> = None;
    let mut field_indent: Option<usize> = None;
    let mut current: Option<RocmKernelMetadata> = None;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed == "---" || trimmed == "..." {
            if trimmed == "..." && in_kernels {
                if let Some(k) = current.take() {
                    out.push(k);
                }
                in_kernels = false;
                item_indent = None;
                field_indent = None;
            }
            continue;
        }
        let indent = raw_line.len() - raw_line.trim_start().len();

        if trimmed == "amdhsa.kernels:" {
            if let Some(k) = current.take() {
                out.push(k);
            }
            in_kernels = true;
            kernels_indent = indent;
            item_indent = None;
            field_indent = None;
            continue;
        }
        if !in_kernels {
            continue;
        }
        if indent <= kernels_indent && !trimmed.starts_with('-') {
            if let Some(k) = current.take() {
                out.push(k);
            }
            in_kernels = false;
            item_indent = None;
            field_indent = None;
            continue;
        }

        if let Some(after_dash) = trimmed.strip_prefix("- ") {
            let expected_item_indent = *item_indent.get_or_insert(indent);
            if indent == expected_item_indent {
                if let Some(k) = current.take() {
                    out.push(k);
                }
                let mut k = RocmKernelMetadata {
                    wavefront_size: 32,
                    ..RocmKernelMetadata::default()
                };
                if let Some((key, val)) = after_dash.split_once(':') {
                    apply_readelf_kv(&mut k, key.trim(), val);
                }
                field_indent = Some(indent + 2);
                current = Some(k);
            }
            continue;
        }

        if let Some(ref mut cur) = current
            && field_indent.is_none_or(|fi| indent == fi)
            && let Some((key, val)) = trimmed.split_once(':')
        {
            apply_readelf_kv(cur, key.trim(), val);
        }
    }

    if let Some(k) = current.take() {
        out.push(k);
    }
    out
}

// ================================================================================================
// Part 4: `llvm-objdump` AMDGPU ISA Disassembly Parser
// ================================================================================================

fn parse_objdump_kernel_header(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if !trimmed.ends_with(">:") {
        return None;
    }
    let lt = trimmed.find('<')?;
    let name = &trimmed[lt + 1..trimmed.len() - 2];
    if name.is_empty() {
        return None;
    }
    let clean = name.strip_suffix(".kd").unwrap_or(name);
    Some(clean.to_owned())
}

fn parse_objdump_instruction_line(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim();
    if trimmed.is_empty()
        || trimmed.starts_with(';')
        || trimmed.starts_with('.')
        || trimmed.starts_with("Disassembly of section")
        || trimmed.ends_with(':')
    {
        return None;
    }

    // Format A (default AMDGPU llvm-objdump -d):
    //   `scratch_store_b32 off, v0, s32 offset:4 // 000000001024: ED780000 00000004`
    if let Some((instr_part, comment)) = trimmed.split_once("//") {
        let instr = instr_part.trim();
        let cmt = comment.trim();
        if let Some((pc_hex, _)) = cmt.split_once(':') {
            let pc_clean = pc_hex.trim().trim_start_matches("0x");
            if !pc_clean.is_empty() && pc_clean.chars().all(|c| c.is_ascii_hexdigit()) {
                let addr = u64::from_str_radix(pc_clean, 16).ok()?;
                return Some((format!("0x{addr:08x}"), instr.to_owned()));
            }
        }
    }

    // Format B (`<hex_pc>: <instr>`):
    if let Some((pc_part, rest)) = trimmed.split_once(':') {
        let pc_clean = pc_part.trim().trim_start_matches("0x");
        if !pc_clean.is_empty()
            && pc_clean.chars().all(|c| c.is_ascii_hexdigit())
            && !rest.trim().is_empty()
        {
            let addr = u64::from_str_radix(pc_clean, 16).ok()?;
            return Some((format!("0x{addr:08x}"), rest.trim().to_owned()));
        }
    }

    None
}

/// Parses `llvm-objdump -d <file.hsaco>` AMDGPU ISA disassembly into per-kernel instruction mix
/// and exact `scratch_load*` / `scratch_store*` spill sites with PC addresses.
#[must_use]
pub fn parse_amdgpu_objdump_disasm(disasm: &str) -> BTreeMap<String, RocmDisasmKernel> {
    let mut out: BTreeMap<String, RocmDisasmKernel> = BTreeMap::new();
    let mut current: Option<String> = None;

    for line in disasm.lines() {
        if let Some(sym) = parse_objdump_kernel_header(line) {
            out.entry(sym.clone()).or_default();
            current = Some(sym);
            continue;
        }
        let Some(ref sym) = current else {
            continue;
        };
        let Some((addr_hex, instr)) = parse_objdump_instruction_line(line) else {
            continue;
        };
        let Some(mnemonic) = instr.split_whitespace().next() else {
            continue;
        };
        let mnem = mnemonic.to_ascii_lowercase();
        let entry = out.entry(sym.clone()).or_default();
        entry.mix.total_instrs += 1;

        if mnem.starts_with("scratch_load") {
            entry.mix.local_loads += 1;
            entry.local_mem_sites.push(LocalMemSite {
                addr_hex,
                instruction: instr,
            });
        } else if mnem.starts_with("scratch_store") {
            entry.mix.local_stores += 1;
            entry.local_mem_sites.push(LocalMemSite {
                addr_hex,
                instruction: instr,
            });
        } else if mnem.starts_with("global_load")
            || mnem.starts_with("flat_load")
            || mnem.starts_with("buffer_load")
        {
            entry.mix.global_loads += 1;
        } else if mnem.starts_with("global_store")
            || mnem.starts_with("flat_store")
            || mnem.starts_with("buffer_store")
        {
            entry.mix.global_stores += 1;
        } else if mnem.starts_with("ds_load") || mnem.starts_with("ds_read") {
            entry.mix.shared_loads += 1;
        } else if mnem.starts_with("ds_store") || mnem.starts_with("ds_write") {
            entry.mix.shared_stores += 1;
        } else if mnem.starts_with("v_wmma_") || mnem.starts_with("v_mfma_") {
            entry.mix.tensor_core_ops += 1;
        } else if mnem.starts_with("v_dot4_") || mnem.starts_with("v_dot2_") {
            entry.mix.dp4a_ops += 1;
        } else if mnem.starts_with("s_barrier") {
            entry.mix.barrier_ops += 1;
        }
    }
    out
}

// ================================================================================================
// Part 5: Audit Policy Enforcement & High-Level Entry Points
// ================================================================================================

/// Evaluates [`AuditPolicy`] against parsed AMDGPU kernel metadata and optional `llvm-objdump`
/// disassembly, returning a unified [`RocmAuditOutput`].
#[must_use]
#[expect(
    clippy::too_many_lines,
    reason = "Evaluates all AMDGPU spill, stack, VGPR, LDS, and scratch-op policy rules per kernel."
)]
pub fn audit_rocm_metadata(
    kernels: &[RocmKernelMetadata],
    disasm: Option<&BTreeMap<String, RocmDisasmKernel>>,
    policy: &AuditPolicy,
) -> RocmAuditOutput {
    let mut sass_kernels = Vec::with_capacity(kernels.len());
    let mut all_violations = Vec::new();
    let mut notes = Vec::new();
    let mut agg = PtxasStats::default();

    for meta in kernels {
        let stats = meta.to_ptxas_stats();
        agg.registers = agg.registers.max(stats.registers);
        agg.smem_bytes = agg.smem_bytes.max(stats.smem_bytes);
        agg.stack_frame_bytes = agg.stack_frame_bytes.max(stats.stack_frame_bytes);
        agg.spill_stores_bytes = agg.spill_stores_bytes.max(stats.spill_stores_bytes);
        agg.spill_loads_bytes = agg.spill_loads_bytes.max(stats.spill_loads_bytes);

        let dis = disasm.and_then(|d| d.get(&meta.name));
        let mix = dis.map_or_else(InstructionMix::default, |d| d.mix);
        let local_mem_sites = dis.map_or_else(Vec::new, |d| d.local_mem_sites.clone());

        let mut violations = Vec::new();
        let total_spill_bytes = stats
            .spill_stores_bytes
            .saturating_add(stats.spill_loads_bytes);
        if total_spill_bytes > policy.max_spill_bytes {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "rocm".to_owned(),
                kernel: meta.name.clone(),
                location: None,
                message: format!(
                    "AMDGPU metadata reported {total_spill_bytes}B spills (vgpr_spill={}, sgpr_spill={}) > limit {}B",
                    meta.vgpr_spill_count, meta.sgpr_spill_count, policy.max_spill_bytes
                ),
            });
        }
        if meta.private_segment_fixed_size > policy.max_stack_frame_bytes {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "rocm".to_owned(),
                kernel: meta.name.clone(),
                location: None,
                message: format!(
                    "AMDGPU private_segment_fixed_size={}B (scratch/stack) > limit {}B",
                    meta.private_segment_fixed_size, policy.max_stack_frame_bytes
                ),
            });
        }
        if meta.uses_dynamic_stack && policy.max_stack_frame_bytes == 0 {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterSpill,
                stage: "rocm".to_owned(),
                kernel: meta.name.clone(),
                location: None,
                message: "AMDGPU kernel enables dynamic scratch stack (.uses_dynamic_stack=true)"
                    .to_owned(),
            });
        }
        if policy.forbid_local_mem_ops && !local_mem_sites.is_empty() {
            for site in &local_mem_sites {
                violations.push(AuditViolation {
                    kind: ViolationKind::LocalMemoryOp,
                    stage: "rocm".to_owned(),
                    kernel: meta.name.clone(),
                    location: Some(site.addr_hex.clone()),
                    message: format!("AMDGPU scratch spill op: `{}`", site.instruction),
                });
            }
        }
        if let Some(max_regs) = policy.max_registers
            && meta.vgpr_count > max_regs
        {
            violations.push(AuditViolation {
                kind: ViolationKind::RegisterLimit,
                stage: "rocm".to_owned(),
                kernel: meta.name.clone(),
                location: None,
                message: format!("VGPR count {} > policy limit {max_regs}", meta.vgpr_count),
            });
        }
        if let Some(max_smem) = policy.max_smem_bytes
            && meta.group_segment_fixed_size > max_smem
        {
            violations.push(AuditViolation {
                kind: ViolationKind::SmemLimit,
                stage: "rocm".to_owned(),
                kernel: meta.name.clone(),
                location: None,
                message: format!(
                    "LDS group_segment_fixed_size={}B > policy limit {max_smem}B",
                    meta.group_segment_fixed_size
                ),
            });
        }

        notes.push(format!(
            "rocm: {} vgpr={} sgpr={} agpr={} lds={}B scratch={}B vgpr_spill={} sgpr_spill={} wave={}",
            meta.name,
            meta.vgpr_count,
            meta.sgpr_count,
            meta.agpr_count,
            meta.group_segment_fixed_size,
            meta.private_segment_fixed_size,
            meta.vgpr_spill_count,
            meta.sgpr_spill_count,
            meta.wavefront_size,
        ));

        all_violations.extend(violations.iter().cloned());
        sass_kernels.push(SassKernelAudit {
            name: meta.name.clone(),
            registers: meta.vgpr_count,
            frame_size_bytes: meta.private_segment_fixed_size,
            local_bytes: meta.private_segment_fixed_size,
            has_abi_call_frame: false,
            spill_stores_bytes: stats.spill_stores_bytes,
            spill_loads_bytes: stats.spill_loads_bytes,
            smem_bytes: meta.group_segment_fixed_size,
            param_base: 0,
            has_pdl_wait: false,
            mix,
            local_mem_sites,
            pre_wait_loads: Vec::new(),
            bad_nc_loads: Vec::new(),
            violations,
        });
    }

    let sass_passed = sass_kernels.iter().all(|k| k.violations.is_empty());
    let passed = all_violations.is_empty();
    let report = CombinedAuditReport {
        ptx: None,
        sass: Some(SassAuditReport {
            kernels: sass_kernels,
            passed: sass_passed,
        }),
        violations: all_violations,
        notes,
        passed,
    };

    RocmAuditOutput {
        report,
        kernels: kernels.to_vec(),
        ptxas: agg,
    }
}

/// Audits raw `.hsaco` ELF64 bytes purely in Rust (zero external tools required).
pub fn audit_hsaco_bytes(
    hsaco: &[u8],
    policy: &AuditPolicy,
    _verbose: bool,
) -> anyhow::Result<RocmAuditOutput> {
    let kernels = parse_hsaco_metadata(hsaco)?;
    ensure!(
        !kernels.is_empty(),
        "no AMDGPU kernel metadata found in .hsaco ELF .note section"
    );
    Ok(audit_rocm_metadata(&kernels, None, policy))
}

/// Audits an on-disk `.hsaco` binary using pure-Rust ELF64 `.note` parsing (with `llvm-readelf`
/// fallback) and optional `llvm-objdump` scratch spill pinpointing when spills occur or `verbose`
/// is set.
pub fn audit_hsaco_file(
    hsaco_path: &Path,
    policy: &AuditPolicy,
    verbose: bool,
) -> anyhow::Result<RocmAuditOutput> {
    let bytes = fs::read(hsaco_path)
        .with_context(|| format!("failed to read .hsaco file {}", hsaco_path.display()))?;
    let mut kernels = match parse_hsaco_metadata(&bytes) {
        Ok(k) if !k.is_empty() => k,
        native_err => {
            if let Some(readelf) = find_llvm_readelf() {
                let out = Command::new(&readelf)
                    .args(["--notes"])
                    .arg(hsaco_path)
                    .output()
                    .with_context(|| format!("failed to invoke {}", readelf.display()))?;
                ensure!(
                    out.status.success(),
                    "llvm-readelf --notes failed ({}): {}",
                    out.status,
                    String::from_utf8_lossy(&out.stderr)
                );
                let parsed = parse_llvm_readelf_notes(&String::from_utf8_lossy(&out.stdout));
                ensure!(
                    !parsed.is_empty(),
                    "no AMDGPU kernel metadata found in {} via llvm-readelf --notes",
                    hsaco_path.display()
                );
                parsed
            } else {
                return Err(match native_err {
                    Ok(_) => anyhow::anyhow!(
                        "no AMDGPU kernel metadata found in {} (and llvm-readelf not installed)",
                        hsaco_path.display()
                    ),
                    Err(e) => e,
                });
            }
        }
    };
    kernels.sort_by(|a, b| a.name.cmp(&b.name));

    let want_disasm = verbose
        || kernels
            .iter()
            .any(RocmKernelMetadata::has_spills_or_scratch);
    let mut extra_note: Option<String> = None;
    let disasm = if want_disasm {
        if let Some(objdump) = find_llvm_objdump() {
            match Command::new(&objdump).args(["-d"]).arg(hsaco_path).output() {
                Ok(out) if out.status.success() => Some(parse_amdgpu_objdump_disasm(
                    &String::from_utf8_lossy(&out.stdout),
                )),
                Ok(out) => {
                    extra_note = Some(format!(
                        "llvm-objdump -d exited with {} (skipped scratch PC pinpointing)",
                        out.status
                    ));
                    None
                }
                Err(e) => {
                    extra_note = Some(format!(
                        "llvm-objdump invocation failed ({e}); skipped scratch PC pinpointing"
                    ));
                    None
                }
            }
        } else {
            extra_note = Some(
                "llvm-objdump not found; scratch instruction PC pinpointing skipped (metadata spill audit still enforced)"
                    .to_owned(),
            );
            None
        }
    } else {
        None
    };

    let mut out = audit_rocm_metadata(&kernels, disasm.as_ref(), policy);
    if let Some(note) = extra_note {
        out.report.notes.push(note);
    }
    Ok(out)
}

/// Compiles HIP C++ source to a cached `.hsaco` and runs the full ROCm ELF note + ISA spill audit.
pub fn audit_rocm_hip_source(
    cache: &KernelCache,
    hip_source: &str,
    arch: TargetArch,
    include_dirs: &[PathBuf],
    extra_flags: &[String],
    policy: &AuditPolicy,
    verbose: bool,
) -> anyhow::Result<(CompiledRocmArtifacts, RocmAuditOutput)> {
    let artifacts = compile_rocm_jit_pipeline(cache, hip_source, arch, include_dirs, extra_flags)?;
    let audit = audit_hsaco_file(&artifacts.hsaco_path, policy, verbose)?;
    Ok((artifacts, audit))
}

/// Recursively discovers all `.hip` and `.hsaco` files under `dir` in deterministic sorted order.
pub fn discover_rocm_sources(
    dir: &Path,
    config: Option<&AuditConfig>,
) -> anyhow::Result<Vec<PathBuf>> {
    if !dir.is_dir() {
        bail!("audit directory does not exist: {}", dir.display());
    }
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(cur) = stack.pop() {
        let entries = fs::read_dir(&cur)
            .with_context(|| format!("failed to read directory {}", cur.display()))?;
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && matches!(
                        name,
                        ".git" | "target" | ".pixi" | "node_modules" | "__pycache__"
                    )
                {
                    continue;
                }
                stack.push(path);
            } else if path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("hip") || e.eq_ignore_ascii_case("hsaco"))
            {
                if config.is_some_and(|cfg| cfg.is_file_excluded(&path)) {
                    continue;
                }
                out.push(path);
            }
        }
    }
    out.sort();
    Ok(out)
}

// ================================================================================================
// Unit Tests (zero external ROCm tools required — runs offline on macOS & Linux)
// ================================================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn mp_str(out: &mut Vec<u8>, s: &str) {
        let bytes = s.as_bytes();
        if bytes.len() <= 31 {
            out.push(0xa0 | (bytes.len() as u8));
        } else {
            out.push(0xd9);
            out.push(bytes.len() as u8);
        }
        out.extend_from_slice(bytes);
    }

    fn mp_uint(out: &mut Vec<u8>, v: u64) {
        if v <= 127 {
            out.push(v as u8);
        } else if let Ok(b) = u8::try_from(v) {
            out.push(0xcc);
            out.push(b);
        } else if let Ok(w) = u16::try_from(v) {
            out.push(0xcd);
            out.extend_from_slice(&w.to_be_bytes());
        } else {
            out.push(0xce);
            out.extend_from_slice(&(v as u32).to_be_bytes());
        }
    }

    fn mp_bool(out: &mut Vec<u8>, b: bool) {
        out.push(if b { 0xc3 } else { 0xc2 });
    }

    fn encode_amdhsa_msgpack(kernels: &[RocmKernelMetadata]) -> Vec<u8> {
        let mut buf = Vec::new();
        // Top-level map with 2 entries: amdhsa.version, amdhsa.kernels
        buf.push(0x82);
        mp_str(&mut buf, "amdhsa.version");
        buf.push(0x92);
        mp_uint(&mut buf, 1);
        mp_uint(&mut buf, 2);

        mp_str(&mut buf, "amdhsa.kernels");
        buf.push(0x90 | (kernels.len() as u8));
        for k in kernels {
            buf.push(0x8a); // 10 fields
            mp_str(&mut buf, ".name");
            mp_str(&mut buf, &k.name);
            mp_str(&mut buf, ".vgpr_count");
            mp_uint(&mut buf, u64::from(k.vgpr_count));
            mp_str(&mut buf, ".sgpr_count");
            mp_uint(&mut buf, u64::from(k.sgpr_count));
            mp_str(&mut buf, ".agpr_count");
            mp_uint(&mut buf, u64::from(k.agpr_count));
            mp_str(&mut buf, ".group_segment_fixed_size");
            mp_uint(&mut buf, k.group_segment_fixed_size as u64);
            mp_str(&mut buf, ".private_segment_fixed_size");
            mp_uint(&mut buf, u64::from(k.private_segment_fixed_size));
            mp_str(&mut buf, ".vgpr_spill_count");
            mp_uint(&mut buf, u64::from(k.vgpr_spill_count));
            mp_str(&mut buf, ".sgpr_spill_count");
            mp_uint(&mut buf, u64::from(k.sgpr_spill_count));
            mp_str(&mut buf, ".wavefront_size");
            mp_uint(&mut buf, u64::from(k.wavefront_size));
            mp_str(&mut buf, ".uses_dynamic_stack");
            mp_bool(&mut buf, k.uses_dynamic_stack);
        }
        buf
    }

    fn build_synthetic_hsaco_elf(
        kernels: &[RocmKernelMetadata],
        use_program_header_only: bool,
    ) -> Vec<u8> {
        let desc = encode_amdhsa_msgpack(kernels);
        let name = b"AMDGPU\0";
        let mut note = Vec::new();
        note.extend_from_slice(&(name.len() as u32).to_le_bytes());
        note.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        note.extend_from_slice(&NT_AMDGPU_METADATA.to_le_bytes());
        note.extend_from_slice(name);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }
        note.extend_from_slice(&desc);
        while !note.len().is_multiple_of(4) {
            note.push(0);
        }

        let mut elf = vec![0u8; 64];
        elf[0..4].copy_from_slice(&ELF_MAGIC);
        elf[4] = ELFCLASS64;
        elf[5] = ELFDATA2LSB;
        elf[6] = 1; // EV_CURRENT
        elf[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        elf[18..20].copy_from_slice(&224u16.to_le_bytes()); // EM_AMDGPU
        elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize

        let note_offset = 64usize;
        elf.extend_from_slice(&note);
        let table_offset = elf.len();

        if use_program_header_only {
            elf[32..40].copy_from_slice(&(table_offset as u64).to_le_bytes()); // e_phoff
            elf[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
            elf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

            let mut phdr = vec![0u8; 56];
            phdr[0..4].copy_from_slice(&PT_NOTE.to_le_bytes());
            phdr[8..16].copy_from_slice(&(note_offset as u64).to_le_bytes());
            phdr[32..40].copy_from_slice(&(note.len() as u64).to_le_bytes());
            phdr[40..48].copy_from_slice(&(note.len() as u64).to_le_bytes());
            elf.extend_from_slice(&phdr);
        } else {
            elf[40..48].copy_from_slice(&(table_offset as u64).to_le_bytes()); // e_shoff
            elf[58..60].copy_from_slice(&64u16.to_le_bytes()); // e_shentsize
            elf[60..62].copy_from_slice(&1u16.to_le_bytes()); // e_shnum

            let mut shdr = vec![0u8; 64];
            shdr[4..8].copy_from_slice(&SHT_NOTE.to_le_bytes());
            shdr[24..32].copy_from_slice(&(note_offset as u64).to_le_bytes());
            shdr[32..40].copy_from_slice(&(note.len() as u64).to_le_bytes());
            elf.extend_from_slice(&shdr);
        }
        elf
    }

    #[test]
    fn pure_rust_hsaco_elf_note_msgpack_parser_passes_clean_kernel() {
        let meta = RocmKernelMetadata {
            name: "siphon_rmsnorm_f32".to_owned(),
            vgpr_count: 48,
            sgpr_count: 32,
            agpr_count: 0,
            group_segment_fixed_size: 4096,
            private_segment_fixed_size: 0,
            vgpr_spill_count: 0,
            sgpr_spill_count: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: None,
            uses_dynamic_stack: false,
        };
        let elf = build_synthetic_hsaco_elf(std::slice::from_ref(&meta), false);
        let parsed = parse_hsaco_metadata(&elf).expect("parse ELF64 SHT_NOTE");
        assert_eq!(parsed, vec![meta]);

        let policy = AuditPolicy::default();
        let out = audit_hsaco_bytes(&elf, &policy, false).expect("audit clean hsaco");
        assert!(out.report.passed);
        assert_eq!(out.report.violations.len(), 0);
        assert_eq!(out.ptxas.registers, 48);
        assert_eq!(out.ptxas.smem_bytes, 4096);
        assert_eq!(out.ptxas.stack_frame_bytes, 0);
        assert_eq!(out.ptxas.spill_stores_bytes, 0);
        assert_eq!(out.ptxas.spill_loads_bytes, 0);
        assert!(out.report.format_report(false).contains("PASS"));
        assert!(out.report.notes.iter().any(|n| n.contains("wave=32")));
    }

    #[test]
    fn pure_rust_hsaco_parser_handles_pt_note_fallback_and_spill_violations() {
        let spilled = RocmKernelMetadata {
            name: "heavy_gemv_nvfp4".to_owned(),
            vgpr_count: 192,
            sgpr_count: 64,
            agpr_count: 0,
            group_segment_fixed_size: 16_384,
            private_segment_fixed_size: 64,
            vgpr_spill_count: 8,
            sgpr_spill_count: 2,
            wavefront_size: 32,
            max_flat_workgroup_size: None,
            uses_dynamic_stack: false,
        };
        // Stripped section headers -> exercises PT_NOTE fallback.
        let elf = build_synthetic_hsaco_elf(&[spilled], true);
        let mut policy = AuditPolicy {
            max_registers: Some(128),
            ..AuditPolicy::default()
        };
        let out = audit_hsaco_bytes(&elf, &policy, false).expect("audit spilled hsaco");
        assert!(!out.report.passed);
        assert_eq!(out.ptxas.registers, 192);
        assert_eq!(out.ptxas.stack_frame_bytes, 64);
        assert_eq!(out.ptxas.spill_stores_bytes, 40);
        assert_eq!(out.ptxas.spill_loads_bytes, 40);
        assert!(
            out.report
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::RegisterSpill)
        );
        assert!(
            out.report
                .violations
                .iter()
                .any(|v| v.kind == ViolationKind::RegisterLimit)
        );

        // Relaxing policy caps allows the kernel to pass.
        policy.max_spill_bytes = 80;
        policy.max_stack_frame_bytes = 64;
        policy.max_registers = Some(256);
        let relaxed = audit_hsaco_bytes(&elf, &policy, false).expect("audit relaxed");
        assert!(relaxed.report.passed);
    }

    #[test]
    fn parse_llvm_readelf_notes_handles_multi_kernel_yaml_with_nested_args() {
        let sample = r"
Displaying notes found in: .note
  Owner                Data size        Description
  AMDGPU               0x00000200       NT_AMDGPU_METADATA (AMDGPU Metadata)
    AMDGPU Metadata:
        ---
        amdhsa.kernels:
          - .args:
              - .name:           x
                .offset:         0
                .size:           8
                .value_kind:     global_buffer
              - .name:           out
                .offset:         8
                .size:           8
                .value_kind:     global_buffer
            .group_segment_fixed_size: 4096
            .max_flat_workgroup_size: 256
            .name:           siphon_rmsnorm_f32
            .private_segment_fixed_size: 0
            .sgpr_count:     28
            .sgpr_spill_count: 0
            .symbol:         siphon_rmsnorm_f32.kd
            .uses_dynamic_stack: false
            .vgpr_count:     36
            .vgpr_spill_count: 0
            .wavefront_size: 32
          - .group_segment_fixed_size: 8192
            .name:           siphon_gemv_spilled
            .private_segment_fixed_size: 32
            .sgpr_count:     40
            .sgpr_spill_count: 1
            .vgpr_count:     144
            .vgpr_spill_count: 4
            .wavefront_size: 32
        amdhsa.version:
          - 1
          - 2
        ...
";
        let kernels = parse_llvm_readelf_notes(sample);
        assert_eq!(kernels.len(), 2);
        assert_eq!(kernels[0].name, "siphon_rmsnorm_f32");
        assert_eq!(kernels[0].vgpr_count, 36);
        assert_eq!(kernels[0].sgpr_count, 28);
        assert_eq!(kernels[0].group_segment_fixed_size, 4096);
        assert_eq!(kernels[0].max_flat_workgroup_size, Some(256));
        assert!(!kernels[0].has_spills_or_scratch());

        assert_eq!(kernels[1].name, "siphon_gemv_spilled");
        assert_eq!(kernels[1].vgpr_count, 144);
        assert_eq!(kernels[1].private_segment_fixed_size, 32);
        assert_eq!(kernels[1].vgpr_spill_count, 4);
        assert_eq!(kernels[1].sgpr_spill_count, 1);
        assert!(kernels[1].has_spills_or_scratch());
    }

    #[test]
    fn parse_amdgpu_objdump_disasm_pinpoints_scratch_spill_pcs() {
        let disasm = r"
Disassembly of section .text:

0000000000001000 <siphon_gemv_spilled>:
        s_load_b64 s[0:1], s[4:5], 0x0                  // 000000001000: F4040002 F8000000
        global_load_b128 v[0:3], v4, s[0:1]             // 000000001008: DC700000 007F0004
        ds_store_b32 v5, v0                             // 000000001010: D8340000 00000005
        s_barrier_signal -1                             // 000000001018: BF8AFFFF
        v_wmma_f32_16x16x16_bf16 v[8:15], v[0:7], v[0:7], v[8:15] // 00000000101c: CC400008
        scratch_store_b32 off, v0, s32 offset:4         // 000000001024: ED780000 00000004
        scratch_load_b32 v0, off, s32 offset:4          // 000000001048: ED500000 00000004
        s_endpgm                                        // 000000001050: BFB00000
";
        let parsed = parse_amdgpu_objdump_disasm(disasm);
        let k = parsed
            .get("siphon_gemv_spilled")
            .expect("disassembled kernel present");
        assert_eq!(k.mix.total_instrs, 8);
        assert_eq!(k.mix.global_loads, 1);
        assert_eq!(k.mix.shared_stores, 1);
        assert_eq!(k.mix.barrier_ops, 1);
        assert_eq!(k.mix.tensor_core_ops, 1);
        assert_eq!(k.mix.local_stores, 1);
        assert_eq!(k.mix.local_loads, 1);
        assert_eq!(k.local_mem_sites.len(), 2);
        assert_eq!(k.local_mem_sites[0].addr_hex, "0x00001024");
        assert!(
            k.local_mem_sites[0]
                .instruction
                .starts_with("scratch_store_b32")
        );
        assert_eq!(k.local_mem_sites[1].addr_hex, "0x00001048");
        assert!(
            k.local_mem_sites[1]
                .instruction
                .starts_with("scratch_load_b32")
        );

        let meta = RocmKernelMetadata {
            name: "siphon_gemv_spilled".to_owned(),
            vgpr_count: 144,
            sgpr_count: 40,
            agpr_count: 0,
            group_segment_fixed_size: 8192,
            private_segment_fixed_size: 32,
            vgpr_spill_count: 4,
            sgpr_spill_count: 0,
            wavefront_size: 32,
            max_flat_workgroup_size: None,
            uses_dynamic_stack: false,
        };
        let audited = audit_rocm_metadata(&[meta], Some(&parsed), &AuditPolicy::default());
        assert!(!audited.report.passed);
        assert!(audited.report.violations.iter().any(|v| {
            v.kind == ViolationKind::LocalMemoryOp && v.location.as_deref() == Some("0x00001024")
        }));
        let verbose_text = audited.report.format_report(true);
        assert!(verbose_text.contains("0x00001024"));
        assert!(verbose_text.contains("0x00001048"));
    }
}
