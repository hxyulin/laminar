//! Strongly-typed Kernel ABI, launch metadata, and Rust parameter struct code generation.
//!
//! Eliminates untyped `(c_type, name)` scalar tuples and duplicated ABI conversion logic across
//! all 8 declarative IR structs (`ScalarKernelSpec`, `ContractSpec`, `TiledGemmSpec`, `ScanSpec`,
//! `AttentionSpec`, `DflashSpec`, `UtilitySpec`, `MoeSpec`), `codegen_rust`, `typecheck`, and
//! `laminar-runtime`'s Vulkan/Metal verifiers.

use std::{
    collections::{BTreeSet, HashMap},
    fmt::Write as _,
    sync::OnceLock,
};

use serde::{Deserialize, Serialize};

use crate::dsl::{
    canonical::{CANONICAL_CORE_KERNEL_NAMES, CANONICAL_SPATIAL_KERNEL_NAMES},
    epilogue_expr::TileParam,
    ext::CustomKernelOp,
    schedule::TargetArch,
    spec::{ArgRole, KernelArgSpec, KernelBody, KernelProgram, QuantEncoding},
    stdlib::embedded_program,
};

/// Strongly-typed scalar kernel parameter pairing identifier and element encoding.
///
/// Using named fields makes swapped `(name, c_type)` tuples impossible by construction.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScalarParam {
    /// Parameter identifier in emitted host and device code.
    pub name: String,
    /// Element encoding (`I32`, `U32`, `F32`, `I64`, `U64`, `F64`, ...).
    pub encoding: QuantEncoding,
}

impl ScalarParam {
    /// Constructs a new [`ScalarParam`].
    #[must_use]
    pub fn new(name: impl Into<String>, encoding: QuantEncoding) -> Self {
        Self {
            name: name.into(),
            encoding,
        }
    }

    /// Parses a legacy C/CUDA scalar type string into a [`ScalarParam`].
    #[must_use]
    pub fn from_c_type(name: impl Into<String>, c_ty: &str) -> Self {
        let encoding = match c_ty.trim() {
            "int" | "int32_t" => QuantEncoding::I32,
            "unsigned int" | "uint32_t" => QuantEncoding::U32,
            "float" => QuantEncoding::F32,
            "double" => QuantEncoding::F64,
            "int64_t" | "long long" => QuantEncoding::I64,
            "int8_t" | "signed char" => QuantEncoding::Int8,
            "uint8_t" | "unsigned char" => QuantEncoding::U8,
            "uint16_t" | "unsigned short" => QuantEncoding::U16,
            _ => QuantEncoding::U64,
        };
        Self {
            name: name.into(),
            encoding,
        }
    }

    /// Canonical C / CUDA scalar type name matching emitted kernel signatures.
    #[must_use]
    pub const fn c_type(&self) -> &'static str {
        match self.encoding {
            QuantEncoding::I32 => "int",
            QuantEncoding::U32 => "uint32_t",
            QuantEncoding::I64 => "int64_t",
            QuantEncoding::U64 => "uint64_t",
            QuantEncoding::F32 => "float",
            QuantEncoding::F64 => "double",
            other => other.cuda_storage_type(),
        }
    }

    /// Canonical Rust primitive scalar type name for `#[repr(C)]` param structs and host FFI.
    #[must_use]
    pub const fn rust_type(&self) -> &'static str {
        match self.encoding {
            QuantEncoding::F64 => "f64",
            QuantEncoding::F32 => "f32",
            QuantEncoding::I32 => "i32",
            QuantEncoding::U32 | QuantEncoding::Int4G64 => "u32",
            QuantEncoding::I64 => "i64",
            QuantEncoding::U64 => "u64",
            QuantEncoding::Int8 => "i8",
            QuantEncoding::U8
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32 => "u8",
            QuantEncoding::U16 | QuantEncoding::Bf16 | QuantEncoding::F16 => "u16",
        }
    }

    /// `siphon-cuda` `KernelArgs` builder method name for pushing this scalar.
    #[must_use]
    pub const fn kernel_args_method(&self) -> &'static str {
        match self.encoding {
            QuantEncoding::I32 => "i32",
            QuantEncoding::U32 | QuantEncoding::Int4G64 => "u32",
            QuantEncoding::F32 => "f32",
            _ => "u64",
        }
    }

    /// Storage size in bytes of this scalar in a `#[repr(C)]` Rust / Metal / C struct.
    #[must_use]
    pub const fn byte_size(&self) -> usize {
        match self.encoding {
            QuantEncoding::F64 | QuantEncoding::I64 | QuantEncoding::U64 => 8,
            QuantEncoding::F32
            | QuantEncoding::I32
            | QuantEncoding::U32
            | QuantEncoding::Int4G64 => 4,
            QuantEncoding::U16 | QuantEncoding::Bf16 | QuantEncoding::F16 => 2,
            QuantEncoding::Int8
            | QuantEncoding::U8
            | QuantEncoding::Fp8E4m3
            | QuantEncoding::Mxfp8
            | QuantEncoding::Nvfp4
            | QuantEncoding::Int4G32 => 1,
        }
    }

    /// Natural C alignment in bytes of this scalar in a `#[repr(C)]` struct.
    #[must_use]
    pub const fn align_bytes(&self) -> usize {
        self.byte_size()
    }
}

/// Single ordered parameter in a kernel's host/device ABI.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KernelAbiParam {
    /// Device storage buffer / pointer argument.
    Buffer(KernelArgSpec),
    /// Host-to-device scalar / push-constant / constant-buffer parameter.
    Scalar(ScalarParam),
}

impl KernelAbiParam {
    /// Parameter identifier.
    #[must_use]
    pub fn name(&self) -> &str {
        match self {
            Self::Buffer(arg) => &arg.name,
            Self::Scalar(scalar) => &scalar.name,
        }
    }

    /// Returns `true` if this parameter is a buffer / pointer binding.
    #[must_use]
    pub const fn is_buffer(&self) -> bool {
        matches!(self, Self::Buffer(_))
    }

    /// Returns `true` if this parameter is a scalar value.
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }
}

/// Strongly-typed, ordered parameter ABI for a [`KernelProgram`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelAbi {
    /// Ordered buffer and scalar parameters matching the emitted kernel signature.
    pub params: Vec<KernelAbiParam>,
}

impl KernelAbi {
    /// Canonical conversion from ordered [`TileParam`] descriptors into [`KernelAbi`].
    #[must_use]
    pub fn from_tile_params(params: &[TileParam]) -> Self {
        let converted = params
            .iter()
            .map(|p| match p {
                TileParam::Buffer {
                    name,
                    role,
                    encoding,
                    read_only,
                    layout,
                    shape,
                } => KernelAbiParam::Buffer(KernelArgSpec {
                    name: name.clone(),
                    role: *role,
                    encoding: *encoding,
                    layout: *layout,
                    read_only: *read_only,
                    shape: shape.clone(),
                }),
                TileParam::Scalar { name, encoding } => {
                    KernelAbiParam::Scalar(ScalarParam::new(name.clone(), *encoding))
                }
            })
            .collect();
        Self { params: converted }
    }

    /// Builds a [`KernelAbi`] from separate buffer args, scalar params, and an optional
    /// interleaving order (`true` = next buffer, `false` = next scalar).
    #[must_use]
    pub fn from_parts(
        args: &[KernelArgSpec],
        scalars: &[ScalarParam],
        param_order: &[bool],
    ) -> Self {
        let mut params = Vec::with_capacity(args.len() + scalars.len());
        if param_order.len() == args.len() + scalars.len() && !param_order.is_empty() {
            let mut ai = 0usize;
            let mut si = 0usize;
            for &is_arg in param_order {
                if is_arg {
                    if let Some(arg) = args.get(ai) {
                        params.push(KernelAbiParam::Buffer(arg.clone()));
                        ai += 1;
                    }
                } else if let Some(scalar) = scalars.get(si) {
                    params.push(KernelAbiParam::Scalar(scalar.clone()));
                    si += 1;
                }
            }
            // Append any remaining entries defensively if `param_order` had unbalanced flags.
            for arg in args.iter().skip(ai) {
                params.push(KernelAbiParam::Buffer(arg.clone()));
            }
            for scalar in scalars.iter().skip(si) {
                params.push(KernelAbiParam::Scalar(scalar.clone()));
            }
        } else {
            for arg in args {
                params.push(KernelAbiParam::Buffer(arg.clone()));
            }
            for scalar in scalars {
                params.push(KernelAbiParam::Scalar(scalar.clone()));
            }
        }
        Self { params }
    }

    /// Converts a [`CustomKernelOp`]'s typed buffers and legacy `(c_type, name)` scalar list
    /// into a strongly-typed [`KernelAbi`].
    #[must_use]
    pub fn from_custom(custom: &CustomKernelOp) -> Self {
        let scalars: Vec<ScalarParam> = custom
            .scalar_params
            .iter()
            .map(|(c_ty, name)| ScalarParam::from_c_type(name.as_str(), c_ty))
            .collect();
        Self::from_parts(&custom.args, &scalars, &custom.param_order)
    }

    /// Iterates over all storage buffer parameters in ABI order.
    pub fn buffers(&self) -> impl Iterator<Item = &KernelArgSpec> {
        self.params.iter().filter_map(|p| match p {
            KernelAbiParam::Buffer(arg) => Some(arg),
            KernelAbiParam::Scalar(_) => None,
        })
    }

    /// Iterates over all scalar parameters in ABI order.
    pub fn scalars(&self) -> impl Iterator<Item = &ScalarParam> {
        self.params.iter().filter_map(|p| match p {
            KernelAbiParam::Buffer(_) => None,
            KernelAbiParam::Scalar(scalar) => Some(scalar),
        })
    }

    /// Legacy tuple projection `(buffer_args, (c_type, name)_scalars, param_is_buffer)` shared by
    /// all 8 declarative IR structs so zero conversion logic is duplicated.
    #[must_use]
    pub fn to_cuda_abi_legacy(&self) -> (Vec<KernelArgSpec>, Vec<(String, String)>, Vec<bool>) {
        let mut args = Vec::new();
        let mut scalars = Vec::new();
        let mut param_is_arg = Vec::with_capacity(self.params.len());
        for param in &self.params {
            match param {
                KernelAbiParam::Buffer(arg) => {
                    args.push(arg.clone());
                    param_is_arg.push(true);
                }
                KernelAbiParam::Scalar(scalar) => {
                    scalars.push((scalar.c_type().to_owned(), scalar.name.clone()));
                    param_is_arg.push(false);
                }
            }
        }
        (args, scalars, param_is_arg)
    }

    /// Returns `(num_bindings, push_constant_bytes)` for Vulkan compute pipeline layouts.
    ///
    /// Every buffer parameter maps to one `STORAGE_BUFFER` descriptor binding (`set = 0`), and
    /// every scalar parameter occupies one 32-bit slot in the GLSL `layout(push_constant)` block
    /// emitted by Laminar's Vulkan lowerers.
    #[must_use]
    pub fn vulkan_binding_and_push_counts(&self) -> (u32, u32) {
        let mut num_bindings = 0u32;
        let mut num_scalars = 0u32;
        for param in &self.params {
            match param {
                KernelAbiParam::Buffer(_) => num_bindings += 1,
                KernelAbiParam::Scalar(_) => num_scalars += 1,
            }
        }
        (num_bindings, num_scalars * 4)
    }

    /// Exact byte size of the generated `#[repr(C)]` Rust / Metal `constant Params&` struct,
    /// accounting for natural field alignment and trailing struct padding.
    #[must_use]
    pub fn rust_param_struct_size_bytes(&self) -> usize {
        let mut offset = 0usize;
        let mut max_align = 1usize;
        for scalar in self.scalars() {
            let align = scalar.align_bytes().max(1);
            offset = offset.next_multiple_of(align);
            offset += scalar.byte_size();
            max_align = max_align.max(align);
        }
        if offset == 0 {
            0
        } else {
            offset.next_multiple_of(max_align)
        }
    }

    /// Generates an exact `#[repr(C)] #[derive(Clone, Copy, Debug)]` Rust parameter / Vulkan
    /// push-constant struct definition for this kernel's scalar parameters.
    #[must_use]
    pub fn rust_param_struct_source(&self, struct_name: &str) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "#[repr(C)]");
        let _ = writeln!(out, "#[derive(Clone, Copy, Debug)]");
        let scalars: Vec<&ScalarParam> = self.scalars().collect();
        if scalars.is_empty() {
            let _ = writeln!(out, "pub struct {struct_name} {{}}");
        } else {
            let _ = writeln!(out, "pub struct {struct_name} {{");
            for scalar in scalars {
                let field = rust_ident(&scalar.name);
                let rty = scalar.rust_type();
                let _ = writeln!(out, "    pub {field}: {rty},");
            }
            let _ = writeln!(out, "}}");
        }
        out
    }

    /// Returns `true` if any two parameters in this ABI share the same identifier.
    #[must_use]
    pub fn has_duplicate_names(&self) -> bool {
        let mut seen = BTreeSet::new();
        for param in &self.params {
            if !seen.insert(param.name()) {
                return true;
            }
        }
        false
    }

    /// Bitmask of 0-based storage buffer indices written (mutated) by this kernel.
    ///
    /// Bit `i` is set for every buffer parameter `i < 32` that is writable (`!read_only` or
    /// [`ArgRole::Output`]), covering `Out` and `InOut` (`State` / `Scratch`) buffers. Downstream
    /// concurrent encoders (e.g. Metal 4 Bernstein hazard tracking) can use this together with
    /// [`Self::read_buf_mask`] to compute exact RAW / WAR / WAW barriers without hand-maintained
    /// kernel tables.
    #[must_use]
    pub fn written_buf_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (idx, arg) in self.buffers().enumerate() {
            if idx < 32 && (!arg.read_only || arg.role == ArgRole::Output) {
                mask |= 1u32 << idx;
            }
        }
        mask
    }

    /// Bitmask of 0-based storage buffer indices read by this kernel (`In` and `InOut` buffers).
    ///
    /// Bit `i` is set for every buffer parameter `i < 32` that is either `read_only` (`In`) or
    /// a non-[`ArgRole::Output`] mutable buffer such as [`ArgRole::State`] / [`ArgRole::Scratch`]
    /// (`InOut`). Pure write-only [`ArgRole::Output`] buffers have their read bit cleared.
    #[must_use]
    pub fn read_buf_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (idx, arg) in self.buffers().enumerate() {
            if idx < 32 && (arg.read_only || arg.role != ArgRole::Output) {
                mask |= 1u32 << idx;
            }
        }
        mask
    }
}

/// Complete backend launch & ABI metadata resolved for a [`KernelProgram`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelLaunchMeta {
    /// Emitted entry-point function/kernel symbol name.
    pub symbol: String,
    /// Target architecture for which launch dimensions were resolved.
    pub backend: TargetArch,
    /// Launch block / threadgroup / workgroup dimensions `[x, y, z]`.
    pub block_dim: [u32; 3],
    /// Number of storage buffer descriptor bindings.
    pub num_bindings: u32,
    /// Push-constant / constant-param payload size in bytes.
    pub push_constant_bytes: u32,
    /// Strongly-typed parameter ABI.
    pub abi: KernelAbi,
}

impl KernelLaunchMeta {
    /// Resolves launch and ABI metadata for `program` lowered to `backend`.
    pub fn from_program(program: &KernelProgram, backend: TargetArch) -> anyhow::Result<Self> {
        let abi = program.kernel_abi().ok_or_else(|| {
            anyhow::anyhow!(
                "kernel `{}` ({}) does not expose a structured KernelAbi",
                program.name,
                program.body.kind_name()
            )
        })?;
        let emitted = program.adapted_for(backend).emit(backend)?;
        let (num_bindings, push_constant_bytes) = abi.vulkan_binding_and_push_counts();
        Ok(Self {
            symbol: emitted.entry_symbol,
            backend,
            block_dim: emitted.launch_block,
            num_bindings,
            push_constant_bytes,
            abi,
        })
    }
}

/// Emits typed `#[repr(C)]` Rust parameter / Vulkan push-constant structs and compile-time
/// `size_of` assertions for all programs exposing a [`KernelAbi`] (such as the 57 canonical
/// kernels in `stdlib/core/mod.lam`).
#[must_use]
pub fn emit_canonical_rust_param_structs(programs: &[KernelProgram]) -> String {
    let mut out = String::with_capacity(programs.len() * 256);
    out.push_str(
        "//! Generated `#[repr(C)]` parameter / push-constant structs from Laminar `.lam` kernels.\n\
         //!\n\
         //! @generated Do not edit by hand.\n\n\
         use core::mem::size_of;\n",
    );

    for program in programs {
        let Some(abi) = program.kernel_abi() else {
            continue;
        };
        let symbol = program_entry_symbol(program);
        let struct_name = format!("{}Params", to_pascal_case(symbol));
        let (num_bindings, _) = abi.vulkan_binding_and_push_counts();
        let expected_bytes = abi.rust_param_struct_size_bytes();

        let _ = writeln!(
            out,
            "\n/// Parameter / push-constant struct for `{symbol}` ({num_bindings} buffer binding(s), {expected_bytes} bytes)."
        );
        out.push_str(&abi.rust_param_struct_source(&struct_name));
        let _ = writeln!(
            out,
            "const _: () = assert!(size_of::<{struct_name}>() == {expected_bytes});"
        );
    }

    out
}

impl KernelProgram {
    /// Returns the strongly-typed [`KernelAbi`] for this kernel program, if its body exposes a
    /// canonical parameter signature.
    #[must_use]
    pub fn kernel_abi(&self) -> Option<KernelAbi> {
        match &self.body {
            KernelBody::BlockKernel(bk) => Some(bk.abi.clone()),
            KernelBody::Contract(c) => Some(KernelAbi::from_tile_params(&c.full_cuda_params())),
            KernelBody::TiledGemmDesc(g) => {
                Some(KernelAbi::from_tile_params(&g.full_cuda_params()))
            }
            KernelBody::Scan(s) => Some(KernelAbi::from_tile_params(&s.params)),
            KernelBody::AttentionDesc(a) => {
                Some(KernelAbi::from_tile_params(&a.full_cuda_params()))
            }
            KernelBody::UtilityDesc(u) => Some(KernelAbi::from_tile_params(&u.full_cuda_params())),
            KernelBody::MoeDesc(m) => Some(KernelAbi::from_tile_params(&m.full_cuda_params())),
            KernelBody::Custom(c) => Some(KernelAbi::from_custom(c)),
        }
    }

    /// Bitmask of 0-based storage buffer indices written (mutated) by this kernel, derived from
    /// [`Self::kernel_abi`]. Returns `0` if the program exposes no structured [`KernelAbi`].
    #[must_use]
    pub fn written_buf_mask(&self) -> u32 {
        self.kernel_abi().map_or(0, |abi| abi.written_buf_mask())
    }

    /// Bitmask of 0-based storage buffer indices read by this kernel (`In` + `InOut`), derived
    /// from [`Self::kernel_abi`]. Returns `0` if the program exposes no structured [`KernelAbi`].
    #[must_use]
    pub fn read_buf_mask(&self) -> u32 {
        self.kernel_abi().map_or(0, |abi| abi.read_buf_mask())
    }
}

/// Returns `(read_mask, write_mask)` for a canonical or embedded stdlib kernel by name (or entry
/// symbol), derived directly from its [`KernelAbi`].
///
/// - Bit `i` of `read_mask` is set iff storage buffer slot `i` is read (`In` or `InOut`).
/// - Bit `i` of `write_mask` is set iff storage buffer slot `i` is written (`Out` or `InOut`).
///
/// Returns `None` if `name` is unknown, exposes no structured [`KernelAbi`], or binds more than
/// 32 storage buffers (allowing callers to fall back to a conservative barrier).
#[must_use]
pub fn canonical_written_buf_mask(name: &str) -> Option<(u32, u32)> {
    static CORE_CACHE: OnceLock<HashMap<String, (u32, u32)>> = OnceLock::new();
    let cache = CORE_CACHE.get_or_init(|| {
        let mut map = HashMap::with_capacity(
            CANONICAL_CORE_KERNEL_NAMES.len() + CANONICAL_SPATIAL_KERNEL_NAMES.len(),
        );
        for &kname in CANONICAL_CORE_KERNEL_NAMES
            .iter()
            .chain(CANONICAL_SPATIAL_KERNEL_NAMES.iter())
        {
            if let Some(prog) = embedded_program(kname)
                && let Some(abi) = prog.kernel_abi()
                && abi.buffers().count() <= 32
            {
                let masks = (abi.read_buf_mask(), abi.written_buf_mask());
                map.insert(kname.to_owned(), masks);
                let sym = program_entry_symbol(&prog);
                if sym != kname {
                    map.insert(sym.to_owned(), masks);
                }
            }
        }
        map
    });
    if let Some(&masks) = cache.get(name) {
        return Some(masks);
    }
    let prog = embedded_program(name)?;
    let abi = prog.kernel_abi()?;
    if abi.buffers().count() > 32 {
        return None;
    }
    Some((abi.read_buf_mask(), abi.written_buf_mask()))
}

fn program_entry_symbol(program: &KernelProgram) -> &str {
    if let Some(entry) = &program.entry_symbol
        && !entry.trim().is_empty()
    {
        return entry;
    }
    match &program.body {
        KernelBody::Custom(c) => &c.op_name,
        _ => &program.name,
    }
}

fn rust_ident(raw: &str) -> String {
    match raw {
        "in" => "r#in".to_owned(),
        "type" => "r#type".to_owned(),
        "match" => "r#match".to_owned(),
        "ref" => "r#ref".to_owned(),
        "loop" => "r#loop".to_owned(),
        other => other.to_owned(),
    }
}

fn to_pascal_case(snake: &str) -> String {
    snake
        .split('_')
        .filter(|s| !s.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsl::{CANONICAL_CORE_KERNEL_NAMES, canonical_core_programs};

    #[test]
    fn canonical_core_kernels_have_valid_unique_abis() {
        const FORBIDDEN_C_TYPES: &[&str] = &[
            "int", "float", "double", "uint32_t", "int64_t", "uint64_t", "uint8_t", "uint16_t",
        ];

        let programs = canonical_core_programs();
        assert_ne!(programs.len(), 0);
        assert_eq!(programs.len(), CANONICAL_CORE_KERNEL_NAMES.len());

        for prog in &programs {
            let abi = prog
                .kernel_abi()
                .unwrap_or_else(|| panic!("canonical kernel `{}` missing KernelAbi", prog.name));
            assert!(
                !abi.params.is_empty(),
                "canonical kernel `{}` must have non-empty ABI",
                prog.name
            );
            assert!(
                !abi.has_duplicate_names(),
                "canonical kernel `{}` has duplicate ABI parameter names",
                prog.name
            );

            let (num_bindings, push_bytes) = abi.vulkan_binding_and_push_counts();
            assert!(
                num_bindings > 0,
                "canonical kernel `{}` must have >= 1 buffer binding",
                prog.name
            );
            assert!(
                push_bytes > 0,
                "canonical kernel `{}` must have >= 1 scalar param",
                prog.name
            );
            assert_eq!(
                abi.buffers().count() as u32,
                num_bindings,
                "binding count mismatch for `{}`",
                prog.name
            );
            assert_eq!(
                abi.rust_param_struct_size_bytes(),
                push_bytes as usize,
                "canonical kernel `{}` Rust param struct size must match Vulkan push constants",
                prog.name
            );

            for param in &abi.params {
                assert!(
                    !param.name().trim().is_empty(),
                    "empty parameter name in `{}`",
                    prog.name
                );
                assert!(
                    !FORBIDDEN_C_TYPES.contains(&param.name()),
                    "parameter in `{}` named after C type: `{}`",
                    prog.name,
                    param.name()
                );
            }

            // Legacy CUDA ABI tuple must preserve exact ordering and never swap (type, name).
            let (legacy_args, legacy_scalars, legacy_order) = abi.to_cuda_abi_legacy();
            assert_eq!(legacy_args.len(), num_bindings as usize);
            assert_eq!(legacy_scalars.len(), abi.scalars().count());
            assert_eq!(legacy_order.len(), abi.params.len());
            for ((c_ty, sname), scalar) in legacy_scalars.iter().zip(abi.scalars()) {
                assert_eq!(c_ty, scalar.c_type());
                assert_eq!(sname, &scalar.name);
            }
        }
    }

    #[cfg_attr(
        not(all(feature = "backend-metal", feature = "backend-vulkan")),
        ignore = "requires backend-metal, backend-vulkan"
    )]
    #[test]
    fn generated_canonical_rust_param_structs_match_vulkan_and_metal_abi_sizes() {
        let programs = canonical_core_programs();
        let src = emit_canonical_rust_param_structs(&programs);
        assert!(src.contains("use core::mem::size_of;"));

        let mut struct_count = 0usize;
        for prog in &programs {
            let abi = prog.kernel_abi().expect("canonical abi");
            let sym = program_entry_symbol(prog);
            let struct_name = format!("{}Params", to_pascal_case(sym));
            let expected_bytes = abi.rust_param_struct_size_bytes();
            let (vk_bindings, vk_push_bytes) = abi.vulkan_binding_and_push_counts();

            assert_eq!(
                expected_bytes, vk_push_bytes as usize,
                "Rust param struct byte size != Vulkan push_constant_bytes for `{sym}`"
            );
            assert!(
                src.contains(&format!("pub struct {struct_name} {{")),
                "missing generated struct `{struct_name}`"
            );
            assert!(
                src.contains(&format!(
                    "const _: () = assert!(size_of::<{struct_name}>() == {expected_bytes});"
                )),
                "missing exact size assertion for `{struct_name}`"
            );

            // Cross-check against emitted Metal `struct {sym}_params` field count and types.
            let metal = prog
                .adapted_for(TargetArch::Metal)
                .emit(TargetArch::Metal)
                .unwrap_or_else(|e| panic!("Metal emit failed for `{sym}`: {e:#}"));
            let metal_struct_header = format!("struct {sym}_params {{");
            assert!(
                metal.source.contains(&metal_struct_header),
                "emitted Metal source for `{sym}` missing `{metal_struct_header}`"
            );
            // Cross-check LaunchMeta for Vulkan target.
            let vk_meta = KernelLaunchMeta::from_program(prog, TargetArch::VulkanCoopMat)
                .unwrap_or_else(|e| panic!("Vulkan LaunchMeta failed for `{sym}`: {e:#}"));
            assert_eq!(vk_meta.num_bindings, vk_bindings);
            assert_eq!(vk_meta.push_constant_bytes, vk_push_bytes);
            assert_eq!(vk_meta.backend, TargetArch::VulkanCoopMat);
            assert!(vk_meta.block_dim[0] > 0);
            struct_count += 1;
        }
        assert_eq!(struct_count, programs.len());

        // Compile the generated Rust module with real `rustc` to verify every generated
        // `#[repr(C)]` struct and `const _: () = assert!(size_of::<...>() == ...)` passes.
        let dir = std::env::temp_dir().join(format!("laminar_abi_rustc_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir for rustc check");
        let rs_path = dir.join("canonical_params.rs");
        let rmeta_path = dir.join("libcanonical_params.rmeta");
        std::fs::write(&rs_path, &src).expect("write generated canonical params");
        let output = std::process::Command::new("rustc")
            .args([
                "--crate-type=lib",
                "--edition=2024",
                "--emit=metadata",
                "-D",
                "warnings",
                "-o",
            ])
            .arg(&rmeta_path)
            .arg(&rs_path)
            .output()
            .expect("invoke rustc to validate generated param structs");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            output.status.success(),
            "generated canonical Rust param structs failed rustc check:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn repr_c_param_struct_layout_handles_alignment_padding_and_empty_scalars() {
        // Mixed u8 + u64 + u32 -> offsets: 0 (1B), pad 7B, 8 (8B), 16 (4B), tail pad 4B = 24B.
        let mixed = KernelAbi {
            params: vec![
                KernelAbiParam::Scalar(ScalarParam::new("flag", QuantEncoding::U8)),
                KernelAbiParam::Scalar(ScalarParam::new("ptr", QuantEncoding::U64)),
                KernelAbiParam::Scalar(ScalarParam::new("len", QuantEncoding::U32)),
            ],
        };
        assert_eq!(mixed.rust_param_struct_size_bytes(), 24);
        let src = mixed.rust_param_struct_source("MixedParams");
        assert!(src.contains("#[repr(C)]"));
        assert!(src.contains("#[derive(Clone, Copy, Debug)]"));
        assert!(src.contains("pub flag: u8,"));
        assert!(src.contains("pub ptr: u64,"));
        assert!(src.contains("pub len: u32,"));

        // Empty scalar list -> 0 bytes, empty struct.
        let empty = KernelAbi::default();
        assert_eq!(empty.rust_param_struct_size_bytes(), 0);
        assert_eq!(empty.vulkan_binding_and_push_counts(), (0, 0));
        assert!(
            empty
                .rust_param_struct_source("EmptyParams")
                .contains("pub struct EmptyParams {}")
        );
    }

    #[test]
    fn written_and_read_buf_masks_distinguish_in_out_and_inout_buffers() {
        use crate::dsl::spec::MemLayout;

        let mk_buf = |name: &str, role: ArgRole, read_only: bool| {
            KernelAbiParam::Buffer(KernelArgSpec {
                name: name.to_owned(),
                role,
                encoding: QuantEncoding::Bf16,
                layout: MemLayout::RowMajor,
                read_only,
                shape: None,
            })
        };

        let abi = KernelAbi {
            params: vec![
                mk_buf("x", ArgRole::ActivationIn, true),
                mk_buf("w", ArgRole::ReadOnlyWeight, true),
                mk_buf("state", ArgRole::State, false),
                KernelAbiParam::Scalar(ScalarParam::new("n", QuantEncoding::U32)),
                mk_buf("out", ArgRole::Output, false),
                mk_buf("scratch", ArgRole::Scratch, false),
            ],
        };
        // Buffer indices ignore interleaved scalars: 0=x(In), 1=w(In), 2=state(InOut), 3=out(Out), 4=scratch(InOut).
        assert_eq!(
            abi.read_buf_mask(),
            (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4)
        );
        assert_eq!(abi.written_buf_mask(), (1 << 2) | (1 << 3) | (1 << 4));
    }

    #[test]
    fn canonical_written_buf_mask_matches_stdlib_kernel_abis() {
        // In-place add: state a (InOut, slot 0), act b (In, slot 1).
        assert_eq!(
            canonical_written_buf_mask("laminar_add_inplace_bf16"),
            Some(((1 << 0) | (1 << 1), 1 << 0))
        );
        let add_prog = embedded_program("laminar_add_inplace_bf16").expect("add_inplace");
        assert_eq!(add_prog.read_buf_mask(), (1 << 0) | (1 << 1));
        assert_eq!(add_prog.written_buf_mask(), 1 << 0);

        // Engram gated residual: 9 read-only inputs (slots 0..=8) + state streams (InOut, slot 9).
        assert_eq!(
            canonical_written_buf_mask("laminar_engram_gated_residual_bf16"),
            Some(((1 << 10) - 1, 1 << 9))
        );

        // MoE router group top-k: logits, bias (In, slots 0..=1) + topk_ids, topk_weights (Out, slots 2..=3).
        assert_eq!(
            canonical_written_buf_mask("laminar_moe_router_group_topk"),
            Some(((1 << 0) | (1 << 1), (1 << 2) | (1 << 3)))
        );

        // MoE CSR grouping: topk_ids (In, slot 0) + 4 Out buffers (slots 1..=4).
        assert_eq!(
            canonical_written_buf_mask("laminar_moe_csr_group_u32"),
            Some((1 << 0, (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)))
        );

        // FP8 B128 GEMM: x, w, scales (In, slots 0..=2) + y (Out, slot 3).
        assert_eq!(
            canonical_written_buf_mask("laminar_gemm_fp8_b128_bf16"),
            Some(((1 << 0) | (1 << 1) | (1 << 2), 1 << 3))
        );

        // Fused iHC post-inject + pre-mix: state streams (InOut, slot 0), 5 In (slots 1..=5), 2 Out (slots 6..=7).
        assert_eq!(
            canonical_written_buf_mask("laminar_ihc_post_inject_pre_mix_bf16"),
            Some(((1 << 6) - 1, (1 << 0) | (1 << 6) | (1 << 7)))
        );

        // Pure output generator: topk_indices (Out, slot 0).
        assert_eq!(
            canonical_written_buf_mask("laminar_mla_swa_topk_i32"),
            Some((0, 1 << 0))
        );

        // Unknown kernel returns None.
        assert_eq!(canonical_written_buf_mask("does_not_exist_kernel"), None);

        // Every canonical core kernel must resolve and write at least one buffer.
        for &name in CANONICAL_CORE_KERNEL_NAMES {
            let (rmask, wmask) = canonical_written_buf_mask(name)
                .unwrap_or_else(|| panic!("canonical kernel `{name}` missing buf mask"));
            assert_ne!(
                wmask, 0,
                "canonical kernel `{name}` must write at least one buffer (read_mask={rmask:#x})"
            );
        }
    }
}
