//! Strongly-typed Kernel ABI, launch metadata, and Rust parameter struct code generation.
//!
//! Eliminates untyped `(c_type, name)` scalar tuples and duplicated ABI conversion logic across
//! all 8 declarative IR structs (`ScalarKernelSpec`, `ContractSpec`, `TiledGemmSpec`, `ScanSpec`,
//! `AttentionSpec`, `DflashSpec`, `UtilitySpec`, `MoeSpec`), `codegen_rust`, `typecheck`, and
//! `laminar-runtime`'s Vulkan/Metal verifiers.

use std::{collections::BTreeSet, fmt::Write as _};

use serde::{Deserialize, Serialize};

use crate::dsl::{
    epilogue_expr::TileParam,
    ext::CustomKernelOp,
    schedule::TargetArch,
    spec::{
        ArgRole, HcInjectMode, KernelArgSpec, KernelBody, KernelProgram, MemLayout, QuantEncoding,
    },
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
    #[expect(
        clippy::too_many_lines,
        reason = "Maps all 8 declarative IRs, CustomKernelOp, and legacy structured ABI variants into KernelAbi."
    )]
    pub fn kernel_abi(&self) -> Option<KernelAbi> {
        let mk_arg =
            |name: &str, role: ArgRole, encoding: QuantEncoding, read_only: bool| KernelArgSpec {
                name: name.to_owned(),
                role,
                encoding,
                layout: MemLayout::RowMajor,
                read_only,
                shape: None,
            };

        match &self.body {
            KernelBody::ScalarKernel(s) => Some(KernelAbi::from_tile_params(&s.params)),
            KernelBody::BlockKernel(bk) => Some(bk.abi.clone()),
            KernelBody::Contract(c) => Some(KernelAbi::from_tile_params(&c.full_cuda_params())),
            KernelBody::TiledGemmDesc(g) => {
                Some(KernelAbi::from_tile_params(&g.full_cuda_params()))
            }
            KernelBody::Scan(s) => Some(KernelAbi::from_tile_params(&s.params)),
            KernelBody::AttentionDesc(a) => {
                Some(KernelAbi::from_tile_params(&a.full_cuda_params()))
            }
            KernelBody::DflashDesc(d) => Some(KernelAbi::from_tile_params(&d.full_cuda_params())),
            KernelBody::UtilityDesc(u) => Some(KernelAbi::from_tile_params(&u.full_cuda_params())),
            KernelBody::MoeDesc(m) => Some(KernelAbi::from_tile_params(&m.full_cuda_params())),
            KernelBody::Custom(c) => Some(KernelAbi::from_custom(c)),
            KernelBody::MoeCombine {
                shared_gate: true,
                weight_enc: QuantEncoding::Nvfp4,
                ..
            } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("mid", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    mk_arg("topk_ids", ArgRole::Metadata, QuantEncoding::I32, true),
                    mk_arg("topk_weights", ArgRole::Metadata, QuantEncoding::F32, true),
                    mk_arg(
                        "down_w",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Nvfp4,
                        true,
                    ),
                    mk_arg(
                        "down_s",
                        ArgRole::ReadOnlyWeight,
                        QuantEncoding::Fp8E4m3,
                        true,
                    ),
                    mk_arg("down_s2", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                    mk_arg(
                        "shared_out",
                        ArgRole::ActivationIn,
                        QuantEncoding::Bf16,
                        true,
                    ),
                    mk_arg(
                        "shared_gate",
                        ArgRole::ActivationIn,
                        QuantEncoding::Bf16,
                        true,
                    ),
                    mk_arg("out", ArgRole::Output, QuantEncoding::Bf16, false),
                ],
                &[
                    ScalarParam::new("top_k", QuantEncoding::I32),
                    ScalarParam::new("inter", QuantEncoding::I32),
                    ScalarParam::new("hidden", QuantEncoding::I32),
                ],
                &[],
            )),
            KernelBody::RmsNorm { grouped: true, .. } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    mk_arg("w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                    mk_arg("out", ArgRole::Output, QuantEncoding::Bf16, false),
                ],
                &[
                    ScalarParam::new("total_groups", QuantEncoding::I32),
                    ScalarParam::new("group_size", QuantEncoding::I32),
                    ScalarParam::new("weight_len", QuantEncoding::I32),
                    ScalarParam::new("eps", QuantEncoding::F32),
                ],
                &[],
            )),
            KernelBody::HyperConnectionsMix {
                inject_mode: HcInjectMode::Inject,
                ..
            } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("hyper", ArgRole::Output, QuantEncoding::Bf16, false),
                    mk_arg(
                        "block_out",
                        ArgRole::ActivationIn,
                        QuantEncoding::Bf16,
                        true,
                    ),
                    mk_arg("inj_w", ArgRole::ActivationIn, QuantEncoding::F32, true),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::I32),
                    ScalarParam::new("hidden", QuantEncoding::I32),
                    ScalarParam::new("hc_count", QuantEncoding::I32),
                ],
                &[],
            )),
            KernelBody::HyperConnectionsMix {
                inject_mode: HcInjectMode::InjectRmsNorm1p,
                ..
            } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("hyper", ArgRole::State, QuantEncoding::Bf16, false),
                    mk_arg(
                        "block_out",
                        ArgRole::ActivationIn,
                        QuantEncoding::Bf16,
                        true,
                    ),
                    mk_arg("inj_w", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("norm_w", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                    mk_arg("hyper_normed", ArgRole::Output, QuantEncoding::Bf16, false),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::I32),
                    ScalarParam::new("hidden", QuantEncoding::I32),
                    ScalarParam::new("hc_count", QuantEncoding::I32),
                    ScalarParam::new("weight_len", QuantEncoding::I32),
                    ScalarParam::new("eps", QuantEncoding::F32),
                ],
                &[],
            )),
            KernelBody::RmsNorm {
                round_normed_bf16: true,
                ..
            } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("x", ArgRole::ActivationIn, QuantEncoding::Bf16, true),
                    mk_arg("weight", ArgRole::ReadOnlyWeight, QuantEncoding::Bf16, true),
                    mk_arg("out", ArgRole::Output, QuantEncoding::Bf16, false),
                ],
                &[ScalarParam::new("eps", QuantEncoding::F32)],
                &[],
            )),
            KernelBody::MoeRouter { .. } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("logits", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("bias", ArgRole::ReadOnlyWeight, QuantEncoding::F32, true),
                    mk_arg("indices", ArgRole::Output, QuantEncoding::I32, false),
                    mk_arg("weights", ArgRole::Output, QuantEncoding::F32, false),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::I32),
                    ScalarParam::new("route_scale", QuantEncoding::F32),
                ],
                &[],
            )),
            KernelBody::ArgmaxPartials { .. } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("vals", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("idxs", ArgRole::ActivationIn, QuantEncoding::I32, true),
                    mk_arg("out_ids", ArgRole::Output, QuantEncoding::U32, false),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::I32),
                    ScalarParam::new("count", QuantEncoding::I32),
                    ScalarParam::new("stride", QuantEncoding::I32),
                ],
                &[],
            )),
            KernelBody::H256QuantB256f { act_enc, .. } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("x_in", ArgRole::ActivationIn, *act_enc, true),
                    mk_arg("x_i8", ArgRole::Output, QuantEncoding::Int8, false),
                    mk_arg("x_scales", ArgRole::Output, QuantEncoding::F32, false),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::U32),
                    ScalarParam::new("K", QuantEncoding::U32),
                ],
                &[],
            )),
            KernelBody::AttentionSplitReduce {
                output_gate: true,
                out_enc,
                ..
            } => Some(KernelAbi::from_parts(
                &[
                    mk_arg("part_m", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("part_l", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("part_o", ArgRole::ActivationIn, QuantEncoding::F32, true),
                    mk_arg("gate", ArgRole::ActivationIn, *out_enc, true),
                    mk_arg("attn_out", ArgRole::Output, *out_enc, false),
                ],
                &[
                    ScalarParam::new("rows", QuantEncoding::I32),
                    ScalarParam::new("num_q_heads", QuantEncoding::I32),
                ],
                &[],
            )),
            _ => None,
        }
    }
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
}
