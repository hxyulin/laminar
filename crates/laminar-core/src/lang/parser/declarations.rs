//! Kernel and graph attributes, dimension declarations and ordered kernel parameters.

use super::super::{DimParam, cursor::set_once};
use super::{
    DimExpr, ParseError, ParsedParams, Parser, Token, TokenKind, default_read_only,
    lam_scalar_to_c_type, parse_arg_role,
};
use crate::dsl::{
    KernelArgSpec, MemLayout, OccupancyContract, PdlPolicy, PdlTrigger, QuantEncoding,
};

/// Attributes attached to a kernel or other annotated declaration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelAttrs {
    /// Documentation for the declaration.
    pub doc: Option<String>,
    /// Explicit kernel entry symbol.
    pub entry: Option<String>,
    /// Documentation for the kernel operation.
    pub op_doc: Option<String>,
    /// Programmatic dependent launch policy.
    pub pdl: Option<PdlPolicy>,
    /// Occupancy and resource constraints.
    pub occupancy: Option<OccupancyContract>,
}

impl KernelAttrs {
    pub(super) fn has_any(&self) -> bool {
        self != &Self::default()
    }
}

/// A kernel parameter in source order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KernelParameter {
    /// A tensor or unshaped buffer.
    Buffer(KernelArgSpec),
    /// A by-value scalar.
    Scalar {
        /// Parameter identifier.
        name: String,
        /// C spelling after scalar type conversion.
        ty: String,
    },
}

/// Declaration fragment to parse, starting at its opening delimiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeclarationRequest {
    /// Consecutive attributes starting at the first hash.
    Attributes,
    /// Parenthesized kernel parameters.
    Parameters,
    /// Angle-bracketed symbolic dimension parameters.
    Dimensions,
}

/// Parsed declaration fragment corresponding to a [`DeclarationRequest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParsedDeclaration {
    /// One or more attributes.
    Attributes(KernelAttrs),
    /// Kernel parameters in declaration order.
    Parameters(Vec<KernelParameter>),
    /// Symbolic dimensions and their optional defaults.
    Dimensions(Vec<DimParam>),
}

/// Read a declaration from the remaining tokens including the final EOF.
/// Return its value and the consumed count up to and including its closing delimiter.
pub type DeclarationParser<'a> =
    dyn Fn(&[Token], DeclarationRequest) -> Result<(ParsedDeclaration, usize), ParseError> + 'a;

impl ParsedParams {
    pub(super) fn from_ordered(ordered: Vec<KernelParameter>) -> Self {
        let mut params = Self::default();
        for param in ordered {
            params.push(param);
        }
        params.finish()
    }

    fn finish(mut self) -> Self {
        if self.raw_order.windows(2).any(|w| !w[0] && w[1]) {
            self.param_order.clone_from(&self.raw_order);
        }
        self
    }

    fn push(&mut self, param: KernelParameter) {
        self.raw_order
            .push(matches!(param, KernelParameter::Buffer(_)));
        match param {
            KernelParameter::Buffer(arg) => self.args.push(arg),
            KernelParameter::Scalar { name, ty } => self.scalar_params.push((ty, name)),
        }
    }
}

impl Parser<'_> {
    pub(super) fn parse_attrs(&mut self) -> Result<KernelAttrs, ParseError> {
        if let Some(parse) = self.v2_registry.declarations
            && self.at(&TokenKind::Hash)
        {
            return self.cur().parse_fragment(
                "declaration",
                |tokens| parse(tokens, DeclarationRequest::Attributes),
                |result| match result {
                    ParsedDeclaration::Attributes(attrs) => Some(attrs),
                    _ => None,
                },
            );
        }
        let mut attrs = KernelAttrs::default();
        while self.at(&TokenKind::Hash) {
            self.cur().bump();
            self.cur().expect(&TokenKind::LBracket)?;
            let (attr_name, attr_span) = self.cur().expect_ident("attribute name")?;
            match attr_name.as_str() {
                "doc" | "entry" | "op_doc" => {
                    self.cur().expect(&TokenKind::LParen)?;
                    let (s, _) = self.cur().expect_string(&format!("{attr_name} string"))?;
                    self.cur().expect(&TokenKind::RParen)?;
                    let slot = match attr_name.as_str() {
                        "doc" => &mut attrs.doc,
                        "entry" => &mut attrs.entry,
                        _ => &mut attrs.op_doc,
                    };
                    if slot.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            format!("duplicate `#[{attr_name}(...)]` attribute"),
                        ));
                    }
                    *slot = Some(s);
                }
                "pdl" => {
                    if attrs.pdl.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[pdl(...)]` attribute",
                        ));
                    }
                    attrs.pdl = Some(self.parse_pdl_attr()?);
                }
                "occupancy" => {
                    if attrs.occupancy.is_some() {
                        return Err(ParseError::new(
                            attr_span,
                            "duplicate `#[occupancy(...)]` attribute",
                        ));
                    }
                    attrs.occupancy = Some(self.parse_occupancy_attr()?);
                }
                other => {
                    return Err(ParseError::new(
                        attr_span,
                        format!(
                            "unknown attribute `#[{other}]`; expected `doc`, `entry`, `op_doc`, `pdl`, or `occupancy`"
                        ),
                    ));
                }
            }
            self.cur().expect(&TokenKind::RBracket)?;
        }
        Ok(attrs)
    }

    fn parse_pdl_attr(&mut self) -> Result<PdlPolicy, ParseError> {
        let mut policy = PdlPolicy {
            enabled: true,
            wait_after_preload: false,
            trigger: PdlTrigger::None,
        };
        if !self.at(&TokenKind::LParen) {
            return Ok(policy);
        }
        self.cur().bump();
        let (mut enabled, mut wait, mut trigger) = (None, None, None);
        self.parse_kv_until_rparen("pdl option", |p, key, kspan| {
            match key {
                "enabled" => set_once(&mut enabled, p.cur().expect_bool("pdl enabled")?, "enabled", kspan)?,
                "wait_after_preload" => set_once(
                    &mut wait,
                    p.cur().expect_bool("wait_after_preload")?,
                    "wait_after_preload",
                    kspan,
                )?,
                "trigger" => set_once(&mut trigger, p.parse_pdl_trigger()?, "trigger", kspan)?,
                other => {
                    return Err(ParseError::new(
                        kspan,
                        format!(
                            "unknown `#[pdl]` option `{other}`; expected `enabled`, `wait_after_preload`, or `trigger`"
                        ),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        if let Some(v) = enabled {
            policy.enabled = v;
        }
        if let Some(v) = wait {
            policy.wait_after_preload = v;
        }
        if let Some(v) = trigger {
            policy.trigger = v;
        }
        Ok(policy)
    }

    fn parse_pdl_trigger(&mut self) -> Result<PdlTrigger, ParseError> {
        let (ident, span) = self.cur().expect_ident("pdl trigger")?;
        match ident.as_str() {
            "none" => Ok(PdlTrigger::None),
            "before_epilogue" => Ok(PdlTrigger::BeforeEpilogue),
            "after_store" => Ok(PdlTrigger::AfterStore),
            "early_stage" => {
                self.cur().expect(&TokenKind::LParen)?;
                let stage = self.cur().expect_u8("early_stage index")?;
                self.cur().expect(&TokenKind::RParen)?;
                Ok(PdlTrigger::EarlyStage(stage))
            }
            other => Err(ParseError::new(
                span,
                format!(
                    "unknown pdl trigger `{other}`; expected `none`, `early_stage(N)`, `before_epilogue`, or `after_store`"
                ),
            )),
        }
    }

    fn parse_occupancy_attr(&mut self) -> Result<OccupancyContract, ParseError> {
        let mut contract = OccupancyContract::default();
        self.cur().expect(&TokenKind::LParen)?;
        let (mut blocks, mut regs, mut spills, mut smem, mut carveout) =
            (None, None, None, None, None);
        self.parse_kv_until_rparen("occupancy field", |p, key, kspan| {
            match key {
                "min_blocks" => {
                    set_once(&mut blocks, p.cur().expect_u32("min_blocks")?, "min_blocks", kspan)?;
                }
                "max_regs" => {
                    let v = if p.cur().at_ident("none") {
                        p.cur().bump();
                        None
                    } else {
                        Some(p.cur().expect_u32("max_regs")?)
                    };
                    set_once(&mut regs, v, "max_regs", kspan)?;
                }
                "max_spills" => {
                    set_once(&mut spills, p.cur().expect_u32("max_spills")?, "max_spills", kspan)?;
                }
                "max_smem" => {
                    set_once(&mut smem, p.cur().expect_usize("max_smem")?, "max_smem", kspan)?;
                }
                "smem_carveout" => {
                    let v = if p.cur().at_ident("none") {
                        p.cur().bump();
                        None
                    } else {
                        Some(p.cur().expect_u32("smem_carveout")?)
                    };
                    set_once(&mut carveout, v, "smem_carveout", kspan)?;
                }
                other => {
                    return Err(ParseError::new(
                        kspan,
                        format!(
                            "unknown `#[occupancy]` field `{other}`; expected `min_blocks`, `max_regs`, `max_spills`, `max_smem`, or `smem_carveout`"
                        ),
                    ));
                }
            }
            Ok(())
        })?;
        self.cur().expect(&TokenKind::RParen)?;
        if let Some(v) = blocks {
            contract.min_blocks_per_sm = v;
        }
        if let Some(v) = regs {
            contract.max_registers = v;
        }
        if let Some(v) = spills {
            contract.max_spills = v;
        }
        if let Some(v) = smem {
            contract.max_dynamic_smem = v;
        }
        if let Some(v) = carveout {
            contract.smem_carveout = v;
        }
        Ok(contract)
    }

    pub(super) fn parse_param_list(&mut self) -> Result<ParsedParams, ParseError> {
        if let Some(parse) = self.v2_registry.declarations {
            let ordered = self.cur().parse_fragment(
                "declaration",
                |tokens| parse(tokens, DeclarationRequest::Parameters),
                |result| match result {
                    ParsedDeclaration::Parameters(ordered) => Some(ordered),
                    _ => None,
                },
            )?;
            return Ok(ParsedParams::from_ordered(ordered));
        }
        let mut params = ParsedParams::default();
        self.parse_parameters_into(&mut params)?;
        Ok(params.finish())
    }

    fn parse_parameters_into(&mut self, params: &mut ParsedParams) -> Result<(), ParseError> {
        self.cur().expect(&TokenKind::LParen)?;
        while !self.at(&TokenKind::RParen) {
            let (role_kw, role_span) = self.cur().expect_ident(
                "parameter role (`weight`, `act`, `out`, `scratch`, `state`, `meta`, or `param`)",
            )?;
            if role_kw == "param" {
                let (pname, _) = self.cur().expect_ident("scalar parameter name")?;
                self.cur().expect(&TokenKind::Colon)?;
                let pty = self.parse_scalar_type()?;
                params.push(KernelParameter::Scalar {
                    name: pname,
                    ty: pty,
                });
            } else {
                let role = parse_arg_role(&role_kw, role_span)?;
                let mut read_only = default_read_only(role);
                let mut layout = MemLayout::RowMajor;
                if self.at(&TokenKind::LParen) {
                    self.cur().bump();
                    while !self.at(&TokenKind::RParen) {
                        let (m, m_span) = self.cur().expect_ident("argument modifier")?;
                        match m.as_str() {
                            "const" => read_only = true,
                            "mut" => read_only = false,
                            "row_major" => layout = MemLayout::RowMajor,
                            "col_major" => layout = MemLayout::ColMajor,
                            "paired_mma" => layout = MemLayout::PairedMma,
                            "paged_kv" => layout = MemLayout::PagedKv,
                            other => {
                                return Err(ParseError::new(
                                    m_span,
                                    format!(
                                        "unknown argument modifier `{other}`; expected `const`, `mut`, `row_major`, `col_major`, `paired_mma`, or `paged_kv`"
                                    ),
                                ));
                            }
                        }
                        if self.at(&TokenKind::Comma) {
                            self.cur().bump();
                        } else {
                            break;
                        }
                    }
                    self.cur().expect(&TokenKind::RParen)?;
                }
                let (aname, _) = self.cur().expect_ident("argument name")?;
                self.cur().expect(&TokenKind::Colon)?;
                let (encoding, shape) = self.parse_buffer_type_spec()?;
                params.push(KernelParameter::Buffer(KernelArgSpec {
                    name: aname,
                    role,
                    encoding,
                    layout,
                    read_only,
                    shape,
                }));
            }
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::RParen)?;
        Ok(())
    }

    fn parse_buffer_type_spec(
        &mut self,
    ) -> Result<(QuantEncoding, Option<Vec<DimExpr>>), ParseError> {
        if let Some(parse) = self.v2_registry.types {
            return self.cur().parse_buffer_with(parse);
        }
        if self.cur().at_ident("Tensor") {
            let tt = self.parse_tensor_type()?;
            return Ok((tt.dtype, Some(tt.shape)));
        }
        let enc = self.expect_encoding()?;
        let shape = if self.at(&TokenKind::LBracket) {
            self.cur().bump();
            let mut dims = Vec::new();
            while !self.at(&TokenKind::RBracket) {
                dims.push(self.cur().parse_dim_expr()?);
                if self.at(&TokenKind::Comma) {
                    self.cur().bump();
                } else {
                    break;
                }
            }
            self.cur().expect(&TokenKind::RBracket)?;
            Some(dims)
        } else {
            None
        };
        Ok((enc, shape))
    }

    fn parse_scalar_type(&mut self) -> Result<String, ParseError> {
        let tok = self.peek().clone();
        match tok.kind {
            TokenKind::Ident(s) => {
                self.cur().bump();
                Ok(lam_scalar_to_c_type(&s).to_owned())
            }
            TokenKind::String(s) => {
                self.cur().bump();
                Ok(s)
            }
            _ => Err(ParseError::new(
                tok.span,
                format!("expected scalar type, found {}", tok.kind.describe()),
            )),
        }
    }

    pub(super) fn parse_dim_params(&mut self) -> Result<Vec<DimParam>, ParseError> {
        if let Some(parse) = self.v2_registry.declarations {
            return self.cur().parse_fragment(
                "declaration",
                |tokens| parse(tokens, DeclarationRequest::Dimensions),
                |result| match result {
                    ParsedDeclaration::Dimensions(dims) => Some(dims),
                    _ => None,
                },
            );
        }
        self.cur().expect(&TokenKind::Lt)?;
        let mut params = Vec::new();
        while !self.at(&TokenKind::Gt) {
            let (name, _) = self.cur().expect_ident("symbolic dimension name")?;
            self.cur().expect(&TokenKind::Colon)?;
            self.cur().expect_keyword("dim")?;
            let default = if self.at(&TokenKind::Eq) {
                self.cur().bump();
                Some(self.cur().expect_u64("dimension default value")?.0)
            } else {
                None
            };
            params.push(DimParam { name, default });
            if self.at(&TokenKind::Comma) {
                self.cur().bump();
            } else {
                break;
            }
        }
        self.cur().expect(&TokenKind::Gt)?;
        Ok(params)
    }
}
