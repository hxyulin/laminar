//! Version 24 plans runtime helper expansion from typed argument facts.
//! Names, source spans and expression trees stay with the typed readers.

use laminar_core::lang::{
    FnKind, FnParamType,
    parser::{InlineBinding, InlineDecision as D, InlineRegion as R, InlineRequest, InlineUse},
};

use super::{ParseError, WordExecutable, invalid};

impl WordExecutable {
    /// Check a statement head or plan one runtime call after operand resolution.
    pub fn plan_inline(&self, request: InlineRequest<'_>) -> Result<D, ParseError> {
        let mut input = Vec::with_capacity(9 + request.params.len() + request.variables.len());
        input.extend([
            255,
            76,
            match request.caller {
                R::Scalar => 1,
                R::Block => 2,
                R::Lane => 3,
            },
            match request.kind {
                FnKind::Inline => 1,
                FnKind::Uniform => 2,
                FnKind::Comptime => 3,
            },
            match request.usage {
                InlineUse::StatementHead => 0,
                InlineUse::Statement => 1,
                InlineUse::Value => 2,
            },
            u8::from(request.returns_value),
            // Any depth above the byte range is already over the expansion limit.
            u8::try_from(request.depth).unwrap_or(u8::MAX),
        ]);
        input.extend(request.params.iter().map(|p| match p.ty {
            FnParamType::Scalar(_) => 1,
            FnParamType::MutScalar(_) => 2,
            FnParamType::BufRef { .. } => 3,
            FnParamType::FragRef { .. } => 4,
        }));
        input.push(0);
        input.extend(request.variables.iter().map(|&var| if var { 2 } else { 1 }));
        input.push(0);
        decode(request, &self.run_parser(&input)?)
    }
}

fn decode(request: InlineRequest<'_>, reply: &[u32]) -> Result<D, ParseError> {
    let head = request.usage == InlineUse::StatementHead;
    let same_arity = request.params.len() == request.variables.len();
    match reply {
        [24, 0, 0, 0] if head => Ok(D::Head),
        [24, 1, 0, 0] => Ok(D::Uniform),
        [24, 2, 0, 0] if request.usage == InlineUse::Value => Ok(D::Void),
        [24, 3, 0, 0] if !head => Ok(D::Depth),
        [24, 4, 0, 0] if !head && !same_arity => Ok(D::Arity),
        [24, 5, site, 0] if !head && same_arity => {
            let i = *site as usize;
            if !request.params.get(i).is_some_and(|p| p.ty.is_by_ref()) || request.variables[i] {
                return Err(invalid("invalid inline reference diagnostic"));
            }
            Ok(D::Reference(i))
        }
        [24, 0, 0, region, tags @ ..]
            if !head && same_arity && tags.len() == request.params.len() =>
        {
            let region = match region {
                1 => R::Scalar,
                2 => R::Block,
                3 => R::Lane,
                _ => return Err(invalid("invalid inline region")),
            };
            let bindings = tags
                .iter()
                .map(|tag| match tag {
                    1 => Ok(InlineBinding::Temporary),
                    2 => Ok(InlineBinding::Alias),
                    _ => Err(invalid("unknown inline binding")),
                })
                .collect::<Result<_, _>>()?;
            Ok(D::Expand { region, bindings })
        }
        _ => Err(invalid("invalid inline plan")),
    }
}
