//! Check pointwise blocks and tiled matrix operations for complete, disjoint writes.
//! Keep the verified block for device execution alongside its scalar meaning.
use super::{
    BlockKind, BufferMap, K, KernelBody, MAX_COMPLEXITY, ParseError, ScalarKernelSpec, Signature,
    Span, TokenCursor, format_lam, parse_lam_single, value,
};
use crate::{
    dsl::{
        BlockKernel, BlockStmt, BlockType, KernelAbi, LaneStmt, ScalarType,
        block_dsl::{bdim_x, bid_x, bid_y, tid_x, tid_y, u32_lit, var},
    },
    lang::{host::launch, v2::span_to_byte_offset},
};

#[path = "guarded_locals.rs"]
mod locals;
#[path = "guarded_shared.rs"]
mod shared;

fn groups(cur: &mut TokenCursor<'_>, extent: &str) -> Result<u32, ParseError> {
    cur.expect_keyword("ceil_div")?;
    cur.expect(&K::LParen)?;
    cur.expect_keyword(extent)?;
    cur.expect(&K::Comma)?;
    let width = cur.expect_u32("grid divisor")?;
    cur.expect(&K::RParen)?;
    Ok(width)
}

fn grid(cur: &mut TokenCursor<'_>, sig: &Signature) -> Result<[u32; 3], ParseError> {
    let site = cur.expect_keyword("grid")?;
    cur.expect(&K::LParen)?;
    let x = groups(cur, sig.columns.as_ref().unwrap_or(&sig.length))?;
    cur.expect(&K::Comma)?;
    let y = if sig.columns.is_some() {
        let y = groups(cur, &sig.length)?;
        crate::lang::host::matrix::plan_matrix_for([0, 0], Some([x, y]))
            .map_err(|e| ParseError::new(site, e))?;
        y
    } else {
        launch::plan_for(0, Some(x)).map_err(|e| ParseError::new(site, e))?;
        cur.expect(&K::Int(1))?;
        1
    };
    cur.expect(&K::Comma)?;
    cur.expect(&K::Int(1))?;
    cur.expect(&K::RParen)?;
    cur.expect(&K::Semi)?;
    Ok([x, y, 1])
}

// Validate the schedule before the block parser can erase default fields.
// Bound nesting and expression complexity before entering the recursive parser.
fn block_end(
    cur: &mut TokenCursor<'_>,
    threads: [u32; 3],
    sig: &Signature,
) -> Result<Span, ParseError> {
    cur.expect_keyword("block")?;
    cur.expect(&K::LBrace)?;
    let mut depth = 1;
    let first = *cur.pos;
    // The two explicit tail paths and accumulation loop need a larger block.
    let limit = MAX_COMPLEXITY * if sig.columns.is_some() { 8 } else { 4 };
    while depth > 0 {
        if *cur.pos - first >= limit || cur.at(&K::Eof) {
            return Err(ParseError::new(
                cur.peek().span,
                "expected a single guarded block store",
            ));
        }
        match cur.bump().kind {
            K::LBrace => depth += 1,
            K::RBrace => depth -= 1,
            _ => {}
        }
    }
    cur.expect_keyword("schedule")?;
    cur.expect(&K::LBrace)?;
    cur.expect_keyword("threads")?;
    cur.expect(&K::Colon)?;
    let site = cur.peek().span;
    let declared = if sig.columns.is_some() {
        cur.parse_u32_triple("threads")?
    } else {
        [cur.expect_u32("block thread count")?, 1, 1]
    };
    if declared != threads {
        return Err(ParseError::new(
            site,
            "schedule threads must match the grid divisor",
        ));
    }
    if cur.at(&K::Comma) || cur.at(&K::Semi) {
        cur.bump();
    }
    cur.expect(&K::RBrace)?;
    cur.expect(&K::RBrace)
}

pub(super) fn parse(
    cur: &mut TokenCursor<'_>,
    source: &str,
    start: Span,
    name: String,
    span: Span,
    sig: &Signature,
) -> Result<BufferMap, ParseError> {
    let grid_start = cur.peek().span;
    let threads = grid(cur, sig)?;
    let matrix = sig.columns.is_some();
    let site = cur.peek().span;
    let end = block_end(cur, threads, sig)?;
    // The grid belongs to the host. Hide it from the ordinary kernel parser
    // while preserving source locations, including comments and line breaks.
    let offset = |s| span_to_byte_offset(source, s);
    let mut src = source[offset(start)..offset(grid_start)].to_owned();
    src.extend(
        source[offset(grid_start)..offset(site)]
            .chars()
            .map(|c| if c == '\n' { c } else { ' ' }),
    );
    src.push_str(&source[offset(site)..=offset(end)]);
    let program = parse_lam_single(&src).map_err(|err| super::in_source(err, start))?;
    let printed = format_lam(&program);
    let (decl, body) = printed
        .split_once("    block {")
        .ok_or_else(|| ParseError::new(site, "expected a block kernel"))?;
    let (body, _) = body
        .rsplit_once("    schedule {")
        .ok_or_else(|| ParseError::new(site, "expected a block schedule"))?;
    let [x, y, _] = threads;
    let (axes, schedule) = if let Some(cols) = &sig.columns {
        (
            format!("ceil_div({cols}, {x}), ceil_div({}, {y})", sig.length),
            format!("[{x}, {y}, 1]"),
        )
    } else {
        (format!("ceil_div({}, {x}), 1", sig.length), x.to_string())
    };
    let canonical = format!(
        "{decl}    grid ({axes}, 1);\n    block {{{body}    schedule {{\n        threads: {schedule};\n    }}\n}}"
    );
    let KernelBody::BlockKernel(mut block) = program.body else {
        return Err(ParseError::new(site, "expected a block kernel"));
    };
    if block.launch.block_dim != threads {
        return Err(ParseError::new(site, "expected the declared block size"));
    }
    let (kind, spec) = if sig.inner.is_some() || !block.shared_allocs.is_empty() {
        shared::check(&mut block, sig, site)?
    } else {
        let kind = if matrix {
            BlockKind::Matrix
        } else {
            BlockKind::Flat
        };
        (kind, check_body(&mut block, sig, site)?)
    };
    block.abi = if kind == BlockKind::Matmul {
        KernelAbi::from_tile_params(&spec.params)
    } else {
        KernelAbi::from_tile_params(&value::parameters(
            sig.inputs.len(),
            sig.scalars.len(),
            1,
            matrix,
        ))
    };
    block.populate_pdl_readonly_from_abi();
    Ok(BufferMap {
        name,
        span,
        state_index: sig.state_index,
        scalar_count: sig.scalars.len(),
        buffer_count: sig.inputs.len() + usize::from(sig.state_index.is_none()),
        spec,
        canonical,
        block: Some(block),
        kind,
    })
}

fn unique_names(sig: &Signature, site: Span) -> impl FnMut(&str) -> Result<(), ParseError> {
    let mut names = std::collections::BTreeSet::new();
    move |name: &str| {
        if sig
            .inputs
            .iter()
            .chain(&sig.scalars)
            .chain(&sig.columns)
            .chain(&sig.inner)
            .any(|s| s == name)
            || name == sig.output
            || name == sig.length
            || !names.insert(name.to_owned())
        {
            return Err(ParseError::new(
                site,
                "block indices, local storage and parameters must have distinct names",
            ));
        }
        Ok(())
    }
}

fn take_local(block: &mut BlockKernel, site: Span) -> Result<Option<(String, usize)>, ParseError> {
    if !matches!(block.body.first(), Some(BlockStmt::LocalArray { .. })) {
        return Ok(None);
    }
    let BlockStmt::LocalArray {
        name,
        elem_ty: ScalarType::F32,
        len,
    } = block.body.remove(0)
    else {
        return Err(ParseError::new(site, "expected a local f32 array"));
    };
    Ok(Some((name, len)))
}

fn check_body(
    block: &mut BlockKernel,
    sig: &Signature,
    site: Span,
) -> Result<ScalarKernelSpec, ParseError> {
    // A local declaration is scoped to one lane. Each checked write becomes
    // a scalar definition, so no array allocation survives lowering.
    let local = take_local(block, site)?;
    let mut distinct = unique_names(sig, site);
    let scratch = local.as_ref().map(|(name, len)| (name.as_str(), *len));
    if let Some((name, _)) = scratch {
        distinct(name)?;
    }
    let Some((BlockStmt::LanePredicated { cond, body }, indices)) = block.body.split_last_mut()
    else {
        return Err(ParseError::new(
            site,
            "expected a single guarded block store",
        ));
    };
    let u32_ty = BlockType::scalar(ScalarType::U32);
    if let Some(cols) = &sig.columns {
        let [
            BlockStmt::Let {
                name: col,
                ty: ct,
                expr: cx,
            },
            BlockStmt::Let {
                name: row,
                ty: rt,
                expr: ry,
            },
        ] = indices
        else {
            return Err(ParseError::new(
                site,
                "expected column and row lane indices",
            ));
        };
        distinct(col)?;
        distinct(row)?;
        let height = block.launch.block_dim[1];
        if *ct != u32_ty
            || *rt != u32_ty
            || *cx != bid_x() * bdim_x() + tid_x()
            || *ry != bid_y() * u32_lit(height) + tid_y()
        {
            return Err(ParseError::new(
                site,
                "expected global lane indices matching the scheduled tile",
            ));
        }
        if *cond
            != var(&*row)
                .lt(var(&sig.length))
                .and(var(&*col).lt(var(cols)))
        {
            return Err(ParseError::new(
                site,
                "expected row and column bounds in the lane guard",
            ));
        }
        let Some((LaneStmt::Let { name, ty, expr }, stores)) = body.split_first_mut() else {
            return Err(ParseError::new(site, "expected a guarded row-major index"));
        };
        distinct(name)?;
        if *ty != u32_ty || *expr != var(&*row) * var(cols) + var(&*col) {
            return Err(ParseError::new(site, "expected row * columns + column"));
        }
        let spec = locals::check(stores, scratch, name, sig, site)?;
        "col".clone_into(col);
        "row".clone_into(row);
        *cond = var("row").lt(var("rows")).and(var("col").lt(var("cols")));
        "i".clone_into(name);
        *expr = var("row") * var("cols") + var("col");
        Ok(spec)
    } else {
        let [BlockStmt::Let { name, ty, expr }] = indices else {
            return Err(ParseError::new(site, "expected one global lane index"));
        };
        distinct(name)?;
        if *ty != u32_ty || *expr != bid_x() * bdim_x() + tid_x() {
            return Err(ParseError::new(
                site,
                "expected a distinct u32 index equal to bid_x() * bdim_x() + tid_x()",
            ));
        }
        if *cond != var(&*name).lt(var(&sig.length)) {
            return Err(ParseError::new(
                site,
                format!("expected lane_if ({name} < {})", sig.length),
            ));
        }
        let spec = locals::check(body, scratch, name, sig, site)?;
        "i".clone_into(name);
        *cond = var("i").lt(var("n"));
        Ok(spec)
    }
}
