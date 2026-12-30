//! Normalize coordinate aliases before comparing predicates or shared slots.
//! Blocks and K tiles are symbolic. Only the finite workgroup is enumerated.
use std::collections::BTreeMap;

use super::{Error, Expr, Op, Result, Signature};
use crate::dsl::block_dsl::{bdim_x, bid_x, bid_y, tid_x, tid_y, u32_lit, var};

// Coefficients of tx, ty, block x, block y, K tile, inner step, constant.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Linear([u32; 7]);

impl Linear {
    pub(super) const TILE: Self = Self([0, 0, 0, 0, 1, 0, 0]);
    pub(super) const STEP: Self = Self([0, 0, 0, 0, 0, 1, 0]);

    pub(super) fn literal(v: u32) -> Self {
        Self([0, 0, 0, 0, 0, 0, v])
    }

    fn add(mut self, other: Self) -> Option<Self> {
        for (lhs, rhs) in self.0.iter_mut().zip(other.0) {
            *lhs = lhs.checked_add(rhs)?;
        }
        Some(self)
    }

    fn scale(mut self, by: Self) -> Option<Self> {
        if by != Self::literal(by.0[6]) {
            return None;
        }
        for v in &mut self.0 {
            *v = v.checked_mul(by.0[6])?;
        }
        Some(self)
    }

    pub(super) fn slot(self) -> Result<Slot> {
        let [x, y, 0, 0, 0, p, base] = self.0 else {
            return Err("shared indices must be affine in lane coordinates and the inner step");
        };
        Ok(Slot { x, y, p, base })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Slot {
    x: u32,
    y: u32,
    p: u32,
    base: u32,
}

impl Slot {
    pub(super) fn expr(self) -> Expr {
        let mut sum = None;
        for (name, k) in [("tx", self.x), ("ty", self.y), ("p", self.p)] {
            if k != 0 {
                let term = if k == 1 {
                    var(name)
                } else {
                    var(name) * u32_lit(k)
                };
                sum = Some(match sum {
                    None => term,
                    Some(prev) => prev + term,
                });
            }
        }
        match sum {
            None => u32_lit(self.base),
            Some(s) if self.base == 0 => s,
            Some(s) => s + u32_lit(self.base),
        }
    }

    // No dynamic extent can make an inactive lane write past the allocation.
    // Require a tightly sized array or complete rows of a padded layout.
    pub(super) fn check_writer(self, [width, height]: [u32; 2], count: usize) -> Result<()> {
        if self.p != 0 {
            return Err("a shared writer cannot depend on a reduction step");
        }
        let mut used = vec![false; count];
        let mut last = 0;
        for y in 0..height {
            for x in 0..width {
                let index = u64::from(x) * u64::from(self.x)
                    + u64::from(y) * u64::from(self.y)
                    + u64::from(self.base);
                if index >= count as u64 {
                    return Err("shared store exceeds the declared tile");
                }
                let index = index as usize;
                if used[index] {
                    return Err("multiple lanes write the same shared slot");
                }
                used[index] = true;
                last = index;
            }
        }
        if last + 1 != count
            && self.y.checked_mul(height) != Some(count as u32)
            && self.x.checked_mul(width) != Some(count as u32)
        {
            return Err("shared allocation does not match its affine layout");
        }
        Ok(())
    }

    // Compose the writer's address with the producer coordinates needed by
    // the reader. Equality proves both initialization and tail coverage.
    pub(super) fn read(self, writer: Region, reader: Region) -> Result<Self> {
        use Region::{Direct, Left, Right, Step, Swapped};
        Ok(match (writer, reader) {
            (Left, Step) => Self {
                x: 0,
                p: self.x,
                ..self
            },
            (Right, Step) => Self {
                y: 0,
                p: self.y,
                ..self
            },
            (Direct, Swapped) | (Swapped, Direct) => Self {
                x: self.y,
                y: self.x,
                ..self
            },
            _ if writer == reader => self,
            _ => return Err("shared producer and consumer have incompatible bounds"),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Region {
    Direct,
    Swapped,
    Left,
    Right,
    Step,
}

impl Region {
    fn axes(self, [w, h]: [u32; 2]) -> [(Linear, &'static str); 2] {
        let row = Linear([0, 1, 0, h, 0, 0, 0]);
        let col = Linear([1, 0, w, 0, 0, 0, 0]);
        match self {
            Self::Direct => [(row, "rows"), (col, "cols")],
            Self::Swapped => [
                (Linear([0, 1, w, 0, 0, 0, 0]), "cols"),
                (Linear([1, 0, 0, h, 0, 0, 0]), "rows"),
            ],
            Self::Left => [(row, "rows"), (Linear([1, 0, 0, 0, w, 0, 0]), "inner")],
            Self::Right => [(Linear([0, 1, 0, 0, w, 0, 0]), "inner"), (col, "cols")],
            Self::Step => unreachable!("a reduction step has no global address"),
        }
    }

    fn coordinates(self, [w, h]: [u32; 2]) -> [Expr; 2] {
        let row = bid_y() * u32_lit(h) + var("ty");
        let col = bid_x() * u32_lit(w) + var("tx");
        match self {
            Self::Direct => [row, col],
            Self::Swapped => [
                bid_x() * u32_lit(w) + var("ty"),
                bid_y() * u32_lit(h) + var("tx"),
            ],
            Self::Left => [row, var("t") * u32_lit(w) + var("tx")],
            Self::Right => [var("t") * u32_lit(w) + var("ty"), col],
            Self::Step => unreachable!("a reduction step has no global address"),
        }
    }

    pub(super) fn guard(self, tile: [u32; 2]) -> Expr {
        let [r, c] = self.coordinates(tile);
        let [(_, rows), (_, cols)] = self.axes(tile);
        r.lt(var(rows)).and(c.lt(var(cols)))
    }

    pub(super) fn index(self, tile: [u32; 2]) -> Expr {
        let [r, c] = self.coordinates(tile);
        r * var(self.axes(tile)[1].1) + c
    }
}

pub(super) struct Coordinates<'a> {
    pub sig: &'a Signature,
    pub tile: [u32; 2],
    pub aliases: BTreeMap<String, Linear>,
}

impl Coordinates<'_> {
    fn dimension(&self, expr: &Expr) -> Option<&'static str> {
        let Expr::Var(s) = expr else {
            return None;
        };
        if *s == self.sig.length {
            Some("rows")
        } else if Some(s) == self.sig.columns.as_ref() {
            Some("cols")
        } else if Some(s) == self.sig.inner.as_ref() {
            Some("inner")
        } else {
            None
        }
    }

    pub(super) fn linear(&self, e: &Expr) -> Result<Linear> {
        let invalid: Error = "expected a nonnegative affine u32 coordinate with constant strides";
        let result = match e {
            Expr::Var(s) => self.aliases.get(s).copied(),
            Expr::UIntLit(n, super::ScalarType::U32) => u32::try_from(*n).ok().map(Linear::literal),
            Expr::Binary {
                op: Op::Add,
                lhs,
                rhs,
            } => self.linear(lhs)?.add(self.linear(rhs)?),
            Expr::Binary {
                op: Op::Mul,
                lhs,
                rhs,
            } => {
                let (a, b) = (self.linear(lhs)?, self.linear(rhs)?);
                a.scale(b).or_else(|| b.scale(a))
            }
            _ if *e == tid_x() => Some(Linear([1, 0, 0, 0, 0, 0, 0])),
            _ if *e == tid_y() => Some(Linear([0, 1, 0, 0, 0, 0, 0])),
            _ if *e == bid_x() => Some(Linear([0, 0, 1, 0, 0, 0, 0])),
            _ if *e == bid_y() => Some(Linear([0, 0, 0, 1, 0, 0, 0])),
            _ if *e == bdim_x() => Some(Linear::literal(self.tile[0])),
            _ => None,
        };
        result.ok_or(invalid)
    }

    fn bound(&self, e: &Expr) -> Option<(Linear, &'static str)> {
        let Expr::Binary {
            op: Op::Lt,
            lhs,
            rhs,
        } = e
        else {
            return None;
        };
        Some((self.linear(lhs).ok()?, self.dimension(rhs)?))
    }

    pub(super) fn region(&self, cond: &Expr, in_loop: bool) -> Result<Region> {
        let invalid = "expected both row and column bounds for the scheduled tile";
        let Expr::Binary {
            op: Op::And,
            lhs,
            rhs,
        } = cond
        else {
            return Err(invalid);
        };
        let pair = [
            self.bound(lhs).ok_or(invalid)?,
            self.bound(rhs).ok_or(invalid)?,
        ];
        let choices = if in_loop {
            [Region::Left, Region::Right]
        } else {
            [Region::Direct, Region::Swapped]
        };
        for region in choices {
            let [a, b] = region.axes(self.tile);
            if pair == [a, b] || pair == [b, a] {
                if region == Region::Swapped && self.tile[0] != self.tile[1] {
                    return Err("swapped guards require a square tile");
                }
                return Ok(region);
            }
        }
        Err(invalid)
    }

    pub(super) fn check_index(&self, e: &Expr, region: Region) -> Result<()> {
        let invalid = "expected a guarded row-major address with the matching stride";
        let Expr::Binary {
            op: Op::Add,
            lhs,
            rhs,
        } = e
        else {
            return Err(invalid);
        };
        let [(row, _), (col, stride)] = region.axes(self.tile);
        for (product, offset) in [(lhs, rhs), (rhs, lhs)] {
            if let Expr::Binary {
                op: Op::Mul,
                lhs,
                rhs,
            } = product.as_ref()
                && self.linear(offset) == Ok(col)
                && ((self.dimension(rhs) == Some(stride) && self.linear(lhs) == Ok(row))
                    || (self.dimension(lhs) == Some(stride) && self.linear(rhs) == Ok(row)))
            {
                return Ok(());
            }
        }
        Err(invalid)
    }
}
