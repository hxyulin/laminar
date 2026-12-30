//! Explicit whole-entry placement between two already compiled integer plans.
use anyhow::{Context as _, bail};
use laminar_core::lang::host::{Device, IntTensor, IntegerPrimitive, IntegerProgram, Launch};

use super::{Execution, HostExecutable, integer::Pipeline};

/// Caller-supplied estimates for one invocation of an entire compiled plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerCosts {
    /// Fixed overhead including any queue delay.
    pub startup_ns: u64,
    /// Compute cost per original input element, across all stages.
    pub compute_ns_per_element: u64,
    /// Cost per byte of Metal tensor upload or readback.
    pub transfer_ns_per_byte: u64,
    /// Budget for logical tensor and scratch storage on the candidate device.
    pub max_bytes: u64,
}

/// A decision and its conservative capacity estimates, before execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlacementChoice {
    /// Original explicit executor of the selected entry.
    pub device: Device,
    /// Startup, compute and transfer estimate in nanoseconds.
    pub estimated_ns: u128,
    /// Tensor and scratch storage charged to this candidate.
    pub working_bytes: u64,
    /// Tensor bytes crossing the host/Metal boundary, including status reads.
    pub transfer_bytes: u64,
    /// Reason the alternative was ineligible, if any.
    pub excluded_alternative: Option<&'static str>,
}

impl std::fmt::Display for PlacementChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "selected {:?} (estimated {} ns)",
            self.device, self.estimated_ns
        )
    }
}

/// Borrow a checked pair of explicit plans. Costs supplied to each method
/// always follow constructor argument order. A missing cost disables a plan.
pub struct IntegerPlacement<'a> {
    plans: [&'a Pipeline; 2],
}

fn pipeline(plan: &HostExecutable) -> anyhow::Result<&Pipeline> {
    let Execution::Integer(p) = &plan.0 else {
        bail!("placement requires compiled integer plans")
    };
    Ok(p)
}

impl<'a> IntegerPlacement<'a> {
    /// Require one CPU entry and one Metal entry of the same checked module.
    pub fn new(first: &'a HostExecutable, second: &'a HostExecutable) -> anyhow::Result<Self> {
        let first = pipeline(first)?;
        let second = pipeline(second)?;
        first.program.check_placement_pair(&second.program)?;
        Ok(Self {
            plans: [first, second],
        })
    }

    /// Compare eligible plans without dispatching. Ties favor the first plan.
    pub fn choose(
        &self,
        len: usize,
        costs: [Option<IntegerCosts>; 2],
    ) -> anyhow::Result<PlacementChoice> {
        let launch = IntegerProgram::plan(len)?;
        let options = std::array::from_fn(|i| {
            let plan = self.plans[i];
            estimate(
                &plan.program,
                plan.is_bounded(),
                plan.metal_buffer_limit(),
                launch,
                costs[i],
            )
        });
        select(options)
    }

    /// Choose once and run the selected plan. A failure keeps its diagnostic
    /// and the choice as context. No execution error triggers another attempt.
    pub fn run(
        &self,
        input: &IntTensor,
        scalars: &[i64],
        costs: [Option<IntegerCosts>; 2],
    ) -> anyhow::Result<(PlacementChoice, IntTensor)> {
        let choice = self.choose(input.len(), costs)?;
        let first = self.plans[0].program.stages()[0].device();
        let plan = self.plans[usize::from(first != choice.device)];
        let output = plan.run(input, scalars).context(choice)?;
        Ok((choice, output))
    }
}

type Candidate = Result<PlacementChoice, &'static str>;

fn select(options: [Candidate; 2]) -> anyhow::Result<PlacementChoice> {
    match options {
        [Ok(a), Ok(b)] => Ok(if a.estimated_ns <= b.estimated_ns {
            a
        } else {
            b
        }),
        [Ok(choice), Err(reason)] | [Err(reason), Ok(choice)] => Ok(PlacementChoice {
            excluded_alternative: Some(reason),
            ..choice
        }),
        [Err(a), Err(b)] => bail!("no eligible plan (first: {a}, second: {b})"),
    }
}

// Prefix::run allocates one group-sum buffer per recursive level.
fn group_words(launch: Launch) -> u64 {
    let mut groups = launch.grid[0];
    let mut count = u64::from(groups);
    while groups > 1 {
        groups = groups.div_ceil(launch.block[0]);
        count += u64::from(groups);
    }
    count
}

fn estimate(
    program: &IntegerProgram,
    bounded: bool,
    metal_limit: Option<usize>,
    launch: Launch,
    costs: Option<IntegerCosts>,
) -> Candidate {
    let costs = costs.ok_or("unavailable")?;
    let device = program.stages()[0].device();
    let n = u64::from(launch.len);
    let mut working = 0_u64;
    let mut transfer = 0_u64;
    // All single-buffer products fit in u64 because launch.len is u32.
    // Accumulation across arbitrary numbers of stages is checked separately.
    let mut largest = 4 * n;
    if device == Device::Cpu {
        // Reserve every result slot at full length, plus the largest scratch
        // requirement. A map stages input, output and status. A primitive
        // can have one u64 range total and one u32 carry per lane.
        working = n * program.input_type().width() as u64;
        let mut scratch = 0;
        for stage in program.stages() {
            let output = n * stage.output_type().width() as u64;
            working = working.checked_add(output).ok_or("tensor size overflow")?;
            scratch = scratch.max(if stage.primitive().is_some() {
                12 * n + 4
            } else {
                n * stage.input_type().width() as u64 + output + 4 * n
            });
        }
        if program.validator().is_some() {
            working = working.checked_add(4 * n).ok_or("offset size overflow")?;
        }
        working = working
            .checked_add(scratch)
            .ok_or("scratch size overflow")?;
    } else if bounded {
        // Byte input and five words per lane (prefix, result, two status
        // buffers and source offsets). The host also reads the final count.
        working = 21 * n + 4 * group_words(launch);
        transfer = 13 * n
            + if program.validator().is_some() {
                4 * n
            } else {
                0
            }
            + if n > 0 { 4 } else { 0 };
    } else if n > 0 {
        // Each staged Metal dispatch releases all its buffers before the next.
        let wide = 8 * n;
        let sums = 8 * group_words(launch);
        for stage in program.stages() {
            let io = n * (stage.input_type().width() + stage.output_type().width()) as u64;
            let (storage, traffic) = match stage.primitive() {
                None => (io + 4 * n, io + 4 * n),
                Some(op) => {
                    largest = wide;
                    if op == IntegerPrimitive::Compact {
                        (wide + sums.max(io), wide + io + 8)
                    } else {
                        (wide + sums, 2 * wide)
                    }
                }
            };
            working = working.max(storage);
            transfer = transfer
                .checked_add(traffic)
                .ok_or("transfer size overflow")?;
        }
    }
    if metal_limit.is_some_and(|limit| largest > limit as u64) {
        return Err("Metal buffer limit exceeded");
    }
    if working > costs.max_bytes {
        return Err("memory budget exceeded");
    }
    let compute =
        u128::from(costs.startup_ns) + u128::from(n) * u128::from(costs.compute_ns_per_element);
    let estimated_ns = compute
        .checked_add(u128::from(transfer) * u128::from(costs.transfer_ns_per_byte))
        .ok_or("cost overflow")?;
    Ok(PlacementChoice {
        device,
        estimated_ns,
        working_bytes: working,
        transfer_bytes: transfer,
        excluded_alternative: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use laminar_core::lang::host::HostProgram;

    const COST: IntegerCosts = IntegerCosts {
        startup_ns: 2,
        compute_ns_per_element: 3,
        transfer_ns_per_byte: 5,
        max_bytes: u64::MAX,
    };

    #[test]
    fn offline_limits_and_transfer_costs() -> anyhow::Result<()> {
        let source = include_str!("../../../../examples/host/postfix.lam")
            .replace("Cpu::new()", "Gpu::new(0)");
        let parsed = HostProgram::parse(&source, "main")?;
        let gpu = parsed.integer().unwrap();
        let launch = IntegerProgram::plan(257)?;
        let quote = |bounded, limit, costs| estimate(gpu, bounded, Some(limit), launch, costs);
        let bounded = quote(true, 4 * 257, Some(COST)).unwrap();
        assert_eq!(bounded.transfer_bytes, 17 * 257 + 4);
        assert_eq!(bounded.working_bytes, 21 * 257 + 4 * (2 + 1));
        assert_eq!(bounded.estimated_ns, 2 + 3 * 257 + 5 * (17 * 257 + 4));
        let staged = quote(false, 8 * 257, Some(COST)).unwrap();
        assert_eq!(staged.transfer_bytes, 28 * 257 + 8);
        assert_eq!(staged.working_bytes, 10 * 257);
        let limit = quote(false, 8 * 257 - 1, Some(COST));
        let missing = quote(true, usize::MAX, None);
        let budget = quote(
            true,
            usize::MAX,
            Some(IntegerCosts {
                max_bytes: bounded.working_bytes - 1,
                ..COST
            }),
        );
        assert!(select([limit, missing]).is_err());
        assert!(select([missing, budget]).is_err());
        assert_eq!(
            select([budget, Ok(staged)])?.excluded_alternative,
            Some("memory budget exceeded")
        );
        assert_eq!(
            select([Ok(bounded), limit])?.excluded_alternative,
            Some("Metal buffer limit exceeded")
        );
        Ok(())
    }
}
