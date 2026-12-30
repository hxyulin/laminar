//! Opt-in entry point for the experimental host language.

use std::{fs, path::PathBuf};

use anyhow::{Context as _, bail, ensure};
use clap::{Arg, ArgAction, ArgGroup, ArgMatches, Command, ValueHint, value_parser};
use laminar_core::dsl::ArgRole;
use laminar_core::lang::host::{
    Device, F32Input, HostIr, HostPlan, HostProgram, IntTensor, IntType, IntegerPrimitive,
    IntegerProgram, Launch, MatrixRef, OutputShape, validate_matmul, validate_matrices,
};
use laminar_runtime::host::{CPU_USES_KEEL, CPU_VARIANT, HostExecutable, WordExecutable};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod sequential;
mod source;

pub(crate) use sequential::{frontend_options, uses_laminar_frontend, with_frontend};

pub(crate) fn command() -> Command {
    sequential::options(Command::new("host")
        .about("Check a host program, run it on CPU or Metal, or emit standalone CPU Rust")
        .arg(
            Arg::new("file")
                .required_unless_present("cpu-info")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf)),
        )
        .arg(
            Arg::new("module")
                .long("module")
                .value_name("FILE")
                .value_hint(ValueHint::FilePath)
                .value_parser(value_parser!(PathBuf))
                .action(ArgAction::Append)
                .conflicts_with_all(["load-plan", "cpu-info"])
                .help("Append a file containing mod declarations. Repeat in source order"),
        )
        .arg(
            Arg::new("entry")
                .long("entry")
                .default_value("main")
                .help("Host function owning the input tensors"),
        )
        .arg(Arg::new("input").long("input").value_name("JSON").help(
            r#"Run with named tensors, typed scalars and u32 counts. Use {"x":[1,2]} for a vector or {"x":{"shape":[1,2],"data":[1,2]}} for a row-major matrix. A lone vector can also be a bare array. A u8 vector accepts a JSON string as UTF-8 bytes."#,
        ))
        .arg(
            Arg::new("plan")
                .long("plan")
                .value_name("N|RxC|MxNxK")
                .help("Plan a vector (257), matrix (2x3) or matrix product (MxNxK). Dynamic plans show possible paths without opening devices"),
        )
        .arg(
            Arg::new("format")
                .long("format")
                .action(ArgAction::SetTrue)
                .help("Print canonical source to stdout"),
        )
        .arg(
            Arg::new("emit-rust")
                .long("emit-rust")
                .action(ArgAction::SetTrue)
                .help("Print a dependency-free Rust module for a CPU entry"),
        )
        .arg(Arg::new("emit-plan").long("emit-plan").action(ArgAction::SetTrue).help("Export a versioned source plan as JSON"))
        .arg(Arg::new("load-plan").long("load-plan").action(ArgAction::SetTrue).conflicts_with_all(["entry","cpu-info"]).help("Read and recheck an exported host plan"))
        .arg(Arg::new("cpu-info")
            .long("cpu-info")
            .action(ArgAction::SetTrue)
            .conflicts_with("file")
            .help("Print process parallelism, system core classes and placement capabilities as JSON"))
        .group(ArgGroup::new("action").args(["input", "input-file", "plan", "format", "emit-rust", "emit-bytecode", "emit-keel", "bootstrap", "emit-plan", "cpu-info"])))
}

pub(crate) fn run(args: &ArgMatches) -> anyhow::Result<()> {
    if args.get_flag("cpu-info") {
        let info = laminar_core::lang::host::Cpu::info().map_err(anyhow::Error::msg)?;
        let classes: Vec<_> = info
            .classes
            .iter()
            .map(|c| {
                serde_json::json!({
                    "id": c.id, "name": c.name, "rank": c.rank,
                    "physical_cores": c.physical_cores, "logical_cpus": c.logical_cpus,
                })
            })
            .collect();
        println!(
            "{}",
            serde_json::json!({
                "parallelism": info.parallelism, "physical_cores": info.physical_cores,
                "logical_cpus": info.logical_cpus, "supports_affinity": info.supports_affinity,
                "has_core_topology": info.has_core_topology, "classes": classes,
            })
        );
        return Ok(());
    }
    run_file(args)
}

fn run_file(args: &ArgMatches) -> anyhow::Result<()> {
    let file = args.get_one::<PathBuf>("file").expect("required by clap");
    let entry = args.get_one::<String>("entry").expect("defaulted by clap");
    let file_name = || file.display().to_string();
    let (source, modules) = source::read(file, args)?;
    if let Some(seed) = args.get_one::<PathBuf>("compiler-bytecode") {
        return sequential::compile_with(args, seed, source.as_bytes(), &modules)
            .with_context(file_name);
    }
    let plan = if args.get_flag("load-plan") {
        HostPlan::from_json(&source)
    } else {
        HostPlan::new(source, entry.clone()).map_err(|err| modules.parse_error(err))
    }
    .with_context(file_name)?;
    if args.get_flag("emit-plan") {
        println!("{}", plan.to_json()?);
        return Ok(());
    }
    let program = plan.program();
    let entry = plan.entry();
    if sequential::run(args, program, plan.source())
        .map_err(|err| modules.runtime_error(err))
        .with_context(file_name)?
    {
        return Ok(());
    }
    let compile = || HostExecutable::compile(program).with_context(file_name);
    if args.get_flag("format") {
        print!("{program}");
    } else if args.get_flag("emit-rust") {
        let rust = program.emit_rust().with_context(file_name)?;
        print!("{rust}");
    } else if let Some(size) = args.get_one::<String>("plan") {
        let shape = PlanShape::parse(program, size).with_context(file_name)?;
        if let Some(integer) = program.integer() {
            let PlanShape::Vector(n) = shape else {
                bail!("expected a vector length")
            };
            return plan_integer(entry, integer, n);
        }
        let executable = compile()?;
        let launch = match shape {
            PlanShape::Vector(len) => executable.plan(len),
            PlanShape::Matrix(dims) => executable.plan_matrix(dims),
            PlanShape::Product(dims) => executable.plan_matmul(dims),
        }
        .with_context(file_name)?;
        print_plan(entry, program, &executable, launch, shape)?;
    } else if let Some(json) = args.get_one::<String>("input") {
        let output = run_json(program, json)
            .map_err(|err| modules.runtime_error(err))
            .with_context(file_name)?;
        println!("{output}");
    } else if program.flow().is_some() {
        println!(
            "checked {entry} (dynamic control flow, {} dispatch sites)",
            program.stages().len()
        );
    } else {
        print!("checked {entry}");
        if let Some(integer) = program.integer() {
            for stage in integer.stages() {
                if stage.primitive().is_some() {
                    print!(" -> {:?}.{}", stage.device(), stage.name());
                } else {
                    print!(" -> {:?}.run({})", stage.device(), stage.name());
                }
            }
            if let Some(code) = integer.bytecode() {
                print!(
                    " (sequential host, {} instructions)",
                    code.instruction_count()
                );
            }
            if let Some(name) = integer.validator() {
                print!(" -> {name}");
            }
        }
        for stage in program.stages() {
            print!(" -> {:?}.run({})", stage.device(), stage.kernel_name());
        }
        println!();
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Matrix {
    shape: [usize; 2],
    data: Vec<f32>,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Field {
    Vector(Vec<f32>),
    Matrix(Matrix),
}

enum Tensors {
    Vectors(Vec<Vec<f32>>),
    Matrices(Vec<Matrix>),
}

struct Arguments {
    tensors: Tensors,
    scalars: Vec<f32>,
    counts: Vec<u32>,
}

fn run_json(program: &HostProgram, json: &str) -> anyhow::Result<String> {
    if let Some(integer) = program.integer() {
        return run_integer(program, integer, json);
    }
    let args = arguments(program, json)?;
    let (output, shape) = match args.tensors {
        Tensors::Vectors(vectors) => {
            let slices: Vec<_> = vectors.iter().map(Vec::as_slice).collect();
            let values = HostExecutable::compile(program)?.run_outputs(
                &slices,
                &args.scalars,
                &args.counts,
            )?;
            (values, None)
        }
        Tensors::Matrices(matrices) => {
            let inputs: Vec<_> = matrices
                .iter()
                .map(|m| MatrixRef {
                    shape: m.shape,
                    data: &m.data,
                })
                .collect();
            // Reject invalid shapes before preparing even a static Metal pipeline.
            let shape = if program.is_matmul() {
                let [m, n, _] = validate_matmul(&inputs).map_err(anyhow::Error::msg)?;
                [m as usize, n as usize]
            } else {
                validate_matrices(&inputs, program.inputs().len()).map_err(anyhow::Error::msg)?;
                inputs[0].shape
            };
            let values = HostExecutable::compile(program)?.run_matrix_outputs(
                &inputs,
                &args.scalars,
                &args.counts,
            )?;
            (values, Some(shape))
        }
    };
    // serde_json would silently encode NaN and infinity as null.
    ensure!(
        output.iter().flatten().all(|v| v.is_finite()),
        "non-finite f32 output cannot be represented in JSON"
    );
    ensure!(
        output.len() == program.outputs().len(),
        "wrong host result count"
    );
    let fields: Vec<_> = output
        .into_iter()
        .zip(program.outputs())
        .map(|(data, layout)| match (shape, layout) {
            (Some([rows, cols]), OutputShape::Transposed) => Field::Matrix(Matrix {
                shape: [cols, rows],
                data,
            }),
            (Some(shape), OutputShape::Full) => Field::Matrix(Matrix { shape, data }),
            _ => Field::Vector(data),
        })
        .collect();
    Ok(if let [field] = fields.as_slice() {
        serde_json::to_string(field)?
    } else {
        serde_json::to_string(&fields)?
    })
}

fn plan_integer(entry: &str, integer: &IntegerProgram, n: usize) -> anyhow::Result<()> {
    let launch = IntegerProgram::plan(n)?;
    if integer.stages().is_empty() {
        println!("entry={entry} len={n}");
    } else {
        println!(
            "entry={entry} len={n} block={:?} grid={:?}",
            launch.block, launch.grid
        );
    }
    if let Some(code) = integer.bytecode() {
        println!(
            "backend={} instructions={} input=u8 output=u32[_]",
            WordExecutable::BACKEND,
            code.instruction_count()
        );
    }
    if integer.bounded_metal_plan() {
        println!("plan=bounded-metal fused=compact+map intermediate_count_reads=0");
    }
    for stage in integer.stages() {
        let backend = match stage.device() {
            Device::Cpu if stage.primitive().is_some() => "cpu-workers",
            Device::Cpu if CPU_USES_KEEL => "cpu-keel-jit",
            Device::Cpu => "cpu-block-ir",
            Device::Gpu(_) => "metal",
        };
        let input = stage.input_type();
        let output = stage.output_type();
        let op = if stage.primitive().is_some() {
            "primitive"
        } else {
            "kernel"
        };
        print!(
            "{op}={} device={:?} backend={backend} input={input} output={output}",
            stage.name(),
            stage.device()
        );
        let bound = if stage.dynamic_input() { "<=" } else { "=" };
        print!(" input_bytes{bound}{}", n * input.width());
        match stage.primitive() {
            Some(IntegerPrimitive::Compact) => println!(
                " mask_bytes{bound}{} output_bytes<={} len<={n}",
                launch.bytes_per_buffer,
                n * output.width()
            ),
            Some(_) => println!(
                " output_bytes{bound}{} checked_total=u32",
                n * output.width()
            ),
            None => println!(
                " output_bytes{bound}{} status_bytes{bound}{}",
                n * output.width(),
                launch.bytes_per_buffer
            ),
        }
    }
    if let Some(name) = integer.validator() {
        println!("check={name} backend=host order=sequential");
    }
    Ok(())
}

fn byte_input(field: Value) -> serde_json::Result<Vec<u8>> {
    match field {
        Value::String(text) => Ok(text.into_bytes()),
        other => serde_json::from_value(other),
    }
}

fn run_integer(
    program: &HostProgram,
    integer: &IntegerProgram,
    json: &str,
) -> anyhow::Result<String> {
    let name = &program.inputs()[0].name;
    let mut fields = match serde_json::from_str(json)? {
        Value::Object(fields) => fields,
        array @ (Value::Array(_) | Value::String(_)) if integer.scalars().is_empty() => {
            [(name.clone(), array)].into_iter().collect()
        }
        _ => bail!("expected an object with integer arguments"),
    };
    let field = fields
        .remove(name)
        .with_context(|| format!("missing tensor {name}"))?;
    let ty = integer.input_type();
    let input = match ty {
        IntType::U8 => byte_input(field).map(IntTensor::U8),
        IntType::U32 => serde_json::from_value(field).map(IntTensor::U32),
        IntType::I32 => serde_json::from_value(field).map(IntTensor::I32),
    }
    .with_context(|| format!("expected a {ty} vector for {name}"))?;
    let mut scalars = Vec::new();
    for (name, ty) in integer.scalars() {
        let val = fields
            .remove(name)
            .and_then(|v| v.as_i64())
            .filter(|&v| ty.contains(v))
            .with_context(|| format!("expected a {ty} scalar for {name}"))?;
        scalars.push(val);
    }
    if let Some(name) = fields.keys().next() {
        bail!("unknown entry parameter {name}");
    }
    let output = HostExecutable::compile(program)?.run_integer(&input, &scalars)?;
    Ok(serde_json::to_string(&output)?)
}

// Bind JSON fields in declaration order, regardless of their order in the object.
fn arguments(program: &HostProgram, json: &str) -> anyhow::Result<Arguments> {
    let mut fields = match serde_json::from_str(json).context("expected valid JSON input")? {
        Value::Object(fields) => fields,
        array @ Value::Array(_)
            if program.inputs().len() == 1
                && !program.is_matrix()
                && program.scalars().is_empty()
                && program.counts().is_empty() =>
        {
            [(program.inputs()[0].name.clone(), array)]
                .into_iter()
                .collect()
        }
        _ => bail!("expected a JSON object with a field for each entry parameter"),
    };
    let mut tensors = if program.is_matrix() {
        Tensors::Matrices(Vec::new())
    } else {
        Tensors::Vectors(Vec::new())
    };
    for input in program.inputs() {
        let name = &input.name;
        let field = fields
            .remove(name)
            .with_context(|| format!("missing tensor `{name}`"))?;
        match &mut tensors {
            Tensors::Vectors(vectors) => {
                let values: Vec<f32> = serde_json::from_value(field)
                    .with_context(|| format!("expected a rank-one f32 array for `{name}`"))?;
                check_finite(name, &values)?;
                if let Some(first) = vectors.first() {
                    ensure!(
                        values.len() == first.len(),
                        "tensor `{name}` has length {}, expected {} to match `{}`",
                        values.len(),
                        first.len(),
                        program.inputs()[0].name
                    );
                }
                vectors.push(values);
            }
            Tensors::Matrices(matrices) => {
                ensure!(
                    field.is_object(),
                    "expected a matrix object with shape and data for `{name}`"
                );
                let matrix: Matrix = serde_json::from_value(field).with_context(|| {
                    format!("expected shape [rows, columns] and flat f32 data for `{name}`")
                })?;
                check_finite(name, &matrix.data)?;
                matrices.push(matrix);
            }
        }
    }
    let mut scalars = Vec::new();
    for name in program.scalars() {
        let field = fields
            .remove(name)
            .with_context(|| format!("missing scalar `{name}`"))?;
        let value: f32 = serde_json::from_value(field)
            .with_context(|| format!("expected a scalar f32 for `{name}`"))?;
        ensure!(
            value.is_finite(),
            "scalar `{name}` exceeds finite f32 range"
        );
        scalars.push(value);
    }
    let mut counts = Vec::new();
    for name in program.counts() {
        let field = fields
            .remove(name)
            .with_context(|| format!("missing count `{name}`"))?;
        counts.push(
            serde_json::from_value(field)
                .with_context(|| format!("expected a u32 for `{name}`"))?,
        );
    }
    if let Some(name) = fields.keys().next() {
        bail!("unknown entry parameter `{name}`");
    }
    Ok(Arguments {
        tensors,
        scalars,
        counts,
    })
}

fn check_finite(name: &str, values: &[f32]) -> anyhow::Result<()> {
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "tensor `{name}` exceeds finite f32 range"
    );
    Ok(())
}

#[derive(Clone, Copy)]
enum PlanShape {
    Vector(usize),
    Matrix([usize; 2]),
    Product([usize; 3]),
}

impl PlanShape {
    fn parse(program: &HostProgram, text: &str) -> anyhow::Result<Self> {
        if program.is_matmul() {
            let mut parts = text.split('x');
            let (Some(m), Some(n), Some(k), None) =
                (parts.next(), parts.next(), parts.next(), parts.next())
            else {
                bail!("expected --plan MxNxK, e.g. 2x4x3");
            };
            Ok(Self::Product([m.parse()?, n.parse()?, k.parse()?]))
        } else if program.is_matrix() {
            let (rows, cols) = text
                .split_once('x')
                .context("expected --plan RxC, e.g. 2x3")?;
            let shape = [
                rows.parse().context("invalid row count")?,
                cols.parse().context("invalid column count")?,
            ];
            Ok(Self::Matrix(shape))
        } else {
            Ok(Self::Vector(
                text.parse().context("expected --plan N for a vector")?,
            ))
        }
    }

    fn describe(self, inputs: &[F32Input]) -> (String, String) {
        let input = &inputs[0];
        match self {
            Self::Vector(n) => (format!("{}={n}", input.length), n.to_string()),
            Self::Product([m, n, k]) => {
                let (cols, _) = inputs[1].columns.expect("right matrix has two axes");
                (
                    format!("{}={m} {cols}={n} {}={k}", input.length, inputs[1].length),
                    format!("{m}, {n}"),
                )
            }
            Self::Matrix([r, c]) => {
                let (columns, _) = input
                    .columns
                    .expect("matrix input checked when parsing --plan");
                (
                    format!("{}={r} {columns}={c}", input.length),
                    format!("{r}, {c}"),
                )
            }
        }
    }
}

fn print_buffer_accesses(stages: &[laminar_core::lang::host::HostIr]) {
    for stage in stages {
        let accesses = stage.buffer_accesses();
        if !accesses.is_empty() {
            let roles = accesses
                .iter()
                .map(|access| {
                    let mode = match access.role {
                        ArgRole::State => "read/write",
                        ArgRole::Output => "write",
                        _ => "read",
                    };
                    format!("{mode} {}", access.name)
                })
                .collect::<Vec<_>>();
            println!(
                "kernel={} buffers=[{}]",
                stage.kernel_name(),
                roles.join(", ")
            );
        }
    }
}

fn print_block_plan(stages: &[HostIr], shape: PlanShape, has_views: bool) -> anyhow::Result<()> {
    for ir in stages {
        // A checked buffer call always covers the entry. Other maps
        // may work on views whose lengths are unknown until runtime.
        if has_views && ir.buffer_accesses().is_empty() {
            continue;
        }
        let shape = if let PlanShape::Product(dims @ [m, n, k]) = shape {
            if ir.is_matmul() {
                let stage = ir.plan_matmul_for(dims)?;
                println!(
                    "kernel={} grid={:?} block={:?} input_bytes={:?} output_shape=[{m}, {n}] output_bytes={} shared_bytes={} k_tiles={} barriers_per_tile={}",
                    ir.kernel_name(),
                    stage.grid,
                    stage.block,
                    [m * k * size_of::<f32>(), k * n * size_of::<f32>()],
                    stage.bytes_per_buffer,
                    ir.shared_bytes(),
                    k.div_ceil(stage.block[0] as usize),
                    ir.barriers_per_tile()
                );
                continue;
            }
            PlanShape::Matrix(match ir.outputs()[0] {
                OutputShape::Left => [m, k],
                OutputShape::Right => [k, n],
                _ => [m, n],
            })
        } else {
            shape
        };
        let stage = match shape {
            PlanShape::Product(_) => unreachable!("matrix product handled above"),
            PlanShape::Vector(n) => ir.plan_for(n)?,
            PlanShape::Matrix([rows, cols]) if ir.is_rows() => {
                if cols == 0 {
                    println!("kernel={} requires nonzero columns", ir.kernel_name());
                    continue;
                }
                let mut dispatch = ir.plan_matrix_for([rows, cols])?;
                dispatch.grid = [u32::try_from(rows)?, 1, 1];
                dispatch
            }
            PlanShape::Matrix([rows, _]) if ir.outputs()[0] == OutputShape::Rows => {
                ir.plan_for(rows)?
            }
            PlanShape::Matrix(dims) => ir.plan_matrix_for(dims)?,
        };
        println!(
            "kernel={} grid={:?} block={:?} bytes_per_buffer={}",
            ir.kernel_name(),
            stage.grid,
            stage.block,
            stage.bytes_per_buffer
        );
        if let PlanShape::Matrix([rows, cols]) = shape
            && ir.shared_bytes() != 0
        {
            let dims = if ir.is_transpose() {
                [cols, rows]
            } else {
                [rows, cols]
            };
            println!(
                "output_shape={dims:?} shared_bytes={} sync(cta, shared) barriers_per_tile={}",
                ir.shared_bytes(),
                ir.barriers_per_tile()
            );
        }
    }
    Ok(())
}

fn print_executors(
    stages: &[laminar_core::lang::host::HostIr],
    flow: &laminar_core::lang::host::Flow,
) {
    if stages
        .iter()
        .any(|ir| ir.device() == laminar_core::lang::host::Device::Cpu)
    {
        println!("cpu_variant={CPU_VARIANT} placement=unpinned");
        if flow.job_sites > flow.gpu_job_sites {
            println!(
                "cpu_submit_sites={} completion=join same_executor=serial",
                flow.job_sites - flow.gpu_job_sites
            );
        }
    }
    if flow.upload_sites > 0 || flow.download_sites > 0 {
        println!(
            "gpu_upload_sites={} gpu_download_sites={}",
            flow.upload_sites, flow.download_sites
        );
    }
    if flow.queue_sites > 0 || flow.gpu_job_sites > 0 {
        println!(
            "gpu_queue_sites={} gpu_submit_sites={} ordering=per-queue completion=join overlap=unspecified",
            flow.queue_sites, flow.gpu_job_sites
        );
    }
}

fn print_dynamic_plan(
    entry: &str,
    program: &HostProgram,
    shape: PlanShape,
    bindings: &str,
    launch: Launch,
) -> anyhow::Result<()> {
    let stages = program.stages();
    if let Some(flow) = program.flow() {
        println!(
            "entry={entry} {bindings} dispatch_sites={} dispatches=path-dependent",
            stages.len()
        );
        print_executors(stages, flow);
        for (index, ir) in stages.iter().enumerate() {
            if let Some(graph) = &ir.dispatch.graph {
                println!(
                    "stage={} graph={graph} kernel={} device={:?}",
                    index + 1,
                    ir.kernel_name(),
                    ir.device()
                );
            }
        }
        print_buffer_accesses(stages);
        let has_blocks = stages.iter().any(|ir| ir.block_threads().is_some());
        if has_blocks {
            print_block_plan(stages, shape, flow.has_views)?;
        }
        if flow.has_views {
            let result = if flow.dynamic_result {
                "_".to_owned()
            } else {
                program.inputs()[0].length.to_string()
            };
            let result = if program.outputs().len() == 2 {
                format!("(f32[{result}], f32[{result}])")
            } else {
                format!("f32[{result}]")
            };
            println!(
                "input_bytes={} map_lengths=operand-dependent result={result}",
                launch.bytes_per_buffer
            );
        } else if !has_blocks
            && stages
                .iter()
                .any(|ir| ir.is_rows() || ir.outputs().len() > 1)
        {
            let rows = match shape {
                PlanShape::Matrix([rows, _]) => rows,
                PlanShape::Vector(_) => 0,
                PlanShape::Product([m, _, _]) => m,
            };
            for ir in stages {
                if matches!(shape, PlanShape::Matrix([_, 0]))
                    && (ir.is_rows() || ir.outputs().contains(&OutputShape::Rows))
                {
                    println!("kernel={} requires nonzero columns", ir.kernel_name());
                    continue;
                }
                let grid = if ir.is_rows() {
                    [rows as u32, 1, 1]
                } else if ir.outputs()[0] == OutputShape::Rows {
                    laminar_core::lang::host::HostIr::plan(rows)
                        .expect("row count fits checked matrix")
                        .grid
                } else {
                    launch.grid
                };
                let sizes: Vec<_> = ir
                    .outputs()
                    .iter()
                    .map(|layout| match layout {
                        OutputShape::Left
                        | OutputShape::Right
                        | OutputShape::Full
                        | OutputShape::Transposed => launch.bytes_per_buffer,
                        OutputShape::Rows => rows * size_of::<f32>(),
                    })
                    .collect();
                println!(
                    "kernel={} grid={grid:?} block={:?} output_bytes={sizes:?}",
                    ir.kernel_name(),
                    launch.block
                );
            }
        } else if !has_blocks {
            println!(
                "per_map grid={:?} block={:?} bytes_per_buffer={}",
                launch.grid, launch.block, launch.bytes_per_buffer
            );
        }
        print!("{program}");
    }
    Ok(())
}

fn print_plan(
    entry: &str,
    program: &HostProgram,
    executable: &HostExecutable,
    launch: Launch,
    shape: PlanShape,
) -> anyhow::Result<()> {
    let (bindings, dimensions) = shape.describe(program.inputs());
    let query = if matches!(shape, PlanShape::Vector(_)) {
        ".len()"
    } else {
        ""
    };
    let stages = program.stages();
    let len = launch.len;
    if program.flow().is_some() {
        return print_dynamic_plan(entry, program, shape, &bindings, launch);
    }
    let bytes = launch.bytes_per_buffer as u128;
    let mut total_in = 0;
    let mut total_out = 0;
    let mut names: Vec<_> = program
        .inputs()
        .iter()
        .map(|input| input.name.as_str())
        .collect();
    for (index, ir) in stages.iter().enumerate() {
        let device_name = executable.stage_device_name(index);
        let (variant, completion) = if device_name.is_some() {
            ("metal-block-ir-f32", "command-buffer-completion")
        } else {
            (CPU_VARIANT, "synchronous")
        };
        if stages.len() > 1 {
            print!("stage={} ", index + 1);
        }
        println!(
            "entry={} kernel={} variant={variant}",
            ir.entry_name(),
            ir.kernel_name()
        );
        if ir.device() == laminar_core::lang::host::Device::Cpu {
            let cpu = laminar_core::lang::host::Cpu::new().map_err(anyhow::Error::msg)?;
            println!("worker_budget={} placement=unpinned", cpu.threads());
        }
        if let Some(graph) = &ir.dispatch.graph {
            println!("graph={graph} at {}", ir.dispatch.span);
        }
        if let Some(name) = device_name {
            println!("metal_device={name:?} storage=shared");
        }
        let inputs: Vec<_> = ir.inputs.iter().map(|&i| names[i]).collect();
        let captures: Vec<_> = ir
            .captures
            .iter()
            .map(|&i| program.scalars()[i].as_str())
            .collect();
        println!(
            "bind={}{query} {bindings} device={:?} at {}",
            inputs[0],
            ir.device(),
            ir.open.span
        );
        if let Some(helper) = &ir.dispatch.helper {
            println!("inlined={} at {}", helper.name, helper.call);
        }
        let output = ir.output.as_deref().unwrap_or("return");
        println!(
            "inputs=[{}] captures=[{}] result={output}",
            inputs.join(","),
            captures.join(",")
        );
        names.push(output);
        println!(
            "input=f32[{dimensions}] output=fresh-f32[{dimensions}] grid={:?} block={:?}",
            launch.grid, launch.block
        );
        let (count, wait) = if len == 0 {
            (0, "none")
        } else {
            (1, completion)
        };
        let read_out = if device_name.is_some() || !CPU_USES_KEEL {
            bytes
        } else {
            0
        };
        let stage_in = read_out * inputs.len() as u128;
        total_in += stage_in;
        total_out += read_out;
        println!("dispatches={count} stage_in={stage_in}B read_out={read_out}B wait={wait}");
    }
    if stages.len() > 1 {
        let count = if len == 0 { 0 } else { stages.len() };
        println!("total dispatches={count} stage_in={total_in}B read_out={total_out}B");
    }
    Ok(())
}
