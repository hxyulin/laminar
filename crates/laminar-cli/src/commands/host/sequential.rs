use super::{
    Arg, ArgAction, ArgMatches, Command, HostExecutable, HostProgram, IntTensor, IntType, PathBuf,
    WordExecutable, ensure, fs, value_parser,
};
use anyhow::Context as _;
use laminar_core::lang::{
    ParseError,
    host::{Cpu, WordProgram},
    parser::{
        AssemblyPlanner, BarrierSynthesizer, BlockBindingParser, BlockExprParser, BlockFlowParser,
        BlockHelperParser, BlockMemoryParser, BlockParserFn, BlockTileParser, BlockViewParser,
        ClauseParser, ConstantEvaluator, DeclarationParser, DefinitionParser, DescriptorParser,
        ExpansionPlanner, ExpressionParser, Frontend, GenericParser, GenericPlanner,
        GraphDefinitionParser, GraphParser, InlinePlanner, InlineRenamer, ItemRouter, KernelParser,
        RewriteParser, RuleChecker, ScalarChecker, ScalarGrammar, ScheduleParser, SignatureChecker,
        SpecChecker, SpecIssue, SpecRequest, TextPlanner, TileParser, TypeChecker, TypeParser,
        ValueEvaluator,
    },
};
use laminar_runtime::KernelCache;
use std::path::Path;

pub(super) fn options(cmd: Command) -> Command {
    let cmd = pass_options(cmd, "compiler-bytecode");
    cmd.arg(Arg::new("input-file").long("input-file")
        .value_parser(value_parser!(PathBuf))
        .help("Read a byte vector directly from a file"))
    .arg(Arg::new("emit-bytecode").long("emit-bytecode").action(ArgAction::SetTrue)
        .help("Print verified sequential opcode, argument and byte offset triples as flat JSON"))
    .arg(Arg::new("emit-keel").long("emit-keel").action(ArgAction::SetTrue)
        .help("Print Keel IR for a verified sequential host program"))
    .arg(Arg::new("compiler-bytecode").long("compiler-bytecode")
        .value_parser(value_parser!(PathBuf))
        .conflicts_with_all(["entry", "cpu-info", "load-plan"])
        .help("Compile the source using a saved Laminar compiler instead of the Rust parser. Use with --bootstrap, --emit-bytecode, --emit-keel, --input or --input-file"))
    .arg(Arg::new("bootstrap").long("bootstrap").action(ArgAction::SetTrue)
        .help("Recompile this compiler twice and compare exact code, source offsets and a separate test program"))
    .arg(Arg::new("map-source").long("map-source").requires("input")
        .help("Compile a map expression with this program, then run it on the supplied u32 array"))
}

fn pass_options(cmd: Command, snapshot: &'static str) -> Command {
    cmd.arg(Arg::new("verifier-bytecode").long("verifier-bytecode")
        .value_parser(value_parser!(PathBuf))
        .requires(snapshot)
        .help("Check saved programs and compiler output with a Laminar verifier and compare its typed instruction effects with Rust"))
    .arg(Arg::new("lowerer-bytecode").long("lowerer-bytecode")
        .value_parser(value_parser!(PathBuf))
        .requires(snapshot)
        .help("Use a saved Laminar Keel lowerer for saved programs and compiler output. Check its IR against Rust before native execution"))
}

/// Frontend that turns kernel source into parsed modules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum FrontendKind {
    /// The Rust lexer and parser
    Rust,
    /// The lexer and parser written in Laminar
    Laminar,
}

pub(crate) fn frontend_options(cmd: Command) -> Command {
    let snapshot = |name: &'static str| {
        Arg::new(name)
            .long(name)
            .value_name("PATH")
            .value_hint(super::ValueHint::FilePath)
            .value_parser(value_parser!(PathBuf))
    };
    pass_options(cmd, "lexer-bytecode")
        .arg(
            Arg::new("frontend")
                .long("frontend")
                .value_parser(value_parser!(FrontendKind))
                .conflicts_with("lexer-bytecode")
                .help("Select the built-in frontend for .lam files. Defaults to rust"),
        )
        .arg(
            snapshot("lexer-bytecode")
                .help("Tokenize kernel source files with a saved Laminar lexer"),
        )
        .arg(
            snapshot("parser-bytecode")
                .requires("lexer-bytecode")
                .help("Parse kernels and expand generic templates with a saved Laminar parser"),
        )
}

/// Whether kernel source goes through a Laminar frontend, built in or saved.
pub(crate) fn uses_laminar_frontend(args: &ArgMatches) -> bool {
    args.contains_id("lexer-bytecode")
        || args.get_one::<FrontendKind>("frontend") == Some(&FrontendKind::Laminar)
}

/// Load the saved lexer and optional parser, or build the pair in the binary.
fn frontend_passes(args: &ArgMatches) -> anyhow::Result<(WordExecutable, Option<WordExecutable>)> {
    let Some(path) = args.get_one::<PathBuf>("lexer-bytecode") else {
        // Without a home directory or write access, compile on every run.
        let cache = KernelCache::default_dir().ok();
        let lexer = WordExecutable::builtin_lexer(cache.as_ref())?;
        let parser = WordExecutable::builtin_parser(cache.as_ref())?;
        return Ok((lexer, Some(parser)));
    };
    let passes = Passes::load(args)?;
    let lexer = passes.executable(path, "lexer")?;
    let parser = args
        .get_one::<PathBuf>("parser-bytecode")
        .map(|path| passes.executable(path, "parser"))
        .transpose()?;
    Ok((lexer, parser))
}

fn require_files(files: &[impl AsRef<Path>]) -> anyhow::Result<()> {
    for file in files {
        let file = file.as_ref();
        ensure!(
            file.is_file(),
            "the Laminar frontend requires existing files, got {}",
            file.display()
        );
    }
    Ok(())
}

/// Check a kernel body or schedule, or accept one that the parser is too old to check.
/// Rust repeats every check.
fn check_spec(
    parser: &WordExecutable,
    version: u32,
    request: SpecRequest<'_>,
) -> Result<Result<(), SpecIssue>, ParseError> {
    match request {
        SpecRequest::Attention(_) | SpecRequest::Moe(_) | SpecRequest::Schedule { .. }
            if version < 36 =>
        {
            Ok(Ok(()))
        }
        SpecRequest::Block(_) if version < 37 => Ok(Ok(())),
        _ => parser.check_spec(request),
    }
}

pub(crate) fn with_frontend<T>(
    args: &ArgMatches,
    files: &[impl AsRef<Path>],
    run: impl FnOnce(&Frontend<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    require_files(files)?;
    let (lexer, parser) = frontend_passes(args)?;
    match &parser {
        Some(parser) => with_parser(&lexer, parser, run),
        None => run(&Frontend::new(&|src: &str| lexer.tokenize(src))),
    }
}

/// Select the passes that the version of the parser supports.
fn with_parser<T>(
    lexer: &WordExecutable,
    parser: &WordExecutable,
    run: impl FnOnce(&Frontend<'_>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let lex = &|src: &str| lexer.tokenize(src);
    let version = parser.parser_version()?;
    let route: &ItemRouter<'_> = &|tokens| parser.route_item(tokens);
    let types: &TypeParser<'_> = &|tokens, request| parser.parse_type(tokens, request);
    let declarations: &DeclarationParser<'_> =
        &|tokens, request| parser.parse_declaration(tokens, request);
    let graph: &GraphParser<'_> =
        &|tokens, request, aliases| parser.parse_graph(tokens, request, aliases);
    let expressions: &ExpressionParser<'_> =
        &|tokens, request| parser.parse_expression(tokens, request);
    let rewrites: &RewriteParser<'_> = &|tokens| parser.parse_rewrite(tokens);
    let definitions: &DefinitionParser<'_> =
        &|input, request| parser.parse_definition(input, request);
    let generics: &GenericParser<'_> = &|input, request| parser.parse_generic(input, request);
    let graph_definitions: &GraphDefinitionParser<'_> =
        &|tokens, aliases| parser.parse_graph_definition(tokens, aliases);
    let kernels: &KernelParser<'_> = &|tokens, request| parser.parse_kernel(tokens, request);
    let block_memory: &BlockMemoryParser<'_> =
        &|tokens, request| parser.parse_block_memory(tokens, request);
    let block_tiles: &BlockTileParser<'_> =
        &|tokens, request| parser.parse_block_tiles(tokens, request);
    let block_views: &BlockViewParser<'_> =
        &|tokens, request| parser.parse_block_views(tokens, request);
    let block_helpers: &BlockHelperParser<'_> =
        &|tokens, request| parser.parse_block_helpers(tokens, request);
    let inline_renamer: &InlineRenamer<'_> =
        &|tokens, params| parser.inline_renames(tokens, params);
    let inline_planner: &InlinePlanner<'_> = &|request| parser.plan_inline(request);
    let signature_checker: &SignatureChecker<'_> =
        &|name, sig, def| parser.check_signature(name, sig, def);
    let constant_evaluator: &ConstantEvaluator<'_> =
        &|op, lhs, rhs| parser.evaluate_constant(op, lhs, rhs);
    let value_evaluator: &ValueEvaluator<'_> = &|request| parser.evaluate_value(request);
    let expansion_planner: &ExpansionPlanner<'_> = &|request| parser.plan_expansion(request);
    let assembly_planner: &AssemblyPlanner<'_> = &|request| parser.plan_assembly(request);
    let type_checker: &TypeChecker<'_> = &|request| parser.check_types(request);
    let rule_checker: &RuleChecker<'_> = &|request| parser.check_rules(request);
    let scalar_checker: &ScalarChecker<'_> = &|spec| parser.check_scalar(spec);
    let spec_checker: &SpecChecker<'_> = &|request| check_spec(parser, version, request);
    let barrier_synthesizer: &BarrierSynthesizer<'_> = &|kernel| parser.synthesize_barriers(kernel);
    let text_planner: &TextPlanner<'_> = &|request| parser.plan_text(request);
    let generic_planner: &GenericPlanner<'_> = &|request| parser.plan_generic(request);
    let block_flow: &BlockFlowParser<'_> =
        &|tokens, request| parser.parse_block_flow(tokens, request);
    let block_exprs: &BlockExprParser<'_> = &|tokens| parser.parse_block_expr(tokens);
    let blocks: &BlockParserFn<'_> = &|tokens, context| parser.parse_block(tokens, context);
    let block_bindings: &BlockBindingParser<'_> =
        &|tokens, request| parser.parse_block_binding(tokens, request);
    let descriptors: &DescriptorParser<'_> =
        &|tokens, request| parser.parse_descriptor(tokens, request);
    let tiles: &TileParser<'_> = &|tokens, container| parser.parse_tile(tokens, container);
    let schedules: &ScheduleParser<'_> = &|tokens, request| parser.parse_schedule(tokens, request);
    let clauses: &ClauseParser<'_> = &|tokens, request| parser.parse_clause(tokens, request);
    let scalars: &ScalarGrammar<'_> =
        &|tokens, request, registry| parser.parse_scalar(tokens, request, registry);
    run(&Frontend {
        lex,
        items: Some(&|tokens| parser.parse_module_items(tokens)),
        route: (version >= 10).then_some(route),
        types: (version >= 2).then_some(types),
        declarations: (version >= 3).then_some(declarations),
        graph: (version >= 4).then_some(graph),
        expressions: (version >= 5).then_some(expressions),
        rewrites: (version >= 6).then_some(rewrites),
        definitions: (version >= 7).then_some(definitions),
        generics: (version >= 8).then_some(generics),
        graph_definitions: (version >= 9).then_some(graph_definitions),
        kernels: (version >= 11).then_some(kernels),
        scalars: (version >= 12).then_some(scalars),
        clauses: (version >= 13).then_some(clauses),
        schedules: (version >= 14).then_some(schedules),
        descriptors: (version >= 15).then_some(descriptors),
        tiles: (version >= 15).then_some(tiles),
        blocks: (version >= 16).then_some(blocks),
        block_exprs: (version >= 17).then_some(block_exprs),
        block_flow: (version >= 18).then_some(block_flow),
        block_memory: (version >= 19).then_some(block_memory),
        block_tiles: (version >= 20).then_some(block_tiles),
        block_views: (version >= 21).then_some(block_views),
        block_helpers: (version >= 22).then_some(block_helpers),
        inline_renamer: (version >= 23).then_some(inline_renamer),
        inline_planner: (version >= 24).then_some(inline_planner),
        signature_checker: (version >= 25).then_some(signature_checker),
        constant_evaluator: (version >= 25).then_some(constant_evaluator),
        value_evaluator: (version >= 26).then_some(value_evaluator),
        generic_planner: (version >= 27).then_some(generic_planner),
        text_planner: (version >= 28).then_some(text_planner),
        expansion_planner: (version >= 29).then_some(expansion_planner),
        assembly_planner: (version >= 30).then_some(assembly_planner),
        type_checker: (version >= 31).then_some(type_checker),
        rule_checker: (version >= 32).then_some(rule_checker),
        scalar_checker: (version >= 33).then_some(scalar_checker),
        spec_checker: (version >= 35).then_some(spec_checker),
        barrier_synthesizer: (version >= 38).then_some(barrier_synthesizer),
        block_bindings: (version >= 16).then_some(block_bindings),
    })
}

/// Keep the same verifier and lowerer across all stages and probe programs.
#[derive(Default)]
struct Passes {
    verifier: Option<WordExecutable>,
    lowerer: Option<WordExecutable>,
}

impl Passes {
    fn load(args: &ArgMatches) -> anyhow::Result<Self> {
        let mut passes = Self::default();
        // Rust checks the first verifier before it can run. Use that image to
        // check itself and the lowerer before either can drive compilation.
        let mut verified = None;
        if let Some(path) = args.get_one::<PathBuf>("verifier-bytecode") {
            let program = passes.snapshot(path, "verifier")?;
            let initial =
                WordExecutable::compile(&program).context("preparing the saved verifier")?;
            verified = Some(
                initial
                    .verify_host(&program.words(), None)
                    .map_err(anyhow::Error::msg)
                    .context("checking the saved verifier with itself")?,
            );
            passes.verifier = Some(initial);
        }
        if let Some(path) = args.get_one::<PathBuf>("lowerer-bytecode") {
            ensure!(
                laminar_runtime::host::CPU_USES_KEEL,
                "Laminar lowering requires the Keel CPU backend"
            );
            let program = passes.snapshot(path, "lowerer")?;
            let initial = WordExecutable::compile(&program)?;
            let lowerer = WordExecutable::compile_with(&program, &initial)
                .context("lowering the saved lowerer")?;
            if let Some(program) = verified {
                passes.verifier = Some(
                    WordExecutable::compile_with(&program, &lowerer)
                        .context("lowering the saved verifier")?,
                );
            }
            passes.lowerer = Some(lowerer);
        }
        Ok(passes)
    }

    fn snapshot(&self, path: &Path, role: &str) -> anyhow::Result<WordProgram> {
        let bytes = fs::read(path).with_context(|| path.display().to_string())?;
        let words: Vec<u32> =
            serde_json::from_slice(&bytes).with_context(|| format!("reading {role} bytecode"))?;
        match &self.verifier {
            Some(verifier) => verifier.verify_host(&words, None),
            None => WordProgram::decode(&words),
        }
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("verifying {role} bytecode"))
    }

    fn executable(&self, path: &Path, role: &str) -> anyhow::Result<WordExecutable> {
        let program = self.snapshot(path, role)?;
        self.compile(&program)
            .with_context(|| format!("preparing the saved {role}"))
    }

    fn compile(&self, program: &WordProgram) -> anyhow::Result<WordExecutable> {
        match &self.lowerer {
            Some(emitter) => WordExecutable::compile_with(program, emitter),
            None => WordExecutable::compile(program),
        }
    }

    fn compile_host(
        &self,
        compiler: &WordExecutable,
        source: &[u8],
    ) -> Result<WordProgram, String> {
        match &self.verifier {
            Some(verifier) => compiler.compile_host_with(source, verifier),
            None => compiler.compile_host(source),
        }
    }
}

/// Keep this path independent of HostProgram and the Rust frontend, including
/// the separate test compilation during a bootstrap.
pub(super) fn compile_with(
    args: &ArgMatches,
    path: &Path,
    source: &[u8],
    modules: &super::source::Modules<'_>,
) -> anyhow::Result<()> {
    ensure!(
        args.get_flag("bootstrap")
            || args.get_flag("emit-bytecode")
            || args.get_flag("emit-keel")
            || args.contains_id("input")
            || args.contains_id("input-file"),
        "--compiler-bytecode requires --bootstrap, --emit-bytecode, --emit-keel, --input or --input-file"
    );
    let passes = Passes::load(args)?;
    let previous = passes.executable(path, "compiler")?;
    let first = passes
        .compile_host(&previous, source)
        .map_err(|message| modules.compiler_error(message))
        .context("compiling with the saved Laminar compiler")?;
    if args.get_flag("bootstrap") {
        let reference = passes
            .compile_host(&previous, PROBE.as_bytes())
            .map_err(anyhow::Error::msg)
            .context("compiling the separate program with the saved compiler")?;
        bootstrap(&first, source, &reference, &passes)
    } else if args.get_flag("emit-keel") {
        let text = match &passes.lowerer {
            Some(emitter) => WordExecutable::emit_keel_with(&first, emitter)?,
            None => WordExecutable::emit_keel(&first)?,
        };
        print!("{text}");
        Ok(())
    } else if args.get_flag("emit-bytecode") {
        println!("{}", serde_json::to_string(&first.words())?);
        Ok(())
    } else if let Some(expr) = args.get_one::<String>("map-source") {
        run_map(args, &first, expr, &passes)
    } else {
        let input = if let Some(path) = args.get_one::<PathBuf>("input-file") {
            fs::read(path).with_context(|| path.display().to_string())?
        } else {
            let json = args
                .get_one::<String>("input")
                .context("--input required")?;
            let value = match serde_json::from_str(json)? {
                serde_json::Value::Object(mut fields) => {
                    let src = fields.remove("src").context("missing tensor src")?;
                    ensure!(fields.is_empty(), "expected only the src argument");
                    src
                }
                value => value,
            };
            super::byte_input(value).context("expected a u8 vector for src")?
        };
        let result = passes
            .compile(&first)?
            .run(&input)
            .map_err(|message| modules.runtime_error(anyhow::Error::msg(message)))?;
        println!("{}", serde_json::to_string(&result)?);
        Ok(())
    }
}

fn run_map(
    args: &ArgMatches,
    compiler: &WordProgram,
    expr: &str,
    passes: &Passes,
) -> anyhow::Result<()> {
    let input = serde_json::from_str::<Vec<u32>>(
        args.get_one::<String>("input")
            .context("--input required")?,
    )?;
    let map = passes
        .compile(compiler)?
        .compile_map(expr.as_bytes())
        .map_err(anyhow::Error::msg)?;
    let cpu = Cpu::new().map_err(anyhow::Error::msg)?;
    let output = map.run(&cpu, &input).map_err(anyhow::Error::msg)?;
    println!("{}", serde_json::to_string(&output)?);
    Ok(())
}

fn code(program: &HostProgram) -> anyhow::Result<&WordProgram> {
    program
        .integer()
        .and_then(|p| p.bytecode())
        .context("expected a sequential byte-to-word program")
}

pub(super) fn run(args: &ArgMatches, program: &HostProgram, source: &str) -> anyhow::Result<bool> {
    if let Some(path) = args.get_one::<PathBuf>("input-file") {
        ensure!(
            program
                .integer()
                .is_some_and(|p| p.input_type() == IntType::U8 && p.scalars().is_empty()),
            "file input requires a single byte vector"
        );
        let data = fs::read(path).with_context(|| path.display().to_string())?;
        let result = HostExecutable::compile(program)?.run_integer(&IntTensor::U8(data), &[])?;
        println!("{}", serde_json::to_string(&result)?);
    } else if let Some(expr) = args.get_one::<String>("map-source") {
        run_map(args, code(program)?, expr, &Passes::default())?;
    } else if args.get_flag("emit-keel") {
        print!("{}", WordExecutable::emit_keel(code(program)?)?);
    } else if args.get_flag("emit-bytecode") {
        println!("{}", serde_json::to_string(&code(program)?.words())?);
    } else if args.get_flag("bootstrap") {
        let reference = HostProgram::parse(PROBE, "main")?;
        bootstrap(
            code(program)?,
            source.as_bytes(),
            code(&reference)?,
            &Passes::default(),
        )?;
    } else {
        return Ok(false);
    }
    Ok(true)
}

const PROBE: &str = "fn main(src:u8[N])->Result<u32[_]>{let mut v=Vec::new();let mut k=0;while k<src.len(){v.push(src[k]+k)?;k=k+1;}Ok(v)}";

fn bootstrap(
    seed: &WordProgram,
    source: &[u8],
    reference: &WordProgram,
    passes: &Passes,
) -> anyhow::Result<()> {
    let second = passes
        .compile_host(&passes.compile(seed)?, source)
        .map_err(anyhow::Error::msg)
        .context("building stage two")?;
    ensure!(&second == seed, "seed and second-stage bytecode differ");
    let second_image = passes.compile(&second)?;
    let third = passes
        .compile_host(&second_image, source)
        .map_err(anyhow::Error::msg)
        .context("building stage three")?;
    ensure!(third == second, "second and third-stage bytecode differ");
    // A fixed output independent of the source must fail this check.
    for stage in [&second_image, &passes.compile(&third)?] {
        let compiled = passes
            .compile_host(stage, PROBE.as_bytes())
            .map_err(anyhow::Error::msg)?;
        ensure!(
            &compiled == reference,
            "bytecode mismatch on separate program"
        );
        ensure!(
            passes
                .compile(&compiled)?
                .run(b"abc")
                .map_err(anyhow::Error::msg)?
                == [97, 99, 101],
            "unexpected execution result"
        );
    }
    println!(
        "bootstrap passed: 3 identical stages, {} instructions, byte offsets and separate program verified",
        seed.instruction_count()
    );
    Ok(())
}
