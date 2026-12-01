//! Command-line flags and their resolution into a run configuration.

use crate::cpu::{CpuKernel, MAX_THREADS};
use crate::gpu::Backend;
use crate::keccak::{keccak256, parse_fixed, parse_hex};
use crate::pattern::{parse_nibbles, Best, Case, Criteria, Pattern, Targets, HOOK_FLAG_MASK};
use crate::plan::{Guard, Plan, Scheme, CREATE3_PROXY_INIT_CODE, CREATEX, FACTORIES};
use clap::Parser;
use std::path::PathBuf;

/// Mine salts for vanity CREATE2 and CREATE3 contract addresses.
///
/// Give the derivation (--scheme and the addresses it depends on) and a
/// target (--prefix, --suffix, --hook-flags, zero bytes; all given must
/// hold). Each hit is printed to stdout as `<salt> <address>`; progress goes
/// to stderr. By default the GPU and every CPU core mine together.
///
/// CREATE2 through any factory:
///   saltmill --scheme create2 --factory <F> --init-code-hash <H> --prefix c0ffee
///
/// CREATE3 through CreateX (same address on every chain, for any init code):
///   saltmill --scheme create3 --caller <DEPLOYER> --prefix 0000000000
#[derive(Parser, Debug)]
#[command(name = "saltmill", version, verbatim_doc_comment)]
pub struct Args {
    /// How the contract is created
    #[arg(
        short,
        long,
        value_enum,
        required_unless_present = "bench",
        help_heading = "Derivation"
    )]
    pub scheme: Option<Scheme>,

    /// The contract that executes CREATE2: an address, or one of the names
    /// createx, arachnid (the deterministic deployment proxy `forge` uses),
    /// safe-singleton, erc2470, immutable-create2. Defaults to CreateX with
    /// the CreateX guard; required otherwise
    #[arg(short, long, value_name = "ADDRESS|NAME", value_parser = parse_factory, help_heading = "Derivation")]
    pub factory: Option<[u8; 20]>,

    /// The account that will call the factory. It becomes the first 20 bytes
    /// of the salt (CreateX and many factories only accept such a salt from
    /// that account, which stops others from taking the address). Required
    /// with the CreateX guard, zero otherwise
    #[arg(short, long, visible_alias = "deployer", value_name = "ADDRESS", value_parser = parse_fixed::<20>, help_heading = "Derivation")]
    pub caller: Option<[u8; 20]>,

    /// keccak256 of the init code, constructor arguments included (CREATE2
    /// only; a CREATE3 address does not depend on the init code). Or give
    /// the init code itself with one of the next three flags
    #[arg(short, long, value_name = "HASH", value_parser = parse_fixed::<32>, help_heading = "Derivation")]
    pub init_code_hash: Option<[u8; 32]>,

    /// The init code (creation bytecode) as hex, hashed for you
    #[arg(long, value_name = "HEX", value_parser = parse_bytes, conflicts_with = "init_code_hash", help_heading = "Derivation")]
    pub init_code: Option<Bytes>,

    /// A file holding the init code as hex
    #[arg(long, value_name = "FILE", conflicts_with_all = ["init_code_hash", "init_code"], help_heading = "Derivation")]
    pub init_code_file: Option<PathBuf>,

    /// A Foundry or Hardhat build artifact (JSON) to take the init code from
    #[arg(long, value_name = "FILE", conflicts_with_all = ["init_code_hash", "init_code", "init_code_file"], help_heading = "Derivation")]
    pub artifact: Option<PathBuf>,

    /// ABI-encoded constructor arguments as hex (e.g. from `cast
    /// abi-encode`), appended to the init code given by one of the three
    /// flags above
    #[arg(long, value_name = "HEX", value_parser = parse_bytes, conflicts_with = "init_code_hash", help_heading = "Derivation")]
    pub constructor_args: Option<Bytes>,

    /// What the factory does to the salt before CREATE2. Defaults to
    /// `createx` when the factory is CreateX, `none` otherwise
    #[arg(long, value_enum, help_heading = "Derivation")]
    pub guard: Option<GuardArg>,

    /// Bind the address to one chain with CreateX's cross-chain redeploy
    /// protection: salt byte 20 becomes 0x01 and the guard hashes this chain
    /// id. Without it the same salt gives the same address on every chain
    #[arg(long, value_name = "ID", help_heading = "Derivation")]
    pub chain_id: Option<u64>,

    /// keccak256 of the CREATE3 proxy init code, for factories that do not
    /// use the proxy CreateX, solmate and Solady share
    #[arg(long, value_name = "HASH", value_parser = parse_fixed::<32>, help_heading = "Derivation")]
    pub proxy_init_code_hash: Option<[u8; 32]>,

    /// Address must start with these hex characters (odd lengths allowed).
    /// Repeat the flag to accept any one of several prefixes
    #[arg(long, value_name = "HEX", help_heading = "Target")]
    pub prefix: Vec<String>,

    /// Address must end with these hex characters (odd lengths allowed).
    /// Repeat the flag to accept any one of several suffixes; with several
    /// of both, every prefix and suffix pairing is accepted (8 at most)
    #[arg(long, value_name = "HEX", help_heading = "Target")]
    pub suffix: Vec<String>,

    /// Match the letters of --prefix and --suffix in the case typed, against
    /// the checksummed (EIP-55) form of the address
    #[arg(long, help_heading = "Target")]
    pub case_sensitive: bool,

    /// Uniswap v4 hook permission flags: address & 0x3fff must equal FLAGS
    /// exactly (hex or decimal)
    #[arg(long, value_name = "FLAGS", value_parser = parse_hook_flags, help_heading = "Target")]
    pub hook_flags: Option<u16>,

    /// Address must start with at least this many zero bytes
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(0..=20), help_heading = "Target")]
    pub leading_zero_bytes: Option<u8>,

    /// Address must contain at least this many zero bytes anywhere
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u8).range(0..=20), help_heading = "Target")]
    pub total_zero_bytes: Option<u8>,

    /// Keep mining after each hit for a better one, printing each: more
    /// leading zero bytes, or more zero bytes in all. Runs until interrupted
    /// or --time-limit; the other target flags still apply
    #[arg(long, value_enum, value_name = "MEASURE", conflicts_with_all = ["count", "check"], help_heading = "Target")]
    pub best: Option<Best>,

    /// Stop after this many hits (0 = mine until interrupted)
    #[arg(
        short = 'n',
        long,
        default_value_t = 1,
        value_name = "N",
        help_heading = "Run"
    )]
    pub count: u64,

    /// Give up after this many seconds
    #[arg(long, value_name = "SECONDS", help_heading = "Run")]
    pub time_limit: Option<u64>,

    /// Also append each hit to this file
    #[arg(short, long, value_name = "FILE", help_heading = "Run")]
    pub output: Option<PathBuf>,

    /// Print the address a salt deploys to and exit. With a target, fail
    /// unless the address meets it
    #[arg(long, value_name = "SALT", value_parser = parse_fixed::<32>, help_heading = "Run")]
    pub check: Option<[u8; 32]>,

    /// Fix the salt bytes that distinguish one run's search space from
    /// another's (hex, up to 4 bytes) instead of drawing them at random
    #[arg(long, value_name = "HEX", value_parser = parse_seed, help_heading = "Run")]
    pub seed: Option<u32>,

    /// Measure the hash rate instead of mining: CREATE2 and CREATE3 on the
    /// CPU, the GPU and both, for SECONDS each. --scheme and --compute
    /// narrow what is measured; the other compute flags apply
    #[arg(
        long,
        value_name = "SECONDS",
        num_args = 0..=1,
        default_missing_value = "10",
        value_parser = clap::value_parser!(u64).range(1..=3600),
        conflicts_with_all = [
            "factory", "caller", "init_code_hash", "init_code", "init_code_file",
            "artifact", "constructor_args", "guard", "chain_id",
            "proxy_init_code_hash", "prefix", "suffix", "case_sensitive", "hook_flags", "best",
            "leading_zero_bytes", "total_zero_bytes", "count", "time_limit",
            "output", "check", "seed",
        ],
        help_heading = "Run"
    )]
    pub bench: Option<u64>,

    /// Print each hit as a JSON object on one line, with the inputs it was
    /// derived from (also the form of --output, --check and --bench results)
    #[arg(long, help_heading = "Run")]
    pub json: bool,

    /// Print hits and errors only
    #[arg(short, long, help_heading = "Run")]
    pub quiet: bool,

    /// Which processors mine. `auto` is the GPU plus the CPU, or the CPU
    /// alone when no GPU can be used
    #[arg(long, value_enum, default_value_t = Compute::Auto, help_heading = "Compute")]
    pub compute: Compute,

    /// CPU mining threads (default: every core, less one for the GPU's host
    /// thread when the GPU mines too)
    #[arg(short, long, value_name = "N", value_parser = parse_threads, help_heading = "Compute")]
    pub threads: Option<usize>,

    /// CPU hashing path
    #[arg(long, value_enum, default_value_t = CpuKernel::Auto, help_heading = "Compute")]
    pub cpu_kernel: CpuKernel,

    /// GPU backend
    #[arg(long, value_enum, default_value_t = Backend::Auto, help_heading = "Compute")]
    pub backend: Backend,

    /// Index of the GPU to use
    #[arg(
        short,
        long,
        default_value_t = 0,
        value_name = "INDEX",
        help_heading = "Compute"
    )]
    pub gpu_device: usize,

    /// log2 of the candidates per GPU dispatch. Larger batches waste less
    /// time between dispatches but take longer to notice a stop
    #[arg(long, default_value_t = 26, value_name = "BITS", value_parser = clap::value_parser!(u32).range(10..=30), help_heading = "Compute")]
    pub gpu_batch_bits: u32,
}

/// Bytes given as hex. A named type because clap reads a bare `Vec<u8>`
/// field as a flag that repeats.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bytes(pub Vec<u8>);

fn parse_bytes(s: &str) -> Result<Bytes, String> {
    parse_hex(s).map(Bytes)
}

/// The salt transformation a factory applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum GuardArg {
    /// The salt is used as given
    None,
    /// CreateX: the salt is hashed with the caller (and --chain-id)
    Createx,
    /// CreateX with a salt tied to no caller: it is hashed alone (or with
    /// --chain-id), and whoever calls CreateX with it first gets the address
    CreatexOpen,
}

/// Which processors mine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Compute {
    /// GPU and CPU when a GPU is usable, CPU otherwise
    Auto,
    /// CPU only
    Cpu,
    /// GPU only, leaving the CPU free
    Gpu,
    /// GPU and CPU together; fail if the GPU is unusable
    Hybrid,
}

fn parse_factory(s: &str) -> Result<[u8; 20], String> {
    let named = FACTORIES
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case(s));
    match named {
        Some((_, address)) => Ok(*address),
        None => parse_fixed::<20>(s).map_err(|e| {
            let names: Vec<_> = FACTORIES.iter().map(|(name, _)| *name).collect();
            format!("{e}; expected an address or one of {}", names.join(", "))
        }),
    }
}

fn parse_hook_flags(s: &str) -> Result<u16, String> {
    let flags = match s.strip_prefix("0x") {
        Some(hex) => u16::from_str_radix(hex, 16),
        None => s.parse::<u16>(),
    }
    .map_err(|e| e.to_string())?;
    if flags > HOOK_FLAG_MASK {
        return Err(format!(
            "hook flags must fit in 14 bits (max 0x{HOOK_FLAG_MASK:x})"
        ));
    }
    Ok(flags)
}

fn parse_seed(s: &str) -> Result<u32, String> {
    let digits = s.strip_prefix("0x").unwrap_or(s);
    if digits.is_empty() || digits.len() > 8 {
        return Err("expected 1 to 8 hex characters".into());
    }
    u32::from_str_radix(digits, 16).map_err(|e| e.to_string())
}

fn parse_threads(s: &str) -> Result<usize, String> {
    match s.parse::<usize>() {
        Ok(n) if (1..=MAX_THREADS).contains(&n) => Ok(n),
        _ => Err(format!("expected a thread count from 1 to {MAX_THREADS}")),
    }
}

/// What `--bench` measures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BenchSpec {
    /// how long each scheme runs on each processor
    pub seconds: u64,
    /// the one scheme to measure, or both
    pub scheme: Option<Scheme>,
}

/// A validated run: what to derive, what to look for, and on what.
#[derive(Clone, Debug)]
pub struct Config {
    pub plan: Plan,
    pub targets: Targets,
    /// keep mining for better hits by this measure
    pub best: Option<Best>,
    pub count: u64,
    pub time_limit: Option<u64>,
    pub output: Option<PathBuf>,
    pub check: Option<[u8; 32]>,
    pub bench: Option<BenchSpec>,
    pub seed: Option<u32>,
    pub json: bool,
    pub quiet: bool,
    pub compute: Compute,
    pub threads: Option<usize>,
    pub cpu_kernel: CpuKernel,
    pub backend: Backend,
    pub gpu_device: usize,
    pub gpu_batch_bits: u32,
}

impl Config {
    /// Parse the process arguments (exiting with usage on a parse error)
    /// and validate them.
    pub fn parse_args() -> Result<Self, String> {
        Self::new(Args::parse())
    }

    /// Validate the arguments: the derivation must be fully specified and
    /// free of flags that would be silently ignored.
    pub fn new(args: Args) -> Result<Self, String> {
        let Some(scheme) = args.scheme.or(args.bench.map(|_| Scheme::Create2)) else {
            return Err("--scheme is required".into());
        };
        if let Some(seconds) = args.bench {
            // the derivation and the target are the benchmark's own
            return Ok(Self {
                plan: crate::bench::plan(scheme),
                targets: crate::bench::criteria().into(),
                best: None,
                count: 1,
                time_limit: None,
                output: None,
                check: None,
                bench: Some(BenchSpec {
                    seconds,
                    scheme: args.scheme,
                }),
                seed: None,
                json: args.json,
                quiet: args.quiet,
                compute: args.compute,
                threads: args.threads,
                cpu_kernel: args.cpu_kernel,
                backend: args.backend,
                gpu_device: args.gpu_device,
                gpu_batch_bits: args.gpu_batch_bits,
            });
        }

        let guard = match args.guard {
            Some(GuardArg::None) => Guard::None,
            Some(GuardArg::Createx) => Guard::CreateX {
                chain_id: args.chain_id,
            },
            Some(GuardArg::CreatexOpen) => Guard::CreateXOpen {
                chain_id: args.chain_id,
            },
            // CreateX always guards, so a salt mined without the guard
            // would not deploy where the miner said
            None if args
                .factory
                .map_or(scheme == Scheme::Create3, |f| f == CREATEX) =>
            {
                Guard::CreateX {
                    chain_id: args.chain_id,
                }
            }
            None => Guard::None,
        };

        let (factory, caller) = match guard {
            Guard::CreateX { .. } => (
                args.factory.unwrap_or(CREATEX),
                args.caller.ok_or(
                    "--caller is required with the CreateX guard: CreateX hashes the calling \
                     account into the address",
                )?,
            ),
            Guard::CreateXOpen { .. } => {
                if args.caller.is_some() {
                    return Err(
                        "--caller does not apply to --guard createx-open: the salt is tied to \
                         no caller (use --guard createx to reserve the address for one)"
                            .into(),
                    );
                }
                (args.factory.unwrap_or(CREATEX), [0u8; 20])
            }
            Guard::None => {
                if args.chain_id.is_some() {
                    return Err("--chain-id only applies to the CreateX guard".into());
                }
                (
                    args.factory.ok_or(
                        "--factory is required: the contract that executes CREATE2 (omit \
                         --guard none to mine for CreateX)",
                    )?,
                    args.caller.unwrap_or_default(),
                )
            }
        };

        let init_code_hash = match scheme {
            Scheme::Create2 => {
                if args.proxy_init_code_hash.is_some() {
                    return Err("--proxy-init-code-hash only applies to --scheme create3".into());
                }
                match (args.init_code_hash, init_code(&args)?) {
                    (Some(hash), _) => hash,
                    (None, Some(mut code)) => {
                        if let Some(Bytes(arguments)) = &args.constructor_args {
                            code.extend(arguments);
                        }
                        keccak256(&code)
                    }
                    (None, None) if args.constructor_args.is_some() => {
                        return Err("--constructor-args needs the init code they follow: \
                             --init-code, --init-code-file or --artifact"
                            .into());
                    }
                    (None, None) => {
                        return Err("the init code is required with --scheme create2: \
                             --init-code-hash, --init-code, --init-code-file or --artifact"
                            .into());
                    }
                }
            }
            Scheme::Create3 => {
                let given = args.init_code_hash.is_some()
                    || args.init_code.is_some()
                    || args.init_code_file.is_some()
                    || args.artifact.is_some()
                    || args.constructor_args.is_some();
                if given {
                    return Err(
                        "the init code does not apply to --scheme create3: the address does \
                         not depend on it"
                            .into(),
                    );
                }
                args.proxy_init_code_hash
                    .unwrap_or_else(|| keccak256(&CREATE3_PROXY_INIT_CODE))
            }
        };

        // what every alternative shares
        let mut shared = Pattern::default();
        if let Some(flags) = args.hook_flags {
            shared = shared.merge(Pattern::from_hook_flags(flags))?;
        }
        // a --best run starts from one zero byte unless told to start higher
        let floor = |best| (args.best == Some(best)) as u8;
        let leading = args
            .leading_zero_bytes
            .unwrap_or(0)
            .max(floor(Best::LeadingZeros));
        shared = shared.merge(Pattern::from_leading_zero_bytes(leading as usize))?;
        let total_zero_bytes = args
            .total_zero_bytes
            .unwrap_or(0)
            .max(floor(Best::TotalZeros));
        // one alternative per pairing of a prefix with a suffix
        let mut alternatives = Vec::new();
        for prefix in each(&args.prefix) {
            for suffix in each(&args.suffix) {
                let mut pattern = shared;
                let mut case = Case::default();
                if let Some(prefix) = prefix {
                    let nibbles = parse_nibbles(prefix, "prefix")?;
                    pattern = pattern.merge(Pattern::from_prefix(&nibbles))?;
                    case = case.merge(Case::from_prefix(prefix))?;
                }
                if let Some(suffix) = suffix {
                    let nibbles = parse_nibbles(suffix, "suffix")?;
                    pattern = pattern.merge(Pattern::from_suffix(&nibbles))?;
                    case = case.merge(Case::from_suffix(suffix))?;
                }
                alternatives.push(Criteria {
                    pattern,
                    total_zero_bytes: Some(total_zero_bytes).filter(|&n| n > 0),
                    case: if args.case_sensitive {
                        case
                    } else {
                        Case::default()
                    },
                });
            }
        }
        if args.case_sensitive && alternatives.iter().all(|criteria| criteria.case.is_empty()) {
            return Err(
                "--case-sensitive needs a --prefix or --suffix with letters (a to f): digits \
                 have no case"
                    .into(),
            );
        }
        if args.check.is_none() {
            if alternatives.iter().any(Criteria::is_empty) {
                return Err("no target given: use --prefix, --suffix, --hook-flags, \
                     --leading-zero-bytes or --total-zero-bytes"
                    .into());
            }
            if let Some(criteria) = alternatives
                .iter()
                .find(|criteria| criteria.difficulty_bits().is_infinite())
            {
                return Err(format!(
                    "no address can meet the target {criteria}: the pattern fixes too many \
                     bytes to non-zero values for --total-zero-bytes"
                ));
            }
        }
        let targets = Targets::new(alternatives)?;

        Ok(Self {
            plan: Plan::new(scheme, guard, factory, caller, init_code_hash),
            targets,
            best: args.best,
            // a --best run has no count to reach
            count: if args.best.is_some() { 0 } else { args.count },
            time_limit: args.time_limit,
            output: args.output,
            check: args.check,
            bench: None,
            seed: args.seed,
            json: args.json,
            quiet: args.quiet,
            compute: args.compute,
            threads: args.threads,
            cpu_kernel: args.cpu_kernel,
            backend: args.backend,
            gpu_device: args.gpu_device,
            gpu_batch_bits: args.gpu_batch_bits,
        })
    }
}

/// The values of a repeatable flag as alternatives, or the single
/// alternative of leaving it out.
fn each(given: &[String]) -> Vec<Option<&String>> {
    match given {
        [] => vec![None],
        given => given.iter().map(Some).collect(),
    }
}

/// The init code given directly, in a file or in a build artifact.
fn init_code(args: &Args) -> Result<Option<Vec<u8>>, String> {
    let read = |path: &PathBuf| {
        std::fs::read_to_string(path).map_err(|e| format!("could not read {}: {e}", path.display()))
    };
    let code = if let Some(Bytes(code)) = &args.init_code {
        code.clone()
    } else if let Some(path) = &args.init_code_file {
        parse_bytecode(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?
    } else if let Some(path) = &args.artifact {
        artifact_bytecode(&read(path)?).map_err(|e| format!("{}: {e}", path.display()))?
    } else {
        return Ok(None);
    };
    if code.is_empty() {
        return Err("the init code is empty".into());
    }
    Ok(Some(code))
}

fn parse_bytecode(hex: &str) -> Result<Vec<u8>, String> {
    // solc leaves `__$<hash>$__` where a library address belongs; hashing
    // around it would mine for code that is never deployed
    if hex.contains("__") {
        return Err(
            "the bytecode has unlinked library placeholders; link it first (for example \
             `forge build --libraries`)"
                .into(),
        );
    }
    parse_hex(hex).map_err(|e| format!("the bytecode is not hex: {e}"))
}

/// The creation bytecode of a build artifact: `bytecode.object` as Foundry
/// writes it, or the `bytecode` string Hardhat writes.
fn artifact_bytecode(json: &str) -> Result<Vec<u8>, String> {
    let artifact: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("not a JSON artifact: {e}"))?;
    let bytecode = &artifact["bytecode"];
    let hex = bytecode["object"]
        .as_str()
        .or(bytecode.as_str())
        .ok_or("no `bytecode.object` or `bytecode` string in the artifact")?;
    let code = parse_bytecode(hex)?;
    if code.is_empty() {
        return Err(
            "the artifact has no creation bytecode (an interface or abstract contract?)".into(),
        );
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::tests::CALLER;

    const FACTORY: &str = "0x4e59b44847b379578588920cA78FbF26c0B4956C";
    const HASH: &str = "0x2222222222222222222222222222222222222222222222222222222222222222";

    fn config(flags: &[&str]) -> Result<Config, String> {
        let args =
            Args::try_parse_from(["saltmill"].iter().chain(flags)).map_err(|e| e.to_string())?;
        Config::new(args)
    }

    #[test]
    fn create2_needs_a_factory_and_an_init_code_hash() {
        let ok = config(&[
            "--scheme",
            "create2",
            "--factory",
            FACTORY,
            "-i",
            HASH,
            "--prefix",
            "c0ffee",
        ])
        .unwrap();
        assert_eq!(ok.plan.scheme, Scheme::Create2);
        assert_eq!(ok.plan.guard, Guard::None);
        assert_eq!(ok.plan.caller, [0u8; 20]);
        assert_eq!(ok.plan.init_code_hash, [0x22; 32]);
        assert_eq!((ok.count, ok.compute), (1, Compute::Auto));

        assert!(config(&["-s", "create2", "-i", HASH, "--prefix", "00"])
            .unwrap_err()
            .contains("--factory is required"));
        assert!(config(&["-s", "create2", "-f", FACTORY, "--prefix", "00"])
            .unwrap_err()
            .contains("the init code is required"));
    }

    #[test]
    fn init_code_is_hashed_with_its_constructor_args() {
        // expected hashes from `cast keccak`
        const CODE: &str = "0x600160005360016000f3";
        const ARGS: &str = "0x000000000000000000000000000000000000000000000000000000000000002a";
        let bare = "0x67d9fa62dfd3ac175f5ffed16431df369766ff2b5a485550da805608bea04d31";
        let with_args = "0x526127c2af3925fab379fcfece448fcc0c494fd546cf13cd5af1f05742e9f254";
        let base = ["-s", "create2", "-f", FACTORY, "--prefix", "00"];
        let hash = |extra: &[&str]| {
            config(&[&base[..], extra].concat()).map(|config| config.plan.init_code_hash)
        };

        assert_eq!(
            hash(&["--init-code", CODE]).unwrap(),
            parse_fixed(bare).unwrap()
        );
        assert_eq!(
            hash(&["--init-code", CODE, "--constructor-args", ARGS]).unwrap(),
            parse_fixed(with_args).unwrap()
        );

        let dir = std::env::temp_dir().join(format!("saltmill-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = |name: &str, contents: String| {
            let path = dir.join(name);
            std::fs::write(&path, contents).unwrap();
            path.to_str().unwrap().to_string()
        };
        let hex_file = file("code.hex", format!("{CODE}\n"));
        let foundry = file(
            "foundry.json",
            format!(r#"{{"abi":[],"bytecode":{{"object":"{CODE}"}}}}"#),
        );
        let hardhat = file(
            "hardhat.json",
            format!(r#"{{"abi":[],"bytecode":"{CODE}"}}"#),
        );
        let unlinked = file(
            "unlinked.json",
            r#"{"bytecode":{"object":"0x6001__$0123456789abcdef0123456789abcdef01$__6000"}}"#
                .into(),
        );
        let interface = file("interface.json", r#"{"bytecode":{"object":"0x"}}"#.into());

        assert_eq!(
            hash(&["--init-code-file", &hex_file]).unwrap(),
            parse_fixed(bare).unwrap()
        );
        for artifact in [&foundry, &hardhat] {
            assert_eq!(
                hash(&["--artifact", artifact, "--constructor-args", ARGS]).unwrap(),
                parse_fixed(with_args).unwrap()
            );
        }
        assert!(hash(&["--artifact", &unlinked])
            .unwrap_err()
            .contains("unlinked"));
        assert!(hash(&["--artifact", &interface])
            .unwrap_err()
            .contains("no creation bytecode"));
        assert!(hash(&["--artifact", &hex_file])
            .unwrap_err()
            .contains("not a JSON artifact"));
        assert!(hash(&["--init-code-file", "/nonexistent/code"])
            .unwrap_err()
            .contains("could not read"));
        std::fs::remove_dir_all(&dir).unwrap();

        // one source of the init code, and arguments only with the code
        assert!(hash(&["--init-code", CODE, "-i", HASH]).is_err());
        assert!(hash(&["--init-code", CODE, "--artifact", &foundry]).is_err());
        assert!(hash(&["-i", HASH, "--constructor-args", ARGS]).is_err());
        assert!(hash(&["--constructor-args", ARGS])
            .unwrap_err()
            .contains("needs the init code"));
        assert!(hash(&["--init-code", "0x"]).unwrap_err().contains("empty"));
        assert!(config(&[
            "-s",
            "create3",
            "-c",
            CALLER,
            "--init-code",
            CODE,
            "--prefix",
            "00"
        ])
        .unwrap_err()
        .contains("does not apply"));
    }

    #[test]
    fn create3_defaults_to_createx_and_needs_the_caller() {
        let ok = config(&[
            "--scheme",
            "create3",
            "--deployer",
            CALLER,
            "--suffix",
            "4444",
        ])
        .unwrap();
        assert_eq!(ok.plan.scheme, Scheme::Create3);
        assert_eq!(ok.plan.guard, Guard::CreateX { chain_id: None });
        assert_eq!(ok.plan.factory, CREATEX);
        assert_eq!(ok.plan.init_code_hash, keccak256(&CREATE3_PROXY_INIT_CODE));

        assert!(config(&["-s", "create3", "--suffix", "4444"])
            .unwrap_err()
            .contains("--caller is required"));
        assert!(
            config(&["-s", "create3", "-c", CALLER, "-i", HASH, "--suffix", "44"])
                .unwrap_err()
                .contains("does not apply")
        );

        let bound = config(&[
            "-s",
            "create3",
            "-c",
            CALLER,
            "--chain-id",
            "8453",
            "--suffix",
            "44",
        ])
        .unwrap();
        assert_eq!(
            bound.plan.guard,
            Guard::CreateX {
                chain_id: Some(8453)
            }
        );
    }

    #[test]
    fn guard_follows_the_factory_unless_overridden() {
        let createx = "0xba5Ed099633D3B313e4D5F7bdc1305d3c28ba5Ed";
        // CREATE2 through CreateX is guarded too
        let guarded = config(&[
            "-s", "create2", "-f", createx, "-c", CALLER, "-i", HASH, "--prefix", "00",
        ])
        .unwrap();
        assert_eq!(guarded.plan.guard, Guard::CreateX { chain_id: None });

        // CREATE3 through another factory uses the salt as given
        let raw = config(&["-s", "create3", "-f", FACTORY, "--prefix", "00"]).unwrap();
        assert_eq!(raw.plan.guard, Guard::None);

        let forced = config(&[
            "-s", "create3", "-f", FACTORY, "-c", CALLER, "--guard", "createx", "--prefix", "00",
        ])
        .unwrap();
        assert_eq!(forced.plan.guard, Guard::CreateX { chain_id: None });
        assert_eq!(forced.plan.factory, parse_fixed::<20>(FACTORY).unwrap());

        // a salt tied to no caller, and factories by name
        let open = config(&["-s", "create3", "--guard", "createx-open", "--prefix", "00"]).unwrap();
        assert_eq!(open.plan.guard, Guard::CreateXOpen { chain_id: None });
        assert_eq!((open.plan.factory, open.plan.caller), (CREATEX, [0; 20]));
        assert!(config(&[
            "-s",
            "create3",
            "--guard",
            "createx-open",
            "-c",
            CALLER,
            "--prefix",
            "00",
        ])
        .unwrap_err()
        .contains("--caller does not apply"));

        let named = config(&["-s", "create3", "-f", "arachnid", "--prefix", "00"]).unwrap();
        assert_eq!(named.plan.factory, parse_fixed::<20>(FACTORY).unwrap());
        assert_eq!(named.plan.guard, Guard::None);
        let named = config(&[
            "-s", "create2", "-f", "CreateX", "-c", CALLER, "-i", HASH, "--prefix", "00",
        ])
        .unwrap();
        assert_eq!(named.plan.guard, Guard::CreateX { chain_id: None });
        assert!(
            config(&["-s", "create3", "-f", "nonesuch", "--prefix", "00"])
                .unwrap_err()
                .contains("one of createx, arachnid")
        );

        assert!(config(&[
            "-s",
            "create3",
            "-f",
            FACTORY,
            "--chain-id",
            "1",
            "--prefix",
            "00",
        ])
        .unwrap_err()
        .contains("--chain-id only applies"));
    }

    #[test]
    fn targets_combine_and_conflicts_are_rejected() {
        let base = ["-s", "create2", "-f", FACTORY, "-i", HASH];
        let with = |extra: &[&str]| config(&[&base[..], extra].concat());

        let combined = with(&["--prefix", "c0ffee", "--hook-flags", "0x00c0"]).unwrap();
        assert_eq!(combined.targets.as_slice()[0].pattern.bits(), 24 + 14);

        let zeros = with(&["--leading-zero-bytes", "3", "--total-zero-bytes", "5"]).unwrap();
        assert_eq!(zeros.targets.as_slice()[0].pattern.bits(), 24);
        assert_eq!(zeros.targets.as_slice()[0].total_zero_bytes, Some(5));

        let cased = with(&["--prefix", "C0ffee", "--suffix", "1D", "--case-sensitive"]).unwrap();
        assert_eq!(cased.targets.as_slice()[0].case.letters(), 6);
        assert_eq!(cased.targets.difficulty_bits(), 32.0 + 6.0);
        assert!(with(&["--prefix", "C0ffee"]).unwrap().targets.as_slice()[0]
            .case
            .is_empty());

        // --best supplies its own starting target and has no count
        let best = with(&["--best", "leading-zeros"]).unwrap();
        assert_eq!(best.best, Some(Best::LeadingZeros));
        assert_eq!(best.count, 0);
        assert_eq!(best.targets.as_slice()[0].pattern.bits(), 8);
        let best = with(&[
            "--best",
            "total-zeros",
            "--total-zero-bytes",
            "4",
            "--suffix",
            "ab",
        ])
        .unwrap();
        assert_eq!(best.targets.as_slice()[0].total_zero_bytes, Some(4));
        assert_eq!(
            with(&["--best", "total-zeros"]).unwrap().targets.as_slice()[0].total_zero_bytes,
            Some(1)
        );
        assert!(with(&["--best", "leading-zeros", "--count", "3"]).is_err());
        assert!(with(&["--best", "leading-zeros", "--prefix", "ff"])
            .unwrap_err()
            .contains("conflicting"));

        // repeated flags are alternatives: every prefix with every suffix
        let any = with(&[
            "--prefix", "aa", "--prefix", "BB", "--suffix", "1", "--suffix", "2",
        ])
        .unwrap();
        assert_eq!(any.targets.as_slice().len(), 4);
        assert_eq!(
            any.targets.as_slice()[2].to_string(),
            format!("0xbb{}1", "x".repeat(37))
        );
        assert!((any.targets.difficulty_bits() - 10.0).abs() < 1e-9);
        let mixed = with(&["--prefix", "aB", "--prefix", "12", "--case-sensitive"]).unwrap();
        assert_eq!(mixed.targets.as_slice()[0].case.letters(), 2);
        assert!(mixed.targets.as_slice()[1].case.is_empty());
        let nine: Vec<String> = (1..=9)
            .flat_map(|i| ["--prefix".into(), i.to_string()])
            .collect();
        let nine: Vec<&str> = nine.iter().map(String::as_str).collect();
        assert!(with(&nine).unwrap_err().contains("at most 8"));
        // an alternative that cannot be met is an error, not dropped
        assert!(with(&[
            "--prefix",
            "00",
            "--prefix",
            "ff",
            "--leading-zero-bytes",
            "1"
        ])
        .unwrap_err()
        .contains("conflicting"));
        assert!(with(&["--prefix", "1234", "--case-sensitive"])
            .unwrap_err()
            .contains("digits have no case"));

        assert!(with(&[]).unwrap_err().contains("no target given"));
        assert!(with(&["--prefix", "ff", "--leading-zero-bytes", "1"])
            .unwrap_err()
            .contains("conflicting"));
        assert!(with(&["--hook-flags", "0x4000"]).is_err());
        assert!(with(&["--leading-zero-bytes", "21"]).is_err());
        assert!(
            with(&["--prefix", &"1".repeat(40), "--total-zero-bytes", "1"])
                .unwrap_err()
                .contains("no address can meet")
        );
    }

    #[test]
    fn check_needs_no_target() {
        let salt = format!("0x{}", "00".repeat(32));
        let checked =
            config(&["-s", "create2", "-f", FACTORY, "-i", HASH, "--check", &salt]).unwrap();
        assert_eq!(checked.check, Some([0u8; 32]));
        assert!(checked.targets.as_slice()[0].is_empty());
    }

    #[test]
    fn compute_flags_are_validated() {
        let base = ["-s", "create2", "-f", FACTORY, "-i", HASH, "--prefix", "00"];
        let with = |extra: &[&str]| config(&[&base[..], extra].concat());

        let tuned = with(&[
            "--compute",
            "hybrid",
            "--threads",
            "4",
            "--cpu-kernel",
            "scalar",
            "--backend",
            "metal",
            "--gpu-batch-bits",
            "24",
            "--seed",
            "0xabc",
            "-n",
            "0",
        ])
        .unwrap();
        assert_eq!(tuned.compute, Compute::Hybrid);
        assert_eq!(tuned.threads, Some(4));
        assert_eq!(tuned.cpu_kernel, CpuKernel::Scalar);
        assert_eq!(tuned.backend, Backend::Metal);
        assert_eq!(
            (tuned.gpu_batch_bits, tuned.seed, tuned.count),
            (24, Some(0xabc), 0)
        );

        assert!(with(&["--threads", "0"]).is_err());
        assert!(with(&["--gpu-batch-bits", "31"]).is_err());
        assert!(with(&["--seed", "123456789"]).is_err());
        // inputs are flags, never positionals
        assert!(config(&[FACTORY]).is_err());
    }

    #[test]
    fn bench_needs_no_derivation_and_refuses_one() {
        let all = config(&["--bench"]).unwrap();
        assert_eq!(
            all.bench,
            Some(BenchSpec {
                seconds: 10,
                scheme: None
            })
        );
        assert_eq!(all.compute, Compute::Auto);

        let narrowed = config(&["--bench", "3", "-s", "create3", "--compute", "gpu"]).unwrap();
        assert_eq!(
            narrowed.bench,
            Some(BenchSpec {
                seconds: 3,
                scheme: Some(Scheme::Create3)
            })
        );
        assert_eq!(narrowed.compute, Compute::Gpu);

        assert!(config(&["--bench", "--prefix", "00"]).is_err());
        assert!(config(&["--bench", "--count", "2"]).is_err());
        assert!(config(&["--bench", "0"]).is_err());
        assert!(config(&["--prefix", "00"]).is_err());
    }
}
