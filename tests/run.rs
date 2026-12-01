//! End-to-end runs through the same entry point as the binary.

use clap::Parser;
use saltmill::cli::{Args, Config};
use saltmill::keccak::{checksum, parse_fixed};
use saltmill::session::Hit;

const CALLER: &str = "0x1234567890abcdef1234567890abcdef12345678";

fn run(flags: &[&str]) -> Result<Vec<Hit>, String> {
    let args = Args::try_parse_from(["saltmill"].iter().chain(flags)).map_err(|e| e.to_string())?;
    Config::new(args).and_then(saltmill::run)
}

#[test]
fn cpu_run_returns_the_requested_number_of_hits() {
    let hits = run(&[
        "--scheme",
        "create3",
        "--caller",
        CALLER,
        "--prefix",
        "abc",
        "--count",
        "2",
        "--compute",
        "cpu",
        "--threads",
        "2",
        "--quiet",
    ])
    .unwrap();
    assert_eq!(hits.len(), 2);
    for hit in hits {
        assert!(checksum(&hit.address).to_lowercase().starts_with("0xabc"));
        // a permissioned CreateX salt: the caller, then the zero flag byte
        assert_eq!(hit.salt[..20], parse_fixed::<20>(CALLER).unwrap());
        assert_eq!(hit.salt[20], 0);
    }
}

/// The default compute mode: the GPU joins when the machine has one, and
/// the run succeeds on the CPU alone when it does not.
#[test]
fn default_run_mines_create2_hook_flags() {
    let hits = run(&[
        "--scheme",
        "create2",
        "--factory",
        "0x4e59b44847b379578588920cA78FbF26c0B4956C",
        "--init-code-hash",
        "0x2222222222222222222222222222222222222222222222222222222222222222",
        "--hook-flags",
        "0x00c0",
        "--prefix",
        "c0",
        "--count",
        "3",
        "--quiet",
    ])
    .unwrap();
    assert_eq!(hits.len(), 3);
    for hit in hits {
        assert_eq!(hit.address[0], 0xc0);
        assert_eq!(
            u16::from_be_bytes([hit.address[18], hit.address[19]]) & 0x3fff,
            0x00c0
        );
        assert_eq!(hit.salt[..20], [0u8; 20]);
    }
}

#[test]
fn hits_are_appended_to_the_output_file() {
    let path = std::env::temp_dir().join(format!("saltmill-test-{}.txt", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let hits = run(&[
        "-s",
        "create3",
        "-c",
        CALLER,
        "--suffix",
        "f00",
        "-n",
        "2",
        "--compute",
        "cpu",
        "-q",
        "--output",
        path.to_str().unwrap(),
    ])
    .unwrap();
    let written = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let lines: Vec<String> = hits.iter().map(Hit::line).collect();
    assert_eq!(written.lines().collect::<Vec<_>>(), lines);
}

#[test]
fn check_derives_the_address_of_a_given_salt() {
    // reproduced on mainnet CreateX by simulating deployCreate3 (2026-11-19)
    let salt = "0x1234567890abcdef1234567890abcdef12345678000102030405060708090a0b";
    let hits = run(&["-s", "create3", "-c", CALLER, "--check", salt]).unwrap();
    assert_eq!(
        checksum(&hits[0].address),
        "0x605AD0Dc14138FEE80f142f31c7dE12a48269FF0"
    );

    // with a target, a salt that misses it is an error
    assert!(run(&["-s", "create3", "-c", CALLER, "--check", salt, "--prefix", "605a"]).is_ok());
    let miss = run(&[
        "-s", "create3", "-c", CALLER, "--check", salt, "--prefix", "dead",
    ]);
    assert!(miss.unwrap_err().contains("does not meet the target"));

    // an unguarded factory takes any salt (address from `cast create2`)
    let hits = run(&[
        "-s",
        "create2",
        "-f",
        "0xdeadbeef00000000000000000000000000000000",
        "-i",
        "0xbc36789e7a1e281436464229828f817d6612f7b477d66591ff96a9e064bcc98a",
        "--check",
        "0x000000000000000000000000feed000000000000000000000000000000000000",
    ])
    .unwrap();
    assert_eq!(
        checksum(&hits[0].address),
        "0xD04116cDd17beBE565EB2422F2497E06cC1C9833"
    );

    // the init code and its constructor arguments in place of their hash
    // (address from `cast create2 --init-code`)
    let hits = run(&[
        "-s",
        "create2",
        "-f",
        "0x4e59b44847b379578588920cA78FbF26c0B4956C",
        "--init-code",
        "0x600160005360016000f3",
        "--constructor-args",
        "0x000000000000000000000000000000000000000000000000000000000000002a",
        "--check",
        "0x0000000000000000000000000000000000000000000000000000000000000001",
    ])
    .unwrap();
    assert_eq!(
        checksum(&hits[0].address),
        "0xA36e8E8E9Fc5a2eCa22f907C68FF339b855ba4B1"
    );

    // a salt CreateX would guard differently is refused, not mis-derived
    let foreign = "0xffffffffffffffffffffffffffffffffffffffff000102030405060708090a0b";
    let refused = run(&["-s", "create3", "-c", CALLER, "--check", foreign]);
    assert!(refused.unwrap_err().contains("does not start with"));
}

#[test]
fn time_limit_fails_a_run_that_finds_too_few_hits() {
    let outcome = run(&[
        "-s",
        "create3",
        "-c",
        CALLER,
        "--prefix",
        "0123456789abcdef0123",
        "--compute",
        "cpu",
        "--threads",
        "1",
        "--time-limit",
        "1",
        "-q",
    ]);
    assert!(outcome
        .unwrap_err()
        .contains("time limit reached with 0 of 1"));
}

#[test]
fn bench_measures_a_rate_without_mining_for_a_target() {
    let args = Args::try_parse_from([
        "saltmill",
        "--bench",
        "1",
        "--scheme",
        "create3",
        "--compute",
        "cpu",
        "--threads",
        "2",
        "--quiet",
    ])
    .unwrap();
    let config = Config::new(args).unwrap();
    let cells = saltmill::bench::measure(&config, config.bench.unwrap()).unwrap();
    assert_eq!(cells.len(), 1);
    assert!(*cells[0].rate.as_ref().unwrap() > 0.0);
    assert_eq!(cells[0].miners.len(), 1);
    // through the binary's entry point a benchmark yields no hits
    assert!(saltmill::run(config).unwrap().is_empty());
}

/// Capitals are matched on the host: the CPU miner checks them itself, and
/// the GPU's candidates with the wrong case are passed over, not failed.
#[test]
fn case_sensitive_patterns_match_the_checksummed_address() {
    for compute in ["cpu", "auto"] {
        let hits = run(&[
            "-s",
            "create3",
            "-c",
            CALLER,
            "--prefix",
            "aB",
            "--suffix",
            "E0f",
            "--case-sensitive",
            "-n",
            "2",
            "--compute",
            compute,
            "--gpu-batch-bits",
            "20",
            "-q",
        ])
        .unwrap();
        assert_eq!(hits.len(), 2);
        for hit in hits {
            let address = checksum(&hit.address);
            assert!(
                address.starts_with("0xaB") && address.ends_with("E0f"),
                "{address}"
            );
        }
    }
}

#[test]
fn json_hits_carry_what_derives_them() {
    let path = std::env::temp_dir().join(format!("saltmill-json-{}.jsonl", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let hits = run(&[
        "-s",
        "create3",
        "-c",
        CALLER,
        "--chain-id",
        "8453",
        "--suffix",
        "abc",
        "-n",
        "2",
        "--compute",
        "cpu",
        "-q",
        "--json",
        "--output",
        path.to_str().unwrap(),
    ])
    .unwrap();
    let written = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    let objects: Vec<serde_json::Value> = written
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(objects.len(), 2);
    for (object, hit) in objects.iter().zip(&hits) {
        assert_eq!(object["address"], checksum(&hit.address));
        assert_eq!(object["chain_id"], 8453);
        // work is counted a chunk at a time, so an early hit can report zero
        assert!(object["tried"].is_u64());
        assert!(object["elapsed_seconds"].as_f64().unwrap() >= 0.0);

        // the object alone is enough to check the salt
        let salt = object["salt"].as_str().unwrap();
        let caller = object["caller"].as_str().unwrap();
        let chain = object["chain_id"].to_string();
        let checked = run(&[
            "-s",
            object["scheme"].as_str().unwrap(),
            "-c",
            caller,
            "--chain-id",
            &chain,
            "--check",
            salt,
        ])
        .unwrap();
        assert_eq!(checked[0].address, hit.address);
    }
}

/// Repeated --prefix flags are alternatives; the default compute mode puts
/// the whole table through the GPU kernel where there is one.
#[test]
fn alternative_prefixes_are_all_mined() {
    let hits = run(&[
        "-s",
        "create3",
        "-c",
        CALLER,
        "--prefix",
        "aaa",
        "--prefix",
        "bbb",
        "--prefix",
        "ccc",
        "-n",
        "24",
        "--gpu-batch-bits",
        "16",
        "-q",
    ])
    .unwrap();
    assert_eq!(hits.len(), 24);
    let mut seen = std::collections::BTreeSet::new();
    for hit in hits {
        let address = checksum(&hit.address).to_lowercase();
        assert!(
            ["0xaaa", "0xbbb", "0xccc"].contains(&&address[..5]),
            "{address}"
        );
        seen.insert(address[..5].to_string());
    }
    // 24 hits all on one of three equally likely prefixes: 3^-23
    assert!(seen.len() > 1);
}

/// Each hit of a --best run beats the one before, on the CPU alone and with
/// the GPU's target replaced as the run goes.
#[test]
fn best_runs_print_only_improvements() {
    for (compute, measure) in [("cpu", "total-zeros"), ("auto", "leading-zeros")] {
        let hits = run(&[
            "-s",
            "create3",
            "-c",
            CALLER,
            "--best",
            measure,
            "--time-limit",
            "2",
            "--compute",
            compute,
            "--gpu-batch-bits",
            "18",
            "-q",
        ])
        .unwrap();
        let score = |hit: &Hit| match measure {
            "total-zeros" => hit.address.iter().filter(|&&byte| byte == 0).count(),
            _ => hit.address.iter().take_while(|&&byte| byte == 0).count(),
        };
        let scores: Vec<_> = hits.iter().map(score).collect();
        assert!(scores[0] >= 1 && scores.len() >= 2, "{scores:?}");
        assert!(
            scores.windows(2).all(|pair| pair[0] < pair[1]),
            "{scores:?}"
        );
    }
}
