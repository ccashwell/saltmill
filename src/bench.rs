//! `--bench`: the hash rate of each scheme on each set of processors.
//!
//! Every cell is a real mining run through the same miners, against a
//! target no address will meet, timed from the moment all of its miners are
//! hashing. Cells run one after another, so later ones meet a warmer
//! machine: on a laptop, compare cells measured in separate invocations
//! before reading much into a small difference.

use crate::cli::{BenchSpec, Compute, Config};
use crate::keccak::keccak256;
use crate::pattern::{Criteria, Pattern};
use crate::plan::{Guard, Plan, Scheme, CREATE3_PROXY_INIT_CODE, CREATEX};
use crate::session::{Session, StatusMode};
use crate::{mine, Limit};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

const SCHEMES: [Scheme; 2] = [Scheme::Create2, Scheme::Create3];
const COMPUTES: [Compute; 3] = [Compute::Cpu, Compute::Gpu, Compute::Hybrid];

/// The derivation measured for a scheme: plain CREATE2, and CREATE3 through
/// CreateX. Keccak takes the same time whatever it hashes, so the factory,
/// caller and init code hash are filler bytes, not real accounts.
pub fn plan(scheme: Scheme) -> Plan {
    let caller = [0xca; 20];
    match scheme {
        Scheme::Create2 => Plan::new(scheme, Guard::None, [0xfa; 20], caller, [0x1c; 32]),
        Scheme::Create3 => Plan::new(
            scheme,
            Guard::CreateX { chain_id: None },
            CREATEX,
            caller,
            keccak256(&CREATE3_PROXY_INIT_CODE),
        ),
    }
}

/// A target that is never met (one address in 2^160), so a measurement is
/// never cut short by a hit.
pub fn criteria() -> Criteria {
    Criteria {
        pattern: Pattern::exact(&[0xff; 20]),
        total_zero_bytes: None,
        ..Default::default()
    }
}

/// One scheme measured on one set of processors.
#[derive(Clone, Debug)]
pub struct Cell {
    pub scheme: Scheme,
    pub compute: Compute,
    /// salts per second, or why the cell could not run
    pub rate: Result<f64, String>,
    /// the miners that ran, as the status panel describes them
    pub miners: Vec<String>,
}

/// Measure every cell the spec and `--compute` select.
pub fn measure(config: &Config, spec: BenchSpec) -> Result<Vec<Cell>, String> {
    let schemes: Vec<Scheme> = SCHEMES
        .into_iter()
        .filter(|&scheme| spec.scheme.is_none_or(|only| only == scheme))
        .collect();
    let computes: Vec<Compute> = COMPUTES
        .into_iter()
        .filter(|&compute| config.compute == Compute::Auto || config.compute == compute)
        .collect();
    let total = schemes.len() * computes.len();
    if !config.quiet {
        eprintln!(
            "measuring {total} combination(s) for {} s each",
            spec.seconds
        );
    }

    let mut cells = Vec::with_capacity(total);
    for &scheme in &schemes {
        for &compute in &computes {
            let cell = measure_cell(config, scheme, compute, spec.seconds);
            if crate::interrupted() {
                return Err("interrupted".into());
            }
            match &cell.rate {
                Ok(rate) if !config.quiet => eprintln!(
                    "{:<20} {:<7} {:>7.1} M/s",
                    scheme_name(scheme),
                    compute_name(compute),
                    rate / 1e6
                ),
                Ok(_) => {}
                Err(e) => eprintln!(
                    "warning: {} on {} was not measured: {e}",
                    scheme_name(scheme),
                    compute_name(compute)
                ),
            }
            cells.push(cell);
        }
    }
    if cells.iter().all(|cell| cell.rate.is_err()) {
        return Err("nothing could be measured".into());
    }
    Ok(cells)
}

/// Measure and print the table to stdout.
pub fn run(config: &Config, spec: BenchSpec) -> Result<(), String> {
    let cells = measure(config, spec)?;
    if config.json {
        println!("{}", json(&cells, spec.seconds));
    } else {
        print!("{}", render(&cells, spec.seconds));
    }
    Ok(())
}

fn measure_cell(config: &Config, scheme: Scheme, compute: Compute, seconds: u64) -> Cell {
    let mut cell_config = config.clone();
    cell_config.plan = plan(scheme);
    cell_config.targets = criteria().into();
    cell_config.compute = compute;
    cell_config.bench = None;

    let session = Arc::new(Session::new(
        cell_config.plan.clone(),
        cell_config.targets.clone(),
        1,
        None,
        StatusMode::Quiet,
    ));
    let limit = Limit {
        window: Duration::from_secs(seconds),
        after_startup: true,
    };
    let measured = mine(&cell_config, &session, Some(limit));
    let miners = session
        .miners()
        .into_iter()
        .map(|(_, description)| description)
        .collect();
    let rate = match (measured, session.finish()) {
        (Err(e), _) | (Ok(_), Err(e)) => Err(e),
        (Ok(Some(measured)), Ok(_)) => Ok(measured.tried as f64 / measured.elapsed.as_secs_f64()),
        (Ok(None), Ok(_)) => Err("the run ended before the measurement did".into()),
    };
    Cell {
        scheme,
        compute,
        rate,
        miners,
    }
}

fn scheme_name(scheme: Scheme) -> &'static str {
    match scheme {
        Scheme::Create2 => "CREATE2",
        Scheme::Create3 => "CREATE3 via CreateX",
    }
}

fn compute_name(compute: Compute) -> &'static str {
    match compute {
        Compute::Cpu => "CPU",
        Compute::Gpu => "GPU",
        Compute::Hybrid => "Hybrid",
        Compute::Auto => "Auto",
    }
}

/// The results as one JSON object: a rate in salts per second for each
/// measured combination, or the reason it could not run.
pub fn json(cells: &[Cell], seconds: u64) -> serde_json::Value {
    let results: Vec<_> = cells
        .iter()
        .map(|cell| {
            serde_json::json!({
                "scheme": match cell.scheme {
                    Scheme::Create2 => "create2",
                    Scheme::Create3 => "create3",
                },
                "compute": compute_name(cell.compute).to_lowercase(),
                "salts_per_second": cell.rate.as_ref().ok(),
                "error": cell.rate.as_ref().err(),
                "miners": cell.miners,
            })
        })
        .collect();
    serde_json::json!({ "seconds": seconds, "results": results })
}

/// The results as a Markdown table, one row per scheme and one column per
/// set of processors, followed by what each column ran on.
pub fn render(cells: &[Cell], seconds: u64) -> String {
    let mut schemes = Vec::new();
    let mut computes = Vec::new();
    for cell in cells {
        if !schemes.contains(&cell.scheme) {
            schemes.push(cell.scheme);
        }
        if !computes.contains(&cell.compute) {
            computes.push(cell.compute);
        }
    }

    let mut out = String::from("| |");
    for &compute in &computes {
        let _ = write!(out, " {} |", compute_name(compute));
    }
    let _ = write!(out, "\n|---|{}\n", "---|".repeat(computes.len()));
    for &scheme in &schemes {
        let _ = write!(out, "| {} |", scheme_name(scheme));
        for &compute in &computes {
            let cell = cells
                .iter()
                .find(|cell| cell.scheme == scheme && cell.compute == compute);
            match cell.map(|cell| &cell.rate) {
                Some(Ok(rate)) => {
                    let _ = write!(out, " {:.1} |", rate / 1e6);
                }
                _ => out.push_str(" n/a |"),
            }
        }
        out.push('\n');
    }

    let _ = write!(
        out,
        "\nMillions of salts per second, measured for {seconds} s each.\n"
    );
    for &compute in &computes {
        let ran = cells
            .iter()
            .find(|cell| cell.compute == compute && cell.rate.is_ok());
        if let Some(cell) = ran {
            let _ = writeln!(
                out,
                "{}: {}",
                compute_name(compute),
                cell.miners.join(" + ")
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(scheme: Scheme, compute: Compute, rate: Result<f64, String>, miners: &[&str]) -> Cell {
        Cell {
            scheme,
            compute,
            rate,
            miners: miners.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn renders_a_table_with_unmeasured_cells_marked() {
        let cells = [
            cell(Scheme::Create2, Compute::Cpu, Ok(155.04e6), &["14 threads"]),
            cell(Scheme::Create2, Compute::Gpu, Err("no device".into()), &[]),
            cell(Scheme::Create3, Compute::Cpu, Ok(50.26e6), &["14 threads"]),
            cell(Scheme::Create3, Compute::Gpu, Ok(207e6), &["Metal"]),
        ];
        assert_eq!(
            render(&cells, 10),
            "| | CPU | GPU |\n\
             |---|---|---|\n\
             | CREATE2 | 155.0 | n/a |\n\
             | CREATE3 via CreateX | 50.3 | 207.0 |\n\
             \n\
             Millions of salts per second, measured for 10 s each.\n\
             CPU: 14 threads\n\
             GPU: Metal\n"
        );
    }

    #[test]
    fn json_reports_a_rate_or_an_error_per_combination() {
        let cells = [
            cell(Scheme::Create3, Compute::Cpu, Ok(50e6), &["2 threads"]),
            cell(Scheme::Create3, Compute::Gpu, Err("no device".into()), &[]),
        ];
        assert_eq!(
            json(&cells, 5),
            serde_json::json!({
                "seconds": 5,
                "results": [
                    {"scheme": "create3", "compute": "cpu", "salts_per_second": 50e6,
                     "error": null, "miners": ["2 threads"]},
                    {"scheme": "create3", "compute": "gpu", "salts_per_second": null,
                     "error": "no device", "miners": []},
                ]
            })
        );
    }

    #[test]
    fn the_benchmark_target_is_never_met() {
        assert_eq!(criteria().difficulty_bits(), 160.0);
        for scheme in SCHEMES {
            assert_eq!(plan(scheme).scheme, scheme);
        }
    }
}
