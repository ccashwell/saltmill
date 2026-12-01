//! The state every miner of a run shares: the work counter, the stop flag,
//! the verified hits, and the status display.

use crate::keccak::{checksum, hex};
use crate::pattern::{Best, Targets};
use crate::plan::{Guard, Plan, Scheme};
use console::{style, Term};
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, Instant};

/// How progress is reported on stderr.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatusMode {
    /// A live panel repainted in place (stderr is a terminal).
    Panel,
    /// One line every few seconds (stderr is a pipe or file).
    Lines,
    /// Nothing but errors.
    Quiet,
}

/// A verified salt and the address it deploys to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    pub salt: [u8; 32],
    pub address: [u8; 20],
}

impl Hit {
    /// The line printed for a hit: `<salt> <checksummed address>`.
    pub fn line(&self) -> String {
        format!("0x{} {}", hex(&self.salt), checksum(&self.address))
    }

    /// The hit as a JSON object, with everything needed to derive the
    /// address again: the salt and the plan's inputs.
    pub fn json(&self, plan: &Plan) -> serde_json::Value {
        let hash_name = match plan.scheme {
            Scheme::Create2 => "init_code_hash",
            Scheme::Create3 => "proxy_init_code_hash",
        };
        let (guard, chain_id) = match plan.guard {
            Guard::None => ("none", None),
            Guard::CreateX { chain_id } => ("createx", chain_id),
            Guard::CreateXOpen { chain_id } => ("createx-open", chain_id),
        };
        serde_json::json!({
            "salt": format!("0x{}", hex(&self.salt)),
            "address": checksum(&self.address),
            "scheme": match plan.scheme {
                Scheme::Create2 => "create2",
                Scheme::Create3 => "create3",
            },
            "factory": checksum(&plan.factory),
            "caller": checksum(&plan.caller),
            "guard": guard,
            "chain_id": chain_id,
            hash_name: format!("0x{}", hex(&plan.init_code_hash)),
        })
    }
}

struct State {
    hits: Vec<Hit>,
    output: Option<File>,
    error: Option<String>,
    miners: Vec<(&'static str, String)>,
    /// lines of the panel currently on screen
    drawn: usize,
    last_report: Option<Instant>,
    /// recent (time, tried) samples the displayed rate is measured over
    samples: VecDeque<(Instant, u64)>,
    rate: f64,
}

pub struct Session {
    pub plan: Plan,
    /// what counts as a hit now; replaced, with `generation` advanced,
    /// each time a `--best` run finds something to beat
    targets: RwLock<Targets>,
    generation: AtomicU32,
    best: Option<Best>,
    /// hits to collect before stopping; 0 means run until interrupted
    want: u64,
    tried: AtomicU64,
    stop: AtomicBool,
    start: Instant,
    mode: StatusMode,
    /// print hits as JSON objects instead of `<salt> <address>` lines
    json: bool,
    state: Mutex<State>,
}

const PANEL_INTERVAL: Duration = Duration::from_secs(1);
const LINES_INTERVAL: Duration = Duration::from_secs(10);
const RATE_WINDOW: Duration = Duration::from_secs(5);

impl Session {
    pub fn new(
        plan: Plan,
        targets: impl Into<Targets>,
        want: u64,
        output: Option<File>,
        mode: StatusMode,
    ) -> Self {
        let now = Instant::now();
        Self {
            plan,
            targets: RwLock::new(targets.into()),
            generation: AtomicU32::new(0),
            best: None,
            want,
            tried: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            start: now,
            mode,
            json: false,
            state: Mutex::new(State {
                hits: Vec::new(),
                output,
                error: None,
                miners: Vec::new(),
                drawn: 0,
                last_report: None,
                samples: VecDeque::from([(now, 0)]),
                rate: 0.0,
            }),
        }
    }

    /// Print each hit as a JSON object on one line, with the salts tried and
    /// the seconds elapsed when it was found.
    pub fn json(mut self, json: bool) -> Self {
        self.json = json;
        self
    }

    /// Keep mining after each hit for one that is better by this measure.
    pub fn best(mut self, best: Option<Best>) -> Self {
        self.best = best;
        self
    }

    /// The current targets and their generation. A miner holds on to both:
    /// it reloads when `generation` moves on, and passes the generation it
    /// mined under to `submit`.
    pub fn targets(&self) -> (u32, Targets) {
        let targets = self.targets.read().unwrap();
        (self.generation.load(Ordering::Acquire), targets.clone())
    }

    /// The generation of the current targets; cheap enough to poll.
    pub fn generation(&self) -> u32 {
        self.generation.load(Ordering::Relaxed)
    }

    /// Replace the targets and start a new generation.
    pub(crate) fn retarget(&self, targets: Targets) {
        let mut current = self.targets.write().unwrap();
        *current = targets;
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Describe a miner (`gpu`, `cpu`) in the status header, replacing any
    /// earlier description under the same label.
    pub fn set_miner(&self, label: &'static str, description: String) {
        let mut state = self.state.lock().unwrap();
        match state.miners.iter_mut().find(|(name, _)| *name == label) {
            Some(miner) => miner.1 = description,
            None => state.miners.push((label, description)),
        }
    }

    /// The miners described so far, in the order they were first set.
    pub fn miners(&self) -> Vec<(&'static str, String)> {
        self.state.lock().unwrap().miners.clone()
    }

    /// Record `n` candidates tried.
    pub fn add_tried(&self, n: u64) {
        self.tried.fetch_add(n, Ordering::Relaxed);
    }

    pub fn tried(&self) -> u64 {
        self.tried.load(Ordering::Relaxed)
    }

    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }

    /// Stop the run without an error.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Stop the run with an error (the first one wins).
    pub fn fail(&self, message: String) {
        self.state.lock().unwrap().error.get_or_insert(message);
        self.stop.store(true, Ordering::Relaxed);
    }

    /// Offer a salt a miner believes is a hit. It is recomputed through the
    /// reference derivation first: a salt that does not actually match means
    /// the backend that produced it is broken, and that ends the run rather
    /// than letting it keep mining with a kernel that cannot be trusted.
    ///
    /// `generation` is that of the targets the miner was working to. Once a
    /// `--best` run has raised the bar, salts found under the old one still
    /// arrive; they are passed over, not taken for a backend's mistake.
    pub fn submit(&self, salt: [u8; 32], source: &str, generation: u32) {
        let address = self.plan.address(&salt);
        // held from here on, so two hits cannot both pass the same bar
        let mut state = self.state.lock().unwrap();
        let (current, targets) = self.targets();
        if !targets.matches_bits(&address) {
            if generation != current {
                return;
            }
            state.error.get_or_insert(format!(
                "the {source} miner reported salt 0x{} but it derives {}, which does not match \
                 the target; this is a bug in that backend",
                hex(&salt),
                checksum(&address)
            ));
            self.stop.store(true, Ordering::Relaxed);
            return;
        }
        // right bits, wrong capitals: the GPU kernel cannot see the checksum,
        // so it reports these and they are passed over here
        if !targets.matches(&address) {
            return;
        }

        let full = self.want != 0 && state.hits.len() as u64 >= self.want;
        if full || state.hits.iter().any(|hit| hit.salt == salt) {
            return;
        }
        let hit = Hit { salt, address };
        let line = if self.json {
            let mut object = hit.json(&self.plan);
            object["tried"] = self.tried().into();
            object["elapsed_seconds"] = self.start.elapsed().as_secs_f64().into();
            object.to_string()
        } else {
            hit.line()
        };

        // the hit goes to stdout above the panel, which is redrawn below it
        self.erase(&mut state);
        let printed = if cfg!(test) {
            Ok(()) // keep the test log free of mined salts
        } else {
            let mut stdout = std::io::stdout().lock();
            writeln!(stdout, "{line}").and_then(|()| stdout.flush())
        };
        let saved = match state.output.as_mut() {
            Some(file) => writeln!(file, "{line}").and_then(|()| file.flush()),
            None => Ok(()),
        };

        state.hits.push(hit);
        let mut done = self.want != 0 && state.hits.len() as u64 >= self.want;
        if let Some(best) = self.best {
            match targets.tightened(best, &address) {
                Some(better) => self.retarget(better),
                // nothing can beat this hit
                None => done = true,
            }
        }
        if let Err(e) = printed.and(saved) {
            state
                .error
                .get_or_insert(format!("could not write a hit: {e}"));
            self.stop.store(true, Ordering::Relaxed);
        } else if done {
            self.stop.store(true, Ordering::Relaxed);
        } else {
            self.paint(&mut state, Instant::now());
        }
    }

    /// Refresh the status display if it is due. Called from the main thread
    /// a few times a second.
    pub fn tick(&self) {
        let interval = match self.mode {
            StatusMode::Panel => PANEL_INTERVAL,
            StatusMode::Lines => LINES_INTERVAL,
            StatusMode::Quiet => return,
        };
        let now = Instant::now();
        let mut state = self.state.lock().unwrap();
        let since = state.last_report.unwrap_or(self.start);
        // the panel appears immediately; lines wait a full interval
        let first_panel = self.mode == StatusMode::Panel && state.last_report.is_none();
        if !first_panel && now.duration_since(since) < interval {
            return;
        }
        self.paint(&mut state, now);
    }

    /// Take the panel down, print the closing summary, and hand back the
    /// hits or the error that ended the run.
    pub fn finish(&self) -> Result<Vec<Hit>, String> {
        let mut state = self.state.lock().unwrap();
        self.erase(&mut state);
        if let Some(error) = state.error.take() {
            return Err(error);
        }
        if self.mode != StatusMode::Quiet {
            let tried = self.tried();
            let secs = self.start.elapsed().as_secs_f64();
            eprintln!(
                "{} hit(s) after {} salts in {} ({:.1} M/s average)",
                state.hits.len(),
                fmt_count(tried),
                fmt_duration(secs),
                tried as f64 / secs.max(1e-9) / 1e6
            );
        }
        Ok(state.hits.clone())
    }

    fn erase(&self, state: &mut State) {
        if state.drawn > 0 {
            let _ = Term::stderr().clear_last_lines(state.drawn);
            state.drawn = 0;
        }
    }

    fn paint(&self, state: &mut State, now: Instant) {
        if self.mode == StatusMode::Quiet {
            return;
        }
        let tried = self.tried();

        // rate over the last few seconds: recent enough to show thermal
        // throttling, long enough to cover several GPU dispatches, which
        // each land tens of millions of candidates at once
        state.samples.push_back((now, tried));
        while state.samples.len() > 2 && now.duration_since(state.samples[1].0) >= RATE_WINDOW {
            state.samples.pop_front();
        }
        let (since, tried_then) = state.samples[0];
        let window = now.duration_since(since).as_secs_f64();
        if window >= 0.25 {
            state.rate = (tried - tried_then) as f64 / window;
        }
        state.last_report = Some(now);
        let elapsed = now.duration_since(self.start).as_secs_f64();

        if self.mode == StatusMode::Lines {
            eprintln!(
                "{}: {} salts tried, {:.1} M/s, {} found",
                fmt_duration(elapsed),
                fmt_count(tried),
                state.rate / 1e6,
                state.hits.len()
            );
            return;
        }

        let lines = self.panel(state, tried, elapsed);
        let term = Term::stderr();
        let width = term.size().1.max(20) as usize - 1;
        let mut out = String::new();
        for line in &lines {
            // a wrapped line would throw off the count erase() relies on
            let _ = writeln!(out, "{}", console::truncate_str(line, width, "\u{2026}"));
        }
        self.erase(state);
        if term.write_str(&out).is_ok() {
            state.drawn = lines.len();
        }
    }

    fn panel(&self, state: &State, tried: u64, elapsed: f64) -> Vec<String> {
        let label = |s: &str| format!("{:>11}", style(s).dim());
        let dim = |s: String| style(s).dim().to_string();
        let rule = "\u{2500}".repeat(64);
        let plan = &self.plan;

        let mut lines = vec![style(format!("saltmill {rule}")).cyan().to_string()];
        lines.push(format!("{} {}", label("scheme"), scheme_label(plan)));
        lines.push(format!("{} {}", label("factory"), checksum(&plan.factory)));
        if matches!(plan.guard, Guard::CreateX { .. }) || plan.caller != [0u8; 20] {
            lines.push(format!("{} {}", label("caller"), checksum(&plan.caller)));
        }
        let hash_label = match plan.scheme {
            Scheme::Create2 => "init hash",
            Scheme::Create3 => "proxy hash",
        };
        lines.push(format!(
            "{} 0x{}",
            label(hash_label),
            hex(&plan.init_code_hash)
        ));
        for (name, description) in &state.miners {
            lines.push(format!("{} {}", label(name), description));
        }
        let (_, targets) = self.targets();
        let difficulty_bits = targets.difficulty_bits();
        let alternatives = targets.as_slice();
        for (i, criteria) in alternatives.iter().enumerate() {
            let mut line = format!(
                "{} {}",
                label(if i == 0 { "target" } else { "or" }),
                style(criteria).green()
            );
            if i + 1 == alternatives.len() {
                let _ = write!(line, "   {}", dim(format!("1 in 2^{difficulty_bits:.1}")));
            }
            lines.push(line);
        }
        lines.push(dim(format!("{rule}{}", "\u{2500}".repeat(9))));

        let found = match self.want {
            0 => state.hits.len().to_string(),
            want => format!("{} / {want}", state.hits.len()),
        };
        lines.push(format!(
            "{} {:<22}{} {}",
            label("elapsed"),
            fmt_duration(elapsed),
            label("tried"),
            fmt_count(tried),
        ));
        lines.push(format!(
            "{} {:<22}{} {}",
            label("rate"),
            format!("{:.1} M/s", state.rate / 1e6),
            label("found"),
            found,
        ));

        // expected time per hit, and the chance a hit was due by now
        let expected = 2f64.powf(difficulty_bits);
        let (eta, due) = if state.rate > 0.0 {
            let chance = 1.0 - (-(tried as f64) / expected).exp();
            (
                fmt_duration(expected / state.rate),
                format!("{:.0}%", chance * 100.0),
            )
        } else {
            ("\u{2014}".to_string(), "\u{2014}".to_string())
        };
        lines.push(format!(
            "{} {:<22}{} {}",
            label("avg/hit"),
            eta,
            label("P(\u{2265}1 hit)"),
            due,
        ));
        lines
    }
}

/// One line naming the derivation a plan mines for.
pub fn scheme_label(plan: &Plan) -> String {
    let scheme = match plan.scheme {
        Scheme::Create2 => "CREATE2",
        Scheme::Create3 => "CREATE3",
    };
    let mined = plan.mined_bytes();
    let chain = |chain_id: Option<u64>| match chain_id {
        Some(chain_id) => format!("chain {chain_id} only"),
        None => "any chain".to_string(),
    };
    match plan.guard {
        Guard::None => format!("{scheme} \u{00b7} raw salt, {mined} bytes mined"),
        Guard::CreateX { chain_id } => format!(
            "{scheme} via CreateX \u{00b7} permissioned salt, {mined} bytes mined, {}",
            chain(chain_id)
        ),
        Guard::CreateXOpen { chain_id } => format!(
            "{scheme} via CreateX \u{00b7} open salt (any caller), {mined} bytes mined, {}",
            chain(chain_id)
        ),
    }
}

/// Format a count with a scale word (e.g. `1.23 billion`).
pub fn fmt_count(n: u64) -> String {
    const UNITS: [(f64, &str); 4] = [
        (1e12, "trillion"),
        (1e9, "billion"),
        (1e6, "million"),
        (1e3, "thousand"),
    ];
    let f = n as f64;
    for (scale, name) in UNITS {
        if f >= scale {
            return format!("{:.2} {name}", f / scale);
        }
    }
    n.to_string()
}

/// Format a duration in seconds as a compact human string (e.g. `2h 3m`,
/// `6m 12s`, `4.2s`), or a marker for estimates too long to matter.
pub fn fmt_duration(secs: f64) -> String {
    if !secs.is_finite() || secs >= 315_360_000.0 {
        return "> 10 years".to_string();
    }
    if secs < 10.0 {
        return format!("{:.1}s", secs.max(0.0));
    }
    let secs = secs as u64;
    let (d, h, m, s) = (secs / 86400, secs / 3600 % 24, secs / 60 % 60, secs % 60);
    if d > 0 {
        format!("{d}d {h}h")
    } else if h > 0 {
        format!("{h}h {m}m")
    } else if m > 0 {
        format!("{m}m {s}s")
    } else {
        format!("{s}s")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pattern::{Criteria, Pattern};
    use crate::plan::tests::all_plans;

    fn session(want: u64) -> Session {
        // every address whose last nibble is zero is a hit: easy to find by
        // scanning counters in a test
        let criteria = Criteria {
            pattern: Pattern::from_suffix(&[0]),
            total_zero_bytes: None,
            ..Default::default()
        };
        let plan = all_plans().remove(5);
        Session::new(plan, criteria, want, None, StatusMode::Quiet)
    }

    fn salts(session: &Session, matching: bool) -> impl Iterator<Item = [u8; 32]> + '_ {
        (0u64..)
            .map(|counter| session.plan.salt(&[0; 3], counter))
            .filter(move |salt| {
                session.targets().1.matches(&session.plan.address(salt)) == matching
            })
    }

    #[test]
    fn submit_collects_hits_until_the_count_is_reached() {
        let session = session(2);
        let hits: Vec<_> = salts(&session, true).take(3).collect();

        session.submit(hits[0], "test", 0);
        session.submit(hits[0], "test", 0); // duplicates are ignored
        assert!(!session.stopped());
        session.submit(hits[1], "test", 0);
        assert!(session.stopped());
        session.submit(hits[2], "test", 0); // past the count: dropped

        let found = session.finish().unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].salt, hits[0]);
        assert_eq!(found[1].address, session.plan.address(&hits[1]));
    }

    #[test]
    fn submit_fails_the_run_on_a_salt_that_does_not_match() {
        let session = session(1);
        let miss = salts(&session, false).next().unwrap();
        session.submit(miss, "gpu", 0);
        assert!(session.stopped());
        let error = session.finish().unwrap_err();
        assert!(error.contains("gpu miner"), "{error}");
    }

    #[test]
    fn submit_passes_over_a_salt_with_the_wrong_checksum_case() {
        let session = session(1);
        let suffix = Criteria {
            pattern: Pattern::from_suffix(&[0xa]),
            ..Default::default()
        };
        session.retarget(suffix.into());
        let candidates: Vec<_> = salts(&session, true).take(40).collect();
        let lower = |salt: &[u8; 32]| checksum(&session.plan.address(salt)).ends_with('a');
        let wrong = *candidates.iter().find(|salt| !lower(salt)).unwrap();
        let right = *candidates.iter().find(|salt| lower(salt)).unwrap();

        session.retarget(
            Criteria {
                case: crate::pattern::Case::from_suffix("a"),
                ..suffix
            }
            .into(),
        );
        session.submit(wrong, "gpu", 2);
        assert!(!session.stopped());
        session.submit(right, "gpu", 2);
        assert!(session.stopped());
        assert_eq!(session.finish().unwrap()[0].salt, right);
    }

    #[test]
    fn best_raises_the_bar_and_passes_over_what_no_longer_clears_it() {
        let leading = Criteria {
            pattern: Pattern::from_leading_zero_bytes(1),
            ..Default::default()
        };
        let plan = all_plans().remove(0);
        let session =
            Session::new(plan, leading, 0, None, StatusMode::Quiet).best(Some(Best::LeadingZeros));
        let zeros =
            |salt: &[u8; 32]| crate::pattern::leading_zero_bytes(&session.plan.address(salt));
        let mut ones = (0u64..)
            .map(|counter| session.plan.salt(&[0; 4], counter))
            .filter(|salt| zeros(salt) == 1);
        let (first, second) = (ones.next().unwrap(), ones.next().unwrap());
        let two = (0u64..)
            .map(|counter| session.plan.salt(&[0; 4], counter))
            .find(|salt| zeros(salt) >= 2)
            .unwrap();

        session.submit(first, "cpu", 0);
        let (generation, targets) = session.targets();
        assert_eq!(generation, 1);
        assert_eq!(targets.as_slice()[0].pattern.bits(), 16);
        // found before the bar went up: no hit, and no backend to blame
        session.submit(second, "gpu", 0);
        assert!(!session.stopped());
        session.submit(two, "gpu", 0);
        assert!(!session.stopped());
        // reported as meeting the current bar when it does not: a real fault
        let hits = {
            let salts: Vec<_> = session
                .state
                .lock()
                .unwrap()
                .hits
                .iter()
                .map(|h| h.salt)
                .collect();
            salts
        };
        assert_eq!(hits, [first, two]);
        session.submit(second, "gpu", session.generation());
        assert!(session.stopped());
        assert!(session.finish().unwrap_err().contains("gpu miner"));
    }

    #[test]
    fn hit_line_is_salt_then_checksummed_address() {
        let hit = Hit {
            salt: [0x0a; 32],
            address: crate::plan::CREATEX,
        };
        assert_eq!(
            hit.line(),
            format!(
                "0x{} 0xba5Ed099633D3B313e4D5F7bdc1305d3c28ba5Ed",
                "0a".repeat(32)
            )
        );
    }

    #[test]
    fn hit_json_carries_the_derivation() {
        // the CreateX CREATE3 vector reproduced on Base (chain 8453)
        let plan = Plan::new(
            Scheme::Create3,
            Guard::CreateX {
                chain_id: Some(8453),
            },
            crate::plan::CREATEX,
            crate::keccak::parse_fixed(crate::plan::tests::CALLER).unwrap(),
            crate::keccak::keccak256(&crate::plan::CREATE3_PROXY_INIT_CODE),
        );
        let salt = crate::keccak::parse_fixed(
            "0x1234567890abcdef1234567890abcdef12345678010102030405060708090a0b",
        )
        .unwrap();
        let hit = Hit {
            salt,
            address: plan.address(&salt),
        };
        let json = hit.json(&plan);
        assert_eq!(
            json["salt"],
            "0x1234567890abcdef1234567890abcdef12345678010102030405060708090a0b"
        );
        assert_eq!(json["address"], checksum(&hit.address));
        assert_eq!(json["scheme"], "create3");
        assert_eq!(
            json["factory"],
            "0xba5Ed099633D3B313e4D5F7bdc1305d3c28ba5Ed"
        );
        assert_eq!(json["caller"], "0x1234567890AbcdEF1234567890aBcdef12345678");
        assert_eq!(
            (&json["guard"], &json["chain_id"]),
            (&"createx".into(), &8453.into())
        );
        assert!(json["proxy_init_code_hash"]
            .as_str()
            .unwrap()
            .starts_with("0x21c35dbe"));
        assert!(json.get("init_code_hash").is_none());
    }

    #[test]
    fn formats_counts_and_durations() {
        assert_eq!(fmt_count(999), "999");
        assert_eq!(fmt_count(1_230_000_000), "1.23 billion");
        assert_eq!(fmt_duration(4.25), "4.2s");
        assert_eq!(fmt_duration(372.0), "6m 12s");
        assert_eq!(fmt_duration(90_000.0), "1d 1h");
        assert_eq!(fmt_duration(f64::INFINITY), "> 10 years");
    }
}
