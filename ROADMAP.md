# Roadmap

Planned features, in the order they should be built. Each entry gives the behavior, the design, the code it touches, how it is verified, and its size (small: under a day; medium: a few days; large: a week or more).

Two rules hold for all of them, as they do for the code today:

- A flag that would be silently ignored is an error.
- Every hit is recomputed on the host through the reference derivation before it is printed, whatever produced it.

## 0.2: inputs and outputs

These three change only the command line and the session; no kernel changes.

### 1. Take the init code, not only its hash (small)

Hashing the init code by hand is the easiest way to mine a valid-looking salt for the wrong address.

- **Flags:** `--init-code <HEX>`, `--init-code-file <PATH>` (hex text), and `--artifact <PATH>` for a Foundry or Hardhat build artifact, each with optional `--constructor-args <HEX>` (already ABI-encoded, for example by `cast abi-encode`). All conflict with `--init-code-hash` and with `--scheme create3`.
- **Design:** resolve to the hash in `cli.rs` (`keccak256(init code ++ constructor args)`); the rest of the program is unchanged, and the panel already shows the hash. Read `bytecode.object` (Foundry) or `bytecode` (Hardhat) from the artifact. Refuse bytecode that still contains unlinked library placeholders (`__$…$__`).
- **Not in scope:** ABI-encoding constructor arguments from typed values.
- **Dependency:** `serde_json`.
- **Verified by:** a fixture artifact whose expected hash comes from `cast keccak`, and an end-to-end run whose address matches `cast create2`.

### 2. Checksum-case matching (small)

`--prefix C0FFEE --case-sensitive` finds an address whose EIP-55 form has those capitals.

- **Flag:** an explicit `--case-sensitive`, not inference from mixed case: patterns are case-insensitive today and users type either case.
- **Design:** the miners are unchanged and keep finding case-insensitive matches. `Session::submit` then computes the checksum (one keccak on the host) and drops candidates whose letter case differs. A dropped candidate is not a backend error. `Criteria` gains the case mask; `difficulty_bits` adds one bit per pattern letter (a to f), so the estimate and `P(≥1 hit)` stay right. `--check` honors the flag.
- **Limit to document:** the GPU reports 64 candidates per dispatch, so a pattern shorter than three characters can lose candidates; such patterns hit at once anyway.
- **Verified by:** unit tests on the case filter against `cast to-check-sum-address`, and an end-to-end run.

### 3. JSON output (small)

- **Flag:** `--json`. Each hit is one JSON object on its own line on stdout (and in `--output`): salt, address, scheme, factory, caller, guard, chain id, init code hash, salts tried, seconds elapsed. `--check` and `--bench` emit JSON too.
- **Design:** a second formatter beside `Hit::line()` in `session.rs`.
- **Verified by:** parsing the output of an end-to-end run and re-deriving the address from its fields.

## 0.3: richer targets and derivations

Items 4 and 5 both change how the target reaches the miners, so they share one refactor: the session owns a list of targets that can be replaced while miners run, with a generation number the miners poll.

### 4. Alternative targets (medium)

One run hunts several acceptable addresses.

- **Flags:** `--prefix` and `--suffix` become repeatable; each alternative is combined with the other target flags, and a hit matches any one alternative. Cap of 8.
- **Design:** the kernel input grows from one 11-word target to a count plus up to 8 targets, checked in a loop after the last hash (`keccak_bi_core.cl`, `target_words`, `INPUT_WORDS` in both backends). The CPU miners loop over the same list. Difficulty is the sum of the alternatives' probabilities.
- **Risk:** the per-candidate check gets slower. Measure with `--bench` before and after with one target; a single target must not regress.
- **Verified by:** the existing batch tests (every candidate of a GPU batch against the reference) extended to multi-target lists.

### 5. "Best so far" mode (medium)

Keep mining and print each result that beats the last, as create2crunch does, instead of choosing a threshold up front.

- **Flag:** `--best leading-zeros|total-zeros`. Conflicts with `--count`; runs until interrupted or `--time-limit`, and succeeds if anything was found.
- **Design:** after each hit the session tightens the target (one more leading zero byte, or one more zero byte) and bumps the generation. The GPU calls `set_target` between dispatches, which the runtime target already allows; CPU threads re-read between counter batches. A hit found under the previous target is dropped, not treated as a backend error, so `submit` must know which generation produced it.
- **Later:** scores that a mask cannot express (weighted mixes of leading and total zeros) need a kernel-side score threshold.
- **Verified by:** a session unit test that feeds hits across a generation change, and an end-to-end run with an easy metric.

### 6. Factory names and the other CreateX salt forms (medium)

- **Factory names:** `--factory createx` and names for the other common factories (the deterministic deployment proxy, the Safe singleton factory, ERC-2470, the immutable CREATE2 factory). Each address is added only after `cast code` confirms it on mainnet, with a source comment recording the check.
- **CreateX salt forms:** today only the permissioned form is mined (caller in bytes 0-19). CreateX has two more:
  - zero address in bytes 0-19 with byte 20 = `0x01`: guarded as `keccak256(abi.encode(chainId, salt))`, bound to one chain, deployable by anyone;
  - any other salt: guarded as `keccak256(abi.encode(salt))`, deployable by anyone on any chain.
- **Design:** two new `Guard` variants in `plan.rs`. Their guard messages are 64 and 32 bytes, so `guard_message` and `lane_job` generalize over length; the kernel already takes its first message as lane constants. The CLI must make the consequence plain: without the caller in the salt, anyone can deploy to the mined address first, and for CREATE3 with different code.
- **Verified by:** addresses from simulating `deployCreate2` and `deployCreate3` on mainnet with `cast call`, as the existing vectors were, across all plan shapes in `plan::tests::all_plans`.

## 0.4: other hardware

Neither item can be measured on the machine this was developed on. Both need hardware access before they start.

### 7. SIMD keccak on x86 (large)

Non-ARM CPUs use scalar assembly today.

- **Design:** a 4-way AVX2 and an 8-way AVX-512 keccak-f[1600], selected at run time (`--cpu-kernel avx2|avx512`, `auto` picks the widest). AVX-512's `vprolq` and `vpternlogq` map directly onto the rotate and three-input operations the NEON path uses. `keccak_x2::address_pair` generalizes to an N-way batch so all widths share the absorb and chaining code. The AVX-512 intrinsics need Rust 1.89, which is already the minimum.
- **Verified by:** the existing lane-level tests against the reference keccak, run in CI on x86 (hosted runners have AVX2). Performance numbers need a real machine.

### 8. Non-Apple GPUs (large)

The OpenCL kernel has only run on Apple's shim.

1. Run the OpenCL kernel tests in CI on a CPU OpenCL implementation (pocl). This checks the kernel against a second, independent compiler at no hardware cost; do it first.
2. Test on NVIDIA and AMD hardware and fix what breaks.
3. Add a kernel with native 64-bit lanes. Bit interleaving exists because Apple GPUs have no 64-bit integer ALU; on GPUs that do, the plain form should be faster. Select by device capability and verify with the same batch tests.
4. Multi-GPU: `--gpu-device` becomes repeatable (or `all`), one host thread per device, with the dispatch nonce space partitioned by device index so devices never overlap.
5. Tune the batch size per device toward a fixed dispatch time.

## Reconsidered: resumable runs

An earlier idea was `--resume`, saving each miner's counter so a restart continues where it stopped. It does not earn its complexity. Every salt is an independent trial, so a restart with a fresh random tag has the same chance of a hit per second as a resumed run, and the chance of re-trying old salts is negligible. What a restart loses is only the cumulative statistics.

The useful part is smaller: handle Ctrl-C so an interrupted run prints its summary and flushes `--output`, and print the seed so a run can be reproduced. That is a small change and can ship with 0.2.

## Distribution

- A Homebrew tap, once a release carries prebuilt binaries.
- `cargo binstall` metadata pointing at the release archives.
