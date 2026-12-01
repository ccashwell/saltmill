# Roadmap

What is left to build. Each entry gives the behavior, the design, the code it touches, how it is verified, and its size (small: under a day; medium: a few days; large: a week or more).

Done since 0.2: the init code as input, checksum-case matching, JSON output, an orderly stop on Ctrl-C, CreateX salts tied to no caller, factory names, alternative targets and `--best`.

Two rules hold for all of them, as they do for the code today:

- A flag that would be silently ignored is an error.
- Every hit is recomputed on the host through the reference derivation before it is printed, whatever produced it.

## Other hardware

Neither item can be measured on the machine this was developed on. Both need hardware access before they start.

### 1. SIMD keccak on x86 (large)

Non-ARM CPUs use scalar assembly today.

- **Design:** a 4-way AVX2 and an 8-way AVX-512 keccak-f[1600], selected at run time (`--cpu-kernel avx2|avx512`, `auto` picks the widest). AVX-512's `vprolq` and `vpternlogq` map directly onto the rotate and three-input operations the NEON path uses. `keccak_x2::address_pair` generalizes to an N-way batch so all widths share the absorb and chaining code. The AVX-512 intrinsics need Rust 1.89, which is already the minimum.
- **Verified by:** the existing lane-level tests against the reference keccak, run in CI on x86 (hosted runners have AVX2). Performance numbers need a real machine.

### 2. Non-Apple GPUs (large)

The OpenCL kernel has only run on Apple's shim.

1. Run the OpenCL kernel tests in CI on a CPU OpenCL implementation (pocl). This checks the kernel against a second, independent compiler at no hardware cost; do it first.
2. Test on NVIDIA and AMD hardware and fix what breaks.
3. Add a kernel with native 64-bit lanes. Bit interleaving exists because Apple GPUs have no 64-bit integer ALU; on GPUs that do, the plain form should be faster. Select by device capability and verify with the same batch tests.
4. Multi-GPU: `--gpu-device` becomes repeatable (or `all`), one host thread per device, with the dispatch nonce space partitioned by device index so devices never overlap.
5. Tune the batch size per device toward a fixed dispatch time.

## Smaller follow-ups

- `--best` with a score a mask cannot express (a weighted mix of leading and total zero bytes) needs a score threshold in the kernel.
- `--bench` measures a single target; a flag to measure a full table of eight would show what alternatives cost on a given GPU.

## Decided against: resumable runs

An earlier idea was `--resume`, saving each miner's counter so a restart continues where it stopped. It does not earn its complexity. Every salt is an independent trial, so a restart with a fresh random tag has the same chance of a hit per second as a resumed run, and the chance of re-trying old salts is negligible. What a restart loses is only the cumulative statistics. The useful part, an orderly stop on Ctrl-C, is done.

## Distribution

- A Homebrew tap, once a release carries prebuilt binaries.
- `cargo binstall` metadata pointing at the release archives.
