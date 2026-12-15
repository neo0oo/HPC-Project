---
title: "Infinite Monkeys on SciTech"
subtitle: "Build, Parallelize, Measure and Optimize an HPC Application — Final Report"
author:
  - "Group 02"
  - "David-Andrei Dumitrescu · Lorenzo de Barros Coelho Hoffmann · Neo Medic"
  - "Mohamed Abdelhadi Moumeni · Raji As'ad Fahim Nasr Allah · Dominic Potec"
date: "December 2026"
geometry: "a4paper, margin=2.1cm"
fontsize: 10.5pt
colorlinks: true
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - \usepackage{booktabs}
  - \setlength{\parskip}{3pt}
---

**Repository:** <https://github.com/neo0oo/HPC-Project> (tag `v1.0-report`: `git checkout v1.0-report`).
**Reproduce:** `REPRODUCE.md` lists every command; `bash slurm/run_all.sh` submits all experiments. Every job writes its git commit, modules, compiler flags, CPU model and Slurm request to `results/logs/<job>_<id>.env`. Every number in this report is in `docs/FINDINGS.md` with its job ID.

# 1. Problem and motivation

Many simulated "monkeys" type uniformly random characters from a 27-symbol alphabet (a–z and space). We count how often short targets from *Romeo and Juliet* appear, and measure how long it takes until a target first appears. Both have exact answers: a target of length L is expected (n − L + 1) / 27ᴸ times in n characters, and the expected wait until its first appearance is given by Conway's formula, which is about 27ᴸ. So every result can be checked against theory.

The computational interest is that the cost grows by **27× per extra character**: 9 letters ("wherefore") need about 7.6 × 10¹² characters, 12 letters about 1.5 × 10¹⁷. The work is easy to split, so the HPC questions are: how fast can one core type, where does the remaining time go (random number generation, matching, stop signalling, load imbalance), and how far does more hardware push the longest target we can find. Our success metric is **characters per second**, with exact agreement with the serial counts and with theory.

# 2. Application architecture

- **Random generator:** xoshiro256\*\*, with an unbiased draw of 0–26 (Lemire's method).
- **Decomposition into fixed chunks.** The n characters are split into chunks of C characters (default 2²⁴). Chunk i has its own generator, seeded only from (seed, i). Workers take chunks, so **the counts are bit-identical for any number of threads, ranks, nodes or GPUs**. This turns correctness into an exact test: `serial == omp == mpi == hybrid == cuda`. Windows crossing a chunk boundary are not counted; the theory accounts for this.
- **Matching.** The baseline ("chunked") kernel keeps a rolling base-27 hash of the last L characters and makes one pass per target. The optimized ("fused") kernel is described in Section 7.
- **Two modes.** *Count* mode types n characters and counts every target (scaling, theory checks, optimization). *First-match* mode types until any worker finds the target and then stops everyone; this is the only part with real communication.

# 3. HPC implementation

- **OpenMP** (`src/omp.c`): a parallel loop over chunks, with per-thread counters reduced at the end. Schedule and chunk size are parameters.
- **MPI** (`src/mpi.c`): ranks take interleaved chunk ranges; one `MPI_Reduce` of the counts at the end. The same file builds the **hybrid MPI + OpenMP** version.
- **First match** (`src/first_match.c`, MPI + OpenMP): threads share an atomic "found" flag. Every K chunks the ranks agree on the earliest hit, either with a blocking `MPI_Allreduce` (sync) or with `MPI_Iallreduce` overlapped with the next round (async). The reported position is the same for any number of cores.
- **Additional technologies:** **CUDA** (`cuda/monkey.cu`, one thread per chunk, targets in constant memory, warp-shuffle reduction) and **OpenACC** (`src/acc.c`, the same loop with `#pragma acc parallel loop`, built with nvhpc for GPU and for multicore CPU).
- **Slurm:** one `.sbatch` per experiment, chained by `run_all.sh` behind a smoke test (`afterok`). Each job builds its own binary in `build/<job-id>/`.

# 4. Experimental methodology

**Cluster.** Nodes haskell and fortran have 2× AMD EPYC 9755 (Zen 5, 2×128 cores, SMT on, 2 NUMA nodes); julia has 2× EPYC 9745 (Zen 5c), about 25% slower for our code. GPUs: RTX 6000 Ada (haskell) and RTX PRO 6000 Blackwell (fortran, julia). Software: GCC 12.3.0 and OpenMPI 4.1.5 (EESSI), nvhpc 25.7, CUDA 12.8, Python 3.11.4. Flags: `-O3 -std=gnu11`.

**Limits.** The `student` QOS allows 64 CPUs (hardware threads) and 1 GPU per user. Most jobs therefore use 32 physical cores (`--hint=nomultithread`), either on one node or as 2 nodes × 16 cores. Threads are pinned with `OMP_PLACES=cores`.

**Measurements.** Wall-clock time from inside the program (`omp_get_wtime`/`MPI_Wtime`), characters/s, speedup S = T₁ / Tₚ, efficiency E = S / p, load imbalance (max/min busy time per worker), and communication time. Every point is the median of 3 repetitions (5–50 seeds for first-match). Speedups are only computed within one job, so they never mix node types. Slurm accounting (`sacct`: elapsed, CPU time, MaxRSS) is in `results/logs/sacct.txt`.

**Baseline.** 1 core, baseline kernel, 1 target: 7.2 × 10⁸ characters/s on haskell/fortran (5.8 × 10⁸ on julia, job 30127), with run-to-run spread under 0.5%. Target length has no effect on speed.

# 5. Results

## 5.1 Strong and weak scaling on one node

![Strong scaling, OpenMP (job 31203) and MPI (job 31230), n = 1.2 × 10¹¹ characters. The 64-thread point uses 2 SMT threads per core.](../results/figures/scaling_strong.png){width=88%}

| Workers | OpenMP time (s) | Speedup | Eff. | MPI time (s) | Speedup | Eff. |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 165.71 | 1.00 | 1.000 | 166.62 | 1.00 | 1.000 |
| 8 | 20.80 | 7.97 | 0.996 | 20.83 | 8.00 | 1.000 |
| 32 | 5.21 | 31.83 | 0.995 | 5.23 | 31.84 | 0.995 |
| 64 (SMT) | 4.55 | 36.40 | 0.569 | — | — | — |

Strong scaling is almost ideal up to 32 cores for both models. Weak scaling (10¹⁰ characters per worker) keeps an efficiency of at least 0.997 at every size, for OpenMP with close or spread binding and for MPI (job 31204, 31231); binding makes no difference. The reasons are visible in the measurements: chunks are independent, the kernel works from registers with no memory traffic, and the only MPI message is one reduction taking 4.5 × 10⁻⁵ to 2.3 × 10⁻⁴ s against 5–166 s of compute. **SMT adds only 14%**: two threads on one core compete for the same integer units, which the kernel already keeps busy.

## 5.2 One node vs two nodes, and hybrid

The same 16 MPI ranks take 10.44 s on one node and 10.44 s split 8 + 8 over two nodes; 16 + 16 ranks on two nodes take 5.24 s, exactly half (job 31338). Every hybrid split on 2 nodes × 16 cores, from 32 ranks × 1 thread to 2 ranks × 16 threads, runs in 5.21–5.22 s, all within 0.4% (job 31339). With one reduction per run there is nothing for the hybrid model to save. It only matters when communication is frequent, which is the first-match case below.

## 5.3 Time to solution and agreement with theory

First-match runs on 32 cores agree with Conway's expected waiting times within the statistical error: measured/expected = 1.00 (romeo, 5 letters), 0.90 (juliet), 0.89 (capulet), 0.96 (montague), 0.91 (wherefore, 9 letters; 5 runs). The spread (sd/mean 0.6–1.1) matches the near-exponential distribution theory predicts. **"wherefore" was found in all 5 runs on 32 cores, after 102–506 s** (2.8 × 10¹² to 1.4 × 10¹³ characters).

Time-to-solution scales worse than counting: for capulet (same 20 seeds per point) the speedup is 3.9 on 4 cores, 15.3 on 16 and 22.4 on 32 (efficiency 0.70). The runs are short (0.2–5 s), so the fixed costs of the stop check and the work done after the hit (0.1% of the work on 1 core, 2.9% on 32) are a visible share. The irregular points (1.55 on 2 cores, 5.9 on 8) come from the hit falling just after a check round, which is quantized by K.

## 5.4 Sensitivity: chunk size and OpenMP schedule

With 32 threads (job 31235), chunk sizes from 2¹² to 2²⁴ all give 5.52–5.57 s. `dynamic,1` and `guided` are best; `static` is about 1% slower (imbalance 1.016–1.022 vs 1.000). Below 2¹⁴ the cost of seeding and scheduling each chunk appears (5.70 s at 2¹²). From 2²⁶ up there are too few chunks for 32 threads: imbalance reaches 1.33 at 2³⁰, at 2³² some threads get no chunk at all, and the time rises 14%. Our default (2²⁴) is in the flat region.

## 5.5 Stop-check interval: communication vs wasted work

![First match of "montague" on 2 nodes × 16 cores (job 31340, 8 seeds). Left: median time. Right: communication time and wasted work.](../results/figures/stop_check_k.png){width=88%}

Checking after every chunk (K = 1) with a blocking `MPI_Allreduce` spends 1.35 s of a 5.40 s run in communication. **Overlapping the check with the next round (`MPI_Iallreduce`) removes 93% of that and makes the run 24% faster** (4.13 s). As K grows, communication falls but the work done after the hit rises (async always finishes one extra round: 7.7% wasted at K = 256, vs 2.9% for sync). The best region is K ≈ 16–64 (4.03–4.06 s). This is the classic trade-off between communication frequency and wasted work, and overlap only pays off when communication is frequent.

# 6. Bottleneck analysis

**Hardware counters were not available.** `perf` and LIKWID are not installed, `perf_event_paranoid=4` blocks PAPI, and Nsight Compute reports `ERR_NVGPUCTRPERM`. We used application instrumentation instead: `src/prof.c` times a generate-only pass and each kernel, so matching cost = kernel time − generation time.

**Baseline model.** The serial sweep over the number of targets k fits t(k) = 0.750 + 0.959·k ns per character with error under 0.01 ns (julia, job 30127). Generating a character costs about 2.8 cycles; each target adds about 3.5 cycles, which matches the loop-carried dependency of the rolling hash `w*27 - out*27^L + c` (a 3-cycle multiply plus an add). So matching was the bottleneck: 56% of the time with 1 target, 95% with 16, and it grows linearly with the number of targets because each target is a separate pass.

**Not the bottleneck:** memory (no text is stored; everything is in registers), communication (Section 5.1), load imbalance (1.000–1.009 at the default chunk size) and, on the GPU, PCIe transfers. The Nsight Systems timeline shows host↔device copies under 2 µs in total and the kernel at 100% of GPU time. The only GPU overhead is a one-time 89–96 ms CUDA context start, which matters only for short runs.

# 7. Optimization

**Change 1: fused kernel** (`src/fused.h`). One pass keeps the last 12 characters in a 64-bit shift register (5 bits per character, no multiply), compares the window with all targets at once, and uses a small bitmap filter when many targets share a length. It draws exactly the same random characters, so the counts are identical.

**Change 2, found by cross-checking.** Three other code paths with the same random stream (first-match kernel, OpenACC multicore, the GPU loop run on the CPU) reached about 1.18 × 10⁹ characters/s per core, against 7.6 × 10⁸ for our first fused version. A microbenchmark showed that the grouped matcher cost more than direct comparisons for few targets, so the fused kernel now uses a plain compare loop for up to 3 targets.

![Single-core throughput vs number of 5-letter targets (jobs 31234 and 32267).](../results/figures/optimization_targets.png){width=62%}

| Targets | Baseline (chars/s) | Fused v2 (chars/s) | Speedup |
|---:|---:|---:|---:|
| 1 | 7.24 × 10⁸ | 9.46 × 10⁸ | 1.31× |
| 4 | 2.71 × 10⁸ | 6.39 × 10⁸ | 2.36× |
| 16 | 7.73 × 10⁷ | 6.19 × 10⁸ | 8.01× |
| 8, mixed lengths | 1.48 × 10⁸ | 1.78 × 10⁸ | 1.20× |

On 32 threads the gains carry over: 1 target 2.31 × 10¹⁰ → 3.00 × 10¹⁰ (1.30×), 16 targets 2.46 × 10⁹ → 1.95 × 10¹⁰ (7.9×). The baseline falls as 1/k; the fused kernel stays nearly flat. It helps little when every target has a different length, because each length needs its own comparison group. The profile after the change shows matching at 0.44–1.14 ns per character, so **the bottleneck has moved to the random number generator**: 58% of the time with 1 target. Generating several characters per RNG call or a SIMD generator would be the next step.

**Compiler flags** (single core, fused): `-O2` 8.7 × 10⁸, `-O3` 9.4 × 10⁸, `-O3 -march=znver4` 7.6 × 10⁸. AVX-512 is 20% *slower*: it cannot help a serial dependency chain, and GCC 12 has no Zen 5 target. We kept plain `-O3`. (A first guess, pointer aliasing between counters and generator state, was tested and made no difference.)

# 8. Technology exploration

![Throughput per platform, 1 target, characters/s (log scale).](../results/figures/throughput_platforms.png){width=88%}

**CUDA.** Counts are bit-identical to the CPU. One RTX PRO 6000 Blackwell reaches 1.15 × 10¹² characters/s and an RTX 6000 Ada 8.6 × 10¹¹: about **38× and 29× our best 32-core CPU result**. Block size (64–1024) changes throughput by under 3% (512 best); chunk size is flat except 4M chunks on Ada, too few to fill the GPU. The GPU kernel slows with many targets (16 targets: 2.8 × 10¹¹) because it lacks the CPU's bitmap filter. In one 6-minute run (3.5 × 10¹⁴ characters) the Blackwell GPU found "wherefore" 50 times (theory 45) and the 10-character "friar john" twice (theory 1.7).

**OpenACC.** The same loop with one directive reaches 0.61–0.64× of hand-written CUDA on both GPUs, with far less code. Built for multicore CPU it beat our first GCC OpenMP build on the same 4 cores (4.7 × 10⁹ vs 2.9 × 10⁹), which is what led us to optimization 2. We did not keep OpenACC: CUDA is faster on the GPU, and after optimization 2 the GCC build is the faster CPU path.

**Problems met.** UCX shared memory in Open MPI segfaulted on haskell with 8 or more ranks per node (failed jobs 31232/31233); we switched to the TCP transport (`slurm/common.sh`), which costs nothing here because almost no data is sent. `nvcc` was missing from PATH after loading the CUDA module, and the system CUDA 12.4 on haskell cannot compile for Blackwell; the GPU job now finds a suitable `nvcc` and compiles for the GPU it runs on.

| Technology | Tested | Used in final application | Main observation |
|:----------------|:----|:-----------------|:----------------------------------------------|
| Slurm | Yes | Yes | All compute jobs; dependency chain behind a smoke test; provenance per job |
| OpenMP | Yes | Yes | 31.8× on 32 cores (eff. 0.995); SMT only +14% |
| MPI | Yes | Yes | No cost for crossing nodes; `MPI_Iallreduce` cut stop-check cost by 93% |
| MPI + OpenMP | Yes | Yes | All splits within 0.4% for counting; used for first-match |
| CUDA | Yes | Yes (GPU path) | 38× the 32-core CPU; transfers negligible |
| OpenACC | Yes | No | 0.61–0.64× CUDA; multicore build exposed a slow CPU path |
| PAPI / Nsight Compute | Tried | No | Blocked by counter permissions on the cluster |
| Nsight Systems | Yes | No (analysis) | Kernel is 100% of GPU time; 90 ms context start |
| `-march=znver4` (AVX-512) | Yes | No | 20% slower than plain `-O3` |

# 9. Conclusions

**What worked.** Seeding each chunk independently made the problem embarrassingly parallel *and* bit-reproducible, so every parallel version was checked exactly against serial and every measurement against theory. OpenMP and MPI reached efficiency 0.995 on 32 cores, and two nodes cost nothing. The fused kernel gave 1.3× for one target and 8× for 16, and a GPU gave another 38×. Overlapping the stop check removed 93% of its communication cost.

**What did not.** SMT and AVX-512 did not help this integer dependency chain. OpenACC was convenient but slower than CUDA. Hardware counters were blocked, so the bottleneck analysis relies on timing models; these are consistent with each other, but could not be confirmed with cache or IPC counters.

**Next steps.** A faster or SIMD random generator (now the bottleneck); the bitmap filter in the CUDA kernel; an MPI + CUDA version with one rank per GPU, which is the basis of the scale-up plan below.

\newpage

# EuroHPC scale-up plan

**Why a larger system helps.** A target of L characters first appears after about 27ᴸ characters, so one more character needs 27× the hardware or 27× the time. Our scaling is near perfect (efficiency 0.995 on 32 cores, no cost for crossing nodes), so extra hardware turns directly into longer targets. On SciTech (32 cores or 1 GPU per user) we reached 9 letters on CPUs and 10 characters on one GPU. A larger system would also let us test what we could not here: scaling beyond 2 nodes, and the stop signal with hundreds of ranks.

**Target system.** A GPU-accelerated EuroHPC system with NVIDIA GPUs, e.g. the Leonardo Booster partition (4× NVIDIA A100 per node) or MareNostrum 5 ACC. GPU because one GPU did the work of about 30 of our 32-core allocations; NVIDIA because our GPU code is CUDA (LUMI-G's AMD GPUs would need a HIP port first). Access route: a EuroHPC Benchmark or Development call.

**Requirements.**

- **GPUs / CPUs:** 4 GPUs per node, up to 256 nodes (1,024 GPUs); one CPU core per GPU to drive it.
- **Memory:** very small. No text is stored; each GPU thread keeps a 256-bit generator state, a 64-bit window and its counters. Under 1 GB per GPU.
- **Storage / I/O:** CSV results and logs only, under 1 GB in total.
- **Software:** GCC ≥ 12, CUDA ≥ 12, MPI launched through Slurm, Python 3.11 + matplotlib; optionally NVHPC and Nsight.

**Resource estimate.** We have no A100 measurement, so we assume 4 × 10¹¹ characters/s per A100 (half our Ada result from the 6-minute runs) = 1.6 × 10¹² per node. This is the main uncertainty and the first thing experiment A measures. At that rate one expected hit of a 12-character target costs 26 node-hours, a 13-character target 704 node-hours.

| # | Experiment | Size | Runs | Node-hours |
|:-|:----------------------------------------|:----------------------|---:|----:|
| A | Port to MPI + CUDA, exact checks vs CPU | 4 nodes × 0.5 h | 10 | 20 |
| B | Strong scaling, 2 × 10¹⁶ characters, 1 → 256 nodes | 3.5 node-h per run | 27 | 95 |
| C | Weak scaling, 10 min per run, 1 → 256 nodes | 511 nodes × 1/6 h | 27 | 256 |
| D | Time to solution, 12 characters, 30 seeds, 64 nodes | ~26 node-h per run | 30 | 780 |
| E | Time to solution, 13 characters, 5 seeds, 256 nodes | ~704 node-h per run | 5 | 3,515 |
| F | Stop-check interval and sync vs async, 64 nodes | 64 nodes × 0.25 h | 20 | 320 |
| | **Total** | | **119** | **4,986** |

Waiting times are close to exponential (measured sd/mean 0.6–1.1), so single runs in D and E can take three times the expected value. With 20% contingency for that and for failed jobs: **4,986 × 1.2 ≈ 6,000 node-hours (24,000 GPU-hours)**. Single runs last from ~1 minute to ~8 hours, within a normal 24-hour limit.

**Expected scaling challenges.**

- The GPU version is single-GPU today. It needs an MPI layer with one rank per GPU; the chunk decomposition already allows this with bit-identical counts.
- Stop signal at scale: on 32 cores a blocking check every chunk cost 25% of the run, and wasted work grew from 0.1% (1 core) to 2.9% (32). With 1,024 ranks K must be retuned (experiment F).
- Variance: time to solution is random, so speedups need many seeds and medians, which is why D and E dominate the request.
- Long runs must be restartable; a checkpoint is just the next chunk index and the counters. Positions are 64-bit, enough for 13 characters but not 14.

**Support needed.** Help with the MPI + CUDA launch and GPU binding on the target system; access to CPU and GPU hardware counters (blocked on SciTech); advice on queue policy for many short jobs (B, C, F) versus a few long ones (E).
