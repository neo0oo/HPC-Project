# Infinite Monkeys on SciTech

Many simulated "monkeys" type uniformly random characters (a–z and space, 27 symbols). We count how often short Romeo and Juliet targets appear, measure how long the first occurrence takes, and compare everything with exact theory. The work is spread over cores and nodes with OpenMP and MPI through Slurm, and we measure speedup, efficiency, bottlenecks and optimizations. The same kernel is also ported to CUDA and OpenACC as the additional-technology experiment.

Every extra character in a target is 27× rarer, so every 27× speedup buys one more letter of Shakespeare.

The full plan is in [docs/PLAN.md](docs/PLAN.md), and the commands for every result are in [REPRODUCE.md](REPRODUCE.md).

**Report:** the final technical report and EuroHPC scale-up plan are in [docs/REPORT.md](docs/REPORT.md) (PDF: [docs/Group02_Part2_Final.pdf](docs/Group02_Part2_Final.pdf)).

**Results:** every measured number, with job IDs and explanations, is in [docs/FINDINGS.md](docs/FINDINGS.md). All tables are in [results/summary.txt](results/summary.txt), figures in [results/figures/](results/figures/), raw CSVs in `results/raw/` and job logs in `results/logs/`.

## Quick start

```bash
make                 # builds bin/serial
make test            # theory z-test + exact reproducibility checks
bin/serial -n 1e9 -t romeo,juliet -H
python3 analysis/theory.py --rate 3e8 --cores 64 wherefore
```

Programs: `serial`, `omp`, `mpi`, `hybrid` (MPI+OpenMP), `first_match`, `prof`, plus `make cuda` and `make acc`.

Options (shared by every version): `-n` characters (`1e9`, `2^30`), `-t` comma-separated targets (`_` = space), `-s` seed, `-c` chunk size (default `2^24`), `-k chunked|fused|v0` (baseline, optimized, original single stream), `-H` CSV header.

## How the work is decomposed

The n characters are split into fixed chunks. Chunk i is typed by its own generator, seeded only from (seed, i). Counts are therefore bit-identical for any number of threads, ranks or nodes, and every parallel version is checked against the serial one exactly (`analysis/check_repro.py --compare`). Windows that cross a chunk boundary are not counted, and the theory accounts for that (`expected_count_chunked`).

## Layout

```
src/        monkey.h (baseline kernel + theory), fused.h (optimized kernel), kernels.h,
            rng.h (xoshiro256**), cli.h (options/CSV), serial.c, omp.c, mpi.c (mpi + hybrid),
            first_match.c (time-to-solution), prof.c (profiling), acc.c (OpenACC), mpi_stub/
cuda/       monkey.cu (CUDA version)
env/        modules.sh (toolchain), requirements.txt (Python packages for plots),
            cluster/ (probe output per node type)
slurm/      one .sbatch per experiment, common.sh, run_all.sh
data/       targets/*.txt
results/    raw/<experiment>/<job-id>.csv, logs/ (job output + provenance .env)
analysis/   theory.py, check_theory.py, check_repro.py, check_first.py,
            scaling.py (one scaling table/plot), summarize.py (all tables),
            figures.py (report figures)
docs/       REPORT.md + Group02_Part2_Final.pdf (final report), PLAN.md,
            FINDINGS.md (all measured results), EUROHPC_PLAN.md (scale-up plan)
```
