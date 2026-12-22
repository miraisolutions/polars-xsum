# Benchmarks

This document reports the performance of the Rust core (`xsum-core`, criterion benchmarks) and of
the Polars plugin (`polars_xsum.xsum`, Python-level timings).

## Summary

* **Single core:** the large superaccumulator sums **~2.3 G values/s** (0.44 ns/value). That
  is ~20% faster than naive sequential `f64` summation (`iter().sum()`, latency-bound at ~1.9 G/s)
  and ~2× faster than Neumaier compensated summation, which is still inexact.
* **All cores:** long inputs reach **~15 G values/s** (~120 GB/s) while the data is in cache. Beyond
  that, memory bandwidth is the limit: ~12 G values/s at 10^7 values, which still partly fit in the
  L3 cache, and ~8.5 G values/s (68 GB/s) at 10^8. There, the sum is as fast as rayon's parallel
  naive sum.
* **Through Polars, streaming engine** (the default of lazy queries since Polars 2.0): Polars'
  built-in sums run natively on this engine, while most `xsum` queries fall back to the in-memory
  engine for a part of the work.
  * A whole column of 10^7 values or more takes ~5× the time of Polars' own inexact `sum`
    (13–15 GB/s), mostly for copying the column into one buffer.
  * With random keys, `group_by` takes 2–18× and `over` 3–5× the time of `sum`. Polars' gather of
    the groups dominates (~40–60 ms per 10^7 values, see below). With sorted keys, `xsum` is
    within ~4× of `sum` in `group_by` and 1.3× in `over`, and it is faster than `sum` in
    `group_by` with 10^6 groups.
  * `rolling_xsum` mostly takes 10–20× the time of `rolling_sum`, and `rolling_xsum_by` the same
    time as `rolling_sum_by`.
* **Through Polars, in-memory engine** (eager queries and `collect(engine="in-memory")`): for
  contiguous `Float64` columns of 10^7 values or more, `xsum` costs the same as `sum` (~80 GB/s at
  10^7 values, ~65 GB/s at 10^8). For `Float32`, it takes ~2× the time of `sum` at 10^7 values,
  which still fit in the cache, and ~1.1× at 5 · 10^7.
* **The exact summation itself costs essentially nothing at scale.** What costs time through
  Polars is getting the values to the plugin: copying a column, gathering groups and, for short
  columns, the fixed overhead per query. Rolling sums are the exception: there, about half of the
  time is the exact arithmetic, and most of the rest is assembling the output on a single thread.

## Setup

| | |
|---|---|
| CPU | AMD Ryzen 9 7900X, 12 cores / 24 threads, AVX2 + AVX-512 (L2 1 MiB/core, L3 2 × 32 MiB) |
| Memory | 32 GB |
| OS | Linux 7.3.9 (Manjaro); Rust core numbers: Linux 7.2.3 |
| Rust | 1.99.1 stable, `--release` with `lto = "fat"`, `codegen-units = 1`, default target (x86-64-v1); plugin for the Python timings: 1.100.1 |
| Python | 3.13.18, polars 2.2.0, numpy 2.5.4 |

Numbers are criterion's point estimates or, for Python, the median of 7 runs after a warm-up.
Run-to-run variation is typically below ±5%. Timings through Polars below 10^6 values are dominated
by fixed per-query overheads and thread wake-up, so they vary more.

### Reproduce

```bash
cargo bench -p xsum-core                         # all groups, ~10 min
cargo bench -p xsum-core -- algorithms           # a single group
XSUM_BENCH_HUGE=1 cargo bench -p xsum-core       # include 10^8 values
uv run python benchmarks/bench_polars.py         # Polars-level tables, streaming engine
uv run python benchmarks/bench_polars.py --engine in-memory   # the same, in-memory engine
```

## Rust core (`cargo bench -p xsum-core`)

Input: uniform `[0, 1)` unless noted. Throughput in values per second (higher is better).
`naive` = `iter().sum()`, `neumaier` = compensated summation (both inexact),
`small` / `large_lanesL` = the accumulators used directly, `sum_f64` = automatic choice,
`par_sum_f64` = multi-threaded (24 threads), `par_naive` = `par_iter().sum()` (inexact).
**Bold**: the fastest exact method of each row. At 10^4 values, `par_sum_f64` runs the same serial
code as `sum_f64` (it parallelises from 32Ki values on).

| n | naive | neumaier | small | large ×1 | large ×2 | large ×4 | large ×8 | `sum_f64` | `par_sum_f64` | par_naive |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10^2 | 3.88 G | 1.17 G | **554 M** | 235 M | 153 M | 87 M | 47 M | 480 M | 472 M | 6.3 M |
| 10^3 | 1.90 G | 1.17 G | 746 M | **1.01 G** | 861 M | 609 M | 385 M | 691 M | 682 M | 37 M |
| 10^4 | 1.84 G | 1.17 G | 774 M | 1.53 G | 1.77 G | 1.85 G | 1.51 G | **2.22 G** | 2.24 G | 264 M |
| 10^5 | 1.88 G | 1.14 G | 770 M | 1.55 G | 1.98 G | 2.18 G | 1.99 G | 2.27 G | **5.30 G** | 1.79 G |
| 10^6 | 1.87 G | 1.17 G | 774 M | 1.60 G | 2.05 G | 2.26 G | 2.16 G | 2.27 G | **15.1 G** | 10.2 G |
| 10^7 | 1.87 G | 1.16 G | 774 M | 1.59 G | 2.04 G | 2.24 G | 2.13 G | 2.24 G | **12.0 G** | 11.6 G |

Observations:

* **Small vs large accumulator.** The small accumulator has a tiny state (0.5 KiB) and wins for
  short inputs. The large one holds ~40 KiB of zero-initialized state per lane (~160 KiB with the
  default 4 lanes). With one lane, that is already amortized at 10^3 values, with four lanes only
  between 10^3 and 10^4 values. `sum_f64` switches at 1,536 values. It takes its large
  accumulators from a per-thread cache, which makes it faster than a freshly allocated `large ×4`
  at 10^4 values (2.22 G vs 1.85 G).
* **Hot path.** Adding a value to the large accumulator takes about 8 instructions: a
  decrement-and-branch on the chunk's remaining capacity and a read-modify-write of the chunk. The
  loop is bound by op throughput and memory operations, not by latency. An earlier design, which
  counted up and tested the range of the count, took ~14 instructions per value (1.82 G
  values/s). A count-free variant that accumulates significands and flushes all chunks every `2048 · LANES`
  values was at most ~10% faster on typical data. It was 3–4× slower on data with many zeros or
  with spread-out exponents, so it was not adopted.
* **Lanes.** With one lane, consecutive values with the same exponent update the same memory word,
  forming a load→add→store dependency chain through the store buffer. Four lanes (separate chunks
  in the same cache line, used round-robin) break the chain: 1.60 G → 2.26 G values/s. Eight lanes
  are slower again (larger state, more chunks to flush). **4 lanes is the default.**
* **Parallel scaling** is limited by memory bandwidth for large n, not by the algorithm. While the
  data is in cache (10^6 values), the exact `par_sum_f64` is 1.5× faster than the inexact parallel
  naive sum, which is latency-bound per core. At 10^7 values (80 MB, slightly more than the L3
  cache) both reach ~12 G values/s. At 10^8 values, where the cache hardly helps, both run at the
  bandwidth of the main memory: 8.5 G values/s = 68 GB/s (with `XSUM_BENCH_HUGE=1`, on Linux 7.3.9
  and Rust 1.100.1).

### Input distribution (n = 10^6)

| distribution | naive | small | large ×4 | `sum_f64` | `par_sum_f64` |
|---|---:|---:|---:|---:|---:|
| uniform `[0, 1)` | 1.88 G | 776 M | 2.25 G | 2.30 G | 15.2 G |
| normal, σ = 1000 | 1.87 G | 763 M | 2.44 G | 2.46 G | 15.3 G |
| cancelling `x, −x` pairs | 1.87 G | 733 M | 2.40 G | 2.43 G | 14.9 G |
| random bit patterns ("wide") | 1.86 G | 765 M | 1.54 G | 1.54 G | 3.87 G |

Throughput does not depend on the values (signs, cancellation, magnitudes) as long as they span a
realistic range of exponents. The adversarial "wide" input draws exponents uniformly from the whole
`2^±1023` range. That spreads 10^6 values over all sign/exponent chunks × 4 lanes, i.e. over the
whole ~160 KiB of state, which does not fit in the L1 cache (32 KiB): about half of the L1 loads
miss, against ~5% for normal data. The slow path that initializes a chunk hardly matters on a single
thread (0.4% of the additions). In parallel, however, every task has to initialize its own chunks
(about a third of the additions at 10^6 values) and flush up to ~16K chunks at the end, which limits
scaling. Two measures recovered most of that cost:

* lanes are combined into a single 128-bit transfer per chunk index;
* each rayon task processes a run of consecutive blocks (≈ 4 tasks per thread), so fewer
  accumulators are needed. This took 10^7 wide values from 3.7 ms to 1.2 ms.

### `f32` input (normal data)

| n | naive `f32` | `sum_f32` | `par_sum_f32` |
|---:|---:|---:|---:|
| 10^3 | 1.97 G | 584 M | 581 M |
| 10^6 | 1.88 G | 1.69 G | 10.7 G |

`f32` values are widened exactly to `f64` on the fly (one conversion instruction per value), and the
result is rounded to `f32` via round-to-odd. This runs at ~70–75% of the `f64` throughput, both
single-threaded and in parallel.

### Thread scaling (n = 10^7, normal data)

| threads | 1 | 2 | 4 | 8 | 12 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| values/s | 2.21 G | 4.33 G | 8.49 G | 12.2 G | 12.8 G | 11.4 G | 12.0 G |
| speed-up | 1.0× | 2.0× | 3.8× | 5.5× | 5.8× | 5.2× | 5.4× |

Scaling is near-linear up to 4 threads. It saturates at ~12 G values/s ≈ 100 GB/s. That is
mostly served from the 64 MiB L3 (the 80 MB input partly fits), and beyond that from DRAM. As the
bandwidth is already exhausted, SMT threads bring no further gain here. They do while the data is in
cache: for 4 · 10^6 values (32 MB, `xsum` on the in-memory engine), 24 threads reach 14.3 G values/s
and 12 threads 12.0 G.

### Block size of the parallel sum (n = 10^7, normal data)

| block | 4Ki | 16Ki | 32Ki | 64Ki | 256Ki | 1Mi |
|---|---:|---:|---:|---:|---:|---:|
| values/s | 11.7 G | 11.7 G | 11.8 G | 12.0 G | 11.8 G | 10.6 G |

Blocks between 4Ki and 256Ki values perform the same. For blocks up to 64Ki, that is expected: each
task takes a run of consecutive blocks, so there are at most ~4 tasks per thread whatever the block
size. Only blocks too coarse for 24 threads (1Mi gives just 10 blocks) lose throughput. The library
uses `len / (4 · threads)` clamped to `[4Ki, 16Ki]`. Inputs below 32Ki values are summed serially
(parallelism did not pay off below that in a separate sweep).

### SIMD and `target-cpu=native`

Both hot loops are scatter-add operations: every value updates a chunk selected by its own
exponent, with frequent conflicts between neighbouring values. Neither LLVM's auto-vectoriser
nor AVX-512 can usefully vectorise that without conflict-detection intrinsics, and those would
require `unsafe`. Compiling with `RUSTFLAGS="-C target-cpu=native"` (AVX-512 enabled):

| benchmark | default target | `target-cpu=native` |
|---|---:|---:|
| large ×4, 10^6 | 2.26 G | 2.29 G |
| small, 10^6 | 774 M | 552 M |
| small, 10^3 | 746 M | 509 M |

AVX-512 brings no benefit, and the small accumulator even gets slower: LLVM's AVX-512 code for the
digit split costs more than it saves. Runtime CPU-feature dispatch (e.g. via `multiversion`) was
therefore not adopted. The data-parallel resources of modern CPUs are exploited instead through:

* **instruction-level parallelism**: independent lanes in the large accumulator;
* **multiple cores**: rayon with exact merging;
* **cache efficiency**: only the chunks for occurring exponents are touched, and accumulators are
  reused per thread.

The helper loops around the core, such as `f32 → f64` widening and the masked iteration over
validity bitmaps, are written so the compiler can vectorise them. Nevertheless, scattering into the
accumulator dominates.

## Polars plugin (`uv run python benchmarks/bench_polars.py`)

All queries are lazy. **Unless noted otherwise, the timings are from the streaming engine**, the
default of lazy queries since Polars 2.0. Eager queries use the in-memory engine, which is compared
at the end. Statements about how the streaming engine runs a query are based on its physical plan
(`lf.show_graph(engine="streaming", plan_stage="physical")`).

### Accuracy

Input: 5 · 10^5 values drawn from a normal distribution with σ = 10¹², together with their
negatives, plus 10,000 values with σ = 1, shuffled (1.01 · 10^6 values). The exact sum
is computed with `fractions.Fraction`.

| method | result | relative error |
|---|---:|---:|
| `pl.col("x").sum()` | `-119.34375` | 4.0e-03 |
| `np.sum` (pairwise) | `-120.125` | 2.6e-03 |
| `math.fsum` | `-119.8196730748211` | 0 |
| `xsum("x")` | `-119.8196730748211` | 0 |

`math.fsum` is also correctly rounded, but it is 1.6× (10^4 values) to 46× (10^7 values) slower
than `xsum` (see below). Only for ~10^3 values is it faster than a Polars query. It also raises
`OverflowError` on intermediate overflow, which `xsum` handles exactly.

### Whole-column sum, Float64 (normal data)

| n | `pl.sum` | `xsum` | `np.sum` | `math.fsum` | `xsum` ns/value | `xsum` GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 10^3 | 165 µs | 168 µs | 1.2 µs | 27.8 µs | 168 | 0.0477 |
| 10^4 | 118 µs | 161 µs | 2.1 µs | 263 µs | 16.1 | 0.498 |
| 10^5 | 122 µs | 324 µs | 12.1 µs | 2.88 ms | 3.24 | 2.47 |
| 10^6 | 245 µs | 698 µs | 104 µs | 27.0 ms | 0.70 | 11.5 |
| 10^7 | 1.13 ms | 6.01 ms | 1.40 ms | 275 ms | 0.60 | 13.3 |
| 10^8 | 11.9 ms | 53.1 ms | 14.6 ms | – | 0.53 | 15.1 |

* For small columns, the time is dominated by the fixed overhead of a streaming query (~120 µs for
  `pl.sum`). `xsum` adds ~35–45 µs, of which ~20 µs are for the `implode` that lets it sum many
  groups of a `group_by` in one call. On the in-memory engine, `pl.sum` takes ~8 µs and `xsum`
  ~12–18 µs more.
* `np.sum` and `math.fsum` are called directly on a NumPy array, without a query engine. For small
  columns, the comparison with them therefore mostly shows the overhead of a Polars query, which
  affects `pl.sum` as well. For large columns, `np.sum` (inexact) is 4–7× faster than `xsum` on the
  streaming engine, because it reads the array in place while `xsum` waits for a copy (see the next
  point).
* From 10^6 values on, `xsum` takes 3–5× the time of `pl.sum`. The streaming engine computes `sum`
  natively, in parallel on small batches of the column. It has no native ordered `implode`, so
  Polars collects the batches and runs the `implode` on the in-memory engine. This copies the column
  into one buffer on a single thread: ~4 of the 6 ms at 10^7 values.

### Float32, nulls

| case | `pl.sum` | `xsum` |
|---|---:|---:|
| Float32, 10^4 | 130 µs | 192 µs |
| Float32, 10^6 | 159 µs | 566 µs |
| Float32, 10^7 | 501 µs | 3.54 ms |
| Float64 with 10% nulls, 10^7 | 1.12 ms | 6.25 ms |
| Float64 in 100 chunks, 10^7 | 1.15 ms | 6.35 ms |

`Float32` columns have half the bytes per value, which makes both Polars' SIMD sum and the copy for
`xsum` about twice as fast. Nulls are handled 64 values at a time from the validity bitmap and cost
almost nothing.

Chunks (e.g. after `concat` or from a multi-row-group Parquet file) make no difference on the
streaming engine, which copies the column into one buffer anyway. The in-memory engine copies only
columns in several chunks: 100 chunks take 6.1 ms instead of 0.93 ms. There, `rechunk()` the column
once if it is summed repeatedly. The copy temporarily needs as much memory as the column.

### `group_by(...).agg(...)` and `over(...)`, n = 10^7

| groups | keys | `pl.sum` | `sort().sum()` | `xsum` | ratio | `sum().over` | `xsum().over` | ratio |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | random | 4.26 ms | 115 ms | 76.0 ms | 17.8× | 14.8 ms | 76.3 ms | 5.1× |
| 10 | sorted | 3.26 ms | 91.2 ms | 11.4 ms | 3.5× | 15.2 ms | 19.9 ms | 1.3× |
| 1,000 | random | 5.07 ms | 47.2 ms | 66.2 ms | 13.1× | 16.1 ms | 73.5 ms | 4.6× |
| 1,000 | sorted | 2.80 ms | 16.1 ms | 6.35 ms | 2.3× | 15.4 ms | 20.3 ms | 1.3× |
| 100,000 | random | 33.5 ms | 53.3 ms | 78.5 ms | 2.3× | 27.7 ms | 89.5 ms | 3.2× |
| 100,000 | sorted | 5.87 ms | 13.9 ms | 8.78 ms | 1.5× | 24.6 ms | 21.4 ms | 0.9× |
| 1,000,000 | random | 36.7 ms | 110 ms | 131 ms | 3.6× | 34.6 ms | 163 ms | 4.7× |
| 1,000,000 | sorted | 54.2 ms | 55.9 ms | 16.7 ms | 0.3× | 31.3 ms | 30.1 ms | 1.0× |

`xsum` is an elementwise list sum of the imploded column, so Polars hands it one list per group and
one plugin call sums many groups. An earlier design, which called the plugin once per group, took
142 ms at 10^5 groups and ~810 ms at 10^6 groups (random keys), and ~720 ms at 10^6 groups with
sorted keys (Polars 2.1.0, in-memory engine).

The remaining overhead is **not** the summation, which takes less than 10 ms with random keys:

* **Random keys.** The streaming engine computes the built-in `sum` natively, without collecting the
  values of a group. For `xsum`, it falls back to the in-memory engine, in `group_by` and in `over`.
  There, Polars first determines the groups (in parallel) and then gathers the values of every group
  into a list, in a single thread. The gather takes ~40–60 ms per 10^7 values. With 1,000 groups, it
  takes about the same time with 1 and with 24 Polars threads.
* **Sorted keys** (if Polars knows that they are sorted, e.g. after `sort`). The groups are
  contiguous, so the gather is cheap. In `group_by`, the streaming engine also runs `xsum` natively,
  on batches of groups in parallel. `over` still falls back to the in-memory engine.

An unordered `implode` would avoid the fallback for random keys, but it is
[blocked by a Polars issue](https://github.com/miraisolutions/polars-xsum/issues/23).

**Overlapping windows** (`rolling`, `group_by_dynamic`) are gathered window by window, so time and
memory grow with the window length, on both engines. On 10^6 rows, a 1,000-row window takes 0.5–1.6 s
and needs 11–14 GB. `rolling_xsum` and `rolling_xsum_by` avoid this (see below).

### Rolling sums

| n | window | `rolling_sum` | `rolling_xsum` | ratio | `xsum` in `rolling(...)` |
|---:|---:|---:|---:|---:|---:|
| 10^6 | 10 | 1.08 ms | 11.1 ms | 10.2× | 17.5 ms |
| 10^6 | 1,000 | 1.08 ms | 11.0 ms | 10.2× | 620 ms |
| 10^6 | 100,000 | 4.46 ms | 16.2 ms | 3.6× | – |
| 10^7 | 10 | 4.99 ms | 99.3 ms | 19.9× | 153 ms |
| 10^7 | 1,000 | 5.24 ms | 95.6 ms | 18.2× | – |
| 10^7 | 100,000 | 11.4 ms | 114 ms | 10.0× | – |

The streaming engine computes `rolling_sum` natively and in parallel. The in-memory engine uses a
single thread for it and needs 45 ms for 10^7 rows. `rolling_xsum` takes about the same time on both
engines (~2.2× `rolling_sum` on the in-memory engine): the streaming engine collects the column and
calls the plugin once, which sums it in parallel. Of the ~100 ms for 10^7 rows, about half is the
exact arithmetic on all threads. The other half is spent on the calling thread, mostly on assembling
the output column from the results of the parallel blocks.

`rolling_xsum` slides one exact accumulator over the column: it adds the value entering the window
and subtracts the one leaving it. The cost per row is one addition, one subtraction and one
rounding, whatever the window size. Long columns are split into blocks of at least one window,
summed in parallel. Each block first sums the full window of its first row. That is why windows
approaching the column length cost more: there are fewer blocks, and each starts with a long
window. `xsum` in `rolling(...)` was measured only where the gathered windows fit in memory
(n × window ≤ 10^9).

### Rolling sums over a `Datetime` key

One row per minute on average, with ties.

| n | keys | window | `rolling_sum_by` | `rolling_xsum_by` | ratio |
|---:|---|---:|---:|---:|---:|
| 10^6 | sorted | 1h | 16.0 ms | 18.2 ms | 1.1× |
| 10^6 | sorted | 7d | 17.2 ms | 19.0 ms | 1.1× |
| 10^6 | unsorted | 1h | 28.3 ms | 29.6 ms | 1.0× |
| 10^6 | unsorted | 7d | 28.4 ms | 29.7 ms | 1.0× |
| 10^7 | sorted | 1h | 159 ms | 176 ms | 1.1× |
| 10^7 | sorted | 7d | 172 ms | 170 ms | 1.0× |
| 10^7 | unsorted | 1h | 393 ms | 371 ms | 0.9× |
| 10^7 | unsorted | 7d | 403 ms | 383 ms | 0.9× |

`rolling_xsum_by` is about as fast as Polars' inexact `rolling_sum_by`, on both engines. The
streaming engine has no native version of either: it collects the columns and calls the function
once.

Polars computes the lower end of each window (`dt.offset_by`, so calendar durations and time zones
are handled by Polars itself). The plugin sorts the rows by key if needed (in parallel), finds each
window by binary search, and slides the same exact accumulator over the sorted rows. As with
`rolling_xsum`, windows approaching the column length cost more, because the parallel blocks are at
least one window long.

In `over(...)`, Polars calls the plugin once per group, and small groups are summed on the calling
thread. With many small groups, the per-call overhead of the plugin interface dominates. For 10^5
groups of 4 rows in random order, with an integer key and a window of `"2i"`:

| engine | `rolling_sum_by(...).over(...)` | `rolling_xsum_by(...).over(...)` | ratio |
|---|---:|---:|---:|
| streaming | 11.2 ms | 31.5 ms | 2.8× |
| in-memory | 89.3 ms | 322 ms | 3.6× |

The ratio depends on the setup: in other setups, e.g. with a `Datetime` key or rows already in group
order, it was 2.0–5.1×.

### In-memory engine

The main cases with 10^7 values. The times are from the in-memory engine, and the last column repeats
the ratio on the streaming engine from the tables above. The choice of the engine matters in all of
them except for a column in many chunks, which both engines copy.

| case | built-in | `xsum` | ratio | ratio on streaming |
|---|---:|---:|---:|---:|
| whole column | 1.02 ms | 0.93 ms | 0.9× | 5.3× |
| whole column, 100 chunks | 0.98 ms | 6.09 ms | 6.2× | 5.5× |
| `group_by`, 1,000 random groups | 24.3 ms | 57.7 ms | 2.4× | 13.1× |
| `group_by`, 1,000 sorted groups | 15.4 ms | 19.9 ms | 1.3× | 2.3× |
| `over`, 1,000 random groups | 33.2 ms | 67.0 ms | 2.0× | 4.6× |
| `rolling_sum` / `rolling_xsum`, window 1,000 | 45.5 ms | 103 ms | 2.3× | 18.2× |

`rolling_xsum_by` performs the same on both engines. `bench_polars.py --engine in-memory` prints the
full tables.
