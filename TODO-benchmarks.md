# TODO: update the benchmark timings

`BENCHMARKS.md` was measured with Polars 2.1.0; `uv.lock` now pins 2.2.0. Rerun the Python
benchmarks on the machine named in its *Setup* table (Ryzen 9 7900X), so that the numbers stay
comparable, then delete this file. The Rust core has not changed, so `cargo bench` is not needed.

## Run

On an otherwise idle machine:

```bash
uv sync --locked
uv run python benchmarks/bench_polars.py > bench.md
```

## Update

- [ ] *Setup* table: OS, Python, Polars and NumPy versions.
- [ ] The tables printed by the script: whole-column sums, `Float32`/nulls/chunks,
      `group_by`/`over`, rolling sums, rolling sums over a `Datetime` key.
- [ ] **New table:** `group_by(...).agg(...)` in the streaming engine (`bench_group_by_streaming`).
      Add it after the `group_by`/`over` table, whose timings use the in-memory engine.
- [ ] `rolling_xsum_by(...).over(...)` with 10^5 groups of 4 rows, which the script does not cover
      (see below). Polars 2.2 caches plugin symbol lookups (pola-rs/polars#31013), so the overhead
      per call may have dropped. Update "0.34 s against 0.13 s" in `BENCHMARKS.md` and
      "about 2.5×" in `README.md`.
- [ ] Numbers quoted in the text:
  - `BENCHMARKS.md`: *Summary*, "~9 µs", "~3 µs for the `implode`", "~60 ms per 10^7 values",
    "~5 ms per 10^7 values", "0.6–5 s" and "10.6 GB" for overlapping windows
  - `README.md`: "~1.7× the time of the inexact `rolling_sum`"

## `rolling_xsum_by` in `over`

A reconstruction: the script behind the published numbers is not in the repository. Run it with Polars
2.1.0 as well, to see whether it reproduces them.

```python
import statistics
import time

import numpy as np
import polars as pl

from polars_xsum import rolling_xsum_by

n = 400_000
x = np.random.default_rng(1).normal(size=n)
df = pl.DataFrame({"g": np.arange(n) // 4, "t": np.arange(n), "x": x})
df = df.with_columns(pl.col("t").cast(pl.Datetime("us")))
for name, expr in (
    ("rolling_sum_by", pl.col("x").rolling_sum_by("t", "2us")),
    ("rolling_xsum_by", rolling_xsum_by("x", "t", "2us")),
):
    times = []
    for _ in range(8):
        start = time.perf_counter()
        df.select(expr.over("g"))
        times.append(time.perf_counter() - start)
    print(f"{name}: {statistics.median(times[1:]):.3f} s")
```
