# TODO: report to Polars

Two reports for [pola-rs/polars](https://github.com/pola-rs/polars/issues), ready to paste. Delete
this file once both are filed and the follow-up below is tracked elsewhere.

- [ ] Bug report: streaming `over` copies unordered lists to every row
- [ ] Feature request: aggregation plugins (**#18349 is already open for this**, so prefer a comment
      there to a new issue)

Timings and memory below are from an Intel i7-1360P laptop (16 threads, 32 GB, Linux).

---

## 1. Bug report

**Title:** Streaming `over` uses quadratic memory with `implode(maintain_order=False)`

### Reproducible example

```python
import resource
import sys

import polars as pl

n, groups = 40_000, 10
lf = pl.LazyFrame({"x": pl.repeat(1.0, n, eager=True)}).with_columns(g=pl.int_range(n) % groups)
total = pl.col("x").implode(maintain_order=sys.argv[1] == "ordered").list.sum()

before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
lf.select(total.over("g")).collect(engine="streaming")
after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(pl.__version__, sys.argv[1], (after - before) // 1024, "MiB")  # KiB on Linux
```

### Issue description

Increase of the peak memory for a column of 40,000 `Float64` values (0.3 MB):

| Polars | `ordered` | `unordered` |
|---|---:|---:|
| 1.39.3 | 14 MiB | 13 MiB |
| 1.40.0 | 13 MiB | 3,005 MiB |
| 1.44.2 | 11 MiB | 3,093 MiB |
| 2.2.0 | 15 MiB | 1,242 MiB |

The streaming engine computes the list of each group in a `group-by` node, joins it back onto the
input rows, and evaluates the elementwise rest of the expression (`list.sum()`) *after* the join. The
list of a group is therefore copied to each of its rows, which takes rows × group size memory. With
145,000 rows in 9 groups, a similar query reached 17 GB.

`maintain_order=True` is not affected, because it falls back to the in-memory engine. The behaviour
starts with 1.40.0, the first release with #27303 (*Lower basic over() to streaming primitives*). On
`main` (7be740741), `lower_group_by.rs` still joins before the post-select, but I have not run it.

### Expected behavior

Memory proportional to the number of rows. When the output expressions only use aggregates, they could
be evaluated once per group, before the join.

### Installed versions

*Paste the output of `pl.show_versions()`.*

---

## 2. Feature request

**Where:** a comment on [#18349](https://github.com/pola-rs/polars/issues/18349) (*Support user defined
aggregation functions/window functions as plugins*). For a new issue, use the title "Aggregation
plugins: expose `GroupedReduction` over the plugin FFI" and link #18349. Related: #26376
(`AnonymousAgg` in the in-memory engine) and #29460 (stateful streaming operators as plugins).

### Description

Expression plugins cannot define an aggregation. A plugin can only see the values of a group once they
have all been collected, in one of two ways:

- `returns_scalar=True`: one FFI call per group, which is slow with many groups.
- `is_elementwise=True` on `expr.implode()`: one call for all groups, but Polars first materializes a
  list per group.

In both cases memory grows with the number of rows, although many aggregations need only a small state
per group. Polars already has the right abstraction, `GroupedReduction`, and `AnonymousAgg` accepts
custom ones from Rust in both engines. Plugins cannot use it, as it relies on Rust trait objects within
one binary.

**Example.** [polars-xsum](https://github.com/miraisolutions/polars-xsum) computes exact, correctly
rounded float sums. Its accumulators have a bounded size, can be merged exactly, and do not depend on
the order of the values, so they are a natural fit for a grouped reduction. Today it has to use the
`implode()` route. With the streaming engine of Polars 2.2.0, 10^7 `Float64` values and random keys:

| groups | `sum()` | plugin on `implode()` | plugin on `implode(maintain_order=False)` |
|---:|---:|---:|---:|
| 10 | 9 ms | 122 ms | 61 ms |
| 1,000 | 11 ms | 114 ms | 41 ms |
| 100,000 | 65 ms | 154 ms | 132 ms |
| 1,000,000 | 74 ms | 265 ms | 164 ms |

Other candidates are sketches (t-digest, HyperLogLog variants), robust statistics and
domain-specific aggregates.

### Proposal

A plugin exports a table of functions for a reduction, and Polars wraps it in an adapter that
implements `GroupedReduction`. The names are only illustrative:

```rust
#[repr(C)]
pub struct ReductionVTable {
    // The state of all groups of one reduction, owned by the plugin.
    new: extern "C" fn(kwargs: *const u8, len: usize) -> *mut c_void,
    resize: extern "C" fn(state: *mut c_void, num_groups: IdxSize) -> i32,
    // One call per batch, not per row or group.
    update: extern "C" fn(
        state: *mut c_void,
        inputs: *const SeriesExport,
        n_inputs: usize,
        subset: *const IdxSize,
        group_idxs: *const IdxSize,
        len: usize,
        seq_id: u64,
    ) -> i32,
    combine: extern "C" fn(
        state: *mut c_void,
        other: *const c_void,
        subset: *const IdxSize,
        group_idxs: *const IdxSize,
        len: usize,
    ) -> i32,
    finalize: extern "C" fn(state: *mut c_void, out: *mut SeriesExport) -> i32,
    drop: extern "C" fn(state: *mut c_void),
}
```

- **State.** An earlier comment in #18349 notes that going over FFI means serializing the intermediate
  state. That could be avoided within one process: Polars only holds an opaque pointer, and the plugin
  allocates, merges and frees the state. Serialization could be an optional function, for spilling or
  distributed execution.
- **Overhead.** `update` takes a whole batch with its group indices, so the number of FFI calls depends
  on the number of batches, not of groups.
- **Evictions.** The streaming group-by evicts groups from its hot table
  (`update_groups_while_evicting`, `take_evictions`). The table needs an equivalent, or the adapter
  could handle it with `combine`.
- **Compatibility.** This only adds a capability, so it could be a new FFI minor version, which
  engines accept since #30709.
- **pyo3-polars.** A trait with `new`, `update`, `combine` and `finalize` for a single group, plus a
  derive macro that generates the grouped version, would keep simple plugins simple.
- **Python.** For example `register_plugin_function(..., is_aggregation=True)`, or a separate
  `register_plugin_aggregation`.

Such an expression would then stream in `group_by`, `over` and `select`, like the built-in
aggregations. I am happy to test a prototype.

---

## Follow-up in polars-xsum

**Once the bug is fixed**, `xsum` can use `implode(maintain_order=False)`:

- Only from the first fixed Polars release on. Older ones need plain `implode()`: 1.40 and later
  because of the bug, and before 1.39 because the argument does not exist.
- The payload of a NaN result is then no longer that of the first NaN in a streaming `group_by`, but
  that of any NaN of the group, and can vary between runs. All other results are unchanged. Adapt the
  table in `README.md` and `test_nan_payload_per_group`.
- Replace `test_lists_keep_the_row_order`, which guards against the switch.
- The gain is limited to the streaming engine (random keys: see the table above). Sorted keys that
  Polars does not know to be sorted were slightly slower with few groups (1,000 groups: 42 → 54 ms)
  and about twice as fast with 100,000 or more. Keys flagged as sorted showed no clear difference.
- Peak memory of `group_by` changed by −29% to +29%, depending on the number and order of the groups.

**Once aggregation plugins exist**, replace the `implode` route altogether.
