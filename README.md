# pRUStAM

<nav aria-label="Project navigation">
  <a href="https://jimianelli.github.io/fisheries-rust/" style="display:inline-block;padding:.45rem .85rem;border-radius:.4rem .4rem 0 0;background:#153c50;color:white;font-weight:600;">← Fisheries Rust</a>
</nav>

pRUStAM is a Rust implementation of the historical Eastern Bering Sea walleye
pollock Model 26.0. The project evaluates and fits the historical model, checks
objective values and gradients against pinned Rceattle/TMB runs, and compares
fitting and Laplace integration for the pollock assessment.

## Walkthrough

Download [model26-walkthrough.html](model26-walkthrough.html) and open it in a
browser. The equations, figures, and comparison tables are embedded. Open it
from the root of a checkout to follow links to the model source. Supplementary
links under `results/` require the original local benchmark outputs.

The [Quarto source](model26-walkthrough.qmd) explains the equations, shows the
corresponding Rust code, and lists commands for repeating the comparisons.

The [simulated spatial random-effects benchmarks](https://jimianelli.github.io/sdmRust/simulated-spde.html)
are documented with sdmRust.

## Build and check

The crate currently expects the `laplace-prototype` checkout alongside this
directory. From the repository root, with that checkout in place:

```sh
cargo test --locked --offline
cargo build --release --locked --offline
```

To check the historical model, generate the local snapshots with the pinned
Rceattle assessment fit. Set `EBS_MODEL26_ROOT` to the assessment checkout as
described in the walkthrough, then run:

```sh
Rscript --vanilla export_model26.R
target/release/ebs_pollock_rust verify local-fixtures/base.tsv
```

The raw snapshots, run outputs, and build products are kept locally. To render
the Quarto source, restore the archived result tables under `results/`, make
the report's R packages available, and run
`quarto render model26-walkthrough.qmd`.

The Rust crate declares GPL-3.0-or-later in its Cargo manifest.
