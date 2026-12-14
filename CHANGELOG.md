# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [0.3.0] - Unreleased

The data are NASA's C-MAPSS turbofan trajectories, which are simulated by NASA's C-MAPSS engine
model, not field data. The repository does not redistribute them.

### Added
- The replay with observations (`replay3`), the arms VO (true labels), VR (censoring-aware
  update) and VP (probe lives only), in `closed_loop_v3/`.
- The v0.3 pipeline in `benchmarks/run.py` with `--quick`, `--freeze`, `--full` and `--check`,
  and its own held-out gate (`closed_loop_v3/gate.py`), bound to this repository's ledger,
  pre-registration, anchors, code and data manifest.
- `benchmarks/anchors.json`, built by `scripts/make_anchors.py` from v0.2's tagged files: the
  numbers v0.3's V1, V2L and V3L rows must reproduce to within 1e-9, or every primary row is
  labelled inconclusive.
- A seeded order for the betting interval, from the registered `interval-order` seed.
- `scripts/reachability.py`: which labels each primary row can reach at the sizes assumed
  there (373 units; 309 for the stratum rows).
- `docs/reviews/`: the build report and the read-only pre-freeze review that the pre-registration
  cites, copied in so that a reader of this repository can open them.

### Results
- Frozen on 14 December 2026 (pre-registration `5e69e8d1b9b83611`), one full run the same day.
  All 70 anchors match v0.2's published numbers within 1e-9. C3-ORACLE: win, pooled and stratum.
  C3-CAUSE: win. C3-RTR: inconclusive, pooled and stratum. By the registered combining rule the
  thesis is not settled. The numbers are in `benchmarks/RESULTS.md`.
