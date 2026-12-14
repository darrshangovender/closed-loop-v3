# benchmarks

`run.py` is the single entry point. C-MAPSS is simulated by NASA's C-MAPSS engine model; it is not
field data. The data directory comes from `CLOSED_LOOP_V2_DATA` (v0.2's loader reads it), and the
heavy-run lock from `--lock` or `CLOSED_LOOP_V3_LOCK`. Every data run first checks commit charge and
stops at 88%.

| Mode | What it does | Writes |
|---|---|---|
| `--quick` | Re-splits the development units by a hash of subset and unit number (v0.2's rule) into fit, calibration and evaluation, then runs the whole pipeline on them. Reads no held-out file and no ledger, does not compare the anchors, and asserts that `replay3` with V2L and V3L equals v0.2's own `replay`. Labelled "QUICK RUN, NOT A RESULT". | `.cache/quick.json`, `.cache/quick.md` |
| `--freeze` | Records the hashes of `docs/PREREGISTRATION.md`, `benchmarks/anchors.json`, the code and the data manifest, plus the design constants and the library versions. Refuses if the ledger has any entry; if the pre-registration is missing, still contains `[T]`, `[R]`, `DRAFT` or `Placeholders:`, or lacks, verbatim, the registered-values table (the refusal prints the table to paste); if `anchors.json` does not verify; or if the design constants disagree with the ones stored in it. | one `freeze` line in `ledger.jsonl` |
| `--full` (default) | Refuses unless all four hashes still equal the freeze entry's (a changed code hash refuses too), the registered table is in the document and the anchors verify. Stops as "not run" (exit 4, no ledger line) if the README's result markers are broken, or on a missing data folder or another `OSError` before the first held-out read. Fits on dev units, calibrates on calib units, reads the evaluation units (not NASA's test units) through `closed_loop_v3.gate.HeldoutAccess3`, which writes a `heldout-use` line first, replays every arm in both loops, compares the anchors, and publishes. Any failure once held-out data has been read is recorded as `full-failed`. | `results.json`, `RESULTS.md`, the README results block, `runs/results-run-{n}.json`, `heldout-use` and `full` lines |
| `--check` | Needs no data. Verifies the ledger chain, `anchors.json` (digest, manifest hash, anchor set), the hashes against the freeze (a code change is reported, not a failure), the registered table, the results' sha256 against the last `full` line, regenerates `RESULTS.md` and the README block byte for byte, rebuilds every primary label from its stored intervals, and recomputes the anchor comparison from `results.json` and `anchors.json`. | nothing |

Options: `--head HASH` (with `--check`) is the ledger head you expect, to detect a truncated ledger; `--lock PATH` is the heavy-run lock file; `--limit PCT` lowers the commit-charge limit (88% is the ceiling).

Hidden flags (not in `--help`): `--registered-table` prints the registered-values table from the
design constants and `anchors.json`, reading no data and no ledger (that table is pasted into the
pre-registration before `--freeze`); `--root PATH` points the run at another repository root, for
tests.

Exit codes (v0.2's): 0 done; 1 a check failed or a run was refused (broken ledger, no freeze, a
changed hashed file, results that do not match their record); 2 usage; 3 refused or paused (commit
charge, lock held); 4 not run (an operational error such as missing data or broken README markers,
before any held-out read).

**Anchors.** `anchors.json` holds 70 values v0.2 published for V1, V2L and V3L (coverage, the
decision stratum, `Gap_B`, the range of the final `alpha_t`), with v0.2's pre-registration hash,
ledger head and results hash. It is built by `scripts/make_anchors.py` from a v0.2 checkout and
verified here by its own content digest. If any anchor differs from v0.3's value by more than 1e-9,
or is missing, every primary row is inconclusive.

**Reruns.** Each full run's `results.json` is also kept as `runs/results-run-{n}.json`, where `n`
counts the `full` lines of the ledger, this run included.
