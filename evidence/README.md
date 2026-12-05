# Measurements and reproduction

Run `python3 verify-results.py` here to recompute the original speed comparison and check all six server transcripts. Run `shasum -a 256 -c SHA256SUMS` to verify this evidence package.

- [Build and replay commands](reproduction/README.md) include the pinned source, patch series, model downloads, checksums, corpus and request flags. The control and candidate use the same DFlash2 integration.
- [Original six-run JSON](originals/six-runs.json) preserves the measured rows. [Server logs](originals/server-logs/) corroborate counts and rates. Historical benchmark UUIDs are random request prefixes. They are required to reproduce the inputs.
- [Power aggregates](originals/thermal-power.csv) cover the original six requests. Sample-level power traces are available for the [separate live replay](capture/live_terminal_replay.txt). Its 195 candidate and 220 control samples are in the two telemetry JSONL files.
- [Hardware report](machine/system-profiler.txt) records model, chip, core counts, memory and OS. [Model and corpus hashes](reproduction/MODEL_SHA256SUMS.txt) identify the published inputs.
- Run `python3 verify-quality.py` to reproduce the item counts. The [quality records](originals/humaneval-item-outcomes.json) give first-attempt outcomes and token counts. The [reference item file](reference/w4eah5d8-items.json) contains published labels. The quality and speed submissions used different computers.
- [Published speed settings](reference/zlqu9xaj.json) and [input corpus](https://github.com/jundot/omlx/blob/v0.8.5/omlx/admin/bench_corpora/code_mixed.txt) identify the comparator. The public UUID and exact token IDs remain unavailable.

The public copy uses relative model paths, expresses server elapsed timestamps in seconds, and uses the generic localhost name in the replay client and logs. The six original measurement rows remain unchanged. The first-token energy column integrates GPU power through the first token. The machine-wide energy total was unmeasured.
