"""Recompute the local comparison and cross-check the six original server logs."""
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
data = json.loads((root / "originals/six-runs.json").read_text())
reference = json.loads((root / "reference/zlqu9xaj.json").read_text())
pairs = defaultdict(dict)
for row in data["rows"]:
    arm = row["config"]
    pair = pairs[row["rep"]]
    assert arm not in pair
    pair[arm] = row
    log = root / "originals/server-logs" / f"omlx32_ms_{row['rep']}_{arm}.log"
    text = log.read_text()
    for label, count_key, rate_key in [("prompt eval time", "prompt_n", "prompt_tps"),
                                        ("       eval time", "pred_n", "pred_tps")]:
        match = re.search(label + r" =\s*[\d.]+ ms /\s*(\d+) tokens \([^\n]*?([\d.]+) tokens per second\)", text)
        assert match and int(match[1]) == row[count_key] and float(match[2]) == row[rate_key], log
    assert row["prompt_n"] == 32768 and row["pred_n"] == row["n_out_toks"] == 128
    assert "truncated = 0" in text and row["draft_acc"] in text
ctrl, cand = "installed_v2_ctrl", "cand_st2_ACDEFHIJ"
assert set(pairs) == {"r1", "r2", "r3"}
for name, pair in sorted(pairs.items()):
    assert set(pair) == {ctrl, cand}
    a, b = pair[ctrl], pair[cand]
    for key in ("uuid", "text_sha16", "toks_sha16", "draft_acc"):
        assert a[key] == b[key]
    print(f"{name}  control {a['prompt_tps']:.2f}  candidate {b['prompt_tps']:.2f} tok/s")
for arm in [ctrl, cand]:
    rows = [p[arm] for p in pairs.values()]
    pp = mean(r["prompt_tps"] for r in rows)
    gpu = mean(r["telem"]["gpu_only_j"] for r in rows)
    print(f"{arm}: mean {pp:.2f} tok/s, {gpu:.2f} GPU J per request")
    if arm == cand:
        print(f"Difference from published reading rate: {(pp/reference['prompt_tokens_per_s']-1)*100:+.2f}%")
