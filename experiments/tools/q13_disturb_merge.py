"""Merge disturbance-sweep shard JSONs into one summary table."""
import json, glob, sys
from pathlib import Path

out = sys.argv[1] if len(sys.argv) > 1 else "eval_outputs/q13_disturb_sweep.json"
shards = sorted(glob.glob("eval_outputs/q13_disturb_sweep_shard*.json"))
merged = {}
models = {}
for p in shards:
    d = json.load(open(p))
    models.update(d.get("models", {}))
    for m, lst in d["results"].items():
        merged.setdefault(m, []).extend(lst)
summary = {}
for m, lst in merged.items():
    order = {"nominal_randomlag": 0}
    lst = sorted(lst, key=lambda r: (r["row"] != "nominal_randomlag", r["row"]))
    worst = min(lst, key=lambda r: (r["pass"], r["arrival"]))
    summary[m] = {
        "episodes_per_row": lst[0]["episodes"], "seed": lst[0]["episodes"] and 5,
        "min_pass": worst["pass"], "worst_row": worst["row"],
        "rows": {r["row"]: r["pass"] for r in lst},
    }
res = {"episodes": 20, "seed": 5, "models": models, "results": merged, "summary": summary}
Path(out).write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print("\nPer-row detail:")
for m, lst in merged.items():
    print("==", m)
    for r in lst:
        print(f"{r['row']:22s} pass={r['pass']:2d}/{r['episodes']} arr={r['arrival']:2d} "
              f"terms={r['term_handed']} minStand={r['max_stand_frames_min']}")
