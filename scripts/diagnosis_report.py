import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qos_offloading import study as S
from qos_offloading.stats import describe, mann_whitney, sign_test_vs_constant
from qos_offloading.training import load

SUMMARY = ROOT / "results" / "summary"
REF = json.loads((SUMMARY / "references.json").read_text())


def gap(costs, opt):
    d = describe(list(costs))
    return {"mean_cost": d["mean"], "ci": [d["ci_low"], d["ci_high"]], "gap_pct": 100 * (d["mean"] / opt - 1),
            "gap_min": 100 * (min(costs) / opt - 1), "gap_max": 100 * (max(costs) / opt - 1), "n": len(costs)}


def main():
    best_sys = S.select_system_configs(load)
    base = S.system_jobs(best_sys)
    out = {"clone": {}, "mask": {}}
    for f in sorted((ROOT / "results" / "clone").glob("*.json")):
        r = json.loads(f.read_text())
        key = f"{r['system']}|critic{r.get('critic_steps', 20480)}"
        out["clone"].setdefault(key, []).append(r)
    for key, recs in list(out["clone"].items()):
        name = recs[0]["system"]
        opt = recs[0]["optimum"]
        seeds = [r["seed"] for r in recs]
        scratch = [load(base[(name, "corrected", s)])["exact"]["cost"] for s in seeds]
        fine = [r["finetuned"]["cost"] for r in recs]
        out["clone"][key] = {"seeds": seeds, "clone": gap([r["clone"]["cost"] for r in recs], opt),
                             "clone_agreement_visited": float(np.mean([r["clone_agreement_visited"] for r in recs])),
                             "finetuned": gap(fine, opt), "from_scratch_same_seeds": gap(scratch, opt),
                             "finetuned_vs_scratch_p": mann_whitney(fine, scratch),
                             "first_curve_point": gap([r["curve"][0]["cost"] for r in recs], opt),
                             "first_curve_steps": recs[0]["curve"][0]["timesteps"]}
    for name in S.SYSTEMS:
        recs = [json.loads(f.read_text()) for f in sorted((ROOT / "results" / "mask").glob(f"{name}_corrected_s*.json"))]
        if len(recs) < len(S.SEEDS):
            continue
        opt = recs[0]["optimum"]
        costs = [r["exact"]["cost"] for r in recs]
        scratch = [load(base[(name, "corrected", s)])["exact"]["cost"] for s in S.SEEDS]
        ref = REF[name]
        b, w, p = sign_test_vs_constant(costs, ref["node_sets"]["cost"])
        b2, w2, p2 = sign_test_vs_constant(costs, ref["reservation"]["cost"])
        out["mask"][name] = {"masked": gap(costs, opt), "unmasked": gap(scratch, opt),
                             "miss": np.mean([r["exact"]["miss"] for r in recs], axis=0).tolist(),
                             "vs_unmasked_p": mann_whitney(costs, scratch),
                             "lower_than_unmasked_mean": int(np.sum(np.array(costs) < np.mean(scratch))),
                             "vs_node_sets": {"better": b, "worse": w, "p": p},
                             "vs_reservation": {"better": b2, "worse": w2, "p": p2}}
    (SUMMARY / "diagnosis_report.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
