import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qos_offloading import study as S
from qos_offloading.exact import ExactModel
from qos_offloading.training import TABLES, load

SUMMARY = ROOT / "results" / "summary"
KINDS = ["cloud_instead_of_edge", "edge_instead_of_cloud", "other_edge_node"]
RARE = 0.01


def optimal_q(m):
    cost = m.cost_eval()
    q = np.zeros((m.T, m.S, m.A, m.K), dtype=np.float32)
    pol = np.zeros((m.T, m.S, m.K), dtype=np.int8)
    V = np.zeros((m.S, m.K))
    for t in range(m.T - 1, -1, -1):
        W = V @ m.p
        cont = np.stack([mat @ W for mat in m.P[m._key(t)]], axis=1)
        Qv = cost + cont[:, :, None]
        q[t] = Qv
        pol[t] = np.argmin(Qv, axis=1)
        V = np.min(Qv, axis=1)
    return q, pol, float(V[0] @ m.p)


def decompose(m, q, opt, table):
    rows = np.arange(m.S)
    reg = np.zeros((m.S, m.K))
    visits = np.zeros((m.S, m.K))
    by_kind = np.zeros((m.K, len(KINDS)))
    differ = [0.0]
    queue = [0.0]
    now = [0.0]
    doomed = np.zeros(m.K)
    total_q = m.qs.sum(axis=1)
    cost = m.cost_eval()

    def step(dist, act):
        t = step.t
        for c in range(m.K):
            a, o, w = act[:, c], opt[t][:, c].astype(np.int64), dist[:, c]
            r = w * (q[t][rows, a, c] - q[t][rows, o, c])
            reg[:, c] += r
            visits[:, c] += w
            diff = a != o
            differ[0] += w[r > 1e-12].sum()
            now[0] += w @ (cost[rows, a, c] - cost[rows, o, c])
            doomed[c] += r[(a != m.N) & (o == m.N) & (m.miss[rows, a, c] == 1.0)].sum()
            queue[0] += r @ total_q
            by_kind[c, 0] += r[(a == m.N) & (o != m.N)].sum()
            by_kind[c, 1] += r[(a != m.N) & (o == m.N)].sum()
            by_kind[c, 2] += r[(a != m.N) & (o != m.N) & diff].sum()
        step.t += 1

    step.t = 0
    m._forward(table, step)
    total = reg.sum()
    rare = reg[visits < RARE].sum()
    return {"gap_cost": float(total / m.T), "by_class": (reg.sum(axis=0) / total).tolist(),
            "by_class_kind": (by_kind / total).tolist(), "by_kind": (by_kind.sum(axis=0) / total).tolist(),
            "differ_per_task": float(differ[0] / m.T), "immediate_share": float(now[0] / total),
            "doomed_edge_share": float(doomed.sum() / total), "doomed_by_class": (doomed / total).tolist(), "rare_share": float(rare / total),
            "rare_visits_per_episode": float(visits[visits < RARE].sum()),
            "mean_total_queue_at_regret": float(queue[0] / total)}


def mean_of(rows, key):
    return np.mean([np.asarray(r[key], dtype=float) for r in rows], axis=0).tolist()


def main():
    summary = json.loads((SUMMARY / "summary.json").read_text())
    best = S.select_configs(load)
    best_sys = S.select_system_configs(load)
    jobs = {("nominal", r, s): j for (a, r, s), j in S.main_jobs(best).items() if a == "ppo"}
    jobs.update(S.system_jobs(best_sys))
    systems = {"nominal": S.NOMINAL, **S.SYSTEMS}
    out = {"rare_threshold_visits_per_episode": RARE, "kinds": KINDS, "systems": {}}
    for name, sp in systems.items():
        m = ExactModel(sp)
        q, opt, total = optimal_q(m)
        j_opt = total / m.T
        res = {"optimum": j_opt, "rewards": {}}
        for r in ["weighted", "corrected", "flat"]:
            per_seed = []
            for s in S.SEEDS:
                job = jobs[(name, r, s)]
                table = np.load(TABLES / f"{job.name()}.npz")["table"]
                d = decompose(m, q, opt, table)
                exact_cost = load(job)["exact"]["cost"]
                assert abs(d["gap_cost"] - (exact_cost - j_opt)) < 1e-5, (name, r, s)
                d["cost"] = exact_cost
                per_seed.append(d)
            res["rewards"][r] = {"gap_pct": 100 * (np.mean([d["cost"] for d in per_seed]) / j_opt - 1),
                                 "by_class": mean_of(per_seed, "by_class"),
                                 "by_kind": mean_of(per_seed, "by_kind"),
                                 "by_class_kind": mean_of(per_seed, "by_class_kind"),
                                 "differ_per_task": mean_of(per_seed, "differ_per_task"),
                                 "immediate_share": mean_of(per_seed, "immediate_share"),
                                 "doomed_edge_share": mean_of(per_seed, "doomed_edge_share"),
                                 "doomed_by_class": mean_of(per_seed, "doomed_by_class"),
                                 "rare_share": mean_of(per_seed, "rare_share"),
                                 "rare_visits_per_episode": mean_of(per_seed, "rare_visits_per_episode"),
                                 "mean_total_queue_at_regret": mean_of(per_seed, "mean_total_queue_at_regret"),
                                 "per_seed": per_seed}
        out["systems"][name] = res
        print(name, json.dumps({r: {k: v for k, v in x.items() if k != "per_seed"}
                                for r, x in res["rewards"].items()}, indent=1))
    (SUMMARY / "gap_diagnosis.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
