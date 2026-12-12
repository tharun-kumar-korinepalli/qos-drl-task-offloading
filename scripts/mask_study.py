import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qos_offloading import study as S
from qos_offloading.exact import ExactModel
from qos_offloading.system import OffloadingEnv
from qos_offloading.training import load, versions

OUT = ROOT / "results" / "mask"
REWARDS = ["corrected"]


def masks(m):
    ok = np.ones((m.T, m.S, m.K, m.A), dtype=bool)
    ok[:, :, :, : m.N] = (m.miss[:, : m.N, :] == 0.0).transpose(0, 2, 1)[None]
    return ok.reshape(-1, m.A)


def masked_table(agent, m, batch=200_000):
    import torch
    obs, ok = m.observations(), masks(m)
    out = []
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            out.append(agent.predict(obs[i:i + batch], deterministic=True, action_masks=ok[i:i + batch])[0])
    return np.concatenate(out).astype(np.int8).reshape(m.T, m.S, m.K)


def run(name, reward, seed):
    import torch
    from sb3_contrib import MaskablePPO
    torch.set_num_threads(1)
    out = OUT / f"{name}_{reward}_s{seed}.json"
    if out.exists():
        return
    t0 = time.time()
    sp = S.SYSTEMS[name]
    best_sys = S.select_system_configs(load)
    kw = dict(best_sys[(name, "weighted")]["config"])
    kw["policy_kwargs"] = {"net_arch": list(kw.pop("net_arch"))}
    env = OffloadingEnv(sp, S.rewards_for(sp)[reward], prune=True)
    env.reset(seed=seed)
    m = ExactModel(sp)
    j_opt = m.solve(m.cost_eval())[1] / m.T
    agent = MaskablePPO("MlpPolicy", env, verbose=0, seed=seed, **kw)
    agent.learn(total_timesteps=S.SYSTEM_STEPS[name])
    table = masked_table(agent, m)
    rec = {"system": name, "reward": reward, "seed": seed, "optimum": j_opt, "exact": m.evaluate(table),
           "timesteps_done": int(agent.num_timesteps), "versions": versions(), "wall_seconds": time.time() - t0}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}_{reward}_s{seed}.npz", table=table)
    out.write_text(json.dumps(rec, indent=1))


def main():
    shard, n = (int(x) for x in sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    todo = [(name, r, s) for name in S.SYSTEMS for r in REWARDS for s in S.SEEDS]
    for i, (name, r, s) in enumerate(todo):
        if i % n == shard:
            run(name, r, s)
            print(name, r, s, flush=True)


if __name__ == "__main__":
    main()
