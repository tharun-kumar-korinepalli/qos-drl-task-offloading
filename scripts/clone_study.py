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
from qos_offloading.training import load, policy_table, versions

OUT = ROOT / "results" / "clone"
REWARD = "corrected"
CLONE_UPDATES = 10_000
CLONE_BATCH = 2048
CLONE_LR = 1e-3
CRITIC_STEPS = 20_480
LONG_CRITIC_STEPS = 102_400
CURVE_EVERY = 20_480
SEEDS = [0, 1, 2, 3, 4]


def occupancy(m, pol):
    occ = np.zeros((m.T, m.S, m.K), dtype=np.float32)

    def step(dist, act):
        occ[step.t] = dist
        step.t += 1

    step.t = 0
    m._forward(pol, step)
    return occ.reshape(-1)


def clone(agent, m, opt, seed):
    import torch
    obs = torch.as_tensor(m.observations())
    target = torch.as_tensor(opt.reshape(-1).astype(np.int64))
    occ = occupancy(m, opt)
    w = 0.5 * occ / occ.sum() + 0.5 / len(occ)
    g = torch.Generator().manual_seed(seed)
    actor = list(agent.policy.mlp_extractor.policy_net.parameters()) + list(agent.policy.action_net.parameters())
    optim = torch.optim.Adam(actor, lr=CLONE_LR)
    wt = torch.as_tensor(w, dtype=torch.float64)
    for _ in range(CLONE_UPDATES):
        idx = torch.multinomial(wt, CLONE_BATCH, replacement=True, generator=g)
        logits = agent.policy.action_net(agent.policy.mlp_extractor.policy_net(obs[idx]))
        loss = torch.nn.functional.cross_entropy(logits, target[idx])
        optim.zero_grad()
        loss.backward()
        optim.step()
    return float(loss.detach())


def run(name, seed, critic_steps=CRITIC_STEPS):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    torch.set_num_threads(1)
    out = OUT / f"{name}_{REWARD}_w{critic_steps}_s{seed}.json"
    if out.exists():
        return
    t0 = time.time()
    sp = S.SYSTEMS[name]
    best_sys = S.select_system_configs(load)
    kw = dict(best_sys[(name, "weighted")]["config"])
    kw["policy_kwargs"] = {"net_arch": list(kw.pop("net_arch"))}
    reward = S.rewards_for(sp)[REWARD]
    env = OffloadingEnv(sp, reward)
    env.reset(seed=seed)
    m = ExactModel(sp)
    opt, total = m.solve(m.cost_eval())
    j_opt = total / m.T
    agent = PPO("MlpPolicy", env, verbose=0, seed=seed, **kw)
    loss = clone(agent, m, opt, seed)
    table = policy_table(agent, m)
    rec = {"system": name, "reward": REWARD, "seed": seed, "optimum": j_opt, "clone_loss": loss,
           "clone": m.evaluate(table), "clone_agreement": float((table == opt).mean()),
           "clone_agreement_visited": float(occupancy(m, opt) @ (table == opt).reshape(-1) / m.T)}
    actor = list(agent.policy.mlp_extractor.policy_net.parameters()) + list(agent.policy.action_net.parameters())
    for p in actor:
        p.requires_grad_(False)
    agent.learn(total_timesteps=critic_steps)
    rec["after_critic_warmup"] = m.evaluate(policy_table(agent, m))
    for p in actor:
        p.requires_grad_(True)
    curve = []

    class Curve(BaseCallback):
        def _on_step(self):
            if (self.num_timesteps - critic_steps) % CURVE_EVERY == 0:
                curve.append({"timesteps": int(self.num_timesteps - critic_steps),
                              "cost": m.evaluate(policy_table(self.model, m))["cost"]})
            return True

    budget = S.SYSTEM_STEPS[name]
    agent.learn(total_timesteps=budget, callback=Curve(), reset_num_timesteps=False)
    rec["finetuned"] = m.evaluate(policy_table(agent, m))
    rec["critic_steps"] = critic_steps
    rec["finetune_steps"] = int(agent.num_timesteps - critic_steps)
    rec["curve"] = curve
    rec["versions"] = versions()
    rec["wall_seconds"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1))


def main():
    shard, n = (int(x) for x in sys.argv[1].split("/")) if len(sys.argv) > 1 else (0, 1)
    todo = [("hetero3_3c", s, CRITIC_STEPS) for s in S.SEEDS]
    todo += [("large4_3c", s, CRITIC_STEPS) for s in SEEDS]
    todo += [("hetero3_3c", s, LONG_CRITIC_STEPS) for s in SEEDS]
    for i, (name, s, c) in enumerate(todo):
        if i % n == shard:
            run(name, s, c)
            print(name, s, c, flush=True)


if __name__ == "__main__":
    main()
