"""Load a converted T1.0 last.pt the way tppo2's resume does, on the CPU, and check it.

    KF_OBS_VERSION=3 python3 t10-load-check.py /root/kf/runs/T1.0/last.pt

Builds the learner with tppo2.model_from, the EMA from the saved EMA, rank 0's Adam with tppo2.make_optimizer, and
checks that every Adam moment has its parameter's shape, that the league rivals still load as contract-3 networks,
and that the learner reads the first columns of a v3 observation block.
"""
import os
import sys
from pathlib import Path

import torch

GAME = Path(os.environ.get("GAME", "/root/kf/game-t06"))
sys.path.insert(0, str(GAME / "src"))
os.chdir(GAME)
import tobs  # noqa: E402
import tppo2  # noqa: E402

state = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
policy = tppo2.model_from(state, "cpu")
ema = tppo2.model_from(dict(state, policy=state["ema"]), "cpu")
assert policy.config.contract_version == tobs.VERSION == state["contract_version"], policy.config
optimizer = tppo2.make_optimizer(policy, 6.5e-5, state["optimizer"], fused=False)
bad = [(i, tuple(p.shape)) for group in optimizer.param_groups for i, p in enumerate(group["params"])
       if p in optimizer.state and any(v.shape != p.shape for k, v in optimizer.state[p].items() if k != "step")]
assert not bad, bad
moments = sum(1 for group in optimizer.param_groups for p in group["params"] if p in optimizer.state)
for slot, rival in state["league"]["rivals"].items():
    if "policy" in rival and "seat.0.weight" in rival["policy"]:
        net = tppo2.model_from(rival, "cpu")
        assert net.config.contract_version == tobs.TOPO_VERSION, (slot, rival.get("name"))
pub3 = torch.randn(4, 2, tobs.widths(tobs.TOPO_VERSION)[0])
assert torch.equal(policy.input_columns(pub3, "pub"), pub3[..., :tobs.widths(tobs.VERSION)[0]])
print(f"ok: learner and EMA contract {policy.config.contract_version}, seat.0 {tuple(policy.seat[0].weight.shape)}, "
      f"pair.0 {tuple(policy.pair[0].weight.shape)}, {moments} Adam moments match, "
      f"{len(state['league']['rivals'])} league rivals load, decisions {state['decisions']:,}, "
      f"HF {state['args'].get('hf_prefix')}")
