"""Complete-but-still-tiny FluidFT trainer (~80 lines).

Exercises more of the framework than `minimal.py`:

  1. Loads the policy from `policy.yaml` instead of building it in code.
  2. Declares an explicit mesh + realization via `sess.register_mesh` /
     `sess.realize` so the planner sees the layout (not just an inferred DP).
  3. Walks the training loop with `sess.boundary` and `maybe_async_checkpoint`.
  4. Calls `sess.recover(event)` directly to invoke the planner with a
     synthetic loss event, prints the chosen action and certificate, then
     demonstrates that the planner picks `rebalance_work` or
     `restore_checkpoint` depending on what's available.

Run on a single host with one or more ranks:

    python examples/tiny_ddp/complete.py
    torchrun --nproc-per-node=4 examples/tiny_ddp/complete.py
"""

import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import fluidft as fluid

POLICY_YAML = Path(__file__).parent / "policy.yaml"

# ---- 0. Plain PyTorch setup ---------------------------------------------
world = int(os.environ.get("WORLD_SIZE", "1"))
rank = int(os.environ.get("RANK", "0"))
local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
if world > 1 and not dist.is_initialized():
    dist.init_process_group("gloo" if not torch.cuda.is_available() else "nccl")

device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
torch.manual_seed(1234 + rank)
xs = torch.linspace(-1, 1, 128, device=device).unsqueeze(1)
dataset = TensorDataset(xs, 3 * xs + 0.5)
model = nn.Linear(1, 1).to(device)
optim = torch.optim.SGD(model.parameters(), lr=0.1)


# ---- 1. Policy from YAML ------------------------------------------------
policy = fluid.RecoveryPolicy.from_yaml(str(POLICY_YAML))

with fluid.session(policy=policy, backend="pytorch", job_name="tiny-ddp") as sess:
    # ---- 2. Declare layout: a 1-D `dp` axis with `world` ranks ----------
    mesh = fluid.MeshSpec("train").axes(dp=fluid.Axis(world or 1))
    sess.register_mesh(mesh)
    sess.realize(fluid.DataParallel(axis="dp"))

    # ---- 3. Hand fluidft the model + optimizer + dataset ----------------
    model, optim, _, loader = sess.prepare_ddp(
        model=model, optimizer=optim, dataset=dataset, batch_size=8,
    )

    # ---- 4. Train --------------------------------------------------------
    for step, (x, y) in zip(range(20), loader):
        with sess.boundary("train_step", step=step):
            optim.zero_grad(set_to_none=True)
            loss = ((model(x) - y) ** 2).mean()
            loss.backward()
            optim.step()

        # Async DCP checkpoint every 10 committed steps (rank 0 writes).
        if rank == 0:
            sess.maybe_async_checkpoint(every_steps=10)

    # ---- 5. Invoke the planner directly with a synthetic event ----------
    if rank == 0:
        print(f"\n[rank 0] training done. step={sess.global_step}, "
              f"checkpoints={len(sess.state.checkpoints.records) if sess.state else 0}")

        # Pretend rank 1 just degraded by 50%.
        decision = sess.recover(
            fluid.ResourceEvent.degrade("1", alpha=0.5),
            execute=False,    # plan only, do not modify the live session
        )
        if decision.ok:
            print(f"[rank 0] planner chose: {decision.plan.action}")
            print(f"[rank 0] explanation:   {decision.plan.explanation}")
            print(f"[rank 0] cost score:    {decision.plan.cost.score:.2f}")
            print(f"[rank 0] cert items:    "
                  f"{sum(1 for it in decision.plan.certificate.items if it.ok)}/"
                  f"{len(decision.plan.certificate.items)} pass")
        else:
            print(f"[rank 0] planner could not certify any plan")

if dist.is_initialized():
    dist.destroy_process_group()
