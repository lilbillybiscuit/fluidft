"""Minimum-viable FluidFT trainer — 30 lines.

Run on CPU or GPU, single rank or many. The four FluidFT API touch points
are marked with `# FluidFT:`; the rest is ordinary PyTorch.

    python minimal.py                                         # 1 rank
    torchrun --nproc-per-node=4 minimal.py                    # 4 ranks
"""

import os
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import TensorDataset

import fluidft as fluid

# ---- Ordinary PyTorch setup --------------------------------------------
local_rank = int(os.environ.get("LOCAL_RANK", "0"))
if torch.cuda.is_available():
    torch.cuda.set_device(local_rank)
if int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized():
    dist.init_process_group("gloo" if not torch.cuda.is_available() else "nccl")

device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
xs = torch.linspace(-1, 1, 128, device=device).unsqueeze(1)
dataset = TensorDataset(xs, 3 * xs + 0.5)
model = nn.Linear(1, 1).to(device)
optim = torch.optim.SGD(model.parameters(), lr=0.1)

# ---- FluidFT: 1 — declare a recovery policy ----------------------------
policy = fluid.RecoveryPolicy(allow=[fluid.Allow.RebalanceWork,
                                      fluid.Allow.RestoreCheckpoint])

with fluid.session(policy=policy, backend="pytorch") as sess:
    # ---- FluidFT: 2 — let fluidft wrap your DDP ------------------------
    model, optim, _, loader = sess.prepare_ddp(model=model, optimizer=optim,
                                                dataset=dataset, batch_size=8)

    # ---- Training loop -------------------------------------------------
    for step, (x, y) in zip(range(20), loader):
        # ---- FluidFT: 3 — wrap each step in a boundary -----------------
        with sess.boundary("train_step", step=step):
            optim.zero_grad(set_to_none=True)
            ((model(x) - y) ** 2).mean().backward()
            optim.step()

        # ---- FluidFT: 4 — checkpoint when you want ---------------------
        sess.maybe_async_checkpoint(every_steps=10)

if dist.is_initialized():
    dist.destroy_process_group()
