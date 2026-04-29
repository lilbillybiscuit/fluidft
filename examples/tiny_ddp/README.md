# Tiny Fluid-RLC DDP Demo

Run locally:

```bash
../.venv/bin/python -m fluidft.launcher.fluidrun \
  --nproc-per-node 2 \
  --job tiny-ddp \
  -- ../.venv/bin/python examples/tiny_ddp/train.py \
  --config examples/tiny_ddp/policy.yaml
```

Then inspect or inject events from another shell:

```bash
fluidctl --job tiny-ddp status
fluidctl --job tiny-ddp inject degrade --rank 1 --alpha 0.3 --steps 50
fluidctl --job tiny-ddp checkpoint --id manual --path ./ckpts/manual --step 10
fluidctl --job tiny-ddp checkpoint --id manual --commit
fluidctl --job tiny-ddp inject loss --rank 1
fluidctl --job tiny-ddp explain-plan --event '{"kind": "loss", "rank": 1}'
```

The example uses real PyTorch CPU/gloo DDP. Its purpose is to exercise the
coordinator, policy parser, rank heartbeats, weighted DDP hook, Fluid sampler,
checkpoint registry, and command surface without requiring GPUs.
