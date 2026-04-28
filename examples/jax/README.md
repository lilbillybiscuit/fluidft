# JAX demos (paradigm POC)

These mirror the PyTorch series in `../pytorch/` on the JAX backend.
The paradigm is the same; the only things that swap are **Layer 4**
(`JaxBackend` instead of `PyTorchBackend`) and the **state builder**
(`state_from_params` instead of `state_from_module`). Layers 1-3 are
framework-neutral and imported identically in both directories.

| # | File | Scenario | Transition |
|---|---|---|---|
| 01 | `01_dp_drop.py` | DP=8 → 7 on a virtual CPU mesh | `DropUnit` |
| 02 | `02_dp_grow.py` | DP=4 → 5 when a spare joins | `Grow` |
| 03 | `03_rl_boundaries.py` | Nested rollout / reward / training boundaries | — (pattern demo) |

## Running

The demos use whatever JAX devices are visible on the host. With a
CUDA-capable `jaxlib` installed (`pip install "jax[cuda12]"`), they run
on GPUs; without it, JAX falls back to CPU and you can still smoke-test
by forcing virtual CPU devices via
`XLA_FLAGS="--xla_force_host_platform_device_count=8"`.

```bash
python examples/jax/01_dp_drop.py      # needs 8 devices
python examples/jax/02_dp_grow.py      # needs 5 devices
python examples/jax/03_rl_boundaries.py  # single device is fine
```

## POC scope

The JAX backend (`fluidft.backend.jax`) is a **proof of concept**.
It covers:

- `DropUnit` on a Replicated axis (exercised by `01_dp_drop.py`).
- `Grow` on a Replicated axis (exercised by `02_dp_grow.py`).
- The Backend ABC's eight methods (see `fluidft/backend/jax/backend.py`).

It does **not** cover:

- `Shrink` / `Grow` on Sharded axes (TP, FSDP). The ingredients (new
  `NamedSharding`, pjit recompile) exist in JAX; implementing it
  inside the Backend ABC is mechanical but out of scope for the POC.
- `Shrink` on Staged axes (PP). JAX's pipelining story is different
  enough from PyTorch's that it deserves its own chapter.
- Real detector + launcher plumbing. Fault injection in the demos is
  via explicit event construction, not observation of a crash.

See the thesis's §"Discussion and Future Work" for the full roadmap.
