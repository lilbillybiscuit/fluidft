# Vendored upstream forks

This directory contains snapshots of upstream projects that we patch directly.
Build artifacts and venvs are gitignored; the source tree is committed.

## `vendor/pytorch/` — PyTorch fork with FluidFT recovery seam

Snapshot of `pytorch/pytorch` at `v2.13.0a0+git1f19af4`, patched with:

| File | Purpose |
|---|---|
| `torch/csrc/distributed/c10d/fluidft_recovery.{h,cpp}` | Thread-safe registry holding the NCCL-exception callback and DDP-bucket-issued callback. Defines `HandledMode {kThrow, kSwallow}`. |
| `torch/csrc/distributed/c10d/ProcessGroupNCCL.cpp` | At the watchdog exception site (`WorkNCCL::wait()`), call `fluidft::recordNcclWorkException(...)`. Skip `abort() + handleException(TearDown)` if the callback returns `kSwallow` (so the caller can drive in-process peer recovery). |
| `torch/csrc/distributed/c10d/reducer.cpp` | Call `fluidft::recordReducerBucketIssued(...)` from `Reducer::all_reduce_bucket()` for boundary tracking. |
| `torch/csrc/distributed/c10d/init.cpp` | pybind11 bindings exposing the registry via `torch._C._distributed_c10d._fluidft_*`. |
| `torch/distributed/_fluidft.py` | Public Python API: `set_exception_callback`, `set_reducer_bucket_callback`, `set_bridge_pg_provider`, `reshard_dtensor`, `HandledMode`. |
| `torch/distributed/tensor/_redistribute.py` | Cross-mesh `DTensor.redistribute()` (replaces `NotImplementedError("Cross device mesh comm not supported yet!")`). Implements grow/shrink/swap via source-mesh all-gather + bridge-PG broadcast. Also fixes `Redistribute.forward` to dispatch on mesh change, not just placement change. |
| `torch/distributed/tensor/_dtensor_spec.py` | Adds `fluidft_shard_metadata` describing physical shard ownership for recovery planning. |
| `torch/distributed/device_mesh.py` | Adds `mesh_dim_types` axis-semantics annotation (`Replicated`/`Sharded`/`Staged`/`Context`/`Expert`). |
| `build_variables.bzl` | Adds `fluidft_recovery.cpp` to `libtorch_distributed_base_sources`. |

### Build (~7 min on H200, sm_90 only)

```bash
cd vendor/pytorch
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip wheel setuptools
.venv/bin/pip install -r requirements-build.txt expecttest hypothesis psutil \
    filelock fsspec jinja2 networkx 'optree>=0.13.0' 'sympy>=1.13.3'

PATH=$PWD/.venv/bin:$PATH \
TORCH_CUDA_ARCH_LIST="9.0" \
USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_KINETO=0 \
BUILD_TEST=0 USE_FBGEMM=0 USE_XNNPACK=0 USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 \
CMAKE_BUILD_TYPE=Release MAX_JOBS=96 CMAKE_BUILD_PARALLEL_LEVEL=96 \
  .venv/bin/pip install -e . -v --no-build-isolation
```

Adjust `TORCH_CUDA_ARCH_LIST` for your GPU (e.g. `8.0` for A100, `8.0;9.0` for mixed).

### Runtime requirement on glibc < 2.35 hosts

The build links against the host's `libstdc++.so.6`. On older Ubuntu (< 22.04)
prepend a newer libstdc++ to `LD_LIBRARY_PATH`:

```bash
LD_LIBRARY_PATH=/home/linuxbrew/.linuxbrew/lib/gcc/current python -c "import torch"
```

### Tests

The seam's test suite lives at `fluidft/tests/fluidft_seam/`. From a tree where
torch is built and importable:

```bash
.venv/bin/python ../../tests/fluidft_seam/test_dtensor_redistribute_nccl.py
# expected: SHRINK / GROW / SWAP / 2D_DP_TP_SWAP — 8/8 ranks OK each, ~30s
```

## `vendor/jax/` — JAX fork

(WIP — analogous treatment for JAX, not yet exercised by the resharding work.)

## Path-portability notes

The pre-built `.venv` contains absolute paths. If you `mv vendor/pytorch`
somewhere else after building, fix:

```bash
sed -i "s|<old-path>|<new-path>|g" .venv/bin/* .venv/pyvenv.cfg \
    .venv/lib/python3.12/site-packages/__editable___torch_*.py \
    .venv/lib/python3.12/site-packages/__editable__.torch-*.pth
```

Or simpler: throw the venv away, recreate it, and re-run `pip install -e . --no-build-isolation --no-deps`. The compiled `.so` files inside `vendor/pytorch/torch/` come along in the move, so this is ~30 seconds, not a rebuild.
