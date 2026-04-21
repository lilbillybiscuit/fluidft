"""Integration test for the bridge-PG `_fluidft_grow_redistribute` helper.

Setup: 4 gloo CPU ranks. Source mesh = ranks {0, 1}; target mesh = all
{0, 1, 2, 3}. Both meshes have a single Sharded(dim=0) axis. We Grow from
TP=2 → TP=4: ranks 2 and 3 are *new* and must receive their shards via
the bridge process group.

Original full tensor: a (4, 4) float32 tensor. Source sharding (TP=2):
ranks 0 and 1 each hold 2 rows. Target sharding (TP=4): every rank holds
1 row.

We verify:
  - Every target rank ends up with the correct row of the original tensor.
  - The broadcast over WORLD (used here as the bridge PG) does not hang.
  - The patch's source-only fast-path is *not* taken (otherwise ranks 2, 3
    would never receive any data).
"""
from __future__ import annotations

import os
import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _worker(rank: int, world: int, port: int, q):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world)
        dist.init_process_group(backend="gloo")

        from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
        from torch.distributed.tensor import Shard
        from torch.distributed.tensor._dtensor_spec import (
            DTensorSpec,
            TensorMeta,
        )
        from torch.distributed.tensor._redistribute import (
            _fluidft_grow_redistribute,
        )

        # The full logical tensor: 4 rows, 4 cols.
        full = torch.arange(world * 4, dtype=torch.float32).reshape(world, 4)

        # Source mesh: ranks {0, 1}. Constructed via from_group on a
        # 2-rank PG. Ranks 2, 3 do not participate in this construction
        # but still build a "ghost" representation so the helper's
        # `mesh.mesh.flatten()` membership check sees the correct rank set.
        src_pg = dist.new_group(ranks=[0, 1], backend="gloo")
        if rank in (0, 1):
            src_mesh = DeviceMesh.from_group(
                src_pg, "cpu", mesh_dim_names=("tp",),
            )
        else:
            src_mesh = None  # unused on dst-only ranks

        # Target mesh = WORLD.
        tgt_mesh = init_device_mesh("cpu", (world,), mesh_dim_names=("tp",))

        # Source sharding: each rank in {0, 1} holds 2 rows of `full`.
        if rank in (0, 1):
            local = full[rank * 2 : (rank + 1) * 2, :].contiguous()
        else:
            local = torch.empty(0, dtype=full.dtype)

        # Source spec: must reflect the source mesh + sharding.
        # On dst-only ranks (2, 3) the spec is referenced only for its
        # `.mesh.mesh.flatten()` membership check; we build a lightweight
        # stand-in object that exposes the same rank set.
        if rank in (0, 1):
            src_mesh_for_spec = src_mesh
        else:
            class _GhostSrcMesh:
                def __init__(self):
                    self.mesh = torch.tensor([0, 1], dtype=torch.int64)
                    self.ndim = 1

                def size(self, mesh_dim=0):
                    return 2

                def _is_current_rank_part_of_mesh(self):
                    return False

                def get_coordinate(self):
                    return None

            src_mesh_for_spec = _GhostSrcMesh()

        src_spec = DTensorSpec(
            mesh=src_mesh_for_spec,  # type: ignore[arg-type]
            placements=(Shard(dim=0),),
            tensor_meta=TensorMeta(
                shape=full.shape, stride=full.stride(), dtype=full.dtype
            ),
        )

        # Target spec: 4-rank Shard(dim=0). tensor_meta carries the full
        # logical shape so dst-only ranks know how big a buffer to allocate.
        tgt_spec = DTensorSpec(
            mesh=tgt_mesh,
            placements=(Shard(dim=0),),
            tensor_meta=TensorMeta(
                shape=full.shape, stride=full.stride(), dtype=full.dtype
            ),
        )

        # Use rank 0 as the publisher (it's in the source mesh).
        out = _fluidft_grow_redistribute(
            local,
            src_spec,
            tgt_spec,
            bridge_pg=dist.group.WORLD,
            publisher_global_rank=0,
        )

        # Expected: rank `r` should hold row `r` of `full`.
        expected = full[rank : rank + 1, :].contiguous()
        ok = bool(out.shape == expected.shape and torch.allclose(out, expected))
        q.put({
            "rank": rank,
            "ok": True,
            "shard_ok": ok,
            "out": out.tolist(),
            "expected": expected.tolist(),
        })
    except Exception as e:
        import traceback
        q.put({
            "rank": rank,
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "tb": traceback.format_exc(),
        })
    finally:
        try:
            if dist.is_initialized():
                dist.destroy_process_group()
        except Exception:
            pass


def test_grow_helper_broadcasts_to_new_ranks():
    """4 ranks; src_mesh = {0,1}, tgt_mesh = {0,1,2,3}. New ranks 2 and 3
    must receive their shards via the bridge PG."""
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 4, port, q))
             for r in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail("worker hung")

    results = []
    while not q.empty():
        results.append(q.get())
    results.sort(key=lambda r: r["rank"])

    failures = [r for r in results if not r.get("ok", False)]
    if failures:
        msg = "\n".join(f"rank {f['rank']}: {f['error']}\n{f['tb']}"
                        for f in failures)
        pytest.fail(f"worker failures:\n{msg}")

    for r in results:
        assert r["shard_ok"], (
            f"rank {r['rank']}: got {r['out']}, expected {r['expected']}"
        )
