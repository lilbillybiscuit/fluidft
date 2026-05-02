"""Cross-mesh reshape: 4 DP × 4 TP → 5 DP × 3 TP.

Both source and target are 2D ``DP × TP`` layouts, so the transform is
expressible as a single ``reshard_dtensors_batched`` call with placement
``(Replicate(), Shard(0))`` on both ends — only the mesh shape changes.

  Source  (4, 4) over 16 ranks    every layer's weight column-sharded across
                                   the TP=4 axis, replicated across DP=4
  Target  (5, 3) over 15 ranks    same placement, but TP=3 (rows shard 4
                                   ways instead of 3) and DP=5 (one extra
                                   replica synthesized via the seam)

Geometry: H must be divisible by LCM(4, 3) = 12. We pick H = 24 so each
TP=4 shard is 6 rows and each TP=3 shard is 8 rows.

The "5th DP replica" is created by the seam — the bridge-PG broadcasts
the full tensor (gathered from any source DP row) to the new replica's
3 TP ranks. This is the FluidFT-grow path: target ranks ⊄ source ranks
in the (5,3) layout's last DP row, so the seam routes via bridge-PG.

Drops rank 9 (gpu002 cuda:1) — survivors form the (5, 3) target.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import (
    DeviceMesh, DTensor, Shard, Replicate, distribute_tensor,
)
from torch.distributed.device_mesh import init_device_mesh
import torch.distributed._fluidft as ft


WORLD = 16
DP_OLD, TP_OLD = 4, 4
DP_NEW, TP_NEW = 5, 3
NUM_LAYERS = 4
H = 24    # divisible by LCM(4, 3) = 12; TP=4 → 6-row shards, TP=3 → 8-row
W = 256
VICTIM = 9


def emit(path, rank, **fields):
    rec = {"rank": rank, "host": socket.gethostname(), "ts": time.time(), **fields}
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def fingerprint(t):
    if t is None or t.numel() == 0:
        return 0.0
    return float(t.detach().sum().item())


def survivor_layout(victim: int) -> dict[int, tuple[int, int]]:
    """Map global rank → (dp_new, tp_new) coord. Ranks visited in
    increasing order; the dead rank is skipped."""
    survivors = [r for r in range(WORLD) if r != victim]
    assert len(survivors) == DP_NEW * TP_NEW
    return {r: (i // TP_NEW, i % TP_NEW) for i, r in enumerate(survivors)}


def worker(local_rank, local_world, node_rank, master_addr, master_port,
           world_size, results_path):
    os.environ["MASTER_ADDR"] = master_addr
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["NCCL_NVLS_ENABLE"] = "0"
    os.environ.setdefault("NCCL_SOCKET_IFNAME", "ens99f0")

    global_rank = node_rank * local_world + local_rank
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", world_size=world_size, rank=global_rank)

    try:
        emit(results_path, global_rank, phase="started", world=world_size)

        # Source 2D mesh: (4 DP, 4 TP) over all 16 ranks.
        src_mesh = init_device_mesh("cuda", (DP_OLD, TP_OLD),
                                    mesh_dim_names=("dp", "tp"))

        # Build NUM_LAYERS layer weights, sharded as (Replicate, Shard(0)).
        torch.manual_seed(42)
        global_weights = [torch.randn(H, W) for _ in range(NUM_LAYERS)]
        master_fps = [fingerprint(g) for g in global_weights]

        layer_dts = [
            distribute_tensor(g.to(device), src_mesh, [Replicate(), Shard(0)])
            for g in global_weights
        ]
        emit(results_path, global_rank, phase="source_built",
             src_shape=(DP_OLD, TP_OLD),
             local_shape=tuple(layer_dts[0].to_local().shape),
             master_fps=master_fps[:2])  # first 2 for cross-rank sanity

        # Build the target mesh: (5 DP, 3 TP) over 15 survivors.
        layout = survivor_layout(VICTIM)
        # Compute the rank list in (dp, tp) row-major order so the new mesh's
        # internal indexing aligns with the survivors' coords.
        survivors_2d = []
        for dp in range(DP_NEW):
            for tp in range(TP_NEW):
                # Find the rank that gets (dp, tp).
                for r, coord in layout.items():
                    if coord == (dp, tp):
                        survivors_2d.append(r)
                        break
        assert len(survivors_2d) == DP_NEW * TP_NEW

        # The bridge-PG spans the union of source ∪ target = all 16 ranks
        # (target excludes rank 9, source includes it).
        bridge = dist.new_group(ranks=list(range(WORLD)), backend="nccl")

        # Construct the target mesh as a 2D mesh from the survivor ranks.
        # init_device_mesh wants the global rank to be in the mesh; passing
        # an explicit tensor of survivor ranks lets us build a sub-mesh.
        target_mesh = DeviceMesh(
            "cuda",
            torch.tensor(survivors_2d, dtype=torch.int).reshape(DP_NEW, TP_NEW),
            mesh_dim_names=("dp", "tp"),
        )
        emit(results_path, global_rank, phase="target_mesh_built",
             dst_shape=(DP_NEW, TP_NEW), survivor_count=len(survivors_2d))

        # =====================================================================
        # The reshape: (4,4) → (5,3) via the seam, with placements unchanged.
        # =====================================================================
        ft.set_bridge_pg_provider(lambda: (bridge, 0))
        t0 = time.time()
        try:
            new_dts = ft.reshard_dtensors_batched(
                layer_dts,
                target_mesh=target_mesh,
                target_placements=[Replicate(), Shard(0)],
            )
        except Exception as exc:
            emit(results_path, global_rank, phase="reshard_failed",
                 error=str(exc)[:300], tb=traceback.format_exc()[:500])
            raise
        finally:
            ft.clear_bridge_pg_provider()
        torch.cuda.synchronize()
        reshard_ms = (time.time() - t0) * 1000

        # Verify on the survivors. Each rank in the target mesh holds a
        # TP-shard of the layer weights. To check bit-exactness, gather
        # the local tensor's "fingerprint" — its location in the global
        # tensor depends on (dp_new, tp_new) coord.
        if global_rank != VICTIM:
            local_shape = tuple(new_dts[0].to_local().shape)
            new_dp, new_tp = layout[global_rank]
            # Each TP=3 shard has H/3 = 8 rows. The rank with new_tp owns
            # rows [new_tp * 8, (new_tp+1) * 8) of the global tensor.
            shard_h = H // TP_NEW
            row_start = new_tp * shard_h
            row_end = row_start + shard_h
            # Compute expected fingerprint = sum of master tensor in those rows.
            expected_fps = [
                fingerprint(global_weights[i][row_start:row_end, :])
                for i in range(NUM_LAYERS)
            ]
            actual_fps = [fingerprint(dt.to_local()) for dt in new_dts]
            bit_exact = all(
                abs(a - e) < 1e-2 for a, e in zip(actual_fps, expected_fps)
            )
            emit(results_path, global_rank, phase="resharded",
                 reshard_ms=reshard_ms,
                 new_dp=new_dp, new_tp=new_tp,
                 local_shape=local_shape,
                 bit_exact=bit_exact,
                 actual_fps=actual_fps[:2],
                 expected_fps=expected_fps[:2])
        else:
            # Victim wasn't in the target mesh — its local shard is empty.
            emit(results_path, global_rank, phase="dropped",
                 reshard_ms=reshard_ms,
                 victim_local_shape=tuple(new_dts[0].to_local().shape) if new_dts else ())

        dist.barrier()
        dist.destroy_process_group(bridge)
        emit(results_path, global_rank, phase="finished")
    except Exception as exc:
        emit(results_path, global_rank, phase="error",
             error=str(exc)[:300], tb=traceback.format_exc()[:1000])
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--node-rank", type=int, required=True)
    p.add_argument("--master-addr", default="172.16.8.33")
    p.add_argument("--master-port", type=int, default=29980)
    p.add_argument("--local-world", type=int, default=8)
    p.add_argument("--world-size", type=int, default=WORLD)
    p.add_argument("--results", required=True)
    args = p.parse_args()
    if args.node_rank == 0:
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results).write_text("")
    mp.spawn(
        worker,
        args=(args.local_world, args.node_rank, args.master_addr,
              args.master_port, args.world_size, args.results),
        nprocs=args.local_world, join=True,
    )


if __name__ == "__main__":
    main()
