"""Integration test for fluidft.backend.torch.pipeline.PipelineRuntime.migrate_to.

Spawns 4 gloo CPU ranks, each holding a single ``nn.Linear`` "layer".
Layers 0..3 start on ranks 0..3 (one each). We then simulate dropping rank
2 and migrate to a 3-stage layout per ``plan_shrink_assignment``:

    cur = [0, 1, 2, 3]
    new = [0, 0, 1, 3]   # 4 layers / 3 stages = 2,1,1

The migration must:
  * deliver layer 1 from rank 1 to rank 0 (rank 0 ends up with {0, 1})
  * deliver layer 2 from rank 2 to rank 1 (rank 1 ends up with {2})
  * leave layer 3 on rank 3 (rank 3 unchanged)
  * preserve parameter values bit-for-bit

We seed each layer's weights with a deterministic value tied to its layer id
so we can verify the post-migration owner has the *exact* same parameter
tensor as the pre-migration owner did.
"""
from __future__ import annotations

import os
import socket
import sys
from multiprocessing import Process, Queue

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.nn as nn

from fluidft.backend.torch.pipeline import (
    PipelineRuntime,
    diff_assignments,
    plan_shrink_assignment,
)


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _make_layer(layer_id: int) -> nn.Module:
    """Deterministic per-layer module: weights are entirely a function of
    layer_id, so any rank can rebuild them and we can verify migration is
    bit-exact (the source rank may have *trained* its weights away from this
    initial seed, so the test below trains a tiny bit before migrating)."""
    torch.manual_seed(1000 + layer_id)
    m = nn.Linear(8, 8, bias=True)
    return m


def _run(rank: int, world_size: int, port: int, q: Queue):
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        dist.init_process_group("gloo", rank=rank, world_size=world_size)

        device = torch.device("cpu")
        # 4 layers, one per rank.
        cur_assignment = [0, 1, 2, 3]
        rt = PipelineRuntime(
            layer_factory=_make_layer,
            initial_assignment=cur_assignment,
            rank=rank,
            pipeline_ranks=[0, 1, 2, 3],
            device=device,
        )

        assert rt.local_layer_ids() == [rank], (
            f"rank {rank}: expected local layer == [{rank}], got {rt.local_layer_ids()}"
        )

        # Mutate the local weights deterministically so we know whether
        # migration moved the *current* tensor (post-mutation) and not just
        # a fresh init.
        for lid, layer in rt.local_layers.items():
            with torch.no_grad():
                for p in layer.parameters():
                    p.add_(0.1 * (lid + 1))

        # Snapshot pre-migration weights as plain Python lists (queueing
        # torch tensors across processes uses shared memory and dies when
        # the child exits).
        def _to_listoflists(layer):
            return [p.detach().clone().cpu().tolist() for p in layer.parameters()]

        pre_weights = {
            lid: _to_listoflists(layer) for lid, layer in rt.local_layers.items()
        }

        # Compute the new assignment via the canonical shrink planner.
        new_assignment = plan_shrink_assignment(
            cur_assignment, [0, 1, 2, 3], dropped_rank=2
        )
        # Verify that the test's expectation matches the planner.
        assert new_assignment == [0, 0, 1, 3], new_assignment
        moves = diff_assignments(cur_assignment, new_assignment)
        # Expected moves: layer 1: 1 -> 0, layer 2: 2 -> 1
        assert sorted(moves) == [(1, 1, 0), (2, 2, 1)]

        # Every rank participates in migrate_to (sends/recvs are no-ops for
        # ranks that aren't involved in any specific move; the loop only
        # issues a collective if rank == src or dst).
        stats = rt.migrate_to(new_assignment, group=None)
        assert stats.moves == 2

        # Update pipeline_ranks to drop rank 2 from future stages
        if rank != 2:
            rt.update_pipeline_ranks([0, 1, 3])

        # Post-migration verification:
        # - rank 0 owns {0, 1}, rank 1 owns {2}, rank 3 owns {3}, rank 2 owns {}
        expected_owns = {0: [0, 1], 1: [2], 2: [], 3: [3]}[rank]
        actual_owns = sorted(rt.local_layer_ids())
        assert actual_owns == expected_owns, (
            f"rank {rank}: expected to own {expected_owns}, got {actual_owns}"
        )

        # Bit-exact verification of migrated weights. Convert all reports
        # to plain Python lists before queueing (torch tensors over Queue
        # require alive producer processes for shared-memory backing).
        if rank == 0:
            q.put({
                "rank": rank,
                "what": "recv_layer_1",
                "weights": _to_listoflists(rt.local_layers[1]),
            })
        if rank == 1:
            q.put({
                "rank": rank,
                "what": "sent_layer_1_pre",
                "weights": pre_weights[1],
            })
            q.put({
                "rank": rank,
                "what": "recv_layer_2",
                "weights": _to_listoflists(rt.local_layers[2]),
            })
        if rank == 2:
            q.put({
                "rank": rank,
                "what": "sent_layer_2_pre",
                "weights": pre_weights[2],
            })
        if rank == 3:
            # Verify rank 3's local layer was untouched.
            cur = _to_listoflists(rt.local_layers[3])
            assert cur == pre_weights[3], "rank 3 weights were unexpectedly modified"

        # Verify stage_index makes sense after we shrunk the pipeline.
        if rank != 2:
            si = rt.stage_index()
            ns = rt.num_stages()
            expected_stage = {0: 0, 1: 1, 3: 2}[rank]
            assert si == expected_stage, f"rank {rank}: expected stage {expected_stage}, got {si}"
            assert ns == 3, f"rank {rank}: expected 3 stages, got {ns}"

        q.put({"rank": rank, "ok": True})

    except Exception as e:
        import traceback
        q.put({"rank": rank, "ok": False, "error": str(e), "tb": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_pipeline_runtime_migrate_to_shrink():
    """4 ranks, drop rank 2, verify layer migration is correct & bit-exact."""
    if not (sys.version_info >= (3, 9)):
        pytest.skip("requires Python 3.9+ (multiprocessing semantics)")

    port = _free_port()
    q: Queue = Queue()
    procs = [Process(target=_run, args=(r, 4, port, q)) for r in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=60)
    for p in procs:
        if p.is_alive():
            p.terminate()
            p.join(timeout=5)
            pytest.fail("worker timed out")

    # Drain queue
    msgs = []
    while not q.empty():
        msgs.append(q.get())

    # Sanity: every rank reported ok
    ok_msgs = [m for m in msgs if m.get("ok")]
    assert len(ok_msgs) == 4, (
        f"only {len(ok_msgs)}/4 ranks succeeded; failures: "
        f"{[(m.get('rank'), m.get('error')) for m in msgs if not m.get('ok')]}"
    )

    # Bit-exact correlation: rank 0 received layer 1's weights == rank 1's
    # pre-migration weights for layer 1.
    sent_l1 = next(m for m in msgs if m.get("what") == "sent_layer_1_pre")["weights"]
    recv_l1 = next(m for m in msgs if m.get("what") == "recv_layer_1")["weights"]
    assert sent_l1 == recv_l1, "layer 1 weights changed during migration"

    sent_l2 = next(m for m in msgs if m.get("what") == "sent_layer_2_pre")["weights"]
    recv_l2 = next(m for m in msgs if m.get("what") == "recv_layer_2")["weights"]
    assert sent_l2 == recv_l2, "layer 2 weights changed during migration"
