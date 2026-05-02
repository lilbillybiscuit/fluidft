"""PyTorch DDP weighted aggregation hook for FluidFT.

This module ships two DDP comm hooks. ``weighted_allreduce_hook`` is the
sample-count-weighted bucket-level all-reduce used by Rebalance and Bypass on
a homogeneous mesh. ``logical_reduce_hook`` is the heterogeneous-DP-aware
hook installed after a ``tp_reduced_shape_repair`` recovery has produced a
mesh where DP replicas have different TP degrees. The latter delegates
per-parameter cross-replica reduction to
``backend.pytorch.reducer.LogicalIntervalReducer`` for parameters whose
shard spec differs across replicas, and falls back to weighted bucket-level
all-reduce for everything else.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from fluidft.backend.pytorch.reducer import LogicalIntervalReducer, ReplicaShardSpec


@dataclass
class WeightedDDPState:
    process_group: Any = None
    rank_to_weight: dict[int, float] = field(default_factory=dict)
    local_rank: int | None = None
    group_ranks: tuple[int, ...] = ()
    version: int = 0

    @property
    def total_weight(self) -> float:
        ranks = self.group_ranks or tuple(self.rank_to_weight)
        return sum(max(0.0, float(self.rank_to_weight.get(rank, 1.0))) for rank in ranks)

    @property
    def local_weight(self) -> float:
        if self.local_rank is None:
            return 1.0
        return float(self.rank_to_weight.get(int(self.local_rank), 1.0))

    def update_weight(
        self,
        weight: float,
        total_weight: float | None = None,
        version: int | None = None,
    ) -> None:
        rank = int(self.local_rank or 0)
        self.rank_to_weight[rank] = float(weight)
        if total_weight is not None and not self.rank_to_weight:
            self.rank_to_weight[rank] = float(total_weight)
        if version is not None:
            self.version = int(version)

    def set_rank_weights(self, weights: dict[int, float], version: int | None = None) -> None:
        normalized = {int(k): float(v) for k, v in weights.items()}
        if self.group_ranks:
            for rank in self.group_ranks:
                normalized.setdefault(int(rank), 1.0)
        self.rank_to_weight = normalized
        if version is not None:
            self.version = int(version)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rank_to_weight": dict(self.rank_to_weight),
            "local_rank": self.local_rank,
            "group_ranks": list(self.group_ranks),
            "version": self.version,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rank_to_weight = {int(k): float(v) for k, v in state.get("rank_to_weight", {}).items()}
        self.local_rank = state.get("local_rank")
        self.group_ranks = tuple(int(v) for v in state.get("group_ranks", ()))
        self.version = int(state.get("version", 0))


def weighted_allreduce_hook(state: WeightedDDPState, bucket):
    """DDP comm hook implementing sample-count weighted gradient averaging."""

    import torch.distributed as dist

    buf = bucket.buffer()
    buf.mul_(state.local_weight)
    pg = state.process_group
    fut = dist.all_reduce(buf, group=pg, async_op=True).get_future()
    denom = state.total_weight
    if denom <= 0:
        denom = 1.0

    def finish(fut):
        value = fut.value()
        result = value[0] if isinstance(value, list) else buf
        result.div_(denom)
        return result

    return fut.then(finish)


def install_weighted_hook(ddp_module, state: WeightedDDPState) -> WeightedDDPState:
    if state.process_group is None:
        state.process_group = getattr(ddp_module, "process_group", None)
    ddp_module.register_comm_hook(state, weighted_allreduce_hook)
    return state


@dataclass
class LogicalReducerHookState:
    """Combined state for the heterogeneous-DP-aware DDP comm hook.

    Wraps a ``WeightedDDPState`` (the same per-replica TP group, weights,
    and version vector the standard hook uses) together with a
    ``LogicalIntervalReducer`` and the per-parameter metadata the reducer
    needs: a parameter-id → fully qualified name lookup, the set of
    fully qualified names whose shards differ across replicas, the
    per-replica shard specs for those parameters, and the shard dim.

    When ``reducer.homogeneous`` is True the hook short-circuits to the
    standard weighted bucket-level all-reduce and the heterogeneous fields
    go unused.
    """

    weighted: WeightedDDPState
    reducer: Any  # LogicalIntervalReducer
    param_fqns: dict[int, str] = field(default_factory=dict)
    heterogeneous_specs: dict[str, list[Any]] = field(default_factory=dict)  # fqn -> [ReplicaShardSpec, ...]
    heterogeneous_shard_dims: dict[str, int] = field(default_factory=dict)

    @property
    def is_heterogeneous(self) -> bool:
        if self.reducer is None:
            return False
        # ``homogeneous`` is the reducer's own runtime flag; specs may also
        # be empty if the recovery flow never populated them, in which case
        # we cannot safely take the heterogeneous path and fall back to
        # weighted bucket-level all-reduce instead.
        return (
            not getattr(self.reducer, "homogeneous", True)
            and bool(self.heterogeneous_specs)
        )


def logical_reduce_hook(state: LogicalReducerHookState, bucket):
    """DDP comm hook that routes around heterogeneous TP shards.

    For buckets where every parameter is shard-homogeneous across replicas
    (the steady state, including the homogeneous fast path right after a
    ``tp_same_shape_swap``), this is identical to ``weighted_allreduce_hook``:
    a single weighted bucket-level all-reduce on the per-replica DP process
    group.

    For buckets containing at least one parameter whose shards differ across
    replicas (which only happens after a ``tp_reduced_shape_repair`` commit),
    the hook switches to per-parameter dispatch: heterogeneous parameters
    go through ``LogicalIntervalReducer.reduce_grad`` (which handles the
    cross-replica weighted average over the union-of-breakpoints intervals
    in place on the gradient view), and homogeneous parameters take the
    standard per-tensor weighted all-reduce on the per-replica DP group.
    """

    import torch.distributed as dist

    if not state.is_heterogeneous:
        return weighted_allreduce_hook(state.weighted, bucket)

    parameters = list(bucket.parameters())
    grads = list(bucket.gradients())
    pg = state.weighted.process_group
    denom = state.weighted.total_weight or 1.0
    local_w = state.weighted.local_weight
    futures: list[Any] = []

    for param, grad in zip(parameters, grads):
        fqn = state.param_fqns.get(id(param))
        specs = state.heterogeneous_specs.get(fqn) if fqn else None
        shard_dim = state.heterogeneous_shard_dims.get(fqn) if fqn else None
        if specs is not None and shard_dim is not None and state.reducer is not None:
            # Heterogeneous parameter: cross-replica weighted reduction
            # happens in place via the logical reducer; we deliberately skip
            # the cross-DP all-reduce since the reducer has already produced
            # the weighted average for the slice this rank owns.
            state.reducer.reduce_grad(
                fqn=fqn,
                grad=grad,
                specs=specs,
                shard_dim=int(shard_dim),
            )
            continue

        # Homogeneous parameter: per-tensor weighted all-reduce on the
        # per-replica DP group, equivalent to weighted_allreduce_hook but
        # on a single tensor rather than the whole bucket buffer.
        grad.mul_(local_w)
        fut = dist.all_reduce(grad, group=pg, async_op=True).get_future()

        def _finish(f, g=grad, d=denom):
            value = f.value()
            result = value[0] if isinstance(value, list) else g
            result.div_(d)
            return result

        futures.append(fut.then(_finish))

    if not futures:
        # Every parameter was heterogeneous and reduced in place; the bucket
        # buffer already reflects the final values.
        from torch.futures import Future

        out: Future = Future()
        out.set_result(bucket.buffer())
        return out

    from torch.futures import collect_all

    return collect_all(futures).then(lambda _: bucket.buffer())


def install_logical_reduce_hook(
    ddp_module,
    *,
    weighted: WeightedDDPState,
    reducer: Any,
    param_fqns: dict[int, str] | None = None,
    heterogeneous_specs: dict[str, list[Any]] | None = None,
    heterogeneous_shard_dims: dict[str, int] | None = None,
) -> LogicalReducerHookState:
    """Replace the DDP comm hook with the heterogeneous-DP-aware variant.

    The caller is responsible for ensuring the metadata is internally
    consistent: every ``fqn`` in ``heterogeneous_specs`` should also have
    a ``shard_dim`` entry, and every parameter named by an fqn should be
    reachable through ``param_fqns`` for at least one of its replicas.
    The hook degrades to the homogeneous path when ``reducer.homogeneous``
    is True or when ``heterogeneous_specs`` is empty, so partial metadata
    fails closed rather than silently mis-reducing.
    """

    if weighted.process_group is None:
        weighted.process_group = getattr(ddp_module, "process_group", None)
    state = LogicalReducerHookState(
        weighted=weighted,
        reducer=reducer,
        param_fqns=dict(param_fqns or {}),
        heterogeneous_specs={k: list(v) for k, v in (heterogeneous_specs or {}).items()},
        heterogeneous_shard_dims={k: int(v) for k, v in (heterogeneous_shard_dims or {}).items()},
    )
    if hasattr(ddp_module, "register_comm_hook"):
        ddp_module.register_comm_hook(state, logical_reduce_hook)
    return state


# True now that ``logical_reduce_hook`` and ``install_logical_reduce_hook``
# are implemented and wired through ``PyTorchBackendAdapter.install_logical_reducer``.
# The hook delegates to ``LogicalIntervalReducer.reduce_grad`` for parameters
# with heterogeneous shards across DP replicas and falls back to
# ``weighted_allreduce_hook`` semantics otherwise. The homogeneous fast path
# is identical to the previous behavior.
_HETEROGENEOUS_REDUCER_HOOK_INSTALLED: bool = True


__all__ = [
    "LogicalReducerHookState",
    "WeightedDDPState",
    "install_logical_reduce_hook",
    "install_weighted_hook",
    "logical_reduce_hook",
    "weighted_allreduce_hook",
    "_HETEROGENEOUS_REDUCER_HOOK_INSTALLED",
]
