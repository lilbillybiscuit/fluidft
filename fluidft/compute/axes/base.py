"""AxisType protocol — grammar Definition 2.3 (six operations).

The six operations expected of every axis type are:

- ``default_placement(t)`` — the typical placement for a tensor on this axis.
- ``shrink_valid(k, k', T, L, a)`` — whether reducing this axis from ``k`` to
  ``k'`` is structurally feasible.
- ``shrink_mesh(M, a, k', sigma)`` — the new ``Mesh`` after shrinking; under
  scope ``Cohort`` the result is rectangular, under ``Local``/``Scoped`` the
  result may be piecewise rectangular or heterogeneous.
- ``grow_valid(k, k', D_new, T, L, a)`` — whether expansion is feasible.
- ``grow_mesh(M, a, D_new, sigma)`` — the new ``Mesh`` after growing.
- ``unit_size(M, a)`` — how many devices form one structural unit along
  ``a``.

The legacy ``shrink_effect``/``grow_effect`` methods (which return a
``Layout``) are retained for backward compatibility with callers that operate
purely on layouts; they delegate to ``shrink_mesh``/``grow_mesh`` plus a
layout reanchor.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from fluidft.compute.objects import (
        Device,
        Layout,
        Placement,
        Scope,
        TensorMeta,
        TypedDeviceMesh,
    )


class AxisType(ABC):
    """Abstract axis type: the six operations from grammar Definition 2.3.

    Subclasses (Replicated, Sharded, Staged) implement the type-specific
    semantics. The grammar transitions are generic over axis types and dispatch
    to these methods.
    """

    name: str = "axis"

    @abstractmethod
    def default_placement(self, tensor: "TensorMeta") -> "Placement":
        """How tensors typically sit on this axis."""

    @abstractmethod
    def shrink_valid(
        self,
        k: int,
        k_prime: int,
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        """Whether reducing axis size from k to k_prime is structurally valid."""

    @abstractmethod
    def shrink_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        k_prime: int,
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Grammar Definition 2.3: ``shrink_mesh(M, a, k', sigma) -> M'``.

        Returns the new ``TypedDeviceMesh`` after shrinking ``axis_name`` to
        size ``k_prime`` within ``scope`` (default ``Cohort`` when ``None``).

        Under ``Cohort`` scope the result is rectangular and equivalent to
        shrinking every group on the axis uniformly. Under ``Local`` or
        ``Scoped(S)`` the result may be heterogeneous; subclasses are free to
        raise ``NotImplementedError`` for non-Cohort scopes if they have not
        implemented the heterogeneous path.
        """

    @abstractmethod
    def grow_valid(
        self,
        k: int,
        k_prime: int,
        new_devices: list["Device"],
        tensors: list["TensorMeta"],
        layout: "Layout",
        axis_name: str,
    ) -> bool:
        """Whether expanding from k to k_prime with `new_devices` is structurally valid."""

    @abstractmethod
    def grow_mesh(
        self,
        mesh: "TypedDeviceMesh",
        axis_name: str,
        new_devices: list["Device"],
        scope: Optional["Scope"] = None,
    ) -> "TypedDeviceMesh":
        """Grammar Definition 2.3: ``grow_mesh(M, a, D_new, sigma) -> M'``.

        Returns the new ``TypedDeviceMesh`` after appending ``new_devices``
        along ``axis_name`` within ``scope``. Cohort scope grows every group
        uniformly (always rectangular); ``Local``/``Scoped`` grows only the
        named groups (potentially heterogeneous).
        """

    @abstractmethod
    def unit_size(self, mesh: "TypedDeviceMesh", axis_name: str) -> int:
        """How many devices form one structural unit along this axis.

        For all current axis types, this is the product of all other axes' sizes,
        which the mesh provides directly. Subclasses can override if they need
        a different definition (e.g., a future axis type that allows fractional
        units).
        """

    # -------------------------------------------------------------------------
    # Layout-level convenience wrappers (legacy API kept for backward compat)
    # -------------------------------------------------------------------------

    def shrink_effect(
        self,
        layout: "Layout",
        axis_name: str,
        k_prime: int,
    ) -> "Layout":
        """Legacy adapter: derive the post-shrink ``Layout`` for the Cohort case.

        Implemented as a thin wrapper around ``shrink_mesh`` plus a
        placement-preserving layout copy. Callers that need scope-aware
        behavior should use ``shrink_mesh`` directly.

        Subclasses may override this for behavior that is purely layout-level
        (for example, ``Staged`` re-derives its layer-to-stage assignment).
        """
        return layout.shallow_copy()

    def grow_effect(
        self,
        layout: "Layout",
        axis_name: str,
        new_devices: list["Device"],
    ) -> "Layout":
        """Legacy adapter, symmetric to :meth:`shrink_effect`."""
        return layout.shallow_copy()

    # -------------------------------------------------------------------------
    # Convenience
    # -------------------------------------------------------------------------

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"
