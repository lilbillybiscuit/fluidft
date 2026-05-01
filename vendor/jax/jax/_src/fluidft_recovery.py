# Copyright 2026 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""No-op FluidFT recovery seams for JAX distributed experiments."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def record_distributed_initialized(
    *,
    coordinator_address: str,
    num_processes: int,
    process_id: int,
    local_device_ids: Sequence[int] | None,
) -> None:
  del coordinator_address, num_processes, process_id, local_device_ids


def record_distributed_shutdown(*, process_id: int, num_processes: int) -> None:
  del process_id, num_processes


def record_mesh_rebuild_requested(*, plan: Any) -> None:
  del plan
