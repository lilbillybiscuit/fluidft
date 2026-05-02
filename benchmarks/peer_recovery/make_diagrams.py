"""Render architectural diagrams for the checkpointless reshard demo.

Produces:
  - 05_sequence_diagram.png  : 6-actor swimlane sequence (orchestrator,
                                supervisor, killer, rank 0, old rank 1,
                                new rank 1) with the actual call sites.
  - 06_data_flow.png         : data path of the peer broadcast — how state
                                travels from rank 0's GPU memory through
                                pickle/NCCL to rank 1's GPU memory.
  - 07_state_machine.png     : per-rank state machine showing the three
                                phases and the events that drive transitions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    return p.parse_args()


# ---------- 1. Sequence diagram (swimlane) ---------------------------------

ACTOR_COLORS = {
    "orchestrator": "#666666",
    "supervisor":   "#ff7f0e",
    "killer":       "#d62728",
    "rank 0":       "#1f77b4",
    "old rank 1":   "#bbbbbb",
    "new rank 1":   "#2ca02c",
}


def chart_sequence(run_dir: Path, charts_dir: Path) -> None:
    actors = ["orchestrator", "supervisor", "killer",
              "rank 0", "old rank 1", "new rank 1"]
    x_pos = {a: i for i, a in enumerate(actors)}

    fig, ax = plt.subplots(figsize=(15, 13))
    n = len(actors)
    # Vertical lifelines.
    for a in actors:
        ax.axvline(x_pos[a], color=ACTOR_COLORS[a], linestyle="--",
                   alpha=0.35, linewidth=1)
        ax.text(x_pos[a], 1.5, a, ha="center", fontsize=11,
                fontweight="bold", color=ACTOR_COLORS[a],
                bbox=dict(boxstyle="round,pad=0.4", fc="white",
                          ec=ACTOR_COLORS[a], lw=1.5))

    # Each event is (y, src_actor, dst_actor, label, color, [annotation])
    # y goes downward; smaller y = earlier in time.
    y = 0
    events = []

    def step(label: str, src: str, dst: str | None = None, color: str | None = None,
             note: str = "", height: float = 1.0):
        nonlocal y
        y -= height
        events.append({
            "y": y, "src": src, "dst": dst,
            "label": label, "color": color or ACTOR_COLORS[src],
            "note": note,
        })

    # --- PHASE 1: warmup training (DP=2) ----------------------------
    step("spawn 2 ranks (rank 0, old rank 1)\n"
         "with master_port=P1", "orchestrator", "rank 0")
    step("(also spawn old rank 1)", "orchestrator", "old rank 1", height=0.4)
    step("dist.init_process_group(world=2, port=P1)",
         "rank 0", "old rank 1", height=0.8)
    step("build Qwen 0.5B + AdamW + GSM8K loader\n"
         "(both ranks load identical model weights via DDP broadcast)",
         "rank 0", "old rank 1", height=1.0)
    step("4× train_step:\n"
         "  forward → loss.backward() → DDP all-reduce → optimizer.step()",
         "rank 0", "old rank 1", height=1.4)
    step("orchestrator spawns supervisor + killer\n"
         "(read PID files, then go independent)",
         "orchestrator", None, height=1.0)

    # --- KILL ------------------------------------------------------
    step("supervisor polls /proc/<pid>/status every 100 ms\n"
         "(zombie-state aware via parsing 'State: Z')",
         "supervisor", None, height=1.0)
    step("killer.sleep(rng.uniform(8,16) s)\n"
         "then os.kill(rank1_pid, SIGKILL)",
         "killer", "old rank 1", color="red", height=1.2)
    step("rank 1 dies → becomes a zombie\n"
         "(parent orchestrator hasn't reaped yet)",
         "old rank 1", None, color="#666", height=1.0)
    step("supervisor reads /proc/<pid>/status,\n"
         "sees 'State: Z' → writes failure_signal.json",
         "supervisor", None, height=1.0)

    # --- PHASE 2 idle ---------------------------------------------
    step("rank 0 polls signal between steps\n"
         "(in `sess.boundary` between train_step's)",
         "rank 0", None, height=1.0)
    step("rank 0 reads failure_signal.json\n"
         "→ breaks out of phase 1 loop\n"
         "→ dist.destroy_process_group()",
         "rank 0", None, color="orange", height=1.4)
    step("rank 0 GPU state UNTOUCHED throughout\n"
         "(model + optimizer remain in cuda:0 memory)",
         "rank 0", None, color="#1f77b4", height=1.0)

    # --- PHASE 3 launch + rendezvous ----------------------------
    step("orchestrator: subprocess.Popen(\n"
         "    run_rank.py --is-new-rank1\n"
         "    --master-port=P2)",
         "orchestrator", "new rank 1", color="green", height=1.4)
    step("new rank 1 (fresh process, fresh PID)\n"
         "  - skips phase 1 entirely\n"
         "  - waits for phase2_port.txt",
         "new rank 1", None, height=1.4)
    step("orchestrator writes phase2_port.txt = P2",
         "orchestrator", None, height=0.8)
    step("both ranks read P2,\n"
         "dist.init_process_group(port=P2) — FRESH world",
         "rank 0", "new rank 1", color="purple", height=1.2)

    # --- PEER BROADCAST -----------------------------------------
    step("new rank 1: build empty Qwen + AdamW\n"
         "(seed = SEED+99 → different params)",
         "new rank 1", None, height=1.0)
    step("checksum check (sample param):\n"
         "rank 0 = 1630937.125\n"
         "rank 1 = 1631000.375  ← DIFFERENT",
         "rank 0", "new rank 1", color="#888", height=1.4)
    step("rank 0: copy.deepcopy(model.state_dict())\n"
         "        copy.deepcopy(optimizer.state_dict())",
         "rank 0", None, height=1.0)
    step("dist.broadcast_object_list([bundle], src=0)\n"
         "  — PyTorch serializes via pickle\n"
         "  — chunks via NCCL, no disk involved\n"
         "  — 3.24 GB / ~9 s on sender",
         "rank 0", "new rank 1", color="#2ca02c", height=1.8)
    step("rank 1: receives bundle\n"
         "        moves all tensors to cuda:1\n"
         "        target.load_state_dict(...)\n"
         "        optimizer.load_state_dict(...)",
         "new rank 1", None, height=1.4)
    step("checksum check:\n"
         "rank 0 = 1630937.125\n"
         "rank 1 = 1630937.125  ← MATCH (bit-equal)",
         "rank 0", "new rank 1", color="#2ca02c", height=1.4)

    # --- RESUME -----------------------------------------------
    step("re-wrap with DDP on the new pg",
         "rank 0", "new rank 1", height=0.8)
    step("4× phase-3 train_step\n"
         "(both ranks contribute to gradient sync)",
         "rank 0", "new rank 1", color="#1f77b4", height=1.2)
    step("clean exit, both rank0 & new rank1 = code 0",
         "rank 0", "new rank 1", color="#1f77b4", height=0.8)

    # ----- Render -----
    for ev in events:
        sx = x_pos[ev["src"]]
        if ev["dst"] is not None:
            dx = x_pos[ev["dst"]]
            ax.annotate("", xy=(dx, ev["y"]), xytext=(sx, ev["y"]),
                        arrowprops=dict(arrowstyle="->", color=ev["color"],
                                         lw=1.6))
            mid = (sx + dx) / 2
        else:
            mid = sx
        ax.text(mid, ev["y"] + 0.15, ev["label"], ha="center", fontsize=8,
                color=ev["color"],
                bbox=dict(boxstyle="round,pad=0.3", fc="white",
                           ec=ev["color"], lw=0.7, alpha=0.95))

    # Phase bands.
    phase_starts = [(0, "PHASE 1\nDP=2 training"),
                    (-7.4, "KILL\n(external SIGKILL)"),
                    (-12.2, "PHASE 2\nrank 0 idles, fresh rank 1 spawned"),
                    (-19.0, "PHASE 3\npeer broadcast + resume")]
    for ys, label in phase_starts:
        ax.text(-1.4, ys - 0.3, label, ha="left", fontsize=10,
                fontweight="bold", color="#444",
                bbox=dict(boxstyle="round,pad=0.3", fc="#f0f0f0",
                          ec="#888", lw=0.8))

    ax.set_xlim(-2.0, n - 0.3)
    ax.set_ylim(y - 1, 2.3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Checkpointless reshard sequence — 6 actors, time flows downward\n"
                 "Rank 0's GPU state is never serialized to disk; rank 1 receives it directly via NCCL",
                 fontsize=12, pad=14)
    ax.set_frame_on(False)
    fig.tight_layout()
    fig.savefig(charts_dir / "05_sequence_diagram.png", dpi=140,
                bbox_inches="tight")
    plt.close(fig)


# ---------- 2. Data flow diagram -------------------------------------------

def chart_data_flow(charts_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.set_axis_off()
    ax.set_title("Data flow during peer broadcast — model + AdamW state, "
                 "rank 0 GPU → rank 1 GPU, no disk involved",
                 fontsize=12, pad=15)

    def box(x, y, w, h, label, color, fc="white"):
        rect = mpatches.FancyBboxPatch((x, y), w, h,
                                         boxstyle="round,pad=0.05",
                                         edgecolor=color, facecolor=fc, lw=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                fontsize=9.5, color=color)

    def arrow(x1, y1, x2, y2, label="", color="#444", lw=1.8):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color=color, lw=lw))
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.1, label,
                    ha="center", fontsize=8, color=color)

    # Rank 0 column (left)
    box(0.2, 6.3, 3.6, 1.0, "rank 0 process\n(survivor — never restarts)",
        "#1f77b4", fc="#e8f0fa")
    box(0.4, 4.8, 3.2, 1.0,
        "GPU memory (cuda:0)\n• model parameters (1.0 GB)\n"
        "• AdamW exp_avg, exp_avg_sq (~2 × 1.0 GB)",
        "#1f77b4")
    box(0.4, 3.3, 3.2, 1.0,
        "copy.deepcopy(...)\n→ host CPU buffer\n(separate copy: live state untouched)",
        "#9467bd")
    box(0.4, 1.8, 3.2, 1.0,
        "torch.save → bytes\n(pickle + tensor headers)\nvia broadcast_object_list",
        "#9467bd")

    # Center column — NCCL collective
    box(5.0, 3.3, 4.0, 2.5,
        "dist.broadcast_object_list(\n"
        "    [bundle], src=0,\n    device='cuda:1')\n\n"
        "PyTorch path:\n"
        "  1. broadcast object size (int64)\n"
        "  2. broadcast bytes as uint8 tensor\n"
        "  3. NCCL chunks the buffer",
        "#d62728", fc="#fdecec")

    # Rank 1 column (right)
    box(10.0, 6.3, 3.6, 1.0, "rank 1 process\n(fresh — just booted, empty)",
        "#2ca02c", fc="#e8f7e6")
    box(10.2, 4.8, 3.2, 1.0,
        "Empty model on cuda:1\n(initialized with seed SEED+99\n— deliberately wrong values)",
        "#2ca02c")
    box(10.2, 3.3, 3.2, 1.0,
        "Bytes received\n→ deserialized via pickle\n→ tensors on src device cuda:0",
        "#2ca02c")
    box(10.2, 1.8, 3.2, 1.0,
        ".to(cuda:1)\n→ load_state_dict\n(model + optim atomic swap)",
        "#2ca02c")

    # Arrows
    arrow(2.0, 4.8, 2.0, 4.3, "deepcopy")
    arrow(2.0, 3.3, 2.0, 2.8, "torch.save")
    arrow(3.6, 2.3, 5.0, 4.3, "send", color="#d62728", lw=2.5)
    arrow(9.0, 4.3, 10.2, 3.8, "recv", color="#d62728", lw=2.5)
    arrow(11.8, 3.3, 11.8, 2.8, "to(device)\n+ load")

    # Bottom note
    ax.text(7.0, 0.7,
            "★ No `ckpt.pt` written.  ★ No filesystem read.  "
            "★ rank 0's live GPU state remains on cuda:0 the entire time.",
            ha="center", fontsize=10.5, fontweight="bold", color="#222",
            bbox=dict(boxstyle="round,pad=0.5", fc="#fffbe0", ec="#caa", lw=1.3))

    fig.tight_layout()
    fig.savefig(charts_dir / "06_data_flow.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


# ---------- 3. State machine -----------------------------------------------

def chart_state_machine(charts_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Per-rank state machines during a checkpointless reshard",
                 fontsize=12, y=0.995)

    def draw_states(ax, title, states, edges):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 8.5)
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, pad=8)
        for (sx, sy, label, color) in states:
            box = mpatches.FancyBboxPatch((sx - 1.1, sy - 0.4), 2.2, 0.8,
                                          boxstyle="round,pad=0.05",
                                          edgecolor=color, facecolor="white", lw=1.8)
            ax.add_patch(box)
            ax.text(sx, sy, label, ha="center", va="center", fontsize=9, color=color)
        for (x1, y1, x2, y2, label, color) in edges:
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
            ax.text((x1 + x2) / 2 + 0.15, (y1 + y2) / 2, label,
                    ha="left", va="center", fontsize=8, color=color)

    # rank 0 states
    rank0_states = [
        (3, 8,   "BOOT", "#1f77b4"),
        (3, 7,   "PHASE 1\ntraining (DP=2)", "#1f77b4"),
        (3, 5.5, "supervisor signal\nseen between steps", "orange"),
        (3, 4,   "PHASE 2 idle\ndist.destroy_process_group()", "#9467bd"),
        (3, 2.5, "PHASE 3 init\nread phase2_port.txt → init_process_group()", "#2ca02c"),
        (3, 1,   "broadcast send\n+ resume training", "#2ca02c"),
    ]
    rank0_edges = [
        (3, 7.6, 3, 7.4, "init_process_group(P1)", "#1f77b4"),
        (3, 6.6, 3, 5.9, "step % poll_interval", "orange"),
        (3, 5.1, 3, 4.4, "break out of loop", "orange"),
        (3, 3.6, 3, 2.9, "fresh world ready", "#2ca02c"),
        (3, 2.1, 3, 1.4, "broadcast_object_list", "#2ca02c"),
    ]
    draw_states(axes[0], "rank 0 — survivor (one Python process throughout)",
                 rank0_states, rank0_edges)

    rank1_states = [
        (3, 8,   "old rank 1\nBOOT", "#bbbbbb"),
        (3, 6.8, "PHASE 1\ntraining (DP=2)", "#bbbbbb"),
        (3, 5.5, "old rank 1 KILLED\n(SIGKILL → zombie)", "#d62728"),
        (3, 4,   "new rank 1\nBOOT (--is-new-rank1)", "#2ca02c"),
        (3, 2.5, "PHASE 3 init\nread phase2_port.txt", "#2ca02c"),
        (3, 1,   "broadcast recv\n+ resume training", "#2ca02c"),
    ]
    rank1_edges = [
        (3, 7.6, 3, 7.2, "init_process_group(P1)", "#bbbbbb"),
        (3, 6.4, 3, 5.9, "training", "#bbbbbb"),
        (3, 5.1, 3, 4.4, "<<process death>>\norchestrator spawns fresh", "#d62728"),
        (3, 3.6, 3, 2.9, "init_process_group(P2)", "#2ca02c"),
        (3, 2.1, 3, 1.4, ".to(cuda:1) + load_state_dict", "#2ca02c"),
    ]
    draw_states(axes[1], "rank 1 — TWO processes: old (killed) + new (fresh empty)",
                 rank1_states, rank1_edges)

    fig.tight_layout()
    fig.savefig(charts_dir / "07_state_machine.png", dpi=140, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    chart_sequence(run_dir, charts_dir)
    chart_data_flow(charts_dir)
    chart_state_machine(charts_dir)
    print(f"wrote diagrams to {charts_dir}")
    for f in sorted(charts_dir.glob("0[5-7]*.png")):
        print(f"  {f.name}")


if __name__ == "__main__":
    main()
