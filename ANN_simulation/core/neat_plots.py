"""
NEAT 学習結果の作図 / Plots for NEAT learning results.

【目的 / Purpose】
    S2.3b: 学習の出力グラフを作る。
      (1) 横軸=世代、縦軸=流量（適応度）。全個体の平均と ±1 標準偏差、各世代の最大、
          全世代を通じた最良個体を示す。
      (2) 最良個体のネットワークの形（結合の符号と大きさ、バイアス）。
      (3) 最良個体の軌道（周回の形、時間変化、駆動力、累積体積）。

【構成 / Contents】
    1. plot_fitness_history — 平均・標準偏差・最大・最良個体
    2. plot_network — 最良個体のネットワーク図
    3. plot_trajectory — 最良個体の軌道（x–z 面、時系列、駆動力、累積体積）
    4. plot_sensitivity — S2.4 の設定比較（最大流量・平均流量・種の数）

【メモ / Notes】
    - pyplot を使わず Figure を直接作る（バックエンドや画面に依存しない）。
    - ラベルは英語（フォント環境に依存しないため）。
    - 縦軸の流量 Q はシミュレーション単位（a, μ, k, h を既定値にした無次元の値）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import neat
import numpy as np
from matplotlib.figure import Figure

from core.bead import BeadParameters
from core.closed_loop import ClosedLoopResult
from core.fitness import FitnessConfig, cumulative_volume
from core.flow_rate import instantaneous_q_x
from core.neat_training import GenerationRecord, count_structure, effective_structure

# 入力・出力ノードの表示名（core/network_policy.py の並びと一致させる）。
INPUT_LABELS = {
    -1: r"$d_x/\Gamma$",
    -2: r"$d_z/\Gamma$",
    -3: r"$v_x/(\Gamma/T_0)$",
    -4: r"$v_z/(\Gamma/T_0)$",
}
OUTPUT_LABELS = {0: r"$F_x/F_{\max}$", 1: r"$F_z/F_{\max}$"}

POSITIVE_COLOR = "tab:red"
NEGATIVE_COLOR = "tab:blue"


# ==========================================
# 1. 学習曲線
# ==========================================


def plot_fitness_history(
    records: Sequence[GenerationRecord],
    best_generation: int,
    best_fitness: float,
    path: Path | str,
    title: str = "",
) -> None:
    """
    世代 vs 流量のグラフを保存する / Save fitness-vs-generation plot.

    Parameters
    ----------
    records : sequence of GenerationRecord
        世代ごとの統計。
    best_generation : int
        最良個体が最初に現れた世代。
    best_fitness : float
        最良個体の適応度（流量 Q）。
    path : Path or str
        保存先（PNG）。
    title : str
        図の題。
    """
    gen = np.array([r.generation for r in records])
    mean = np.array([r.mean for r in records])
    std = np.array([r.std for r in records])
    best_of_gen = np.array([r.max for r in records])

    fig = Figure(figsize=(8.0, 4.8))
    ax = fig.add_subplot(1, 1, 1)
    ax.fill_between(gen, mean - std, mean + std, color="0.8", label=r"mean $\pm$ 1 std")
    ax.plot(gen, mean, color="k", lw=1.2, label="mean (all individuals)")
    ax.plot(gen, best_of_gen, color="tab:blue", lw=1.2, label="best of generation")
    ax.plot(
        [best_generation],
        [best_fitness],
        marker="*",
        ms=14,
        color="tab:red",
        ls="none",
        label=f"best individual (gen {best_generation}, Q = {best_fitness:.3e})",
    )
    ax.set_xlabel("NEAT generation")
    ax.set_ylabel("flow Q (windowed mean, simulation units)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=150)


# ==========================================
# 2. ネットワーク図
# ==========================================


def _node_depths(
    hidden: list[int],
    connections: list[tuple[int, int]],
    config: neat.Config,
) -> dict[int, int]:
    """入力からの最長経路で各ノードの深さ（列）を決める / Column index per node."""
    input_keys = list(config.genome_config.input_keys)
    output_keys = list(config.genome_config.output_keys)
    depth: dict[int, int] = {key: 0 for key in input_keys}
    # フィードフォワードなので、ノード数回の緩和で最長経路に収束する。
    for _ in range(len(hidden) + 1):
        for src, dst in connections:
            if src in depth and dst in hidden:
                depth[dst] = max(depth.get(dst, 0), depth[src] + 1)
    max_hidden = max((depth.get(key, 1) for key in hidden), default=0)
    for key in hidden:
        depth.setdefault(key, 1)
    for key in output_keys:
        depth[key] = max_hidden + 1
    return depth


def plot_network(
    genome: neat.DefaultGenome,
    config: neat.Config,
    path: Path | str,
    title: str = "",
) -> None:
    """
    ネットワークの形を保存する / Save a drawing of the network.

    赤=正の重み、青=負の重み、線の太さ=|重み|。出力に効く結合だけを描く。
    遺伝子に残っていても、無効な結合や出力へ届かない隠れニューロンは描かない
    （core.neat_training.effective_structure）。
    出力・隠れニューロンの下にバイアスを書く。結合の途中に重みを書く。

    Parameters
    ----------
    genome : neat.DefaultGenome
        描く個体。
    config : neat.Config
        学習に使った設定（入出力ノードのキーを得る）。
    path : Path or str
        保存先（PNG）。
    title : str
        図の題。
    """
    input_keys = list(config.genome_config.input_keys)
    output_keys = list(config.genome_config.output_keys)
    hidden, effective = effective_structure(genome, config)
    depth = _node_depths(hidden, effective, config)
    n_columns = max(depth.values()) + 1

    columns: dict[int, list[int]] = {}
    for key, col in depth.items():
        columns.setdefault(col, []).append(key)
    position: dict[int, tuple[float, float]] = {}
    for col, keys in columns.items():
        keys = sorted(keys, reverse=True) if col == 0 else sorted(keys)
        for row, key in enumerate(keys):
            y = 1.0 - (row + 0.5) / len(keys)
            position[key] = (col / max(n_columns - 1, 1), y)

    enabled = {k: genome.connections[k] for k in effective}
    max_weight = max((abs(c.weight) for c in enabled.values()), default=1.0)

    fig = Figure(figsize=(3.0 + 2.2 * n_columns, 4.8))
    ax = fig.add_subplot(1, 1, 1)
    # 重みの数字が重ならないよう、結合ごとに書く位置（辺上の割合）をずらす。
    # Stagger weight labels along edges so that they do not overlap.
    n_edges = max(len(enabled), 1)
    for index, ((src, dst), conn) in enumerate(sorted(enabled.items())):
        frac = 0.2 + 0.6 * index / n_edges
        x0, y0 = position[src]
        x1, y1 = position[dst]
        color = POSITIVE_COLOR if conn.weight > 0 else NEGATIVE_COLOR
        ax.plot(
            [x0, x1], [y0, y1], color=color, lw=0.5 + 4.0 * abs(conn.weight) / max_weight, alpha=0.75, zorder=1
        )
        ax.text(
            x0 + frac * (x1 - x0),
            y0 + frac * (y1 - y0),
            f"{conn.weight:+.2f}",
            fontsize=7,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8},
            zorder=3,
        )

    for key, (x, y) in position.items():
        is_input = key in input_keys
        is_output = key in output_keys
        face = "0.9" if is_input else ("gold" if is_output else "lightgreen")
        ax.scatter([x], [y], s=900, c=face, edgecolors="k", zorder=2)
        if is_input:
            ax.text(x - 0.07, y, INPUT_LABELS.get(key, str(key)), ha="right", va="center", fontsize=9)
        elif is_output:
            ax.text(x + 0.07, y, OUTPUT_LABELS.get(key, str(key)), ha="left", va="center", fontsize=9)
            ax.text(x, y - 0.07, f"b={genome.nodes[key].bias:+.2f}", ha="center", va="top", fontsize=7)
        else:
            ax.text(x, y, f"h{key}", ha="center", va="center", fontsize=8)
            ax.text(x, y - 0.07, f"b={genome.nodes[key].bias:+.2f}", ha="center", va="top", fontsize=7)

    n_conn, n_hidden = count_structure(genome, config)
    ax.set_title(f"{title}\nconnections: {n_conn}, hidden neurons: {n_hidden}, all neurons tanh")
    ax.set_xlim(-0.45, 1.45)
    ax.set_ylim(-0.1, 1.05)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(Path(path), dpi=150)


# ==========================================
# 3. 最良個体の軌道
# ==========================================


def plot_trajectory(
    result: ClosedLoopResult,
    params: BeadParameters,
    fit_config: FitnessConfig,
    path: Path | str,
    span_T0: float,
    title: str = "",
) -> None:
    """
    最良個体の軌道を保存する / Save the trajectory of the best individual.

    パネル:
      (a) x–z 面の軌道。灰色=助走 T_w、青=評価窓、赤い矢印=運動の向き、破線=壁（z = a）。
      (b) 根元から見た位置 d_x, d_z の時間変化（t = 0 から span_T0 まで）。
      (c) 駆動力 F_x, F_z の時間変化（同じ時間幅）。破線は ±F_max。
      (d) 累積体積 V(t)。評価窓を網掛けし、窓の傾き = 適応度 Q を破線で示す。

    Parameters
    ----------
    result : ClosedLoopResult
        simulate_genome の戻り値。
    params : BeadParameters
        根元位置・a・T_0 を使う。
    fit_config : FitnessConfig
        評価窓（T_w, T_eval）と F_max。
    path : Path or str
        保存先（PNG）。
    span_T0 : float
        時系列パネル (b)(c) の表示幅 [T_0]。
    title : str
        図の題。
    """
    t0 = params.T_0
    t = result.t
    t_T0 = t / t0
    d = result.r - params.root_position
    q_x = instantaneous_q_x(result.r[:, 2], result.F[:, 0], params.mu)
    volume = cumulative_volume(t, q_x)
    t_w, t_end = fit_config.T_warm, fit_config.t_total
    q_window = float(
        (np.interp(t_end, t, volume) - np.interp(t_w, t, volume)) / (t_end - t_w)
    )

    fig = Figure(figsize=(11.0, 8.0))
    ax_orbit, ax_pos, ax_force, ax_vol = (fig.add_subplot(2, 2, i) for i in (1, 2, 3, 4))

    # (a) x–z 面の軌道。周期運動は同じ道を重ねて通るので、評価窓は 1 本の線で描き、
    # 向きは助走後の最初の約 1.5 周りぶん（span_T0 の 1/3 まで）に矢印で示す。
    warm = t <= t_w
    win = ~warm
    ax_orbit.plot(result.r[warm, 0], result.r[warm, 2], color="0.6", lw=1.0, label="warm-up")
    ax_orbit.plot(
        result.r[win, 0], result.r[win, 2], color="tab:blue", lw=1.2, alpha=0.7, label="evaluation window"
    )
    arrow_idx = np.flatnonzero(win & (t_T0 <= t_w / t0 + span_T0 / 3.0))
    arrow_idx = arrow_idx[:: max(len(arrow_idx) // 14, 1)]
    arrow_idx = arrow_idx[arrow_idx + 1 < len(t)]
    ax_orbit.quiver(
        result.r[arrow_idx, 0],
        result.r[arrow_idx, 2],
        result.r[arrow_idx + 1, 0] - result.r[arrow_idx, 0],
        result.r[arrow_idx + 1, 2] - result.r[arrow_idx, 2],
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="tab:red",
        width=0.004,
        headwidth=6,
        label="direction of motion",
    )
    ax_orbit.plot(*params.root_position[[0, 2]], marker="x", color="k", ms=9, ls="none", label="root")
    ax_orbit.axhline(params.a, color="k", ls="--", lw=0.8, label="wall (z = a)")
    ax_orbit.set_xlabel("x")
    ax_orbit.set_ylabel("z")
    ax_orbit.set_title("(a) orbit in the x-z plane")
    ax_orbit.legend(fontsize=7, loc="center")

    # (b)(c) 時系列
    shown = t_T0 <= span_T0
    ax_pos.plot(t_T0[shown], d[shown, 0], label=r"$d_x$")
    ax_pos.plot(t_T0[shown], d[shown, 2], label=r"$d_z$")
    ax_pos.axvline(t_w / t0, color="0.5", ls=":", lw=0.8)
    ax_pos.set_xlabel(r"$t/T_0$")
    ax_pos.set_ylabel("position from the root")
    ax_pos.set_title("(b) position from the root")
    ax_pos.legend(fontsize=8)

    ax_force.plot(t_T0[shown], result.F_drive[shown, 0], label=r"$F_x$")
    ax_force.plot(t_T0[shown], result.F_drive[shown, 2], label=r"$F_z$")
    for sign in (1.0, -1.0):
        ax_force.axhline(sign * fit_config.F_max, color="k", ls="--", lw=0.6)
    ax_force.set_xlabel(r"$t/T_0$")
    ax_force.set_ylabel("drive force")
    ax_force.set_title(r"(c) drive force (dashed: $\pm F_{\max}$)")
    ax_force.legend(fontsize=8)

    # (d) 累積体積
    ax_vol.plot(t_T0, volume, color="tab:blue", label="V(t)")
    ax_vol.axvspan(t_w / t0, t_end / t0, color="0.9", label="evaluation window")
    v_w = float(np.interp(t_w, t, volume))
    ax_vol.plot(
        [t_w / t0, t_end / t0],
        [v_w, v_w + q_window * (t_end - t_w)],
        color="tab:red",
        ls="--",
        label=f"slope = Q = {q_window:.3e}",
    )
    ax_vol.set_xlabel(r"$t/T_0$")
    ax_vol.set_ylabel(r"cumulative volume $V(t)=\int q_x\,dt$")
    ax_vol.set_title("(d) cumulative pumped volume")
    ax_vol.legend(fontsize=8, loc="upper left")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=150)


# ==========================================
# 4. 設定の比較（S2.4）
# ==========================================


def plot_sensitivity(
    histories: dict[str, list[list[GenerationRecord]]],
    path: Path | str,
    title: str = "",
) -> None:
    """
    設定ごとの学習経過を比べる図を保存する / Compare learning curves across settings.

    パネル（横軸はいずれも世代。線は独立 n 回の平均、帯は n 回の最小〜最大）:
      (a) 各世代の最大流量、(b) 全個体の平均流量、(c) 種の数。

    Parameters
    ----------
    histories : dict
        設定の名前 → 各回の世代ごとの記録のリスト。
    path : Path or str
        保存先（PNG）。
    title : str
        図の題。
    """
    fig = Figure(figsize=(15.0, 4.8))
    axes = [fig.add_subplot(1, 3, i) for i in (1, 2, 3)]
    keys = (("max", "(a) best of generation: flow Q"), ("mean", "(b) population mean: flow Q"),
            ("n_species", "(c) number of species"))
    for label, runs in histories.items():
        gen = np.array([r.generation for r in runs[0]])
        for ax, (attr, _) in zip(axes, keys):
            values = np.array([[getattr(r, attr) for r in run] for run in runs], dtype=np.float64)
            line = ax.plot(gen, values.mean(axis=0), lw=1.3, label=label)[0]
            ax.fill_between(gen, values.min(axis=0), values.max(axis=0), color=line.get_color(), alpha=0.12)
    for ax, (_, subtitle) in zip(axes, keys):
        ax.set_xlabel("NEAT generation")
        ax.set_title(subtitle)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("flow Q (simulation units)")
    axes[2].set_ylabel("species")
    axes[2].legend(fontsize=7, loc="upper left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(Path(path), dpi=150)
