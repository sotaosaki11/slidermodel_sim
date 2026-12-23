"""
exp02: NEAT による 1 ビーズ方策の学習 / NEAT learning of a single-bead policy.

【目的 / Purpose】
    S2.3b: 根元ばね付きの 1 ビーズが、壁の近くで流量 Q（符号付き窓平均）を最大にする
    駆動力の方策（4 入力 2 出力のネットワーク）を NEAT で学習する。

【構成 / Contents】
    1. run_experiment — 独立な学習を n_runs 回行い、結果を保存
    2. CLI 入口

【保存物 / Outputs】  output/exp02_neat_learning/<YYYYMMDD_HHMMSS>/
    parameters.json          実行条件（物理・評価・NEAT の設定、乱数種、workers）
    summary.json             各回の最良個体の適応度
    run_XX/neat_config.cfg   neat-python の設定ファイル（そのまま再現に使える）
    run_XX/history.csv       世代ごとの平均・標準偏差・最大・最小・壁侵入数・構造
    run_XX/fitness_history.png  横軸=世代、縦軸=流量（平均±標準偏差・最大・最良個体）
    run_XX/best_network.png  最良個体のネットワークの形
    run_XX/best_trajectory.png  最良個体の軌道（x–z 面・時系列・駆動力・累積体積）
    run_XX/best_trajectory.csv  同じ軌道の数値（時刻, 位置, 駆動力, 合力, q_x）
    run_XX/best_genome.pkl   最良個体（neat-python のゲノム）
    run_XX/best_genome.json  最良個体の構造（ノードのバイアス、結合の重み）

使い方:
    cd ANN_simulation
    python -m experiments.exp02_neat_learning                    # NEAT_DEFAULTS どおり（10 回 × 1000 世代）
    python -m experiments.exp02_neat_learning --runs 1 --generations 20 --pop-size 30 --workers 4
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import (
    EVAL_DEFAULTS,
    EXP01_DEFAULTS,
    NEAT_DEFAULTS,
    NEAT_OUTPUT_DEFAULTS,
    PACKAGE_PHASE,
)
from core.bead import BeadParameters
from core.fitness import FitnessConfig
from core.flow_rate import instantaneous_q_x
from core.io_utils import make_run_directory, save_json
from core.neat_plots import plot_fitness_history, plot_network, plot_trajectory
from core.neat_training import (
    GenomeEvaluator,
    build_config_text,
    count_structure,
    genome_summary,
    load_neat_config,
    run_neat,
    simulate_genome,
)

logger = logging.getLogger(__name__)

EXP_NAME = "exp02_neat_learning"
OUTPUT_BASE = PROJECT_ROOT / "output"

# ==========================================
# 1. 実験本体
# ==========================================


def default_worker_count(reserve: int = 1) -> int:
    """並列数の既定値 = コア数 - 1（cilia_simulation と同じ）/ cpu_count - reserve."""
    return max(1, (os.cpu_count() or 1) - reserve)


def save_trajectory_csv(path: Path, trajectory, params: BeadParameters) -> None:
    """軌道の数値を CSV に保存する / Save the trajectory (t, r, drive, total force, q_x)."""
    q_x = instantaneous_q_x(trajectory.r[:, 2], trajectory.F[:, 0], params.mu)
    columns = np.column_stack(
        [trajectory.t / params.T_0, trajectory.r, trajectory.F_drive, trajectory.F, q_x]
    )
    header = "t_T0,x,y,z,Fdrive_x,Fdrive_y,Fdrive_z,Ftotal_x,Ftotal_y,Ftotal_z,q_x"
    np.savetxt(path, columns, delimiter=",", header=header, comments="")


def run_experiment(
    n_runs: int,
    n_generations: int,
    pop_size: int,
    workers: int,
    base_seed: int,
    output_base: Path | str = OUTPUT_BASE,
    exp_name: str = EXP_NAME,
    neat_settings: Mapping[str, Any] = NEAT_DEFAULTS,
) -> Path:
    """
    独立な NEAT 学習を n_runs 回行い、グラフと最良個体を保存する。

    Parameters
    ----------
    n_runs : int
        独立な学習の回数。i 回目の乱数種は base_seed + i。
    n_generations : int
        1 回の学習の世代数。
    pop_size : int
        1 世代の個体数。
    workers : int
        並列評価のプロセス数（1 で直列）。
    base_seed : int
        乱数種の基準値。
    output_base : Path or str
        出力ルート。
    exp_name : str
        出力フォルダ名（output/<exp_name>/<日時>/）。本番学習（exp04, exp05）が同じ処理を別名で使う。
    neat_settings : mapping
        NEAT の設定辞書（既定は NEAT_DEFAULTS。exp05 では EXP05_NEAT_DEFAULTS を渡す）。

    Returns
    -------
    Path
        出力ディレクトリ。
    """
    params = BeadParameters.from_dict(EXP01_DEFAULTS)
    fit_config = FitnessConfig.from_T0_units(params, EVAL_DEFAULTS)
    evaluator = GenomeEvaluator(params=params, fit_config=fit_config)

    run_dir = make_run_directory(exp_name, output_base)
    save_json(
        run_dir / "parameters.json",
        {
            "phase": PACKAGE_PHASE,
            "bead": EXP01_DEFAULTS,
            "eval": EVAL_DEFAULTS,
            "fitness_config": asdict(fit_config),
            "neat": dict(neat_settings),
            "output": NEAT_OUTPUT_DEFAULTS,
            "n_runs": n_runs,
            "n_generations": n_generations,
            "pop_size": pop_size,
            "workers": workers,
            "base_seed": base_seed,
        },
    )

    summary: list[dict[str, float | int]] = []
    for i in range(n_runs):
        seed = base_seed + i
        sub = run_dir / f"run_{i + 1:02d}"
        sub.mkdir()
        config_path = sub / "neat_config.cfg"
        config_path.write_text(build_config_text(neat_settings, pop_size, seed), encoding="utf-8")
        config = load_neat_config(config_path)

        logger.info("run %d/%d (seed %d)", i + 1, n_runs, seed)
        result = run_neat(config, evaluator, n_generations, workers)
        best = result.best_genome

        with (sub / "history.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(asdict(result.records[0]).keys()))
            writer.writeheader()
            for record in result.records:
                writer.writerow(asdict(record))
        with (sub / "best_genome.pkl").open("wb") as file:
            pickle.dump(best, file)
        save_json(sub / "best_genome.json", genome_summary(best, config))

        title = f"run {i + 1} (seed {seed}, pop {pop_size})"
        plot_fitness_history(
            result.records, result.best_generation, best.fitness, sub / "fitness_history.png", title
        )
        plot_network(best, config, sub / "best_network.png", f"best individual, {title}")

        trajectory = simulate_genome(best, config, params, fit_config)
        plot_trajectory(
            trajectory,
            params,
            fit_config,
            sub / "best_trajectory.png",
            float(NEAT_OUTPUT_DEFAULTS["trajectory_span_T0"]),
            f"best individual trajectory, {title}, Q = {best.fitness:.3e}",
        )
        save_trajectory_csv(sub / "best_trajectory.csv", trajectory, params)

        n_conn, n_hidden = count_structure(best, config)
        summary.append(
            {
                "run": i + 1,
                "seed": seed,
                "best_fitness": float(best.fitness),
                "best_generation": result.best_generation,
                "n_connections": n_conn,
                "n_hidden": n_hidden,
            }
        )
        logger.info("run %d best Q = %+.4e (gen %d)", i + 1, best.fitness, result.best_generation)

    save_json(run_dir / "summary.json", {"runs": summary})
    return run_dir


# ==========================================
# 2. CLI
# ==========================================


def main() -> None:
    parser = argparse.ArgumentParser(description="NEAT learning of a single-bead policy.")
    parser.add_argument("--runs", type=int, default=int(NEAT_DEFAULTS["n_runs"]))
    parser.add_argument("--generations", type=int, default=int(NEAT_DEFAULTS["n_generations"]))
    parser.add_argument("--pop-size", type=int, default=int(NEAT_DEFAULTS["pop_size"]))
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Parallel worker count. Default: cpu_count - 1. Use 1 for serial.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base random seed (run i uses seed + i). Default: random, recorded in parameters.json.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    workers = args.workers if args.workers is not None else default_worker_count()
    base_seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    logger.info(
        "exp02: runs=%d generations=%d pop=%d workers=%d base_seed=%d",
        args.runs,
        args.generations,
        args.pop_size,
        workers,
        base_seed,
    )
    run_dir = run_experiment(args.runs, args.generations, args.pop_size, workers, base_seed)
    logger.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
