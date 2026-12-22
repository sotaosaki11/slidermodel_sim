"""
exp05: 疎結合開始＋構造の追加・削除ありの NEAT 本番学習 / Sparse-start NEAT production (S2.6).

【目的 / Purpose】
    exp04（全結合 8 本から開始・削除なし）の結果を残したまま、Hartl et al. (PNAS 2021) の方針
    （疎な初期結合から始め、結合・ノードの追加と削除の両方で最小構造を探す）に合わせて
    本番規模（200 個体 × 1000 世代 × 独立 10 回）の学習を行う。

【exp04 との違い / Difference from exp04】
    EXP05_NEAT_DEFAULTS を使用（ユーザー確認済み）:
      - initial_connection: "full_direct" → "partial_direct 0.25"（各個体ランダムな 2/8 本から開始）
      - 構造の追加・削除率（Hartl 2021 コード bhartl/NeurEvo の既定値）:
          conn_add_prob = 0.07, conn_delete_prob = 0.075
          node_add_prob = 0.025, node_delete_prob = 0.03
      - 活性化関数は全ニューロン tanh_plain = tanh(x) 固定（enabled_mutate_rate = 0.0 も維持）
    それ以外（物理・適応度・規模 200×1000×10・δ_t = 8.0・変異幅 2.5・species_elitism = 2）は exp04 と同じ。

【保存物 / Outputs】  output/exp05_neat_sparse/<YYYYMMDD_HHMMSS>/
    parameters.json, summary.json, run_XX/{neat_config.cfg, history.csv, fitness_history.png,
    best_network.png, best_trajectory.png, best_trajectory.csv, best_genome.pkl, best_genome.json}

使い方（サーバー上の tmux の中で）:
    cd ANN_simulation
    python3 -m experiments.exp05_neat_sparse --workers 60 --seed 100
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP05_NEAT_DEFAULTS
from experiments.exp02_neat_learning import run_experiment

logger = logging.getLogger(__name__)

EXP_NAME = "exp05_neat_sparse"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sparse-start NEAT production learning (exp05).")
    parser.add_argument(
        "--workers",
        type=int,
        required=True,
        help="Parallel worker count (required). 1 run alone on the server: 30-60.",
    )
    parser.add_argument("--runs", type=int, default=int(EXP05_NEAT_DEFAULTS["n_runs"]))
    parser.add_argument("--generations", type=int, default=int(EXP05_NEAT_DEFAULTS["n_generations"]))
    parser.add_argument("--pop-size", type=int, default=int(EXP05_NEAT_DEFAULTS["pop_size"]))
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base random seed (run i uses seed + i). Default: random, recorded in parameters.json.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base_seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    logger.info(
        "exp05: runs=%d generations=%d pop=%d workers=%d base_seed=%d",
        args.runs,
        args.generations,
        args.pop_size,
        args.workers,
        base_seed,
    )
    run_dir = run_experiment(
        args.runs,
        args.generations,
        args.pop_size,
        args.workers,
        base_seed,
        exp_name=EXP_NAME,
        neat_settings=EXP05_NEAT_DEFAULTS,
    )
    logger.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
