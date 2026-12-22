"""
exp04: NEAT 本番学習 / Production NEAT learning (S2.5).

【目的 / Purpose】
    S2.5: S2.4 で確定した設定（NEAT_DEFAULTS: δ_t = 8.0、変異幅 2.5）で、Hartl et al. と同じ規模
    （200 個体 × 1000 世代 × 独立 10 回）の本番学習を行い、各回の学習曲線・最良個体の
    ネットワーク図・軌道を保存する。処理本体は exp02_neat_learning.run_experiment と同じで、
    出力先だけが output/exp04_neat_production/<日時>/ になる。

【exp02 との違い / Difference from exp02】
    --workers を必須にした（長時間計算が、共有サーバーのコアを意図せず使い切らないように）。

【保存物 / Outputs】  exp02 と同じ（output/exp04_neat_production/<YYYYMMDD_HHMMSS>/）
    parameters.json, summary.json, run_XX/{neat_config.cfg, history.csv, fitness_history.png,
    best_network.png, best_trajectory.png, best_trajectory.csv, best_genome.pkl, best_genome.json}

使い方（サーバー上の tmux の中で）:
    cd ANN_simulation
    python3 -m experiments.exp04_neat_production --workers 60 --seed 100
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

from config.default_params import NEAT_DEFAULTS
from experiments.exp02_neat_learning import run_experiment

logger = logging.getLogger(__name__)

EXP_NAME = "exp04_neat_production"


def main() -> None:
    parser = argparse.ArgumentParser(description="Production NEAT learning (S2.5).")
    parser.add_argument(
        "--workers",
        type=int,
        required=True,
        help="Parallel worker count (required). 1 run alone on the server: 30-60.",
    )
    parser.add_argument("--runs", type=int, default=int(NEAT_DEFAULTS["n_runs"]))
    parser.add_argument("--generations", type=int, default=int(NEAT_DEFAULTS["n_generations"]))
    parser.add_argument("--pop-size", type=int, default=int(NEAT_DEFAULTS["pop_size"]))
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
        "exp04: runs=%d generations=%d pop=%d workers=%d base_seed=%d",
        args.runs,
        args.generations,
        args.pop_size,
        args.workers,
        base_seed,
    )
    run_dir = run_experiment(
        args.runs, args.generations, args.pop_size, args.workers, base_seed, exp_name=EXP_NAME
    )
    logger.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
