"""
exp03: NEAT 設定の感度確認（S2.4）/ Sensitivity of NEAT settings.

【目的 / Purpose】
    S2.4: 種分けの閾値 δ_t と、重み・バイアスの変異幅の組み合わせごとに、短い学習
    （独立 5 回 × 100 世代）を行い、種の数・最大流量・平均流量・最良個体の構造を比べる。
    文献値のない設定を、実測に基づいて決めるための材料を作る。

【構成 / Contents】
    1. combo_settings — 候補の組から NEAT の設定を作る
    2. run_experiment — 全組を回して保存
    3. CLI 入口

【保存物 / Outputs】  output/exp03_neat_sensitivity/<YYYYMMDD_HHMMSS>/
    parameters.json        実行条件
    summary.csv            組・回ごとの最終世代の値と最良個体
    sensitivity.png        組ごとの最大流量・平均流量・種の数（世代ごと）
    <組>/run_XX/history.csv, best_genome.json, fitness_history.png

使い方:
    cd ANN_simulation
    python -m experiments.exp03_neat_sensitivity --seed 100
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import (
    EVAL_DEFAULTS,
    EXP01_DEFAULTS,
    NEAT_DEFAULTS,
    NEAT_SENSITIVITY_DEFAULTS,
    PACKAGE_PHASE,
)
from core.bead import BeadParameters
from core.fitness import FitnessConfig
from core.io_utils import make_run_directory, save_json
from core.neat_plots import plot_fitness_history, plot_sensitivity
from core.neat_training import (
    GenerationRecord,
    GenomeEvaluator,
    build_config_text,
    count_structure,
    genome_summary,
    load_neat_config,
    run_neat,
)
from experiments.exp02_neat_learning import default_worker_count

logger = logging.getLogger(__name__)

EXP_NAME = "exp03_neat_sensitivity"
OUTPUT_BASE = PROJECT_ROOT / "output"

# ==========================================
# 1. 候補の組
# ==========================================


def combo_settings(threshold: float, mutate_power: float) -> dict:
    """NEAT_DEFAULTS の δ_t と変異幅（重み・バイアス）だけを差し替えた設定 / Override two knobs."""
    settings = dict(NEAT_DEFAULTS)
    settings["compat_threshold"] = threshold
    settings["weight_mutate_power"] = mutate_power
    settings["bias_mutate_power"] = mutate_power
    return settings


def combo_label(threshold: float, mutate_power: float) -> str:
    return f"thr{threshold:g}_pow{mutate_power:g}"


# ==========================================
# 2. 実験本体
# ==========================================


def run_experiment(workers: int, base_seed: int, output_base: Path | str = OUTPUT_BASE) -> Path:
    """
    全組 × n_runs 回の短い学習を行い、比較用の表と図を保存する。

    Parameters
    ----------
    workers : int
        並列評価のプロセス数。
    base_seed : int
        乱数種の基準値。i 回目は全組で base_seed + i（対で比べる）。
    output_base : Path or str
        出力ルート。

    Returns
    -------
    Path
        出力ディレクトリ。
    """
    sens = NEAT_SENSITIVITY_DEFAULTS
    n_runs = int(sens["n_runs"])
    n_generations = int(sens["n_generations"])
    pop_size = int(NEAT_DEFAULTS["pop_size"])

    params = BeadParameters.from_dict(EXP01_DEFAULTS)
    fit_config = FitnessConfig.from_T0_units(params, EVAL_DEFAULTS)
    evaluator = GenomeEvaluator(params=params, fit_config=fit_config)

    run_dir = make_run_directory(EXP_NAME, output_base)
    save_json(
        run_dir / "parameters.json",
        {
            "phase": PACKAGE_PHASE,
            "bead": EXP01_DEFAULTS,
            "eval": EVAL_DEFAULTS,
            "neat_base": NEAT_DEFAULTS,
            "sensitivity": sens,
            "pop_size": pop_size,
            "workers": workers,
            "base_seed": base_seed,
        },
    )

    rows: list[dict] = []
    histories: dict[str, list[list[GenerationRecord]]] = {}
    for threshold in sens["compat_thresholds"]:
        for power in sens["mutate_powers"]:
            label = combo_label(threshold, power)
            settings = combo_settings(threshold, power)
            histories[label] = []
            for i in range(n_runs):
                seed = base_seed + i
                sub = run_dir / label / f"run_{i + 1:02d}"
                sub.mkdir(parents=True)
                config_path = sub / "neat_config.cfg"
                config_path.write_text(build_config_text(settings, pop_size, seed), encoding="utf-8")
                config = load_neat_config(config_path)

                logger.info("%s run %d/%d (seed %d)", label, i + 1, n_runs, seed)
                result = run_neat(config, evaluator, n_generations, workers)
                best = result.best_genome
                histories[label].append(result.records)

                with (sub / "history.csv").open("w", newline="", encoding="utf-8") as file:
                    writer = csv.DictWriter(file, fieldnames=list(asdict(result.records[0]).keys()))
                    writer.writeheader()
                    for record in result.records:
                        writer.writerow(asdict(record))
                save_json(sub / "best_genome.json", genome_summary(best, config))
                plot_fitness_history(
                    result.records,
                    result.best_generation,
                    best.fitness,
                    sub / "fitness_history.png",
                    f"{label}, run {i + 1} (seed {seed})",
                )

                last = result.records[-1]
                n_conn, n_hidden = count_structure(best, config)
                species = np.array([r.n_species for r in result.records])
                rows.append(
                    {
                        "combo": label,
                        "compat_threshold": threshold,
                        "mutate_power": power,
                        "run": i + 1,
                        "seed": seed,
                        "best_fitness": float(best.fitness),
                        "best_generation": result.best_generation,
                        "final_mean": last.mean,
                        "final_std": last.std,
                        "final_n_wall": last.n_wall,
                        "species_final": last.n_species,
                        "species_median_last_half": float(np.median(species[len(species) // 2 :])),
                        "best_n_connections": n_conn,
                        "best_n_hidden": n_hidden,
                    }
                )
                logger.info(
                    "%s run %d: best Q %+.4e, final mean %+.4e, species %d",
                    label, i + 1, best.fitness, last.mean, last.n_species,
                )

    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    plot_sensitivity(
        histories,
        run_dir / "sensitivity.png",
        f"S2.4: {n_runs} runs x {n_generations} generations, pop {pop_size} (line: mean over runs, band: min-max)",
    )
    return run_dir


# ==========================================
# 3. CLI
# ==========================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Sensitivity of NEAT settings (S2.4).")
    parser.add_argument("--workers", type=int, default=None, help="Default: cpu_count - 1.")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base random seed. Default: random, recorded in parameters.json.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("core.neat_training").setLevel(logging.WARNING)
    workers = args.workers if args.workers is not None else default_worker_count()
    base_seed = args.seed if args.seed is not None else int(np.random.SeedSequence().entropy % (2**31))
    logger.info("exp03: workers=%d base_seed=%d", workers, base_seed)
    run_dir = run_experiment(workers, base_seed)
    logger.info("done: %s", run_dir)


if __name__ == "__main__":
    main()
