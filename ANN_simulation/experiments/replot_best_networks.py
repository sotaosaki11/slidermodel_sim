"""
保存済みの最良個体から、ネットワーク図 best_network.png を描き直す / Redraw best_network.png.

【目的 / Purpose】
    ネットワーク図の描き方を変えたとき（例: 出力に効かない隠れニューロンを描かない）に、
    すでにある学習結果の図を、学習をやり直さずに最新の描き方へ差し替える。
    run_XX/best_genome.pkl と run_XX/neat_config.cfg だけを使う（学習結果は変えない）。

【構成 / Contents】
    1. replot_run_dir — 1 つの実行フォルダ（日時フォルダ）の全 run_XX を描き直す
    2. CLI 入口

使い方:
    cd ANN_simulation
    python -m experiments.replot_best_networks output/exp04_neat_production/20261222_152849
    python -m experiments.replot_best_networks output/exp02_neat_learning/*     # 複数も可
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.neat_plots import plot_network
from core.neat_training import load_neat_config

logger = logging.getLogger(__name__)


def replot_run_dir(run_dir: Path | str) -> list[Path]:
    """
    run_dir 内の run_XX/best_network.png を描き直す。

    題は学習時と同じ形（best individual, run i (seed s, pop n)）に戻す。

    Parameters
    ----------
    run_dir : Path or str
        output/<exp>/<日時>/。

    Returns
    -------
    list of Path
        描き直した PNG。
    """
    written: list[Path] = []
    for sub in sorted(Path(run_dir).glob("run_*")):
        config_path = sub / "neat_config.cfg"
        genome_path = sub / "best_genome.pkl"
        if not (config_path.is_file() and genome_path.is_file()):
            continue
        config = load_neat_config(config_path)
        with genome_path.open("rb") as file:
            genome = pickle.load(file)
        index = int(sub.name.split("_")[1])
        title = f"best individual, run {index} (seed {config.seed}, pop {config.pop_size})"
        target = sub / "best_network.png"
        plot_network(genome, config, target, title)
        written.append(target)
        logger.info("redrawn: %s", target)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Redraw best_network.png from saved genomes.")
    parser.add_argument("run_dirs", nargs="+", help="output/<exp>/<timestamp> folders")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    total = sum(len(replot_run_dir(d)) for d in args.run_dirs)
    logger.info("done: %d figures", total)


if __name__ == "__main__":
    main()
