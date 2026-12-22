"""
S2.5: 本番学習スクリプト（experiments/exp04_neat_production.py）。

設計上の期待:
1) 本番の既定は Hartl と同じ規模（200 個体 × 1000 世代 × 独立 10 回）、δ_t = 8.0、変異幅 2.5（S2.4 の結果）。
2) --workers は必須（省略するとエラー）。
3) 出力先は output/exp04_neat_production/<日時>/ で、各回の図・最良個体・summary.json が揃う。
   （ここでは規模を極端に小さくして確認する。）
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import NEAT_DEFAULTS
from experiments.exp02_neat_learning import run_experiment
from experiments.exp04_neat_production import EXP_NAME

# テスト専用: 動作確認のための極小の規模
TEST_POP_SIZE = 8
TEST_GENERATIONS = 2


class TestS25Production(unittest.TestCase):
    """S2.5 のゲート."""

    def test_defaults_match_confirmed_production_setting(self) -> None:
        self.assertEqual(NEAT_DEFAULTS["pop_size"], 200)
        self.assertEqual(NEAT_DEFAULTS["n_generations"], 1000)
        self.assertEqual(NEAT_DEFAULTS["n_runs"], 10)
        self.assertEqual(NEAT_DEFAULTS["compat_threshold"], 8.0)
        self.assertEqual(NEAT_DEFAULTS["weight_mutate_power"], 2.5)
        self.assertEqual(NEAT_DEFAULTS["bias_mutate_power"], 2.5)
        self.assertEqual(NEAT_DEFAULTS["species_elitism"], 2)

    def test_workers_is_required(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.exp04_neat_production"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--workers", proc.stderr)

    def test_writes_under_exp04_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_experiment(
                n_runs=1,
                n_generations=TEST_GENERATIONS,
                pop_size=TEST_POP_SIZE,
                workers=2,
                base_seed=1,
                output_base=tmp,
                exp_name=EXP_NAME,
            )
            self.assertEqual(run_dir.parent.name, EXP_NAME)
            for name in (
                "parameters.json",
                "summary.json",
                "run_01/fitness_history.png",
                "run_01/best_network.png",
                "run_01/best_trajectory.png",
                "run_01/best_genome.pkl",
            ):
                self.assertTrue((run_dir / name).is_file(), name)


if __name__ == "__main__":
    unittest.main()
