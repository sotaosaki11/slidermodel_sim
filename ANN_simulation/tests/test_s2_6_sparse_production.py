"""
S2.6: 疎結合開始＋構造の追加・削除ありの本番学習（experiments/exp05_neat_sparse.py）。

設計上の期待（ユーザー確認済み）:
1) EXP05_NEAT_DEFAULTS は NEAT_DEFAULTS（exp04 用）を書き換えず、初期結合と構造の追加・削除率だけを
   Hartl et al. (PNAS 2021) および筆頭著者の 2021 年実装（bhartl/NeurEvo）に合わせて差し替える:
     - initial_connection = "partial_direct 0.25"（4×2=8 本のうち 25% = 2 本から開始）
     - conn_add_prob = 0.07, conn_delete_prob = 0.075
     - node_add_prob = 0.025, node_delete_prob = 0.03
     - 活性化関数は全ニューロン tanh_plain = tanh(x) 固定、enabled_mutate_rate = 0.0。
2) 第 0 世代の各個体は 2 本の結合・隠れ 0 個から始まり、個体ごとに異なる入出力ペアが選ばれる。
3) --workers は必須（省略するとエラー）。
4) 出力先は output/exp05_neat_sparse/<日時>/ で、parameters.json に EXP05_NEAT_DEFAULTS が記録され、
   各回の図・最良個体・summary.json が揃う。
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import neat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP05_NEAT_DEFAULTS, NEAT_DEFAULTS
from core.neat_training import build_config_text, count_structure, load_neat_config
from experiments.exp02_neat_learning import run_experiment
from experiments.exp05_neat_sparse import EXP_NAME

# テスト専用: 動作確認のための極小の規模
TEST_POP_SIZE = 12
TEST_GENERATIONS = 2


class TestS26SparseProduction(unittest.TestCase):
    """S2.6（exp05）のゲート."""

    def test_exp05_defaults_preserve_exp04_and_override_confirmed_knobs(self) -> None:
        # exp04 用の NEAT_DEFAULTS はそのまま残っていること
        self.assertEqual(NEAT_DEFAULTS["initial_connection"], "full_direct")
        self.assertEqual(NEAT_DEFAULTS["conn_delete_prob"], 0.0)
        self.assertEqual(NEAT_DEFAULTS["node_delete_prob"], 0.0)

        # exp05 用の確認済み設定
        self.assertEqual(EXP05_NEAT_DEFAULTS["initial_connection"], "partial_direct 0.25")
        self.assertEqual(EXP05_NEAT_DEFAULTS["conn_add_prob"], 0.07)
        self.assertEqual(EXP05_NEAT_DEFAULTS["conn_delete_prob"], 0.075)
        self.assertEqual(EXP05_NEAT_DEFAULTS["node_add_prob"], 0.025)
        self.assertEqual(EXP05_NEAT_DEFAULTS["node_delete_prob"], 0.03)
        self.assertEqual(EXP05_NEAT_DEFAULTS["enabled_mutate_rate"], 0.0)
        self.assertEqual(EXP05_NEAT_DEFAULTS["activation"], "tanh_plain")

        changed = {k for k in NEAT_DEFAULTS if EXP05_NEAT_DEFAULTS[k] != NEAT_DEFAULTS[k]}
        self.assertEqual(
            changed,
            {
                "initial_connection",
                "conn_add_prob",
                "conn_delete_prob",
                "node_add_prob",
                "node_delete_prob",
            },
        )

    def test_initial_genomes_start_with_two_random_connections(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "neat_config.cfg"
            cfg_path.write_text(
                build_config_text(EXP05_NEAT_DEFAULTS, pop_size=20, seed=42),
                encoding="utf-8",
            )
            config = load_neat_config(cfg_path)
            self.assertEqual(config.genome_config.initial_connection, "partial_direct")
            self.assertAlmostEqual(config.genome_config.connection_fraction, 0.25)

            population = neat.Population(config)
            edge_sets = set()
            for genome in population.population.values():
                self.assertEqual(count_structure(genome, config), (2, 0))
                edge_sets.add(frozenset(genome.connections.keys()))
            self.assertGreater(len(edge_sets), 1)

    def test_workers_is_required(self) -> None:
        proc = subprocess.run(
            [sys.executable, "-m", "experiments.exp05_neat_sparse"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--workers", proc.stderr)

    def test_writes_under_exp05_directory_with_exp05_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = run_experiment(
                n_runs=1,
                n_generations=TEST_GENERATIONS,
                pop_size=TEST_POP_SIZE,
                workers=2,
                base_seed=1,
                output_base=tmp,
                exp_name=EXP_NAME,
                neat_settings=EXP05_NEAT_DEFAULTS,
            )
            self.assertEqual(run_dir.parent.name, EXP_NAME)
            for name in (
                "parameters.json",
                "summary.json",
                "run_01/neat_config.cfg",
                "run_01/fitness_history.png",
                "run_01/best_network.png",
                "run_01/best_trajectory.png",
                "run_01/best_genome.pkl",
            ):
                self.assertTrue((run_dir / name).is_file(), name)

            params = json.loads((run_dir / "parameters.json").read_text(encoding="utf-8"))
            self.assertEqual(params["neat"]["initial_connection"], "partial_direct 0.25")
            self.assertEqual(params["neat"]["conn_delete_prob"], 0.075)
            self.assertEqual(params["neat"]["node_delete_prob"], 0.03)


if __name__ == "__main__":
    unittest.main()
