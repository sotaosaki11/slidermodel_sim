"""
S2.4: NEAT 設定の感度確認（experiments/exp03_neat_sensitivity.py, core/neat_plots.plot_sensitivity）。

設計上の期待:
1) 候補の組は δ_t と変異幅（重み・バイアス同じ値）だけを差し替え、他は NEAT_DEFAULTS のまま。
2) 候補は確認済みの 6 通り（δ_t ∈ {3, 8, 15} × 変異幅 ∈ {2.5, 0.5}）、各 5 回 × 100 世代。
3) 比較図の PNG が作られる。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import NEAT_DEFAULTS, NEAT_SENSITIVITY_DEFAULTS
from core.neat_plots import plot_sensitivity
from core.neat_training import GenerationRecord
from experiments.exp03_neat_sensitivity import combo_label, combo_settings


def _record(generation: int, value: float, species: int) -> GenerationRecord:
    return GenerationRecord(generation, value, 0.1, value + 0.1, value - 0.1, 0, 8, 0, species, 0.0)


class TestS24Sensitivity(unittest.TestCase):
    """S2.4 のゲート."""

    def test_candidates_are_the_confirmed_six(self) -> None:
        self.assertEqual(NEAT_SENSITIVITY_DEFAULTS["compat_thresholds"], [3.0, 8.0, 15.0])
        self.assertEqual(NEAT_SENSITIVITY_DEFAULTS["mutate_powers"], [2.5, 0.5])
        self.assertEqual(NEAT_SENSITIVITY_DEFAULTS["n_runs"], 5)
        self.assertEqual(NEAT_SENSITIVITY_DEFAULTS["n_generations"], 100)

    def test_combo_overrides_only_two_knobs(self) -> None:
        settings = combo_settings(8.0, 0.5)
        self.assertEqual(settings["compat_threshold"], 8.0)
        self.assertEqual(settings["weight_mutate_power"], 0.5)
        self.assertEqual(settings["bias_mutate_power"], 0.5)
        changed = {k for k in NEAT_DEFAULTS if settings[k] != NEAT_DEFAULTS[k]}
        self.assertLessEqual(changed, {"compat_threshold", "weight_mutate_power", "bias_mutate_power"})
        self.assertEqual(combo_label(8.0, 0.5), "thr8_pow0.5")

    def test_plot_sensitivity_writes_png(self) -> None:
        histories = {
            "a": [[_record(g, 0.01 * g, 3) for g in range(5)] for _ in range(2)],
            "b": [[_record(g, 0.02 * g, 9) for g in range(5)] for _ in range(2)],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.png"
            plot_sensitivity(histories, path)
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
