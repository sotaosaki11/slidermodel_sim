"""
S1.1: BeadParameters validation tests.

Checks:
1) EXP01_DEFAULTS builds a valid BeadParameters.
2) Default root height matches h and lies above the wall.
3) Non-physical values raise ValueError.
4) gamma_0 matches 1/(6 π μ a).
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP01_DEFAULTS
from core.bead import BeadParameters, validate_bead_parameters


class TestS11BeadParameters(unittest.TestCase):
    """S1.1 geometry and parameter gates."""

    def test_from_defaults(self) -> None:
        params = BeadParameters.from_dict(EXP01_DEFAULTS)
        self.assertGreater(params.h, params.a)
        self.assertEqual(params.r0_z, params.h)

    def test_root_position(self) -> None:
        params = BeadParameters.from_dict(EXP01_DEFAULTS)
        root = params.root_position
        self.assertEqual(root.shape, (3,))
        self.assertEqual(float(root[0]), params.r0_x)
        self.assertEqual(float(root[1]), params.r0_y)
        self.assertEqual(float(root[2]), params.r0_z)

    def test_rejects_non_physical(self) -> None:
        base = dict(EXP01_DEFAULTS)
        cases = [
            {"a": 0.0},
            {"a": -0.1},
            {"mu": 0.0},
            {"k": -1.0},
            {"h": 0.01},  # h <= a (a=0.05)
            {"r0_z": 0.01},  # r0_z <= a
        ]
        for override in cases:
            with self.subTest(override=override):
                bad = dict(base)
                bad.update(override)
                with self.assertRaises(ValueError):
                    BeadParameters.from_dict(bad)

    def test_gamma_0_formula(self) -> None:
        params = BeadParameters.from_dict(EXP01_DEFAULTS)
        expected = 1.0 / (6.0 * math.pi * params.mu * params.a)
        self.assertAlmostEqual(params.gamma_0, expected, places=12)

    def test_validate_roundtrip(self) -> None:
        params = BeadParameters.from_dict(EXP01_DEFAULTS)
        validate_bead_parameters(params)  # must not raise


if __name__ == "__main__":
    unittest.main()
