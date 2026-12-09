"""
S1.3: wall self-mobility tests.

Checks:
1) Ported wall_reflection_mobility matches cilia_simulation (same inputs).
2) M_aa structure and height dependence.
3) Same force → smaller |v| nearer the wall.
4) Wall relaxation stays above the wall and reaches the root slower than bare.
"""

from __future__ import annotations

import importlib
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_params import EXP01_DEFAULTS, EXP01_RELAXATION_DEFAULTS
from core.bead import BeadParameters
from core.force import spring_force
from core.hydrodynamics import BareStokesMobility, WallSelfMobility, wall_reflection_mobility
from core.solver import RelaxationConfig, integrate_spring_relaxation


def _cilia_wall_reflection_mobility(z: float, *, mu: float, a: float) -> np.ndarray:
    """
    Load cilia's wall_reflection_mobility without leaving ANN's core shadowed.

    Temporarily parks ANN `core*` modules, imports from cilia_simulation, then restores.
    """
    cilia_root = PROJECT_ROOT.parent / "cilia_simulation"
    parked = {
        name: sys.modules.pop(name)
        for name in list(sys.modules)
        if name == "core" or name.startswith("core.")
    }
    sys.path.insert(0, str(cilia_root))
    try:
        cilia_hydro = importlib.import_module("core.hydrodynamics")
        return cilia_hydro.wall_reflection_mobility(z, mu=mu, a=a)
    finally:
        sys.path.remove(str(cilia_root))
        for name in list(sys.modules):
            if name == "core" or name.startswith("core."):
                del sys.modules[name]
        sys.modules.update(parked)


class TestS13WallMobility(unittest.TestCase):
    """S1.3 wall self-mobility gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.relax = dict(EXP01_RELAXATION_DEFAULTS)

    def test_matches_cilia_implementation(self) -> None:
        mu, a, z = self.params.mu, self.params.a, 0.8
        ours = wall_reflection_mobility(z, mu=mu, a=a)
        theirs = _cilia_wall_reflection_mobility(z, mu=mu, a=a)
        np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=1e-15)

    def test_m_hat_diagonal_structure(self) -> None:
        m_hat = wall_reflection_mobility(1.0, mu=1.0, a=0.05)
        self.assertEqual(m_hat.shape, (3, 3))
        self.assertAlmostEqual(m_hat[0, 0], m_hat[1, 1])
        self.assertAlmostEqual(m_hat[0, 1], 0.0)
        self.assertAlmostEqual(m_hat[0, 2], 0.0)
        self.assertLess(m_hat[2, 2], m_hat[0, 0])

    def test_correction_stronger_near_wall(self) -> None:
        near = wall_reflection_mobility(0.5, mu=1.0, a=0.05)
        far = wall_reflection_mobility(2.0, mu=1.0, a=0.05)
        self.assertGreater(np.max(np.abs(near)), np.max(np.abs(far)))

    def test_same_force_slower_near_wall(self) -> None:
        mobility = WallSelfMobility.from_params(self.params)
        force = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        v_low = mobility.velocity(force, position=[0.0, 0.0, 0.3])
        v_high = mobility.velocity(force, position=[0.0, 0.0, 2.0])
        self.assertLess(float(np.linalg.norm(v_low)), float(np.linalg.norm(v_high)))

    def test_wall_mobility_slower_than_bare(self) -> None:
        r = self.params.root_position
        force = spring_force(r + np.array([0.2, 0.0, 0.0]), self.params)
        bare = BareStokesMobility.from_params(self.params).velocity(force, position=r)
        wall = WallSelfMobility.from_params(self.params).velocity(force, position=r)
        self.assertLess(float(np.linalg.norm(wall)), float(np.linalg.norm(bare)))

    def test_wall_relaxation_stays_above_wall_and_returns(self) -> None:
        r_init = self.params.root_position + np.array(
            [self.relax["dx"], self.relax["dy"], self.relax["dz"]],
            dtype=np.float64,
        )
        result = integrate_spring_relaxation(
            r_init,
            self.params,
            RelaxationConfig(
                t_end=float(self.relax["t_end"]),
                n_eval=int(self.relax["n_eval"]),
                mobility="wall",
            ),
        )
        self.assertTrue(np.all(result.r[:, 2] > self.params.a))
        self.assertLess(
            float(np.linalg.norm(result.r[-1] - self.params.root_position)),
            1e-2,
        )

    def test_wall_relaxation_slower_than_bare(self) -> None:
        r_init = self.params.root_position + np.array([0.2, 0.0, 0.0], dtype=np.float64)
        t_end = 2.0
        bare = integrate_spring_relaxation(
            r_init,
            self.params,
            RelaxationConfig(t_end=t_end, n_eval=101, mobility="bare"),
        )
        wall = integrate_spring_relaxation(
            r_init,
            self.params,
            RelaxationConfig(t_end=t_end, n_eval=101, mobility="wall"),
        )
        dist_bare = float(np.linalg.norm(bare.r[-1] - self.params.root_position))
        dist_wall = float(np.linalg.norm(wall.r[-1] - self.params.root_position))
        # 同じ時刻では壁ありの方が根元から遠い（緩和が遅い）
        self.assertGreater(dist_wall, dist_bare)


if __name__ == "__main__":
    unittest.main()
