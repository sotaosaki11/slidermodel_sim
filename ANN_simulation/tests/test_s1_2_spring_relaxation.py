"""
S1.2: spring-only relaxation tests.

Checks:
1) Spring force is -k (r - r0) and zero at the root.
2) Bare mobility maps F to γ₀ F.
3) Trajectory returns to the root and matches the analytic exponential.
"""

from __future__ import annotations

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
from core.hydrodynamics import BareStokesMobility
from core.solver import RelaxationConfig, integrate_spring_relaxation


class TestS12SpringRelaxation(unittest.TestCase):
    """S1.2 force, mobility, and relaxation gates."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.params = BeadParameters.from_dict(EXP01_DEFAULTS)
        cls.relax = dict(EXP01_RELAXATION_DEFAULTS)
        cls.r_init = cls.params.root_position + np.array(
            [cls.relax["dx"], cls.relax["dy"], cls.relax["dz"]],
            dtype=np.float64,
        )

    def test_spring_force_at_root_is_zero(self) -> None:
        f = spring_force(self.params.root_position, self.params)
        np.testing.assert_allclose(f, 0.0, atol=1e-15)

    def test_spring_force_formula(self) -> None:
        f = spring_force(self.r_init, self.params)
        expected = -self.params.k * (self.r_init - self.params.root_position)
        np.testing.assert_allclose(f, expected, rtol=0.0, atol=1e-15)

    def test_bare_mobility(self) -> None:
        mobility = BareStokesMobility.from_params(self.params)
        force = np.array([1.0, -2.0, 0.5], dtype=np.float64)
        np.testing.assert_allclose(
            mobility.velocity(force),
            self.params.gamma_0 * force,
            rtol=0.0,
            atol=1e-15,
        )

    def test_returns_to_equilibrium(self) -> None:
        result = integrate_spring_relaxation(
            self.r_init,
            self.params,
            RelaxationConfig(
                t_end=float(self.relax["t_end"]),
                n_eval=int(self.relax["n_eval"]),
            ),
        )
        r_end = result.r[-1]
        # 終端は根元の近く / End near the root.
        self.assertLess(float(np.linalg.norm(r_end - self.params.root_position)), 1e-3)

    def test_matches_analytic_exponential(self) -> None:
        result = integrate_spring_relaxation(
            self.r_init,
            self.params,
            RelaxationConfig(
                t_end=float(self.relax["t_end"]),
                n_eval=int(self.relax["n_eval"]),
            ),
        )
        rate = self.params.gamma_0 * self.params.k
        delta0 = self.r_init - self.params.root_position
        r_analytic = self.params.root_position + delta0 * np.exp(-rate * result.t)[:, None]
        np.testing.assert_allclose(result.r, r_analytic, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
