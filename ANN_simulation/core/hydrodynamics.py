"""
移動度（力→速度） / Mobility (force to velocity).

【目的 / Purpose】
    S1.2: 壁なしスカラー自己移動度 γ₀。
    S1.3: 壁 z=0 の自己移動度 M_aa = γ₀ (I + M̂)。
    多体交差項は M3 で足す。

【構成 / Contents】
    1. BareStokesMobility — v = γ₀ F
    2. wall_reflection_mobility — 壁反射寄与 M̂（cilia から移植）
    3. WallSelfMobility — v = M_aa(r) F

【理論対応 / Theory mapping】
    - Stokes: γ₀ = 1/(6π μ a)
    - 壁自己項: 論文式(2.51)(2.52)
    - 流用元: cilia_simulation/core/hydrodynamics.py::wall_reflection_mobility
      （両パッケージが `core` を使うため live import せず、純関数を同一式で移植）
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from core.bead import BeadParameters

# ==========================================
# 1. 壁なし自己移動度
# ==========================================


@dataclass(frozen=True)
class BareStokesMobility:
    """
    壁なし Stokes 自己移動度 / Bare Stokes self-mobility.

    Attributes
    ----------
    gamma_0 : float
        スカラー移動度 γ₀。
    """

    gamma_0: float

    @classmethod
    def from_params(cls, params: BeadParameters) -> BareStokesMobility:
        """BeadParameters から γ₀ を取る / Build from bead parameters."""
        return cls(gamma_0=params.gamma_0)

    def velocity(
        self,
        force: ArrayLike,
        position: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """
        力から速度を返す / Map force to velocity.

        Parameters
        ----------
        force : array_like, shape (3,)
            ビーズに働く合力。
        position : array_like, optional
            未使用（WallSelfMobility とシグネチャを揃える）。

        Returns
        -------
        ndarray, shape (3,)
            v = γ₀ F。
        """
        del position
        f = np.asarray(force, dtype=np.float64).reshape(3)
        return self.gamma_0 * f


# ==========================================
# 2. 壁反射寄与（cilia から移植）
# ==========================================


def wall_reflection_mobility(
    z: float,
    *,
    mu: float,
    a: float,
) -> NDArray[np.float64]:
    """
    壁 z=0 に対する自己移動度の反射寄与 M̂ を返す / Wall self-mobility correction.

    cilia_simulation.core.hydrodynamics.wall_reflection_mobility と同一式
    （論文 Eq.(2.51)(2.52)）。正味の自己モビリティは

        M_aa = γ₀ (I + M̂),  γ₀ = 1/(6π μ a),  h = z/a。

    Parameters
    ----------
    z : float
        ビーズ中心の高さ（z > 0）。
    mu : float
        粘性率。
    a : float
        ビーズ半径。

    Returns
    -------
    ndarray, shape (3, 3)
        無次元反射寄与 M̂。
    """
    if z <= 0.0:
        raise ValueError("z must be positive for wall reflection mobility.")
    if mu <= 0.0:
        raise ValueError("mu must be positive.")
    if a <= 0.0:
        raise ValueError("a must be positive.")

    h = z / a
    h_inv = 1.0 / h
    h_inv3 = h_inv**3
    h_inv5 = h_inv**5

    coeff_tangent = -(1.0 / 16.0) * (9.0 * h_inv - 2.0 * h_inv3 + h_inv5)
    coeff_normal = -(1.0 / 8.0) * (9.0 * h_inv - 4.0 * h_inv3 + h_inv5)

    m_hat = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            if i == 2 and j == 2:
                m_hat[i, j] = coeff_normal
            elif i != 2 and j != 2:
                m_hat[i, j] = coeff_tangent if i == j else 0.0
    return m_hat


# ==========================================
# 3. 壁あり自己移動度（S1.3）
# ==========================================


@dataclass(frozen=True)
class WallSelfMobility:
    """
    壁 z=0 つき自己移動度 / Wall-corrected self-mobility.

    M_aa(r) = γ₀ (I + M̂(z/a))。

    Attributes
    ----------
    mu : float
        粘性率。
    a : float
        ビーズ半径。
    """

    mu: float
    a: float

    @classmethod
    def from_params(cls, params: BeadParameters) -> WallSelfMobility:
        """BeadParameters から構築する / Build from bead parameters."""
        return cls(mu=params.mu, a=params.a)

    @property
    def gamma_0(self) -> float:
        """自由空間スカラー移動度 / Bare Stokes mobility."""
        return 1.0 / (6.0 * math.pi * self.mu * self.a)

    def mobility_tensor(self, position: ArrayLike) -> NDArray[np.float64]:
        """
        位置 r における自己移動度行列 M_aa / Self-mobility tensor at r.

        Parameters
        ----------
        position : array_like, shape (3,)
            ビーズ中心。z = position[2] > 0 が必要。

        Returns
        -------
        ndarray, shape (3, 3)
            M_aa = γ₀ (I + M̂)。
        """
        r = np.asarray(position, dtype=np.float64).reshape(3)
        z = float(r[2])
        m_hat = wall_reflection_mobility(z, mu=self.mu, a=self.a)
        return self.gamma_0 * (np.eye(3, dtype=np.float64) + m_hat)

    def velocity(
        self,
        force: ArrayLike,
        position: ArrayLike | None = None,
    ) -> NDArray[np.float64]:
        """
        力と位置から速度を返す / Map force and position to velocity.

        Parameters
        ----------
        force : array_like, shape (3,)
            合力。
        position : array_like, shape (3,)
            ビーズ位置（壁補正に必須）。

        Returns
        -------
        ndarray, shape (3,)
            v = M_aa(r) F。
        """
        if position is None:
            raise ValueError("WallSelfMobility.velocity requires position.")
        f = np.asarray(force, dtype=np.float64).reshape(3)
        return self.mobility_tensor(position) @ f
