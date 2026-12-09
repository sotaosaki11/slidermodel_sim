"""
単一ビーズの幾何とパラメータ / Geometry and parameters for one bead.

【目的 / Purpose】
    根元ばねモデル（案 ii）の定数と不正値チェックを定義する。
    S1.1 では時間発展・力・移動度は扱わない。

【構成 / Contents】
    1. BeadParameters — パラメータの型定義（実数は config/default_params.py）
    2. validate_bead_parameters — 物理的に不正な値を拒否する
    3. 幾何・移動度スカラーのヘルパ（root_position, gamma_0, T_0）

【主要クラス / Main classes】
    BeadParameters
        半径・粘性・ばね・根元位置。core には実数デフォルトを書かない。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

# ==========================================
# 1. パラメータ型定義
# ==========================================


@dataclass(frozen=True)
class BeadParameters:
    """
    単一ビーズ（根元ばね）のパラメータ / Parameters for one root-spring bead.

    実数のデフォルト値は config/default_params.py の EXP01_DEFAULTS で管理する。
    本 dataclass はフィールド定義と導出量のみを担う。

    Attributes
    ----------
    a : float
        ビーズ半径 / bead radius。
    mu : float
        粘性率 / dynamic viscosity。
    k : float
        根元への等方ばね定数 / isotropic spring stiffness。
    h : float
        根元高さの参照値 / reference root height（壁は z=0）。
    r0_x, r0_y, r0_z : float
        根元位置 / root anchor position。
    """

    a: float
    mu: float
    k: float
    h: float
    r0_x: float
    r0_y: float
    r0_z: float

    @classmethod
    def from_dict(cls, data: Mapping[str, float]) -> BeadParameters:
        """
        辞書からインスタンスを作り、検証する / Build and validate from a mapping.

        Parameters
        ----------
        data : Mapping[str, float]
            EXP01_DEFAULTS と同型のキーを持つ辞書。

        Returns
        -------
        BeadParameters
            検証済みパラメータ。
        """
        params = cls(
            a=float(data["a"]),
            mu=float(data["mu"]),
            k=float(data["k"]),
            h=float(data["h"]),
            r0_x=float(data["r0_x"]),
            r0_y=float(data["r0_y"]),
            r0_z=float(data["r0_z"]),
        )
        validate_bead_parameters(params)
        return params

    @property
    def root_position(self) -> NDArray[np.float64]:
        """根元位置ベクトル (x, y, z) / Root anchor as a length-3 array."""
        return np.array([self.r0_x, self.r0_y, self.r0_z], dtype=np.float64)

    @property
    def gamma_0(self) -> float:
        """
        Stokes 自己移動度スカラー γ₀ = 1/(6πμα) / Bare Stokes mobility.

        S1.1 では定義のみ。壁補正は S1.3 で入れる。
        """
        return 1.0 / (6.0 * math.pi * self.mu * self.a)

    @property
    def T_0(self) -> float:
        """
        時間単位 T_0 = 1/(γ₀ k) / Characteristic time (bare spring relaxation).

        ばね緩和時間。評価窓や制御刻みは T_0 の倍数で与え、
        運動の周期（方策の結果として現れる量）には依存させない。
        Hartl の記号 T_0 に合わせた呼び名（定義は本系のばね緩和）。
        """
        return 1.0 / (self.gamma_0 * self.k)


# ==========================================
# 2. 検証
# ==========================================


def validate_bead_parameters(params: BeadParameters) -> None:
    """
    物理的に不正なパラメータを拒否する / Reject non-physical parameter values.

    Raises
    ------
    ValueError
        a, mu, k が正でない、または根元／参照高さが壁に食い込む場合。
    """
    if params.a <= 0.0:
        raise ValueError(f"a must be > 0, got {params.a}")
    if params.mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {params.mu}")
    if params.k <= 0.0:
        raise ValueError(f"k must be > 0, got {params.k}")
    if params.h <= params.a:
        raise ValueError(f"h must be > a (bead above wall), got h={params.h}, a={params.a}")
    if params.r0_z <= params.a:
        raise ValueError(
            f"r0_z must be > a (root above wall), got r0_z={params.r0_z}, a={params.a}"
        )
