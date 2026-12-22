"""
ニューラルネット方策のアダプタ / Neural-network policy adapter.

【目的 / Purpose】
    S2.3a: 「入力ベクトル → 出力ベクトル」のネットワーク（NEAT が作るゲノムの
    実体）を、既存の Policy 規約（観測 → 駆動力）に接続する。
    ネットワークの実体は `activate(inputs) -> outputs` を持つ関数なら何でもよく、
    neat-python の `FeedForwardNetwork.activate` をそのまま渡せる。
    本モジュールは neat-python に依存しない（入出力の写像だけを担当する）。

【構成 / Contents】
    1. NetworkPolicy — 観測の無次元化 → ネットワーク → 駆動力

【設計（ユーザー確認済み）/ Confirmed design】
    - 入力は 4 成分（x–z 面に限る）: 根元から見た位置 (d_x, d_z) と速さ (v_x, v_z)。
      並びは (d_x, d_z, v_x, v_z)。
    - 無次元化: 位置は Γ = F_max / k で、速さは Γ / T_0 で割る。
      Γ は駆動力の上限で届く根元からの最大のずれ。入力はほぼ [-1, 1] に収まる。
      （Hartl et al. 2021 が長さを L_0、速さを L_0/T_0 で無次元化したのと同じ考え方。）
    - 出力は 2 成分 (F_x, F_z)。駆動力 = F_max × ネットワーク出力。F_y = 0。
      ネットワークの出力ノードが tanh なら |F| < F_max を自然に満たす。
      それ以外でも、閉ループ側（core/closed_loop.py）のクリップが保険になる。

【理論対応 / Theory mapping】
    - 流量 q_x = z F_x / (π μ) は y に依存せず、F_y は流量を増やさないので出力から外す。
    - 入力に時刻・隣ビーズは入れない（core/policy.py の規約どおり）。
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from core.bead import BeadParameters
from core.policy import Observation

# 数値でない定数は持たない。無次元化の係数は BeadParameters と F_max から導く。
# No new numeric constants: scales are derived from BeadParameters and F_max.

N_INPUTS = 4  # (d_x, d_z, v_x, v_z)  / 入力数
N_OUTPUTS = 2  # (F_x, F_z)            / 出力数


class NetworkPolicy:
    """
    ネットワークを Policy として使うアダプタ / Adapter: network -> Policy.

    Parameters
    ----------
    activate : callable
        `activate(inputs) -> outputs`。inputs は長さ 4、outputs は長さ 2 の数列。
        neat-python では `net.activate` を渡す。
    params : BeadParameters
        ばね定数 k と T_0 を無次元化に使う。
    F_max : float
        駆動力の各成分の上限。閉ループの F_max と同じ値を渡すこと。

    Notes
    -----
    - 入力の無次元化: d / Γ、v / (Γ / T_0)。ここで Γ = F_max / k。
    - 出力: 駆動力の x, z 成分 = F_max × outputs。y 成分は 0。
    - 速度に NaN が来た場合（policy_to_drive の誤用検知）は、出力も NaN になる。
    """

    def __init__(
        self,
        activate: Callable[[Sequence[float]], Sequence[float]],
        params: BeadParameters,
        F_max: float,
    ) -> None:
        if F_max <= 0.0:
            raise ValueError("F_max must be positive.")
        self._activate = activate
        self._F_max = float(F_max)
        # Γ = F_max / k: 駆動力の上限で届く根元からの最大のずれ（位置の単位）
        self._displacement_scale = self._F_max / params.k
        # Γ / T_0: 位置の単位を T_0 で割った速さの単位
        self._velocity_scale = self._displacement_scale / params.T_0

    @property
    def displacement_scale(self) -> float:
        """位置の無次元化に使う Γ = F_max / k / Scale for d (Gamma)."""
        return self._displacement_scale

    @property
    def velocity_scale(self) -> float:
        """速さの無次元化に使う Γ / T_0 / Scale for v."""
        return self._velocity_scale

    def inputs_from(self, obs: Observation) -> NDArray[np.float64]:
        """
        観測を無次元の入力ベクトル (d_x, d_z, v_x, v_z) にする。

        Parameters
        ----------
        obs : Observation
            根元から見た位置と速さ（3 成分）。y 成分は捨てる。

        Returns
        -------
        ndarray, shape (4,)
            ほぼ [-1, 1] に収まる無次元の入力。
        """
        d = obs.displacement
        v = obs.velocity
        return np.array(
            [
                d[0] / self._displacement_scale,
                d[2] / self._displacement_scale,
                v[0] / self._velocity_scale,
                v[2] / self._velocity_scale,
            ],
            dtype=np.float64,
        )

    def __call__(self, obs: Observation) -> NDArray[np.float64]:
        """
        観測 → 駆動力 F_drive（shape (3,)）/ Observation -> drive force.

        Raises
        ------
        ValueError
            ネットワークの出力数が 2 でないとき。
        """
        outputs = np.asarray(self._activate(self.inputs_from(obs).tolist()), dtype=np.float64)
        if outputs.shape != (N_OUTPUTS,):
            raise ValueError(
                f"network must return {N_OUTPUTS} outputs, got shape {outputs.shape}."
            )
        force = np.zeros(3, dtype=np.float64)
        force[0] = self._F_max * outputs[0]  # F_x
        force[2] = self._F_max * outputs[1]  # F_z
        return force
