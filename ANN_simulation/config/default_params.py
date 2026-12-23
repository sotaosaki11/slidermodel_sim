"""
ANN_simulation のデフォルト実数パラメータ / Default numeric parameters.

【目的 / Purpose】
    マジックナンバーをここに集約する。物理の実数デフォルトは本ファイルのみに書く。

【現状 / Status】
    S1.1–S1.4: 幾何・緩和・駆動入口。
    S1.5: 相反駆動と流量評価の既定値。
    S1.6: 非相反 xz 円形駆動と |Q| 判定閾値。
    S2.1: 方策インターフェース。新実数なし。
    S2.2a: 閉ループ積分の刻み。時間はすべて T_0 = 1/(γ₀ k) 単位。
    S2.2b: 適応度の窓・力の上限・ペナルティ。
    S2.3b: NEAT 学習の設定値（個体数・世代数・突然変異率など）。

【構成 / Contents】
    1. パッケージ共通のメタ情報
    2. EXP01_DEFAULTS
    3. EXP01_RELAXATION_DEFAULTS
    4. EXP01_DRIVE_DEFAULTS — 相反駆動・流量窓
    5. EXP01_NONRECIPROCAL_DEFAULTS — 非相反駆動・|Q| ゲート
    6. CLOSED_LOOP_DEFAULTS — 制御刻み・力の上限（T_0 単位）
    7. EVAL_DEFAULTS — 適応度の窓・力の上限・ペナルティ（S2.2b）
    8. NEAT_DEFAULTS — NEAT 学習の設定値（S2.3b / exp04）
    9. NEAT_OUTPUT_DEFAULTS — 学習結果の作図の設定
    10. NEAT_SENSITIVITY_DEFAULTS — S2.4 の感度確認（候補値と規模）
    11. EXP05_NEAT_DEFAULTS — 疎結合開始＋構造の追加・削除ありの本番学習（exp05）
"""

from __future__ import annotations

# ==========================================
# 1. パッケージ共通メタ情報
# ==========================================

PACKAGE_NAME: str = "ANN_simulation"
PACKAGE_PHASE: str = "S2.3b"

# ==========================================
# 2. EXP01_DEFAULTS（S1.1）
# ==========================================

EXP01_DEFAULTS: dict[str, float] = {
    "a": 0.05,
    "mu": 1.0,
    "k": 1.0,
    "h": 1.0,
    "r0_x": 0.0,
    "r0_y": 0.0,
    "r0_z": 1.0,
}

# ==========================================
# 3. EXP01_RELAXATION_DEFAULTS（S1.2）
# ==========================================

EXP01_RELAXATION_DEFAULTS: dict[str, float] = {
    "dx": 0.2,
    "dy": -0.1,
    "dz": 0.05,
    "t_end": 12.0,
    "n_eval": 401,
}

# ==========================================
# 4. EXP01_DRIVE_DEFAULTS（S1.5）
# ==========================================
# 相反: F = (F0 cos(ωt), 0, 0)。最後の n_avg_periods 周期で Q を平均する。

EXP01_DRIVE_DEFAULTS: dict[str, float] = {
    "F_0": 1.0,  # 駆動振幅
    "omega": 2.0 * 3.141592653589793,  # ω = 2π → 周期 T=1
    "n_periods": 8.0,  # 総積分周期数
    "n_avg_periods": 2.0,  # Q 評価に使う末尾周期数
    "n_eval_per_period": 200.0,  # 1周期あたりの出力点数
    "Q_tol_factor": 1.0e-3,  # |Q| < factor * (F0 h /(π μ)) なら Q≈0
}

# ==========================================
# 5. EXP01_NONRECIPROCAL_DEFAULTS（S1.6）
# ==========================================
# 非相反: F = (F0 cos(ωt), 0, Fz sin(ωt))、Fz = F_z_ratio * F0。

EXP01_NONRECIPROCAL_DEFAULTS: dict[str, float] = {
    "F_z_ratio": 1.0,  # F_z / F_0
    "Q_min_factor": 1.0e-2,  # |Q| > factor * (F0 h /(π μ)) なら十分大きい
    "Q_vs_rec_ratio_min": 100.0,  # |Q_non| / max(|Q_rec|, eps) の下限
    "z_std_min": 5.0e-2,  # 高さが動いていることの下限
}

# ==========================================
# 6. CLOSED_LOOP_DEFAULTS（S2.2a）
# ==========================================
# 方策を呼ぶ刻み Δt_c = dt_control_T0 * T_0。各刻みを n_substeps 回の RK4 で積分。
# Δt_c = T_0 は Hartl et al. 2021 の離散化（時刻 t_i = i T_0 で状態を見る）に合わせた値。
# 駆動力は各成分を [-F_max, F_max] にクリップする（Hartl の |F_i| < F_0 に対応）。
# F_max = 0.9: Γ = F_max / k = 0.9 < h - a = 0.95。ばね過減衰では z 方向が他成分と独立なので
# z ∈ [h - Γ, h + Γ] = [0.1, 1.9] に収まり、既定の k, h, a では壁（z ≤ a）に当たらない。
# ただし最低高さ z/a ≈ 2 で、壁自己移動度（Blake 型）の精度は落ちる側（未検証）。

CLOSED_LOOP_DEFAULTS: dict[str, float] = {
    "dt_control_T0": 1.0,  # Δt_c / T_0
    "n_substeps": 4.0,  # RK4 サブステップ数
    "F_max": 0.9,  # 駆動力の各成分の上限
}

# ==========================================
# 7. EVAL_DEFAULTS（S2.2b）
# ==========================================
# 適応度 = [V(T_w+T_eval) - V(T_w)] / T_eval。時間は T_0 単位で、周期とは無関係。
# 打ち切り誤差 ≤ (Ṽ の振れ幅) / T_eval なので、T_eval は想定周期より十分長く取る。
# 窓が周期の整数倍でないときの最悪相対誤差は約 1.3 / N（N = T_eval / 周期）。
# T_eval = 1000 T_0 なら、周期 ≲ 75 T_0 で 10% 以下（周期 ≳ 217 T_0 だと約 28%）。
# T_w = 10 T_0 は、ばね過渡 e^{-t/T_0} が 4.5e-5 まで減る時間（方策側の過渡は未検証。
# 前半・後半窓の差で検出する）。

EVAL_DEFAULTS: dict[str, float] = {
    "T_warm_T0": 10.0,  # 助走（過渡を捨てる）
    "T_eval_T0": 1000.0,  # 評価窓
    "dt_control_T0": CLOSED_LOOP_DEFAULTS["dt_control_T0"],
    "n_substeps": CLOSED_LOOP_DEFAULTS["n_substeps"],
    "F_max": CLOSED_LOOP_DEFAULTS["F_max"],
    "wall_penalty": -1.0,  # 壁侵入時の適応度（到達しうる Q より十分低い）
}

# ==========================================
# 8. NEAT_DEFAULTS（S2.3b）
# ==========================================
# 値の出典（ユーザー確認済みの推奨表）:
#   [Hartl]  Hartl et al., PNAS 2021（本文・SI）: 個体数 200、1000 世代、独立 10 回。
#            重みは 50 付近まで出るので、重みの範囲を ±60 に広げる（neat-python 既定は ±30）。
#   [NEAT02] Stanley & Miikkulainen 2002: 種分け c1=c2=1, c3=0.4、閾値 3.0、
#            結合追加 0.05、ノード追加 0.03、停滞 15 世代、重みの変異 80%（うち置換 10%）。
#   [Diss]   Stanley 学位論文の表 A.2（DPM 列）: 重みの変異幅 2.5、生き残り割合 0.2。
# compat_threshold のみ S2.4 の実測で 3.0 → 8.0 に変更した。
# 文献値がない項目（* 印）は neat-python の例題の流儀に合わせた値で、S2.4 の最小テストで
# 感度を確認する対象（バイアスは重みと同じ値を使う）。
# neat-python の用語に合わせて、c1（余剰）と c2（不一致）は disjoint 係数 1 つにまとまる。
# 種ごとの優良個体の保存は elitism = 1 で近似する（原論文は 5 個体を超える種だけ）。

NEAT_DEFAULTS: dict[str, float | int | str | bool] = {
    # --- 学習の規模 [Hartl] ---
    "pop_size": 200,  # 1 世代の個体数
    "n_generations": 1000,  # 1 回の学習の世代数
    "n_runs": 10,  # 独立な学習の回数
    # --- 種分け [NEAT02] ---
    "compat_disjoint_coeff": 1.0,  # c1 = c2
    "compat_weight_coeff": 0.4,  # c3
    # δ_t。原論文は 3.0 だが、重みが 5〜15 に育つ本タスクでは種が 200 個体中 140 以上に増えて
    # 種分けが働かない。S2.4（exp03）で {3, 8, 15} × 変異幅 {2.5, 0.5} を各 5 回比べ、8.0 +
    # 変異幅 2.5 だけが種を 3〜11 に保ち（最良 Q は全回 0.10085〜0.10091）、これを採用（ユーザー確認済み）。
    "compat_threshold": 8.0,
    "max_stagnation": 15,  # 停滞で繁殖を止める世代数
    "survival_threshold": 0.2,  # [Diss] 繁殖に参加する上位割合
    "elitism": 1,  # 種ごとにそのまま残す個体数（近似）
    # 停滞しても残す種の数。[NEAT02] §4.1 脚注 2「全体が 20 世代以上改善しないときは上位 2 種
    # だけ繁殖させる」に最も近い設定（0 だと全種が同時に停滞して全滅しうる。S2.4 で発生）。
    "species_elitism": 2,
    "min_species_size": 1,  # * 種の最小個体数（neat-python 既定値）
    # --- 構造の突然変異 [NEAT02]（削除はしない：NEAT は増やすだけ）---
    "conn_add_prob": 0.05,
    "node_add_prob": 0.03,
    "conn_delete_prob": 0.0,
    "node_delete_prob": 0.0,
    "enabled_mutate_rate": 0.0,  # 結合の有効/無効の突然変異は原論文にない
    # --- 重み [NEAT02][Diss][Hartl] ---
    "weight_mutate_rate": 0.8,
    "weight_replace_rate": 0.1,
    "weight_mutate_power": 2.5,
    "weight_min": -60.0,
    "weight_max": 60.0,
    "weight_init_mean": 0.0,
    "weight_init_stdev": 1.0,  # *
    # --- バイアス（* 重みと同じ値）---
    "bias_mutate_rate": 0.8,
    "bias_replace_rate": 0.1,
    "bias_mutate_power": 2.5,
    "bias_min": -60.0,
    "bias_max": 60.0,
    "bias_init_mean": 0.0,
    "bias_init_stdev": 1.0,
    # --- 初期構造 ---
    "initial_connection": "full_direct",  # 入力→出力の全結合（隠れニューロンなし）
    # --- 活性化・集約（tanh のみ・和のみ）---
    "activation": "tanh_plain",  # tanh(x)（neat-python 標準の tanh(2.5x) ではない）
    "aggregation": "sum",
}

# ==========================================
# 9. NEAT_OUTPUT_DEFAULTS
# ==========================================
# 最良個体の軌道図の時系列パネルに出す時間幅（t = 0 から）。過渡と周期運動の両方が
# 見えるよう、T_w = 10 T_0 より十分長く、T_eval = 1000 T_0 よりずっと短くした表示用の値。
# 軌道そのものの図（x–z 面）と累積体積の図は評価窓の全体を使う。

NEAT_OUTPUT_DEFAULTS: dict[str, float] = {
    "trajectory_span_T0": 100.0,  # 時系列パネルの表示幅 / T_0
}

# ==========================================
# 10. NEAT_SENSITIVITY_DEFAULTS（S2.4）
# ==========================================
# 試走で種の数が 200 個体中 100 を超えた（距離の中央値 ≈ 6 > 閾値 3.0）。重みが 5〜15 に
# 育つためで、種分けの閾値 δ_t と重みの変異幅を組み合わせて比べる（ユーザー確認済みの 6 通り）。
# バイアスの変異幅は NEAT_DEFAULTS の方針（重みと同じ）に従い、重みと同じ値にそろえる。
# 各組で独立 5 回 × 100 世代。乱数種は組をまたいで同じ（base_seed + i）にして対で比べる。

NEAT_SENSITIVITY_DEFAULTS: dict[str, list[float] | int] = {
    "compat_thresholds": [3.0, 8.0, 15.0],  # δ_t の候補
    "mutate_powers": [2.5, 0.5],  # 重み・バイアスの変異幅の候補
    "n_runs": 5,
    "n_generations": 100,
}

# ==========================================
# 11. EXP05_NEAT_DEFAULTS（疎結合開始＋追加・削除あり：Hartl et al. 準拠）
# ==========================================
# exp04（全結合 8 本から開始・削除なし）を残したまま、Hartl et al. (PNAS 2021) の方針
# （疎な初期結合から始め、結合・ノードの追加と削除の両方で最小構造を探す）に合わせた設定
# （すべてユーザー確認済み）:
#   - initial_connection = "partial_direct 0.25": 4 入力 × 2 出力 = 8 本のうち 25%（各個体ランダムな
#     2 本）から開始（Hartl SI Fig. S2 の第 0 世代 2〜4 / 12 本と同等の比率）。
#   - 構造の追加・削除率: 筆頭著者 Hartl の 2021 年 NEAT コード（bhartl/NeurEvo, neat_util.py）の
#     既定値（conn 追加 0.07・削除 0.075、node 追加 0.025・削除 0.03、enabled 反転 0.0）。
#   - 活性化関数: 全ニューロン tanh_plain = tanh(x) 固定（同グループの 2025・2026 年続編と同じ）。
#   - それ以外（規模 200×1000×10、δ_t = 8.0、変異幅 2.5、species_elitism = 2 等）は NEAT_DEFAULTS を継承。

EXP05_NEAT_DEFAULTS: dict[str, float | int | str | bool] = {
    **NEAT_DEFAULTS,
    "initial_connection": "partial_direct 0.25",
    "conn_add_prob": 0.07,
    "conn_delete_prob": 0.075,
    "node_add_prob": 0.025,
    "node_delete_prob": 0.03,
}

