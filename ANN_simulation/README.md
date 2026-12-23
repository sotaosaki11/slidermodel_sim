# ANN_simulation

アイデア1用のシミュレーションパッケージ。  
**1本の繊毛を流量最大になるよう単独で扱い、同じ局所ルールを隣を見ずに並べたとき、流体結合だけで協調が出るか**を調べる（軸は A→B）。

傾斜スライダーの再実装は [`../cilia_simulation/`](../cilia_simulation/) を参照。本パッケージはそれに依存しない。

## 問い（A→B）

1. **A（単独）**: 1本を流量最大化する。最小の内部要素は何か。
2. **B（並べる）**: 同じ回路を隣を見ずにコピーする。流体だけで位相がロックするか。それは Δ_opt に近いか。

隣の変位は入力にしない。手法（NEAT 等）は、1本の物理が測れてから合わせる。

**最初のゴールはマイルストーン2（1本 ANN）**。2本の流体確認は ANN の前提ではない（B 側の評価で使う）。

### cilia_simulation との関係

- すでに `cilia_simulation` にある純関数・式（壁自己項、Blakelet、流量定義など）は**流用**する。
- スライダー拘束や Δ 掃引クラスは持ち込まない。
- 流用しても、合格条件は **`ANN_simulation/tests` で再検証**する。
- 両パッケージが `core` という名前を使うため、壁自己項は live import ではなく**同一式の移植**＋cilia との数値一致テストで担保する。

## モデル

**(ii) 根元ばね**: 壁際のビーズ1個を根元 $\mathbf{r}_0$ へ等方ばね $-k(\mathbf{r}-\mathbf{r}_0)$ で戻す。軌道は固定しない。土台は Vilfan & Jülicher 2006、Niedermayer ら 2008。

## 進め方

- 能力は **1ステップに1つ**だけ足す。
- 各ステップは **テスト合格 + 確認** のあと次へ進む。
- 実験スクリプト `expXX` はマイルストーン完了時に生やす。途中は `tests/` 中心。

## マイルストーンとステップ

### M0 — 足場

| ステップ | 内容 | 状態 |
|----------|------|------|
| S0.1 | ディレクトリ・規約・README | **完了** |

### M1 — 1本の物理が測れる（→ exp01）

| ステップ | 内容 | 状態 |
|----------|------|------|
| S1.1 | 幾何・パラメータ（`BeadParameters`） | **完了** |
| S1.2 | ばね力のみ＋簡易移動度で平衡へ戻る | **完了** |
| S1.3 | 壁自己移動度（cilia の式を流用し ANN 側で検証） | **完了** |
| S1.4 | 駆動の入口（中身ゼロで回帰） | **完了** |
| S1.5 | 人駆動・相反 → $\|Q\|$ 小 | **完了** |
| S1.6 | 人駆動・非相反 → $\|Q\|$ 大（exp01 完了） | **完了** |

### M2 — 1本 ANN で流量最大化（→ exp02）＝最初のゴール

| ステップ | 内容 | 状態 |
|----------|------|------|
| S2.1 | 方策インターフェース（S2.2a で観測を改訂） | **完了** |
| S2.2a | 観測から時刻を除去（変位＋速度）＋閉ループ積分器 | **完了** |
| S2.2b | 適応度評価器（固定物理時間窓の符号付き流量） | **完了** |
| S2.3a | ネットワーク → Policy アダプタ（入力 4・出力 2、Γ で無次元化） | **完了** |
| S2.3b | NEAT 学習ループ＋学習曲線・最良個体のネットワーク図 | **完了** |
| S2.4 | 短時間学習で Q が上がる気配（設定の感度確認 exp03、δ_t = 8.0 を採用） | **完了** |
| S2.5 | 本番学習＋最良方策の保存（exp04、全結合開始・削除なし） | **完了** |
| S2.6 | 疎結合開始＋追加・削除ありの本番学習（exp05、Hartl et al. 準拠） | 実行中 |

### M3 — 2本に増やす（→ exp03〜）＝B

| ステップ | 内容 | 状態 |
|----------|------|------|
| S3.1 | 2本幾何・相互作用ゼロ | 未着手 |
| S3.2 | 流体相互作用オン | 未着手 |
| S3.3 | 同一方策をコピー（観測は各自のみ） | 未着手 |
| S3.4 | 結合オフで Δ が保たれる | 未着手 |
| S3.5 | 結合オンで Δ(t) を測る | 未着手 |
| S3.6 | コピー＋Δ 掃引（Δ_opt） | 未着手 |
| S3.7 | Δ_lock vs Δ_opt | 未着手 |

## ディレクトリとモジュール位置（いま）

```text
ANN_simulation/
├── config/default_params.py     # 実数デフォルトのみ
├── core/
│   ├── bead.py                  # S1.1 幾何・パラメータ
│   ├── force.py                 # ばね / 相反・非相反駆動
│   ├── hydrodynamics.py         # bare / 壁自己移動度
│   ├── solver.py                # 積分（位置 + 合力履歴）
│   ├── flow_rate.py             # q_x, Q
│   ├── io_utils.py              # output/<exp>/<timestamp>/
│   ├── policy.py                # 観測（変位・速度）・Policy
│   ├── closed_loop.py           # S2.2a 方策を ZOH + RK4 で閉ループ積分
│   ├── fitness.py               # S2.2b 窓付き符号付き流量 = 適応度
│   ├── network_policy.py        # S2.3a ネットワーク → Policy（neat-python 非依存）
│   ├── neat_training.py         # S2.3b NEAT 学習（設定生成・並列評価・世代ごとの記録）
│   └── neat_plots.py            # S2.3b 学習曲線・ネットワーク図
├── experiments/
│   ├── exp01_single_bead_spring.py   # M1: 相反 vs 非相反
│   ├── exp02_neat_learning.py        # S2.3b NEAT 学習（独立 n 回）
│   ├── exp03_neat_sensitivity.py     # S2.4 設定の感度確認（δ_t × 変異幅）
│   ├── exp04_neat_production.py      # S2.5 本番学習（全結合開始・削除なし）
│   └── exp05_neat_sparse.py          # S2.6 本番学習（疎結合開始＋追加・削除あり：Hartl et al. 準拠）
├── tests/                       # S1.1–S1.6, S2.1, S2.2a, S2.2b, S2.3a, S2.3b, S2.4, S2.5, S2.6
└── output/
```

データ／計算の流れ（1本）:

```text
開ループ（人駆動・基準）
  make_*_drive(t) ─► total_force ─► Mobility ─► solver(solve_ivp) ─► (t, r, F) ─┐
                                                                                 │
閉ループ（将来の ANN 方策）                                                       │
  Observation(d, v) ─► Policy ─► F_drive（Δt_c ごとに保持）                       │
        ▲                              │                                         │
        └──── closed_loop（RK4）◄──────┘ ─► (t, r, F) ───────────────────────────┤
                                                                                 ▼
                                    fitness: q_x → V(t) → [V(T_w+T_eval)-V(T_w)]/T_eval
```

| 層 | 役割 | いまあるもの |
|----|------|----------------|
| `config/` | 実数の唯一の置き場 | EXP01_*、CLOSED_LOOP / EVAL / NEAT_DEFAULTS |
| `core/` | 段階横断の部品 | + `closed_loop`、`fitness`、`network_policy`、`neat_training`、`neat_plots` |
| `experiments/` | 実行・保存 | exp01〜exp04 |
| `tests/` | ステップ合格条件 | S1.1–S1.6, S2.1, S2.2a, S2.2b, S2.3a, S2.3b, S2.4, S2.5 |

## 適応度の定義（S2.2）

Hartl et al. (PNAS 2021) の $\bar v = x_c(T_I)/T_I$（固定時間での符号付き平均速度）を流量に置き換える。

$$
V(t) = \int_0^t q_x\,dt',\qquad q_x = \frac{z F_x}{\pi\mu},\qquad
\mathcal F = \frac{V(T_w + T_{\mathrm{eval}}) - V(T_w)}{T_{\mathrm{eval}}}
$$

- 向きは $+x$ に固定した符号付きの量（$|Q|$ ではない）。
- 時間単位は $T_0 = 1/(\gamma_0 k)$（ばね緩和時間を Hartl の記号 $T_0$ で呼ぶ）。既定は $T_w = 10\,T_0$、$T_{\mathrm{eval}} = 1000\,T_0$。窓が周期の整数倍でないときの最悪相対誤差は約 $1.3/N$（$N = T_{\mathrm{eval}}/$周期）で、周期 $\lesssim 75\,T_0$ なら 10% 以下。
- **周期は使わない**。ANN の観測に時刻はなく（根元から見た位置と速度のみ）、周期は方策の結果として現れる。
- 窓が周期の整数倍でないことによる誤差は $|\Delta\mathcal F| \le (\max\tilde V - \min\tilde V)/T_{\mathrm{eval}}$（$\tilde V$ は $V$ の周期成分）。前半・後半の窓の値も返し、定常性の診断に使う。
- 方策は制御刻み $\Delta t_c = T_0$ ごとに呼ばれ、その間は力を保持する（ゼロ次ホールド）。速度は後退差分。Hartl の離散化（時刻 $t_i = i\,T_0$ で状態を見る）に合わせた値。
- 駆動力は各成分を $[-F_{\max}, F_{\max}]$ にクリップする。壁侵入時のみ適応度をペナルティ値にする。

## セットアップ

```bash
cd ANN_simulation
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m unittest discover tests -v
```

## NEAT 学習の実行（S2.3b）

```bash
# 既定（NEAT_DEFAULTS どおり: 200 個体 × 1000 世代 × 独立 10 回、workers = コア数 - 1）
python -m experiments.exp02_neat_learning
# 短い試走
python -m experiments.exp02_neat_learning --runs 1 --generations 20 --pop-size 30 --workers 4
```

本番は `exp04_neat_production`（全結合開始・削除なし）または `exp05_neat_sparse`（疎結合 2/8 本開始＋構造の追加・削除あり、`EXP05_NEAT_DEFAULTS`）を使う（`--workers` 必須。サーバーでは tmux の中で実行する）:

```bash
tmux new -s exp05
cd /data/osaki/slidermodel_sim/ANN_simulation
python3 -m experiments.exp05_neat_sparse --workers 60 --seed 100 2>&1 | tee ~/exp05.log
# Ctrl-b のあと d で離脱 / 戻るには tmux attach -t exp05
```

`output/exp02_neat_learning/<日時>/run_XX/`（本番は `exp04_neat_production`）に、学習曲線 `fitness_history.png`
（横軸=世代、縦軸=流量 Q。全個体の平均 ±1 標準偏差、各世代の最大、最良個体の★）、
最良個体のネットワーク図 `best_network.png`（出力に効く構造だけを描く。遺伝子に残っていても、有効な結合で入力から出力へつながらない隠れニューロン・結合は描かず、数にも入れない。`core.neat_training.effective_structure`。描き直しは `python -m experiments.replot_best_networks <日時フォルダ>`）、最良個体の軌道 `best_trajectory.png`
（x–z 面の軌道と向き、位置・駆動力の時間変化、累積体積と傾き = 適応度）と `best_trajectory.csv`、`history.csv`、`best_genome.pkl/json`、
`neat_config.cfg` が保存される。入力は $(d_x, d_z, v_x, v_z)$（$\Gamma$, $\Gamma/T_0$ で無次元化）、
出力は $(F_x, F_z)$ に $F_{\max}$ を掛けたもの。活性化は $\tanh(x)$。

## 既存パッケージとの違い

| | `cilia_simulation` | `ANN_simulation` |
|--|--------------------|------------------|
| モデル | 直線レール上の傾斜スライダー | 根元ばねの周回ビーズ |
| 位相差 | 人が与えて掃引 | 将来：局所回路＋流体で決める |
| 学習 | なし | M2 以降 |

## 参照

- 研究ノート: [`../notes/`](../notes/)
- Osterman & Vilfan, PNAS 2011（1本最適 ≠ 集団最適の形）
- Elshalakani & Bruecker, Fluids 2018（隣を見ない同一ルール＋流体で同期）
- 中野・出口・松永, arXiv:2606.00595（1本学習＋Δ 掃引対照）
- Hartl, Hübl, Kahl & Zöttl, PNAS 118, e2019683118 (2021)（NEAT で三球スイマー。固定時間の符号付き変位を適応度、時刻なし入力、有界出力）
