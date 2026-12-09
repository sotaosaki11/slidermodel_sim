"""
理論レポート用の図を作成する。

- 中野らの弱結合摂動理論 (式 39) を配置角 theta へ拡張した 1 次理論を数値求積し、
  exp08 (Blakelet, 拘束力は流量に含めない) の結果と比較する。
- 出力先: このスクリプトと同じディレクトリの figures/
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
EXP08_DIR = (
    HERE.parent.parent / "output" / "exp08_sweep_theta_phi_l" / "20260702_161501"
)

A_BEAD = 0.05
K_R = 2.0
OMEGA = math.pi
GAMMA0 = 1.0 / (6.0 * math.pi * A_BEAD)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.labelsize": 11,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)


# --------------------------------------------------------------------------
# exp08 データ
# --------------------------------------------------------------------------
def load_exp08():
    rows = np.genfromtxt(
        EXP08_DIR / "delta_opt_map_all_theta.csv", delimiter=",", names=True
    )
    thetas = np.unique(rows["theta_deg"])
    phis = np.unique(rows["phi_deg"])
    ls = np.unique(rows["l"])
    shape = (len(thetas), len(phis), len(ls))
    delta = np.full(shape, np.nan)
    qmax = np.full(shape, np.nan)
    it = {round(v, 6): i for i, v in enumerate(thetas)}
    ip = {round(v, 6): i for i, v in enumerate(phis)}
    il = {round(v, 6): i for i, v in enumerate(ls)}
    for r in rows:
        i = it[round(r["theta_deg"], 6)]
        j = ip[round(r["phi_deg"], 6)]
        k = il[round(r["l"], 6)]
        delta[i, j, k] = r["delta_opt_rad"]
        qmax[i, j, k] = r["Q_max"]
    return thetas, phis, ls, delta, qmax


def load_boundary():
    out: dict[float, list[tuple[float, float]]] = {}
    with open(EXP08_DIR / "inversion_boundary.csv") as f:
        for row in csv.DictReader(f):
            l = round(float(row["l"]), 6)
            out.setdefault(l, []).append(
                (float(row["theta_deg"]), float(row["phi_crit_deg"]))
            )
    return out


def load_global_opt():
    rows = np.genfromtxt(EXP08_DIR / "global_opt_vs_theta.csv", delimiter=",", names=True)
    return rows


# --------------------------------------------------------------------------
# 理論
# --------------------------------------------------------------------------
def amplitude(phi):
    """0 次の水平振幅 A* (論文 式 33)。"""
    return 2.0 * GAMMA0 * np.cos(phi) / np.sqrt((GAMMA0 * K_R) ** 2 + OMEGA**2)


def kappa(theta, phi):
    """拡張理論の主要係数 kappa(theta, phi)。kappa>0 で symplectic。"""
    c = np.cos(theta)
    return c * (np.cos(phi) ** 2 * (2.0 - 5.0 * c**2) + np.sin(phi) ** 2)


def phi_crit_theory_deg(theta):
    """境界 tan^2 phi = 5 cos^2 theta - 2。存在しなければ nan。"""
    rhs = 5.0 * np.cos(theta) ** 2 - 2.0
    out = np.full_like(np.asarray(theta, dtype=float), np.nan)
    m = rhs >= 0
    out[m] = np.degrees(np.arctan(np.sqrt(rhs[m])))
    return out


def q_first_order(theta, phi, l, delta, n_quad=256):
    """
    1 次の位相依存流量 Q_eps(delta) = -<C* dW0/dt>/(pi gamma0^2) を数値求積する。

    C* は Blake テンソル遠方場を theta 配置に拡張した射影相互移動度:
        C* = 3/(2 pi) z1 z2 [cos^2 phi xh^2/rho^5 + sin^2 phi xi_- xh/rho^5],
        xh = l cos(theta) + xi_-,  rho^2 = xh^2 + l^2 sin^2(theta).
    delta は配列可 (最後の軸)。
    """
    delta = np.atleast_1d(delta)[:, None]
    th = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)[None, :]
    A = amplitude(phi)
    Ac = A * np.cos(delta / 2.0)
    As = A * np.sin(delta / 2.0)
    tp = math.tan(phi)
    xi_p = -Ac * np.sin(th)
    xi_m = As * np.cos(th)
    xi1 = 0.5 * (xi_p - xi_m)
    xi2 = 0.5 * (xi_p + xi_m)
    z1z2 = (1.0 - xi1 * tp) * (1.0 - xi2 * tp)
    xh = l * math.cos(theta) + xi_m
    rho2 = xh**2 + (l * math.sin(theta)) ** 2
    rho5 = rho2**2.5
    C = 1.5 / math.pi * z1z2 * (
        math.cos(phi) ** 2 * xh**2 / rho5 + math.sin(phi) ** 2 * xi_m * xh / rho5
    )
    Wdot = -OMEGA * (Ac * np.cos(th) + 0.25 * tp * A**2 * np.sin(2.0 * th))
    return -np.mean(C * Wdot, axis=1) / (math.pi * GAMMA0**2)


def blake_tensor(r, r0):
    """Blake テンソル (core/hydrodynamics.blakelet_mobility_tensor と同式, mu=1) のベクトル化版。"""
    rho = r - r0
    Rv = rho.copy()
    Rv[..., 2] = r[..., 2] + r0[..., 2]
    Rt = Rv.copy()
    Rt[..., 2] = -Rv[..., 2]
    z0 = r0[..., 2][..., None, None]
    rn = np.linalg.norm(rho, axis=-1)[..., None, None]
    Rn = np.linalg.norm(Rv, axis=-1)[..., None, None]
    eye = np.eye(3)
    P = np.diag([1.0, 1.0, -1.0])
    Pj3 = np.zeros((3, 3))
    Pj3[:, 2] = -1.0
    d3 = np.zeros((3, 3))
    d3[2, :] = 1.0
    Rz = Rv[..., 2][..., None, None]
    RiRtj = Rv[..., :, None] * Rt[..., None, :]
    stokes = eye / rn + rho[..., :, None] * rho[..., None, :] / rn**3
    image = eye / Rn + Rv[..., :, None] * Rv[..., None, :] / Rn**3
    sd = 2.0 * z0**2 * (P / Rn**3 - 3.0 * RiRtj / Rn**5)
    dip = 2.0 * z0 * (
        (P * Rz + Pj3 * Rv[..., :, None] - d3 * Rt[..., None, :]) / Rn**3
        - 3.0 * Rz * RiRtj / Rn**5
    )
    return (stokes - image + sd - dip) / (8.0 * math.pi)


def q_first_order_exact(theta, phi, l, delta, n_quad=128):
    """
    q_first_order と同じ 1 次理論だが、C* に遠方場近似ではなく
    厳密な Blake テンソルの射影 e_s . G(r1, r2) . e_s を用いる。
    """
    delta = np.atleast_1d(delta)[:, None]
    th = np.linspace(0.0, 2.0 * np.pi, n_quad, endpoint=False)[None, :]
    A = amplitude(phi)
    Ac = A * np.cos(delta / 2.0)
    As = A * np.sin(delta / 2.0)
    xi_p = -Ac * np.sin(th)
    xi_m = As * np.cos(th)
    xi1 = 0.5 * (xi_p - xi_m)
    xi2 = 0.5 * (xi_p + xi_m)
    es = np.array([math.cos(phi), 0.0, -math.sin(phi)])
    c1 = np.array([-0.5 * l * math.cos(theta), -0.5 * l * math.sin(theta), 1.0])
    c2 = np.array([0.5 * l * math.cos(theta), 0.5 * l * math.sin(theta), 1.0])
    r1 = c1 + (xi1 / math.cos(phi))[..., None] * es
    r2 = c2 + (xi2 / math.cos(phi))[..., None] * es
    C = np.einsum("i,...ij,j->...", es, blake_tensor(r1, r2), es)
    Wdot = -OMEGA * (Ac * np.cos(th) + 0.25 * math.tan(phi) * A**2 * np.sin(2.0 * th))
    return -np.mean(C * Wdot, axis=1) / (math.pi * GAMMA0**2)


def theory_maps(thetas_deg, phis_deg, ls, n_delta=720, q_func=None):
    q_func = q_first_order if q_func is None else q_func
    deltas = np.linspace(-np.pi, np.pi, n_delta, endpoint=False)
    shape = (len(thetas_deg), len(phis_deg), len(ls))
    d_opt = np.zeros(shape)
    q_opt = np.zeros(shape)
    for i, t in enumerate(np.radians(thetas_deg)):
        for j, p in enumerate(np.radians(phis_deg)):
            for k, l in enumerate(ls):
                q = q_func(t, p, l, deltas)
                m = int(np.argmax(q))
                d_opt[i, j, k] = deltas[m]
                q_opt[i, j, k] = q[m]
    return d_opt, q_opt


# --------------------------------------------------------------------------
# 図
# --------------------------------------------------------------------------
def fig_mechanism():
    th = np.linspace(0, 90, 361)
    t = np.radians(th)
    dist = -3.0 * np.cos(t) ** 3
    orient = 2.0 * np.cos(t) * np.sin(t) ** 2
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(th, dist, label=r"distance: $-3\cos^3\theta$")
    ax.plot(th, orient, label=r"orientation: $+2\cos\theta\sin^2\theta$")
    ax.plot(th, dist + orient, "k", lw=2, label=r"total: $\cos\theta(2-5\cos^2\theta)$")
    ax.axhline(0, color="gray", lw=0.6)
    tc = math.degrees(math.acos(math.sqrt(0.4)))
    ax.axvline(tc, color="r", ls="--", lw=1)
    ax.text(tc + 1, -2.6, rf"$\theta_c={tc:.1f}^\circ$", color="r")
    ax.set_xlabel(r"layout angle $\theta$ [deg]")
    ax.set_ylabel(r"$\ell^{*4}\,\partial C^*_{xx}/\partial\xi_-$ / $(3/2\pi)$")
    ax.set_xlim(0, 90)
    ax.legend(loc="lower right")
    fig.savefig(FIG_DIR / "fig_mechanism_terms.pdf")
    plt.close(fig)


def fig_kappa_vs_exp08(thetas, phis, ls, delta):
    tt, pp = np.meshgrid(np.linspace(0, 90, 181), np.linspace(0, 89, 179), indexing="ij")
    kap = kappa(np.radians(tt), np.radians(pp))
    sel = [0.8, 1.5, 4.0, 8.0]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
    th_line = np.linspace(0, 90, 400)
    for ax, lv in zip(axes, sel):
        k = int(np.argmin(np.abs(ls - lv)))
        ax.contourf(tt, pp, np.sign(kap), levels=[-2, 0, 2], colors=["#c6dbef", "#fcbba1"], alpha=0.8)
        ax.plot(th_line, phi_crit_theory_deg(np.radians(th_line)), "k-", lw=1.5)
        ax.axvline(math.degrees(math.acos(math.sqrt(0.4))), color="k", ls=":", lw=1)
        T, P = np.meshgrid(thetas, phis, indexing="ij")
        s = np.sign(delta[:, :, k])
        ax.scatter(T[s > 0], P[s > 0], marker="^", s=10, c="r", label="exp08 symplectic")
        ax.scatter(T[s < 0], P[s < 0], marker="v", s=10, c="b", label="exp08 antiplectic")
        ax.set_title(rf"$\ell^*={lv:g}$")
        ax.set_xlabel(r"$\theta$ [deg]")
        ax.set_xlim(-2, 92)
        ax.set_ylim(-2, 87)
    axes[0].set_ylabel(r"$\phi$ [deg]")
    axes[0].legend(loc="upper right", framealpha=0.9)
    fig.savefig(FIG_DIR / "fig_kappa_vs_exp08.pdf")
    plt.close(fig)


def boundary_from_map(thetas, phis, dmap):
    """phi 方向の Delta の符号変化を線形補間して phi_crit(theta) を返す (exp08 と同じ手順)。"""
    out = []
    for i, t in enumerate(thetas):
        s = np.sign(dmap[i])
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        if len(idx) == 0 or t > 89.0:
            continue
        j = idx[0]
        d0, d1 = dmap[i, j], dmap[i, j + 1]
        out.append((t, phis[j] + (phis[j + 1] - phis[j]) * d0 / (d0 - d1)))
    return np.array(out)


def fig_boundary(boundary, thetas, phis, ls, d_ex):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    th = np.linspace(0, 90, 400)
    cmap = plt.get_cmap("viridis")
    keys = [0.8, 1.5, 4.0, 8.0]
    for ax in axes:
        ax.set_xlabel(r"$\theta$ [deg]")
        ax.set_xlim(0, 90)
        ax.set_ylim(0, 65)
    axes[0].plot(th, phi_crit_theory_deg(np.radians(th)), "k-", lw=2, label=r"far-field theory: $\tan^2\phi=5\cos^2\theta-2$")
    for n, lv in enumerate(keys):
        col = cmap(n / (len(keys) - 1))
        d = np.array(sorted(boundary[lv]))
        d = d[d[:, 0] < 89.0]
        for ax in axes:
            ax.plot(d[:, 0], d[:, 1], "o", ms=4, color=col, label=rf"exp08 $\ell^*={lv:g}$")
        k = int(np.argmin(np.abs(ls - lv)))
        b = boundary_from_map(thetas, phis, d_ex[:, :, k])
        if len(b):
            axes[1].plot(b[:, 0], b[:, 1], "-", lw=1.5, color=col, label=rf"exact-kernel theory $\ell^*={lv:g}$")
    axes[0].set_ylabel(r"$\phi_{\rm crit}$ [deg]")
    axes[0].set_title("(a) far-field 1st-order theory")
    axes[1].set_title("(b) 1st-order theory with exact Blake kernel")
    axes[0].legend(loc="lower left", fontsize=7)
    axes[1].legend(loc="lower left", fontsize=7, ncol=2)
    fig.savefig(FIG_DIR / "fig_boundary_theory_vs_exp08.pdf")
    plt.close(fig)


def fig_persistence():
    th = np.linspace(0, 89.9, 500)
    t = np.radians(th)
    tc = math.degrees(math.acos(math.sqrt(0.4)))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    cmap = plt.get_cmap("plasma")
    for n, pd in enumerate([0, 20, 40, 60, 80]):
        p = math.radians(pd)
        axes[0].plot(th, kappa(t, p) / np.cos(t), color=cmap(n / 5), label=rf"$\phi={pd}^\circ$")
    axes[0].axhline(0, color="gray", lw=0.6)
    axes[0].axvline(tc, color="r", ls="--", lw=1)
    axes[0].set_xlabel(r"$\theta$ [deg]")
    axes[0].set_ylabel(r"$\kappa/\cos\theta=\cos^2\phi(2-5\cos^2\theta)+\sin^2\phi$")
    axes[0].set_title(r"(a) sign-determining bracket")
    axes[0].legend(fontsize=7)
    ratio = 2.0 / 3.0 * np.tan(t) ** 2
    axes[1].semilogy(th, ratio, "k-", lw=2)
    axes[1].axhline(1, color="gray", lw=0.8)
    axes[1].axvline(tc, color="r", ls="--", lw=1)
    axes[1].set_xlabel(r"$\theta$ [deg]")
    axes[1].set_ylabel(r"orientation / distance $=\frac{2}{3}\tan^2\theta$")
    axes[1].set_title(r"(b) monotonic growth of the orientation effect")
    axes[1].set_xlim(0, 90)
    fig.savefig(FIG_DIR / "fig_persistence.pdf")
    plt.close(fig)


def fig_qmax_phi0(thetas, phis, ls, qmax):
    j0 = int(np.argmin(np.abs(phis - 0.0)))
    th = np.linspace(0, 90, 400)
    t = np.radians(th)
    pred = np.abs(np.cos(t) * (2.0 - 5.0 * np.cos(t) ** 2)) / 3.0
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.semilogy(th, pred, "k-", lw=2, label=r"theory $|\kappa(\theta,0)|/3$")
    cmap = plt.get_cmap("viridis")
    keys = [0.8, 1.5, 4.0, 8.0]
    for n, lv in enumerate(keys):
        k = int(np.argmin(np.abs(ls - lv)))
        q = qmax[:, j0, k]
        ax.semilogy(thetas, q / q[0], "o-", ms=3, color=cmap(n / (len(keys) - 1)), label=rf"exp08 $\ell^*={lv:g}$")
    ax.axvline(math.degrees(math.acos(math.sqrt(0.4))), color="r", ls="--", lw=1)
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel(r"$Q_{\max}(\theta)/Q_{\max}(0)$  ($\phi=0$)")
    ax.set_xlim(0, 90)
    ax.set_ylim(1e-4, 2)
    ax.legend(loc="lower left")
    fig.savefig(FIG_DIR / "fig_qmax_phi0_vs_theta.pdf")
    plt.close(fig)


def fig_phistar(thetas, phis, ls, qmax):
    th = np.linspace(0, 90, 181)
    ph = np.radians(np.linspace(0, 89, 891))
    star = []
    for t in np.radians(th):
        g = np.cos(ph) ** 2 * np.abs(kappa(t, ph))
        star.append(math.degrees(ph[int(np.argmax(g))]))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(th, star, "k-", lw=2, label=r"theory: argmax$_\phi\ \cos^2\phi\,|\kappa|$")
    cmap = plt.get_cmap("viridis")
    keys = [0.8, 1.5, 4.0, 8.0]
    for n, lv in enumerate(keys):
        k = int(np.argmin(np.abs(ls - lv)))
        ps = phis[np.argmax(qmax[:, :, k], axis=1)]
        ax.plot(thetas, ps, "o--", ms=3, lw=0.8, color=cmap(n / (len(keys) - 1)), label=rf"exp08 $\ell^*={lv:g}$")
    ax.set_xlabel(r"$\theta$ [deg]")
    ax.set_ylabel(r"$\phi^*(\theta)$ at fixed $\ell^*$ [deg]")
    ax.set_xlim(0, 90)
    ax.legend(loc="upper right")
    fig.savefig(FIG_DIR / "fig_phistar_vs_theta.pdf")
    plt.close(fig)


def fig_delta_maps(thetas, phis, ls, delta, d_th, d_ex):
    sel_t = [0, 30, 45, 60, 75]
    rows = [(d_th, "far-field theory"), (d_ex, "exact-kernel theory"), (delta, "exp08")]
    fig, axes = plt.subplots(len(rows), len(sel_t), figsize=(13, 7.6), sharex=True, sharey=True)
    for c, tv in enumerate(sel_t):
        i = int(np.argmin(np.abs(thetas - tv)))
        for r, (data, name) in enumerate(rows):
            ax = axes[r, c]
            im = ax.pcolormesh(ls, phis, data[i] / np.pi, cmap="RdBu_r", vmin=-1, vmax=1, shading="nearest")
            ax.contour(ls, phis, data[i] / np.pi, levels=[0], colors="k", linewidths=1)
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(rf"$\theta={tv}^\circ$")
            if c == 0:
                ax.set_ylabel(f"{name}\n" + r"$\phi$ [deg]")
            if r == len(rows) - 1:
                ax.set_xlabel(r"$\ell^*$")
    fig.colorbar(im, ax=axes, label=r"$\Delta/\pi$", shrink=0.8)
    fig.savefig(FIG_DIR / "fig_delta_map_theory_vs_exp08.pdf")
    plt.close(fig)


def fig_q_delta_curve():
    """phi=0, l*=4 で Q_eps(delta) の theta 依存 (sin delta の振幅の符号反転)。"""
    deltas = np.linspace(-np.pi, np.pi, 721)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    cmap = plt.get_cmap("coolwarm")
    for n, tv in enumerate([0, 30, 45, 55, 70]):
        q = q_first_order(math.radians(tv), 0.0, 4.0, deltas)
        ax.plot(deltas / np.pi, q / 1e-5, color=cmap(n / 4), label=rf"$\theta={tv}^\circ$")
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.set_xlabel(r"$\delta/\pi$")
    ax.set_ylabel(r"$Q_\varepsilon$ [$10^{-5}$]  ($\phi=0,\ \ell^*=4$)")
    ax.legend()
    fig.savefig(FIG_DIR / "fig_q_delta_theory.pdf")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    thetas, phis, ls, delta, qmax = load_exp08()
    boundary = load_boundary()

    fig_mechanism()
    fig_persistence()
    fig_kappa_vs_exp08(thetas, phis, ls, delta)
    fig_qmax_phi0(thetas, phis, ls, qmax)
    fig_phistar(thetas, phis, ls, qmax)
    fig_q_delta_curve()

    d_th, q_th = theory_maps(thetas, phis, ls)
    d_ex, q_ex = theory_maps(thetas, phis, ls, n_delta=360, q_func=q_first_order_exact)
    fig_delta_maps(thetas, phis, ls, delta, d_th, d_ex)
    fig_boundary(boundary, thetas, phis, ls, d_ex)

    agree = np.sign(d_th) == np.sign(delta)
    agree_ex = np.sign(d_ex) == np.sign(delta)
    le85 = thetas <= 85
    stats = {
        "sign_agreement_all": float(np.mean(agree)),
        "sign_agreement_by_l": {f"{l:g}": float(np.mean(agree[:, :, k])) for k, l in enumerate(ls)},
        "sign_agreement_theta_le_85": float(np.mean(agree[le85])),
        "exact_sign_agreement_all": float(np.mean(agree_ex)),
        "exact_sign_agreement_theta_le_85": float(np.mean(agree_ex[le85])),
        "exact_sign_agreement_by_l_theta_le_85": {
            f"{l:g}": float(np.mean(agree_ex[le85][:, :, k])) for k, l in enumerate(ls)
        },
        "qmax_ratio_exp08_over_theory_phi0_theta0": {
            f"{l:g}": float(qmax[0, 0, k] / q_th[0, 0, k]) for k, l in enumerate(ls)
        },
        "qmax_ratio_exp08_over_exact_theory_phi0_theta0": {
            f"{l:g}": float(qmax[0, 0, k] / q_ex[0, 0, k]) for k, l in enumerate(ls)
        },
        "qmax_ratio_exp08_over_exact_median_theta_le_85": {
            f"{l:g}": float(np.median(qmax[le85][:, :, k] / q_ex[le85][:, :, k])) for k, l in enumerate(ls)
        },
        "boundary_exact": {
            f"{lv:g}": boundary_from_map(thetas, phis, d_ex[:, :, int(np.argmin(np.abs(ls - lv)))]).tolist()
            for lv in (0.8, 1.5, 4.0, 8.0)
        },
    }
    boundary_tbl = {}
    for lv in (0.8, 1.5, 4.0, 8.0):
        if lv in boundary:
            boundary_tbl[f"{lv:g}"] = sorted(boundary[lv])
    stats["boundary_exp08"] = boundary_tbl
    stats["boundary_theory"] = {
        f"{t:g}": float(phi_crit_theory_deg(np.radians(np.array([t])))[0]) for t in thetas
    }
    with open(FIG_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("boundary")}, indent=2))


if __name__ == "__main__":
    main()
