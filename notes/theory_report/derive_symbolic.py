"""
理論レポートの導出を sympy で検算する。

1. Blake テンソル (core/hydrodynamics.py と同じ式) の遠方場展開を、任意の水平方向について求める。
2. theta 配置の射影結合核を xi_- について 3 次まで展開する。
3. 1 次流量 Q_eps = -<C dW0/dt>/(pi gamma0^2) を O(l^-6) まで解析的に周期平均し、
   theta=0 で中野らの H1, H2 (式 41, 42) に一致することを確かめる。
"""

from __future__ import annotations

import sympy as sp


def blake_far_field():
    """水平距離 r、方位 (ca, sa) で書いた Blake テンソルの遠方場主要項。"""
    r, z, z0, eps = sp.symbols("r z z0 epsilon", positive=True)
    ca, sa = sp.symbols("c_a s_a", real=True)
    X, Y = r * ca, r * sa
    rho_v = [X, Y, eps * (z - z0)]
    R_v = [X, Y, eps * (z + z0)]
    Rt = [X, Y, -eps * (z + z0)]
    zz0 = eps * z0
    rho = sp.sqrt(r**2 + eps**2 * (z - z0) ** 2)
    R = sp.sqrt(r**2 + eps**2 * (z + z0) ** 2)
    P = [1, 1, -1]
    out = {}
    for (i, j), name in {(0, 0): "G_xx", (0, 2): "G_xz", (2, 0): "G_zx", (2, 2): "G_zz"}.items():
        d = 1 if i == j else 0
        Pij = P[i] if i == j else 0
        P_j3 = -1 if j == 2 else 0
        d_i3 = 1 if i == 2 else 0
        stokes = d / rho + rho_v[i] * rho_v[j] / rho**3
        image = d / R + R_v[i] * R_v[j] / R**3
        sd = 2 * zz0**2 * (Pij / R**3 - 3 * R_v[i] * Rt[j] / R**5)
        dip = 2 * zz0 * (
            (Pij * R_v[2] + P_j3 * R_v[i] - d_i3 * Rt[j]) / R**3
            - 3 * R_v[i] * R_v[2] * Rt[j] / R**5
        )
        G = (stokes - image + sd - dip) / (8 * sp.pi)
        ser = sp.series(G, eps, 0, 5).removeO()
        ser = sp.expand(ser).subs(sa**2, 1 - ca**2)
        lead = None
        for n in range(5):
            cn = sp.simplify(sp.expand(ser.coeff(eps, n)))
            if cn != 0:
                lead = (n, sp.factor(cn))
                break
        out[name] = lead
    return out


def kernel_expansion():
    """K(xi) = cos^2 phi xh^2/rho^5 + sin^2 phi xi xh/rho^5 = sum k_n xi^n / l^(3+n)。"""
    l, x = sp.symbols("ell xi", positive=True)
    c, cp, sp2 = sp.symbols("c c_phi2 s_phi2", real=True)  # c=cos theta, cos^2 phi, sin^2 phi
    xh = l * c + x
    rho2 = xh**2 + l**2 * (1 - c**2)
    K = (cp * xh**2 + sp2 * x * xh) / rho2 ** sp.Rational(5, 2)
    ser = sp.series(K, x, 0, 4).removeO()
    return [sp.factor(sp.expand(ser.coeff(x, n) * l ** (3 + n))) for n in range(4)], (c, cp, sp2)


def trig_avg(expr, t):
    """sin, cos の多項式の周期平均。"""
    expr = sp.expand(expr)
    poly = sp.Poly(expr, sp.sin(t), sp.cos(t))
    total = 0
    for (m, n), coef in poly.terms():
        if m % 2 or n % 2:
            continue
        val = sp.gamma(sp.Rational(m + 1, 2)) * sp.gamma(sp.Rational(n + 1, 2)) / (
            sp.pi * sp.gamma(sp.Rational(m + n + 2, 2))
        )
        total += coef * val
    return sp.expand(total)


def first_order_flux():
    """
    Q_eps = -<C dW0/dt>/(pi gamma0^2) を O(l^-6) まで評価し、
    Q_eps = pref [H1 sin d + H2 sin 2d + H3 sin 3d],  pref = -3 w cos^2 phi/(4 pi^3 g^2)
    の形で H を返す (H は cos^2 phi で割った後の量)。
    """
    l, A, w, g = sp.symbols("ell A omega gamma0", positive=True)
    Ac, As, T = sp.symbols("A_c A_s T", real=True)  # T = tan phi
    t = sp.symbols("vartheta", real=True)
    k, (c, cp, sp2) = kernel_expansion()
    kn = sp.symbols("k0:4")
    xp = -Ac * sp.sin(t)
    xm = As * sp.cos(t)
    x1 = (xp - xm) / 2
    x2 = (xp + xm) / 2
    z1z2 = (1 - x1 * T) * (1 - x2 * T)
    C = sp.Rational(3, 2) / sp.pi * z1z2 * sum(kn[n] * xm**n / l ** (3 + n) for n in range(4))
    Wdot = -w * (Ac * sp.cos(t) + T / 2 * (Ac**2 + As**2) * sp.sin(t) * sp.cos(t))
    avg = trig_avg(C * Wdot, t)
    Q = sp.expand(-avg / (sp.pi * g**2))

    # delta = 2p, Ac = A cos p, As = A sin p として sin(n delta), cos(n delta) 成分へ射影
    p = sp.symbols("p", real=True)
    Qp = sp.expand(Q.subs({Ac: A * sp.cos(p), As: A * sp.sin(p)}))
    pref = -3 * w / (4 * sp.pi**3 * g**2)  # cos^2 phi は k_n 側に含める
    H = {}
    for n in range(0, 4):
        sn = sp.expand(sp.expand_trig(sp.sin(2 * n * p)))
        cn = sp.expand(sp.expand_trig(sp.cos(2 * n * p)))
        b = 2 * trig_avg(Qp * sn, p)
        a = (2 if n else 1) * trig_avg(Qp * cn, p)
        H[f"sin{n}"] = sp.expand(b / pref)
        H[f"cos{n}"] = sp.expand(a / pref)
    return H, kn, k, (c, cp, sp2, T, l, A)


def main():
    print("== Blake far field: (order in z, leading coefficient) ==")
    for name, lead in blake_far_field().items():
        print(name, lead)

    H, kn, k, (c, cp, sp2, T, l, A) = first_order_flux()
    print("\n== kernel coefficients k_n(c=cos theta) ==")
    for n, cn in enumerate(k):
        print(f"k{n} =", cn)

    print("\n== harmonics in terms of k_n (cos^2 phi absorbed in k_n) ==")
    for key, h in H.items():
        if h != 0:
            print(f"{key}:", sp.factor(h))

    sub = {kn[n]: k[n] for n in range(4)}
    Hs = [sp.expand(H[f"sin{n}"].subs(sub)) for n in (1, 2, 3)]
    print("\n== H (theta general) ==")
    for n, h in enumerate(Hs, start=1):
        print(f"H{n}*cos^2phi =", sp.collect(sp.factor_terms(h), l))

    # theta=0 check vs paper: H1 cos^2 phi etc., with cp = 1/(1+T^2), sp2 = T^2/(1+T^2)
    phsub = {cp: 1 / (1 + T**2), sp2: T**2 / (1 + T**2)}
    H1p = sp.pi * A**2 / (2 * l**4) * (3 - T**2) + sp.pi * A**4 / (32 * l**6) * (
        l**2 * T**2 * (3 - T**2) + 60 * (1 - T**2)
    )
    H2p = sp.pi * A**4 / (32 * l**6) * (l**2 * T**2 * (3 - T**2) - 30 * (1 - T**2))
    cp0 = 1 / (1 + T**2)
    print("\ncheck theta=0: H1 - paper =", sp.simplify(Hs[0].subs(c, 1).subs(phsub) / cp0 - H1p))
    print("check theta=0: H2 - paper =", sp.simplify(Hs[1].subs(c, 1).subs(phsub) / cp0 - H2p))
    print("check theta=0: H3 =", sp.simplify(Hs[2].subs(c, 1).subs(phsub)))


if __name__ == "__main__":
    main()
