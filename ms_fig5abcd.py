

# -*- coding: utf-8 -*-


import numpy as np
import math
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogFormatterMathtext, NullLocator
from scipy.integrate import solve_ivp
from scipy.optimize import brentq


# ============================================================
# 0. Plot style
# ============================================================
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",

    "font.size": 8.5,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "axes.linewidth": 0.70,

    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.major.width": 0.70,
    "ytick.major.width": 0.70,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,

    "legend.fontsize": 8.5,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    "savefig.facecolor": "white",
    "axes.facecolor": "white",

    "path.simplify": False,
    "agg.path.chunksize": 0,
})


# ============================================================
# 0b. Template parameters for axes
# ============================================================
AX_TEMPLATE = {
    "axis_lw": 0.70,

    "tick_length": 2.2,
    "tick_width": 0.70,
    "tick_pad": 2.0,

    "tick_labelsize": 8.0,
    "axis_labelsize": 9.5,

    "symlog_major_ticks": [0.0, 1e1, 1e3, 1e5, 1e7],
}


def mm_to_inch(mm):
    return mm / 25.4


# Widen the figure to leave room for the legend on the right
FIG_W_MM = 125.0
FIG_H_MM = 63.0

LW_AXIS = AX_TEMPLATE["axis_lw"]
LW_SEP = 1.05
LW_TRAJ = 1.05
LW_BURST = 1.05

S_STABLE = 22
S_ORIGIN = 20
S_SADDLE = 34

COL_SEP = "#C43C39"
COL_BASIN = "#eadcc7"
COL_TRAJ = "black"


TS_DOUBLE_COLUMN_WIDTH_MM = 170.0
TS_PANEL_W_MM = TS_DOUBLE_COLUMN_WIDTH_MM / 3.0
TS_PANEL_H_MM = TS_DOUBLE_COLUMN_WIDTH_MM / 3.0
TS_AXES_POSITION = [0.19, 0.22, 0.58, 0.66]

TS_TICK_FONTSIZE = 7.0
TS_LABEL_FONTSIZE = 8.0
TS_LEGEND_FONTSIZE = 6.2
TS_AXIS_LINEWIDTH = 0.70
TS_LINEWIDTH = 0.85
TS_LEGEND_LINEWIDTH = 1.20
TS_TICK_LENGTH = 2.2
TS_GRID_ALPHA = 0.10

TS_COL_E = (0.00, 0.45, 0.70)
TS_COL_R = (0.84, 0.37, 0.00)
TS_COL_P = (0.80, 0.40, 0.00)
TS_COL_S = (0.80, 0.20, 0.80)
TS_COL_D = (0.15, 0.15, 0.15)
TS_COL_G = (0.00, 0.62, 0.38)


# ============================================================
# 1. Parameters
# ============================================================
class Params:
    # E: effector T cells (cells/uL)
    Ce = 30000.0
    ae0 = 10.0
    aed = 0.07
    rhoe = 0.00225 * 0.6
    deltae = 0.072

    # R: regulatory T cells
    ar = 0.0042
    dr = 0.066

    # D: axonal damage (axons/mm^2)
    Cd = 1200000.0
    rhod = 0.009
    dd = 0.0012

    # G: disease-associated glia (cells/uL)
    ag = 0.01
    age = 2.2
    dg = 0.003

    # P: DAMPs/mtDNA (nM), QSSA in reduced/stochastic systems
    dp = 4.0
    Kp = 50.0
    deltap = 0.0133
    ap = 0.00183

    # S: ROS/H2O2 (uM), QSSA in reduced/stochastic systems
    ds = 60000.0
    Ks = 50.0
    deltas = 0.0004
    asg = 0.3
    asd = 0.006

    # Retained scale factors from the supplied parameter block
    sc = 6.0
    sc1 = 0.02
    sc2 = 0.02
    sca = 10.0

    # Additive noise in E:
    # dE = f_E dt + sqrt(2*D_diff) dW
    D_diff = 60.0


p = Params()


# ============================================================
# 2. DGSPER -> DG reduction
# ============================================================
def fast_E_equation(E, D, p):
    """Steady E equation after R*=(ar/dr)E*."""
    R = (p.ar / p.dr) * E
    return (
        p.ae0
        + p.aed * D
        + p.rhoe * E**2 * (1.0 - E / p.Ce)
        - p.deltae * E * R
    )


def solve_E_star_low(D, p, Emax_factor=2.0):
    """Return the positive root of the fast E-R steady-state equation."""
    lower = 0.0
    upper = Emax_factor * p.Ce
    f_lower = fast_E_equation(lower, D, p)
    f_upper = fast_E_equation(upper, D, p)

    # For the supplied parameters the positive branch is unique. Expand the
    # bracket defensively if a later parameter change moves the root.
    while f_lower * f_upper > 0.0 and upper < 100.0 * p.Ce:
        upper *= 1.5
        f_upper = fast_E_equation(upper, D, p)

    if f_lower * f_upper > 0.0:
        raise RuntimeError(f"No bracketed positive fast E-R root at D={D:g}.")

    return brentq(
        lambda E: fast_E_equation(E, D, p),
        lower,
        upper,
        xtol=1e-11,
        rtol=1e-11,
        maxiter=200
    )


# Precompute E*(D), with dense sampling near the low-D saddle region.
Dtab_E = np.concatenate([
    np.linspace(0.0, 2.0e3, 2001),
    np.linspace(2.0e3, 2.0e4, 1801)[1:],
    np.linspace(2.0e4, 1.05 * p.Cd, 2501)[1:]
])
Etab = np.array([solve_E_star_low(D, p) for D in Dtab_E])
E0_star = float(Etab[0])


def E_star(D):
    D_arr = np.asarray(D, dtype=float)
    return np.interp(
        np.clip(D_arr, Dtab_E[0], Dtab_E[-1]),
        Dtab_E,
        Etab
    )


def qssa_PS(D, G, p):
    """Quasi-steady P and S used by both the reduced and stochastic systems."""
    D_arr = np.maximum(np.asarray(D, dtype=float), 0.0)
    G_arr = np.maximum(np.asarray(G, dtype=float), 0.0)

    B = p.dp * p.Kp + p.deltap * G_arr - p.ap * D_arr
    disc = np.maximum(0.0, B**2 + 4.0 * p.dp * p.ap * p.Kp * D_arr)

    P = (-B + np.sqrt(disc)) / (2.0 * p.dp)
    S = (p.asd * D_arr + p.asg * G_arr) / p.ds

    return P, S


def dg_rhs_vec(D, G, p):
    """Two-dimensional DG system after P,S,E,R QSSA reduction."""
    D_arr = np.maximum(np.asarray(D, dtype=float), 0.0)
    G_arr = np.maximum(np.asarray(G, dtype=float), 0.0)
    P, S = qssa_PS(D_arr, G_arr, p)

    dD = (
        p.rhod * S * D_arr * (1.0 - D_arr / p.Cd)
        - p.dd * D_arr
    )

    dG = (
        p.ag * (P / (p.Kp + P)) * G_arr
        + p.age * E_star(D_arr)
        - p.dg * G_arr
    )

    return dD, dG


def dg_rhs(t, y, p):
    D, G = y
    dD, dG = dg_rhs_vec(D, G, p)
    return np.array([float(dD), float(dG)], dtype=float)


# ============================================================
# 3. Nullcline / fixed point helpers for the reduced DG system
# ============================================================
def jacobian_numeric(D0, G0, p):
    hD = max(1.0, 1e-6 * max(1.0, abs(D0)))
    hG = max(1.0, 1e-6 * max(1.0, abs(G0)))

    fDp = np.array(dg_rhs_vec(D0 + hD, G0, p), dtype=float)
    fDm = np.array(dg_rhs_vec(D0 - hD, G0, p), dtype=float)
    fGp = np.array(dg_rhs_vec(D0, G0 + hG, p), dtype=float)
    fGm = np.array(dg_rhs_vec(D0, G0 - hG, p), dtype=float)

    dfdD = (fDp - fDm) / (2.0 * hD)
    dfdG = (fGp - fGm) / (2.0 * hG)

    return np.column_stack([dfdD, dfdG])


def low_DG_equilibrium(p):
    return 0.0, p.age * E0_star / p.dg


def low_state_is_stable(p):
    _, G0 = low_DG_equilibrium(p)
    S0 = p.asg * G0 / p.ds
    return (p.rhod * S0 - p.dd) < 0.0


def G_on_D_nullcline(D, p):
    D_arr = np.asarray(D, dtype=float)
    denom = p.rhod * (1.0 - D_arr / p.Cd)
    denom = np.where(denom > 0.0, denom, np.nan)

    return (
        p.ds * (p.dd / denom)
        - p.asd * D_arr
    ) / p.asg


def positive_equilibria(p):
    D_scan = np.concatenate([
        np.linspace(1e-6, 0.99 * p.Cd, 700),
        np.linspace(0.99 * p.Cd, 0.999999 * p.Cd, 1000)
    ])

    G_scan = G_on_D_nullcline(D_scan, p)
    valid = np.isfinite(G_scan) & (G_scan > 0.0)
    D_scan = D_scan[valid]
    G_scan = G_scan[valid]

    if len(D_scan) < 2:
        return []

    _, F_scan = dg_rhs_vec(D_scan, G_scan, p)
    roots = []

    def target(D):
        G = float(G_on_D_nullcline(D, p))
        return float(dg_rhs_vec(D, G, p)[1])

    for i in range(len(D_scan) - 1):
        f1, f2 = F_scan[i], F_scan[i + 1]

        if not (np.isfinite(f1) and np.isfinite(f2)):
            continue

        if f1 * f2 < 0.0:
            try:
                root = brentq(
                    target,
                    D_scan[i],
                    D_scan[i + 1],
                    xtol=1e-10,
                    rtol=1e-10,
                    maxiter=200
                )
                if not any(abs(root - old) < 1e-4 for old in roots):
                    roots.append(root)
            except ValueError:
                pass

    equilibria = []
    for D_root in roots:
        G_root = float(G_on_D_nullcline(D_root, p))
        J = jacobian_numeric(D_root, G_root, p)
        eigenvalues = np.linalg.eigvals(J)

        equilibria.append({
            "D": D_root,
            "G": G_root,
            "stable": bool(np.all(np.real(eigenvalues) < 0.0)),
            "eigenvalues": eigenvalues,
        })

    return equilibria


def equilibria_for_dd(dd_val, p):
    p.dd = dd_val

    low_point = low_DG_equilibrium(p)
    stable_pts = [low_point] if low_state_is_stable(p) else []
    saddle_pts = [] if low_state_is_stable(p) else [low_point]

    for equilibrium in positive_equilibria(p):
        point = (equilibrium["D"], equilibrium["G"])
        if equilibrium["stable"]:
            stable_pts.append(point)
        else:
            saddle_pts.append(point)

    return stable_pts, saddle_pts


def classify_DG_regime(dd_val, p):
    """Classify the reduced DG phase portrait for the current parameters."""
    stable_pts, saddle_pts = equilibria_for_dd(dd_val, p)

    # D=0 is the boundary equilibrium. Positive-D stable points are the
    # damaged attractors; only positive-D saddles define an interior basin
    # boundary between low- and high-damage attractors.
    D_tol = max(1e-8, 1e-10 * p.Cd)
    low_stable = low_state_is_stable(p)
    positive_stable_pts = [pt for pt in stable_pts if pt[0] > D_tol]
    interior_saddle_pts = [pt for pt in saddle_pts if pt[0] > D_tol]

    if low_stable and positive_stable_pts and interior_saddle_pts:
        regime = "Bistable"
    elif low_stable and not positive_stable_pts:
        regime = "Low"
    elif (not low_stable) and positive_stable_pts:
        regime = "High"
    else:
        regime = "Unresolved"

    return {
        "regime": regime,
        "stable_pts": stable_pts,
        "saddle_pts": saddle_pts,
        "positive_stable_pts": positive_stable_pts,
        "interior_saddle_pts": interior_saddle_pts,
        "low_stable": low_stable,
    }


# ============================================================
# 4. Separatrix helpers
# ============================================================
def resample_curve_log(D, G, n=12000):
    D = np.asarray(D, dtype=float)
    G = np.asarray(G, dtype=float)

    mask = (
        np.isfinite(D) & np.isfinite(G)
        & (D > 0) & (G > 0)
    )

    D = D[mask]
    G = G[mask]

    if len(D) < 3:
        return D, G

    x = np.log10(D)
    y = np.log10(G)

    ds = np.sqrt(np.diff(x)**2 + np.diff(y)**2)
    keep = np.concatenate([[True], ds > 1e-12])

    x = x[keep]
    y = y[keep]

    if len(x) < 3:
        return 10**x, 10**y

    s = np.concatenate([[0.0], np.cumsum(np.sqrt(np.diff(x)**2 + np.diff(y)**2))])

    if s[-1] <= 0:
        return 10**x, 10**y

    s_new = np.linspace(0.0, s[-1], n)

    x_new = np.interp(s_new, s, x)
    y_new = np.interp(s_new, s, y)

    return 10**x_new, 10**y_new


def compute_separatrix(
    saddle_pt,
    p,
    D_min_positive_for_sep=1.0,
    D_max=1e7,
    G_min_positive_for_sep=1.0,
    G_max=1e7,
    tmax=3.0e6,
    n_per_branch=6000,
    n_final=12000,
    max_step_sep=300.0,
    rtol=1e-9,
    atol=1e-11
):
    """
    Compute stable manifold of saddle.

    Integrate the separatrix to 10^0 = 1;
    complete the remaining segment to the axis using a linear extension.
    """
    D_sad, G_sad = saddle_pt

    J = jacobian_numeric(D_sad, G_sad, p)
    eigvals, eigvecs = np.linalg.eig(J)

    stable_idx = np.argmin(np.real(eigvals))
    v = np.real(eigvecs[:, stable_idx])
    v = v / np.linalg.norm(v)

    offset = 1e-5 * np.linalg.norm([D_sad, G_sad])

    starts = [
        np.array([D_sad, G_sad], dtype=float) + offset * v,
        np.array([D_sad, G_sad], dtype=float) - offset * v,
    ]

    def rhs_rev(t, y):
        return -dg_rhs(t, y, p)

    def event_left(t, y):
        return y[0] - D_min_positive_for_sep

    def event_right(t, y):
        return D_max - y[0]

    def event_bottom(t, y):
        return y[1] - G_min_positive_for_sep

    def event_top(t, y):
        return G_max - y[1]

    for ev in [event_left, event_right, event_bottom, event_top]:
        ev.terminal = True
        ev.direction = 0

    branches = []

    for x0 in starts:
        sol = solve_ivp(
            rhs_rev,
            (0.0, tmax),
            x0,
            method="DOP853",
            dense_output=True,
            events=[event_left, event_right, event_bottom, event_top],
            rtol=rtol,
            atol=atol,
            max_step=max_step_sep
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        t_dense = np.linspace(sol.t[0], sol.t[-1], n_per_branch)
        y_dense = sol.sol(t_dense).T

        mask = (
            np.isfinite(y_dense[:, 0])
            & np.isfinite(y_dense[:, 1])
            & (y_dense[:, 0] > 0)
            & (y_dense[:, 1] > 0)
        )

        branches.append(y_dense[mask])

    b1 = branches[0]
    b2 = branches[1]

    sep = np.vstack([
        b1[::-1],
        np.array([[D_sad, G_sad]], dtype=float),
        b2
    ])

    sep_D = sep[:, 0]
    sep_G = sep[:, 1]

    sep_D, sep_G = resample_curve_log(sep_D, sep_G, n=n_final)

    return sep_D, sep_G


def extend_separatrix_to_axes_after_1(
    sep_D,
    sep_G,
    D_axis_min=0.0,
    G_axis_min=0.0,
    D_sep_min=1.0,
    G_sep_min=1.0
):

    D = np.asarray(sep_D, dtype=float).copy()
    G = np.asarray(sep_G, dtype=float).copy()

    if len(D) < 2:
        return D, G

    def prepend_extension(D, G):
        D0, G0 = D[0], G[0]

        d_closeness = abs(np.log10(max(D0, D_sep_min) / D_sep_min))
        g_closeness = abs(np.log10(max(G0, G_sep_min) / G_sep_min))

        if d_closeness <= g_closeness:
            D = np.concatenate([[D_axis_min], D])
            G = np.concatenate([[G0], G])
        else:
            D = np.concatenate([[D0], D])
            G = np.concatenate([[G_axis_min], G])

        return D, G

    def append_extension(D, G):
        D1, G1 = D[-1], G[-1]

        d_closeness = abs(np.log10(max(D1, D_sep_min) / D_sep_min))
        g_closeness = abs(np.log10(max(G1, G_sep_min) / G_sep_min))

        if d_closeness <= g_closeness:
            D = np.concatenate([D, [D_axis_min]])
            G = np.concatenate([G, [G1]])
        else:
            D = np.concatenate([D, [D1]])
            G = np.concatenate([G, [G_axis_min]])

        return D, G

    D, G = prepend_extension(D, G)
    D, G = append_extension(D, G)

    return D, G


def healthy_basin_polygon_from_sep_symlog(
    sep_D,
    sep_G,
    D_left,
    D_max,
    G_bottom,
    G_max,
    D_min_positive=1.0,
    G_min_positive=1.0,
    n_fill=1400
):
    D = np.asarray(sep_D, dtype=float)
    G = np.asarray(sep_G, dtype=float)

    mask = (
        np.isfinite(D) & np.isfinite(G)
        & (D >= D_min_positive) & (D <= D_max)
        & (G >= G_min_positive) & (G <= G_max)
        & (D > 0) & (G > 0)
    )

    D = D[mask]
    G = G[mask]

    if len(D) < 5:
        return None, None

    logD = np.log10(D)
    logG = np.log10(G)

    idx = np.argsort(logG)
    logG_sorted = logG[idx]
    logD_sorted = logD[idx]

    keep = np.concatenate([[True], np.diff(logG_sorted) > 1e-10])
    logG_sorted = logG_sorted[keep]
    logD_sorted = logD_sorted[keep]

    if len(logG_sorted) < 5:
        return None, None

    logG_lo = max(np.log10(G_min_positive), logG_sorted.min())
    logG_hi = min(np.log10(G_max), logG_sorted.max())

    if logG_hi <= logG_lo:
        return None, None

    logG_mid = np.linspace(logG_hi, logG_lo, n_fill)
    logD_mid = np.interp(logG_mid, logG_sorted, logD_sorted)

    D_mid = 10**logD_mid
    G_mid = 10**logG_mid

    D_top = 10**np.interp(logG_hi, logG_sorted, logD_sorted)
    D_bot = 10**np.interp(logG_lo, logG_sorted, logD_sorted)

    G_top = 10**logG_hi
    G_bot = 10**logG_lo

    poly_D = np.concatenate([
        [D_left, D_left, D_top],
        D_mid,
        [D_bot, D_left]
    ])

    poly_G = np.concatenate([
        [G_bottom, G_top, G_top],
        G_mid,
        [G_bottom, G_bottom]
    ])

    return poly_D, poly_G


# ============================================================
# 5. Genuine stochastic trajectory (dynamic D, G, E, R)
# ============================================================
def compute_low_steady_state(p):
    """
    Low-damage initialization with D fixed initially at D0=1.

    State order is [D, G, E, R]. P and S are evaluated by QSSA:
        D0 = 1
        R* = (ar/dr) E*
        G* = (age/dg) E*
    where E* is the low positive root of the fast E-R subsystem.

    This is an initialization helper, not necessarily an exact equilibrium
    of the full dynamic D-G-E-R system because dD/dt can be nonzero at D0.
    """
    D0 = 1.0
    E0 = solve_E_star_low(D0, p)
    R0 = (p.ar / p.dr) * E0
    G0 = (p.age / p.dg) * E0

    return np.array([D0, G0, E0, R0], dtype=float)


def simulate_stochastic_trajectory(
    X0,
    p,
    total_years=60.0,
    days_per_year=365.0,
    dt=0.01,
    random_seed=7,
    output_dt=0.1
):

    if dt <= 0.0:
        raise ValueError("dt must be positive.")
    if total_years <= 0.0:
        raise ValueError("total_years must be positive.")
    if days_per_year <= 0.0:
        raise ValueError("days_per_year must be positive.")

    total_days = days_per_year * total_years
    n_steps = int(round(total_days / dt))
    mismatch = abs(n_steps * dt - total_days)

    if mismatch > 100.0 * np.finfo(float).eps * max(total_days, 1.0):
        raise ValueError("total duration must be an integer multiple of dt.")

    output_stride = max(1, int(round(output_dt / dt)))
    actual_output_dt = output_stride * dt

    if abs(actual_output_dt - output_dt) > (
            100.0 * np.finfo(float).eps * max(output_dt, 1.0)):
        raise ValueError("output_dt must be an integer multiple of dt.")

    n_store_max = n_steps // output_stride + 2

    time_store = np.empty(n_store_max, dtype=float)
    state_store = np.empty((n_store_max, 4), dtype=float)

    D, G, E, R = np.asarray(X0, dtype=float)
    if np.any(np.asarray([D, G, E, R]) < 0.0):
        raise ValueError("All initial state components must be nonnegative.")

    time_store[0] = 0.0
    state_store[0] = [D, G, E, R]
    store_index = 1

    rng = np.random.default_rng(random_seed)
    gaussian_samples = rng.standard_normal(n_steps)
    noise_scale = math.sqrt(2.0 * p.D_diff * dt)

    # Bind parameters locally to reduce the cost of the 2.19 million steps.
    Cd = p.Cd
    Ce = p.Ce
    rhod = p.rhod
    dd = p.dd
    ag = p.ag
    age = p.age
    dg = p.dg
    dp = p.dp
    Kp = p.Kp
    deltap = p.deltap
    ap = p.ap
    ds = p.ds
    asg = p.asg
    asd = p.asd
    ae0 = p.ae0
    aed = p.aed
    rhoe = p.rhoe
    deltae = p.deltae
    ar = p.ar
    dr = p.dr

    num_E_reflections = 0

    for step in range(1, n_steps + 1):
        # P and S QSSA at the current D-G state.
        B = dp * Kp + deltap * G - ap * D
        discriminant = max(0.0, B * B + 4.0 * dp * ap * Kp * D)
        P = (-B + math.sqrt(discriminant)) / (2.0 * dp)
        S = (asd * D + asg * G) / ds

        dD = rhod * S * D * (1.0 - D / Cd) - dd * D
        dG = ag * (P / (Kp + P)) * G + age * E - dg * G
        dE = ae0 + aed * D + rhoe * E * E * (1.0 - E / Ce) - deltae * E * R
        dR = ar * E - dr * R

        D_new = D + dt * dD
        G_new = G + dt * dG
        E_trial = E + dt * dE + noise_scale * gaussian_samples[step - 1]
        R_new = R + dt * dR

        if E_trial < 0.0:
            num_E_reflections += 1


        D = abs(D_new)
        G = abs(G_new)
        E = abs(E_trial)
        R = abs(R_new)

        if not (math.isfinite(D) and math.isfinite(G)
                and math.isfinite(E) and math.isfinite(R)):
            raise RuntimeError(
                f"NaN/Inf encountered at step {step}, t={step * dt:g} day."
            )

        if D > 5.0 * Cd or G > 1.0e8 or E > 5.0 * Ce or R > 1.0e7:
            raise RuntimeError(
                "State exceeded the numerical safety range at "
                f"t={step * dt:g} day: D={D:g}, G={G:g}, E={E:g}, R={R:g}."
            )

        if step % output_stride == 0 or step == n_steps:
            time_store[store_index] = step * dt
            state_store[store_index] = [D, G, E, R]
            store_index += 1

    time_store = time_store[:store_index]
    state_store = state_store[:store_index]

    return {
        "segments": [(time_store, state_store[:, :2])],
        "jumps": [],
        "time_days": time_store,
        "states_DGER": state_store,
        "final_state": state_store[-1].copy(),
        "final_time_days": time_store[-1],
        "initial_state": np.asarray(X0, dtype=float).copy(),
        "dt": dt,
        "output_dt": actual_output_dt,
        "days_per_year": days_per_year,
        "num_steps": n_steps,
        "random_seed": random_seed,
        "num_E_reflections": num_E_reflections,
    }


# ============================================================
# 6. Symlog tick formatter and axis template
# ============================================================
def symlog_power_formatter(value, pos):
    if np.isclose(value, 0.0):
        return r"$0$"

    if value < 0:
        return ""

    exponent = np.log10(value)

    if np.isclose(exponent, np.round(exponent)):
        return rf"$10^{{{int(np.round(exponent))}}}$"

    return ""


def apply_axis_template(ax, template=AX_TEMPLATE):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.spines["left"].set_linewidth(template["axis_lw"])
    ax.spines["bottom"].set_linewidth(template["axis_lw"])

    ax.tick_params(
        direction="out",
        which="major",
        length=template["tick_length"],
        width=template["tick_width"],
        pad=template["tick_pad"],
        labelsize=template["tick_labelsize"]
    )

    ax.minorticks_off()
    ax.grid(False)

    ax.xaxis.label.set_size(template["axis_labelsize"])
    ax.yaxis.label.set_size(template["axis_labelsize"])


# ============================================================
# 7. Plot phase plane
# ============================================================
def plot_phase_with_stochastic_trajectory_symlog(
    stable_pts,
    saddle_pts,
    sep_D,
    sep_G,
    traj,
    D_axis_min=0.0,
    D_axis_max=1e7,
    G_axis_min=0.0,
    G_axis_max=1e7,
    D_sep_min=1.0,
    G_sep_min=1.0,
    symlog_linthresh=10.0,
    outfile="DG_phase_stochastic_trajectory_symlog"
):
    fig = plt.figure(
        figsize=(mm_to_inch(FIG_W_MM), mm_to_inch(FIG_H_MM)),
        dpi=300,
        facecolor="white"
    )

    # Main plot on the left, with space reserved for the legend on the right
    ax = fig.add_axes([0.13, 0.17, 0.50, 0.76])

    sep_D = np.asarray(sep_D, dtype=float)
    sep_G = np.asarray(sep_G, dtype=float)
    has_separatrix = (
        len(sep_D) >= 2
        and len(sep_D) == len(sep_G)
        and np.any(np.isfinite(sep_D) & np.isfinite(sep_G))
    )

    if has_separatrix:
        # A healthy-basin boundary exists only in the bistable regime.
        poly_D, poly_G = healthy_basin_polygon_from_sep_symlog(
            sep_D=sep_D,
            sep_G=sep_G,
            D_left=D_axis_min,
            D_max=D_axis_max,
            G_bottom=G_axis_min,
            G_max=G_axis_max,
            D_min_positive=D_sep_min,
            G_min_positive=G_sep_min,
            n_fill=1400
        )

        if poly_D is not None:
            ax.fill(
                poly_D,
                poly_G,
                facecolor=COL_BASIN,
                edgecolor="none",
                alpha=0.72,
                zorder=0
            )

        # Separatrix is meaningful only when an interior saddle separates two
        # attracting basins. Do not draw the D=0 stable manifold as if it were
        # an interior separatrix in a monostable-high phase portrait.
        sep_D_draw, sep_G_draw = extend_separatrix_to_axes_after_1(
            sep_D,
            sep_G,
            D_axis_min=D_axis_min,
            G_axis_min=G_axis_min,
            D_sep_min=D_sep_min,
            G_sep_min=G_sep_min
        )

        sep_mask = (
            np.isfinite(sep_D_draw) & np.isfinite(sep_G_draw)
            & (sep_D_draw >= D_axis_min) & (sep_D_draw <= D_axis_max)
            & (sep_G_draw >= G_axis_min) & (sep_G_draw <= G_axis_max)
        )

        ax.plot(
            sep_D_draw[sep_mask],
            sep_G_draw[sep_mask],
            color=COL_SEP,
            lw=LW_SEP,
            zorder=3,
            solid_capstyle="round",
            solid_joinstyle="round",
            antialiased=True
        )

    # Genuine stochastic trajectory, down-sampled only for drawing
    for tt, yy in traj["segments"]:
        D = yy[:, 0]
        G = yy[:, 1]

        mask = (
            np.isfinite(D) & np.isfinite(G)
            & (D >= D_axis_min) & (G >= G_axis_min)
            & (D <= D_axis_max) & (G <= G_axis_max)
        )

        if np.any(mask):
            ax.plot(
                D[mask],
                G[mask],
                color=COL_TRAJ,
                lw=LW_TRAJ,
                zorder=5,
                solid_capstyle="round",
                solid_joinstyle="round"
            )

    # Retained empty-jump support keeps the original drawing structure.
    for t_jump, x_before, x_after in traj["jumps"]:
        D0, G0 = x_before
        D1, G1 = x_after

        if (
            np.isfinite(D0) and np.isfinite(G0)
            and np.isfinite(D1) and np.isfinite(G1)
            and D0 >= D_axis_min and G0 >= G_axis_min
            and D1 >= D_axis_min and G1 >= G_axis_min
        ):
            ax.plot(
                [D0, D1],
                [G0, G1],
                color=COL_TRAJ,
                lw=LW_BURST,
                zorder=5,
                solid_capstyle="round",
                solid_joinstyle="round"
            )

    # Stable points, including the low-damage boundary equilibrium
    for Dp, Gp in stable_pts:
        if (Dp >= D_axis_min) and (Gp >= G_axis_min):
            s_here = S_ORIGIN if (np.isclose(Dp, 0.0) and np.isclose(Gp, 0.0)) else S_STABLE

            ax.scatter(
                Dp,
                Gp,
                s=s_here,
                color="black",
                zorder=8,
                clip_on=False
            )

    # Saddle points
    for Dp, Gp in saddle_pts:
        if (Dp >= D_axis_min) and (Gp >= G_axis_min):
            ax.scatter(
                Dp,
                Gp,
                s=S_SADDLE,
                facecolors="white",
                edgecolors="black",
                linewidths=0.85,
                zorder=9,
                clip_on=False
            )

    # Axes: symlog
    ax.set_xscale("symlog", linthresh=symlog_linthresh, linscale=1.0, base=10)
    ax.set_yscale("symlog", linthresh=symlog_linthresh, linscale=1.0, base=10)

    ax.set_xlim(D_axis_min, D_axis_max)
    ax.set_ylim(G_axis_min, G_axis_max)

    ticks = AX_TEMPLATE["symlog_major_ticks"]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)

    ax.xaxis.set_major_formatter(FuncFormatter(symlog_power_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(symlog_power_formatter))

    apply_axis_template(ax)

    ax.set_xlabel(r"Axonal damage $D$ (axons mm$^{-2}$)")
    ax.set_ylabel(r"DA-glia $G$ (cells $\mu$L$^{-1}$)")

    handles = []

    if has_separatrix:
        handles.extend([
            Line2D([0], [0], color=COL_SEP, lw=LW_SEP,
                   label="Separatrix"),
            Patch(facecolor=COL_BASIN, edgecolor="none", alpha=0.72,
                  label="Healthy basin"),
        ])

    handles.append(
        Line2D([0], [0], color=COL_TRAJ, lw=LW_TRAJ,
               label="Stochastic trajectory")
    )

    if stable_pts:
        handles.append(
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor="black", markeredgecolor="black",
                   markersize=4.2, label="Stable steady state")
        )

    if saddle_pts:
        handles.append(
            Line2D([0], [0], marker="o", color="none",
                   markerfacecolor="white", markeredgecolor="black",
                   markeredgewidth=0.85, markersize=4.8,
                   label="Saddle point")
        )

    ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.08, 0.98),
        frameon=False,
        handlelength=2.0,
        borderpad=0.25,
        labelspacing=0.35
    )

    fig.savefig(f"{outfile}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{outfile}.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{outfile}.svg", bbox_inches="tight", pad_inches=0.03)

    # Finalize all vector/raster writers before the next large figure starts.
    plt.close(fig)

    return fig, ax


# ============================================================
# 8. Three time-series panels
# ============================================================
def apply_matlab_dual_axis_template(ax_left, ax_right):

    ax_left.set_position(TS_AXES_POSITION)
    ax_right.set_position(TS_AXES_POSITION)

    ax_left.set_axisbelow(True)
    ax_left.grid(
        axis="y",
        color="black",
        alpha=TS_GRID_ALPHA,
        linestyle="-",
        linewidth=0.5
    )
    ax_left.grid(axis="x", visible=False)
    ax_right.grid(False)

    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["left"].set_visible(False)
    ax_right.spines["bottom"].set_visible(False)

    for spine in ("left", "bottom"):
        ax_left.spines[spine].set_linewidth(TS_AXIS_LINEWIDTH)
        ax_left.spines[spine].set_color("black")

    ax_right.spines["right"].set_linewidth(TS_AXIS_LINEWIDTH)
    ax_right.spines["right"].set_color("black")

    ax_left.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=TS_TICK_LENGTH,
        width=TS_AXIS_LINEWIDTH,
        labelsize=TS_TICK_FONTSIZE,
        colors="black"
    )
    ax_right.tick_params(
        axis="y",
        which="major",
        direction="out",
        length=TS_TICK_LENGTH,
        width=TS_AXIS_LINEWIDTH,
        labelsize=TS_TICK_FONTSIZE,
        colors="black"
    )
    ax_right.tick_params(axis="x", bottom=False, labelbottom=False)

    # MATLAB disables all minor ticks.
    for axis in (ax_left.xaxis, ax_left.yaxis, ax_right.yaxis):
        axis.set_minor_locator(NullLocator())

    formatter = LogFormatterMathtext(base=10.0)
    ax_left.yaxis.set_major_formatter(formatter)
    ax_right.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

    ax_left.xaxis.label.set_fontsize(TS_LABEL_FONTSIZE)
    ax_left.yaxis.label.set_fontsize(TS_LABEL_FONTSIZE)
    ax_right.yaxis.label.set_fontsize(TS_LABEL_FONTSIZE)

    ax_left.xaxis.label.set_color("black")
    ax_left.yaxis.label.set_color("black")
    ax_right.yaxis.label.set_color("black")


def plot_one_matlab_dual_axis_panel(
    time_years,
    left_values,
    right_values,
    left_color,
    right_color,
    left_label,
    right_label,
    legend_labels,
    left_ylim,
    right_ylim,
    left_yticks,
    right_yticks,
    filename
):

    fig = plt.figure(
        figsize=(mm_to_inch(TS_PANEL_W_MM), mm_to_inch(TS_PANEL_H_MM)),
        dpi=300,
        facecolor="white"
    )
    ax_left = fig.add_axes(TS_AXES_POSITION)
    ax_right = ax_left.twinx()

    line_left, = ax_left.plot(
        time_years,
        left_values,
        "-",
        color=left_color,
        linewidth=TS_LINEWIDTH
    )
    line_right, = ax_right.plot(
        time_years,
        right_values,
        "-",
        color=right_color,
        linewidth=TS_LINEWIDTH
    )

    ax_left.set_yscale("log", base=10)
    ax_right.set_yscale("log", base=10)

    ax_left.set_ylim(left_ylim)
    ax_right.set_ylim(right_ylim)
    ax_left.set_yticks(left_yticks)
    ax_right.set_yticks(right_yticks)

    ax_left.set_xlim(0.0, 60.0)
    ax_left.set_xticks([0.0, 20.0, 40.0, 60.0])

    ax_left.set_xlabel("Time (years)")

    ax_left.set_ylabel(left_label, labelpad=-2.0)
    ax_right.set_ylabel(right_label)

    apply_matlab_dual_axis_template(ax_left, ax_right)

    legend = ax_left.legend(
        [line_left, line_right],
        legend_labels,
        loc="upper right",
        frameon=False,
        fontsize=TS_LEGEND_FONTSIZE,
        handlelength=1.0,
        handletextpad=0.45,
        borderpad=0.20,
        labelspacing=0.30
    )
    for line in legend.get_lines():
        line.set_linewidth(TS_LEGEND_LINEWIDTH)

    fig.savefig(
        filename,
        format="pdf",
        facecolor="white",
        transparent=False
    )


    plt.close(fig)

    return fig, ax_left, ax_right


def plot_matlab_time_series_panels(traj, p):

    time_days = traj["time_days"]
    states = traj["states_DGER"]
    time_years = time_days / traj["days_per_year"]

    D = states[:, 0]
    G = states[:, 1]
    E = states[:, 2]
    R = states[:, 3]
    P, S = qssa_PS(D, G, p)

    panel_A = plot_one_matlab_dual_axis_panel(
        time_years=time_years,
        left_values=E,
        right_values=R,
        left_color=TS_COL_E,
        right_color=TS_COL_R,
        left_label=r"Effector T cells $T_e$ ($\mu$L$^{-1}$)",
        right_label=r"Regulatory T cells $T_r$ ($\mu$L$^{-1}$)",
        legend_labels=(r"$T_e$", r"$T_r$"),
        left_ylim=(1e-2, 1e6),
        right_ylim=(1e-2, 1e6),
        left_yticks=[1e-2, 1e0, 1e2, 1e4, 1e6],
        right_yticks=[1e-2, 1e0, 1e2, 1e4, 1e6],
        filename="MS_QSSA_panel_A_ER.pdf"
    )


    panel_B = plot_one_matlab_dual_axis_panel(
        time_years=time_years,
        left_values=P,
        right_values=S,
        left_color=TS_COL_S,
        right_color=TS_COL_P,
        left_label="DAMPs (nM)",
        right_label=r"ROS ($\mu$M)",
        legend_labels=("DAMPs", "ROS"),
        left_ylim=(1e-5, 1e1),
        right_ylim=(1e-1, 1e2),
        left_yticks=[1e-5, 1e-3, 1e-1, 1e1],
        right_yticks=[1e-1, 1e0, 1e1, 1e2],
        filename="MS_QSSA_panel_B_PS.pdf"
    )

    panel_C = plot_one_matlab_dual_axis_panel(
        time_years=time_years,
        left_values=D,
        right_values=G,
        left_color=TS_COL_D,
        right_color=TS_COL_G,
        left_label=r"Axonal damage (axons mm$^{-2}$)",
        right_label=r"DA-glia ($\mu$L$^{-1}$)",
        legend_labels=(r"$D$", r"$G$"),
        left_ylim=(1e-1, 1e7),
        right_ylim=(1e4, 1e7),
        left_yticks=[1e-1, 1e1, 1e3, 1e5, 1e7],
        right_yticks=[1e4, 1e5, 1e6, 1e7],
        filename="MS_QSSA_panel_C_DG.pdf"
    )

    print("Saved MATLAB-matched time-series PDFs:")
    print("  MS_QSSA_panel_A_ER.pdf")
    print("  MS_QSSA_panel_B_PS.pdf")
    print("  MS_QSSA_panel_C_DG.pdf")

    return panel_A, panel_B, panel_C


# ============================================================
# 9. Main
# ============================================================
if __name__ == "__main__":

    # -------------------------
    # Main controls
    # -------------------------
    dd_val = 0.0012
    p.dd = dd_val

    # Start the axes at 0 to ensure that the zero ticks lie at the origin
    D_axis_min = 0.0
    D_axis_max = 1e7
    G_axis_min = 0.0
    G_axis_max = 1e7

    # Linear threshold for the symlog scale
    SYMLOG_LINTHRESH = 15.0

    # Integrate the separatrix to 10^0 = 1, then extend it linearly to the axis
    D_sep_min = 0.1
    G_sep_min = 0.1


    D0_initial = 1.0
    G0_initial = 18000.0
    E0_initial = solve_E_star_low(D0_initial, p)
    R0_initial = (p.ar / p.dr) * E0_initial


    X0 = np.array(
        [D0_initial, G0_initial, E0_initial, R0_initial],
        dtype=float
    )


    X0_MATLAB_ERDG = X0[[2, 3, 0, 1]]

    TOTAL_YEARS = 60.0
    DAYS_PER_YEAR = 365.0
    DT = 0.01
    RANDOM_SEED = 7


    OUTPUT_DT = 0.1

    # -------------------------
    # Phase objects
    # -------------------------
    phase = classify_DG_regime(dd_val, p)
    stable_pts = phase["stable_pts"]
    saddle_pts = phase["saddle_pts"]

    print("Phase-space equilibrium summary")
    print("-------------------------------")
    print(f"regime = {phase['regime']}")
    print(f"low boundary state stable = {phase['low_stable']}")
    print(f"stable points = {stable_pts}")
    print(f"saddle points = {saddle_pts}")

    if phase["regime"] == "Unresolved":
        raise RuntimeError(
            "The equilibrium configuration could not be classified. "
            "Inspect the root scan and Jacobian eigenvalues."
        )

    if phase["regime"] == "Bistable":
        sep_D, sep_G = compute_separatrix(
            phase["interior_saddle_pts"][0],
            p,
            D_min_positive_for_sep=D_sep_min,
            D_max=D_axis_max,
            G_min_positive_for_sep=G_sep_min,
            G_max=G_axis_max,
            tmax=3.0e6,
            n_per_branch=6000,
            n_final=12000,
            max_step_sep=300.0,
            rtol=1e-9,
            atol=1e-11
        )
    else:
        # Monostable Low or High: there is no interior basin boundary.
        sep_D = np.empty(0, dtype=float)
        sep_G = np.empty(0, dtype=float)

    # -------------------------
    # Genuine stochastic trajectory
    # -------------------------
    traj = simulate_stochastic_trajectory(
        X0=X0,
        p=p,
        total_years=TOTAL_YEARS,
        days_per_year=DAYS_PER_YEAR,
        dt=DT,
        random_seed=RANDOM_SEED,
        output_dt=OUTPUT_DT
    )

    print("Simulation summary")
    print("------------------")
    print(f"dd = {p.dd:g}")
    print(f"MATLAB initial state [E, R, D, G] = {X0_MATLAB_ERDG}")
    print(f"initial state [D, G, E, R] = {X0}")
    print(f"D_diff = {p.D_diff:g}")
    print(f"random seed = {RANDOM_SEED}")
    print(f"fixed dt = {traj['dt']:g} day")
    print(f"number of fixed steps = {traj['num_steps']}")
    print(f"output interval = {traj['output_dt']:g} day")
    print(f"final time = {traj['final_time_days'] / traj['days_per_year']:.2f} years")
    print(f"final state [D, G, E, R] = {traj['final_state']}")
    print(f"E reflections at zero = {traj['num_E_reflections']}")

    # -------------------------
    # Plot
    # -------------------------
    plot_phase_with_stochastic_trajectory_symlog(
        stable_pts=stable_pts,
        saddle_pts=saddle_pts,
        sep_D=sep_D,
        sep_G=sep_G,
        traj=traj,
        D_axis_min=D_axis_min,
        D_axis_max=D_axis_max,
        G_axis_min=G_axis_min,
        G_axis_max=G_axis_max,
        D_sep_min=D_sep_min,
        G_sep_min=G_sep_min,
        symlog_linthresh=SYMLOG_LINTHRESH,
        outfile="DG_phase_MATLAB_integrated_stochastic_trajectory_60years"
    )

    # -------------------------
    # Three standalone MATLAB-matched time-series panels
    # -------------------------
    plot_matlab_time_series_panels(traj, p)

    plt.show()




