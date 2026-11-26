
# -*- coding: utf-8 -*-


import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.ticker import LogFormatterMathtext, FuncFormatter
from matplotlib.patches import Patch
from scipy.optimize import brentq
from scipy.integrate import solve_ivp
import warnings

warnings.filterwarnings("ignore")

# ============================================================
# 0. Global Plot Template & Style
# ============================================================
FIG_SIZE_MM = 85.0
FIG_SIZE_INCH = FIG_SIZE_MM / 25.4

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",

    "font.size": 8.0,
    "axes.labelsize": 10.0,
    "axes.titlesize": 9.0,
    "axes.linewidth": 0.85,

    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "xtick.major.width": 0.85,
    "ytick.major.width": 0.85,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,

    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
})


# ============================================================
# 1. Equivalent Parameters
# ============================================================
class Params:
    Ce = 30000.0
    Cd = 1200000.0

    sca_d = 1
    ae0 = 10
    aed = 0.07
    rhoe = 0.00225
    deltae = 0.072
    ar = 0.0042
    dr = 0.066

    ds = 60000.0
    Ks = 50.0
    deltas = 0.0004
    asg = 0.3
    asd = 0.006

    dp = 4.0
    Kp = 50.0
    deltap = 0.0133
    ap = 0.00183
    sca = 10.0

    rhod = 3.0e-3
    dd = 1.2e-3
    ag = 0.01
    age =1.2
    dg = 0.003
    # age = 0.12 * sca
    # rhod = 3e-4 * sca
p = Params()


def symlog_power_formatter(value, pos):
    """Show 0 and positive integer powers of ten on a symlog axis."""
    if np.isclose(value, 0.0):
        return r"$0$"

    if value < 0.0:
        return ""

    exponent = np.log10(value)
    if np.isclose(exponent, np.round(exponent)):
        return rf"$10^{{{int(np.round(exponent))}}}$"

    return ""


# ============================================================
# 2. Fast ER subsystem & Precomputation
# ============================================================
def fast_E_equation(E, D, p):
    R = (p.ar / p.dr) * E
    return (
        p.ae0
        + p.aed * D
        + p.rhoe * E ** 2 * (1.0 - E / p.Ce)
        - p.deltae * E * R
    )


def solve_E_star_low(D, p, Emax_factor=2.0, nscan=2000):
    Emax = Emax_factor * p.Ce
    Egrid = np.linspace(0.0, Emax, nscan)
    F = fast_E_equation(Egrid, D, p)

    roots = []
    for i in range(len(Egrid) - 1):
        if np.isfinite(F[i]) and np.isfinite(F[i + 1]):
            if F[i] == 0.0:
                roots.append(Egrid[i])
            elif F[i] * F[i + 1] < 0:
                try:
                    rr = brentq(
                        lambda E: fast_E_equation(E, D, p),
                        Egrid[i],
                        Egrid[i + 1],
                        xtol=1e-10
                    )
                    roots.append(rr)
                except ValueError:
                    pass

    roots = [r for r in roots if r >= 0.0]
    return min(roots) if roots else 0.0


Dtab_E = np.linspace(0.0, 1.05 * p.Cd, 800)
Etab = np.array([solve_E_star_low(D, p) for D in Dtab_E])
E0_star = float(Etab[0])


def E_star(D):
    return np.interp(
        np.clip(np.asarray(D, dtype=float), Dtab_E[0], Dtab_E[-1]),
        Dtab_E,
        Etab
    )


# ============================================================
# 3. ODE System Core
# ============================================================
def qssa_PS(D, G, p):
    D_arr = np.maximum(np.asarray(D, dtype=float), 0.0)
    G_arr = np.maximum(np.asarray(G, dtype=float), 0.0)

    B = p.dp * p.Kp + p.deltap * G_arr - p.ap * D_arr
    disc = np.maximum(0.0, B ** 2 + 4.0 * p.dp * p.ap * p.Kp * D_arr)

    P = (-B + np.sqrt(disc)) / (2.0 * p.dp)
    S = (p.asd * D_arr + p.asg * G_arr) / p.ds

    return P, S


def dg_rhs_vec(D, G, age, rhod, p):
    P, S = qssa_PS(D, G, p)

    dD = rhod * S * D * (1.0 - np.asarray(D, dtype=float) / p.Cd) - p.dd * D
    dG = p.ag * (P / (p.Kp + P)) * G + age * E_star(D) - p.dg * G

    return dD, dG


def jacobian_numeric(D0, G0, age, rhod, p):
    hD = max(1.0, 1e-6 * max(1.0, abs(D0)))
    hG = max(1.0, 1e-6 * max(1.0, abs(G0)))

    fDp = np.array(dg_rhs_vec(D0 + hD, G0, age, rhod, p), dtype=float)
    fDm = np.array(dg_rhs_vec(D0 - hD, G0, age, rhod, p), dtype=float)
    fGp = np.array(dg_rhs_vec(D0, G0 + hG, age, rhod, p), dtype=float)
    fGm = np.array(dg_rhs_vec(D0, G0 - hG, age, rhod, p), dtype=float)

    return np.column_stack([
        (fDp - fDm) / (2 * hD),
        (fGp - fGm) / (2 * hG)
    ])


def low_state_is_stable(age, rhod, p):
    G0 = age * E0_star / p.dg
    S0 = (p.asg * G0) / p.ds
    return (rhod * S0 - p.dd) < 0.0


def age_crit_from_rhod(rhod, p):
    return p.dd * p.dg * p.ds / (rhod * p.asg * E0_star)


def G_on_D_nullcline(D, rhod, p):
    D_arr = np.asarray(D, dtype=float)
    denom = rhod * (1.0 - D_arr / p.Cd)
    denom = np.where(denom <= 0.0, np.nan, denom)

    return (p.ds * (p.dd / denom) - p.asd * D_arr) / p.asg


def positive_equilibria(age, rhod, p):
    Dscan = np.concatenate([
        np.linspace(1e-6, 0.99 * p.Cd, 500),
        np.linspace(0.99 * p.Cd, 0.999999 * p.Cd, 800)
    ])

    Gscan = G_on_D_nullcline(Dscan, rhod, p)
    valid = np.isfinite(Gscan) & (Gscan > 0.0)
    Dscan, Gscan = Dscan[valid], Gscan[valid]

    if len(Dscan) < 2:
        return []

    _, Fscan = dg_rhs_vec(Dscan, Gscan, age, rhod, p)

    roots = []
    for i in range(len(Dscan) - 1):
        f1, f2 = Fscan[i], Fscan[i + 1]

        if np.isfinite(f1) and np.isfinite(f2) and (f1 * f2 < 0.0):
            try:
                def f_target(D):
                    g = G_on_D_nullcline(D, rhod, p)
                    return dg_rhs_vec(D, g, age, rhod, p)[1]

                rr = brentq(f_target, Dscan[i], Dscan[i + 1], xtol=1e-10)

                if not any(abs(rr - x) < 1e-4 for x in roots):
                    roots.append(rr)

            except ValueError:
                pass

    eq_list = []
    for Droot in roots:
        Groot = float(G_on_D_nullcline(Droot, rhod, p))

        if Groot > 0.0:
            J = jacobian_numeric(Droot, Groot, age, rhod, p)
            stable = np.all(np.real(np.linalg.eigvals(J)) < 0.0)

            eq_list.append({
                "D": Droot,
                "G": Groot,
                "stable": stable
            })

    return eq_list


def classify_one_point(age, rhod, p):
    low_stable = low_state_is_stable(age, rhod, p)
    eqs = positive_equilibria(age, rhod, p)

    has_positive_stable = any(
        eq["stable"] and eq["D"] > 1e-4
        for eq in eqs
    )

    if low_stable and not has_positive_stable:
        return 0   # Low

    if low_stable and has_positive_stable:
        return 1   # Bistable

    return 2       # High


# ============================================================
# 4. Phase Space Logic: Separatrix & Basin
# ============================================================
def compute_separatrix_from_interior_saddle(
    age, rhod, saddle_pt, p,
    D_bmin, D_max, G_bmin, G_max
):
    D_sad, G_sad = saddle_pt

    J = jacobian_numeric(D_sad, G_sad, age, rhod, p)
    eigvals, eigvecs = np.linalg.eig(J)

    v_stable = np.real(eigvecs[:, np.argmin(np.real(eigvals))])
    v_stable /= np.linalg.norm(v_stable)

    def rev_vector_field(t, state):
        dD, dG = dg_rhs_vec(state[0], state[1], age, rhod, p)
        return [-dD, -dG]

    def make_event(idx, val, dirn):
        def ev(t, y):
            return y[idx] - val
        ev.terminal = True
        ev.direction = dirn
        return ev

    events = [
        make_event(0, D_bmin, 0),
        make_event(0, D_max, 0),
        make_event(1, G_bmin, 0),
        make_event(1, G_max, 0)
    ]

    offset = 1e-4 * np.linalg.norm(saddle_pt)

    start1 = np.array(saddle_pt) + offset * v_stable
    start2 = np.array(saddle_pt) - offset * v_stable

    start1 = np.maximum(start1, [D_bmin * 1.001, G_bmin * 1.001])
    start2 = np.maximum(start2, [D_bmin * 1.001, G_bmin * 1.001])

    sols = []
    for st in [start1, start2]:
        sol = solve_ivp(
            rev_vector_field,
            (0, 1e7),
            st,
            method="Radau",
            events=events,
            rtol=1e-8,
            atol=1e-10,
            max_step=1e5,
            dense_output=True
        )
        sols.append(sol)

    def sample_dense_solution(sol, points_per_step=16):
        """Resample every accepted Radau step using its dense interpolant."""
        if sol.sol is None or len(sol.t) < 2:
            return sol.y

        t_parts = [
            np.linspace(
                sol.t[i],
                sol.t[i + 1],
                points_per_step,
                endpoint=False
            )
            for i in range(len(sol.t) - 1)
        ]
        t_dense = np.concatenate(t_parts + [np.array([sol.t[-1]])])
        return sol.sol(t_dense)

    dense0 = sample_dense_solution(sols[0])
    dense1 = sample_dense_solution(sols[1])

    sep_D = np.concatenate((dense0[0][::-1], [D_sad], dense1[0]))
    sep_G = np.concatenate((dense0[1][::-1], [G_sad], dense1[1]))

    return sep_D, sep_G


def shade_healthy_basin(ax, sep_D, sep_G, D_axis_min):
    order = np.argsort(sep_G)

    sD = sep_D[order]
    sG = sep_G[order]

    unique_G, unique_idx = np.unique(sG, return_index=True)

    if len(unique_G) > 3:
        ax.fill_betweenx(
            unique_G,
            D_axis_min,
            sD[unique_idx],
            color="#eadcc7",
            alpha=0.72,
            zorder=0
        )


def add_phase_trajectories(
    ax, age, rhod, p,
    D_max, G_min, G_max,
    t_max=1600.0,
    half_visible_length=0.18
):
    """Add short, arrowed trajectories seeded uniformly in display space.

    Each seed is integrated both backward and forward, while the arrow indicates
    the physical forward-time direction. Length is measured after mapping the
    axes to the displayed log-scale window, so trajectories remain visually
    balanced even though D and G span several orders of magnitude.
    """
    # A 4 x 3 grid gives moderate density. Logarithmic spacing makes the seeds
    # approximately uniform on the displayed axes rather than in raw units.
    D_seed_values = np.logspace(1, 6.5, 5)
    G_seed_values = np.logspace(3.1, 6.9, 5)
    initial_states = [
        (D0, G0)
        for G0 in G_seed_values
        for D0 in D_seed_values
    ]

    trajectory_color = "#000000"
    t_eval = np.linspace(0.0, t_max, 600)

    def to_view_coordinates(D_traj, G_traj):
        """Approximate the plotted symlog/log coordinates on a 0--1 window."""
        x_view = np.log10(1.0 + D_traj) / np.log10(1.0 + D_max)
        y_view = (
            np.log10(G_traj) - np.log10(G_min)
        ) / (
            np.log10(G_max) - np.log10(G_min)
        )
        return x_view, y_view

    def visible_arc_length(D_traj, G_traj):
        x_view, y_view = to_view_coordinates(D_traj, G_traj)
        ds_view = np.hypot(np.diff(x_view), np.diff(y_view))
        return np.concatenate(([0.0], np.cumsum(ds_view)))

    def make_exit_event(kind):
        def event(t, state):
            D, G = state
            if kind == "D_min":
                return D
            if kind == "D_max":
                return D_max - D
            if kind == "G_min":
                return G - G_min
            return G_max - G

        event.terminal = True
        event.direction = -1
        return event

    exit_events = [
        make_exit_event("D_min"),
        make_exit_event("D_max"),
        make_exit_event("G_min"),
        make_exit_event("G_max")
    ]

    def integrate_branch(initial_state, time_direction):
        """Integrate one branch outward from a seed and trim by visual length."""
        def directed_vector_field(t, state):
            dD, dG = dg_rhs_vec(state[0], state[1], age, rhod, p)
            return [time_direction * dD, time_direction * dG]

        sol = solve_ivp(
            directed_vector_field,
            (0.0, t_max),
            initial_state,
            method="Radau",
            t_eval=t_eval,
            events=exit_events,
            rtol=2e-6,
            atol=1e-8,
            max_step=20.0
        )

        D_traj = np.asarray(sol.y[0], dtype=float)
        G_traj = np.asarray(sol.y[1], dtype=float)

        in_window = (
            np.isfinite(D_traj)
            & np.isfinite(G_traj)
            & (D_traj >= 0.0)
            & (D_traj <= D_max)
            & (G_traj >= G_min)
            & (G_traj <= G_max)
        )

        if len(D_traj) < 2 or not in_window[0]:
            return np.array([]), np.array([])

        outside = np.flatnonzero(~in_window)
        stop = int(outside[0]) if len(outside) else len(D_traj)
        D_traj = D_traj[:stop]
        G_traj = G_traj[:stop]

        if len(D_traj) < 2:
            return np.array([]), np.array([])

        arc_length = visible_arc_length(D_traj, G_traj)
        end = np.searchsorted(
            arc_length,
            half_visible_length,
            side="right"
        )
        end = max(2, min(end, len(D_traj)))
        return D_traj[:end], G_traj[:end]

    def add_forward_arrow(D_forward, G_forward):
        """Place one compact arrow on the forward branch of a trajectory."""
        if len(D_forward) < 3:
            return

        arc_length = visible_arc_length(D_forward, G_forward)
        total_length = arc_length[-1]

        if total_length < 0.018:
            return

        arrow_end_s = min(0.10, 0.72 * total_length)
        arrow_start_s = max(0.0, arrow_end_s - 0.035)

        i_start = int(np.searchsorted(arc_length, arrow_start_s))
        i_end = int(np.searchsorted(arc_length, arrow_end_s))
        i_start = min(i_start, len(D_forward) - 2)
        i_end = max(i_start + 1, min(i_end, len(D_forward) - 1))

        ax.annotate(
            "",
            xy=(D_forward[i_end], G_forward[i_end]),
            xytext=(D_forward[i_start], G_forward[i_start]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=trajectory_color,
                lw=0.60,
                mutation_scale=6.2,
                shrinkA=0.0,
                shrinkB=0.0
            ),
            zorder=2.2
        )

    for initial_state in initial_states:
        D_backward, G_backward = integrate_branch(initial_state, -1.0)
        D_forward, G_forward = integrate_branch(initial_state, 1.0)

        if len(D_backward) < 2 or len(D_forward) < 2:
            continue

        # Reverse the backward branch so the complete curve is ordered in the
        # physical forward-time direction: past -> seed -> future.
        D_full = np.concatenate((D_backward[::-1], D_forward[1:]))
        G_full = np.concatenate((G_backward[::-1], G_forward[1:]))

        ax.plot(
            D_full,
            G_full,
            color=trajectory_color,
            lw=0.55,
            alpha=0.74,
            zorder=2,
            solid_capstyle="round",
            solid_joinstyle="round"
        )

        add_forward_arrow(D_forward, G_forward)


# ============================================================
# 5. Analytic Boundary Computations
# ============================================================
def compute_SN_boundary(rhod_vals, p):
    age_SN = np.zeros_like(rhod_vals)

    D_grid = np.concatenate([
        np.linspace(1e-6, 100, 500),
        np.linspace(100, 0.99 * p.Cd, 2000),
        np.linspace(0.99 * p.Cd, 0.999999 * p.Cd, 1500)
    ])

    E_grid = E_star(D_grid)

    for i, rhod in enumerate(rhod_vals):
        denom = rhod * (1.0 - D_grid / p.Cd)
        valid_D = denom > 0

        D_v = D_grid[valid_D]
        E_v = E_grid[valid_D]
        denom_v = denom[valid_D]

        S_v = p.dd / denom_v
        G_v = (p.ds * S_v - p.asd * D_v) / p.asg

        valid_G = G_v > 0

        D_v = D_v[valid_G]
        E_v = E_v[valid_G]
        G_v = G_v[valid_G]

        if len(D_v) == 0:
            age_SN[i] = np.nan
            continue

        P_v, _ = qssa_PS(D_v, G_v, p)

        H_v = (
            p.dg * G_v
            - p.ag * (P_v / (p.Kp + P_v)) * G_v
        ) / E_v

        age_SN[i] = np.min(H_v)

    return age_SN


# ============================================================
# 6. Dedicated Plotting Functions
# ============================================================
def generate_bifurcation_map(pt_low, pt_bis, pt_high, filename):
    print(f"Computing analytic bifurcation map for {filename}...")

    fig = plt.figure(figsize=(FIG_SIZE_INCH, FIG_SIZE_INCH), dpi=300)
    ax = fig.add_axes([0.22, 0.22, 0.70, 0.70])

    # ============================================================
    # Color scheme
    # ============================================================
    low_color = "#7BA4C6"
    bis_color = "#E3C586"
    high_color = "#C4625D"

    # Axis ranges
    x_min, x_max = 0.0, 2.4
    y_min, y_max = 0.0, 1e-2

    # ============================================================
    # Two analytical boundaries
    # Note: Do not assume in advance which one lies on the left or right
    # ============================================================
    rhod_line = np.logspace(-4, -2, 1400)

    x1 = np.asarray(age_crit_from_rhod(rhod_line, p), dtype=float)
    x2 = np.asarray(compute_SN_boundary(rhod_line, p), dtype=float)

    # For each rhod, identify the left and right boundaries
    x_left = np.minimum(x1, x2)
    x_right = np.maximum(x1, x2)

    # Clip to the display window
    x_left_clip = np.clip(x_left, x_min, x_max)
    x_right_clip = np.clip(x_right, x_min, x_max)

    valid_left = np.isfinite(x_left_clip)
    valid_mid = np.isfinite(x_left_clip) & np.isfinite(x_right_clip)

    # ============================================================
    # Fill the entire background with High, then overlay Bistable and Low
    # This ordering is the clearest and most robust
    # ============================================================
    # High: entire background
    ax.fill_betweenx(
        rhod_line,
        x_min,
        x_max,
        color=high_color,
        linewidth=0,
        zorder=0
    )

    # Bistable: between the two boundaries
    ax.fill_betweenx(
        rhod_line[valid_mid],
        x_left_clip[valid_mid],
        x_right_clip[valid_mid],
        color=bis_color,
        linewidth=0,
        zorder=1
    )

    # Low: to the left of the left boundary
    ax.fill_betweenx(
        rhod_line[valid_left],
        x_min,
        x_left_clip[valid_left],
        color=low_color,
        linewidth=0,
        zorder=2
    )

    # The linear y-axis extends to 0. Because the analytical boundaries involve
    # division at rhod = 0, calculate them from 1e-4 and explicitly mark 0--1e-4 as Low.
    ax.axhspan(
        y_min,
        rhod_line[0],
        color=low_color,
        linewidth=0,
        zorder=2
    )

    # ============================================================
    # Plot the two black boundary lines
    # ============================================================
    ax.plot(
        x1, rhod_line,
        color="black",
        linewidth=1.5,
        zorder=5,
        solid_capstyle="round"
    )

    ax.plot(
        x2, rhod_line,
        color="black",
        linewidth=1.5,
        zorder=5,
        solid_capstyle="round"
    )

    # ============================================================
    # Three representative points: white-filled circles with black edges
    # ============================================================
    point_style = dict(
        marker="o",
        markersize=7.5,
        markerfacecolor="white",
        markeredgecolor="black",
        markeredgewidth=1.6,
        linestyle="None",
        zorder=8
    )

    ax.plot(pt_high[0], pt_high[1], **point_style)
    ax.plot(pt_low[0], pt_low[1], **point_style)
    ax.plot(pt_bis[0], pt_bis[1], **point_style)

    # ============================================================
    # Panel letters
    # G -> High
    # H -> Low
    # I -> Bistable
    # ============================================================
    ax.annotate(
        "G",
        xy=pt_high,
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
        zorder=9
    )

    ax.annotate(
        "H",
        xy=pt_low,
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
        zorder=9
    )

    ax.annotate(
        "I",
        xy=pt_bis,
        xytext=(8, 6),
        textcoords="offset points",
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="black",
        zorder=9
    )

    # ============================================================
    # Legend: standard color patches
    # ============================================================
    legend_handles = [
        Patch(facecolor=low_color, edgecolor="none", label="Low"),
        Patch(facecolor=bis_color, edgecolor="none", label="Bistable"),
        Patch(facecolor=high_color, edgecolor="none", label="High"),
    ]

    lgd = ax.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.035, 0.985),
        frameon=True,
        fancybox=False,
        framealpha=0.88,
        facecolor="white",
        edgecolor="none",
        fontsize=7.2,
        handlelength=1.15,
        handleheight=0.75,
        handletextpad=0.45,
        borderpad=0.35,
        labelspacing=0.35
    )
    lgd.set_zorder(20)

    # ============================================================
    # Axes
    # ============================================================
    ax.set_yscale("linear")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)

    ax.set_xticks([0.0, 0.6, 1.2, 1.8, 2.4])
    ax.set_yticks([0.0, 0.002, 0.004, 0.006, 0.008, 0.010])
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.3f"))
    # ax.set_xticks([0,6,12,18,24])
    ax.set_xlabel(r"Glial activation rate $a_{ge}$")
    ax.set_ylabel(r"Axonal damage growth rate $\rho_d$")

    ax.minorticks_off()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(filename, transparent=False)
    plt.close(fig)

    print(f"Saved {filename}")
def generate_phase_space(age, rhod, filename):
    print(f"Computing Phase Space for {filename}...")

    fig = plt.figure(figsize=(FIG_SIZE_INCH, FIG_SIZE_INCH), dpi=300)
    ax = fig.add_axes([0.22, 0.22, 0.70, 0.70])

    # The physical boundary D=0 must be represented exactly. A pure log axis
    # cannot contain zero, so the D axis uses symlog with a small linear core.
    D_axis_min, G_axis_min = 0.0, 1e3
    # D=0 is an invariant boundary and cannot be reached from D>0 in finite
    # integration time. If the backward integration is forced from D=1 down
    # to an extremely small positive number, G keeps increasing and the red
    # branch is driven all the way to the top of the plotting window. For a
    # faithful and readable display, stop the numerical branch at D=1 and do
    # not append any artificial segment from D=1 to D=0.
    D_bmin, G_bmin = 0.1, 1e3
    D_symlog_linthresh = 1.0
    D_symlog_linscale = (1.0 - 10.0 ** -1) / np.log(10.0)

    D_pmax, G_pmax = 1e7, 1e7

    stable_pts = []
    saddle_pts = []

    G0 = age * E0_star / p.dg

    if low_state_is_stable(age, rhod, p):
        stable_pts.append((0.0, G0))
    else:
        saddle_pts.append((0.0, G0))

    eqs = positive_equilibria(age, rhod, p)

    for eq in eqs:
        if eq["stable"]:
            stable_pts.append((eq["D"], eq["G"]))
        else:
            saddle_pts.append((eq["D"], eq["G"]))

    interior_saddles = [pt for pt in saddle_pts if pt[0] > 1e-3]

    if interior_saddles:
        sep_D, sep_G = compute_separatrix_from_interior_saddle(
            age,
            rhod,
            interior_saddles[0],
            p,
            D_bmin,
            D_pmax,
            G_bmin,
            G_pmax
        )

        shade_healthy_basin(ax, sep_D, sep_G, D_axis_min)

        ax.plot(
            sep_D,
            sep_G,
            color="#C43C39",
            lw=1.8,
            zorder=4,
            solid_capstyle="round",
            solid_joinstyle="round"
        )

    # A moderate number of short, arrowed trajectories show the local flow
    # while remaining behind the nullclines and separatrix.
    add_phase_trajectories(
        ax,
        age,
        rhod,
        p,
        D_pmax,
        G_axis_min,
        G_pmax
    )

    # D-nullcline
    # dD/dt = D * [rhod*S*(1-D/Cd) - dd], so the complete nullcline is the
    # union of the exact boundary branch D=0 and the positive branch below.
    G_D0 = np.logspace(np.log10(G_axis_min), np.log10(G_pmax), 200)

    ax.plot(
        np.zeros_like(G_D0),
        G_D0,
        color="#3B7FB6",
        lw=1.2,
        ls=(0, (6, 3)),
        zorder=8,
        clip_on=False
    )

    D_vals = np.linspace(1e-8, 0.99999 * p.Cd, 3000)
    G_vals = G_on_D_nullcline(D_vals, rhod, p)

    m = (G_vals >= G_axis_min) & (G_vals <= G_pmax)

    ax.plot(
        D_vals[m],
        G_vals[m],
        color="#3B7FB6",
        lw=1.2,
        ls=(0, (6, 3)),
        zorder=3
    )

    # G-nullcline
    D_contour = np.concatenate([
        np.array([0.0]),
        np.logspace(0, 7, 300)
    ])

    DDc, GGc = np.meshgrid(
        D_contour,
        np.logspace(3, 7, 300)
    )

    _, dGdt_c = dg_rhs_vec(DDc, GGc, age, rhod, p)

    ax.contour(
        DDc,
        GGc,
        dGdt_c,
        levels=[0],
        colors=["#D98B2B"],
        linestyles=[(0, (6, 3))],
        linewidths=[1.2],
        zorder=3
    )

    # Stable fixed points
    for Dp, Gp in stable_pts:
        ax.scatter(
            Dp,
            max(Gp, G_axis_min),
            s=55,
            color="black",
            zorder=10,
            clip_on=False
        )

    # Saddle fixed points
    for Dp, Gp in saddle_pts:
        ax.scatter(
            Dp,
            max(Gp, G_axis_min),
            s=60,
            facecolor="white",
            edgecolor="black",
            lw=1.5,
            zorder=11,
            clip_on=False
        )

    ax.set_xscale(
        "symlog",
        linthresh=D_symlog_linthresh,
        linscale=D_symlog_linscale,
        base=10
    )
    ax.set_yscale("log")

    ax.set_xlim(D_axis_min, D_pmax)
    ax.set_ylim(1e3, 1e7)

    ax.set_xticks([0.0, 1e1, 1e3, 1e5, 1e7])
    ax.set_yticks([1e3, 1e5, 1e7])

    ax.xaxis.set_major_formatter(FuncFormatter(symlog_power_formatter))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))

    ax.minorticks_off()

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # The exact D=0 nullcline and the left spine occupy the same data
    # coordinate. Move only the spine outward in display space so the blue
    # dashed line is visible; the nullcline itself remains exactly at D=0.
    ax.spines["left"].set_position(("outward", 4.0))

    ax.set_xlabel(r"Axonal damage $D$")
    ax.set_ylabel(r"DA-glia $G$ (cells $\mu$L$^{-1}$)")

    # As requested:
    # Do not display parameter values in the phase-space plots
    # Do not display G/H/I in the phase-space plots
    # Therefore, do not add ax.text(...) here

    fig.savefig(filename, transparent=False)
    plt.close(fig)

    print(f"Saved {filename}")


# ============================================================
# 7. Main Execution
# ============================================================
if __name__ == "__main__":
    # Three representative points
    pt_low = (0.2, 1.5e-4)
    pt_bis = (1.5, 3.0e-3)
    pt_high = (2.2, 9.0e-3)

    # Three-color map
    generate_bifurcation_map(
        pt_low,
        pt_bis,
        pt_high,
        "Fig1_Bifurcation_Map.pdf"
    )

    # Three phase-space plots
    # Note: Do not display parameter values or G/H/I
    generate_phase_space(
        pt_low[0],
        pt_low[1],
        "Fig2_Phase_Low.pdf"
    )

    generate_phase_space(
        pt_bis[0],
        pt_bis[1],
        "Fig3_Phase_Bistable.pdf"
    )

    generate_phase_space(
        pt_high[0],
        pt_high[1],
        "Fig4_Phase_High.pdf"
    )

    print("All 4 identical square figures generated successfully!")


