import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

from ms_plot_style import (
    STYLE as S,
    apply_global_style,
    new_figure,
    style_axis,
    style_legend,
    save_figure,
)


# =========================
# 0. Apply unified plotting style
# =========================
apply_global_style(S)


# =========================
# 1. Parameters
# =========================
sc, sc1 = 50, 1
dr = 0.066 * sc1
Ce = 30000
ar = 0.0042 * sc1
rhoe = 4.5e-5 * sc
ae0 = 10000                 # changed from 10 to 10000
deltae = 1.44e-3 * sc


# =========================
# 2. Exact fixed point
# =========================
K = deltae * (ar / dr) - rhoe
b_coeff = (K * Ce) / rhoe
Z = (27 * ae0 * rhoe**2) / (2 * K**3 * Ce**2)
arg = np.clip(-1 + Z, -1, 1)

E_st = np.real(
    (b_coeff / 3.0)
    * (2.0 * np.cos(np.arccos(arg) / 3.0) - 1.0)
)
R_st = (ar / dr) * E_st

print(f"Stable fixed point: E* = {E_st:.6f}, R* = {R_st:.6f}")


# =========================
# 3. System definition
# =========================
def rhs(t, y):
    E, R = y
    dE = ae0 + rhoe * E**2 * (1 - E / Ce) - deltae * E * R
    dR = ar * E - dr * R
    return [dE, dR]


# =========================
# 4. Nullclines
# =========================
def RnullE(E):
    E = np.asarray(E)
    return (
        ae0 + rhoe * E**2 * (1 - E / Ce)
    ) / (deltae * E)


# Dense sampling near the divergent E -> 0 branch
E_small = np.geomspace(1e-3, 1000, 2500)
E_mid = np.linspace(1000, 3000, 800)
E_large = np.linspace(3000, Ce, 3500)
E_range = np.unique(np.concatenate([E_small, E_mid, E_large]))

R_null_E = RnullE(E_range)
R_null_R = (ar / dr) * E_range


# =========================
# 5. Time setup
# =========================
dt = 0.01
t_end = 200.0
t_eval = np.arange(0.0, t_end + dt, dt)


# =========================
# 6. Main relapse trajectory
# =========================
# At ae0 = 10000, the fixed point is (approximately 2007.10, 127.72).
# The original +80 perturbation remains below the excitation threshold and
# only produces a small local return. Here the initial condition is shifted
# slightly farther to the right so that the outgoing and returning branches
# remain visually separated near the stable fixed point.
flare_kick = 1500.0
IC_flare = [E_st + flare_kick, R_st]

sol_main = solve_ivp(
    rhs,
    (0.0, t_end),
    IC_flare,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-10,
    max_step=dt,
)

E_traj, R_traj = sol_main.y


# =========================
# 7. Background gray trajectories
# =========================
gray_entries = []

E_seed = np.array([1200, 3500, 8000, 12000])
dE_seed = np.array([120, 180, 260, 320])

for e0, de in zip(E_seed, dE_seed):
    r0 = float(RnullE(e0))
    gray_entries.append(([max(1e-3, e0 - de), r0], "left_of_rising"))
    gray_entries.append(([min(Ce - 1e-3, e0 + de), r0], "right_of_rising"))

for r0 in [60, 140, 220, 295]:
    gray_entries.append(([30000, r0], "right_boundary"))

gray_solutions = []

for ic, kind in gray_entries:
    sol_gray = solve_ivp(
        rhs,
        (0.0, t_end),
        ic,
        t_eval=t_eval,
        rtol=1e-7,
        atol=1e-9,
        max_step=dt,
    )
    gray_solutions.append((sol_gray.y, kind))

# Additional lower-half trajectories.  They start at the left boundary and
# are plotted only up to their first rightward turning point.  This fills the
# region below the main relapse loop without adding another bundle of nearly
# overlapping return trajectories in the upper half of the phase plane.
for r0 in [25, 50, 75, 100]:
    t_lower_end = 5.0
    t_lower_eval = np.arange(0.0, t_lower_end + dt, dt)

    sol_lower = solve_ivp(
        rhs,
        (0.0, t_lower_end),
        [0.0, r0],
        t_eval=t_lower_eval,
        rtol=1e-7,
        atol=1e-9,
        max_step=dt,
    )

    i_turn = int(np.argmax(sol_lower.y[0]))
    lower_segment = sol_lower.y[:, :i_turn + 1]
    gray_solutions.append((lower_segment, "lower_outbound"))


# =========================
# 8. Helper: arrows
# =========================
def add_arrows_on_line(
    ax,
    x,
    y,
    fractions,
    color="k",
    lw=1.0,
    alpha=1.0,
    mutation_scale=10,
    zorder=5,
    half_window=4,
):
    x = np.asarray(x)
    y = np.asarray(y)

    if len(x) < 10:
        return

    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(ds)])

    if s[-1] <= 0:
        return

    for frac in fractions:
        target = frac * s[-1]
        i = np.searchsorted(s, target)
        i = np.clip(i, half_window + 1, len(x) - half_window - 2)

        i0 = i - half_window
        i1 = i + half_window

        ax.annotate(
            "",
            xy=(x[i1], y[i1]),
            xytext=(x[i0], y[i0]),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=lw,
                alpha=alpha,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=mutation_scale,
            ),
            zorder=zorder,
        )


# =========================
# 9. Figure setup
# =========================
fig = new_figure(
    width_mm=S.fig.phase_width_mm,
    height_mm=S.fig.phase_height_mm,
    dpi=S.fig.preview_dpi,
    S=S,
)

ax = fig.add_axes([0.19, 0.18, 0.75, 0.73])


# =========================
# 10. Draw gray trajectories
# =========================
for yy, kind in gray_solutions:
    ax.plot(
        yy[0],
        yy[1],
        color=S.col.gray,
        lw=S.lw.background,
        zorder=1,
        solid_capstyle="round",
    )

    if kind == "left_of_rising":
        fractions = [0.4]
        half_window = 2
    elif kind == "right_of_rising":
        fractions = [0.1]
        half_window = 2
    elif kind == "lower_outbound":
        fractions = [0.42]
        half_window = 2
    else:
        fractions = [0.07]
        half_window = 2

    add_arrows_on_line(
        ax,
        yy[0],
        yy[1],
        fractions=fractions,
        color=S.col.gray,
        lw=S.lw.background_arrow,
        alpha=0.82,
        mutation_scale=8,
        zorder=2,
        half_window=half_window,
    )


# =========================
# 11. Draw nullclines
# =========================
line_E, = ax.plot(
    E_range,
    R_null_E,
    color=S.col.blue,
    lw=S.lw.main,
    label=r"$\mathrm{T}_{\mathrm{e}}$ nullcline",
    zorder=6,
    solid_capstyle="round",
)

line_R, = ax.plot(
    E_range,
    R_null_R,
    color=S.col.orange,
    lw=S.lw.secondary,
    label=r"$\mathrm{T}_{\mathrm{r}}$ nullcline",
    zorder=6,
    solid_capstyle="round",
)


# =========================
# 12. Draw main trajectory
# =========================
line_traj, = ax.plot(
    E_traj,
    R_traj,
    color=S.col.black,
    lw=S.lw.trajectory,
    label="Relapse trajectory",
    zorder=7,
    solid_capstyle="round",
)

add_arrows_on_line(
    ax,
    E_traj,
    R_traj,
    fractions=[0.12, 0.57, 0.85, 0.98],
    color=S.col.black,
    lw=0.2,
    alpha=1.0,
    mutation_scale=18,
    zorder=8,
    half_window=4,
)


# =========================
# 13. Stable fixed-point marker
# =========================
ax.plot(
    E_st,
    R_st,
    marker="o",
    ms=S.marker.stable_size,
    mfc=S.col.black,
    mec=S.col.black,
    zorder=10,
)


# =========================
# 14. Axes
# =========================
ax.set_xlim(-100, Ce)
ax.set_ylim(0, 300)

ax.set_xlabel(r"Effector T cells $T_{\mathrm{e}}$ $(\mu \mathrm{L}^{-1})$")
ax.set_ylabel(r"Regulatory T cells $T_{\mathrm{r}}$ $(\mu \mathrm{L}^{-1})$")

ax.set_xticks([0, 10000, 20000, 30000])
ax.set_yticks([0, 100, 200, 300])

style_axis(ax, S=S, hide_top_right=True, minor_off=True, grid=False)


# =========================
# 15. Legends
# =========================
# Separate legend blocks reproduce the compact arrangement in the reference
# panel and avoid covering the upward-shifted ae0 = 10000 relapse loop.
leg_traj = ax.legend(
    handles=[line_traj],
    labels=["Trajectory"],
    loc="upper center",
    bbox_to_anchor=(0.36, 1.0),
    frameon=S.legend.frameon,
    facecolor=S.col.white,
    edgecolor="none",
    framealpha=1.0,
    handlelength=S.legend.handlelength,
    borderpad=S.legend.borderpad,
    labelspacing=S.legend.labelspacing,
)
style_legend(leg_traj, S=S)
ax.add_artist(leg_traj)

leg_null = ax.legend(
    handles=[line_E, line_R],
    loc="upper right",
    bbox_to_anchor=(1.03, 1),
    frameon=S.legend.frameon,
    facecolor=S.col.white,
    edgecolor="none",
    framealpha=1.0,
    handlelength=S.legend.handlelength,
    borderpad=S.legend.borderpad,
    labelspacing=S.legend.labelspacing,
)
style_legend(leg_null, S=S)


# =========================
# 16. Export (no inset)
# =========================
save_figure(
    fig,
    basename="MS_phaseplane_ae10000_no_inset",
    S=S,
    save_pdf=True,
    save_svg=True,
    save_png=True,
)

plt.show()
