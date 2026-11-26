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
deltae = 1.44e-3 * sc

# Parameters used for the current phase-space plot
ae0 = 80000

# Reference parameter used to define the "same initial E position"
# That is, the stable point corresponding to the preceding ae0 = 100 plot
ae0_ref_for_IC = 100

# =========================
# 2. Fixed point helper
# =========================
def fixed_point_from_ae0(ae0_value):
    K = deltae * (ar / dr) - rhoe
    b_coeff = (K * Ce) / rhoe
    Z = (27 * ae0_value * rhoe**2) / (2 * K**3 * Ce**2)
    arg = np.clip(-1 + Z, -1, 1)

    E_st_value = np.real(
        (b_coeff / 3.0) *
        (2.0 * np.cos(np.arccos(arg) / 3.0) - 1.0)
    )
    R_st_value = (ar / dr) * E_st_value
    return E_st_value, R_st_value


# Stable point under the current parameters
E_st, R_st = fixed_point_from_ae0(ae0)

# Stable point under the reference parameter, used to construct the "same initial E position"
E_st_ref, R_st_ref = fixed_point_from_ae0(ae0_ref_for_IC)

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
    return (ae0 + rhoe * E**2 * (1 - E / Ce)) / (deltae * E)


# Make the divergent segment on the left smoother
E_small = np.geomspace(1e-3, 1000, 3000)
E_mid   = np.linspace(1000, 3000, 1000)
E_large = np.linspace(3000, Ce, 4000)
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
# 6. Main trajectory
# =========================
# As requested:
# 1) No longer use the original R_st_ref as the initial R value
# 2) Set the initial R value to 50
IC_main = [E_st_ref + 150.0, 50.0]

sol_main = solve_ivp(
    rhs,
    (0.0, t_end),
    IC_main,
    t_eval=t_eval,
    rtol=1e-8,
    atol=1e-10,
    max_step=dt
)

E_traj, R_traj = sol_main.y

# =========================
# 7. Gray background trajectories
# =========================
gray_entries = []

# Left boundary: E = 0.01
for r0 in [20, 60, 120, 200, 300, 400, 480]:
    gray_entries.append(([0.01, r0], "left_boundary"))

# Right boundary: E = 30000
for r0 in [20, 80, 140, 220, 320, 420, 480]:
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
        max_step=dt
    )
    gray_solutions.append((sol_gray.y, kind))

# =========================
# 8. Helper: arrows
# =========================
def add_arrows_on_line(
    ax,
    x,
    y,
    fractions,
    color='k',
    lw=1.0,
    alpha=1.0,
    mutation_scale=10,
    zorder=5,
    half_window=3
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
            '',
            xy=(x[i1], y[i1]),
            xytext=(x[i0], y[i0]),
            arrowprops=dict(
                arrowstyle='-|>',
                color=color,
                lw=lw,
                alpha=alpha,
                shrinkA=0,
                shrinkB=0,
                mutation_scale=mutation_scale
            ),
            zorder=zorder
        )

# =========================
# 9. Figure setup
# =========================
fig = new_figure(
    width_mm=S.fig.phase_width_mm,
    height_mm=S.fig.phase_height_mm,
    dpi=S.fig.preview_dpi,
    S=S
)

ax = fig.add_axes([0.19, 0.18, 0.75, 0.73])

# =========================
# 10. Gray trajectories
# =========================
for yy, kind in gray_solutions:
    ax.plot(
        yy[0],
        yy[1],
        color=S.col.gray,
        lw=S.lw.background,
        zorder=1,
        solid_capstyle='round'
    )

    if kind == "left_boundary":
        fractions = [0.38]
    else:
        fractions = [0.10]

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
        half_window=2
    )

# =========================
# 11. Nullclines
# =========================
line_E, = ax.plot(
    E_range,
    R_null_E,
    color=S.col.blue,
    lw=S.lw.main,
    label=r"$\mathrm{T}_{\mathrm{e}}$ nullcline",
    zorder=6,
    solid_capstyle='round'
)

line_R, = ax.plot(
    E_range,
    R_null_R,
    color=S.col.orange,
    lw=S.lw.secondary,
    label=r"$\mathrm{T}_{\mathrm{r}}$ nullcline",
    zorder=6,
    solid_capstyle='round'
)

# =========================
# 12. Main trajectory
# =========================
line_traj, = ax.plot(
    E_traj,
    R_traj,
    color=S.col.black,
    lw=S.lw.trajectory,
    label="Trajectory",
    zorder=7,
    solid_capstyle='round'
)

add_arrows_on_line(
    ax,
    E_traj,
    R_traj,
    fractions=[0.12, 0.72],
    color=S.col.black,
    lw=0.25,
    alpha=1.0,
    mutation_scale=14,
    zorder=8,
    half_window=4
)

# Note: As requested, do not draw the white marker at the starting point here

# Stable point under the current parameters (solid black marker)
ax.plot(
    E_st,
    R_st,
    marker='o',
    ms=S.marker.stable_size,
    mfc=S.col.black,
    mec=S.col.black,
    zorder=10
)

# =========================
# 13. Axes
# =========================
ax.set_xlim(-100, Ce)
ax.set_ylim(0, 500)

ax.set_xlabel(r'Effector T cells $(\mu \mathrm{L}^{-1})$')
ax.set_ylabel(r'Regulatory T cells $(\mu \mathrm{L}^{-1})$')

ax.set_xticks([0, 10000, 20000, 30000])
ax.set_yticks([0, 100, 200, 300, 400, 500])

style_axis(ax, S=S, hide_top_right=True, minor_off=True, grid=False)

# =========================
# 14. Legend
# =========================
leg = ax.legend(
    handles=[line_E, line_R, line_traj],
    loc="upper right",
    bbox_to_anchor=(1.03, 1.00),
    frameon=S.legend.frameon,
    facecolor=S.col.white,
    edgecolor="none",
    framealpha=1.0,
    handlelength=S.legend.handlelength,
    borderpad=S.legend.borderpad,
    labelspacing=S.legend.labelspacing
)

style_legend(leg, S=S)

# =========================
# 15. Export
# =========================
save_figure(
    fig,
    basename="MS_phaseplane_ae0_80000_unified_style_IC_R50_no_start_dot",
    S=S,
    save_pdf=True,
    save_svg=True,
    save_png=True
)

plt.show()
