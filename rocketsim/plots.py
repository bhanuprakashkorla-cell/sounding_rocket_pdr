"""
All the figures. One function per figure so they are easy to find and tweak.

Colour code used everywhere:
  blue dashed = 3DOF ascent, red = 6DOF ascent, green = parachute descent
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle

from .motor import StarGrain

BLUE, RED, GREEN, GREY = "#2b6cb0", "#c53030", "#2f855a", "#4a5568"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6,
})


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _three_way(ax, a3, a6, d, key, scale=1.0, descent=True, ascent_3dof=True, dots_6dof=False):
    """Plot one quantity for 3DOF ascent, 6DOF ascent and descent on one time axis."""
    if dots_6dof:
        ax.plot(a6["t"], a6[key] * scale, ".", color=RED, ms=1.2, label="6DOF ascent")
    else:
        ax.plot(a6["t"], a6[key] * scale, color=RED, label="6DOF ascent")
    if ascent_3dof:
        ax.plot(a3["t"], a3[key] * scale, "--", color=BLUE, label="3DOF ascent")
    if descent:
        ax.plot(d["t"], d[key] * scale, color=GREEN, label="descent (3DOF)")
    ax.set_xlabel("Time [s]")


# ---------------------------------------------------------------------
# Design figures
# ---------------------------------------------------------------------
def layout(veh, path):
    m0, xcg, _, _ = veh.mass_props(0)
    xcp = veh.stability_coeffs(0.3)["Xcp"]
    R, f = veh.R, veh.fins
    fig, ax = plt.subplots(figsize=(11, 3.2))

    # tangent ogive nose + body tube
    xs = np.linspace(0, veh.Ln, 60)
    rho = (R ** 2 + veh.Ln ** 2) / (2 * R)
    ys = np.sqrt(rho ** 2 - (veh.Ln - xs) ** 2) + R - rho
    ax.fill_between(xs, -ys, ys, color="#d9e2ec", ec="k", lw=0.8)
    ax.add_patch(Rectangle((veh.Ln, -R), veh.L - veh.Ln, 2 * R, fc="#eef2f6", ec="k", lw=0.8))
    for side in (1, -1):
        ax.add_patch(Polygon([[f.x_le, side * R], [f.x_le + f.sweep, side * (R + f.span)],
                              [f.x_le + f.sweep + f.ct, side * (R + f.span)], [f.x_le + f.cr, side * R]],
                             fc="#a9bcd0", ec="k", lw=0.8))
    ax.add_patch(Rectangle((veh.prop_x0, -veh.motor.grain.D / 2), veh.prop_len, veh.motor.grain.D,
                           fc="#f6ad55", ec="k", lw=0.6, alpha=0.8))
    ax.text(veh.prop_x0 + 0.04 * veh.L, 0, "propellant", ha="left", va="center", fontsize=8)

    ax.plot(xcg, 0, "o", ms=11, mfc="white", mec="k")
    ax.plot(xcg, 0, "k+", ms=11)
    ax.annotate(f"CG {xcg:.2f} m", (xcg, 0), (xcg, -(R + f.span) * 0.95), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.plot(xcp, 0, "o", ms=9, mfc=RED, mec="k")
    ax.annotate(f"CP {xcp:.2f} m", (xcp, 0), (xcp, (R + f.span) * 0.95), ha="center", fontsize=9,
                arrowprops=dict(arrowstyle="-", lw=0.6))

    ax.set_aspect("equal")
    ax.set_xlim(-0.03 * veh.L, 1.03 * veh.L)
    ax.set_ylim(-(R + f.span) * 1.4, (R + f.span) * 1.4)
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Distance from nose tip [m]")
    ax.set_title(f"{veh.name}: {veh.L:.2f} m long, {veh.d*1e3:.0f} mm diameter, {veh.m0:.1f} kg at lift-off")
    _save(fig, path)


def grain(motor, path):
    g = motor.grain
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    if isinstance(g, StarGrain):
        axs[0].contourf(g.X * 1e3, g.Y * 1e3, np.where(g.inside & ~g.port, g.dist * 1e3, np.nan), 20, cmap="YlOrBr")
        axs[0].contour(g.X * 1e3, g.Y * 1e3, np.where(g.inside, g.dist * 1e3, np.nan),
                       levels=np.arange(0, g.web_max * 1e3, 6), colors="k", linewidths=0.5)
        axs[0].add_patch(Circle((0, 0), g.D / 2 * 1e3, fill=False, lw=1.5))
        axs[0].set_title(f"{g.n}-point star, flame front every 6 mm")
        axs[1].plot(g.webs * 1e3, g.perimeter, color=GREY)
        axs[1].set_ylabel("Burning perimeter [m]")
        axs[1].set_title("Nearly flat until the slivers burn out")
    else:
        D, d0 = g.D * 1e3, g.d0 * 1e3
        axs[0].add_patch(Circle((0, 0), D / 2, fc="#f6ad55", ec="k"))
        axs[0].add_patch(Circle((0, 0), d0 / 2, fc="white", ec="k"))
        for w in np.arange(2, (g.D - g.d0) / 2 * 1e3, 3):
            axs[0].add_patch(Circle((0, 0), d0 / 2 + w, fill=False, ec="k", lw=0.4, ls="--"))
        axs[0].set_xlim(-D / 1.6, D / 1.6)
        axs[0].set_ylim(-D / 1.6, D / 1.6)
        axs[0].set_title(f"BATES segment ({g.N} x {g.L*1e3:.0f} mm)")
        webs = np.linspace(0, g.web_max, 200)
        axs[1].plot(webs * 1e3, [g.burn_area(x) * 1e4 for x in webs], color=GREY)
        axs[1].set_ylabel("Burning area [cm$^2$]")
        axs[1].set_title("Nearly constant: core grows as ends shrink")
    axs[0].set_aspect("equal")
    axs[0].set_xlabel("mm")
    axs[0].set_ylabel("mm")
    axs[0].grid(False)
    axs[1].set_xlabel("Web burned [mm]")
    _save(fig, path)


def motor_performance(motor, path):
    s = motor.summary()
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    axs[0, 0].plot(motor.t, np.maximum(motor.thrust_vac - 101325 * motor.Ae, 0) / 1e3, color=RED, label="sea level")
    axs[0, 0].plot(motor.t, motor.thrust_vac / 1e3, "--", color=GREY, label="vacuum")
    axs[0, 0].set_ylabel("Thrust [kN]")
    axs[0, 0].legend()
    axs[0, 1].plot(motor.t, motor.Pc / 1e6, color=BLUE)
    axs[0, 1].set_ylabel("Chamber pressure [MPa]")
    axs[1, 0].plot(motor.t, motor.Kn, color=GREEN)
    axs[1, 0].set_ylabel("Kn = burning area / throat area")
    axs[1, 1].plot(motor.t, motor.mprop - motor.mburn, color=GREY)
    axs[1, 1].set_ylabel("Propellant left [kg]")
    for a in axs.flat:
        a.set_xlabel("Time [s]")
    fig.suptitle(f"{motor.prop.name}: total impulse {s['I_sl']/1e3:.2f} kN s, "
                 f"Isp {s['Isp_sl']:.0f} s (sea level)")
    _save(fig, path)


def aerodynamics(aero, xcg_full, xcg_empty, path):
    M = aero["M"]
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.5))
    a = axs[0, 0]
    a.plot(M, aero["CD_off"], color="k", lw=2, label="total, coasting")
    a.plot(M, aero["CD_on"], "--", color="k", label="total, motor firing")
    for key, label, c in (("fric", "skin friction", BLUE), ("nose", "nose wave", RED),
                          ("fin", "fin wave", GREEN), ("base", "base", "#b7791f")):
        a.plot(M, aero[key], color=c, label=label)
    a.set_ylabel("$C_D$")
    a.set_title("Drag build-up")
    a.legend(ncol=2, fontsize=8)
    axs[0, 1].plot(M, aero["CNa"], color=BLUE)
    axs[0, 1].set_ylabel("$C_{N\\alpha}$ [1/rad]")
    axs[0, 1].set_title("Normal-force slope")
    axs[1, 0].plot(M, aero["Xcp"], color=RED, label="CP")
    axs[1, 0].axhline(xcg_full, color="k", ls="--", label="CG at lift-off")
    axs[1, 0].axhline(xcg_empty, color=GREY, ls=":", label="CG at burnout")
    axs[1, 0].set_ylabel("Distance from nose [m]")
    axs[1, 0].set_title("Centre of pressure")
    axs[1, 0].legend()
    axs[1, 1].plot(M, aero["Cmq"], label="$C_{mq}$ (pitch damping)")
    axs[1, 1].plot(M, aero["Clp"], label="$C_{lp}$ (roll damping)")
    axs[1, 1].plot(M, aero["Cld"], label="$C_{l\\delta}$ (roll from cant)")
    axs[1, 1].set_title("Damping and roll derivatives")
    axs[1, 1].legend(fontsize=8)
    for a in axs.flat:
        a.set_xlabel("Mach")
    _save(fig, path)


def stability(a6, a3, freq, path):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    axs[0].plot(a6["t"], a6["margin"], color=RED, label="6DOF")
    axs[0].plot(a3["t"], a3["margin"], "--", color=BLUE, label="3DOF")
    axs[0].axhline(1.5, color="k", ls=":", lw=0.8)
    axs[0].set_ylim(0, max(6, a6["margin"].max() * 1.1))
    axs[0].set_ylabel("Static margin [calibres]")
    axs[0].set_title("Static margin (dotted line = 1.5)")
    axs[0].legend()
    axs[1].plot(a6["t"], a6["xcg"], color="k", label="CG")
    axs[1].plot(a6["t"], a6["xcp"], color=RED, label="CP")
    axs[1].set_ylabel("Distance from nose [m]")
    axs[1].set_title("CG and CP during flight")
    axs[1].legend()
    axs[2].plot(a6["t"], freq["f_pitch"], color=BLUE, label="pitch natural frequency")
    axs[2].plot(a6["t"], freq["f_roll"], color=RED, label="roll rate")
    axs[2].set_ylabel("Hz")
    axs[2].set_title("Spin vs pitch frequency")
    axs[2].legend()
    for a in axs:
        a.set_xlabel("Time [s]")
    _save(fig, path)


def loads(case_q, case_acc, path):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    cases = ((case_q, f"max q$\\alpha$: t = {case_q['t']:.1f} s, M {case_q['M']:.2f}, "
                      f"$\\alpha$ = {case_q['alpha_deg']:.1f}°", "-"),
             (case_acc, f"max acceleration: t = {case_acc['t']:.2f} s, {case_acc['ax_g']:.1f} g", "--"))
    for c, label, ls in cases:
        axs[0].plot(c["x"], c["axial"] / 1e3, ls, label=label)
        axs[1].plot(c["x"], c["shear"] / 1e3, ls, label=label)
        axs[2].plot(c["x"], c["bend"] / 1e3, ls, label=label)
    for a, ylabel, title in zip(axs, ("Axial force [kN]  (negative = compression)", "Shear [kN]",
                                      "Bending moment [kN m]"),
                                ("Axial load", "Shear", "Bending moment")):
        a.set_xlabel("Distance from nose [m]")
        a.set_ylabel(ylabel)
        a.set_title(title)
        a.legend(fontsize=7)
    _save(fig, path)


def modes(full, empty, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for i in range(full["shapes"].shape[1]):
        axs[0].plot(full["x"], full["shapes"][:, i], color=f"C{i}",
                    label=f"mode {i+1}: {full['freq'][i]:.1f} Hz full")
        axs[0].plot(empty["x"], empty["shapes"][:, i], ":", color=f"C{i}",
                    label=f"mode {i+1}: {empty['freq'][i]:.1f} Hz empty")
    axs[0].set_xlabel("Distance from nose [m]")
    axs[0].set_ylabel("Deflection (normalised)")
    axs[0].set_title("Free-free bending modes")
    axs[0].legend(fontsize=7)
    axs[1].plot(full["xm"], full["ml"], color="k")
    axs[1].set_ylabel("Mass per length [kg/m]")
    axs[1].set_xlabel("Distance from nose [m]")
    twin = axs[1].twinx()
    twin.plot(full["xm"], full["EI"] / 1e3, color=RED)
    twin.set_ylabel("EI [kN m$^2$]", color=RED)
    twin.grid(False)
    axs[1].set_title("Beam model: mass (black) and stiffness (red)")
    _save(fig, path)


def flutter(a6, flut, path):
    up = a6["t"] <= a6["t"][np.argmax(a6["h"])]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.semilogy(a6["t"][up], flut["Vf"][up], color=RED, label="flutter speed (NACA TN-4197)")
    ax.semilogy(a6["t"][up], flut["V"][up], color="k", label="flight speed")
    ax.set_ylim(10, None)
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Speed [m/s]")
    ax.set_title(f"Fin flutter: smallest margin {flut['min_ratio']:.2f}")
    ax.legend()
    _save(fig, path)


def recovery(d, descent, site_h, path):
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    axs[0].plot(d["Vrel"], (d["h"] - site_h) / 1e3, color=GREEN)
    axs[0].set_xscale("log")
    axs[0].set_xlabel("Speed [m/s]")
    axs[0].set_ylabel("Altitude above ground [km]")
    axs[0].set_title("Descent speed vs altitude")
    axs[1].plot(d["t"], descent["CdS"], color="k")
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Drag area $C_D S$ [m$^2$]")
    axs[1].set_title("Parachute deployments")
    for ev in descent["log"]:
        axs[1].axvline(ev["t"], color=RED, ls=":", lw=0.8)
        axs[0].axhline(ev["h"] / 1e3, color=RED, ls=":", lw=0.8)
    decel = -np.gradient(d["Vrel"], d["t"]) / 9.80665
    axs[2].plot(d["t"], decel, color="#805ad5")
    axs[2].set_xlabel("Time [s]")
    axs[2].set_ylabel("Deceleration [g]")
    axs[2].set_title("Opening loads")
    _save(fig, path)


def trajectory(a6, a3, d, site, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for o, c, ls, label in ((a6, RED, "-", "6DOF ascent"), (a3, BLUE, "--", "3DOF ascent"),
                            (d, GREEN, "-", "descent")):
        axs[0].plot(o["downrange"] / 1e3, (o["h"] - site.h) / 1e3, ls, color=c, label=label)
        axs[1].plot(o["lon_rel"], o["lat_gd"], ls, color=c, label=label)
    axs[0].set_xlabel("Ground range from pad [km]")
    axs[0].set_ylabel("Altitude [km]")
    axs[0].set_title("Trajectory")
    axs[0].legend()
    axs[1].plot(np.degrees(site.lon), np.degrees(site.lat), "k^", label="launch pad")
    axs[1].plot(d["lon_rel"][-1], d["lat_gd"][-1], "kx", ms=9, label="landing")
    axs[1].set_xlabel("Longitude [deg E]")
    axs[1].set_ylabel("Latitude [deg N]")
    axs[1].set_title("Ground track")
    axs[1].ticklabel_format(useOffset=False)
    axs[1].legend(fontsize=8)
    _save(fig, path)


# ---------------------------------------------------------------------
# The 12 trajectory plots asked for in the assignment
# ---------------------------------------------------------------------
def required_plots(a6, a3, d, veh, motor, outdir, prefix=""):
    apogee_idx = len(a6["t"]) - 1

    # (i) ECI position and velocity
    fig, axs = plt.subplots(2, 3, figsize=(13, 6))
    for j, (k, label) in enumerate((("rX", "X"), ("rY", "Y"), ("rZ", "Z"))):
        _three_way(axs[0, j], a3, a6, d, k, 1e-3)
        axs[0, j].set_ylabel(f"r$_{label}$ [km]")
        axs[0, j].ticklabel_format(useOffset=False)
        axs[0, j].set_title(f"Position {label}")
    for j, (k, label) in enumerate((("vX", "X"), ("vY", "Y"), ("vZ", "Z"))):
        _three_way(axs[1, j], a3, a6, d, k)
        axs[1, j].set_ylabel(f"V$_{label}$ [m/s]")
        axs[1, j].set_title(f"Velocity {label}")
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Position and velocity in the inertial (ECI) frame")
    _save(fig, f"{outdir}/{prefix}01_eci_position_velocity.png")

    # (ii) latitude
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    _three_way(axs[0], a3, a6, d, "lat_gc")
    axs[0].plot(a6["t"], a6["lat_gd"], color="k", lw=0.8, label="geodetic")
    axs[0].plot(d["t"], d["lat_gd"], color="k", lw=0.8)
    axs[0].set_ylabel("Latitude [deg]")
    axs[0].ticklabel_format(useOffset=False)
    axs[0].set_title("Geocentric (colour) and geodetic (black)")
    axs[0].legend(fontsize=8)
    for o, c, ls, label in ((a6, RED, "-", "6DOF ascent"), (a3, BLUE, "--", "3DOF ascent"), (d, GREEN, "-", "descent")):
        axs[1].plot(o["t"], o["lat_gd"] - o["lat_gc"], ls, color=c, label=label)
    axs[1].set_xlabel("Time [s]")
    axs[1].set_ylabel("Geodetic minus geocentric [deg]")
    axs[1].ticklabel_format(useOffset=False)
    axs[1].set_title("Difference, due to Earth's flattening")
    _save(fig, f"{outdir}/{prefix}02_latitude.png")

    # (iii) longitude
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    _three_way(axs[0], a3, a6, d, "lon_in")
    axs[0].set_ylabel("Inertial longitude [deg]")
    axs[0].set_title("Inertial longitude (grows with Earth rotation)")
    axs[0].ticklabel_format(useOffset=False)
    axs[0].legend(fontsize=8)
    _three_way(axs[1], a3, a6, d, "lon_rel")
    axs[1].set_ylabel("Earth-fixed longitude [deg]")
    axs[1].set_title("Relative (Earth-fixed) longitude")
    axs[1].ticklabel_format(useOffset=False)
    _save(fig, f"{outdir}/{prefix}03_longitude.png")

    # (iv) altitude
    fig, ax = plt.subplots(figsize=(7, 4))
    _three_way(ax, a3, a6, d, "h", 1e-3)
    ax.set_ylabel("Altitude [km]")
    ax.set_title(f"Altitude: apogee {(a6['h'].max() - a6['h'][0]) / 1e3:.2f} km (6DOF), "
                 f"{(a3['h'].max() - a3['h'][0]) / 1e3:.2f} km (3DOF)")
    ax.legend()
    _save(fig, f"{outdir}/{prefix}04_altitude.png")

    # (v)-(x): ascent only
    t_zoom = min(a6["t"][apogee_idx], motor.burn_time * 4) if motor.mprop > 5 else a6["t"][apogee_idx]
    singles = [("05_flight_path_angle_absolute", "gam_abs", 1, "Flight-path angle [deg]", "Absolute (inertial) flight-path angle"),
               ("06_flight_path_angle_relative", "gam_rel", 1, "Flight-path angle [deg]", "Relative (Earth-fixed) flight-path angle"),
               ("07_azimuth_absolute", "az_abs", 1, "Azimuth [deg]", "Absolute velocity azimuth"),
               ("08_azimuth_relative", "az_rel", 1, "Azimuth [deg]", "Relative velocity azimuth"),
               ("09_dynamic_pressure", "qdyn", 1e-3, "Dynamic pressure [kPa]", "Dynamic pressure"),
               ("10_heat_flux", "heat", 1e-3, "Heat flux [kW/m$^2$]",
                f"Stagnation-point heat flux (Sutton-Graves, nose radius {veh.nose_tip_radius*1e3:.0f} mm)")]
    for name, key, scale, ylabel, title in singles:
        fig, ax = plt.subplots(figsize=(7, 4))
        _three_way(ax, a3, a6, d, key, scale, descent=False)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()
        if key in ("qdyn", "heat"):
            ax.set_xlim(0, t_zoom)
        _save(fig, f"{outdir}/{prefix}{name}.png")

    # (xi) Euler angles
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for j, (k, label) in enumerate((("pitch", "Pitch"), ("yaw", "Yaw (heading)"), ("roll", "Roll"))):
        _three_way(axs[j], a3, a6, d, k, dots_6dof=(k == "roll"))
        axs[j].set_ylabel(f"{label} [deg]")
        axs[j].set_title(label)
    axs[0].legend(fontsize=8)
    fig.suptitle("Euler angles (3-2-1) relative to local North-East-Down. "
                 "In 3DOF the body points along the air velocity with zero roll.", fontsize=10)
    _save(fig, f"{outdir}/{prefix}11_euler_angles.png")

    # (xii) aerodynamic angles
    after_rail = a6["t"] > a6["t"][np.argmax(a6["Vrel"] > 1)]
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for j, (k, label) in enumerate((("aoa", "Angle of attack"), ("beta", "Sideslip"), ("bank", "Bank angle"))):
        _three_way(axs[j], a3, a6, d, k, dots_6dof=(k == "bank"))
        axs[j].set_ylabel(f"{label} [deg]")
        axs[j].set_title(label)
        if k != "bank":
            lim = max(2, np.percentile(np.abs(a6[k][after_rail]), 99.5) * 1.3)
            axs[j].set_ylim(-lim, lim)
    axs[0].legend(fontsize=8)
    fig.suptitle("Aerodynamic angles. Zero by definition in 3DOF; large values near apogee happen "
                 "where dynamic pressure is almost zero.", fontsize=10)
    _save(fig, f"{outdir}/{prefix}12_aero_angles.png")

    # close-up of the boost phase in 6DOF
    zoom = a6["t"] < min(a6["t"][apogee_idx], motor.burn_time * 3 + 2)
    fig, axs = plt.subplots(1, 3, figsize=(14, 3.6))
    axs[0].plot(a6["t"][zoom], a6["aoa"][zoom], color=RED, lw=1, label="angle of attack")
    axs[0].plot(a6["t"][zoom], a6["beta"][zoom], color="k", lw=1, label="sideslip")
    axs[0].set_ylabel("deg")
    axs[0].set_title("6DOF: angle of attack after leaving the rail")
    axs[0].legend()
    early3 = a3["t"] < a6["t"][zoom][-1]
    axs[1].plot(a6["t"][zoom], a6["pitch"][zoom], color=RED, label="6DOF")
    axs[1].plot(a3["t"][early3], a3["pitch"][early3], "--", color=BLUE, label="3DOF")
    axs[1].set_ylabel("deg")
    axs[1].set_title("Pitch angle in the first seconds")
    axs[1].legend()
    axs[2].plot(a6["t"][zoom], a6["p"][zoom] / 360, color="#805ad5")
    axs[2].set_ylabel("Hz")
    axs[2].set_title("6DOF roll rate")
    for a in axs:
        a.set_xlabel("Time [s]")
    _save(fig, f"{outdir}/{prefix}13_boost_phase_attitude.png")
