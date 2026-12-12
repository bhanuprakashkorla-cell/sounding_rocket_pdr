"""
Run the whole PDR analysis and write plots + a results summary.

    python main.py              # both rockets
    python main.py sounding     # just the sounding rocket
    python main.py model        # just the model rocket

Takes about 30 s on a laptop. Output goes to results/<rocket>/.
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from rocketsim import configs, plots
from rocketsim.environment import atmosphere, viscosity
from rocketsim.flight import fly_6dof, fly_3dof, descend, postprocess, set_wind
from rocketsim.structures import (Wall, motor_case, load_case, bending_modes,
                                  fin_flutter, pitch_and_roll_frequency)

ROCKETS = {
    "sounding": ("sounding_rocket", configs.sounding_rocket),
    "model": ("model_rocket", configs.model_rocket),
}


def airframe_walls(key, veh):
    """Load-carrying shells along the body, used for stress and bending stiffness."""
    if key == "model":
        # the whole 78 mm glass-fibre tube carries the loads; the motor is a cartridge inside it
        return [Wall("FG airframe 78 mm x 1.5 mm", 0.0, veh.L + 1e-6, 0.039, 0.0015, 17e9, 210e6, 1850)]
    x_case = veh.prop_x0 - 0.10
    return [Wall("Al-2014 nose/payload skin 3 mm", 0.0, x_case, 0.10, 0.003, 72.4e9, 414e6, 2800),
            Wall("15CDV6 motor case 2 mm", x_case, veh.L - 0.10, 0.10, 0.0020, 205e9, 930e6, 7850),
            Wall("Al-2014 tail can 4 mm", veh.L - 0.10, veh.L + 1e-6, 0.10, 0.004, 72.4e9, 414e6, 2800)]


def to_json(x):
    if isinstance(x, dict):
        return {k: to_json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_json(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


def flight_summary(o, motor, site_h):
    top = np.argmax(o["h"])
    burnout = np.argmin(abs(o["t"] - motor.burn_time))
    powered = (o["t"] < motor.burn_time) & (o["mach"] > 0.2)
    return dict(apogee_m=o["h"][top] - site_h, t_apogee=o["t"][top],
                Vmax=o["Vrel"].max(), Mmax=o["mach"].max(),
                qmax_kPa=o["qdyn"].max() / 1e3, t_qmax=o["t"][np.argmax(o["qdyn"])],
                heat_max_kW=o["heat"].max() / 1e3, heat_load_kJ=np.trapezoid(o["heat"], o["t"]) / 1e3,
                burnout_alt=o["h"][burnout] - site_h, burnout_V=o["Vrel"][burnout],
                range_apogee_km=o["downrange"][top] / 1e3,
                max_acc_g=o["acc_ax"].max() / 9.80665,
                max_aoa_deg=np.abs(np.hypot(o["aoa"], o["beta"])[o["t"] < 0.8 * o["t"][top]]).max(),
                margin_min=o["margin"][powered].min())


def aero_tables(veh, altitude, mach_max, xcg):
    T, _, rho, a = atmosphere(altitude)
    mu = viscosity(T)
    machs = np.linspace(0.05, max(1.3, 1.15 * mach_max), 120)
    table = {k: [] for k in ("CNa", "Xcp", "CD_off", "CD_on", "fric", "nose", "fin", "base", "Cmq", "Clp", "Cld")}
    for M in machs:
        sc = veh.stability_coeffs(M)
        off = veh.drag_breakdown(M, rho, M * a, mu, False)
        on = veh.drag_breakdown(M, rho, M * a, mu, True, veh.motor.Ae)
        Cmq, Cld, Clp = veh.damping(M, xcg)
        table["CNa"].append(sc["CNa"])
        table["Xcp"].append(sc["Xcp"])
        table["CD_off"].append(off["CD"])
        table["CD_on"].append(on["CD"])
        for k in ("fric", "nose", "fin", "base"):
            table[k].append(off[k] * veh.drag_factor)
        table["Cmq"].append(Cmq)
        table["Clp"].append(Clp)
        table["Cld"].append(Cld)
    table = {k: np.array(v) for k, v in table.items()}
    table["M"] = machs
    return table


def save_csv(o, path):
    cols = ["t", "rX", "rY", "rZ", "vX", "vY", "vZ", "h", "lat_gc", "lat_gd", "lon_in", "lon_rel",
            "gam_abs", "gam_rel", "az_abs", "az_rel", "qdyn", "mach", "heat",
            "pitch", "yaw", "roll", "aoa", "beta", "bank", "Vrel", "downrange"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for k in range(len(o["t"])):
            w.writerow([f"{o[c][k]:.6g}" for c in cols])


def run(key):
    start = time.time()
    folder, build = ROCKETS[key]
    veh, site, rec = build()
    motor = veh.motor
    out = os.path.join("results", folder)
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    set_wind(site.wind)

    # --- fly it ---
    raw6 = fly_6dof(veh, site)
    raw3 = fly_3dof(veh, site)
    a6 = postprocess(raw6, veh, veh.nose_tip_radius)
    a3 = postprocess(raw3, veh, veh.nose_tip_radius)
    raw_d = descend(rec, site, raw6["t"][-1], raw6["r"][-1], raw6["v"][-1])   # starts at 6DOF apogee
    raw_d["rail"] = raw6["rail"]
    d = postprocess(raw_d, None, veh.nose_tip_radius)

    # --- structures ---
    walls = airframe_walls(key, veh)
    if key == "model":
        case = motor_case(motor.Pc.max(), 0.025, 0.002, 276e6, 310e6)       # Al 6061-T6
    else:
        case = motor_case(motor.Pc.max(), 0.10, 0.0020, 930e6, 1080e6)      # 15CDV6
    worst_qa = load_case(veh, walls, a6, v_gust=9.0 if key == "model" else 15.0, which="maxqa")
    worst_acc = load_case(veh, walls, a6, which="maxacc")
    modes_full = bending_modes(veh, walls, 0.0)
    modes_empty = bending_modes(veh, walls, motor.mprop)
    flut = fin_flutter(veh, a6)
    freq = pitch_and_roll_frequency(veh, a6)

    _, xcg_full, Ixx_full, Iyy_full = veh.mass_props(0)
    _, xcg_empty, Ixx_empty, Iyy_empty = veh.mass_props(motor.mprop)
    aero = aero_tables(veh, 3000 if key == "model" else 8000, a6["mach"].max(), xcg_full)

    # --- summary ---
    log = raw_d["log"]
    drogue_speed = None
    if len(log) == 2:
        t1, t2 = log[0]["t"], log[1]["t"]
        steady = (d["t"] > t1 + 0.6 * (t2 - t1)) & (d["t"] < t2)
        drogue_speed = d["Vrel"][steady].mean() if steady.any() else None
    m = motor.summary()
    results = {
        "vehicle": veh.name, "launch_site": site.name,
        "mass": dict(liftoff=veh.m0, dry=veh.dry_mass, propellant=motor.mprop,
                     propellant_fraction=motor.mprop / veh.m0,
                     parts=[(c.name, c.mass) for c in veh.components]),
        "mass_properties": dict(xcg_full=xcg_full, xcg_empty=xcg_empty, Ixx_full=Ixx_full,
                                Iyy_full=Iyy_full, Ixx_empty=Ixx_empty, Iyy_empty=Iyy_empty),
        "motor": m,
        "thrust_to_weight": dict(peak=m["T_max_sl"] / (veh.m0 * 9.80665), mean=m["T_avg_sl"] / (veh.m0 * 9.80665)),
        "rail_exit": dict(t=raw6["rail"]["t_exit"], V=raw6["rail"]["v_exit"]),
        "flight_6dof": flight_summary(a6, motor, site.h),
        "flight_3dof": flight_summary(a3, motor, site.h),
        "descent": dict(parachute_events=log, landing_time=d["t"][-1], landing_speed=d["Vrel"][-1],
                        drogue_speed=drogue_speed, landing_range_km=d["downrange"][-1] / 1e3,
                        landing_lat=d["lat_gd"][-1], landing_lon=d["lon_rel"][-1], mass=rec.mass),
        "motor_case": case,
        "loads_max_q_alpha": {k: v for k, v in worst_qa.items() if k not in ("x", "shear", "bend", "axial")},
        "loads_max_acceleration": {k: v for k, v in worst_acc.items() if k not in ("x", "shear", "bend", "axial")},
        "bending_modes_Hz": dict(full=modes_full["freq"], empty=modes_empty["freq"]),
        "fin_flutter_min_ratio": flut["min_ratio"],
        "pitch_frequency_max_Hz": freq["f_pitch"].max(),
        "roll_rate_max_Hz": freq["f_roll"].max(),
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(to_json(results), f, indent=1)
    for name, o in (("ascent_6dof", a6), ("ascent_3dof", a3), ("descent_3dof", d)):
        save_csv(o, os.path.join(out, "data", f"{name}.csv"))

    # --- plots ---
    design = os.path.join(out, "design")
    flight = os.path.join(out, "trajectory")
    os.makedirs(design, exist_ok=True)
    os.makedirs(flight, exist_ok=True)
    plots.layout(veh, f"{design}/01_layout.png")
    plots.grain(motor, f"{design}/02_grain.png")
    plots.motor_performance(motor, f"{design}/03_motor.png")
    plots.aerodynamics(aero, xcg_full, xcg_empty, f"{design}/04_aerodynamics.png")
    plots.stability(a6, a3, freq, f"{design}/05_stability.png")
    plots.loads(worst_qa, worst_acc, f"{design}/06_loads.png")
    plots.modes(modes_full, modes_empty, f"{design}/07_bending_modes.png")
    plots.flutter(a6, flut, f"{design}/08_fin_flutter.png")
    plots.recovery(d, raw_d, site.h, f"{design}/09_recovery.png")
    plots.trajectory(a6, a3, d, site, f"{design}/10_trajectory.png")
    plots.required_plots(a6, a3, d, veh, motor, flight)

    f6 = results["flight_6dof"]
    print(f"{veh.name}: apogee {f6['apogee_m']/1e3:.2f} km (6DOF), "
          f"{results['flight_3dof']['apogee_m']/1e3:.2f} km (3DOF), "
          f"max Mach {f6['Mmax']:.2f}, landed {results['descent']['landing_range_km']:.1f} km "
          f"from the pad  [{time.time() - start:.0f} s]")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sounding rocket PDR analysis")
    parser.add_argument("rockets", nargs="*", help="sounding and/or model (default: both)")
    args = parser.parse_args()
    for key in args.rockets or list(ROCKETS):
        if key not in ROCKETS:
            parser.error(f"unknown rocket '{key}', pick from {list(ROCKETS)}")
        run(key)
