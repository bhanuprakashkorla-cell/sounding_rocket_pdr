"""
The two vehicles from the assignment, as finally sized.

1. VAYU-1    - model rocket, target apogee 1-2 km
2. MESO-200  - single-stage sounding rocket, 6 kg payload to 60-80 km

Masses are PDR estimates. Change any number here and rerun main.py.
"""
import numpy as np

from .motor import Motor, BatesGrain, StarGrain, KNSB, AP_HTPB
from .vehicle import Vehicle, Component, Fins
from .flight import LaunchSite, Recovery


def model_rocket():
    """VAYU-1: 78 mm, ~3.9 kg, sugar-propellant (KNSB) J-class motor."""
    n_seg, seg_len = 4, 0.080
    grain = BatesGrain(N=n_seg, D=0.047, d0=0.017, L=seg_len)
    motor = Motor("KNSB-54 (J-class)", KNSB, grain, throat_dia=0.0135, eps=6.0, cf_efficiency=0.90)

    L = 1.60
    prop_len = n_seg * seg_len + (n_seg - 1) * 0.003      # 3 mm gaps between segments
    case_len = prop_len + 0.08
    fins = Fins(N=3, cr=0.180, ct=0.070, span=0.085, sweep=0.110, t=0.0032,
                x_le=L - 0.185, cant_deg=0.0, G=4.5e9)     # G10 fibreglass
    parts = [
        Component("nose cone (FG ogive)", 0.22, 0.08, 0.22, 0.039, 0.037),
        Component("payload: CanSat + sensor deck", 0.45, 0.30, 0.17, 0.036),
        Component("avionics bay", 0.28, 0.47, 0.16, 0.036),
        Component("recovery bay", 0.38, 0.63, 0.30, 0.036),
        Component("body tube (FG, 78 mm)", 0.62, 0.30, L - 0.30, 0.039, 0.0375),
        Component("motor case + nozzle (Al 6061)", 0.78, L - case_len, case_len, 0.027, 0.025),
        Component("fins x3 (G10)", 0.24, L - 0.185, 0.185, 0.039 + 0.085, 0.039),
        Component("centering rings, rail buttons", 0.10, L - case_len, case_len, 0.039, 0.027),
    ]
    veh = Vehicle("VAYU-1 model rocket", d=0.078, L=L, Ln=0.30, nose_tip_radius=0.003,
                  fins=fins, components=parts, motor=motor,
                  prop_x0=L - case_len + 0.04, prop_len=prop_len,
                  roughness=30e-6, drag_factor=1.15, thrust_misalign_deg=0.10)

    # design wind: 4 m/s from the west at 10 m, 1/7 power law, capped at 12 m/s
    wind = lambda h: (min(4.0 * (max(h - 15.0, 1.0) / 10.0) ** (1 / 7), 12.0), 0.0)
    site = LaunchSite("Club launch field (representative)", 19.10, 72.95, 15.0,
                      elev_deg=86.0, az_deg=270.0, rail_length=2.0, wind=wind)

    # drogue at apogee + 1 s, main at 300 m above ground
    rec = Recovery(mass=veh.dry_mass, body_CdA=0.6 * veh.Aref,
                   drogue=dict(name="drogue (0.45 m)", CdS=0.75 * np.pi / 4 * 0.45 ** 2, D0=0.45,
                               trigger=('apogee_delay', 1.0), n_fill=6),
                   main=dict(name="main (1.5 m)", CdS=0.85 * np.pi / 4 * 1.5 ** 2, D0=1.5,
                             trigger=('alt_below', 300.0), n_fill=8))
    return veh, site, rec


def sounding_rocket():
    """MESO-200: 200 mm, ~177 kg, AP/HTPB/Al star-grain motor, launched from Thumba."""
    grain_len = 2.44
    grain = StarGrain(D=0.188, L=grain_len, n_points=7, r_inner=0.030, r_outer=0.062)
    motor = Motor("MESO-200 booster", AP_HTPB, grain, throat_dia=0.066, eps=7.0, cf_efficiency=0.96)

    d, Ln = 0.200, 0.80
    case_len = grain_len + 0.20
    L = Ln + 0.55 + 0.35 + 0.15 + case_len + 0.10
    x_case = L - case_len - 0.10
    # 15CDV6 steel case, 2 mm wall, plus closures and a thin insulation layer
    t_case = 0.0020
    case_mass = np.pi * 0.2 * t_case * case_len * 7850 + 5.0 + 0.0025 * np.pi * 0.19 * case_len * 1200

    fins = Fins(N=4, cr=0.50, ct=0.18, span=0.25, sweep=0.32, t=0.012,
                x_le=L - 0.52, cant_deg=0.10, G=26.9e9)    # Al 7075
    parts = [
        Component("nose cone (Al 2014, Ti tip)", 3.5, 0.25, 0.55, 0.10, 0.097),
        Component("science payload", 6.0, Ln - 0.05, 0.45, 0.09),
        Component("telemetry, GPS, power", 4.5, Ln + 0.40, 0.25, 0.095),
        Component("recovery system", 5.0, Ln + 0.65, 0.35, 0.095),
        Component("avionics + separation", 3.0, Ln + 1.00, 0.20, 0.10, 0.09),
        Component("motor case (15CDV6)", case_mass, x_case, case_len, 0.10, 0.096),
        Component("nozzle", 6.0, L - 0.25, 0.25, 0.09, 0.05),
        Component("fins x4 + tail can", 14.0, L - 0.52, 0.52, 0.35, 0.10),
        Component("airframe skins", 4.0, Ln, 1.05, 0.10, 0.098),
    ]
    veh = Vehicle("MESO-200 sounding rocket", d=d, L=L, Ln=Ln, nose_tip_radius=0.010,
                  fins=fins, components=parts, motor=motor,
                  prop_x0=x_case + 0.10, prop_len=grain_len,
                  roughness=15e-6, drag_factor=1.10, thrust_misalign_deg=0.05)

    # design wind: easterly, 5 m/s at the surface, 20 m/s jet at 12-15 km, calm above 30 km
    def wind(h):
        speed = np.interp(h, [0, 1e3, 12e3, 15e3, 22e3, 30e3, 1e6], [5, 7, 20, 20, 8, 0, 0])
        return (-float(speed), 0.0)

    site = LaunchSite("TERLS Thumba", 8.5374, 76.8695, 10.0,
                      elev_deg=84.0, az_deg=270.0, rail_length=10.0, wind=wind)

    # only the payload section (first four parts) is recovered
    payload_mass = sum(c.mass for c in parts[:4])
    rec = Recovery(mass=payload_mass, body_CdA=0.9 * veh.Aref,
                   drogue=dict(name="drogue (1.2 m ribbon)", CdS=0.55 * np.pi / 4 * 1.2 ** 2, D0=1.2,
                               trigger=('alt_below', 6000.0), n_fill=10),
                   main=dict(name="main (4.2 m ringslot)", CdS=0.65 * np.pi / 4 * 4.2 ** 2, D0=4.2,
                             trigger=('alt_below', 2500.0), n_fill=8))
    return veh, site, rec
