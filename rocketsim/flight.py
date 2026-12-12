"""
Flight simulation.

- Rail: 1-D slide along the launcher (Earth-fixed frame).
- Ascent: 6DOF (position, velocity, quaternion, body rates = 13 states)
  or 3DOF (point mass flying along its air-relative velocity).
- Descent: 3DOF point mass with drogue and main parachutes.

Everything is integrated in ECI so Newton's laws apply directly. Earth
rotation shows up through the initial velocity and the air-relative velocity.
"""
import numpy as np
from scipy.integrate import solve_ivp

from .environment import (gravity_j2, geodetic_to_ecef, ecef_to_geodetic, ecef_to_eci,
                          enu_basis, local_horizon_basis, atmosphere, viscosity, W_E)

SUTTON_GRAVES_K = 1.7415e-4   # air, gives heat flux in W/m^2


# ---------------------------------------------------------------------
# Quaternions (scalar first, body -> ECI)
# ---------------------------------------------------------------------
def quat_to_dcm(q):
    q0, q1, q2, q3 = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (q2 ** 2 + q3 ** 2), 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)],
                     [2 * (q1 * q2 + q0 * q3), 1 - 2 * (q1 ** 2 + q3 ** 2), 2 * (q2 * q3 - q0 * q1)],
                     [2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), 1 - 2 * (q1 ** 2 + q2 ** 2)]])


def dcm_to_quat(C):
    tr = np.trace(C)
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2
        return np.array([0.25 * S, (C[2, 1] - C[1, 2]) / S, (C[0, 2] - C[2, 0]) / S, (C[1, 0] - C[0, 1]) / S])
    i = np.argmax(np.diag(C))
    if i == 0:
        S = np.sqrt(1 + C[0, 0] - C[1, 1] - C[2, 2]) * 2
        return np.array([(C[2, 1] - C[1, 2]) / S, 0.25 * S, (C[0, 1] + C[1, 0]) / S, (C[0, 2] + C[2, 0]) / S])
    if i == 1:
        S = np.sqrt(1 + C[1, 1] - C[0, 0] - C[2, 2]) * 2
        return np.array([(C[0, 2] - C[2, 0]) / S, (C[0, 1] + C[1, 0]) / S, 0.25 * S, (C[1, 2] + C[2, 1]) / S])
    S = np.sqrt(1 + C[2, 2] - C[0, 0] - C[1, 1]) * 2
    return np.array([(C[1, 0] - C[0, 1]) / S, (C[0, 2] + C[2, 0]) / S, (C[1, 2] + C[2, 1]) / S, 0.25 * S])


def quat_rate(q, w):
    """q_dot = 0.5 * q (x) [0, w]"""
    q0, q1, q2, q3 = q
    p, r, s = w
    return 0.5 * np.array([-q1 * p - q2 * r - q3 * s,
                           q0 * p + q2 * s - q3 * r,
                           q0 * r - q1 * s + q3 * p,
                           q0 * s + q1 * r - q2 * p])


# ---------------------------------------------------------------------
# Launch site and wind
# ---------------------------------------------------------------------
class LaunchSite:
    def __init__(self, name, lat_deg, lon_deg, h, elev_deg, az_deg, rail_length, wind=None):
        self.name = name
        self.lat, self.lon, self.h = np.radians(lat_deg), np.radians(lon_deg), h
        self.elev, self.az = np.radians(elev_deg), np.radians(az_deg)
        self.rail = rail_length
        self.wind = wind                     # function h -> (east, north) [m/s], or None
        self.r0 = geodetic_to_ecef(self.lat, self.lon, h)

        # body axes on the rail: x along the rail, y horizontal to the right, z completes the set
        E, N, U = enu_basis(self.lat, self.lon)
        e, A = self.elev, self.az
        self.u_rail = np.cos(e) * (np.sin(A) * E + np.cos(A) * N) + np.sin(e) * U
        y_body = np.cos(A) * E - np.sin(A) * N
        z_body = np.cross(self.u_rail, y_body)
        self.C_body_to_ecef = np.c_[self.u_rail, y_body, z_body]


_wind_model = {'func': None}


def set_wind(func):
    _wind_model['func'] = func


def wind_eci(t, lat, lon, h):
    func = _wind_model['func']
    if func is None:
        return np.zeros(3)
    east, north = func(h)
    E, N, _ = enu_basis(lat, lon)
    return ecef_to_eci(t) @ (east * E + north * N)


def local_conditions(t, r, v):
    """Altitude, atmosphere and air-relative velocity at an ECI state."""
    r_ecef = ecef_to_eci(t).T @ r
    lat, lon, h = ecef_to_geodetic(r_ecef)
    T, p, rho, a = atmosphere(h)
    v_air = v - np.cross(W_E, r) - wind_eci(t, lat, lon, h)
    return h, T, p, rho, a, v_air


# ---------------------------------------------------------------------
# Rail phase
# ---------------------------------------------------------------------
def rail_phase(veh, site):
    """The rocket can only slide along the rail, so this is a 1-D problem."""
    motor = veh.motor
    u = site.u_rail
    g_along_rail = np.dot(gravity_j2(site.r0), u)

    def rhs(t, y):
        s, s_dot = y
        _, _, h = ecef_to_geodetic(site.r0 + s * u)
        T, p, rho, a = atmosphere(h)
        m = veh.mass_props(motor.mass_burned(t))[0]
        cd = veh.drag_breakdown(s_dot / a, rho, s_dot, viscosity(T), True, motor.Ae)['CD']
        drag = 0.5 * rho * s_dot ** 2 * veh.Aref * cd
        acc = (motor.thrust(t, p) - drag) / m + g_along_rail
        if s <= 0 and acc < 0:          # sitting on the pad before thrust exceeds weight
            acc = 0.0
        return [s_dot, acc]

    leave_rail = lambda t, y: y[0] - site.rail
    leave_rail.terminal, leave_rail.direction = True, 1
    sol = solve_ivp(rhs, [0, 10], [0, 0], events=leave_rail, max_step=0.002, rtol=1e-9, atol=1e-9)

    s, s_dot = sol.y
    r_list, v_list, C_list = [], [], []
    for k, tk in enumerate(sol.t):
        R = ecef_to_eci(tk)
        r_ecef = site.r0 + s[k] * u
        r_list.append(R @ r_ecef)
        v_list.append(R @ (s_dot[k] * u) + np.cross(W_E, R @ r_ecef))
        C_list.append(R @ site.C_body_to_ecef)
    return dict(t=sol.t, r=np.array(r_list), v=np.array(v_list), C=np.array(C_list),
                t_exit=sol.t[-1], v_exit=s_dot[-1])


# ---------------------------------------------------------------------
# Equations of motion
# ---------------------------------------------------------------------
def sixdof_rhs(t, y, veh):
    r, v, q, w = y[0:3], y[3:6], y[6:10], y[10:13]
    q = q / np.linalg.norm(q)
    C = quat_to_dcm(q)
    motor = veh.motor

    h, T, p, rho, a, v_air = local_conditions(t, r, v)
    vb = C.T @ v_air                       # air velocity in body axes [u, v, w]
    V = np.linalg.norm(vb) + 1e-9
    M = V / a
    qbar = 0.5 * rho * V ** 2
    m, xcg, Ixx, Iyy = veh.mass_props(motor.mass_burned(t))

    sc = veh.stability_coeffs(M)
    CA = veh.drag_breakdown(M, rho, V, viscosity(T), t < motor.burn_time, motor.Ae)['CD']
    Cmq, Cl_delta, Clp = veh.damping(M, xcg)
    S, d = veh.Aref, veh.d

    # forces in body axes: axial drag + normal force from lateral velocity
    F_aero = np.array([-qbar * S * CA,
                       -qbar * S * sc['CNa'] * vb[1] / V,
                       -qbar * S * sc['CNa'] * vb[2] / V])
    eps = np.radians(veh.thrust_misalign_deg)
    F_thrust = motor.thrust(t, p) * np.array([np.cos(eps), 0.0, np.sin(eps)])

    # moments about the CG
    arm_cp = sc['Xcp'] - xcg               # positive = CP behind CG = stable
    arm_nozzle = veh.L - xcg
    M_body = np.array([
        qbar * S * d * (Cl_delta * np.radians(veh.fins.cant_deg) + Clp * w[0] * d / (2 * V)),
        arm_cp * F_aero[2] + qbar * S * d * Cmq * w[1] * d / (2 * V) + arm_nozzle * F_thrust[2],
        -arm_cp * F_aero[1] + qbar * S * d * Cmq * w[2] * d / (2 * V),
    ])

    acc = C @ (F_aero + F_thrust) / m + gravity_j2(r)
    I = np.array([Ixx, Iyy, Iyy])
    w_dot = (M_body - np.cross(w, I * w)) / I           # Euler's equations
    q_dot = quat_rate(q, w) + 5.0 * (1 - np.dot(q, q)) * q   # small pull back to |q| = 1
    return np.concatenate([v, acc, q_dot, w_dot])


def threedof_rhs(t, y, veh):
    """Point mass; thrust and drag both act along the air-relative velocity."""
    r, v = y[0:3], y[3:6]
    motor = veh.motor
    h, T, p, rho, a, v_air = local_conditions(t, r, v)
    V = np.linalg.norm(v_air) + 1e-9
    qbar = 0.5 * rho * V ** 2
    m = veh.mass_props(motor.mass_burned(t))[0]
    CA = veh.drag_breakdown(V / a, rho, V, viscosity(T), t < motor.burn_time, motor.Ae)['CD']
    force = (motor.thrust(t, p) - qbar * veh.Aref * CA) * v_air / V
    return np.concatenate([v, force / m + gravity_j2(r)])


def apogee_event(veh):
    """Stops the ascent when the vertical velocity turns negative."""
    def event(t, y, *args):
        if t < veh.motor.burn_time + 1:
            return 1.0
        r, v = y[0:3], y[3:6]
        return np.dot(v - np.cross(W_E, r), r / np.linalg.norm(r))
    event.terminal, event.direction = True, -1
    return event


def fly_6dof(veh, site, t_max=600):
    rail = rail_phase(veh, site)
    C0 = rail['C'][-1]
    y0 = np.concatenate([rail['r'][-1], rail['v'][-1], dcm_to_quat(C0), C0.T @ W_E])
    sol = solve_ivp(sixdof_rhs, [rail['t_exit'], t_max], y0, args=(veh,), method='RK45',
                    events=apogee_event(veh), max_step=0.01, rtol=1e-8, atol=1e-8)
    rail_rates = np.array([C.T @ W_E for C in rail['C']])
    return dict(kind='6DOF', rail=rail, elev=site.elev,
                t=np.concatenate([rail['t'], sol.t[1:]]),
                r=np.vstack([rail['r'], sol.y[0:3, 1:].T]),
                v=np.vstack([rail['v'], sol.y[3:6, 1:].T]),
                C=np.array(list(rail['C']) + [quat_to_dcm(q) for q in sol.y[6:10, 1:].T]),
                w=np.vstack([rail_rates, sol.y[10:13, 1:].T]))


def fly_3dof(veh, site, t_max=600):
    rail = rail_phase(veh, site)
    y0 = np.concatenate([rail['r'][-1], rail['v'][-1]])
    sol = solve_ivp(threedof_rhs, [rail['t_exit'], t_max], y0, args=(veh,), method='RK45',
                    events=apogee_event(veh), max_step=0.02, rtol=1e-8, atol=1e-8)
    return dict(kind='3DOF', rail=rail, elev=site.elev, C=None,
                t=np.concatenate([rail['t'], sol.t[1:]]),
                r=np.vstack([rail['r'], sol.y[0:3, 1:].T]),
                v=np.vstack([rail['v'], sol.y[3:6, 1:].T]))


# ---------------------------------------------------------------------
# Parachute descent
# ---------------------------------------------------------------------
class Recovery:
    def __init__(self, mass, body_CdA, drogue=None, main=None):
        """drogue / main are dicts with: name, CdS, D0, n_fill and
        trigger = ('apogee_delay', seconds) or ('alt_below', metres AGL)."""
        self.mass, self.body_CdA = mass, body_CdA
        self.drogue, self.main = drogue, main


def descend(rec, site, t0, r0, v0, t_max=3000):
    """Point-mass descent from apogee. Each canopy's drag area grows as t^2
    over a fill time t_f = n * D0 / V, which gives a rough opening-load estimate."""
    chutes = [c for c in (rec.drogue, rec.main) if c is not None]
    canopy = dict(start=rec.body_CdA, end=rec.body_CdA, t_open=t0, t_fill=1e-6)
    ground = site.h
    events_log = []

    def drag_area(t):
        u = np.clip((t - canopy['t_open']) / canopy['t_fill'], 0, 1)
        return canopy['start'] + (canopy['end'] - canopy['start']) * u ** 2

    def rhs(t, y):
        r, v = y[:3], y[3:]
        _, _, _, rho, _, v_air = local_conditions(t, r, v)
        V = np.linalg.norm(v_air) + 1e-9
        drag = 0.5 * rho * V ** 2 * drag_area(t)
        return np.concatenate([v, -drag / rec.mass * v_air / V + gravity_j2(r)])

    def altitude(t, y):
        return local_conditions(t, y[:3], y[3:])[0]

    times, states, areas = [], [], []
    t, y = t0, np.concatenate([r0, v0])
    stage = 0
    while True:
        hit_ground = lambda tt, yy: altitude(tt, yy) - ground
        hit_ground.terminal, hit_ground.direction = True, -1
        events = [hit_ground]
        next_chute = chutes[stage] if stage < len(chutes) else None
        if next_chute is not None:
            kind, value = next_chute['trigger']
            if kind == 'apogee_delay':
                deploy = lambda tt, yy, t_dep=t0 + value: tt - t_dep
                deploy.direction = 0
            else:
                deploy = lambda tt, yy, h_dep=value: altitude(tt, yy) - (ground + h_dep)
                deploy.direction = -1
            deploy.terminal = True
            events.append(deploy)

        sol = solve_ivp(rhs, [t, t0 + t_max], y, events=events, max_step=0.25, rtol=1e-8, atol=1e-8)
        first = 0 if not times else 1          # don't repeat the joining point
        times.append(sol.t[first:])
        states.append(sol.y.T[first:])
        areas.append([drag_area(tt) for tt in sol.t[first:]])
        t, y = sol.t[-1], sol.y[:, -1]

        deployed = sol.status == 1 and len(sol.t_events) > 1 and sol.t_events[1].size
        if not (deployed and next_chute is not None):
            break
        h, _, _, rho, a, v_air = local_conditions(t, y[:3], y[3:])
        V = np.linalg.norm(v_air)
        t_fill = next_chute.get('n_fill', 8) * next_chute['D0'] / max(V, 5)
        canopy.update(start=drag_area(t), end=next_chute['CdS'] + rec.body_CdA, t_open=t, t_fill=t_fill)
        # opening load (Knacke): F = Cx * q * CdS, with Cx ~ 1.2
        events_log.append(dict(name=next_chute['name'], t=t, h=h - ground, V=V, M=V / a,
                               q=0.5 * rho * V ** 2, t_fill=t_fill,
                               F_open=1.2 * 0.5 * rho * V ** 2 * next_chute['CdS']))
        stage += 1

    Y = np.vstack(states)
    return dict(kind='3DOF descent', t=np.concatenate(times), r=Y[:, :3], v=Y[:, 3:],
                CdS=np.concatenate(areas), log=events_log)


# ---------------------------------------------------------------------
# Post-processing: everything needed for the plots
# ---------------------------------------------------------------------
def body_along_velocity(r, v_air):
    """Attitude for 3DOF: body x along the air velocity, zero roll."""
    x = v_air / (np.linalg.norm(v_air) + 1e-12)
    up = r / np.linalg.norm(r)
    y = np.cross(x, up)
    if np.linalg.norm(y) > 1e-8:
        y = y / np.linalg.norm(y)
    else:
        y = np.cross(x, [1, 0, 0])
        y = y / np.linalg.norm(y)
    return np.c_[x, y, np.cross(x, y)]


def postprocess(res, veh=None, nose_radius=None):
    t, r, v = res['t'], res['r'], res['v']
    n = len(t)
    keys = ['h', 'lat_gc', 'lat_gd', 'lon_in', 'lon_rel', 'gam_abs', 'gam_rel', 'az_abs', 'az_rel',
            'qdyn', 'mach', 'heat', 'pitch', 'yaw', 'roll', 'aoa', 'beta', 'bank',
            'Vrel', 'Vabs', 'downrange', 'acc_ax']
    out = {k: np.zeros(n) for k in keys}
    pad = res['rail']['r'][0]               # launch point (ECI = ECEF at t = 0)

    for k in range(n):
        rk, vk = r[k], v[k]
        r_ecef = ecef_to_eci(t[k]).T @ rk
        lat, lon, h = ecef_to_geodetic(r_ecef)
        T, p, rho, a = atmosphere(h)
        v_rel = vk - np.cross(W_E, rk)                    # relative to the rotating Earth
        v_air = v_rel - wind_eci(t[k], lat, lon, h)       # relative to the air
        V_rel, V_abs, V_air = np.linalg.norm(v_rel), np.linalg.norm(vk), np.linalg.norm(v_air)
        E, N, U = local_horizon_basis(rk)

        out['h'][k] = h
        out['lat_gc'][k] = np.degrees(np.arcsin(rk[2] / np.linalg.norm(rk)))
        out['lat_gd'][k] = np.degrees(lat)
        out['lon_in'][k] = np.degrees(np.arctan2(rk[1], rk[0]))
        out['lon_rel'][k] = np.degrees(lon)
        out['gam_abs'][k] = np.degrees(np.arcsin(np.dot(vk, U) / max(V_abs, 1e-9)))
        if V_rel > 1e-3:
            out['gam_rel'][k] = np.degrees(np.arcsin(np.clip(np.dot(v_rel, U) / V_rel, -1, 1)))
            out['az_rel'][k] = np.degrees(np.arctan2(np.dot(v_rel, E), np.dot(v_rel, N))) % 360
        else:                                             # still on the pad
            out['gam_rel'][k] = np.degrees(res.get('elev', 0))
            out['az_rel'][k] = np.nan
        out['az_abs'][k] = np.degrees(np.arctan2(np.dot(vk, E), np.dot(vk, N))) % 360
        out['qdyn'][k] = 0.5 * rho * V_air ** 2
        out['mach'][k] = V_air / a
        out['Vrel'][k], out['Vabs'][k] = V_rel, V_abs
        if nose_radius:
            out['heat'][k] = SUTTON_GRAVES_K * np.sqrt(rho / nose_radius) * V_air ** 3

        # attitude as 3-2-1 Euler angles relative to the local NED frame
        if res.get('C') is not None:
            Cb = res['C'][k]
        else:
            Cb = body_along_velocity(rk, v_air) if V_rel > 1e-3 else res['rail']['C'][0]
        C_ned = np.vstack([N, E, -U]) @ Cb
        out['pitch'][k] = np.degrees(np.arcsin(np.clip(-C_ned[2, 0], -1, 1)))
        out['yaw'][k] = np.degrees(np.arctan2(C_ned[1, 0], C_ned[0, 0])) % 360
        out['roll'][k] = np.degrees(np.arctan2(C_ned[2, 1], C_ned[2, 2]))

        # aerodynamic angles (6DOF only, after leaving the rail)
        if res.get('C') is not None and V_rel > 1.0 and t[k] > res['rail']['t_exit']:
            vb = Cb.T @ v_air
            alpha = np.arctan2(vb[2], vb[0])
            beta = np.arcsin(np.clip(vb[1] / V_air, -1, 1))
            y_wind = Cb @ np.array([-np.cos(alpha) * np.sin(beta), np.cos(beta), -np.sin(alpha) * np.sin(beta)])
            x_t = v_air / V_air
            y_t = np.cross(x_t, U)
            y_t /= np.linalg.norm(y_t)
            z_t = np.cross(x_t, y_t)
            out['aoa'][k], out['beta'][k] = np.degrees(alpha), np.degrees(beta)
            out['bank'][k] = np.degrees(np.arctan2(np.dot(y_wind, z_t), np.dot(y_wind, y_t)))

        cos_angle = np.dot(r_ecef, pad) / (np.linalg.norm(r_ecef) * np.linalg.norm(pad))
        out['downrange'][k] = 6371e3 * np.arccos(np.clip(cos_angle, -1, 1))

    out['t'] = t
    out['rX'], out['rY'], out['rZ'] = r.T
    out['vX'], out['vY'], out['vZ'] = v.T
    out['lon_in'] = np.degrees(np.unwrap(np.radians(out['lon_in'])))
    out['lon_rel'] = np.degrees(np.unwrap(np.radians(out['lon_rel'])))

    if veh is not None:
        motor = veh.motor
        for key in ('mass', 'xcg', 'xcp', 'margin'):
            out[key] = np.zeros(n)
        for k in range(n):
            m, xcg, _, _ = veh.mass_props(motor.mass_burned(t[k]))
            xcp = veh.stability_coeffs(out['mach'][k])['Xcp']
            out['mass'][k], out['xcg'][k], out['xcp'][k] = m, xcg, xcp
            out['margin'][k] = (xcp - xcg) / veh.d
            T, pa, rho, a = atmosphere(out['h'][k])
            thrust = motor.thrust(t[k], pa)
            cd = veh.drag_breakdown(out['mach'][k], rho, max(out['Vrel'][k], 1), viscosity(T),
                                    thrust > 0, motor.Ae)['CD']
            out['acc_ax'][k] = (thrust - out['qdyn'][k] * veh.Aref * cd) / m

    if res.get('w') is not None:
        out['p'], out['q'], out['r_rate'] = np.degrees(res['w']).T
    return out
