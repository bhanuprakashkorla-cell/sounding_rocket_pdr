"""
Structural checks for the PDR.

- Motor case: thin-wall hoop stress at MEOP
- Flight loads: axial, shear and bending along the body at max q*alpha
  (with a gust) and at max acceleration, including inertia relief
- Shell buckling with NASA SP-8007 knock-down factors
- Free-free bending modes from a small finite-element beam
- Fin flutter speed (NACA TN-4197)
- Aerodynamic pitch frequency vs roll rate (roll-pitch resonance)
"""
import numpy as np
from scipy.linalg import eigh

from .environment import atmosphere


class Wall:
    """A stretch of the airframe treated as a thin cylinder."""
    def __init__(self, name, x0, x1, R, t, E, yield_strength, density):
        self.name, self.x0, self.x1 = name, x0, x1
        self.R, self.t, self.E = R, t, E
        self.sy, self.rho = yield_strength, density


def knockdown(R, t, bending=False):
    """NASA SP-8007 knock-down factor for thin cylinders."""
    phi = np.sqrt(R / t) / 16
    return 1 - (0.731 if bending else 0.901) * (1 - np.exp(-phi))


def motor_case(Pc_max, R, t, yield_strength, ultimate_strength,
               meop_factor=1.15, fos_yield=1.25, fos_ultimate=1.5):
    meop = meop_factor * Pc_max          # allowance for hot-grain / batch variation
    hoop = meop * R / t
    t_required = max(meop * R * fos_yield / yield_strength, meop * R * fos_ultimate / ultimate_strength)
    return dict(MEOP=meop, hoop=hoop, axial=hoop / 2,
                FOS_yield=yield_strength / hoop, FOS_ult=ultimate_strength / hoop,
                t_required=t_required, t_design=t,
                MS_yield=yield_strength / (fos_yield * hoop) - 1)


def mass_distribution(veh, m_burned, n=400):
    """Smear each component's mass evenly over its length."""
    edges = np.linspace(0, veh.L, n + 1)
    x = 0.5 * (edges[1:] + edges[:-1])
    dx = edges[1] - edges[0]
    per_length = np.zeros(n)
    parts = list(veh.components)
    prop = veh.propellant_component(m_burned)
    if prop is not None:
        parts.append(prop)
    for c in parts:
        inside = (x >= c.x0) & (x < c.x0 + c.length)
        if inside.any():
            per_length[inside] += c.mass / (inside.sum() * dx)
        else:
            per_length[np.argmin(abs(x - c.xc))] += c.mass / dx
    return x, dx, per_length


def load_case(veh, walls, flight, v_gust=9.0, which='maxqa'):
    """Load distribution at the worst instant of the 6DOF ascent.

    which = 'maxqa': max of q * (alpha flown + gust angle atan(v_gust / V))
    which = 'maxacc': max axial acceleration, with the alpha actually flown
    """
    t = flight['t']
    alpha_flown = np.radians(np.hypot(flight['aoa'], flight['beta']))
    alpha_gust = np.arctan(v_gust / np.maximum(flight['Vrel'], 1.0))
    ascending = t <= t[np.argmax(flight['h'])]

    if which == 'maxqa':
        k = np.argmax(np.where(ascending & (t > 0.3), flight['qdyn'] * (alpha_flown + alpha_gust), 0))
        alpha = alpha_flown[k] + alpha_gust[k]
    else:
        k = np.argmax(np.where(ascending, flight['acc_ax'], 0))
        alpha = alpha_flown[k]

    q, M = flight['qdyn'][k], flight['mach'][k]
    m_burned = veh.motor.mass_burned(t[k])
    m, xcg, _, Iyy = veh.mass_props(m_burned)
    sc = veh.stability_coeffs(M)
    S = veh.Aref

    # lift on nose and fins, and the rigid-body response it causes
    N_nose = q * S * sc['CNa_nose'] * alpha
    N_fins = q * S * sc['CNa_fins'] * alpha
    x_nose, x_fins = sc['x_nose'], sc['x_fin']
    a_lateral = (N_nose + N_fins) / m
    pitch_acc = (N_nose * (xcg - x_nose) + N_fins * (xcg - x_fins)) / Iyy

    x, dx, ml = mass_distribution(veh, m_burned)
    inertia = -ml * (a_lateral + pitch_acc * (xcg - x))     # d'Alembert loads
    applied = np.zeros_like(x)
    applied[np.argmin(abs(x - x_nose))] += N_nose / dx
    applied[np.argmin(abs(x - x_fins))] += N_fins / dx
    shear = np.cumsum((applied + inertia) * dx)
    bending = np.cumsum(shear * dx)

    # axial: everything ahead of a station pushes back on it, plus drag ahead of it
    T_amb, p_amb, rho, _ = atmosphere(flight['h'][k])
    thrust = veh.motor.thrust(t[k], p_amb)
    drag = q * S * veh.drag_breakdown(M, rho, flight['Vrel'][k], 1.8e-5, thrust > 0, veh.motor.Ae)['CD']
    a_axial = (thrust - drag) / m
    mass_ahead = np.cumsum(ml * dx)
    # half the drag acts on the nose, the rest spread along the body
    drag_ahead = 0.5 * drag * np.clip(x / veh.L, 0, 1) + 0.5 * drag * (x > veh.Ln)
    axial = -(mass_ahead * a_axial + drag_ahead)            # negative = compression

    result = dict(t=t[k], h=flight['h'][k], q=q, M=M, alpha_deg=np.degrees(alpha),
                  Nn=N_nose, Nf=N_fins, ax_g=a_axial / 9.80665,
                  x=x, shear=shear, bend=bending, axial=axial, xcg=xcg)

    sections = []
    for w in walls:
        sel = (x >= w.x0) & (x < w.x1)
        if not sel.any():
            continue
        area = 2 * np.pi * w.R * w.t
        I = np.pi * w.R ** 3 * w.t
        M_max = np.abs(bending[sel]).max()
        N_max = np.abs(np.minimum(axial[sel], 0)).max()
        s_axial, s_bend = N_max / area, M_max * w.R / I
        s_total = s_axial + s_bend
        cr_axial = knockdown(w.R, w.t) * 0.605 * w.E * w.t / w.R
        cr_bend = knockdown(w.R, w.t, bending=True) * 0.605 * w.E * w.t / w.R
        buckle = s_axial / cr_axial + s_bend / cr_bend         # interaction ratio, < 1 is fine
        sections.append(dict(section=w.name, N=N_max, M=M_max,
                             s_axial=s_axial / 1e6, s_bend=s_bend / 1e6, s_comb=s_total / 1e6,
                             MS_yield=w.sy / (1.5 * s_total) - 1 if s_total > 0 else np.inf,
                             buckle_ratio=buckle,
                             MS_buckle=1 / (1.5 * buckle) - 1 if buckle > 0 else np.inf))
    result['sections'] = sections
    return result


def bending_modes(veh, walls, m_burned, n_elements=80, n_modes=3):
    """Free-free Euler-Bernoulli beam with consistent mass matrices."""
    nodes = np.linspace(0, veh.L, n_elements + 1)
    x, dx, ml = mass_distribution(veh, m_burned, n=n_elements)
    ml = np.maximum(ml, 0.05 * ml.mean())        # avoid massless elements near the nose tip

    EI = np.zeros(n_elements)
    for i, xi in enumerate(x):
        local = [w.E * np.pi * w.R ** 3 * w.t for w in walls if w.x0 <= xi < w.x1]
        EI[i] = max(local) if local else walls[0].E * np.pi * walls[0].R ** 3 * walls[0].t

    ndof = 2 * (n_elements + 1)
    K = np.zeros((ndof, ndof))
    Mg = np.zeros((ndof, ndof))
    for e in range(n_elements):
        le = nodes[e + 1] - nodes[e]
        k_e = EI[e] / le ** 3 * np.array([[12, 6 * le, -12, 6 * le],
                                          [6 * le, 4 * le ** 2, -6 * le, 2 * le ** 2],
                                          [-12, -6 * le, 12, -6 * le],
                                          [6 * le, 2 * le ** 2, -6 * le, 4 * le ** 2]])
        m_e = ml[e] * le / 420 * np.array([[156, 22 * le, 54, -13 * le],
                                           [22 * le, 4 * le ** 2, 13 * le, -3 * le ** 2],
                                           [54, 13 * le, 156, -22 * le],
                                           [-13 * le, -3 * le ** 2, -22 * le, 4 * le ** 2]])
        idx = slice(2 * e, 2 * e + 4)
        K[idx, idx] += k_e
        Mg[idx, idx] += m_e

    eigvals, vecs = eigh(K, Mg)
    freqs = np.sqrt(np.clip(eigvals, 0, None)) / (2 * np.pi)
    elastic = np.where(freqs > 1.0)[0][:n_modes]     # drop the two rigid-body modes
    shapes = vecs[0::2, elastic]
    shapes = shapes / np.abs(shapes).max(axis=0)
    shapes = shapes * np.sign(shapes[0])              # nose-tip deflection positive
    return dict(freq=freqs[elastic], x=nodes, shapes=shapes, EI=EI, xm=x, ml=ml)


def fin_flutter(veh, flight):
    """Flutter speed from NACA TN-4197:
    Vf = a * sqrt(G / (1.337 AR^3 P (lambda + 1) / (2 (AR + 2) (t/c)^3)))"""
    f = veh.fins
    taper = f.ct / f.cr
    AR = f.span ** 2 / f.area
    tc = f.t / f.cr
    Vf = np.zeros_like(flight['t'])
    for k, h in enumerate(flight['h']):
        _, p, _, a = atmosphere(h)
        denom = 1.337 * AR ** 3 * p * (taper + 1) / (2 * (AR + 2) * tc ** 3)
        Vf[k] = a * np.sqrt(f.G / denom)
    V = flight['Vrel']
    ascending = flight['t'] <= flight['t'][np.argmax(flight['h'])]
    return dict(Vf=Vf, V=V, min_ratio=(Vf[ascending] / np.maximum(V[ascending], 1)).min())


def pitch_and_roll_frequency(veh, flight):
    """Aerodynamic pitch frequency sqrt(q S d |Cm_alpha| / Iyy) next to the roll rate.
    If the two cross near max q, small asymmetries can be forced at resonance."""
    f_pitch = np.zeros_like(flight['t'])
    for k in range(len(f_pitch)):
        _, xcg, _, Iyy = veh.mass_props(veh.motor.mass_burned(flight['t'][k]))
        sc = veh.stability_coeffs(flight['mach'][k])
        cm_alpha = sc['CNa'] * (sc['Xcp'] - xcg) / veh.d
        stiffness = flight['qdyn'][k] * veh.Aref * veh.d * cm_alpha / Iyy
        f_pitch[k] = np.sqrt(max(stiffness, 0)) / (2 * np.pi)
    f_roll = np.abs(flight.get('p', np.zeros_like(f_pitch))) / 360.0
    return dict(f_pitch=f_pitch, f_roll=f_roll)
