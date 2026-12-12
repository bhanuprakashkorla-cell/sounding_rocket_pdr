"""
Vehicle geometry, mass properties and aerodynamics.

Aerodynamics are semi-empirical (no CFD):
- Normal force and centre of pressure: Barrowman's method, with
  Prandtl-Glauert subsonic and Ackeret supersonic fin lift, blended
  through the transonic range.
- Drag: component build-up (skin friction + nose wave + fin wave + base).

Stations (x) are measured aft from the nose tip.
"""
import numpy as np
from dataclasses import dataclass


@dataclass
class Component:
    name: str
    mass: float          # kg
    x0: float            # forward end, from nose tip [m]
    length: float        # m
    r_out: float         # m
    r_in: float = 0.0    # m (0 for a solid cylinder)

    @property
    def xc(self):
        return self.x0 + self.length / 2


@dataclass
class Fins:
    N: int               # number of fins
    cr: float            # root chord [m]
    ct: float            # tip chord [m]
    span: float          # m
    sweep: float         # leading-edge sweep distance, root LE to tip LE [m]
    t: float             # thickness [m]
    x_le: float          # root leading edge station [m]
    cant_deg: float = 0.0
    G: float = 26.9e9    # shear modulus of the fin material, for flutter [Pa]

    @property
    def area(self):
        return 0.5 * (self.cr + self.ct) * self.span

    @property
    def AR(self):
        return self.span ** 2 / self.area

    @property
    def mac(self):
        """Mean aerodynamic chord."""
        cr, ct = self.cr, self.ct
        return 2 / 3 * (cr + ct - cr * ct / (cr + ct))

    @property
    def y_mac(self):
        """Spanwise position of the MAC, from the root."""
        return self.span * (self.cr + 2 * self.ct) / (3 * (self.cr + self.ct))

    @property
    def x_mac_le(self):
        return self.sweep * (self.cr + 2 * self.ct) / (3 * (self.cr + self.ct))

    @property
    def midchord_sweep(self):
        return np.arctan((self.sweep + self.ct / 2 - self.cr / 2) / self.span)


@dataclass
class Vehicle:
    name: str
    d: float                  # body (reference) diameter [m]
    L: float                  # overall length [m]
    Ln: float                 # nose length, tangent ogive [m]
    nose_tip_radius: float    # for the heat-flux estimate [m]
    fins: Fins
    components: list
    motor: object
    prop_x0: float            # forward face of the grain [m]
    prop_len: float           # grain length [m]
    roughness: float = 20e-6  # surface roughness [m]
    drag_factor: float = 1.10 # margin for excrescences / model uncertainty
    thrust_misalign_deg: float = 0.0

    def __post_init__(self):
        self.R = self.d / 2
        self.Aref = np.pi * self.R ** 2
        self.dry_mass = sum(c.mass for c in self.components)
        self.m0 = self.dry_mass + self.motor.mprop
        # tabulate mass properties against propellant burned so the
        # simulation can just interpolate
        burned = np.linspace(0, self.motor.mprop, 60)
        self._burned_table = burned
        self._props_table = np.array([self._mass_props_exact(m) for m in burned])

    # ------------------------------------------------------------------
    # Mass properties
    # ------------------------------------------------------------------
    def propellant_component(self, m_burned):
        """Remaining propellant as a hollow cylinder whose bore matches
        the current port area."""
        motor, grain = self.motor, self.motor.grain
        m_left = motor.mprop - m_burned
        if m_left <= 1e-9:
            return None
        i = min(np.searchsorted(motor.mburn, m_burned), len(motor.web) - 1)
        web = motor.web[i]
        Rg = grain.D / 2
        r_port = np.sqrt(min(grain.port_area(web), 0.98 * np.pi * Rg ** 2) / np.pi)
        return Component("propellant", m_left, self.prop_x0, self.prop_len, Rg, r_port)

    def _mass_props_exact(self, m_burned):
        parts = list(self.components)
        prop = self.propellant_component(m_burned)
        if prop is not None:
            parts.append(prop)
        m = sum(c.mass for c in parts)
        xcg = sum(c.mass * c.xc for c in parts) / m
        Ixx = sum(0.5 * c.mass * (c.r_out ** 2 + c.r_in ** 2) for c in parts)
        # each part as a cylinder, moved to the CG with the parallel-axis theorem
        Iyy = sum(c.mass * ((c.r_out ** 2 + c.r_in ** 2) / 4 + c.length ** 2 / 12 + (c.xc - xcg) ** 2)
                  for c in parts)
        return np.array([m, xcg, Ixx, Iyy])

    def mass_props(self, m_burned):
        """Returns mass, x_cg, Ixx, Iyy for a given propellant mass burned."""
        m_burned = np.clip(m_burned, 0, self.motor.mprop)
        return [np.interp(m_burned, self._burned_table, self._props_table[:, k]) for k in range(4)]

    # ------------------------------------------------------------------
    # Normal force and centre of pressure
    # ------------------------------------------------------------------
    def _single_fin_cna(self, M):
        """Normal-force slope of one fin panel, based on Aref [1/rad]."""
        f = self.fins
        Sf, s = f.area, f.span

        def subsonic(Mx):
            beta = np.sqrt(max(1 - Mx ** 2, 0.04))
            return (2 * np.pi * s ** 2 / self.Aref) / (
                1 + np.sqrt(1 + (beta * s ** 2 / (Sf * np.cos(f.midchord_sweep))) ** 2))

        def supersonic(Mx):
            beta = np.sqrt(Mx ** 2 - 1)
            tip_loss = max(1 - 1 / (2 * f.AR * beta), 0.5)
            return 4 / beta * tip_loss * Sf / self.Aref

        if M <= 0.9:
            return subsonic(M)
        if M >= 1.5:
            return supersonic(M)
        # no simple theory in between, so blend smoothly with a small transonic bump
        a, b = subsonic(0.9), supersonic(1.5)
        u = (M - 0.9) / 0.6
        return a + (b - a) * (3 * u ** 2 - 2 * u ** 3) + 0.15 * a * np.sin(np.pi * u)

    def _fin_cp(self, M):
        """Fin CP: Barrowman subsonic, moving to mid-MAC when supersonic."""
        f = self.fins
        cr, ct, xs = f.cr, f.ct, f.sweep
        x_sub = xs * (cr + 2 * ct) / (3 * (cr + ct)) + (cr + ct - cr * ct / (cr + ct)) / 6
        x_sup = f.x_mac_le + 0.5 * f.mac
        u = np.clip((M - 0.5) / 1.5, 0, 1)
        return f.x_le + x_sub + (x_sup - x_sub) * u

    def stability_coeffs(self, M):
        f = self.fins
        cna_nose = 2.0                   # slender-body result, any nose shape
        x_nose = 0.466 * self.Ln         # tangent ogive
        interference = 1 + self.R / (f.span + self.R)
        cna_one_fin = self._single_fin_cna(M)
        cna_fins = interference * f.N / 2 * cna_one_fin
        x_fin = self._fin_cp(M)
        cna = cna_nose + cna_fins
        xcp = (cna_nose * x_nose + cna_fins * x_fin) / cna
        return dict(CNa=cna, Xcp=xcp, CNa_nose=cna_nose, x_nose=x_nose,
                    CNa_fins=cna_fins, x_fin=x_fin, CNa1=cna_one_fin * interference)

    # ------------------------------------------------------------------
    # Drag
    # ------------------------------------------------------------------
    def drag_breakdown(self, M, rho, V, mu, thrusting, Ae=0.0):
        """Zero-lift drag coefficient and its parts.
        When the motor is firing the jet fills part of the base, so base drag drops."""
        f = self.fins
        V = max(V, 1.0)

        def skin_friction(length):
            Re = max(rho * V * length / mu, 1e4)
            cf = 1 / (3.46 * np.log10(Re) - 5.6) ** 2
            cf = max(cf, 0.032 * (self.roughness / length) ** 0.2)   # roughness limit
            if M < 0.9:
                return cf * (1 - 0.1 * M ** 2)
            return cf / (1 + 0.15 * M ** 2) ** 0.58

        fineness = self.L / self.d
        wet_body = np.pi * self.d * (self.L - 0.5 * self.Ln)
        wet_fins = 2 * f.N * f.area
        cd_friction = (skin_friction(self.L) * (1 + 1 / (2 * fineness)) * wet_body
                       + skin_friction(f.mac) * (1 + 2 * f.t / f.mac) * wet_fins) / self.Aref

        # nose wave drag: take an ogive as ~72% of the equivalent cone
        half_angle = np.arctan(self.R / self.Ln)

        def cone(Mx):
            return 2.1 * np.sin(half_angle) ** 2 + 0.5 * np.sin(half_angle) / np.sqrt(Mx ** 2 - 1)

        if M < 0.8:
            cd_nose = 0.0
        elif M < 1.3:
            u = (M - 0.8) / 0.5
            cd_nose = 0.72 * cone(1.3) * (3 * u ** 2 - 2 * u ** 3) * (1 + 0.25 * np.sin(np.pi * u))
        else:
            cd_nose = 0.72 * cone(M)

        # fin thickness drag (Ackeret, double wedge) plus leading-edge bluntness
        tc = f.t / f.mac

        def fin_wave(Mx):
            return 4 * tc ** 2 / np.sqrt(Mx ** 2 - 1) * f.N * f.area / self.Aref

        le_area = f.N * f.span * f.t / self.Aref
        if M < 0.8:
            cd_fin = le_area * 0.12 * M ** 2
        elif M < 1.3:
            u = (M - 0.8) / 0.5
            cd_fin = le_area * 0.12 * M ** 2 + fin_wave(1.3) * 1.3 * (3 * u ** 2 - 2 * u ** 3)
        else:
            cd_fin = fin_wave(M) + le_area * 0.3 / M

        cd_base_full = 0.12 + 0.13 * M ** 2 if M < 1 else 0.25 / M
        base_fraction = (self.Aref - (Ae if thrusting else 0.0)) / self.Aref
        cd_base = cd_base_full * max(base_fraction, 0)

        cd = (cd_friction + cd_nose + cd_fin + cd_base) * self.drag_factor
        return dict(CD=cd, fric=cd_friction, nose=cd_nose, fin=cd_fin, base=cd_base)

    # ------------------------------------------------------------------
    # Damping and roll
    # ------------------------------------------------------------------
    def damping(self, M, xcg):
        """Pitch damping Cmq, roll forcing Cl_delta (per rad of cant) and roll damping Clp.
        Rates are non-dimensionalised as q*d/2V and p*d/2V."""
        s = self.stability_coeffs(M)
        Cmq = -2 * (s['CNa_nose'] * ((s['x_nose'] - xcg) / self.d) ** 2
                    + s['CNa_fins'] * ((s['x_fin'] - xcg) / self.d) ** 2)
        f = self.fins
        r_fin = self.R + f.y_mac       # roll arm of the fin's mean chord
        Cl_delta = f.N * s['CNa1'] * r_fin / self.d
        Clp = -2 * f.N * s['CNa1'] * (r_fin / self.d) ** 2
        return Cmq, Cl_delta, Clp
