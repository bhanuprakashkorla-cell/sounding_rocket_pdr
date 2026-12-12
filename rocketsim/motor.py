"""
Solid rocket motor model.

How it works:
1. The grain geometry gives the burning area Ab as a function of web burned.
2. At each step, chamber pressure comes from mass balance:
       rho_p * r(Pc) * Ab = Pc * At / c*
   (gas made by the grain = gas leaving through the throat)
3. Thrust = Cf * Pc * At, with Cf from isentropic nozzle relations.

It is a quasi-steady 0-D model: no erosive burning and no ignition spike.
Tail-off is a simple exponential blow-down.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.ndimage import distance_transform_edt
from matplotlib.path import Path

G0 = 9.80665


# ---------------------------------------------------------------------
# Propellants
# ---------------------------------------------------------------------
class Propellant:
    def __init__(self, name, rho, cstar, gamma, burn_rate, cstar_efficiency=0.95):
        self.name = name
        self.rho = rho                              # density [kg/m^3]
        self.cstar = cstar * cstar_efficiency       # delivered c* [m/s]
        self.gamma = gamma
        self.burn_rate = burn_rate                  # function: Pc [Pa] -> r [m/s]


def knsb_burn_rate(Pc):
    """KNSB (65/35 potassium nitrate / sorbitol).
    Piecewise r = a * P^n fit from Richard Nakka's strand-burner data.
    r in mm/s, P in MPa."""
    P = max(Pc / 1e6, 0.101)
    ranges = [(0.779, 8.875, 0.619),
              (2.572, 7.553, -0.009),
              (5.930, 3.841, 0.688),
              (8.502, 17.20, -0.148),
              (11.20, 4.775, 0.442)]
    for p_max, a, n in ranges:
        if P <= p_max:
            return a * P ** n * 1e-3
    a, n = ranges[-1][1:]
    return a * P ** n * 1e-3


def composite_burn_rate(Pc):
    """AP/HTPB/Al 68/18/14 with coarse AP for a slow burn.
    r = 3.2 mm/s * P[MPa]^0.35 (assumed, typical for this class)."""
    return 3.2e-3 * (max(Pc, 1e5) / 1e6) ** 0.35


KNSB = Propellant("KNSB 65/35", rho=1750.0, cstar=908.0, gamma=1.137,
                  burn_rate=knsb_burn_rate, cstar_efficiency=0.95)
AP_HTPB = Propellant("AP/HTPB/Al 68/18/14", rho=1760.0, cstar=1560.0, gamma=1.18,
                     burn_rate=composite_burn_rate, cstar_efficiency=0.97)


# ---------------------------------------------------------------------
# Grain geometries
# ---------------------------------------------------------------------
class BatesGrain:
    """N cylindrical segments. Outer surface inhibited; core and both
    ends burn. With L ~ (3D + d0)/2 the burning area stays nearly constant."""

    def __init__(self, N, D, d0, L):
        self.N, self.D, self.d0, self.L = N, D, d0, L
        self.web_max = min((D - d0) / 2, L / 2)

    def burn_area(self, x):
        if x >= self.web_max:
            return 0.0
        d = self.d0 + 2 * x          # core grows
        Li = self.L - 2 * x          # segment shortens from both ends
        return self.N * (np.pi * d * Li + 2 * np.pi / 4 * (self.D ** 2 - d ** 2))

    def volume(self, x):
        d = min(self.d0 + 2 * x, self.D)
        Li = max(self.L - 2 * x, 0)
        return self.N * np.pi / 4 * (self.D ** 2 - d ** 2) * Li

    def port_area(self, x):
        return np.pi / 4 * (self.d0 + 2 * x) ** 2

    def describe(self):
        return (f"BATES x{self.N}: OD {self.D*1e3:.1f} mm, core {self.d0*1e3:.1f} mm, "
                f"segment {self.L*1e3:.1f} mm")


class StarGrain:
    """Case-bonded star grain with inhibited ends.

    A star has no neat closed-form burn-back, so I do it numerically:
    put the cross-section on a grid, and for every propellant cell find its
    distance to the port (scipy's Euclidean distance transform). A cell burns
    when the flame front has travelled that distance. The burning perimeter
    is then d(burned area)/d(web)."""

    def __init__(self, D, L, n_points, r_inner, r_outer, n_grid=900):
        self.D, self.L, self.n = D, L, n_points
        self.r_inner, self.r_outer = r_inner, r_outer
        R = D / 2
        g = np.linspace(-R, R, n_grid)
        self.h = g[1] - g[0]
        X, Y = np.meshgrid(g, g)
        inside_case = X ** 2 + Y ** 2 <= R ** 2

        # star-shaped port polygon, alternating tip and valley radii
        ang = np.linspace(0, 2 * np.pi, 2 * n_points, endpoint=False)
        rad = np.where(np.arange(2 * n_points) % 2 == 0, r_outer, r_inner)
        poly = np.c_[rad * np.cos(ang + np.pi / 2), rad * np.sin(ang + np.pi / 2)]
        port = Path(poly).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)

        dist = distance_transform_edt(~port) * self.h
        dist = np.where(inside_case, dist, np.inf)
        cells = np.sort(dist[inside_case & ~port].ravel())
        cell_area = self.h ** 2

        self.webs = np.linspace(0, cells.max(), 300)
        burned = np.searchsorted(cells, self.webs, side='right') * cell_area
        self.A0 = cells.size * cell_area            # initial propellant area
        self.A_remaining = self.A0 - burned

        perim = np.gradient(burned, self.webs)
        perim[:3] = perim[3]                        # first few points are grid noise
        k = 13                                      # light moving-average smoothing
        perim = np.convolve(np.pad(perim, k // 2, mode='edge'), np.ones(k) / k, mode='valid')
        self.perimeter = perim
        self.web_max = self.webs[-1]

        # kept for plotting
        self.X, self.Y, self.port, self.dist, self.inside = X, Y, port, dist, inside_case

    def burn_area(self, x):
        if x >= self.web_max:
            return 0.0
        return np.interp(x, self.webs, self.perimeter) * self.L

    def volume(self, x):
        return np.interp(x, self.webs, self.A_remaining) * self.L

    def port_area(self, x):
        return np.pi * (self.D / 2) ** 2 - np.interp(x, self.webs, self.A_remaining)

    def describe(self):
        loading = self.A0 / (np.pi * (self.D / 2) ** 2) * 100
        return (f"{self.n}-point star: D {self.D*1e3:.0f} mm, L {self.L:.2f} m, "
                f"valley r {self.r_inner*1e3:.0f} mm, tip r {self.r_outer*1e3:.0f} mm, "
                f"web {self.web_max*1e3:.1f} mm, loading {loading:.1f}%")


# ---------------------------------------------------------------------
# Nozzle and ballistics
# ---------------------------------------------------------------------
def vacuum_cf(gamma, eps):
    """Ideal vacuum thrust coefficient and pe/Pc for area ratio eps."""
    g = gamma

    def area_ratio(M):
        return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M ** 2)) ** ((g + 1) / (2 * (g - 1)))

    Me = brentq(lambda M: area_ratio(M) - eps, 1.0001, 20)
    pe_pc = (1 + (g - 1) / 2 * Me ** 2) ** (-g / (g - 1))
    cf_momentum = np.sqrt(2 * g ** 2 / (g - 1) * (2 / (g + 1)) ** ((g + 1) / (g - 1))
                          * (1 - pe_pc ** ((g - 1) / g)))
    return cf_momentum + pe_pc * eps, pe_pc


class Motor:
    def __init__(self, name, propellant, grain, throat_dia, eps, cf_efficiency=0.95, dt=0.002):
        self.name = name
        self.prop = propellant
        self.grain = grain
        self.Dt = throat_dia
        self.eps = eps
        self.At = np.pi / 4 * throat_dia ** 2
        self.Ae = self.At * eps
        self.De = np.sqrt(4 * self.Ae / np.pi)
        cf, self.pe_pc = vacuum_cf(propellant.gamma, eps)
        self.cf_vac = cf * cf_efficiency
        self._burn(dt)

    def _chamber_pressure(self, Ab):
        """Solve rho*r(Pc)*Ab = Pc*At/c* for Pc. brentq because the
        KNSB burn law is piecewise, so the closed form doesn't apply."""
        p = self.prop
        balance = lambda Pc: p.rho * p.burn_rate(Pc) * Ab - Pc * self.At / p.cstar
        return brentq(balance, 1e4, 3e8)

    def _burn(self, dt):
        p, g = self.prop, self.grain
        self.mprop = g.volume(0) * p.rho

        t, x = 0.0, 0.0
        times, pressures, thrusts, webs, areas, mdots = [], [], [], [], [], []
        while True:
            Ab = g.burn_area(x)
            if Ab <= 1e-9 or x >= g.web_max:
                break
            Pc = self._chamber_pressure(Ab)
            times.append(t)
            pressures.append(Pc)
            webs.append(x)
            areas.append(Ab)
            mdots.append(Pc * self.At / p.cstar)
            thrusts.append(self.cf_vac * Pc * self.At)
            x += p.burn_rate(Pc) * dt
            t += dt

        # tail-off: chamber blows down once the grain is gone
        tau = 0.03 if self.mprop < 5 else 0.15
        P_end = pressures[-1]
        for k in range(1, int(5 * tau / dt)):
            Pc = P_end * np.exp(-k * dt / tau)
            times.append(t + k * dt)
            pressures.append(Pc)
            webs.append(g.web_max)
            areas.append(0.0)
            mdots.append(Pc * self.At / p.cstar)
            thrusts.append(self.cf_vac * Pc * self.At)

        self.t = np.array(times)
        self.Pc = np.array(pressures)
        self.thrust_vac = np.array(thrusts)
        self.mdot = np.array(mdots)
        self.Ab = np.array(areas)
        self.web = np.array(webs)
        self.Kn = self.Ab / self.At
        self.burn_time = self.t[-1]

        # integrate mass flow, then scale so the total is exactly the propellant mass
        burned = np.concatenate([[0], np.cumsum(0.5 * (self.mdot[1:] + self.mdot[:-1]) * np.diff(self.t))])
        self.mburn = burned * self.mprop / burned[-1]
        self.impulse_vac = np.trapezoid(self.thrust_vac, self.t)
        self.isp_vac = self.impulse_vac / (self.mprop * G0)

    def thrust(self, t, p_ambient):
        """Thrust at time t with ambient pressure p_ambient."""
        if t < 0 or t > self.burn_time:
            return 0.0
        return max(np.interp(t, self.t, self.thrust_vac) - p_ambient * self.Ae, 0.0)

    def mass_burned(self, t):
        if t <= 0:
            return 0.0
        if t >= self.burn_time:
            return self.mprop
        return np.interp(t, self.t, self.mburn)

    def summary(self, p_ambient=101325.0):
        thrust_sl = np.maximum(self.thrust_vac - p_ambient * self.Ae, 0)
        impulse_sl = np.trapezoid(thrust_sl, self.t)
        return dict(propellant=self.prop.name, grain=self.grain.describe(),
                    mprop=self.mprop, burn_time=self.burn_time,
                    Pc_max=self.Pc.max(), Pc_avg=np.trapezoid(self.Pc, self.t) / self.burn_time,
                    Kn_init=self.Kn[0], Kn_max=self.Kn.max(),
                    T_max_sl=thrust_sl.max(), T_avg_sl=impulse_sl / self.burn_time,
                    I_sl=impulse_sl, I_vac=self.impulse_vac,
                    Isp_sl=impulse_sl / (self.mprop * G0), Isp_vac=self.isp_vac,
                    Dt=self.Dt, De=self.De, eps=self.eps)
