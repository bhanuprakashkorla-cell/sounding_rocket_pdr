"""
Earth and atmosphere models.

- Earth shape: WGS-84 ellipsoid
- Gravity: point mass + J2 (oblateness) term
- Atmosphere: US Standard Atmosphere 1976 (0-86 km), with a simple
  exponential extension above that, which is good enough up to ~120 km.

ECI and ECEF are aligned at t = 0, so the only difference between them
is a rotation about z by OMEGA_E * t.
"""
import numpy as np

# WGS-84 constants
RE = 6378137.0                  # equatorial radius [m]
FLATTENING = 1 / 298.257223563
E2 = FLATTENING * (2 - FLATTENING)   # first eccentricity squared
MU = 3.986004418e14             # Earth's GM [m^3/s^2]
J2 = 1.08262668e-3
OMEGA_E = 7.2921159e-5          # Earth rotation rate [rad/s]
G0 = 9.80665
W_E = np.array([0.0, 0.0, OMEGA_E])


def gravity_j2(r):
    """Gravity acceleration at position r (ECI or ECEF), including J2."""
    x, y, z = r
    rn = np.linalg.norm(r)
    k = 1.5 * J2 * (RE / rn) ** 2
    zr2 = (z / rn) ** 2
    f = -MU / rn ** 3
    return np.array([f * x * (1 + k * (1 - 5 * zr2)),
                     f * y * (1 + k * (1 - 5 * zr2)),
                     f * z * (1 + k * (3 - 5 * zr2))])


def geodetic_to_ecef(lat, lon, h):
    """Geodetic latitude/longitude (rad) and height (m) to ECEF position."""
    N = RE / np.sqrt(1 - E2 * np.sin(lat) ** 2)   # prime vertical radius
    return np.array([(N + h) * np.cos(lat) * np.cos(lon),
                     (N + h) * np.cos(lat) * np.sin(lon),
                     (N * (1 - E2) + h) * np.sin(lat)])


def ecef_to_geodetic(r):
    """ECEF position to geodetic (lat, lon, h). There is no closed form,
    so iterate - six passes is far more than needed at these altitudes."""
    x, y, z = r
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1 - E2))
    for _ in range(6):
        N = RE / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(z, p * (1 - E2 * N / (N + h)))
    N = RE / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - N
    return lat, lon, h


def rot_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ecef_to_eci(t):
    """Rotation matrix taking an ECEF vector to ECI at time t."""
    return rot_z(OMEGA_E * t)


def enu_basis(lat, lon):
    """East, North, Up unit vectors (in ECEF) at a geodetic lat/lon."""
    sl, cl, so, co = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    east = np.array([-so, co, 0])
    north = np.array([-sl * co, -sl * so, cl])
    up = np.array([cl * co, cl * so, sl])
    return east, north, up


def local_horizon_basis(r):
    """East, North, Up for the geocentric local horizon at r.
    Used for flight-path angle and azimuth, so 'up' is along r."""
    up = r / np.linalg.norm(r)
    east = np.cross([0, 0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    return east, north, up


# ---------------------------------------------------------------------
# US Standard Atmosphere 1976
# ---------------------------------------------------------------------
R_AIR = 287.05287
GAMMA_AIR = 1.4
R0_GEOPOT = 6356766.0

# layer base geopotential altitudes [m] and lapse rates [K/m]
_H_BASE = np.array([0, 11000, 20000, 32000, 47000, 51000, 71000, 84852.0])
_LAPSE = np.array([-0.0065, 0, 0.001, 0.0028, 0, -0.0028, -0.002, 0])

# work out base temperature and pressure of every layer once
_T_BASE = [288.15]
_P_BASE = [101325.0]
for _i in range(len(_H_BASE) - 1):
    T0, P0, L = _T_BASE[-1], _P_BASE[-1], _LAPSE[_i]
    dh = _H_BASE[_i + 1] - _H_BASE[_i]
    T1 = T0 + L * dh
    if L == 0:
        P1 = P0 * np.exp(-G0 * dh / (R_AIR * T0))
    else:
        P1 = P0 * (T1 / T0) ** (-G0 / (L * R_AIR))
    _T_BASE.append(T1)
    _P_BASE.append(P1)
_T_BASE, _P_BASE = np.array(_T_BASE), np.array(_P_BASE)


def atmosphere(z):
    """Geometric altitude z [m] -> temperature [K], pressure [Pa],
    density [kg/m^3], speed of sound [m/s]."""
    z = max(z, -500.0)
    h = R0_GEOPOT * z / (R0_GEOPOT + z)       # geopotential altitude
    if h < _H_BASE[-1]:
        i = np.searchsorted(_H_BASE, h, side='right') - 1
        T0, P0, L = _T_BASE[i], _P_BASE[i], _LAPSE[i]
        T = T0 + L * (h - _H_BASE[i])
        if L == 0:
            p = P0 * np.exp(-G0 * (h - _H_BASE[i]) / (R_AIR * T0))
        else:
            p = P0 * (T / T0) ** (-G0 / (L * R_AIR))
    else:
        # above 86 km: keep the last temperature and decay pressure exponentially
        T = _T_BASE[-1]
        p = _P_BASE[-1] * np.exp(-G0 * (h - _H_BASE[-1]) / (R_AIR * T))
    rho = p / (R_AIR * T)
    a = np.sqrt(GAMMA_AIR * R_AIR * T)
    return T, p, rho, a


def viscosity(T):
    """Dynamic viscosity of air from Sutherland's law [Pa s]."""
    return 1.458e-6 * T ** 1.5 / (T + 110.4)
