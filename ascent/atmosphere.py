"""U.S. Standard Atmosphere 1976.

0-86 km: the seven geopotential layers of the standard (exact formulas).
Above 86 km: log-linear interpolation of the standard's tabulated density, with
temperature held at its 86 km value (only density matters up there; Mach number
and back-pressure on the engines are negligible).
"""

from __future__ import annotations

import math

G0 = 9.80665            # m/s^2, standard gravity
R_AIR = 287.0531        # J/(kg K), R*/M0 of the 1976 standard
GAMMA = 1.4
R0_GEOPOT = 6356.766e3  # m, effective Earth radius for geopotential altitude

# Layer bases: geopotential altitude (m), base temperature (K), lapse rate (K/m), base pressure (Pa)
_LAYERS = (
    (0.0, 288.15, -0.0065, 101325.0),
    (11000.0, 216.65, 0.0, 22632.06),
    (20000.0, 216.65, 0.0010, 5474.889),
    (32000.0, 228.65, 0.0028, 868.0187),
    (47000.0, 270.65, 0.0, 110.9063),
    (51000.0, 270.65, -0.0028, 66.93887),
    (71000.0, 214.65, -0.0020, 3.956420),
)
_H_TOP = 84852.0        # geopotential m (86 km geometric)
_T_TOP = 186.946        # K

# Tabulated density above 86 km (geometric altitude km, kg/m^3), U.S. Standard Atmosphere 1976
_UPPER = (
    (86.0, 6.958e-6), (100.0, 5.604e-7), (110.0, 9.708e-8), (120.0, 2.222e-8),
    (130.0, 8.152e-9), (140.0, 3.831e-9), (150.0, 2.076e-9), (160.0, 1.233e-9),
    (180.0, 5.194e-10), (200.0, 2.541e-10), (250.0, 6.073e-11), (300.0, 1.916e-11),
    (400.0, 2.803e-12), (500.0, 5.215e-13), (600.0, 1.137e-13), (1000.0, 3.561e-15),
)
_UPPER_Z = [z * 1e3 for z, _ in _UPPER]
_UPPER_LNRHO = [math.log(r) for _, r in _UPPER]


def geopotential(z_m: float) -> float:
    return R0_GEOPOT * z_m / (R0_GEOPOT + z_m)


def atmosphere(z_m: float) -> tuple[float, float, float, float]:
    """Return (temperature K, pressure Pa, density kg/m^3, speed of sound m/s) at geometric altitude z."""
    z = max(z_m, 0.0)
    if z <= 86000.0:
        h = geopotential(z)
        base = _LAYERS[0]
        for layer in _LAYERS:
            if h >= layer[0]:
                base = layer
        hb, tb, lapse, pb = base
        if lapse == 0.0:
            t = tb
            p = pb * math.exp(-G0 * (h - hb) / (R_AIR * tb))
        else:
            t = tb + lapse * (h - hb)
            p = pb * (t / tb) ** (-G0 / (R_AIR * lapse))
        rho = p / (R_AIR * t)
    else:
        t = _T_TOP
        # find bracketing table entries (log-linear; linear extrapolation past the table)
        i = 0
        while i < len(_UPPER_Z) - 2 and z > _UPPER_Z[i + 1]:
            i += 1
        z0, z1 = _UPPER_Z[i], _UPPER_Z[i + 1]
        l0, l1 = _UPPER_LNRHO[i], _UPPER_LNRHO[i + 1]
        rho = math.exp(l0 + (l1 - l0) * (z - z0) / (z1 - z0))
        p = rho * R_AIR * t
    a = math.sqrt(GAMMA * R_AIR * t)
    return t, p, rho, a
