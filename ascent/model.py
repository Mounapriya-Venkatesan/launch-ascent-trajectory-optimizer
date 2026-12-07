"""3-DOF planar ascent of a two-stage launch vehicle, with steering optimization.

Frame and assumptions
---------------------
* Planar motion in the trajectory plane of a due-east launch, in inertial Cartesian
  coordinates (x, y) centered on the Earth. The pad starts at (R, 0) and downrange is
  counter-clockwise (+theta).
* Spherical Earth with inverse-square gravity (no J2).
* Earth rotation enters as the pad's eastward speed and the co-rotating atmosphere,
  using the in-plane rate omega*cos(latitude). This is the usual planar treatment of a
  due-east launch; the target orbit inclination equals the launch latitude.
* U.S. Standard Atmosphere 1976. Drag uses a Mach-dependent axial drag coefficient and
  acts opposite the air-relative velocity (zero lift).
* Thrust = vacuum thrust - ambient pressure x nozzle exit area, at constant mass flow.

Steering
--------
* Stage 1: vertical rise, a pitch-over "kick" ramp, then a zero-angle-of-attack gravity
  turn. The commanded pitch is min(kick ramp, air-relative flight-path angle), so the
  hand-off to the gravity turn is continuous.
* Stage 2: linear tangent steering, tan(pitch) = a + b*tau, with pitch measured above the
  local horizontal and tau the time since stage-2 ignition. This is the optimal-control
  solution for vacuum flight over a flat Earth and a standard upper-stage guidance form.

Optimization
------------
SciPy SLSQP picks the kick angle and the two linear-tangent coefficients to maximize
payload, subject to stage-2 burnout exactly at the target circular orbit (altitude,
speed, and zero flight-path angle).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize

from .atmosphere import G0, atmosphere

MU = 3.986004418e14       # m^3/s^2
R_E = 6378137.0           # m, equatorial radius
OMEGA_E = 7.2921159e-5    # rad/s


# ----------------------------------------------------------------- vehicle ---

@dataclass(frozen=True)
class Stage:
    dry_kg: float
    prop_kg: float
    mdot_kgs: float
    isp_vac_s: float
    exit_area_m2: float          # nozzle exit area (sets the back-pressure thrust loss)
    reserve_frac: float = 0.0    # propellant held back (e.g., for booster recovery)

    @property
    def thrust_vac_n(self) -> float:
        return self.mdot_kgs * self.isp_vac_s * G0

    @property
    def burn_s(self) -> float:
        return self.prop_kg * (1.0 - self.reserve_frac) / self.mdot_kgs

    @property
    def mass_at_separation_kg(self) -> float:
        return self.dry_kg + self.prop_kg * self.reserve_frac

    def thrust_n(self, p_amb: float) -> float:
        return self.thrust_vac_n - p_amb * self.exit_area_m2


def exit_area_from_isps(mdot: float, isp_vac: float, isp_sl: float) -> float:
    """Nozzle exit area implied by vacuum and sea-level Isp: (Isp_vac - Isp_sl) * mdot * g0 / p0."""
    return (isp_vac - isp_sl) * mdot * G0 / 101325.0


# Axial drag coefficient vs Mach for a slender launch vehicle (generic, illustrative)
CD_MACH = (0.0, 0.6, 0.8, 0.95, 1.05, 1.2, 1.5, 2.0, 3.0, 5.0, 10.0)
CD_VALUE = (0.30, 0.30, 0.33, 0.45, 0.52, 0.50, 0.44, 0.37, 0.31, 0.27, 0.25)


@dataclass(frozen=True)
class Vehicle:
    """Notional medium-lift two-stage methalox vehicle: illustrative numbers, not any company's design."""
    stage1: Stage = field(default_factory=lambda: Stage(
        dry_kg=45_000.0, prop_kg=400_000.0, mdot_kgs=2_300.0, isp_vac_s=347.0,
        exit_area_m2=exit_area_from_isps(2_300.0, 347.0, 311.0)))
    stage2: Stage = field(default_factory=lambda: Stage(
        dry_kg=6_000.0, prop_kg=95_000.0, mdot_kgs=280.0, isp_vac_s=365.0, exit_area_m2=4.0))
    fairing_kg: float = 2_000.0
    diameter_m: float = 5.4
    vertical_s: float = 10.0       # vertical rise before pitch-over
    kick_s: float = 10.0           # duration of the pitch-over ramp
    coast_s: float = 4.0           # stage separation to stage-2 ignition
    fairing_after_s: float = 30.0  # fairing jettison, seconds after stage-2 ignition
    cd_scale: float = 1.0          # multiplier on the drag-coefficient table (aero uncertainty trades)

    @property
    def area_m2(self) -> float:
        return math.pi * self.diameter_m ** 2 / 4.0

    def with_(self, **kw) -> "Vehicle":
        return replace(self, **kw)

    def with_stage(self, which: int, **kw) -> "Vehicle":
        if which == 1:
            return replace(self, stage1=replace(self.stage1, **kw))
        return replace(self, stage2=replace(self.stage2, **kw))

    def liftoff_mass(self, payload_kg: float) -> float:
        s1, s2 = self.stage1, self.stage2
        return s1.dry_kg + s1.prop_kg + s2.dry_kg + s2.prop_kg + self.fairing_kg + payload_kg


@dataclass(frozen=True)
class Mission:
    altitude_m: float = 200e3       # target circular orbit
    latitude_deg: float = 28.5      # due-east launch, so inclination = latitude

    @property
    def omega(self) -> float:
        return OMEGA_E * math.cos(math.radians(self.latitude_deg))

    @property
    def v_circ(self) -> float:
        return math.sqrt(MU / (R_E + self.altitude_m))


@dataclass(frozen=True)
class Steering:
    kick_deg: float
    a: float          # linear tangent intercept
    b: float          # linear tangent slope (1/s)


# -------------------------------------------------------------- simulation ---

def drag_coefficient(mach: float) -> float:
    if mach >= CD_MACH[-1]:
        return CD_VALUE[-1]
    i = 0
    while mach > CD_MACH[i + 1]:
        i += 1
    f = (mach - CD_MACH[i]) / (CD_MACH[i + 1] - CD_MACH[i])
    return CD_VALUE[i] + f * (CD_VALUE[i + 1] - CD_VALUE[i])


def _local(s, omega):
    """Radial/horizontal unit vectors, air-relative velocity and its flight-path angle."""
    x, y, vx, vy = s[0], s[1], s[2], s[3]
    r = math.hypot(x, y)
    rx, ry = x / r, y / r
    tx, ty = -ry, rx
    vrx, vry = vx + omega * y, vy - omega * x
    vrel = math.hypot(vrx, vry)
    if vrel > 1e-6:
        gamma_rel = math.atan2(vrx * rx + vry * ry, vrx * tx + vry * ty)
    else:  # at liftoff the air-relative velocity starts along the vertical thrust
        gamma_rel = math.pi / 2
    return r, rx, ry, tx, ty, vrx, vry, vrel, gamma_rel


def _pitch_cmd(phase, t, gamma_rel, veh, steer, t_ign2):
    if phase == "vertical":
        return math.pi / 2
    if phase == "stage1":
        frac = min(max((t - veh.vertical_s) / veh.kick_s, 0.0), 1.0)
        ramp = math.pi / 2 - math.radians(steer.kick_deg) * frac
        return min(ramp, gamma_rel)
    if phase == "stage2":
        return math.atan(steer.a + steer.b * (t - t_ign2))
    return None  # coast: engines off


def _stage_for(phase, veh):
    return veh.stage1 if phase in ("vertical", "stage1") else veh.stage2


def _forces(phase, t, s, veh, steer, t_ign2, omega):
    """All accelerations and diagnostic terms at one instant."""
    r, rx, ry, tx, ty, vrx, vry, vrel, gam = _local(s, omega)
    m = s[4]
    _, p, rho, a_snd = atmosphere(r - R_E)
    q = 0.5 * rho * vrel * vrel
    drag = q * veh.cd_scale * drag_coefficient(vrel / a_snd) * veh.area_m2
    ux, uy = (vrx / vrel, vry / vrel) if vrel > 1e-6 else (rx, ry)
    pitch = _pitch_cmd(phase, t, gam, veh, steer, t_ign2)
    if pitch is not None:
        stage = _stage_for(phase, veh)
        thrust = stage.thrust_n(p)
        dx = math.cos(pitch) * tx + math.sin(pitch) * rx
        dy = math.cos(pitch) * ty + math.sin(pitch) * ry
        mdot = stage.mdot_kgs
    else:
        stage, thrust, dx, dy, mdot = None, 0.0, 0.0, 0.0, 0.0
    g = MU / (r * r)
    a_specific_x = thrust / m * dx - drag / m * ux      # sensed (non-gravitational) acceleration
    a_specific_y = thrust / m * dy - drag / m * uy
    return {
        "r": r, "rx": rx, "ry": ry, "p": p, "q": q, "mach": vrel / a_snd, "drag": drag,
        "vrel": vrel, "gamma_rel": gam, "pitch": pitch, "stage": stage, "dir": (dx, dy),
        "u": (ux, uy), "g": g, "mdot": mdot, "asx": a_specific_x, "asy": a_specific_y,
    }


def _rhs(phase, t, s, veh, steer, t_ign2, omega):
    f = _forces(phase, t, s, veh, steer, t_ign2, omega)
    return (s[2], s[3], f["asx"] - f["g"] * f["rx"], f["asy"] - f["g"] * f["ry"], -f["mdot"])


def _rk4(phase, t0, t1, s0, dt, veh, steer, t_ign2, omega, ts, ss, phases):
    n = max(1, int(math.ceil((t1 - t0) / dt - 1e-9)))
    h = (t1 - t0) / n
    s = list(s0)
    for k in range(n):
        t = t0 + k * h
        k1 = _rhs(phase, t, s, veh, steer, t_ign2, omega)
        k2 = _rhs(phase, t + 0.5 * h, [s[i] + 0.5 * h * k1[i] for i in range(5)], veh, steer, t_ign2, omega)
        k3 = _rhs(phase, t + 0.5 * h, [s[i] + 0.5 * h * k2[i] for i in range(5)], veh, steer, t_ign2, omega)
        k4 = _rhs(phase, t + h, [s[i] + h * k3[i] for i in range(5)], veh, steer, t_ign2, omega)
        s = [s[i] + h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(5)]
        ts.append(t0 + (k + 1) * h)
        ss.append(list(s))
        phases.append(phase)
    return s


@dataclass
class Trajectory:
    t: np.ndarray
    state: np.ndarray        # columns x, y, vx, vy, m
    phase: list              # phase of the interval that ENDS at each sample
    segments: list           # (phase, first index, last index, mass drop applied at start)
    events: dict
    veh: Vehicle
    mission: Mission
    steer: Steering
    payload_kg: float


def simulate(steer: Steering, payload_kg: float, veh: Vehicle = Vehicle(),
             mission: Mission = Mission(), dt: float = 0.5) -> Trajectory:
    """Fly the ascent from liftoff to stage-2 burnout with fixed-step RK4."""
    om = mission.omega
    s1, s2 = veh.stage1, veh.stage2
    s = [R_E, 0.0, 0.0, om * R_E, veh.liftoff_mass(payload_kg)]
    ts, ss, ph = [0.0], [list(s)], ["vertical"]
    t_meco = s1.burn_s
    t_ign2 = t_meco + veh.coast_s
    t_fair = t_ign2 + veh.fairing_after_s
    t_seco = t_ign2 + s2.burn_s
    plan = [("vertical", 0.0, veh.vertical_s, 0.0),
            ("stage1", veh.vertical_s, t_meco, 0.0),
            ("coast", t_meco, t_ign2, s1.mass_at_separation_kg),
            ("stage2", t_ign2, t_fair, 0.0),
            ("stage2", t_fair, t_seco, veh.fairing_kg)]
    segments, events = [], {"meco": t_meco, "ign2": t_ign2, "fairing": t_fair, "seco": t_seco}
    for phase, t0, t1, drop in plan:
        if drop:
            s[4] -= drop
        i0 = len(ts) - 1
        if phase == "coast":
            events["meco_state"] = list(ss[-1])
            events["meco_index"] = i0
        if phase == "stage2" and t0 == t_fair:
            events["fairing_index"] = i0
        s = _rk4(phase, t0, t1, s, dt, veh, steer, t_ign2, om, ts, ss, ph)
        segments.append((phase, i0, len(ts) - 1, drop))
    return Trajectory(np.array(ts), np.array(ss), ph, segments, events, veh, mission, steer, payload_kg)


def burnout(traj: Trajectory) -> dict:
    x, y, vx, vy, m = traj.state[-1]
    r = math.hypot(x, y)
    v = math.hypot(vx, vy)
    gamma = math.asin((x * vx + y * vy) / (r * v))
    return {"alt_m": r - R_E, "v_ms": v, "gamma_deg": math.degrees(gamma), "mass_kg": m}


# ------------------------------------------------------------ diagnostics ---

def _terms(phase, t, s, traj):
    """Flight quantities and delta-V budget integrands at one instant.

    The budget is written for the speed relative to the rotating Earth, where it is exact:
      d|v_rel|/dt = T_vac/m - T_vac/m (1 - cos a) - p A_e cos(a)/m - D/m - (g - w^2 r) sin(gamma_rel)
    (a = angle between thrust and v_rel; the Coriolis term is perpendicular to v_rel and
    does no work on |v_rel|).
    """
    om = traj.mission.omega
    f = _forces(phase, t, s, traj.veh, traj.steer, traj.events["ign2"], om)
    m = s[4]
    out = {
        "alt_m": f["r"] - R_E,
        "downrange_m": R_E * (math.atan2(s[1], s[0]) - om * t),
        "v_rel": f["vrel"],
        "v_inertial": math.hypot(s[2], s[3]),
        "gamma_rel_deg": math.degrees(f["gamma_rel"]),
        "pitch_deg": math.degrees(f["pitch"]) if f["pitch"] is not None else math.nan,
        "q_pa": f["q"],
        "mach": f["mach"],
        "accel_g": math.hypot(f["asx"], f["asy"]) / G0,
        "drag": f["drag"] / m,
        "gravity": (f["g"] - om * om * f["r"]) * math.sin(f["gamma_rel"]),
        "ideal": 0.0, "steering": 0.0, "backpressure": 0.0,
    }
    if f["stage"] is not None:
        tvac = f["stage"].thrust_vac_n
        cos_a = f["dir"][0] * f["u"][0] + f["dir"][1] * f["u"][1]
        out["ideal"] = tvac / m
        out["steering"] = tvac / m * (1.0 - cos_a)
        out["backpressure"] = f["p"] * f["stage"].exit_area_m2 * cos_a / m
    return out


def history(traj: Trajectory) -> dict:
    keys = ("alt_m", "downrange_m", "v_rel", "v_inertial", "gamma_rel_deg", "pitch_deg", "q_pa",
            "mach", "accel_g", "drag", "gravity", "ideal", "steering", "backpressure")
    out = {k: np.zeros(len(traj.t)) for k in keys}
    for i in range(len(traj.t)):
        d = _terms(traj.phase[i], traj.t[i], traj.state[i], traj)
        for k in keys:
            out[k][i] = d[k]
    return out


BUDGET_TERMS = ("ideal", "gravity", "drag", "steering", "backpressure")


def loss_budget(traj: Trajectory) -> dict:
    """Delta-V budget in m/s. Closes: ideal = v_rel_final + gravity + drag + steering + backpressure.

    Integrated segment by segment with the trapezoid rule; each segment's first sample is
    re-evaluated with that segment's phase and mass, so staging events do not smear.
    """
    tot = dict.fromkeys(BUDGET_TERMS, 0.0)
    for phase, i0, i1, drop in traj.segments:
        s_start = traj.state[i0].copy()
        s_start[4] -= drop
        prev = _terms(phase, traj.t[i0], s_start, traj)
        for i in range(i0 + 1, i1 + 1):
            cur = _terms(phase, traj.t[i], traj.state[i], traj)
            dt = traj.t[i] - traj.t[i - 1]
            for k in BUDGET_TERMS:
                tot[k] += 0.5 * dt * (prev[k] + cur[k])
            prev = cur
    last = _terms(traj.phase[-1], traj.t[-1], traj.state[-1], traj)
    v_rel_f, v_in_f = last["v_rel"], last["v_inertial"]
    losses = tot["gravity"] + tot["drag"] + tot["steering"] + tot["backpressure"]
    return {
        "ideal_ms": tot["ideal"],
        "gravity_ms": tot["gravity"],
        "drag_ms": tot["drag"],
        "steering_ms": tot["steering"],
        "backpressure_ms": tot["backpressure"],
        "total_losses_ms": losses,
        "v_rel_final_ms": v_rel_f,
        "rotation_credit_ms": v_in_f - v_rel_f,
        "v_inertial_final_ms": v_in_f,
        "closure_error_ms": tot["ideal"] - (v_rel_f + losses),
        "ideal_rocket_equation_ms": ideal_rocket_equation(traj.veh, traj.payload_kg),
    }


def ideal_rocket_equation(veh: Vehicle, payload_kg: float) -> float:
    """Sum of Isp_vac * g0 * ln(m0/mf) over the burns, accounting for the fairing drop mid-burn."""
    s1, s2 = veh.stage1, veh.stage2
    m0 = veh.liftoff_mass(payload_kg)
    m1 = m0 - s1.prop_kg * (1 - s1.reserve_frac)
    dv1 = s1.isp_vac_s * G0 * math.log(m0 / m1)
    m2 = s2.dry_kg + s2.prop_kg + veh.fairing_kg + payload_kg
    m_fair = m2 - s2.mdot_kgs * veh.fairing_after_s
    m_end = s2.dry_kg + payload_kg
    dv2 = s2.isp_vac_s * G0 * (math.log(m2 / m_fair) + math.log((m_fair - veh.fairing_kg) / m_end))
    return dv1 + dv2


def summary(traj: Trajectory) -> dict:
    h = history(traj)
    ev = traj.events
    i_q = int(np.argmax(h["q_pa"]))
    i_meco = ev["meco_index"]
    i_fair = ev["fairing_index"]
    bo = burnout(traj)
    meco = ev["meco_state"]
    iip = impact_point(meco[0], meco[1], meco[2], meco[3], ev["meco"], traj.mission.omega)
    return {
        "payload_kg": traj.payload_kg,
        "liftoff_mass_kg": float(traj.state[0, 4]),
        "liftoff_thrust_to_weight": traj.veh.stage1.thrust_n(101325.0) / (traj.state[0, 4] * G0),
        "max_q_kpa": h["q_pa"][i_q] / 1e3,
        "max_q_time_s": float(traj.t[i_q]),
        "max_q_alt_km": h["alt_m"][i_q] / 1e3,
        "max_q_mach": h["mach"][i_q],
        "max_accel_g": float(np.max(h["accel_g"])),
        "meco_time_s": ev["meco"],
        "meco_alt_km": h["alt_m"][i_meco] / 1e3,
        "meco_v_rel_ms": h["v_rel"][i_meco],
        "meco_gamma_deg": h["gamma_rel_deg"][i_meco],
        "meco_downrange_km": h["downrange_m"][i_meco] / 1e3,
        "booster_ballistic_impact_km": None if iip is None else iip["downrange_m"] / 1e3,
        "fairing_time_s": ev["fairing"],
        "fairing_alt_km": h["alt_m"][i_fair] / 1e3,
        "fairing_q_pa": h["q_pa"][i_fair],
        "seco_time_s": ev["seco"],
        "seco_alt_km": bo["alt_m"] / 1e3,
        "seco_v_ms": bo["v_ms"],
        "seco_gamma_deg": bo["gamma_deg"],
        "seco_downrange_km": h["downrange_m"][-1] / 1e3,
        "kick_deg": traj.steer.kick_deg,
        "lts_a": traj.steer.a,
        "lts_b_per_s": traj.steer.b,
    }


# -------------------------------------------------- instantaneous impact point ---

def impact_point(x: float, y: float, vx: float, vy: float, t: float, omega: float):
    """Vacuum (Keplerian) impact point if thrust ended now.

    Returns the time of flight and the Earth-fixed downrange distance from the pad, or None
    once the state is in orbit (perigee above the surface). Atmospheric drag on the falling
    body is ignored, which is the usual first-cut definition of the IIP.
    """
    r = math.hypot(x, y)
    h = x * vy - y * vx
    v2 = vx * vx + vy * vy
    energy = 0.5 * v2 - MU / r
    if energy >= 0 or h <= 0:
        return None
    a = -MU / (2 * energy)
    p = h * h / MU
    e = math.sqrt(max(0.0, 1.0 - p / a))
    if e < 1e-12 or a * (1 - e) >= R_E:
        return None
    rv = x * vx + y * vy
    nu0 = math.atan2(h * rv / (MU * r), p / r - 1.0)      # from e cos(nu) and e sin(nu)
    nu_imp = 2 * math.pi - math.acos(max(-1.0, min(1.0, (p / R_E - 1.0) / e)))  # descending crossing
    if nu0 < 0:
        nu0 += 2 * math.pi
    if nu0 > nu_imp:
        nu_imp += 2 * math.pi

    def mean_anomaly(nu):
        k = math.floor((nu + math.pi) / (2 * math.pi))
        nw = nu - 2 * math.pi * k
        ecc_anom = 2 * math.atan(math.sqrt((1 - e) / (1 + e)) * math.tan(nw / 2))
        return ecc_anom - e * math.sin(ecc_anom) + 2 * math.pi * k

    tof = (mean_anomaly(nu_imp) - mean_anomaly(nu0)) / math.sqrt(MU / a ** 3)
    theta_imp = math.atan2(y, x) + (nu_imp - nu0)
    return {"tof_s": tof, "theta_imp": theta_imp, "downrange_m": R_E * (theta_imp - omega * (t + tof))}


def iip_trace(traj: Trajectory, every: int = 2):
    """IIP downrange along the powered flight (NaN once the vehicle is in orbit)."""
    ts, ds = [], []
    om = traj.mission.omega
    for i in range(0, len(traj.t), every):
        if traj.t[i] < 1.0:
            continue
        x, y, vx, vy, _ = traj.state[i]
        res = impact_point(x, y, vx, vy, traj.t[i], om)
        ts.append(traj.t[i])
        ds.append(math.nan if res is None else res["downrange_m"])
    return np.array(ts), np.array(ds)


# ------------------------------------------------------------ optimization ---

@dataclass
class Solution:
    steer: Steering
    payload_kg: float
    traj: Trajectory
    success: bool
    message: str
    nit: int


DEFAULT_GUESS = (2.0, 0.45, -0.16, 2.0)  # kick deg, a, 100*b, payload in units of 10 t


def _unpack(z):
    return Steering(kick_deg=float(z[0]), a=float(z[1]), b=float(z[2]) / 100.0), float(z[3]) * 1e4


def solution_vector(sol: Solution) -> np.ndarray:
    return np.array([sol.steer.kick_deg, sol.steer.a, sol.steer.b * 100.0, sol.payload_kg / 1e4])


def optimize_ascent(veh: Vehicle = Vehicle(), mission: Mission = Mission(), guess=None,
                    dt: float = 0.5, maxiter: int = 200) -> Solution:
    """Maximize payload to the target circular orbit with SLSQP (equality-constrained burnout)."""
    z0 = np.array(DEFAULT_GUESS if guess is None else guess, dtype=float)
    cache = {}

    def run(z):
        key = tuple(z.tolist())
        if key not in cache:
            steer, pl = _unpack(z)
            cache[key] = burnout(simulate(steer, pl, veh, mission, dt))
        return cache[key]

    def cons(z):
        bo = run(z)
        return np.array([(bo["alt_m"] - mission.altitude_m) / 1e3,
                         (bo["v_ms"] - mission.v_circ) / 10.0,
                         bo["gamma_deg"]])

    res = minimize(lambda z: -z[3], z0, method="SLSQP",
                   jac=lambda z: np.array([0.0, 0.0, 0.0, -1.0]),
                   constraints=[{"type": "eq", "fun": cons}],
                   bounds=[(0.2, 15.0), (-2.0, 4.0), (-3.0, 2.0), (0.05, 6.0)],
                   options={"maxiter": maxiter, "ftol": 1e-9, "eps": 1e-6})
    steer, pl = _unpack(res.x)
    traj = simulate(steer, pl, veh, mission, dt)
    viol = float(np.max(np.abs(cons(res.x))))
    ok = bool(res.success and viol < 1e-3)
    return Solution(steer, pl, traj, ok, f"{res.message} (max scaled violation {viol:.1e})", int(res.nit))
