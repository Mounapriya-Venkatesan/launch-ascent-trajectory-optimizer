import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from ascent import Mission, Vehicle, atmosphere, impact_point, loss_budget, optimize_ascent, burnout
from ascent.model import MU, R_E, _rk4, Steering

GUESS = (1.1, 0.4, -0.15, 2.0)


@pytest.fixture(scope="module")
def baseline():
    return optimize_ascent(guess=GUESS)


# --- atmosphere --------------------------------------------------------------

@pytest.mark.parametrize("z_km, t_k, p_pa", [
    (0.0, 288.15, 101325.0),
    (10.0, 223.252, 26499.9),
    (20.0, 216.65, 5529.3),
    (50.0, 270.65, 79.779),
])
def test_atmosphere_matches_standard_table(z_km, t_k, p_pa):
    t, p, rho, _ = atmosphere(z_km * 1e3)
    assert t == pytest.approx(t_k, rel=1e-3)
    assert p == pytest.approx(p_pa, rel=2e-3)


def test_sea_level_density():
    assert atmosphere(0.0)[2] == pytest.approx(1.225, rel=1e-3)


def test_atmosphere_continuous_at_86_km():
    below = atmosphere(85_999.0)[2]
    above = atmosphere(86_001.0)[2]
    assert above == pytest.approx(below, rel=5e-3)


# --- optimizer and budget ----------------------------------------------------

def test_optimizer_hits_target_orbit(baseline):
    bo = burnout(baseline.traj)
    m = Mission()
    assert baseline.success
    assert abs(bo["alt_m"] - m.altitude_m) < 10.0
    assert abs(bo["v_ms"] - m.v_circ) < 0.05
    assert abs(bo["gamma_deg"]) < 1e-3


def test_delta_v_budget_closes(baseline):
    b = loss_budget(baseline.traj)
    assert abs(b["closure_error_ms"]) < 0.5


def test_integrated_ideal_dv_equals_rocket_equation(baseline):
    b = loss_budget(baseline.traj)
    assert b["ideal_ms"] == pytest.approx(b["ideal_rocket_equation_ms"], abs=0.5)


def test_rotation_credit_matches_pad_rate(baseline):
    b = loss_budget(baseline.traj)
    r_f = R_E + Mission().altitude_m
    assert b["rotation_credit_ms"] == pytest.approx(Mission().omega * r_f, abs=0.5)


def test_step_size_converged(baseline):
    fine = optimize_ascent(guess=GUESS, dt=0.25)
    assert fine.payload_kg == pytest.approx(baseline.payload_kg, rel=1e-3)


def test_booster_reserve_costs_payload(baseline):
    veh = Vehicle().with_stage(1, reserve_frac=0.05)
    reserved = optimize_ascent(veh, guess=GUESS)
    assert reserved.success
    assert reserved.payload_kg < baseline.payload_kg


# --- dynamics and impact point -------------------------------------------------

def test_vacuum_coast_conserves_energy_and_momentum():
    r0 = R_E + 400e3
    v0 = math.sqrt(MU / r0) * 1.02
    s0 = [r0, 0.0, 0.0, v0, 1e12]  # huge mass makes the residual drag at 400 km negligible
    ts, ss, ph = [0.0], [s0], ["coast"]
    s1 = _rk4("coast", 0.0, 1500.0, s0, 0.5, Vehicle(), Steering(1, 0, 0), 0.0, 0.0, ts, ss, ph)

    def invariants(s):
        r = math.hypot(s[0], s[1])
        return 0.5 * (s[2] ** 2 + s[3] ** 2) - MU / r, s[0] * s[3] - s[1] * s[2]

    e0, h0 = invariants(s0)
    e1, h1 = invariants(s1)
    assert abs((e1 - e0) / e0) < 1e-9
    assert abs((h1 - h0) / h0) < 1e-9


def test_impact_point_matches_numerical_propagation():
    alt, v, gam = 80e3, 3000.0, math.radians(20.0)
    r = R_E + alt
    x, y, vx, vy = r, 0.0, v * math.sin(gam), v * math.cos(gam)
    iip = impact_point(x, y, vx, vy, 0.0, 0.0)

    def f(t, s):
        rr = math.hypot(s[0], s[1])
        return [s[2], s[3], -MU * s[0] / rr ** 3, -MU * s[1] / rr ** 3]

    def hit(t, s):
        return math.hypot(s[0], s[1]) - R_E
    hit.terminal, hit.direction = True, -1

    sol = solve_ivp(f, (0, 5000), [x, y, vx, vy], events=hit, rtol=1e-11, atol=1e-6)
    xe, ye = sol.y_events[0][0][:2]
    downrange_num = R_E * math.atan2(ye, xe)
    assert iip["downrange_m"] == pytest.approx(downrange_num, abs=20.0)
    assert iip["tof_s"] == pytest.approx(sol.t_events[0][0], abs=0.01)


def test_impact_point_is_none_in_orbit():
    r = R_E + 200e3
    assert impact_point(r, 0.0, 0.0, math.sqrt(MU / r), 0.0, 0.0) is None
