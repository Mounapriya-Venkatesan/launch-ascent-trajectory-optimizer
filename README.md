# Launch-Vehicle Ascent Trajectory Optimizer

A 3-DOF ascent simulation of a two-stage launch vehicle. It optimizes the steering to
maximize payload to orbit, closes a ΔV loss budget, traces the instantaneous impact point
(IIP) for flight safety, and runs the vehicle and mission trades a performance team uses.

The vehicle is **notional**: a medium-lift, two-stage methalox design with illustrative
numbers. It is not any company's vehicle.

![Optimized ascent and ΔV budget](figures/onepager_figures.png)

## Question

How much payload can a two-stage vehicle put into a 200 km circular orbit at 28.5°
(due east from Cape Canaveral's latitude)? Where does the ΔV go? And how do reserving
booster propellant for recovery, target altitude, mass, Isp, and drag move that number?

## Baseline result

| Quantity | Value |
|---|---|
| Payload to 200 km × 28.5° | **24.2 t** |
| Liftoff mass, thrust-to-weight | 572 t, 1.25 |
| Pitch-over kick (after 10 s vertical rise) | 1.03° |
| Max dynamic pressure | 29.1 kPa at 74 s (11.0 km, Mach 1.35) |
| Stage separation (MECO) | 174 s, 74.9 km, 2,695 m/s Earth-relative, 20.5° flight-path angle |
| Fairing separation | 208 s, 104 km, 1.1 Pa dynamic pressure |
| Orbit insertion (SECO) | 517 s, 200.0 km, 7,784 m/s, 0.000° flight-path angle, 1,546 km downrange |
| Peak sensed acceleration | 4.6 g at MECO (no throttling modeled) |

### ΔV budget (closes to 0.02 m/s)

| Term | m/s |
|---|---:|
| Ideal ΔV, Σ Isp·g₀·ln(m₀/m_f) | 9,168 |
| Gravity loss (1,257 in stage 1, 13 in the coast, 345 in stage 2) | −1,615 |
| Nozzle back-pressure loss | −93 |
| Steering loss | −57 |
| Drag loss | −40 |
| **Earth-relative speed at insertion** | **7,363** |
| Earth rotation credit, ω·cos(28.5°)·r | +422 |
| **Orbital speed at 200 km** | **7,784** |

The budget is written for the speed relative to the rotating Earth, where it is an exact
identity:

d|v_rel|/dt = T_vac/m − T_vac/m·(1 − cos α) − p·A_e·cos α/m − D/m − (g − ω²r)·sin γ_rel

Here α is the angle between thrust and v_rel. The Coriolis term is perpendicular to v_rel,
so it drops out. The integrated terms close against the simulated final speed to
0.017 m/s, and the integrated ideal ΔV matches the rocket equation to 0.02 m/s.

## Trades

**Booster recovery reserve.** Every kilogram of stage-1 propellant held back for the
return burns is dead mass on the way up.

| Stage-1 propellant reserved | Payload | Change | Booster ΔV available* | MECO speed |
|---|---:|---:|---:|---:|
| 0% | 24.2 t | — | 0 m/s | 2,695 m/s |
| 5% (20 t) | 20.5 t | −15.6% | 1,251 m/s | 2,388 m/s |
| 10% (40 t) | 17.4 t | −28.4% | 2,164 m/s | 2,103 m/s |
| 15% (60 t) | 14.8 t | −39.1% | 2,883 m/s | 1,840 m/s |

\*Upper bound from the rocket equation at vacuum Isp. The return profile sets how much is
needed. A boostback to the launch site has to cancel and reverse the horizontal velocity.
A downrange landing only needs entry and landing burns. Either way, the reserve sets the
operating point on this curve.

![Booster recovery trade](figures/booster_recovery_trade.png)

**Target altitude (direct insertion).** 200 km: 24.2 t, 300 km: 22.2 t, 400 km: 19.8 t,
500 km: 17.0 t, 600 km: 14.2 t, 800 km: 8.5 t. Gravity loss grows from 1,615 m/s to
3,353 m/s because the upper stage has to loft the whole way. A real mission to a high orbit
would insert into a low parking orbit and use a second burn (Hohmann transfer). This
direct-insertion curve is therefore a lower bound and a case for a restartable upper stage.

**Trade factors** (central differences, re-optimizing the steering every time):

| Parameter | Payload sensitivity |
|---|---:|
| Stage-2 dry mass | −1.00 kg per kg (an exact check: upper-stage mass trades 1:1 with payload) |
| Stage-1 dry mass | −0.18 kg per kg |
| Stage-2 vacuum Isp | +131 kg per s |
| Stage-1 Isp (vacuum and sea level, at fixed mass flow, so thrust rises too) | +168 kg per s |
| Drag coefficient | −59 kg per +10% |

## Flight safety: instantaneous impact point

The IIP is where the vehicle would land if thrust stopped now, propagated as a vacuum
Kepler arc on a rotating Earth. If stage 1 is not recovered, it falls about 840 km
downrange (ignoring drag on the falling stage). The IIP runs downrange continuously through
stage-2 flight. At 515 s, 2 s before insertion, the perigee clears the surface and the
vehicle no longer has an impact point.

![IIP trace](figures/iip_trace.png)

## Method

- **Dynamics:** planar 3-DOF point mass in inertial coordinates, with inverse-square
  gravity on a spherical Earth. Earth rotation comes in as the pad's eastward speed and
  the co-rotating atmosphere, using the in-plane rate ω·cos(latitude) of a due-east launch.
- **Atmosphere:** U.S. Standard Atmosphere 1976. The seven layers below 86 km use the
  standard's formulas; above that, the tabulated density is interpolated.
- **Aerodynamics:** an axial drag coefficient that depends on Mach number (transonic
  peak 0.52), 5.4 m diameter, zero lift.
- **Propulsion:** constant mass flow. Thrust = vacuum thrust − ambient pressure × nozzle
  exit area, with the exit area set by the sea-level and vacuum Isp.
- **Guidance:**
  - Stage 1: a 10 s vertical rise, then a 10 s pitch-over ramp, then a zero-angle-of-attack
    gravity turn.
  - Stage 2: linear tangent steering, tan θ = a + b·τ.
- **Optimization:** SciPy SLSQP over the kick angle, a, b and payload mass. It maximizes
  payload with equality constraints on burnout altitude, speed and flight-path angle, and
  converges in 6 iterations (under 1 s).
- **Integration:** fixed-step RK4 at 0.5 s. Halving the step changes payload by 6×10⁻⁸.

## Verification (`pytest`, 15 tests)

- The atmosphere matches the 1976 standard's tabulated temperature and pressure at 0, 10,
  20 and 50 km, and is continuous at 86 km.
- The optimizer lands within 10 m, 0.05 m/s and 0.001° of the target orbit.
- The ΔV budget closes to under 0.5 m/s, and the integrated ideal ΔV equals the rocket
  equation.
- The rotation credit equals ω·cos(φ)·r.
- Payload is converged in step size, and holding back booster reserve reduces payload.
- A vacuum coast conserves energy and angular momentum to 10⁻⁹.
- The analytic IIP matches a numerically propagated vacuum arc to 20 m and 0.01 s.

## Limitations and next steps

Planar flight only: no out-of-plane steering or dogleg, and no J2. There's no throttling,
so peak acceleration reaches 4.6 g. The upper stage burns to depletion, with no residuals
or flight performance reserve. The drag table is generic. The IIP ignores drag on falling
debris and doesn't model debris dispersions.

Next steps:
- throttle-down to hold a g-limit and a max-Q limit;
- a parking orbit with a coast and second burn;
- a fully simulated booster return (boostback, entry, landing) to price recovery modes;
- 3-DOF with azimuth, to reach inclinations other than the launch latitude;
- Monte Carlo dispersions on thrust, Isp, mass and winds.

## Run it

```bash
pip install -r requirements.txt
python run_analysis.py      # baseline, trades, figures/ and results/ (about 30 s)
pytest -q                   # 15 tests
```

Code: `ascent/model.py` (vehicle, dynamics, guidance, optimizer, budget, IIP) and
`ascent/atmosphere.py`.
