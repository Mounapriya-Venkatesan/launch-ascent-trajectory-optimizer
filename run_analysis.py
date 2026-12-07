"""Optimize the baseline ascent, run the trades, and write figures and results.

Usage:  python run_analysis.py
Outputs go to figures/ (PNG + PDF) and results/ (JSON + CSV). Runs in under a minute.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ascent import (Mission, Vehicle, history, iip_trace, loss_budget, optimize_ascent,
                    solution_vector, summary)
from ascent.atmosphere import G0

ROOT = Path(__file__).parent
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

GUESS = (1.1, 0.4, -0.15, 2.0)

# Chart styling: one series hue, recessive grid and axes, text in neutral inks.
SERIES = "#257de0"
SERIES_LIGHT = "#84b9f3"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEG = "#c4552f"      # losses in the waterfall (paired with labels, never color alone)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2,
    "axes.titlecolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.labelcolor": INK2,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


def marker(ax, x, y, text, dx=6, dy=6, ha="left"):
    ax.plot([x], [y], "o", ms=5.5, color=SERIES, markeredgecolor="white", markeredgewidth=1.4, zorder=5)
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                color=INK, ha=ha, va="center")


# ------------------------------------------------------------------- runs ---

def run_baseline():
    sol = optimize_ascent(guess=GUESS)
    assert sol.success, sol.message
    return sol


def run_altitude_trade(base):
    rows, guess = [], solution_vector(base)
    for alt_km in (200, 300, 400, 500, 600, 800):
        sol = optimize_ascent(mission=Mission(altitude_m=alt_km * 1e3), guess=guess)
        assert sol.success, (alt_km, sol.message)
        guess = solution_vector(sol)
        rows.append({"altitude_km": alt_km, "payload_kg": sol.payload_kg,
                     "gravity_loss_ms": loss_budget(sol.traj)["gravity_ms"]})
    return rows


def run_recovery_trade(base):
    rows, guess = [], solution_vector(base)
    s1 = Vehicle().stage1
    for f in (0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15):
        veh = Vehicle().with_stage(1, reserve_frac=f)
        sol = optimize_ascent(veh, guess=guess)
        assert sol.success, (f, sol.message)
        guess = solution_vector(sol)
        s = summary(sol.traj)
        booster_dv = s1.isp_vac_s * G0 * math.log((s1.dry_kg + f * s1.prop_kg) / s1.dry_kg)
        rows.append({"reserve_pct": 100 * f, "reserve_kg": f * s1.prop_kg, "payload_kg": sol.payload_kg,
                     "booster_dv_available_ms": booster_dv, "meco_v_rel_ms": s["meco_v_rel_ms"],
                     "meco_alt_km": s["meco_alt_km"], "meco_downrange_km": s["meco_downrange_km"],
                     "booster_ballistic_impact_km": s["booster_ballistic_impact_km"]})
    return rows


def run_trade_factors(base):
    """Central-difference payload partials: the 'trade factors' a performance team publishes."""
    v = Vehicle()
    cases = [
        ("Stage-2 dry mass", "kg payload per kg", 200.0,
         lambda d: v.with_stage(2, dry_kg=v.stage2.dry_kg + d)),
        ("Stage-1 dry mass", "kg payload per kg", 1000.0,
         lambda d: v.with_stage(1, dry_kg=v.stage1.dry_kg + d)),
        ("Stage-2 vacuum Isp", "kg payload per s", 2.0,
         lambda d: v.with_stage(2, isp_vac_s=v.stage2.isp_vac_s + d)),
        ("Stage-1 Isp (vacuum and sea level)", "kg payload per s", 2.0,
         lambda d: v.with_stage(1, isp_vac_s=v.stage1.isp_vac_s + d)),
        ("Drag coefficient", "kg payload per +10% Cd", 0.1,
         lambda d: v.with_(cd_scale=1.0 + d)),
    ]
    guess = solution_vector(base)
    rows = []
    for name, unit, step, make in cases:
        up = optimize_ascent(make(+step), guess=guess)
        dn = optimize_ascent(make(-step), guess=guess)
        assert up.success and dn.success, name
        slope = (up.payload_kg - dn.payload_kg) / (2 * step)
        value = slope * 0.1 if unit.endswith("Cd") else slope
        rows.append({"parameter": name, "trade_factor": value, "unit": unit})
    return rows


# ----------------------------------------------------------------- figures ---

def fig_profile(sol, ax=None, name="ascent_profile"):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.0, 3.3))
    h = history(sol.traj)
    s = summary(sol.traj)
    dr, alt = h["downrange_m"] / 1e3, h["alt_m"] / 1e3
    ax.plot(dr, alt, color=SERIES, lw=2)
    iq = int(np.argmax(h["q_pa"]))
    ev = sol.traj.events
    marker(ax, dr[iq], alt[iq], f"Max-Q {s['max_q_kpa']:.0f} kPa", dx=8, dy=-2)
    im = ev["meco_index"]
    marker(ax, dr[im], alt[im], f"Stage sep. (MECO {ev['meco']:.0f} s)", dx=8, dy=-6)
    fi = ev["fairing_index"]
    marker(ax, dr[fi], alt[fi], f"Fairing sep. {alt[fi]:.0f} km", dx=8, dy=-6)
    marker(ax, dr[-1], alt[-1], f"Orbit insertion\n{ev['seco']:.0f} s", dx=-8, dy=-14, ha="right")
    ax.set_xlim(0, None)
    ax.set_ylim(0, 230)
    ax.set_xlabel("Downrange distance over the ground (km)")
    ax.set_ylabel("Altitude (km)")
    ax.set_title(f"Optimized ascent to a 200 km orbit: {sol.payload_kg/1e3:.1f} t payload")
    if own:
        save(fig, name)


def fig_timeline(sol, name="flight_timeline"):
    h = history(sol.traj)
    t = sol.traj.t
    ev = sol.traj.events
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    panels = [
        (axs[0, 0], h["v_rel"] / 1e3, "Earth-relative speed (km/s)", "Speed"),
        (axs[0, 1], h["q_pa"] / 1e3, "Dynamic pressure (kPa)", "Dynamic pressure"),
        (axs[1, 0], h["accel_g"], "Sensed acceleration (g)", "Acceleration"),
    ]
    for ax, y, ylabel, title in panels:
        ax.plot(t, y, color=SERIES, lw=1.8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, None)
    ax = axs[1, 1]
    ax.plot(t, h["pitch_deg"], color=SERIES, lw=1.8, label="Thrust pitch")
    ax.plot(t, h["gamma_rel_deg"], color=SERIES_LIGHT, lw=1.8, ls=(0, (4, 2)), label="Flight-path angle")
    ax.set_ylabel("Angle above horizon (deg)")
    ax.set_title("Steering")
    ax.annotate("Thrust pitch", (400, h["pitch_deg"][np.searchsorted(t, 400)]), xytext=(4, 8),
                textcoords="offset points", fontsize=7.5, color=INK2)
    ax.annotate("Flight-path angle", (120, h["gamma_rel_deg"][np.searchsorted(t, 120)]), xytext=(6, 6),
                textcoords="offset points", fontsize=7.5, color=INK2)
    ax.legend(loc="upper right", fontsize=7.5)
    for ax in axs.flat:
        for tv, lab in ((ev["meco"], "MECO"), (ev["seco"], "SECO")):
            ax.axvline(tv, color=AXIS, lw=0.8, zorder=0)
        ax.set_xlim(0, ev["seco"] + 5)
    for ax in axs[1]:
        ax.set_xlabel("Time from liftoff (s)")
    axs[0, 0].annotate("MECO", (ev["meco"], 0.2), xytext=(3, 0), textcoords="offset points",
                       fontsize=7, color=INK2)
    fig.tight_layout()
    save(fig, name)


def fig_budget(sol, ax=None, name="delta_v_budget"):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
    b = loss_budget(sol.traj)
    steps = [
        ("Ideal ΔV (rocket equation)", b["ideal_ms"], "total"),
        ("Gravity loss", -b["gravity_ms"], "delta"),
        ("Back-pressure loss", -b["backpressure_ms"], "delta"),
        ("Steering loss", -b["steering_ms"], "delta"),
        ("Drag loss", -b["drag_ms"], "delta"),
        ("Earth-relative speed", b["v_rel_final_ms"], "total"),
        ("Earth rotation credit", b["rotation_credit_ms"], "delta"),
        ("Orbital speed, 200 km", b["v_inertial_final_ms"], "total"),
    ]
    y = np.arange(len(steps))[::-1]
    level = 0.0
    for yi, (lab, val, kind) in zip(y, steps):
        if kind == "total":
            left, width, color = 0.0, val, SERIES
            level = val
            text = f"{val:,.0f} m/s"
        else:
            left = level + min(val, 0.0)
            width = abs(val)
            color = NEG if val < 0 else SERIES_LIGHT
            level += val
            text = f"{val:+,.0f}"
        ax.barh(yi, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=1)
        ax.annotate(text, (left + width, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0] for s in steps], fontsize=8)
    ax.set_xlim(0, 10600)
    ax.set_xlabel("m/s")
    ax.grid(axis="y", visible=False)
    ax.set_title("Where the ΔV goes")
    if own:
        save(fig, name)


def fig_iip(sol, name="iip_trace"):
    t, d = iip_trace(sol.traj, every=1)
    s = summary(sol.traj)
    ev = sol.traj.events
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ok = np.isfinite(d) & (d > 1e3)
    ax.plot(t[ok], d[ok] / 1e3, color=SERIES, lw=1.8)
    ax.set_yscale("log")
    i_m = int(np.argmin(np.abs(t - ev["meco"])))
    marker(ax, t[i_m], d[i_m] / 1e3, f"Booster ballistic impact\n{s['booster_ballistic_impact_km']:,.0f} km downrange",
           dx=-8, dy=14, ha="right")
    last = np.where(ok)[0][-1]
    marker(ax, t[last], d[last] / 1e3, f"Perigee clears the surface:\nno impact point after {t[last]:.0f} s", dx=-10, dy=2, ha="right")
    ax.axvline(ev["meco"], color=AXIS, lw=0.8, zorder=0)
    ax.set_xlim(0, ev["seco"] + 5)
    ax.set_xlabel("Time from liftoff (s)")
    ax.set_ylabel("IIP downrange (km, log scale)")
    ax.set_title("Instantaneous impact point if thrust stopped (vacuum)")
    save(fig, name)


def fig_altitude_trade(rows, name="payload_vs_altitude"):
    fig, ax = plt.subplots(figsize=(5.4, 3.0))
    x = [r["altitude_km"] for r in rows]
    y = [r["payload_kg"] / 1e3 for r in rows]
    ax.plot(x, y, color=SERIES, lw=1.8, marker="o", ms=5.5, markeredgecolor="white", markeredgewidth=1.4)
    for xi, yi in zip(x, y):
        ax.annotate(f"{yi:.1f} t", (xi, yi), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=7.5, color=INK2)
    ax.set_ylim(0, max(y) * 1.2)
    ax.set_xlabel("Circular orbit altitude (km), direct insertion, 28.5°")
    ax.set_ylabel("Payload (t)")
    ax.set_title("Payload vs. target orbit altitude")
    save(fig, name)


def fig_recovery(rows, name="booster_recovery_trade"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    x = [r["reserve_pct"] for r in rows]
    pl = [r["payload_kg"] / 1e3 for r in rows]
    dv = [r["booster_dv_available_ms"] for r in rows]
    for ax, y, ylab, title, fmt in (
        (a1, pl, "Payload to 200 km (t)", "Payload", "{:.1f} t"),
        (a2, dv, "Booster ΔV available (m/s)", "Booster ΔV for recovery", "{:,.0f}"),
    ):
        ax.plot(x, y, color=SERIES, lw=1.8, marker="o", ms=5.5, markeredgecolor="white", markeredgewidth=1.4)
        for i in (0, 2, 4, 6):
            ax.annotate(fmt.format(y[i]), (x[i], y[i]), xytext=(0, 8), textcoords="offset points",
                        ha="center", fontsize=7.5, color=INK2)
        ax.set_xlabel("Stage-1 propellant held in reserve (%)")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_ylim(0, max(y) * 1.2)
    fig.suptitle("Booster recovery trade: propellant kept for return costs payload",
                 x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, name)


def fig_onepager(sol, name="onepager_figures"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 2.75), gridspec_kw={"width_ratios": [1.05, 1]})
    fig_profile(sol, ax=a1)
    a1.set_title("Optimized ascent profile")
    fig_budget(sol, ax=a2)
    fig.tight_layout(w_pad=1.5)
    save(fig, name)


# -------------------------------------------------------------------- main ---

def main():
    base = run_baseline()
    fine = optimize_ascent(guess=GUESS, dt=0.25)
    s = summary(base.traj)
    b = loss_budget(base.traj)
    alt_rows = run_altitude_trade(base)
    rec_rows = run_recovery_trade(base)
    tf_rows = run_trade_factors(base)

    out = {
        "baseline": {k: (float(v) if v is not None else None) for k, v in s.items()},
        "delta_v_budget_ms": {k: float(v) for k, v in b.items()},
        "optimizer": {"message": base.message, "iterations": base.nit},
        "step_size_check": {"payload_dt_0p5_kg": base.payload_kg, "payload_dt_0p25_kg": fine.payload_kg,
                            "relative_difference": (base.payload_kg - fine.payload_kg) / fine.payload_kg},
    }
    (RES / "baseline_summary.json").write_text(json.dumps(out, indent=2))
    for fname, rows in (("payload_vs_altitude.csv", alt_rows), ("booster_recovery_trade.csv", rec_rows),
                        ("trade_factors.csv", tf_rows)):
        with open(RES / fname, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    fig_profile(base)
    fig_timeline(base)
    fig_budget(base)
    fig_iip(base)
    fig_altitude_trade(alt_rows)
    fig_recovery(rec_rows)
    fig_onepager(base)

    print(f"Payload to 200 km x 28.5 deg: {base.payload_kg:,.0f} kg ({base.message})")
    print(f"Delta-V budget closes to {b['closure_error_ms']:.3f} m/s")
    print(json.dumps(out, indent=2))
    for r in alt_rows:
        print(r)
    for r in rec_rows:
        print(r)
    for r in tf_rows:
        print(r)


if __name__ == "__main__":
    main()
