"""Ve bieu do telemetry tu mo phong that -> results/*.png cho README."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dexfab.model import build_model, PRESS_FINGERS
from dexfab.control import ForceController

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
COL = {"if": "#c98a7d", "mf": "#5ac882", "rf": "#7aa6e0"}


def tracking_figure():
    m, meta = build_model("foam_seal")
    c = ForceController(m, meta); c.reset()
    sched = [(3.0, 240), (6.5, 240), (4.0, 240), (7.0, 240)]
    setp = []
    for tgt, n in sched:
        c.regulate(tgt, steps=n)
        setp += [tgt] * 0
    t = np.array([s["t"] for s in c.telemetry])
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=130)
    # setpoint step
    sp = []
    idx = 0
    for tgt, n in sched:
        sp += [tgt] * n
    sp = np.array(sp[:len(t)])
    ax.plot(t, sp, "--", color="#e8b75c", lw=2, label="setpoint")
    for f in PRESS_FINGERS:
        ax.plot(t, [s["force"][f] for s in c.telemetry], color=COL[f], lw=1.6, label=f"finger {f}")
    ax.set_xlabel("time (s)"); ax.set_ylabel("contact force (N)")
    ax.set_title("DexFab — closed-loop tactile force tracking (foam seal)")
    ax.legend(loc="upper left", ncol=4, fontsize=8, frameon=False)
    ax.grid(alpha=0.25); fig.tight_layout()
    p = os.path.join(RES, "tracking_plot.png"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


def fragile_figure():
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    for wpk, crush in [("glass_lens", 6.0), ("pcb_module", 12.0)]:
        m, meta = build_model(wpk)
        c = ForceController(m, meta); c.reset()
        c.regulate(round(0.6 * crush, 1), steps=700)
        t = np.array([s["t"] for s in c.telemetry])
        mean_f = [np.mean(list(s["force"].values())) for s in c.telemetry]
        ax.plot(t, mean_f, lw=1.8, label=f"{wpk} (grip)")
        ax.axhline(crush, ls=":", lw=1.6, color="#eb785a")
        ax.text(t[-1], crush + 0.15, f"{wpk} crush {crush:.0f}N", ha="right", fontsize=8, color="#eb785a")
    ax.set_xlabel("time (s)"); ax.set_ylabel("grip force (N)")
    ax.set_title("Fragile-part handling — grip stays below crush limit")
    ax.legend(loc="center right", fontsize=8, frameon=False)
    ax.grid(alpha=0.25); fig.tight_layout()
    p = os.path.join(RES, "fragile_plot.png"); fig.savefig(p); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    os.makedirs(RES, exist_ok=True)
    tracking_figure()
    fragile_figure()
