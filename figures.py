"""Figures 1-3 of the paper. Usage: python figures.py OUTPUT_DIR"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from models import *

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "axes.linewidth": .6,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.spines.top": False, "axes.spines.right": False, "mathtext.fontset": "dejavusans",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": .5, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 6.8})
B, O, INK, SEC = "#257de0", "#f47230", "#191919", "#666666"
W = 2.95   # column width, inches (7.5 cm)

# ---- Figure 1: structure of the three modules
fig, ax = plt.subplots(figsize=(W, 2.05)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(-1.5, 82.5)
rows = [("Module A: competence dynamics", "Input: $\\tau$, $\\eta$, $k_\\infty$, $k_{req}$ (assumed)", "Output: $T_{max}$, mean competence, $\\varphi$"),
        ("Module B: qualification structure", "Input: pass rates (company data), $\\theta_E$, $\\theta_U$", "Output: $k_e$, $a$, $b$, stationary structure"),
        ("Module C: technical availability", "Input: $N$ (company data), $\\alpha_t$, $h$, $\\delta$ (assumed)", "Output: $\\Delta Q/Q$, $\\Delta N$")]
for i, (t, a, b) in enumerate(rows):
    y = 60 - i * 30
    ax.add_patch(FancyBboxPatch((1, y), 98, 21, boxstyle="round,pad=0,rounding_size=2", fc="#eef5fd", ec=B, lw=.8))
    ax.text(50, y + 16.6, t, ha="center", va="center", fontsize=7.6, weight="bold", color=INK)
    ax.text(50, y + 10.4, a, ha="center", va="center", fontsize=7, color=INK)
    ax.text(50, y + 4.3, b, ha="center", va="center", fontsize=7, color=INK)
for y, t in ((55.5, "competence is not used to set the pass rate"), (25.5, "$\\delta$ is not derived from $T$ or $k$")):
    ax.text(50, y, "no estimated link: " + t, ha="center", va="center", fontsize=6.6, style="italic", color=SEC)
fig.subplots_adjust(0, 0, 1, 1); fig.savefig(f"{out}/fig1.png", dpi=400); plt.close(fig)

# ---- Figure 2: training interval
fig, a2 = plt.subplots(figsize=(W, 1.85))
T = np.linspace(.05, 5, 800)
taum = 11 / 12 / np.log(2)
for tau, ki, c, ls, l in ((3, .4, B, "-", "$\\tau$ = 3 years, $k_\\infty$ = 0.4"), (taum, .4, O, "--", "$\\tau$ = 1.32 years, $k_\\infty$ = 0.4"),
                          (1, .2, "#6a4ce2", "-.", "$\\tau$ = 1 year, $k_\\infty$ = 0.2")):
    a2.plot(T, [steady(t, tau, .6, ki)[3] for t in T], color=c, ls=ls, lw=1.4, label=l)
a2.axvline(1, color=SEC, lw=.8, ls=":"); a2.text(1.06, 54, "annual\ncycle", fontsize=6.6, color=SEC, va="bottom")
a2.set(xlabel="Training interval $T$, years", ylabel="Time at required level $\\varphi$, %", xlim=(0, 5), ylim=(0, 105)); a2.legend(loc="upper right")
fig.tight_layout(pad=.3); fig.savefig(f"{out}/fig2.png", dpi=400); plt.close(fig)

# ---- Figure 3: qualification structure
fig, (a1, a2) = plt.subplots(2, 1, figsize=(W, 3.15))
mus = np.linspace(.6, .9, 61)
def mix_level(mu, sd):
    if sd == 0:
        return mean_level(stationary(*ab(mu)))
    q = (np.arange(4000) + .5) / 4000
    ks = np.clip(beta.ppf(q, *beta_par(mu, sd)), 1e-6, 1 - 1e-6)
    x, y = ab(ks); w = np.outer(np.log(x) - np.log(y), np.arange(K)); w = np.exp(w - w.max(1, keepdims=True))
    return mean_level((w / w.sum(1, keepdims=True)).mean(0))
for sd, c, ls in ((0, B, "-"), (.05, O, "--"), (.10, "#6a4ce2", "-.")):
    a1.plot(mus, [mix_level(m, sd) for m in mus], color=c, ls=ls, lw=1.4, label=f"$\\sigma$ = {sd:.2f}" if sd else "$\\sigma$ = 0")
a1.axvline(neutral(), color=SEC, lw=.8, ls=":"); a1.text(neutral() + .004, 1.05, "$k^*$ = 0.753", fontsize=6.6, color=SEC)
a1.set(xlabel="Mean mastery level\n(a)", ylabel="Mean stationary level", ylim=(.9, 5.1), xlim=(.6, .9)); a1.legend(loc="upper left")
t = np.arange(0, 11)
for k, c, m in ((.76, "#84b9f3", "o"), (.80, "#519ced", "s"), (.85, "#2370cd", "^"), (.90, "#0f4a96", "D")):
    P = P_matrix(*ab(k)); p0 = np.eye(K)[0]
    y = [mean_level(p0 @ np.linalg.matrix_power(P, int(i))) for i in t]
    a2.plot(t, y, color=c, marker=m, ms=3, lw=1.3); a2.text(10.2, y[-1], f"$k$ = {k:.2f}", fontsize=6.8, va="center", color=INK, clip_on=False)
a2.set(xlabel="Years after introduction of the examination\n(b)", ylabel="Mean qualification level", xlim=(0, 10), ylim=(.9, 5.1))
fig.tight_layout(pad=.3, h_pad=.8); fig.subplots_adjust(right=.86); fig.savefig(f"{out}/fig3.png", dpi=400); plt.close(fig)
