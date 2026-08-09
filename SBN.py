"""
================================================================================
Applied Bayesian Modeling of a Beer Fermentation System
Static Bayesian Network (SBN) -- Deliberately simple 3-state baseline
================================================================================

MODEL SPECIFICATION (frozen before implementation)
--------------------------------------------------
Variables (each discretised into 3 states, index 0 = Low, 1 = Optimal, 2 = High):
    P : pH                    T : Temperature
    O : Dissolved oxygen      G : Yeast growth (biomass yield)

Structure (common-effect / v-structure):   P -> G  <-  T,  O -> G
    The three controllable environmental variables are the parents of the
    single biological response G.

Parameterisation of the growth CPT P(G | P, T, O):
    Instead of the original stress-COUNT lookup (which was symmetric and could
    not distinguish "too hot" from "too cold"), each environmental variable is
    given an ASYMMETRIC growth factor f in (0, 1], following the multiplicative
    environmental-response model mu = mu_max * f_P * f_T * f_O used in Ch. 2:

        Temperature : Low 0.50 | Opt 1.00 | High 0.15   (heat denatures enzymes
                                                          far more than cold;
                                                          Ratkowsky 1982, Rosso 1995)
        pH          : Low 0.40 | Opt 1.00 | High 0.60   (over-acidification more
                                                          damaging than basic drift)
        Oxygen      : Low 0.45 | Opt 1.00 | High 0.85   (anoxia caps sterol/UFA
                                                          synthesis; excess O2 mild)

    The combined factor F = f_P * f_T * f_O in (0,1] is mapped to a growth
    distribution over [Low, Moderate, High] by:
        w_High = F**2 , w_Low = (1-F)**1.5 , w_Mod = 2*F*(1-F) + 0.1
    then normalised. This is monotone (better environment -> more "High" mass),
    asymmetric in direction, and reproduces the qualitative slices of Ch. 3.1.2.

Marginal priors (automated control keeps the fermentor near optimal most of
the time, but it occasionally drifts):
        P(P) = [0.15, 0.70, 0.15]
        P(T) = [0.10, 0.80, 0.10]
        P(O) = [0.20, 0.60, 0.20]
================================================================================
"""

import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

STATES = ["Low", "Optimal", "High"]
G_STATES = ["Low", "Moderate", "High"]

# ----------------------------------------------------------------------------
# 1. ASYMMETRIC BIOLOGICAL RESPONSE
# ----------------------------------------------------------------------------
f_T = {0: 0.50, 1: 1.00, 2: 0.15}   # temperature growth factor
f_P = {0: 0.40, 1: 1.00, 2: 0.60}   # pH growth factor
f_O = {0: 0.45, 1: 1.00, 2: 0.85}   # oxygen growth factor


def growth_distribution(p, t, o):
    """Map an environmental combination to P(G) over [Low, Moderate, High]."""
    F = f_P[p] * f_T[t] * f_O[o]                       # combined factor in (0,1]
    w = np.array([(1 - F) ** 1.5,                      # Low
                  2 * F * (1 - F) + 0.1,               # Moderate
                  F ** 2])                             # High
    return w / w.sum()


# ----------------------------------------------------------------------------
# 2. BUILD THE 3 x 27 CONDITIONAL PROBABILITY TABLE
#    Column index follows pgmpy ordering: col = p*9 + t*3 + o
# ----------------------------------------------------------------------------
cpt_G = np.zeros((3, 27))
for p in range(3):
    for t in range(3):
        for o in range(3):
            cpt_G[:, p * 9 + t * 3 + o] = growth_distribution(p, t, o)

# ----------------------------------------------------------------------------
# 3. ASSEMBLE THE NETWORK
# ----------------------------------------------------------------------------
sbn = DiscreteBayesianNetwork([("P", "G"), ("T", "G"), ("O", "G")])

cpd_P = TabularCPD("P", 3, [[0.15], [0.70], [0.15]])
cpd_T = TabularCPD("T", 3, [[0.10], [0.80], [0.10]])
cpd_O = TabularCPD("O", 3, [[0.20], [0.60], [0.20]])
cpd_G = TabularCPD("G", 3, cpt_G, evidence=["P", "T", "O"], evidence_card=[3, 3, 3])

sbn.add_cpds(cpd_P, cpd_T, cpd_O, cpd_G)
assert sbn.check_model()
engine = VariableElimination(sbn)
print("SBN built and validated (all distributions sum to 1.0).\n")


def pretty(name, states, vec):
    print(f"  {name}: " + "  ".join(f"{s}={v:.3f}" for s, v in zip(states, vec)))


# ----------------------------------------------------------------------------
# 4. INFERENCE SCENARIOS
# ----------------------------------------------------------------------------
print("--- Scenario A: predictive inference under partial observability ---")
print("Evidence: T=High, O=Low, pH unknown.  Query P(G).")
A = engine.query(["G"], evidence={"T": 2, "O": 0}, show_progress=False).values
pretty("P(G | T=High, O=Low)", G_STATES, A)

print("\n--- Scenario B: diagnostic inference (root-cause) ---")
print("Evidence: G=Low, all sensor logs lost.  Query each environment variable.")
postT = engine.query(["T"], evidence={"G": 0}, show_progress=False).values
postP = engine.query(["P"], evidence={"G": 0}, show_progress=False).values
postO = engine.query(["O"], evidence={"G": 0}, show_progress=False).values
pretty("P(T | G=Low)", STATES, postT)
pretty("P(P | G=Low)", STATES, postP)
pretty("P(O | G=Low)", STATES, postO)

print("\n--- Explaining away (competing causes) ---")
T_base = engine.query(["T"], evidence={"G": 0}, show_progress=False).values
T_Olow = engine.query(["T"], evidence={"G": 0, "O": 0}, show_progress=False).values
T_Ook = engine.query(["T"], evidence={"G": 0, "O": 1}, show_progress=False).values
pretty("P(T | G=Low)            ", STATES, T_base)
pretty("P(T | G=Low, O=Low)     ", STATES, T_Olow)   # rival cause present -> T explained away
pretty("P(T | G=Low, O=Optimal) ", STATES, T_Ook)    # rival cleared -> T suspicion rises

# ============================================================================
# 5. FIGURE
# ============================================================================
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": "#444",
    "axes.linewidth": 0.8, "figure.dpi": 130,
})
COL = {"Low": "#c44e52", "Optimal": "#55a868", "High": "#4c72b0",
       "Moderate": "#dd8452"}
GCOL = [COL["Low"], COL["Moderate"], COL["High"]]

fig = plt.figure(figsize=(12, 8.5))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28,
                      left=0.07, right=0.97, top=0.90, bottom=0.08)

# --- Panel (a): network structure -------------------------------------------
ax = fig.add_subplot(gs[0, 0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.axis("off"); ax.set_title("(a)  Network structure (common-effect)", loc="left", fontweight="bold")
pos = {"P": (1.5, 8), "T": (5, 8), "O": (8.5, 8), "G": (5, 2.5)}
pcol = {"P": "#8172b3", "T": "#c44e52", "O": "#4c72b0", "G": "#55a868"}
for parent in ["P", "T", "O"]:
    ax.add_patch(FancyArrowPatch(pos[parent], pos["G"], connectionstyle="arc3,rad=0",
                 arrowstyle="-|>", mutation_scale=18, lw=1.6, color="#888",
                 shrinkA=22, shrinkB=22, zorder=1))
for n, (x, y) in pos.items():
    ax.add_patch(Circle((x, y), 0.95, color=pcol[n], ec="white", lw=2, zorder=3))
    ax.text(x, y, n, ha="center", va="center", color="white",
            fontsize=15, fontweight="bold", zorder=4)
ax.text(1.5, 6.7, "pH", ha="center", fontsize=8, color="#555")
ax.text(5, 6.7, "Temp", ha="center", fontsize=8, color="#555")
ax.text(8.5, 6.7, "Oxygen", ha="center", fontsize=8, color="#555")
ax.text(5, 1.15, "Yeast growth", ha="center", fontsize=8, color="#555")

# --- Panel (b): representative CPT slices -----------------------------------
ax = fig.add_subplot(gs[0, 1])
slices = {
    "Ideal\n(O,O,O)":        growth_distribution(1, 1, 1),
    "O low\n(O,O,L)":        growth_distribution(1, 1, 0),
    "T high\n(O,H,O)":       growth_distribution(1, 2, 1),
    "Compound\n(H,H,L)":     growth_distribution(2, 2, 0),
}
x = np.arange(len(slices)); width = 0.26
for k, gname in enumerate(G_STATES):
    ax.bar(x + (k - 1) * width, [v[k] for v in slices.values()], width,
           label=gname, color=GCOL[k], edgecolor="white", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(slices.keys(), fontsize=8.5)
ax.set_ylabel("P(G)"); ax.set_ylim(0, 1)
ax.set_title("(b)  Growth CPT slices (asymmetric)", loc="left", fontweight="bold")
ax.legend(title="Growth", fontsize=8, title_fontsize=8, ncol=3,
          loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)

# --- Panel (c): Scenario A ---------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
ax.bar(G_STATES, A, color=GCOL, edgecolor="white", lw=0.8)
for i, v in enumerate(A):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
ax.set_ylim(0, 1); ax.set_ylabel("P(G)")
ax.set_title("(c)  Scenario A:  P(G | T=High, O=Low)", loc="left", fontweight="bold")

# --- Panel (d): diagnosis + explaining away (both directions) ---------------
ax = fig.add_subplot(gs[1, 1])
x = np.arange(3); width = 0.2
bars = [("Prior  P(T)", cpd_T.values.flatten(), "#cccccc"),
        ("P(T | G=Low)", T_base, "#dd8452"),
        ("+ O=Low  (rival present)", T_Olow, "#8172b3"),
        ("+ O=Optimal  (rival cleared)", T_Ook, "#c44e52")]
for k, (lab, vals, c) in enumerate(bars):
    ax.bar(x + (k - 1.5) * width, vals, width, label=lab, color=c,
           edgecolor="white", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(STATES)
ax.set_ylabel("P(T)"); ax.set_ylim(0, 0.85); ax.set_xlabel("Temperature state")
ax.set_title("(d)  Diagnosis + explaining away", loc="left", fontweight="bold")
ax.legend(fontsize=7.3, frameon=False, loc="upper right")

fig.suptitle("Static Bayesian Network — fermentor diagnosis",
             fontsize=14, fontweight="bold", x=0.07, ha="left")
fig.savefig(os.path.join(FIG_DIR, "SBN_diagnosis.png"), bbox_inches="tight")
print(f"\nSaved figure -> {FIG_DIR}/SBN_diagnosis.png")