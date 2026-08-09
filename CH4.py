"""
Chapter 4 - Extrapolation and the value of structure
=====================================================
Reproduces the experiment, the printed diagnostics, and the two-panel figure.

Five models are fitted to the SAME 24 synthetic growth-rate measurements,
drawn from a known cardinal-temperature (Rosso) curve but confined to a narrow
22-34 C operating band. Each model is then graded inside the band
(interpolation) and outside it (extrapolation), where it was never shown data.

Requirements:
    pip install numpy scipy scikit-learn matplotlib

Run:
    python ch4_extrapolation.py

Prints the RMSE table and the headline diagnostics to the console, and writes
ch4_extrapolation.png next to the script.
"""

import os
import numpy as np
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------
# Ground truth: the cardinal-temperature model (Rosso et al.); see Section 2.1
# --------------------------------------------------------------------------
def rosso(T, mu_opt, Tmin, Topt, Tmax):
    """Specific growth rate vs temperature; identically zero outside [Tmin, Tmax]."""
    T = np.asarray(T, float)
    num = (T - Tmax) * (T - Tmin) ** 2
    den = (Topt - Tmin) * ((Topt - Tmin) * (T - Topt)
                           - (Topt - Tmax) * (Topt + Tmin - 2 * T))
    return np.where((T < Tmin) | (T > Tmax), 0.0, mu_opt * num / den)

# "True" yeast physiology, hidden from every model below
MU_OPT, TMIN, TOPT, TMAX = 0.45, 4.0, 30.0, 42.0
true_mu = lambda T: rosso(T, MU_OPT, TMIN, TOPT, TMAX)

# --------------------------------------------------------------------------
# Synthetic data: 24 noisy measurements, confined to the operating band
# --------------------------------------------------------------------------
rng = np.random.default_rng(7)
BAND, N, NOISE = (22.0, 34.0), 24, 0.02
T_train = np.sort(rng.uniform(*BAND, N))
mu_train = true_mu(T_train) + rng.normal(0, NOISE, N)

# Evaluation grids: full range, inside the band, and outside it
T_full = np.linspace(4, 42, 600)
T_in   = np.linspace(*BAND, 200)
T_out  = np.concatenate([np.linspace(4, BAND[0], 150), np.linspace(BAND[1], 42, 150)])
rmse = lambda f, T: float(np.sqrt(np.mean((np.ravel(f(T)) - true_mu(T)) ** 2)))

# --------------------------------------------------------------------------
# The five competing models, all fitted to the same 24 points
# --------------------------------------------------------------------------
# (1) Polynomial, degree 5 (centred for numerical stability)
Tc = 28.0
pc = np.polyfit(T_train - Tc, mu_train, 5)
f_poly = lambda T: np.polyval(pc, np.asarray(T, float) - Tc)

# (2) Neural network
nn = make_pipeline(StandardScaler(),
                   MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu",
                                max_iter=20000, random_state=0, tol=1e-7))
nn.fit(T_train.reshape(-1, 1), mu_train)
f_nn = lambda T: nn.predict(np.asarray(T, float).reshape(-1, 1))

# (3) Random forest
rf = RandomForestRegressor(n_estimators=400, random_state=0)
rf.fit(T_train.reshape(-1, 1), mu_train)
f_rf = lambda T: rf.predict(np.asarray(T, float).reshape(-1, 1))

# (4) Mechanistic: fit scale + optimum; cardinal limits supplied from biology
rosso_fit = lambda T, mu_opt, Topt: rosso(T, mu_opt, TMIN, Topt, TMAX)
popt, _ = curve_fit(rosso_fit, T_train, mu_train, p0=[0.4, 28.0],
                    bounds=([0.05, 24.0], [1.0, 38.0]))
f_mech = lambda T: rosso_fit(np.asarray(T, float), *popt)

# (5) Gaussian process: prior amplitude fixed to the physiological range (see 4.5)
mu_mu = mu_train.mean()
kernel = C(0.05, "fixed") * RBF(4.0, "fixed") + WhiteKernel(NOISE ** 2, "fixed")
gp = GaussianProcessRegressor(kernel=kernel, optimizer=None, alpha=1e-10)
gp.fit(T_train.reshape(-1, 1), mu_train - mu_mu)

def gp_ms(T):
    """Return (posterior mean, posterior std) of the GP at temperatures T."""
    m, s = gp.predict(np.asarray(T, float).reshape(-1, 1), return_std=True)
    return m + mu_mu, s

f_gp = lambda T: gp_ms(T)[0]

# --------------------------------------------------------------------------
# Report: RMSE inside vs outside the band, plus the headline diagnostics
# --------------------------------------------------------------------------
models = [("Polynomial (deg 5)", f_poly), ("Neural network", f_nn),
          ("Random forest", f_rf), ("Mechanistic (Rosso)", f_mech),
          ("Gaussian process", f_gp)]

print(f"{'Model':22s}{'RMSE in-range':>15s}{'RMSE out-of-range':>20s}")
print("-" * 57)
for name, f in models:
    print(f"{name:22s}{rmse(f, T_in):15.4f}{rmse(f, T_out):20.4f}")
print("-" * 57)

_, s_in = gp_ms(T_in)
m_out, s_out = gp_ms(T_out)
print(f"GP sigma  in-range={s_in.mean():.3f}  out-of-range={s_out.mean():.3f}")
print(f"GP 2-sigma coverage of truth out-of-range: "
      f"{100 * np.mean(np.abs(true_mu(T_out) - m_out) <= 2 * s_out):.0f}%")
print(f"Mechanistic recovered: mu_opt={popt[0]:.3f} (true {MU_OPT}), "
      f"Topt={popt[1]:.2f} (true {TOPT})")
print(f"Polynomial: mu(4C)={float(np.ravel(f_poly(4))[0]):+.1f}, "
      f"mu(42C)={float(np.ravel(f_poly(42))[0]):+.1f} /h")
print(f"Random forest: mu(4C)={float(np.ravel(f_rf(4))[0]):.3f}, "
      f"mu(42C)={float(np.ravel(f_rf(42))[0]):.3f} /h")
print(f"Neural net: mu(4C)={float(np.ravel(f_nn(4))[0]):+.3f}, "
      f"mu(42C)={float(np.ravel(f_nn(42))[0]):+.3f} /h")

# --------------------------------------------------------------------------
# Figure: (a) data-driven models, (b) mechanism + calibrated uncertainty
# --------------------------------------------------------------------------
INK = "#1a1a2e"; GRID = "#dadae3"; TRUTH = "#10101a"; BANDC = "#eceef6"; DATA = "#22223b"
POLY = "#c1121f"; NN = "#e07a00"; RFC = "#7a4fb0"; MECH = "#0a7d4d"; GPC = "#1f6feb"
plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": INK, "axes.linewidth": 0.9,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "savefig.dpi": 160, "font.family": "DejaVu Sans"})

fig, (axA, axB) = plt.subplots(1, 2, figsize=(11.6, 4.7), sharex=True, sharey=True)
for ax in (axA, axB):
    ax.axvspan(*BAND, color=BANDC, zorder=0)
    ax.plot(T_full, true_mu(T_full), "--", color=TRUTH, lw=2.0, zorder=4,
            label="True growth rate")
    ax.scatter(T_train, mu_train, s=26, color=DATA, zorder=6, edgecolor="white", lw=0.5,
               label="Observations")
    ax.axhline(0, color=INK, lw=0.7, alpha=0.4, zorder=1)
    ax.set_xlim(4, 42); ax.set_ylim(-0.28, 0.70)
    ax.set_xlabel("Temperature  (\u00b0C)")
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.text(28, 0.675, "operating band", ha="center", va="top", fontsize=8.5,
            color="#5a5a72", style="italic")

# Panel (a): the point predictors
axA.plot(T_full, np.ravel(f_poly(T_full)), color=POLY, lw=2.0, label="Polynomial")
axA.plot(T_full, np.ravel(f_nn(T_full)), color=NN, lw=2.0, label="Neural network")
axA.plot(T_full, np.ravel(f_rf(T_full)), color=RFC, lw=2.0, label="Random forest")
axA.set_ylabel("Specific growth rate  \u03bc  (h$^{-1}$)")
axA.set_title("(a)  Data-driven models", fontsize=11.5, loc="left", weight="bold")
axA.legend(frameon=False, fontsize=8.6, loc="lower center")
axA.annotate("shoots off-chart", xy=(5.2, 0.66), xytext=(9, 0.40), fontsize=8.3,
             color=POLY, arrowprops=dict(arrowstyle="->", color=POLY, lw=1.0))
axA.annotate("flatlines at the\nedge of the data",
             xy=(40, float(np.ravel(f_rf(40))[0])), xytext=(29, 0.07), fontsize=8.3,
             color=RFC, arrowprops=dict(arrowstyle="->", color=RFC, lw=1.0))

# Panel (b): mechanism and the Gaussian process band
m_full, s_full = gp_ms(T_full)
axB.fill_between(T_full, m_full - 2 * s_full, m_full + 2 * s_full, color=GPC,
                 alpha=0.15, zorder=2, label="GP  \u00b12\u03c3")
axB.plot(T_full, m_full, color=GPC, lw=2.0, zorder=5, label="Gaussian process (mean)")
axB.plot(T_full, np.ravel(f_mech(T_full)), color=MECH, lw=2.3, zorder=5,
         label="Mechanistic (Rosso)")
axB.set_title("(b)  Mechanism and calibrated uncertainty", fontsize=11.5, loc="left",
              weight="bold")
axB.legend(frameon=False, fontsize=8.6, loc="lower center")
axB.annotate("uncertainty widens\nbeyond the data",
             xy=(7, m_full[20] + 2 * s_full[20]), xytext=(12, 0.50), fontsize=8.3,
             color=GPC, arrowprops=dict(arrowstyle="->", color=GPC, lw=1.0))

fig.tight_layout()

os.makedirs("figures", exist_ok=True)
save_path = os.path.join("figures", "ch4_extrapolation.png")

fig.savefig(save_path, bbox_inches="tight", facecolor="white")
print(f"\nsaved -> {save_path}")
plt.show()