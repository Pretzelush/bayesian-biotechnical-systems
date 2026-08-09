# Smart Statistical Approaches in Complex Biotechnical Systems

Code and inference experiments from the MSc dissertation *Smart Statistical Approaches in Complex Biotechnical Systems Analysis* (POLITEHNICA Bucharest, 2025–2026). The work compares six modelling frameworks on a single partially observable biotechnical system — batch fermentation with *Saccharomyces cerevisiae* — with a focus on **calibrated uncertainty**: whether a model knows when it does not know.

## What the project shows

The central question is not which model fits best inside the data, but which stays honest outside it. Two results anchor the work:

- **State estimation from indirect observations.** Static and dynamic Bayesian networks recover an unmeasurable internal variable from indirect measurements. Dynamic filtering, prediction and smoothing forecast a major process loss roughly **four hours before it occurs**, cutting average uncertainty across the crisis window by about **36%**.
- **A controlled extrapolation experiment.** Five model classes were fitted to identical observations confined to a narrow operating band, then tested outside it. Inside the band, all performed at the level of measurement noise. Outside it, the polynomial, neural network and random forest failed **while reporting undiminished confidence**. Only the mechanistic model and a Gaussian process with an informative prior stayed reliable — the latter by widening its predictive interval about sevenfold.

The conclusion: calibrated uncertainty is a property that must be designed and measured, not assumed.

## Methods implemented

- Static Bayesian networks
- Dynamic Bayesian networks (filtering, prediction, smoothing)
- Mechanistic differential-equation models
- Hybrid mechanistic–Bayesian formulations
- Purely data-driven baselines (polynomial regression, random forest, neural network, Gaussian process regression)

## Stack

Python · numpy · pandas · matplotlib · pgmpy · scikit-learn

## Repository layout

> Adjust to match the folders you actually push.

```
.
├── data/            # observations / synthetic data used in the experiments
├── src/             # model implementations (static & dynamic BNs, mechanistic, GP, baselines)
├── notebooks/       # inference scenarios and the extrapolation experiment
├── figures/         # generated plots
└── README.md
```

## Reproducing the experiments

```bash
git clone https://github.com/Pretzelush/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# then run the notebooks in notebooks/ or the scripts in src/
```

*(Generate `requirements.txt` with `pip freeze > requirements.txt` from the environment you used, or list the packages above with their versions.)*

## Author

Adrian Costache — MSc, Smart Biotechnical Systems, POLITEHNICA Bucharest.
Supervisor: Adrian Iosif.

## License

Released under the MIT License (see `LICENSE`).
