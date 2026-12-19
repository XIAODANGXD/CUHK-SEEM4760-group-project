# SEEM4760 / ESTR4512 (Fall 2026) — Project 7
## Thompson Sampling for Multi-Armed Bandits: Theory and Online Dynamic Pricing

**Group 7**
- Leung Kin Chung (`1155213613`)
- He Stephen (`1155234644`)
- Li Cheung Kong (`1155234803`)
- Chun Yin Chiu (`1155236392`)

**Instructor:** Prof. Xuedong He

---

## Package Contents

```text
SEEM4760_Group7_Project7_Submission/
├── SEEM4760_ProjectReport.pdf         # Final Project Report (compiled PDF)
├── README.md                          # Package overview & reproducibility guide
├── requirements.txt                   # Python dependencies
├── code/
│   ├── bandit_env.py                  # Vectorized (weighted) Beta-Bernoulli bandit environment
│   ├── algorithms.py                  # Greedy, ε-Greedy, A/B Test (ETC), Pricing UCB1, TS, Nonstationary TS
│   └── run_experiments.py             # Master script reproducing all figures and metric tables
└── figures/
    ├── fig1_posterior_intuition.png       # Exp 0: Tutorial Fig. 2.2 posterior intuition & probability matching
    ├── fig2_ch3_action_probs.png          # Exp 1a: Tutorial Fig. 3.1 action selection probabilities
    ├── fig3_ch3_regret_benchmark.png      # Exp 1a & 1b: Tutorial Fig. 3.2(a)-(b) regret benchmarks
    ├── fig4_dynamic_pricing_main.png      # Exp 2: Core 5-price online dynamic pricing benchmark
    ├── fig5_pricing_prior_sensitivity.png # Exp 3a: Market-research prior vs. uniform prior (Sec. 6.1)
    ├── fig6_pricing_nonstationary.png     # Exp 3b: Peak-season demand shift & discounted TS (Sec. 6.3)
    ├── summary_metrics.csv                # Complete 20-row verified numerical results table
    └── experiment_summary.md              # Auto-generated Markdown summary of all experiment metrics
```

---

## Quick Start & Reproducibility

From the extracted `SEEM4760_Group7_Project7_Submission/` directory, install the Python dependencies and run the master experiment script:

```bash
pip install -r requirements.txt
python code/run_experiments.py
```

All simulations use `np.random.SeedSequence(4760)` with independent child streams per experiment and per algorithm, deterministically regenerating all six 300-DPI figures, `figures/summary_metrics.csv`, and `figures/experiment_summary.md` in approximately 25 seconds.

---

## Experiments Overview

| Experiment | Setting | Horizon / Runs | Output Figure(s) |
| :--- | :--- | :--- | :--- |
| **Exp 0** | Tutorial Fig. 2.2 Beta posterior & probability matching check | 500,000 Monte Carlo draws | `figures/fig1_posterior_intuition.png` |
| **Exp 1a** | Ch. 3 fixed Bernoulli benchmark, $\theta = (0.9, 0.8, 0.7)$ | $T = 1{,}000$, 10,000 sims | `figures/fig2_ch3_action_probs.png`, `figures/fig3_ch3_regret_benchmark.png` |
| **Exp 1b** | Ch. 3 random Bernoulli benchmark, $\theta \sim \text{Uniform}[0,1]^3$ | $T = 1{,}000$, 10,000 sims | `figures/fig3_ch3_regret_benchmark.png` |
| **Exp 2** | Core 5-price online dynamic pricing ($K=5$, prices $\$10\text{--}\$30$, optimal $\$20$) | $T = 2{,}000$, 3,000 sims | `figures/fig4_dynamic_pricing_main.png` |
| **Exp 3a** | Extension A: Informative market-research prior vs. $\text{Beta}(1,1)$ (Sec. 6.1) | $T = 1{,}000$, 5,000 sims | `figures/fig5_pricing_prior_sensitivity.png` |
| **Exp 3b** | Extension B: Peak-season demand shift ($\$20 \to \$30$ at $t=500$, Sec. 6.3) | $T = 1{,}500$, 2,000 sims | `figures/fig6_pricing_nonstationary.png` |
