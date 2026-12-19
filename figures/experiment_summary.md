# SEEM4760 Project 7: Dynamic Pricing Simulation Results Summary

- **Random Seed**: `4760`
- **Tutorial Fig. 2.2 Probability Matching Check**: `P(Action 1) = 0.8196`, `P(Action 2) = 0.0000`, `P(Action 3) = 0.1804` (Tutorial reports ≈ 0.82, 0.00, 0.18)

## Quantitative Metrics Table

| Experiment                      | Algorithm                          | Unit      |   K |    T |   Simulations |   CumRegret_Final |   CumRegret_SD |   PerPeriodRegret_Final |   OptimalArmProb_Final |
|:--------------------------------|:-----------------------------------|:----------|----:|-----:|--------------:|------------------:|---------------:|------------------------:|-----------------------:|
| Exp1a_Ch3_Fixed_0.9_0.8_0.7     | Greedy                             | Successes |   3 | 1000 |         10000 |             80.41 |          79.12 |                  0.0803 |                 0.4312 |
| Exp1a_Ch3_Fixed_0.9_0.8_0.7     | Thompson Sampling                  | Successes |   3 | 1000 |         10000 |             11.11 |           9.28 |                  0.0024 |                 0.9808 |
| Exp1b_Ch3_Random_Uniform3       | Greedy                             | Successes |   3 | 1000 |         10000 |             37.84 |          81    |                  0.036  |                 0.7368 |
| Exp1b_Ch3_Random_Uniform3       | Thompson Sampling                  | Successes |   3 | 1000 |         10000 |             10.25 |           8.48 |                  0.0027 |                 0.944  |
| Exp2_DynamicPricing_K5          | Greedy Pricing                     | USD ($)   |   5 | 2000 |          3000 |           1272.74 |        1299.97 |                  0.6068 |                 0.4703 |
| Exp2_DynamicPricing_K5          | 0.10-Greedy                        | USD ($)   |   5 | 2000 |          3000 |           1121.48 |         802.79 |                  0.41   |                 0.725  |
| Exp2_DynamicPricing_K5          | 0.05-Greedy                        | USD ($)   |   5 | 2000 |          3000 |           1101.23 |         941.89 |                  0.4046 |                 0.6833 |
| Exp2_DynamicPricing_K5          | A/B Price Test (ETC, m=60)         | USD ($)   |   5 | 2000 |          3000 |           1395.13 |        1051.58 |                  0.4571 |                 0.601  |
| Exp2_DynamicPricing_K5          | Pricing UCB1 (c=√2)                | USD ($)   |   5 | 2000 |          3000 |           2170.54 |         271.27 |                  0.7327 |                 0.5337 |
| Exp2_DynamicPricing_K5          | Pricing UCB1-tuned (c=0.5)         | USD ($)   |   5 | 2000 |          3000 |            872.06 |         473.68 |                  0.1904 |                 0.847  |
| Exp2_DynamicPricing_K5          | Pricing Thompson Sampling          | USD ($)   |   5 | 2000 |          3000 |            881.47 |         465.59 |                  0.2026 |                 0.8407 |
| Exp3a_Pricing_Prior_Sensitivity | Coherent TS (Market Prior)         | USD ($)   |   5 | 1000 |          5000 |            434.76 |         287.43 |                  0.1617 |                 0.864  |
| Exp3a_Pricing_Prior_Sensitivity | Uniform-Prior TS (Beta(1,1))       | USD ($)   |   5 | 1000 |          5000 |            488.84 |         276.29 |                  0.1574 |                 0.8682 |
| Exp3a_Pricing_Prior_Sensitivity | A/B Price Test (ETC, m=40)         | USD ($)   |   5 | 1000 |          5000 |           1090.53 |         671.06 |                  0.3299 |                 0.763  |
| Exp3a_Pricing_Prior_Sensitivity | Pricing UCB1 (No Prior)            | USD ($)   |   5 | 1000 |          5000 |           1462.66 |         591.58 |                  0.7644 |                 0.6928 |
| Exp3b_Pricing_PeakSeason_Shift  | Stationary Pricing TS (γ=0)        | USD ($)   |   5 | 1500 |          2000 |           1760.12 |         649.6  |                  1.1643 |                 0.2125 |
| Exp3b_Pricing_PeakSeason_Shift  | Nonstationary Pricing TS (γ=0.005) | USD ($)   |   5 | 1500 |          2000 |           1061.33 |         254.73 |                  0.475  |                 0.5895 |
| Exp3b_Pricing_PeakSeason_Shift  | Nonstationary Pricing TS (γ=0.01)  | USD ($)   |   5 | 1500 |          2000 |           1197.21 |         186.7  |                  0.5737 |                 0.5245 |
| Exp3b_Pricing_PeakSeason_Shift  | Nonstationary Pricing TS (γ=0.03)  | USD ($)   |   5 | 1500 |          2000 |           1403.82 |         115    |                  0.6178 |                 0.5075 |
| Exp3b_Pricing_PeakSeason_Shift  | 0.10-Greedy Pricing                | USD ($)   |   5 | 1500 |          2000 |           2137.75 |         869.05 |                  1.4718 |                 0.1895 |
