# Propensity x Friction Guardrail Policy

Definitions: calibrated $\hat p_i=\sigma(af(\mathbf x_i)+b)$ for $Y_i=\mathbb I(\exists\,o_{i,2}\in(T_0+48\text{h},T_0+60\text{d}])$;
friction index $\Phi_i^{friction}=\sum_{j\in\mathcal F}\max(0,-\phi_{i,j})$ from TreeSHAP ($f=\phi_0+\sum_j\phi_{i,j}$);
expected value of action $a$:
$$\mathbb E[\Delta CM_i(a)]=\big(\hat p_i(a)-\hat p_i(0)\big)\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)+s(a),\quad \hat p_i(a)=\hat p_i(0)(1+\lambda_a)$$
Calibration quality is monitored with $\mathrm{ECE}=\sum_b\frac{|B_b|}{N}|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$.

## Routing matrix (defaults in `configs/config.yaml`)
| | Low friction ($\Phi<\tau_\Phi$) | High friction ($\Phi\ge\tau_\Phi$) |
|---|---|---|
| **High propensity** ($\hat p\ge\tau_p$) | **Suppress_Discount**: they will likely return anyway; withhold the subsidy | **Service_Recovery**: protect a habit-prone customer from a bad first experience |
| **Low propensity** | **Replenishment_Nudge**: smooth experience, low engagement; prompt a reorder | **Service_Recovery**: friction is the probable cause |

Defaults: $\tau_p=0.40$, $\tau_\Phi=0.08$ log-odds (about the 75th percentile of the friction index on the test cohort).

## Margin guardrail
Let $a_Q$ be the matrix action. If $\mathbb E[\Delta CM_i(a_Q)]\le\gamma$ ($\gamma$ = `min_margin`), use **Low_Cost_Cadence** when its expected value exceeds $\gamma$, otherwise **No_Action**. High-cost actions therefore reach only customers whose $m_i\cdot\mathrm{pLTV}_i$ can repay them (in the defaults, mostly hospitality bookings).

## Assumptions to validate
Logged data has no counterfactual. The relative lifts $\lambda_a$ (Suppress -2%, Nudge +12%, Recovery +18%, Cadence +6%) and costs are placeholders in config; reported "lift" and "net CM" are simulations conditional on them. Replace them with holdout estimates.

## Holdout A/B design
- Randomise customers inside each quadrant: 90-95% policy / 5-10% holdout (business-as-usual treatment).
- Primary metric: 60-day second-order rate; secondary: net CM per customer, discount spend.
- Size per arm: $n=\frac{2(z_{1-\alpha/2}+z_{1-\beta})^2\bar p(1-\bar p)}{(p_1-p_0)^2}$ (Tab 5 calculator; e.g. baseline 0.28, +8% relative lift, $\alpha=0.05$, power 0.8 gives about 11k per arm).
- Read results per quadrant: Suppress_Discount must show non-inferior repeat rate (the savings claim), Recovery/Nudge must show positive net CM after cost.
- Re-estimate $\lambda_a$ from the holdout, then re-tune $\tau_p,\tau_\Phi,\gamma$ in Tab 5.
