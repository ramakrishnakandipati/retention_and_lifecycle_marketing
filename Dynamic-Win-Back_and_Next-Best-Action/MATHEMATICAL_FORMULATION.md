# Mathematical Formulation

Dynamic Win-Back & Next-Best-Action (NBA) orchestration for dormant customers (9+ months inactive). Notation: $\mathbf{x}_t\in\mathbb{R}^{p}$ is the engineered customer context at decision $t$, $a\in\mathcal{A}=\{0\}\cup\mathcal{A}_{\text{touch}}$ an arm, where $a=0$ is the persistent **No-Touch / Holdout** arm and $\mathcal{A}_{\text{touch}}=\text{Channel}\times\text{Offer}\times\text{Theme}\times\text{Window}$ ($3\cdot5\cdot4\cdot3=180$ arms; $|\mathcal{A}|=181$).

---

## 1. Factored joint context-action representation

$$
\phi(\mathbf{x}_t, a) = \left[ \mathbf{x}_t \;\middle|\; \mathbf{z}_a \;\middle|\; \operatorname{vec}\!\big(\mathbf{x}_t \otimes \mathbf{z}_{\text{channel}(a)}\big) \right] \in \mathbb{R}^d,
\qquad
\mathbf{z}_a = [\mathbf{e}_{\text{channel}} \,|\, \mathbf{e}_{\text{offer}} \,|\, \mathbf{e}_{\text{theme}} \,|\, \mathbf{e}_{\text{window}} \,|\, \mathbb{I}(a=0)]
$$

With $p=19$ context features, $\dim\mathbf{z}_a=3+5+4+3+1=16$ and the interaction block of size $19\cdot3$, we get $d=19+16+57=92$. For the holdout all one-hot blocks are $\mathbf{0}$, so $\phi(\mathbf{x},0)=[\mathbf{x}\,|\,\mathbf{e}_{\text{holdout}}\,|\,\mathbf{0}]$.

The linear model is *additive in the factors plus a per-channel context interaction*; offer×theme×window interactions are deliberately left to the neural model (Section 5).

**Context features** (`src/data/feature_engineering.py`): recency decay $e^{-(d-270)/200}$, seasonal closeness $e^{-|s|/30}$ where $s$ = days to the seasonal booking/buying peak, rolling 7-day touches $n_{7d}$, unopened streak $u$, price elasticity, cyclical hour $(\sin,\cos)\tfrac{2\pi h}{24}$, margin, $\log\text{LTV}$, $\log$ order value, opt-in flags and preferred-channel one-hot.

## 2. Margin- and fatigue-adjusted net reward

$$
R_t = \mathbb{I}(\text{Convert}_t)\,\big(M_t - C_{\text{offer}}(a_t) - C_{\text{channel}}(a_t)\big)
\;-\; \lambda_{\text{unsub}}\,\mathbb{I}(\text{OptOut}_t)\,\widehat{\text{pLTV}}_t
\;+\; \gamma_{\text{engage}}\,\mathbb{I}(\text{Click}_t\wedge\neg\text{Convert}_t)
$$

* $M_t = \text{order\_value}\times\text{gross\_margin\_rate}$ (gross order margin).
* $C_{\text{offer}}(a)=\text{order\_value}\times\text{discount}(a)$ (discount / points liability).
* $C_{\text{channel}}(a)\in\{0.5,\,1.2,\,0.3\}$ for email / SMS / push, charged on converting touches exactly as in the formula above.
* $\widehat{\text{pLTV}}_t = 0.5\cdot\text{historical\_LTV}$, $\lambda_{\text{unsub}}=0.15$, $\gamma_{\text{engage}}=0.5$ (`configs/config.yaml`).

The expected reward of an arm under outcome probabilities $p^{\text{conv}}_a, p^{\text{click}}_a, p^{\text{opt}}_a$ is

$$
r^*(\mathbf{x},a)=p^{\text{conv}}_a\,(M-C_{\text{offer}}-C_{\text{channel}})-\lambda_{\text{unsub}}\widehat{\text{pLTV}}\,p^{\text{opt}}_a+\gamma_{\text{engage}}\,p^{\text{click}}_a(1-p^{\text{conv}}_a).
$$

**Why holdout matters.** Because an opt-out costs $\lambda_{\text{unsub}}\widehat{\text{pLTV}}\approx 0.075\cdot\text{LTV}$ regardless of the offer, a touch is only worth sending when $\Delta p^{\text{conv}}\cdot(M-C)>\lambda\widehat{\text{pLTV}}\,p^{\text{opt}}$ - the policy must beat the *organic* reactivation of the holdout $r^*(\mathbf{x},0)=p^{\text{conv}}_0M$.

### Simulator ground truth (used for evaluation only)

$$
p^{\text{conv}}_a=\sigma\big(L_0(\mathbf{x})+\Delta_{\text{ch}}+\Delta_{\text{offer}}+\Delta_{\text{theme}}+\Delta_{\text{win}}-F(\mathbf{x})\big),\quad F=0.30\,n_{7d}+0.18\,u,
$$

with $L_0=-5.3+0.9e^{-(d-270)/200}+e^{-|s|/30}+0.2\log_{10}\text{LTV}$, $\Delta_{\text{offer}}=e\,(7\delta-8\delta^2)$ (diminishing returns in the discount $\delta$, user elasticity $e$), a seasonal "urgency" theme effect $0.9e^{-|s|/30}-0.35$, a dormancy-driven "nostalgia" effect, a hidden per-user theme taste, and a send-window match $0.7\exp\{-((w_c-h^*)/3.5)^2\}-0.25$. Opt-out is $\sigma(-5+0.6F+\Delta_{\text{ch}}^{\text{opt}}+\Delta^{\text{opt}}_{\text{theme}})$.

## 3. Deterministic action masking and safe-exploration propensity

$$
\mathcal{A}_t=\Big\{a\in\mathcal{A}\;\Big|\;\text{Cap}(\mathbf{x}_t,a)=1\wedge\text{OptIn}(\mathbf{x}_t,a)=1\wedge\text{QuietHrs}(\mathbf{x}_t,a)=1\wedge\mathbb{E}[M_t-C_{\text{offer}}(a)\mid\mathbf{x}_t]\ge\tau_{\text{margin}}\Big\}\cup\{a_{\text{holdout}}\}
$$

Concrete predicates (the implementation also adds a fatigue rule $u<6$):

| Rule | Predicate |
|---|---|
| Cap | $n_{7d}<\text{cap}_{c(a)}$, caps (email, sms, push) = (4, 2, 3) |
| OptIn | opt-in flag of channel $c(a)$ is 1 |
| QuietHrs | send window hours $\cap$ quiet hours of $c(a)=\emptyset$ **and** the window has not already ended at local hour $h$ |
| Margin | $\text{order\_value}\,(\text{gm}-\delta(a))\ge\tau_{\text{margin}}=5$ |

**Proposition 1 (safety).** $\mathcal{A}_t\neq\emptyset$ and every policy that selects $\arg\max_{a\in\mathcal{A}_t}$ (or samples within $\mathcal{A}_t$) selects a rule-violating arm with probability exactly $0$.

*Proof.* $a_{\text{holdout}}\in\mathcal{A}_t$ by construction, so the maximisation is over a non-empty finite set. The selected arm lies in $\mathcal{A}_t$, i.e. satisfies all predicates, for every realisation of the posterior sample $\tilde\theta$ (the mask is applied after sampling, before the argmax). The $\epsilon$-exploration draws uniformly from $\mathcal{A}_t$ as well. $\square$ (Verified empirically: 0.0% violation rate for all learned policies versus 24% for the heuristic without the layer, see `guardrail_audit_stats.json`.)

**Propensity with $\epsilon$-floor.**

$$
p(a_t\mid\mathbf{x}_t)=(1-\epsilon)\,\mathbb{P}_{\pi}\!\Big(a_t=\arg\max_{a\in\mathcal{A}_t}\tilde r_{t,a}\Big)+\frac{\epsilon}{|\mathcal{A}_t|}
$$

$\mathbb{P}_\pi$ is estimated by Monte-Carlo over $S=32$ posterior draws; the logged propensity is clipped below at $0.01$. Because $p>0$ on all of $\mathcal{A}_t$ (positivity / overlap), IPS-type estimators are unbiased for any target policy supported in $\mathcal{A}_t$.

## 4. GPU-accelerated Contextual Linear Thompson Sampling

Bayesian ridge posterior over $\theta\in\mathbb{R}^d$ with prior $\mathcal{N}(0,\lambda^{-1}\mathbf{I})$ and unit-variance (scaled) rewards:

$$
\mathbf{B}_t=\lambda\mathbf{I}_d+\sum_{s=1}^{t-1}\phi(\mathbf{x}_s,a_s)\phi(\mathbf{x}_s,a_s)^\top,\qquad
\hat{\boldsymbol\theta}_t=\mathbf{B}_t^{-1}\sum_{s=1}^{t-1}\phi(\mathbf{x}_s,a_s)R_s .
$$

**Posterior sampling via Cholesky.** With $\mathbf{B}_t=\mathbf{L}_t\mathbf{L}_t^\top$ and $\boldsymbol\xi\sim\mathcal{N}(\mathbf{0},\mathbf{I}_d)$:

$$
\tilde{\boldsymbol\theta}_t=\hat{\boldsymbol\theta}_t+v\,\mathbf{L}_t^{-\top}\boldsymbol\xi,\qquad
\operatorname{Cov}(\tilde{\boldsymbol\theta}_t)=v^2\,\mathbf{L}_t^{-\top}\mathbf{L}_t^{-1}=v^2\,\mathbf{B}_t^{-1},
\qquad a_t=\arg\max_{a\in\mathcal{A}_t}\phi(\mathbf{x}_t,a)^\top\tilde{\boldsymbol\theta}_t .
$$

The last identity follows from $(\mathbf{L}\mathbf{L}^\top)^{-1}=\mathbf{L}^{-\top}\mathbf{L}^{-1}$ and is checked numerically in `tests/test_guardrails_and_math.py` (empirical covariance of 60k draws vs $v^2\mathbf{B}^{-1}$). The product $\mathbf{L}^{-\top}\boldsymbol\xi$ is a single triangular solve (`torch.linalg.solve_triangular`), $O(d^2)$, instead of an explicit inverse.

**Online (delayed) update.** For a feedback event with feature $\phi$ and reward $R$: $\mathbf{B}\leftarrow\mathbf{B}+\phi\phi^\top$, $\mathbf{b}\leftarrow\mathbf{b}+\phi R$, then refresh $\mathbf{L}$ and $\hat\theta=\mathbf{B}^{-1}\mathbf{b}$. Sequential rank-1 updates equal the batch solution exactly (unit-tested). State is kept in float64 on the GPU.

**LinUCB.** Optimistic alternative $\phi^\top\hat\theta+\alpha\sqrt{\phi^\top\mathbf{B}^{-1}\phi}$, where $\phi^\top\mathbf{B}^{-1}\phi=\lVert\mathbf{L}^{-1}\phi\rVert_2^2$.

## 5. Neural Thompson Sampling (deep features + Bayesian last layer)

A shared residual GPU backbone $h_\psi(\mathbf{x}_t,\mathbf{z}_a)\in\mathbb{R}^m$ ($m=64$) is trained on logged $(\mathbf{x},a,R)$ with

$$
\min_{\psi,\mathbf{w}}\ \frac1N\sum_i\big(\mathbf{w}^\top h_\psi(\mathbf{x}_i,\mathbf{z}_{a_i})-R_i\big)^2+\eta\lVert\psi\rVert_2^2
$$

(bf16 AMP, AdamW weight decay $\eta$ as the L2 term, one-cycle LR). The last layer is then *re-fitted exactly* on the frozen representation $\tilde h=[h_\psi;1]$:

$$
\mathbf{B}_{\text{last}}=\lambda\mathbf{I}+\sum_i\tilde h_i\tilde h_i^\top,\quad
\hat{\boldsymbol\theta}_{\text{last}}=\mathbf{B}_{\text{last}}^{-1}\sum_i\tilde h_iR_i,\quad
\tilde{\boldsymbol\theta}=\hat{\boldsymbol\theta}_{\text{last}}+v\,\hat\sigma\,\mathbf{L}_{\text{last}}^{-\top}\boldsymbol\xi,
$$

with $\hat\sigma$ the validation residual scale. The backbone is frozen online; only $(\mathbf{B}_{\text{last}},\hat\theta_{\text{last}})$ receive rank-1 updates, so the sampling cost is that of an $m$-dimensional linear TS.

## 6. Conservative Q-Learning for sequential multi-touch win-back

State $\mathbf{s}=[\mathbf{x}_t;\,t/14]$, discrete actions $a\in\mathcal{A}$, discount $\gamma=0.9$, done on conversion, loss of all channels or day 14.

$$
\min_{\theta}\ \alpha_{\text{CQL}}\Big(\mathbb{E}_{\mathbf{s}\sim\mathcal{D}}\Big[\log\!\!\sum_{a\in\mathcal{A}(\mathbf{s})}\!\exp\big(Q_\theta(\mathbf{s},a)\big)\Big]-\mathbb{E}_{(\mathbf{s},a)\sim\mathcal{D}}\big[Q_\theta(\mathbf{s},a)\big]\Big)+\frac12\,\mathbb{E}_{(\mathbf{s},a,r,\mathbf{s}')\sim\mathcal{D}}\Big[\big(Q_\theta(\mathbf{s},a)-\mathcal{B}^{\pi}Q_{\bar\theta}(\mathbf{s},a)\big)^2\Big]
$$

$$
\mathcal{B}^{\pi}Q_{\bar\theta}(\mathbf{s},a)=r+\gamma(1-\text{done})\max_{a'\in\mathcal{A}(\mathbf{s}')}Q_{\bar\theta}(\mathbf{s}',a'),\qquad \bar\theta\leftarrow(1-\tau)\bar\theta+\tau\theta .
$$

**Why conservative.** The log-sum-exp term is a soft maximum of $Q$ over *all* allowed actions while the subtracted term is $Q$ on the *logged* action; minimising their gap pushes down $Q$ on out-of-distribution actions that the data cannot validate and pushes up $Q$ on logged ones, so $\hat Q^\pi\le Q^\pi$ in expectation for sufficiently large $\alpha_{\text{CQL}}$ (Kumar et al., 2020) and the argmax policy avoids exploiting extrapolation error. Restricting both the log-sum-exp and the Bellman max to $\mathcal{A}(\mathbf{s})$ means masked arms neither receive probability mass nor act as bootstrap targets, so Proposition 1 extends to the sequential policy.

## 7. Off-policy evaluation

Logged data $\{(\mathbf{x}_i,a_i,R_i,\pi_0(a_i|\mathbf{x}_i))\}_{i=1}^N$. Clipped importance weight $w_i=\min\!\big(c_{\max},\,\pi_e(a_i|\mathbf{x}_i)/\pi_0(a_i|\mathbf{x}_i)\big)$, $c_{\max}=20$.

$$
\hat V_{\text{IPS}}=\frac1N\sum_i w_iR_i,\qquad
\hat V_{\text{SNIPS}}(\pi_e)=\frac{\sum_{i=1}^N w_iR_i}{\sum_{i=1}^N w_i},\qquad
\hat V_{\text{DM}}=\frac1N\sum_i\sum_{a}\pi_e(a|\mathbf{x}_i)\hat\mu(\mathbf{x}_i,a)
$$

$$
\hat V_{\text{DR}}(\pi_e)=\frac1N\sum_{i=1}^N\Big[\sum_{a\in\mathcal{A}_i}\pi_e(a|\mathbf{x}_i)\hat\mu(\mathbf{x}_i,a)+\frac{\mathbb{I}(a_i=\pi_e(\mathbf{x}_i))}{\pi_0(a_i|\mathbf{x}_i)}\big(R_i-\hat\mu(\mathbf{x}_i,a_i)\big)\Big]
$$

For a *stochastic* target policy the indicator-over-propensity is replaced by the ratio $\pi_e(a_i|\mathbf{x}_i)/\pi_0(a_i|\mathbf{x}_i)$ (clipped), of which the displayed form is the deterministic special case.

**Proposition 2 (double robustness).** If $\pi_0$ is known with positivity on $\operatorname{supp}\pi_e$ (and no clipping), $\mathbb{E}[\hat V_{\text{DR}}]=V(\pi_e)$ for *any* $\hat\mu$ independent of the evaluation sample. If instead $\hat\mu=\mu$, the correction term has mean zero for any (positive) propensity estimate.

*Proof.* Condition on $\mathbf{x}$. $\mathbb{E}_{a\sim\pi_0}\!\big[\tfrac{\pi_e(a|\mathbf{x})}{\pi_0(a|\mathbf{x})}(R-\hat\mu(\mathbf{x},a))\big]=\sum_a\pi_e(a|\mathbf{x})\big(\mu(\mathbf{x},a)-\hat\mu(\mathbf{x},a)\big)$. Adding the DM term $\sum_a\pi_e\hat\mu$ leaves $\sum_a\pi_e\mu=V(\pi_e\mid\mathbf{x})$ regardless of $\hat\mu$. If $\hat\mu=\mu$ the bracket $R-\hat\mu$ has conditional mean 0. $\square$

IPS is the special case $\hat\mu\equiv0$ and DM the case with the correction removed; SNIPS trades a small $O(1/N)$ bias for much lower variance when weights are heavy-tailed. `tests/test_guardrails_and_math.py` verifies on a synthetic bandit that DR with a badly biased $\hat\mu$ is still within tolerance of the truth while DM is not.

**Uncertainty.** Rows of one customer are correlated, so confidence intervals use a *user-clustered* bootstrap (resample users, recompute each estimator from per-user sums; 1000 resamples on the GPU, percentile 95% CI).

**Nuisance models.** $\hat\mu(\mathbf{x},a)$: GPU XGBoost regressor on $[\mathbf{x};\mathbf{z}_a]$; $\hat\pi_0(a|\mathbf{x})$: GPU XGBoost multiclass (re-normalised over $\mathcal{A}_t$) used as a robustness check ("DR with estimated propensity" in the summary JSON).

**Scope.** OPE estimates the *per-decision* (one-step) value on the logged state distribution. Sequential effects of CQL (warm-up then incentive, back-off) are evaluated with closed-loop 14-day simulator rollouts using common random numbers across policies.

## 8. Cumulative regret

With the myopic oracle $a^\star_t=\arg\max_{a\in\mathcal{A}_t}r^*(\mathbf{x}_t,a)$:

$$
\text{Regret}(T)=\sum_{t=1}^T\big[r^*(\mathbf{x}_t,a^\star_t)-r^*(\mathbf{x}_t,a_t)\big].
$$

For linear Thompson sampling with $d$-dimensional features the Bayesian regret is $\tilde O(d\sqrt{T})$ asymptotically (Agrawal & Goyal, 2013; Russo & Van Roy, 2014). **Empirically, over the 30,000 decisions simulated here the curves are still close to linear** (rewards are sparse and noisy, with ~1% conversion per decision), so the learners show a lower *slope* than the heuristic and guardrailed-random baselines rather than visible flattening; `cumulative_regret_curves.png` reports the measured numbers. Neural-TS (warm backbone) and LinUCB end lowest, Linear-TS (cold start) is only modestly better than the fixed heuristic.
