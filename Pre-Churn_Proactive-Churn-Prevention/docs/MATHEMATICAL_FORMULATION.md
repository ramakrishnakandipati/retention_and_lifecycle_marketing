# Mathematical Formulation

Notation: $T_i$ observed duration, $\delta_i\in\{0,1\}$ event indicator (1 = churned, 0 = right-censored), $\mathbf{x}_i$ covariates, $\mathcal{R}(t)=\{j:T_j\ge t\}$ the risk set.

## 1. Survival and hazard fundamentals

$$S(t \mid \mathbf{x}) = P(T > t \mid \mathbf{x}) = 1 - F(t \mid \mathbf{x}) = \exp\left(-\int_0^t h(u \mid \mathbf{x})\,du\right)$$

$$h(t \mid \mathbf{x}) = \lim_{\Delta t \to 0} \frac{P(t \le T < t + \Delta t \mid T \ge t, \mathbf{x})}{\Delta t} = -\frac{d}{dt} \ln S(t \mid \mathbf{x})$$

$$H(t \mid \mathbf{x}) = \int_0^t h(u \mid \mathbf{x})\,du = -\ln S(t \mid \mathbf{x})$$

**Derivation.** Since $f=-S'$, $h=f/S=-S'/S=-\tfrac{d}{dt}\ln S$. Integrating with $S(0)=1$ gives $\ln S(t)=-\int_0^t h$, i.e. the exponential form above.

**Right-censoring.** A censored subject contributes $S(T_i)$ to the likelihood; an event contributes $f(T_i)=h(T_i)S(T_i)$:
$$\mathcal{L}=\prod_i h(T_i)^{\delta_i}S(T_i)=\prod_i h(T_i)^{\delta_i}\exp\!\big(-H(T_i)\big).$$

## 2. Cox proportional hazards

$$h(t \mid \mathbf{x}_i) = h_0(t)\exp(\boldsymbol{\beta}^\top \mathbf{x}_i)$$

$$\ell(\boldsymbol{\beta}) = \sum_{i: \delta_i = 1} \left[ \boldsymbol{\beta}^\top \mathbf{x}_i - \ln \sum_{j \in \mathcal{R}(t_i)} \exp(\boldsymbol{\beta}^\top \mathbf{x}_j) \right]$$

**Derivation.** Conditional on an event at $t_i$, the probability that it is subject $i$ is $\frac{h_0(t_i)e^{\beta^\top x_i}}{\sum_{j\in\mathcal R(t_i)}h_0(t_i)e^{\beta^\top x_j}}$; $h_0$ cancels, leaving the partial likelihood. The repository adds an L2 penalty $-\tfrac{\lambda}{2}\|\boldsymbol\beta\|_2^2$.

**Breslow baseline recovery** (used by Cox, XGBoost-Cox and DeepSurv to obtain full curves):
$$\hat H_0(t)=\sum_{i:\,t_i\le t,\ \delta_i=1}\frac{1}{\sum_{j\in\mathcal R(t_i)}e^{\hat f(\mathbf x_j)}},\qquad \hat S(t\mid\mathbf x)=\exp\!\big(-\hat H_0(t)\,e^{\hat f(\mathbf x)}\big).$$

## 3. DeepSurv (PyTorch, CUDA, mixed precision)

$$\mathcal{L}_{\text{DeepSurv}}(\theta) = -\frac{1}{N_{\delta=1}} \sum_{i: \delta_i = 1} \left( g_\theta(\mathbf{x}_i) - \ln \sum_{j \in \mathcal{R}(t_i)} \exp\big(g_\theta(\mathbf{x}_j)\big) \right) + \lambda \|\theta\|_2^2$$

Implementation: sort a mini-batch by time descending so $\mathcal R(t_i)$ is a prefix and use `logcumsumexp`; ties are resolved to the last tied index (Breslow). The loss is computed in fp32 while the network runs under `torch.amp.autocast`.

**DeepHit** (discrete time, $K$ bins): with PMF $p_k$ and CIF $F(k)=\sum_{l\le k}p_l$,
$$\mathcal L=-\!\!\sum_{\delta_i=1}\!\ln p_{k_i}-\!\!\sum_{\delta_i=0}\!\ln\Big(1-F(k_i)\Big)+\alpha\!\!\sum_{i,j}A_{ij}\exp\!\Big(-\frac{F_i(k_i)-F_j(k_i)}{\sigma}\Big),\quad A_{ij}=\mathbb I(\delta_i=1,\,T_i<T_j).$$

## 4. Accelerated failure time (XGBoost GPU)

$$\ln T_i = \mu + f_\theta(\mathbf{x}_i) + \sigma \epsilon_i,\qquad \epsilon_i\sim\mathcal N(0,1)\ \Rightarrow\ \hat S(t\mid\mathbf x)=1-\Phi\!\Big(\frac{\ln t-f_\theta(\mathbf x)}{\sigma}\Big)$$

Right-censored rows enter with interval label $[T_i,\infty)$ and exact events with $[T_i,T_i]$ (`survival:aft`, `device="cuda"`, `tree_method="hist"`).

## 5. Evaluation metrics

$$C = \frac{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\mathbb{I}(\hat{r}_i > \hat{r}_j)\,\delta_i}{\sum_{i, j} \mathbb{I}(T_i < T_j)\,\delta_i}$$

Uno's variant reweights each comparable pair by $\hat G(T_i)^{-2}$, with $\hat G$ the Kaplan–Meier estimate of the censoring survival function, truncated at $\tau$ (95th percentile of test times).

$$\text{BS}(t) = \frac{1}{N} \sum_{i=1}^N \left[ \frac{\hat{S}(t \mid \mathbf{x}_i)^2 \mathbb{I}(T_i \le t, \delta_i = 1)}{\hat{G}(T_i)} + \frac{(1 - \hat{S}(t \mid \mathbf{x}_i))^2 \mathbb{I}(T_i > t)}{\hat{G}(t)} \right], \quad \text{IBS} = \frac{1}{t_{\max}} \int_0^{t_{\max}} \text{BS}(t)\,dt$$

Time-dependent AUC: $\mathrm{AUC}(t)=P(\hat r_i>\hat r_j\mid T_i\le t<T_j)$ (IPCW cumulative/dynamic).

## 6. Proactive intervention and margin guardrails

$$\text{Trigger}_i(t) = \mathbb{I}\Big(\hat{S}(t \mid \mathbf{x}_i) < \tau_{\text{seg}}\Big) \land \mathbb{I}\left(\frac{\partial \hat{h}(t \mid \mathbf{x}_i)}{\partial t} > 0\right)$$

The hazard slope is a central difference of 7-day smoothed hazards $\hat h(t)\approx[\ln\hat S(t-w/2)-\ln\hat S(t+w/2)]/w$.

$$\Delta \hat{S}_i(t) \cdot \widehat{\text{pLTV}}_i^{\text{margin}} > C_{\text{incentive}}(a_i) + \hat{S}(t \mid \mathbf{x}_i) \cdot C_{\text{cannibalization}}(a_i)$$

**Action effect model.** An action $a$ multiplies the hazard by $m_a<1$ (proportional-hazards intervention), so
$$\hat S(t\mid\mathbf x,\mathrm{do}(a))=\hat S(t\mid\mathbf x)^{m_a},\qquad \Delta\hat S_i(t)=\hat S^{m_a}-\hat S.$$

$$\Delta \mathbb{E}[T_i \mid a_i] = \int_0^{T_{\max}} \Big(\hat{S}(u \mid \mathbf{x}_i, \text{do}(a_i)) - \hat{S}(u \mid \mathbf{x}_i, \text{do}(0))\Big)\,du$$

**Ground-truth validation.** The generator draws $T_i$ from a Weibull-PH model, $S(t\mid x_i)=\exp\{-(t/\eta)^{k_i}e^{\mathrm{lp}_i}\}$, and a *heterogeneous* true effect $m_a^{\mathrm{sens}_i}$. The policy simulator integrates the true counterfactual curves, so reported tenure lift / margin are computed against ground truth, not against the model's own beliefs. **Caveat:** offer effects ($m_a$) and costs in `config/config.yaml` are assumptions; results are simulation evidence only.

## 7. Quadrants

| Quadrant | Rule |
|---|---|
| SURE_THING | $\hat S\ge0.80$ |
| LOST_CAUSE | $\hat S<0.25$ and ($\widehat{pLTV}<\max_a C_{inc}(a)$ or no offer passes the margin guardrail) |
| PROACTIVE_SAVE | not the above, $\hat S<\tau_{seg}$, $\partial_t\hat h>0$, and some offer passes the guardrail (best = max net margin) |
| WATCHLIST | everything else (monitor daily) |
