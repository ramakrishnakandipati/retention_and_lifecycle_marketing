# Mathematical Formulation

Notation: customer $i$, first order at $T_0$, vocabulary $\mathcal V$ of $V=20$ action tokens (index 0 = PAD).

## 1. Temporal windows and leakage-free target
$$\mathcal W_{obs}=[T_0,\,T_0+\Delta t],\ \Delta t=48\text{h};\qquad \mathcal W_{target}=(T_0+\Delta t,\,T_0+60\text{d}]$$
$$Y_i=\mathbb I\!\left(\exists\,o_{i,2}:\ t(o_{i,2})\in\mathcal W_{target}\right)$$
Orders inside $\mathcal W_{obs}$ or after $T_0+60$d never set $Y_i=1$. Every model input is computed from $\mathcal W_{obs}$ only (`apply_obs_cutoff`); an app install after $T_0+48$h is hidden.

## 2. Markov baseline (GPU)
$$\hat P_{uv}=\frac{N_{uv}+\alpha}{\sum_{w\in\mathcal V}(N_{uw}+\alpha)},\qquad \mathcal L_{Markov}(S_{1:L})=\frac1{L-1}\sum_{t=1}^{L-1}\log\hat P_{S_t,S_{t+1}}$$
The 2nd-order chain conditions on $(S_{t-1},S_t)$: $\hat P_{(u,w)v}=\frac{N_{uwv}+\alpha}{\sum_{x}(N_{uwx}+\alpha)}$. Counts use `index_put_(accumulate=True)` on CUDA. PAD is excluded from $\mathcal V$.

## 3. SASRec causal Transformer
$$\mathbf E_t=\mathbf e_{s_t}+\mathbf p_t\in\mathbb R^d,\qquad \mathrm{Attn}(Q,K,V)=\mathrm{softmax}\!\Big(\tfrac{QK^\top}{\sqrt{d_k}}+M\Big)V,\quad M_{jk}=-\infty\cdot\mathbb I(k>j)$$
$$\mathcal L_{seq}=-\sum_{t=1}^{L-1}\log\hat p(s_{t+1}\mid s_{\le t}),\qquad \mathbf z_i^{seq}=\frac{\sum_t m_t\,\mathbf h_t}{\sum_t m_t}\in\mathbb R^{32}$$
Trained label-free on the train cohort under bf16 autocast. Padding is on the right, so causal attention never reads PAD.

## 4. Hybrid GBDT scoring and calibration
$$\mathbf x_i=[\mathbf x_i^{tab}\parallel\mathbf x_i^{friction}\parallel\mathbf z_i^{seq}],\quad f(\mathbf x_i)=\sum_{m=1}^M\eta\,h_m(\mathbf x_i),\quad \hat p_i=\sigma(a\,f(\mathbf x_i)+b)$$
Platt scaling fits $(a,b)$ on a calibration cohort disjoint from train and test; isotonic regression replaces $\sigma(a f+b)$ by a monotone $g(f)$. The Markov scores $\mathcal L_{Markov}^{(1)},\mathcal L_{Markov}^{(2)}$ are appended to $\mathbf x_i$.

## 5. Expected Calibration Error
$$\mathrm{ECE}=\sum_{b=1}^B\frac{|B_b|}{N}\,\big|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)\big|$$
with $B=10$ equal-mass bins. Also reported: Brier $=\frac1N\sum_i(\hat p_i-Y_i)^2$, decile lift $\overline Y_d/\overline Y$, PSI $=\sum_k(a_k-e_k)\ln(a_k/e_k)$.

## 6. TreeSHAP and friction index
$$f(\mathbf x_i)=\phi_0+\sum_{j=1}^D\phi_{i,j},\qquad \Phi_i^{friction}=\sum_{j\in\mathcal F_{friction}}\max(0,-\phi_{i,j})$$
$\phi$ is in log-odds; $\mathcal F_{friction}$ = SLA delta/ratio/z-score, late flag, issue flag, support contacts, tracking lookups (`FEATURE_META`). Additivity is verified to $<10^{-5}$.

## 7. Margin-aware activation
$$\hat p_i(a)=\hat p_i(0)\,(1+\lambda_a),\qquad
\mathbb E[\Delta CM_i(a)]=\big(\hat p_i(a)-\hat p_i(0)\big)\,m_i\,\mathrm{pLTV}_i-c_{incentive}(a)-c_{channel}(a)+s(a)$$
$$a^*\in\{\text{Suppress\_Discount},\text{Replenishment\_Nudge},\text{Service\_Recovery},\text{Low\_Cost\_Cadence}\}$$
$s(a)$ is the discount subsidy avoided (non-zero only for Suppress_Discount). $\lambda_a$ are **assumed** relative lifts (config); the data has no counterfactual. The router picks $a$ from the quadrant of $(\hat p_i\gtrless\tau_p,\ \Phi_i\gtrless\tau_\Phi)$; if $\mathbb E[\Delta CM_i(a)]\le\gamma$ it falls back to Low_Cost_Cadence, then No_Action.

## 8. A/B holdout sizing
$$n=\frac{2\,(z_{1-\alpha/2}+z_{1-\beta})^2\,\bar p(1-\bar p)}{(p_1-p_0)^2}\ \text{per arm},\quad p_1=p_0(1+\text{lift})$$
