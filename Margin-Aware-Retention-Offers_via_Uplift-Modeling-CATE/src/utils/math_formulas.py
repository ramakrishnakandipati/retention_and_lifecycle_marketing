r"""Canonical LaTeX + plain-text definitions, single source of truth.

The README, the Flask ``/api/v1/methodology`` endpoint and the Streamlit
methodology tab all read from :data:`FORMULAS`, so they can never drift apart.

Notation: $R$ renewal indicator, $T$ treatment (offer), $M(x)$ gross margin per
renewal *before* the incentive, $C(x)$ incentive cost (discount x basket revenue),
$G(x)$ gross basket revenue, $Y = R\,(M - T\,C)$ net contribution margin.
"""
from __future__ import annotations

FORMULAS: dict[str, dict[str, str]] = {
    "cate_margin": {
        "title": "CATE on Net Contribution Margin",
        "latex": r"\tau_{\text{margin}}(x) = \mathbb{E}\left[Y_i(1) - Y_i(0) \mid X_i = x\right]",
        "text": "tau_margin(x) = E[Y(1) - Y(0) | X = x]",
    },
    "expected_net_lift": {
        "title": "Decomposed Expected Net Lift",
        "latex": (
            r"\text{ENL}(x) = \underbrace{\tau_R(x)\,\hat M(x)}_{\text{incremental gross profit}}"
            r" - \underbrace{\hat P(R{=}1 \mid T{=}1, x)\,C(x)}_{\text{incentive cost on all redeemers}},"
            r"\quad \hat P(R{=}1\mid T{=}1,x)=\hat P(R{=}1\mid T{=}0,x)+\tau_R(x)"
        ),
        "text": "ENL(x) = tau_R(x)*M(x) - [P0(x) + tau_R(x)]*C(x)",
    },
    "dragonnet_loss": {
        "title": "DragonNet Targeted Regularization Objective",
        "latex": (
            r"\mathcal{L}(\theta,\epsilon)=\frac1n\sum_{i=1}^{n}\Big[\ell_{\text{outcome}}\big(y_i,\hat Q(t_i,x_i;\theta)\big)"
            r"+\alpha\,\ell_{\text{BCE}}\big(t_i,\hat g(x_i;\theta)\big)"
            r"+\beta\,\ell_{\text{treg}}\Big(y_i,\;\hat Q(t_i,x_i;\theta)+\epsilon\Big(\frac{t_i}{\hat g(x_i)}-\frac{1-t_i}{1-\hat g(x_i)}\Big)\Big)\Big]"
        ),
        "text": "L = mean[ outcome(y,Q) + alpha*BCE(t,g) + beta*treg(y, Q + eps*(t/g - (1-t)/(1-g))) ]",
    },
    "dml_orthogonalization": {
        "title": "Causal Forest DML Orthogonalization (Robinson residualization)",
        "latex": (
            r"\tilde Y = Y - \hat m(X),\;\; \tilde T = T - \hat e(X),\qquad"
            r"\hat\tau(x)=\arg\min_{\tau}\sum_i \alpha_i(x)\,\big(\tilde Y_i-\tau\,\tilde T_i\big)^2"
        ),
        "text": "Y~ = Y - m(X); T~ = T - e(X); tau(x) = argmin sum_i alpha_i(x) (Y~_i - tau*T~_i)^2 (alpha = forest weights)",
    },
    "dr_ope": {
        "title": "Doubly Robust Off-Policy Evaluation",
        "latex": (
            r"\hat V_{\text{DR}}(\pi)=\frac1n\sum_{i=1}^{n}\Big[\hat\mu_{\pi(x_i)}(x_i)+"
            r"\frac{\mathbb{I}(T_i=\pi(x_i))}{\hat e(x_i)^{\pi(x_i)}\,(1-\hat e(x_i))^{1-\pi(x_i)}}\big(Y_i-\hat\mu_{T_i}(x_i)\big)\Big]"
        ),
        "text": "V_DR(pi) = mean[ mu_pi(x) + 1(T=pi)/P(T=pi|x) * (Y - mu_T(x)) ]",
    },
    "activation_rule": {
        "title": "Risk-Adjusted Activation Rule (LCB + Margin Floor)",
        "latex": (
            r"\pi^*(x)=\mathbb{I}\Big(\hat\tau_{\text{margin}}(x)>0\;\land\;\hat\tau_{\text{LCB},1-\alpha}(x)>\tau_{\min}"
            r"\;\land\;\big[\hat M(x)-C(x)\big]\ge\gamma_{\text{floor}}\,\hat G(x)\Big)"
        ),
        "text": "pi*(x) = 1[ tau_margin>0 AND tau_LCB>tau_min AND (M-C) >= gamma*G ]",
    },
    "margin_composition": {
        "title": "Net-margin CATE composed from the renewal CATE",
        "latex": (
            r"\tau_{\text{margin}}(x)=\tau_R(x)\,\big(M(x)-C(x)\big)-P(R{=}1\mid T{=}0,x)\,C(x)"
        ),
        "text": "tau_margin = tau_R*(M-C) - P0*C   (algebraically identical to ENL)",
    },
}

ASSUMPTIONS: dict[str, str] = {
    "Ignorability (unconfoundedness)": r"$(Y(0),Y(1)) \perp T \mid X$ — the historical discount rule used only observed features; the RCT cohort satisfies it by design.",
    "Positivity (overlap)": r"$0 < e(x) < 1$ for all $x$ — enforced by clipping propensities to $[0.05, 0.95]$.",
    "SUTVA": r"No interference between customers and a single, well-defined offer version (one discount depth per model).",
}

QUADRANTS: dict[str, str] = {
    "Persuadable": "tau_R >= persuadable_tau_r — offer changes the outcome for the better",
    "Sleeping Dog": "tau_R <= sleeping_dog_tau_r — offer reduces renewal probability",
    "Sure Thing": "tau_R in between and P(R=1|T=0) >= sure_thing_p0 — renews anyway; discount is pure cannibalization",
    "Lost Cause": "tau_R in between and low baseline renewal — offer does not move them",
}


def methodology_payload() -> dict:
    return {"formulas": FORMULAS, "assumptions": ASSUMPTIONS, "quadrants": QUADRANTS}
