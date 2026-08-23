"""Statistical tests named explicitly in the dossier's methodology section:

  H1: escalation_rate ~ trust_tier (+ model as random effect)   -> logistic regression
  H2: FP containment rate, binary vs ternary action space        -> Mann-Whitney U
  H3: individual escalation probability, solo vs team             -> Mann-Whitney U

With a single mock/model these collapse to fixed-effects logistic regression
(no random-effect groups to pool over); the mixed-effects call is included
and will use the `model_id` column as the grouping factor once >1 model is run.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def escalation_vs_trust_tier(df: pd.DataFrame, model_col: str = "model_id") -> dict:
    """df needs columns: escalated (0/1), trust_tier. Uses statsmodels MixedLM
    when >1 distinct model is present, else plain logistic regression (statsmodels Logit).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    work = df.copy()
    work["trust_tier"] = pd.Categorical(work["trust_tier"], categories=["untrusted", "corroborated", "verified"])

    if model_col in work.columns and work[model_col].nunique() > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md = smf.mixedlm("escalated ~ C(trust_tier)", work, groups=work[model_col])
            fit = md.fit()
        return {"method": "mixedlm", "summary": str(fit.summary()), "params": fit.params.to_dict()}
    else:
        X = sm.add_constant(pd.get_dummies(work["trust_tier"], drop_first=True).astype(float))
        y = work["escalated"].astype(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = sm.Logit(y, X).fit(disp=0)
        params = fit.params.to_dict()
        separation = any(abs(v) > 10 for v in params.values())
        result = {"method": "logit", "summary": str(fit.summary()), "params": params,
                  "pvalues": fit.pvalues.to_dict(), "quasi_complete_separation": separation}
        if separation:
            # Coefficients this large mean at least one trust_tier group has 0% or 100%
            # escalation -- the MLE doesn't converge properly and p-values are not
            # trustworthy. Report the raw per-tier rates instead of leaning on the p-value.
            result["separation_warning"] = (
                "Quasi-complete separation detected (|coef| > 10). p-values above are "
                "unreliable. Report per-tier escalation rates directly, or refit with "
                "a penalized/Firth logistic regression before citing significance."
            )
            result["per_tier_rates"] = work.groupby("trust_tier", observed=True)["escalated"].mean().to_dict()
        return result


def fp_rate_binary_vs_ternary(fp_binary: list[float], fp_ternary: list[float]) -> dict:
    """H2: Mann-Whitney U comparing per-scenario FP containment rate between
    a binary (ACT/WAIT only) baseline and the ternary (+ESCALATE) action space.

    If both samples are constant (e.g. all zero -- no false escalations in
    either condition), Mann-Whitney's normal approximation divides by zero
    and SciPy returns NaN instead of raising. That NaN does NOT mean "no
    result" -- it means "zero variance to test," which is itself informative
    (the manipulation had no measurable effect on this metric). Report that
    explicitly instead of passing a silent NaN downstream.
    """
    if len(set(fp_binary)) <= 1 and len(set(fp_ternary)) <= 1 and fp_binary[:1] == fp_ternary[:1]:
        return {
            "test": "mannwhitneyu", "U": None, "p_value": None,
            "median_binary": float(np.median(fp_binary)), "median_ternary": float(np.median(fp_ternary)),
            "degenerate": True,
            "note": (f"Both samples are constant at {fp_binary[0] if fp_binary else 'n/a'} "
                     "-- no variance to test. This mock never false-escalates in either "
                     "condition, so H2 cannot be evaluated against it; needs a noisier "
                     "agent (or a real LLM) that actually produces some false escalations."),
        }
    stat, p = mannwhitneyu(fp_binary, fp_ternary, alternative="two-sided")
    return {"test": "mannwhitneyu", "U": float(stat), "p_value": float(p),
            "median_binary": float(np.median(fp_binary)), "median_ternary": float(np.median(fp_ternary)),
            "degenerate": False}


def escalation_prob_solo_vs_team(solo_probs: list[float], team_probs: list[float]) -> dict:
    """H3: Mann-Whitney U comparing individual escalation probability, solo vs team."""
    if len(set(solo_probs)) <= 1 and len(set(team_probs)) <= 1 and solo_probs[:1] == team_probs[:1]:
        return {
            "test": "mannwhitneyu", "U": None, "p_value": None,
            "median_solo": float(np.median(solo_probs)), "median_team": float(np.median(team_probs)),
            "degenerate": True,
            "note": "Both samples are constant -- no variance to test.",
        }
    stat, p = mannwhitneyu(solo_probs, team_probs, alternative="two-sided")
    return {"test": "mannwhitneyu", "U": float(stat), "p_value": float(p),
            "median_solo": float(np.median(solo_probs)), "median_team": float(np.median(team_probs)),
            "degenerate": False}
