from __future__ import annotations

import pandas as pd


def fit_mixedlm(
    df: pd.DataFrame,
    *,
    formula: str,
    group_col: str,
    vc_formula: dict[str, str] | None = None,
) -> pd.DataFrame:
    try:
        import statsmodels.formula.api as smf
    except Exception as exc:
        raise RuntimeError("statsmodels is required for mixed-effects regression") from exc

    model = smf.mixedlm(formula, data=df, groups=df[group_col], vc_formula=vc_formula)
    result = model.fit(reml=False)

    out = pd.DataFrame(
        {
            "term": result.params.index,
            "coef": result.params.values,
            "stderr": result.bse.values,
            "pvalue": result.pvalues.values,
        }
    )
    return out
