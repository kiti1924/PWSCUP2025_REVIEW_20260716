import numpy as np
import pandas as pd
import itertools
import statsmodels.formula.api as smf
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import mean_squared_error, r2_score

def aicc(aic: float, n: int, k: int) -> float:
    if n - k - 1 <= 0:
        return np.inf
    return aic + (2 * k * (k + 1)) / (n - k - 1)

def build_levels_map(df: pd.DataFrame, cat_cols: set[str]) -> dict[str, list]:
    levels_map = {}
    for col in cat_cols:
        if col not in df.columns:
            continue
        vals = df[col].dropna()
        if vals.dtype == object:
            vals = vals[vals != "NA"]
        levels_map[col] = list(pd.unique(vals))
    return levels_map

def build_term(var: str, cat_cols: set[str], levels_map=None) -> str:
    if var in cat_cols:
        if levels_map and var in levels_map:
            return f"C({var}, levels={repr(levels_map[var])})"
        return f"C({var})"
    return var

def build_interaction(a: str, b: str, cat_cols: set[str], levels_map=None) -> str:
    ta = build_term(a, cat_cols, levels_map)
    tb = build_term(b, cat_cols, levels_map)
    return f"{ta}:{tb}"

def loocv_metrics_formula(df: pd.DataFrame, formula: str):
    loo = LeaveOneOut()
    idx = df.index.to_numpy()
    y_name = formula.split("~")[0].strip()
    y_true, y_pred = [], []

    for tr, te in loo.split(idx):
        dtr = df.loc[idx[tr]]
        dte = df.loc[idx[te]]
        model = smf.ols(formula, data=dtr).fit(cov_type="HC3")
        pred = float(model.predict(dte).iloc[0])
        y_true.append(float(dte[y_name].iloc[0]))
        y_pred.append(pred)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return {
        "loocv_r2": r2_score(y_true, y_pred),
        "loocv_mse": mean_squared_error(y_true, y_pred),
        "loocv_rmse": np.sqrt(mean_squared_error(y_true, y_pred)),
    }

def enumerate_models_with_interactions(candidates: list[str], max_main: int | None = None, max_interactions: int = 1):
    if max_main is None:
        max_main = len(candidates)
    models = []
    for k in range(1, max_main + 1):
        for main_subset in itertools.combinations(candidates, k):
            main_subset = list(main_subset)
            pairs = list(itertools.combinations(main_subset, 2))
            models.append((main_subset, []))
            for r in range(1, min(max_interactions, len(pairs)) + 1):
                for inter_subset in itertools.combinations(pairs, r):
                    models.append((main_subset, list(inter_subset)))

    uniq = {}
    for main, inter in models:
        key = (tuple(sorted(main)), tuple(sorted(tuple(sorted(p)) for p in inter)))
        uniq[key] = (main, inter)
    return list(uniq.values())

def best_models(df: pd.DataFrame, y: str, candidates: list[str], cat_cols: list[str] | None = None, max_main: int | None = None, max_interactions: int = 1, levels_map: dict[str, list] | None = None):
    cat_cols = set(cat_cols or [])
    use_cols = [y] + candidates
    # Warning: dropping NA across all candidates is necessary for valid AIC comparison across nested models,
    # but may significantly reduce sample size if some candidates have many missing values.
    d = df[use_cols].dropna().copy()
    n = len(d)

    if n < 3:
        raise ValueError(f"Insufficient data after dropping NAs (n={n})")

    if levels_map is None:
        levels_map = build_levels_map(d, cat_cols)

    rows = []
    model_specs = enumerate_models_with_interactions(candidates=candidates, max_main=max_main, max_interactions=max_interactions)

    for main_subset, inter_pairs in model_specs:
        main_terms = [build_term(v, cat_cols, levels_map) for v in main_subset]
        inter_terms = [build_interaction(a, b, cat_cols, levels_map) for a, b in inter_pairs]
        formula = f"{y} ~ " + " + ".join(main_terms + inter_terms)
        res = smf.ols(formula, data=d).fit(cov_type="HC3")
        # AICc counts regression coefficients (including the intercept) and
        # the estimated residual variance.
        k = int(res.df_model) + 2
        cv = loocv_metrics_formula(d, formula)

        rows.append({
            "main": "+".join(main_subset),
            "inter": "+".join([f"{a}:{b}" for a, b in inter_pairs]),
            "k_main": len(main_subset),
            "k_inter": len(inter_pairs),
            "n": n,
            "AIC": res.aic,
            "AICc": aicc(res.aic, n, k),
            "BIC": res.bic,
            "R2_in": res.rsquared,
            **cv,
            "formula": formula
        })

    out = pd.DataFrame(rows).sort_values(["AICc", "loocv_mse", "BIC"]).reset_index(drop=True)
    return out

def fit_ols_model(df, target_col, categorical_cols=None, numeric_cols=None, interactions=None):
    categorical_cols = categorical_cols or []
    numeric_cols = numeric_cols or []
    interactions = interactions or []

    d = df.copy()
    d[target_col] = pd.to_numeric(d[target_col], errors="coerce")
    d = d.dropna(subset=[target_col])

    for col in numeric_cols:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    if numeric_cols:
        d = d.dropna(subset=numeric_cols)

    terms = []
    terms.extend([f"C({col})" for col in categorical_cols])
    terms.extend(numeric_cols)

    cat_cols_set = set(categorical_cols)
    for interaction in interactions:
        parts = [p.strip() for p in interaction.split("*")]
        # Fix: only apply C() if the part is in categorical_cols
        interaction_term = " : ".join([f"C({p})" if p in cat_cols_set else p for p in parts])
        terms.append(interaction_term)

    if not terms:
        raise ValueError("No predictors specified.")

    formula = f"{target_col} ~ " + " + ".join(terms)
    model = smf.ols(formula, data=d)
    results = model.fit()

    print("OLS Regression")
    print(f"Formula: {formula}")
    print(f"N = {len(d)}")
    print(results.summary())

    return results, d, formula
