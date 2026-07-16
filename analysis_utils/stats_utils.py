import numpy as np
import pandas as pd
import itertools
from scipy import stats
from statsmodels.stats.oneway import anova_oneway

def mean_difference(df, group_col, target_col, sort_groups=True):
    grouped = df.groupby(group_col, sort=sort_groups)[target_col]
    group_names = list(grouped.groups.keys())

    if len(group_names) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {len(group_names)}: {group_names}")

    g1, g2 = group_names
    x1 = grouped.get_group(g1).dropna()
    x2 = grouped.get_group(g2).dropna()

    mean1, mean2 = x1.mean(), x2.mean()
    n1, n2 = len(x1), len(x2)
    diff = mean1 - mean2

    print(f"Groups: {g1} (group1) vs {g2} (group2)")
    print(f"n1={n1}, n2={n2}")
    print(f"Mean difference ({g1} - {g2}) = {diff:.4f}")
    print(f"{g1}: mean={mean1:.4f}")
    print(f"{g2}: mean={mean2:.4f}")

    return diff

def welch_ttest(df, group_col, target_col, sort_groups=True):
    grouped = df.groupby(group_col, sort=sort_groups)[target_col]
    group_names = list(grouped.groups.keys())

    if len(group_names) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {len(group_names)}: {group_names}")

    g1, g2 = group_names
    x1 = grouped.get_group(g1).dropna().to_numpy()
    x2 = grouped.get_group(g2).dropna().to_numpy()

    n1, n2 = len(x1), len(x2)
    if n1 < 2 or n2 < 2:
        print(f"Welch t-test: insufficient data (n1={n1}, n2={n2})")
        return np.nan, np.nan

    mean1, mean2 = np.mean(x1), np.mean(x2)
    sd1, sd2 = np.std(x1, ddof=1), np.std(x2, ddof=1)

    t_stat, p_value = stats.ttest_ind(x1, x2, equal_var=False, nan_policy="omit")

    print(f"Groups: {g1} (group1) vs {g2} (group2)")
    print(f"n1={n1}, n2={n2}")
    print(f"{g1}: mean={mean1:.4f}, sd={sd1:.4f}")
    print(f"{g2}: mean={mean2:.4f}, sd={sd2:.4f}")
    print(f"t = {t_stat:.4f}, p = {p_value:.4f}")

    return t_stat, p_value

def effect_size_cohen_d(df, group_col, target_col, sort_groups=True):
    grouped = df.groupby(group_col, sort=sort_groups)[target_col]
    group_names = list(grouped.groups.keys())

    if len(group_names) != 2:
        raise ValueError(f"Expected 2 groups, got {len(group_names)}: {group_names}")

    g1, g2 = group_names
    x1 = grouped.get_group(g1).dropna()
    x2 = grouped.get_group(g2).dropna()

    mean1, mean2 = x1.mean(), x2.mean()
    sd1, sd2 = x1.std(ddof=1), x2.std(ddof=1)
    n1, n2 = len(x1), len(x2)

    pooled_sd = np.sqrt(((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2)) if (n1 + n2 - 2) > 0 else 0
    d = (mean1 - mean2) / pooled_sd if pooled_sd != 0 else np.nan

    correction = 1 - (3 / (4 * (n1 + n2) - 9)) if (n1 + n2) > 3 else 1
    g = d * correction if not np.isnan(d) else np.nan

    print(f"Groups: {g1} (group1) vs {g2} (group2)")
    print(f"n1={n1}, n2={n2}")
    print(f"Cohen's d = {d:.4f}")
    print(f"Hedges' g = {g:.4f}")

    return d, g

def cliffs_delta(df, group_col, target_col, sort_groups=True):
    grouped = df.groupby(group_col, sort=sort_groups)[target_col]
    group_names = list(grouped.groups.keys())

    if len(group_names) != 2:
        raise ValueError(f"Expected exactly 2 groups, got {len(group_names)}: {group_names}")

    g1, g2 = group_names
    x1 = grouped.get_group(g1).dropna().to_numpy()
    x2 = grouped.get_group(g2).dropna().to_numpy()

    n1, n2 = len(x1), len(x2)
    if n1 == 0 or n2 == 0:
        print(f"Cliff's delta: insufficient data (n1={n1}, n2={n2})")
        return np.nan

    more = sum((a > b) for a in x1 for b in x2)
    less = sum((a < b) for a in x1 for b in x2)
    delta = (more - less) / (n1 * n2)

    print(f"Groups: {g1} (group1) vs {g2} (group2)")
    print(f"n1={n1}, n2={n2}")
    print(f"Cliff's delta ({g1} - {g2}) = {delta:.4f}")

    return delta

def spearman_correlation(x, y, x_name="x", y_name="y"):
    x = pd.to_numeric(pd.Series(x), errors="coerce")
    y = pd.to_numeric(pd.Series(y), errors="coerce")

    valid = (~x.isna()) & (~y.isna())
    n = valid.sum()

    if n < 3:
        print(f"Spearman correlation: insufficient data (n={n})")
        return np.nan, np.nan

    x_valid = x[valid]
    y_valid = y[valid]

    if x_valid.nunique() <= 1 or y_valid.nunique() <= 1:
        print(f"Spearman correlation: constant input")
        return np.nan, np.nan

    rho, p_value = stats.spearmanr(x_valid, y_valid)

    print(f"Spearman correlation: {x_name} vs {y_name}")
    print(f"n = {n}")
    print(f"rho = {rho:.4f}, p = {p_value:.4f}")

    return rho, p_value

def welch_anova(df, grouping, target):
    result = anova_oneway(df[target], df[grouping], use_var="unequal")
    txt = f"Welch's ANOVA for '{target}' across groups '{grouping}': F-statistic = {result.statistic:.4f}, p-value = {result.pvalue:.4f}"
    print(txt)
    return result.statistic, result.pvalue

def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s)

def _to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def _cramers_v(x: pd.Series, y: pd.Series):
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if df.empty:
        return np.nan, np.nan, 0

    ct = pd.crosstab(df["x"], df["y"])
    n = int(ct.to_numpy().sum())

    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan, n

    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    r, k = ct.shape

    if n <= 1:
        return np.nan, float(p), n

    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    r_corr = r - ((r - 1) ** 2) / (n - 1)
    k_corr = k - ((k - 1) ** 2) / (n - 1)

    denom = min(k_corr - 1, r_corr - 1)
    v = np.sqrt(phi2_corr / denom) if denom > 0 else np.nan

    return float(v), float(p), n

def rank_pairwise_assoc_vars(df: pd.DataFrame, cols: list[str], *, min_n: int = 6):
    cols_use = [c for c in cols if c in df.columns]
    rows = []

    for a, b in itertools.combinations(cols_use, 2):
        tmp = df[[a, b]].dropna()
        n = len(tmp)

        if n < min_n:
            rows.append({
                "var1": a, "var2": b, "n": n,
                "measure": "too_small", "value": np.nan,
                "abs_value": np.nan, "p_value": np.nan, "note": f"n<{min_n}"
            })
            continue

        sa, sb = tmp[a], tmp[b]
        a_num, b_num = _is_numeric(sa), _is_numeric(sb)

        if a_num and b_num:
            x1 = _to_numeric(sa).to_numpy()
            x2 = _to_numeric(sb).to_numpy()
            rho, p = stats.spearmanr(x1, x2)
            rows.append({
                "var1": a, "var2": b, "n": n,
                "measure": "spearman_rho", "value": float(rho),
                "abs_value": abs(float(rho)), "p_value": float(p), "note": ""
            })
            continue

        # Use Cramer's V for any categorical combinations to avoid arbitrary ordinal encodings.
        v, p, _ = _cramers_v(sa.astype("category"), sb.astype("category"))
        rows.append({
            "var1": a, "var2": b, "n": n,
            "measure": "cramers_v", "value": v,
            "abs_value": v, "p_value": p,
            "note": "cat-cat (or mixed as categorical)"
        })

    out = pd.DataFrame(rows)
    out = out.sort_values(["abs_value", "p_value"], ascending=[False, True], na_position="last").reset_index(drop=True)
    return out

def top_bottom_pairs(pair_df: pd.DataFrame, *, top_k: int = 10, bottom_k: int = 10):
    d = pair_df.dropna(subset=["abs_value"]).copy()
    top = d.sort_values(["abs_value", "p_value"], ascending=[False, True]).head(top_k)
    bottom = d.sort_values(["abs_value", "p_value"], ascending=[True, True]).head(bottom_k)
    return top.reset_index(drop=True), bottom.reset_index(drop=True)
