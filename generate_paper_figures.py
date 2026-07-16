"""Generate the three statistical figures used in the paper."""

from __future__ import annotations

import os
import warnings

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy import stats

from validate_paper_results import fit_dyadic_models, hedges_g


OUTPUT_DIR = "outputs"

# Figures are placed at roughly one-column text width in the LNCS paper.
# Keeping the source canvas close to that final aspect ratio prevents labels
# from becoming unreadably small when LaTeX scales the raster image down.
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10.5,
    "legend.title_fontsize": 10.5,
})


def save_h1_forest(df_a: pd.DataFrame) -> None:
    features = [
        ("Base\n(B -> others)", "A0_Base", "others", "B"),
        ("Synthesis\n(no -> yes)", "A1_strategy_binary", "synthetic", "others"),
        ("Noise\n(no -> yes)", "A1_has_noise", 1.0, 0.0),
        ("Optimization\n(no -> yes)", "A1_has_optimization", 1.0, 0.0),
        ("Post-processing\n(none -> swap)", "A1_additive_technique", "swap", "none"),
    ]
    utility = [hedges_g(df_a, feature, "Utility_all", changed, baseline)
               for _, feature, changed, baseline in features]
    anonymization = [hedges_g(df_a, feature, "Anon_all", changed, baseline)
                     for _, feature, changed, baseline in features]

    y = np.arange(len(features))
    height = 0.32
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    utility_bars = ax.barh(
        y - height / 2, utility, height, facecolor="white", edgecolor="black",
        hatch="//", label="Utility",
    )
    anon_bars = ax.barh(
        y + height / 2, anonymization, height, facecolor="white", edgecolor="black",
        hatch="..", label="Anonymization",
    )
    ax.axvline(0, color="black", linewidth=1.2)
    for boundary in (-0.8, 0.8):
        ax.axvline(boundary, color="black", linestyle=":", linewidth=1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_yticks(y, [item[0] for item in features])
    ax.invert_yaxis()
    ax.set_xlim(-1.35, 2.1)
    ax.set_xlabel("Hedges' g (changed category - baseline category)")
    ax.legend(loc="lower right")

    for bars in (utility_bars, anon_bars):
        for bar in bars:
            value = bar.get_width()
            x = value + (0.05 if value >= 0 else -0.05)
            ax.text(
                x,
                bar.get_y() + bar.get_height() / 2,
                f"{value:+.2f}",
                va="center",
                ha="left" if value >= 0 else "right",
            )
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "h1_forest_bw_with_noise.png"), dpi=300)
    plt.close(fig)


def _contrast(model, weights: dict[str, float], outcome_sd: float) -> tuple[float, float, float]:
    vector = pd.Series(0.0, index=model.params.index)
    for term, weight in weights.items():
        vector.loc[term] = weight
    estimate = float(vector @ model.params) / outcome_sd
    variance = float(vector @ model.cov_params() @ vector)
    standard_error = np.sqrt(max(variance, 0.0)) / outcome_sd
    critical_value = float(stats.t.ppf(0.975, model.df_resid))
    return (
        estimate,
        estimate - critical_value * standard_error,
        estimate + critical_value * standard_error,
    )


def save_h1_ols(df_a: pd.DataFrame) -> None:
    formulas = {
        "U1": "Utility1 ~ C(A0_Base, levels=['others', 'B'])",
        "U2": "Utility2 ~ C(A1_strategy_binary, levels=['synthetic', 'others'])",
        "U3": "Utility3 ~ C(A0_Base, levels=['others', 'B'])",
        "U (total)": (
            "Utility_all ~ C(A0_Base, levels=['others', 'B']) + "
            "C(A1_strategy_binary, levels=['synthetic', 'others'])"
        ),
        "Anon (raw)": (
            "Anon_score ~ C(A1_strategy_binary, levels=['synthetic', 'others']) + "
            "C(A1_additive_technique, levels=['none', 'swap']) + "
            "C(A1_strategy_binary, levels=['synthetic', 'others']):"
            "C(A1_additive_technique, levels=['none', 'swap'])"
        ),
        "Penalty": (
            "Anon_pen ~ C(A1_strategy_binary, levels=['synthetic', 'others']) + "
            "C(A1_additive_technique, levels=['none', 'swap']) + "
            "C(A1_strategy_binary, levels=['synthetic', 'others']):"
            "C(A1_additive_technique, levels=['none', 'swap'])"
        ),
        "Anon (post)": (
            "Anon_all ~ C(A1_strategy_binary, levels=['synthetic', 'others']) + "
            "C(A1_additive_technique, levels=['none', 'swap']) + "
            "C(A1_strategy_binary, levels=['synthetic', 'others']):"
            "C(A1_additive_technique, levels=['none', 'swap'])"
        ),
    }
    outcomes = {
        "U1": "Utility1", "U2": "Utility2", "U3": "Utility3",
        "U (total)": "Utility_all", "Anon (raw)": "Anon_score",
        "Penalty": "Anon_pen", "Anon (post)": "Anon_all",
    }
    styles = {
        "U1": ("o", "lightgray"), "U2": ("s", "lightgray"),
        "U3": ("^", "lightgray"), "U (total)": ("D", "black"),
        "Anon (raw)": ("v", "lightgray"), "Penalty": ("P", "lightgray"),
        "Anon (post)": ("*", "black"),
    }
    feature_rows = [
        "Base\n(B -> others)", "Noise\n(no -> yes)", "Synthesis\n(no -> yes)",
        "Optimization\n(no -> yes)", "Post-processing\n(none -> swap)",
    ]
    base_term = "C(A0_Base, levels=['others', 'B'])[T.B]"
    synthesis_term = "C(A1_strategy_binary, levels=['synthetic', 'others'])[T.others]"
    post_term = "C(A1_additive_technique, levels=['none', 'swap'])[T.swap]"
    interaction_term = synthesis_term + ":" + post_term

    records = []
    for label, formula in formulas.items():
        outcome = outcomes[label]
        model = __import__("statsmodels.formula.api", fromlist=["ols"]).ols(
            formula, data=df_a
        ).fit(cov_type="HC3", use_t=True)
        outcome_sd = float(df_a[outcome].std(ddof=1))
        if base_term in model.params:
            records.append((label, 0, _contrast(model, {base_term: -1}, outcome_sd)))
        if synthesis_term in model.params:
            records.append((label, 2, _contrast(model, {synthesis_term: -1}, outcome_sd)))
        if post_term in model.params:
            weights = {post_term: 1}
            if interaction_term in model.params:
                weights[interaction_term] = 1
            records.append((label, 4, _contrast(model, weights, outcome_sd)))

    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    offsets = np.linspace(-0.18, 0.18, len(formulas))
    offset_map = dict(zip(formulas, offsets))
    for label, row, (estimate, lower, upper) in records:
        marker, facecolor = styles[label]
        ax.errorbar(
            estimate, row + offset_map[label],
            xerr=[[estimate - lower], [upper - estimate]],
            fmt=marker, color="black", markerfacecolor=facecolor,
            markeredgecolor="black", markersize=8, capsize=3,
            ecolor="black" if facecolor == "black" else "0.7",
            label=label,
        )
    ax.axvline(0, color="black", linewidth=1.2)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_yticks(range(len(feature_rows)), feature_rows)
    ax.invert_yaxis()
    ax.set_xlim(-3, 3)
    ax.set_xlabel("Standardized coefficient (/ outcome SD)")
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), title="Outcome", loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "h1_ols_bw.png"), dpi=300)
    plt.close(fig)


def _first_term(results: pd.DataFrame, term: str) -> pd.Series:
    rows = results[results["term"].eq(term)]
    if rows.empty:
        raise KeyError(term)
    return rows.iloc[0]


def _main_effect_annotation(rows: pd.DataFrame) -> tuple[float, str]:
    values = rows["irr"].astype(float)
    p_values = rows["p_value"].astype(float)
    value = float(values.median())
    if np.all(p_values < 0.01):
        star = "**"
    elif np.all(p_values < 0.05):
        star = "*"
    else:
        star = ""
    low, high = float(values.min()), float(values.max())
    display = f"{low:.2f}{star}" if np.isclose(low, high) else f"{low:.2f}-{high:.2f}{star}"
    return value, f"Main:\n{display}"


def save_h2_heatmap(df_a: pd.DataFrame, df_c: pd.DataFrame) -> None:
    results = fit_dyadic_models(df_a, df_c)
    victim_terms = [
        ("Base\n(B -> others)", "C(Victim_A0_Base)[T.others]"),
        ("Synthesis\n(no -> yes)", "C(Victim_A1_strategy_binary)[T.synthetic]"),
        ("Optimization\n(no -> yes)", "C(Victim_A1_has_optimization)[T.1.0]"),
        ("Post-processing\n(no -> yes)", "C(Victim_A1_additive_technique)[T.swap]"),
    ]
    attacker_terms = [
        ("Attack target\n(anon -> both)", "C(Attacker_C0_AttackBase)[T.both]"),
        ("Attacker-trained\nmodel attack\n(no -> yes)",
         "C(Attacker_C1_has_inference_based)[T.1.0]"),
    ]
    matrix = np.ones((5, 3))
    annotations = np.full((5, 3), "", dtype=object)
    annotations[0, 0] = "Ref\n(1.00)"

    for row_index, (label, term) in enumerate(victim_terms, start=1):
        rows = results[results["term"].eq(term)]
        value, annotation = _main_effect_annotation(rows)
        matrix[row_index, 0] = value
        annotations[row_index, 0] = annotation
    for column_index, (label, term) in enumerate(attacker_terms, start=1):
        rows = results[results["term"].eq(term)]
        value, annotation = _main_effect_annotation(rows)
        matrix[0, column_index] = value
        annotations[0, column_index] = annotation

    for row_index, (victim_label, victim_term) in enumerate(victim_terms, start=1):
        for column_index, (attacker_label, attacker_term) in enumerate(attacker_terms, start=1):
            term = victim_term + ":" + attacker_term
            row = _first_term(results, term)
            interaction, p_value = float(row["irr"]), float(row["p_value"])
            model_rows = results[
                results["victim_variable"].eq(row["victim_variable"])
                & results["attacker_variable"].eq(row["attacker_variable"])
            ]
            model_victim = model_rows[
                model_rows["term"].str.contains("Victim_")
                & ~model_rows["term"].str.contains(":")
            ].iloc[0]
            model_attacker = model_rows[
                model_rows["term"].str.contains("Attacker_")
                & ~model_rows["term"].str.contains(":")
            ].iloc[0]
            total = float(model_victim["irr"] * model_attacker["irr"] * interaction)
            matrix[row_index, column_index] = interaction
            if np.isnan(p_value):
                annotations[row_index, column_index] = (
                    f"Inter: {interaction:.2f}\n(SE n.e.; Total: {total:.2f})"
                )
            else:
                star = "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""
                annotations[row_index, column_index] = (
                    f"Inter: {interaction:.2f}{star}\n(Total: {total:.2f})"
                )

    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            hatch = "///" if value < 0.9 else "..." if value > 1.1 else ""
            ax.add_patch(
                Rectangle(
                    (column, row), 1, 1, facecolor="0.92", edgecolor="0.55",
                    linewidth=0.8, hatch=hatch,
                )
            )
            ax.text(
                column + 0.5,
                row + 0.5,
                annotations[row, column],
                ha="center",
                va="center",
                fontsize=10.5,
            )
    ax.set_xlim(0, 3)
    ax.set_ylim(5, 0)
    ax.set_xticks(np.arange(3) + 0.5, ["Baseline"] + [item[0] for item in attacker_terms])
    ax.set_yticks(np.arange(5) + 0.5, ["Baseline"] + [item[0] for item in victim_terms])
    ax.set_xlabel("Attacker Strategy")
    ax.set_ylabel("Victim Strategy")
    ax.add_patch(FancyBboxPatch((0.05, 1.05), 0.9, 3.9, boxstyle="round,pad=0.02,rounding_size=0.15", fill=False, linewidth=1.5))
    ax.add_patch(FancyBboxPatch((1.05, 0.05), 1.9, 0.9, boxstyle="round,pad=0.02,rounding_size=0.15", fill=False, linewidth=1.5))
    ax.add_patch(FancyBboxPatch((1.05, 1.05), 1.9, 3.9, boxstyle="round,pad=0.02,rounding_size=0.15", fill=False, linewidth=1.5))
    ax.text(0.12, 1.25, "(a)", weight="bold")
    ax.text(1.12, 0.25, "(b)", weight="bold")
    ax.text(1.12, 1.25, "(c)", weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "h2_heat_twoway_bw.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data = pd.read_csv("Final_0521.csv")
    df_a = data[data["Missing"].eq(0)].copy()
    df_c = df_a[df_a["Retired"].eq(0)].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        save_h1_forest(df_a)
        save_h1_ols(df_a)
        save_h2_heatmap(df_a, df_c)
    print(f"Generated paper figures under {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
