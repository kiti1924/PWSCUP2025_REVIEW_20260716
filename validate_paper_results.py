"""Recompute and validate the headline results reported in the paper."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from analysis_utils.model_utils import best_models

warnings.filterwarnings("ignore", message="divide by zero encountered in divide", category=RuntimeWarning)


OFFICIAL_UTILITY = {
    1: 91.89, 2: 91.92, 3: 75.93, 4: 77.98, 5: 91.64, 6: 91.25,
    7: 74.09, 8: 91.18, 9: 81.04, 10: 91.93, 11: 84.54, 12: 78.21,
    13: 90.84, 14: 77.36, 15: 67.99, 16: 81.75, 17: 75.40,
    18: 91.55, 19: 70.95, 20: 94.67, 22: 84.41, 23: 66.36, 24: 69.59,
}


def assert_close(actual: float, expected: float, tolerance: float = 0.015) -> None:
    if not np.isclose(actual, expected, atol=tolerance, rtol=0):
        raise AssertionError(f"Expected {expected}, got {actual}")


def hedges_g(data: pd.DataFrame, feature: str, outcome: str, changed, baseline) -> float:
    changed_values = data.loc[data[feature].eq(changed), outcome].dropna().astype(float)
    baseline_values = data.loc[data[feature].eq(baseline), outcome].dropna().astype(float)
    n_changed, n_baseline = len(changed_values), len(baseline_values)
    pooled_sd = np.sqrt(
        (
            (n_changed - 1) * changed_values.var(ddof=1)
            + (n_baseline - 1) * baseline_values.var(ddof=1)
        )
        / (n_changed + n_baseline - 2)
    )
    correction = 1 - 3 / (4 * (n_changed + n_baseline) - 9)
    return float(correction * (changed_values.mean() - baseline_values.mean()) / pooled_sd)


def fit_dyadic_models(df_a: pd.DataFrame, df_c: pd.DataFrame) -> pd.DataFrame:
    attack_columns = [f"Attack{i:02d}" for i in range(1, 25)]
    victim_features = [
        "Team", "A0_Base", "A1_strategy_binary", "A1_has_optimization",
        "A1_additive_technique",
    ]
    attacker_features = [
        "Team", "C0_AttackBase", "C1_has_inference_based",
    ]

    victims = df_a[victim_features].rename(
        columns={name: f"Victim_{name}" for name in victim_features if name != "Team"}
    )
    attackers = df_c[attacker_features].rename(
        columns={name: f"Attacker_{name}" for name in attacker_features if name != "Team"}
    )
    dyadic = pd.melt(
        df_a,
        id_vars=["Team"],
        value_vars=attack_columns,
        var_name="Attacker_Col",
        value_name="Exposed_Records",
    )
    dyadic["Attacker_Team"] = dyadic["Attacker_Col"].str.replace("Attack", "").astype(int)
    dyadic = dyadic.rename(columns={"Team": "Victim_Team"})
    dyadic = dyadic.merge(victims, left_on="Victim_Team", right_on="Team").drop(columns="Team")
    dyadic = dyadic.merge(attackers, left_on="Attacker_Team", right_on="Team").drop(columns="Team")
    dyadic = dyadic[
        dyadic["Exposed_Records"].notna()
        & dyadic["Victim_Team"].ne(dyadic["Attacker_Team"])
    ].copy()

    victim_variables = [
        "Victim_A0_Base", "Victim_A1_strategy_binary",
        "Victim_A1_has_optimization", "Victim_A1_additive_technique",
    ]
    attacker_variables = ["Attacker_C0_AttackBase", "Attacker_C1_has_inference_based"]
    rows = []
    for victim_variable in victim_variables:
        for attacker_variable in attacker_variables:
            formula = f"Exposed_Records ~ C({victim_variable}) * C({attacker_variable})"
            columns = [
                "Exposed_Records", "Victim_Team", "Attacker_Team",
                victim_variable, attacker_variable,
            ]
            model_data = dyadic[columns].dropna().copy()
            groups = model_data[["Victim_Team", "Attacker_Team"]].astype(int)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                model = smf.negativebinomial(formula, model_data).fit(
                    cov_type="cluster",
                    cov_kwds={"groups": groups, "use_correction": True, "df_correction": True},
                    use_t=True,
                    disp=False,
                )
            for term in model.params.index:
                rows.append(
                    {
                        "victim_variable": victim_variable,
                        "attacker_variable": attacker_variable,
                        "term": term,
                        "irr": float(np.exp(model.params[term])),
                        "std_error": float(model.bse[term]),
                        "p_value": float(model.pvalues[term]),
                        "n": int(model.nobs),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    df = pd.read_csv("Final_0521.csv")
    df_a = df[df["Missing"].eq(0)].copy()
    df_c = df_a[df_a["Retired"].eq(0)].copy()

    if len(df) != 24 or df["Team"].nunique() != 24 or len(df_a) != 20 or len(df_c) != 19:
        raise AssertionError("Unexpected analysis populations")

    for team, expected in OFFICIAL_UTILITY.items():
        actual = float(df.loc[df["Team"].eq(team), "Utility_all"].iloc[0])
        assert_close(actual, expected, tolerance=0.001)

    synthesis_from_binary = df_a["A1_strategy_binary"].eq("synthetic").astype(float)
    if not synthesis_from_binary.equals(df_a["A1_has_synthetic"].astype(float)):
        raise AssertionError("A1_strategy_binary and A1_has_synthetic disagree")

    feature_counts = {
        "Base": df_a["A0_Base"].value_counts().to_dict(),
        "Synthesis": df_a["A1_has_synthetic"].value_counts().to_dict(),
        "Noise": df_a["A1_has_noise"].value_counts().to_dict(),
        "Optimization": df_a["A1_has_optimization"].value_counts().to_dict(),
        "Post-processing": df_a["A1_additive_technique"].value_counts().to_dict(),
        "Attack target": df_c["C0_AttackBase"].value_counts().to_dict(),
        "Non-default distance": df_c["C2_has_additive_distancemetric"].value_counts().to_dict(),
        "Model-based attack": df_c["C1_has_inference_based"].value_counts().to_dict(),
    }
    expected_counts = {
        "Base": {"B": 13, "others": 7},
        "Synthesis": {1.0: 11, 0.0: 9},
        "Noise": {0.0: 14, 1.0: 6},
        "Optimization": {0.0: 14, 1.0: 6},
        "Post-processing": {"none": 10, "swap": 10},
        "Attack target": {"anon": 15, "both": 4},
        "Non-default distance": {0.0: 11, 1.0: 8},
        "Model-based attack": {0.0: 13, 1.0: 6},
    }
    if feature_counts != expected_counts:
        raise AssertionError(f"Unexpected feature counts: {feature_counts}")

    effects = {
        "Base -> Utility_all": hedges_g(df_a, "A0_Base", "Utility_all", "others", "B"),
        "Synthesis -> Utility2": hedges_g(
            df_a, "A1_strategy_binary", "Utility2", "synthetic", "others"
        ),
        "Synthesis -> Utility_all": hedges_g(
            df_a, "A1_strategy_binary", "Utility_all", "synthetic", "others"
        ),
        "Noise -> Utility_all": hedges_g(df_a, "A1_has_noise", "Utility_all", 1.0, 0.0),
        "Optimization -> Utility_all": hedges_g(
            df_a, "A1_has_optimization", "Utility_all", 1.0, 0.0
        ),
        "Post-processing -> Utility_all": hedges_g(
            df_a, "A1_additive_technique", "Utility_all", "swap", "none"
        ),
        "Base -> Anon_score": hedges_g(df_a, "A0_Base", "Anon_score", "others", "B"),
        "Synthesis -> Anon_all": hedges_g(
            df_a, "A1_strategy_binary", "Anon_all", "synthetic", "others"
        ),
        "Post-processing -> Anon_all": hedges_g(
            df_a, "A1_additive_technique", "Anon_all", "swap", "none"
        ),
        "Noise type -> Anon_pen": hedges_g(
            df_a, "A2_noisetype", "Anon_pen", "Laplace", "heuristic"
        ),
        "Noise target -> Anon_all": hedges_g(
            df_a, "A3_noisetarget", "Anon_all", "both", "numeric"
        ),
        "Post-processing -> Anon_pen": hedges_g(
            df_a, "A1_additive_technique", "Anon_pen", "swap", "none"
        ),
        "Model-based attack -> Attack_t10_score": hedges_g(
            df_c, "C1_has_inference_based", "Attack_t10_score", 1.0, 0.0
        ),
        "Attack target -> Attack_t10_score": hedges_g(
            df_c, "C0_AttackBase", "Attack_t10_score", "anon", "both"
        ),
        "Attack target -> Attack_sum_score": hedges_g(
            df_c, "C0_AttackBase", "Attack_sum_score", "anon", "both"
        ),
    }
    expected_effects = {
        "Base -> Utility_all": 1.55,
        "Synthesis -> Utility2": 1.86,
        "Synthesis -> Utility_all": 1.26,
        "Noise -> Utility_all": -0.73,
        "Optimization -> Utility_all": 1.17,
        "Post-processing -> Utility_all": -0.04,
        "Base -> Anon_score": 0.48,
        "Synthesis -> Anon_all": 1.01,
        "Post-processing -> Anon_all": 0.73,
        "Noise type -> Anon_pen": 0.84,
        "Noise target -> Anon_all": 0.90,
        "Post-processing -> Anon_pen": -0.59,
        "Model-based attack -> Attack_t10_score": 0.86,
        "Attack target -> Attack_t10_score": 0.70,
        "Attack target -> Attack_sum_score": 0.91,
    }
    for name, expected in expected_effects.items():
        assert_close(effects[name], expected)

    anonymization_candidates = [
        "A0_Base", "A1_strategy_binary", "A1_has_optimization",
        "A1_additive_technique",
    ]
    selected_models = {}
    for outcome in ["Utility1", "Utility2", "Utility3", "Utility_all", "Anon_sum_score"]:
        ranking = best_models(
            df_a,
            y=outcome,
            candidates=anonymization_candidates,
            cat_cols=anonymization_candidates,
            max_main=3,
            max_interactions=1,
        )
        selected_models[outcome] = {
            "formula": ranking.iloc[0]["formula"],
            "r2": float(ranking.iloc[0]["R2_in"]),
            "loocv_r2": float(ranking.iloc[0]["loocv_r2"]),
        }

    expected_terms = {
        "Utility1": ["A0_Base"],
        "Utility2": ["A1_strategy_binary"],
        "Utility3": ["A0_Base"],
        "Utility_all": ["A0_Base", "A1_strategy_binary"],
        "Anon_sum_score": ["A1_strategy_binary", "A1_additive_technique", ":"],
    }
    for outcome, terms in expected_terms.items():
        formula = selected_models[outcome]["formula"]
        if not all(term in formula for term in terms):
            raise AssertionError(f"Unexpected selected model for {outcome}: {formula}")

    anon_formula = selected_models["Anon_sum_score"]["formula"]
    anon_model = smf.ols(anon_formula, data=df_a).fit(cov_type="HC3", use_t=True)
    interaction_term = [term for term in anon_model.params.index if ":" in term][0]
    interaction_p = float(anon_model.pvalues[interaction_term])
    assert_close(interaction_p, 0.024, tolerance=0.001)

    dyadic = fit_dyadic_models(df_a, df_c)
    if set(dyadic["n"]) != {361}:
        raise AssertionError(f"Unexpected dyadic sample size: {set(dyadic['n'])}")
    victim_main = dyadic[
        dyadic["term"].str.contains("Victim_") & ~dyadic["term"].str.contains(":")
    ]
    attack_target_main = dyadic[
        dyadic["term"].str.contains("Attacker_C0_AttackBase")
        & ~dyadic["term"].str.contains(":")
    ]
    target_interactions = dyadic[
        dyadic["attacker_variable"].eq("Attacker_C0_AttackBase")
        & dyadic["term"].str.contains(":")
    ]
    inference_interactions = dyadic[
        dyadic["attacker_variable"].eq("Attacker_C1_has_inference_based")
        & dyadic["term"].str.contains(":")
    ]
    if not target_interactions[["std_error", "p_value"]].notna().all().all():
        raise AssertionError("Attack-target interaction inference should be estimable")
    if not inference_interactions[["std_error", "p_value"]].isna().all().all():
        raise AssertionError("Expected four documented non-estimable model-attack interactions")
    target_totals = []
    for _, interaction in target_interactions.iterrows():
        subset = dyadic[
            dyadic["victim_variable"].eq(interaction["victim_variable"])
            & dyadic["attacker_variable"].eq(interaction["attacker_variable"])
        ]
        victim = subset[
            subset["term"].str.contains("Victim_") & ~subset["term"].str.contains(":")
        ].iloc[0]
        attacker = subset[
            subset["term"].str.contains("Attacker_") & ~subset["term"].str.contains(":")
        ].iloc[0]
        target_totals.append(float(victim["irr"] * attacker["irr"] * interaction["irr"]))

    expected_target_totals = [0.6864, 0.6092, 0.6980, 0.6542]
    for actual, expected in zip(target_totals, expected_target_totals):
        assert_close(actual, expected, tolerance=0.001)

    summary = {
        "populations": {"all": len(df), "anonymization": len(df_a), "attack": len(df_c)},
        "feature_counts": feature_counts,
        "hedges_g": effects,
        "selected_models": selected_models,
        "anon_sum_interaction_hc3_t_p": interaction_p,
        "dyadic": {
            "n": 361,
            "victim_main_irr_range": [float(victim_main["irr"].min()), float(victim_main["irr"].max())],
            "attack_target_main_irr_range": [
                float(attack_target_main["irr"].min()), float(attack_target_main["irr"].max())
            ],
            "attack_target_interaction_irr_range": [
                float(target_interactions["irr"].min()), float(target_interactions["irr"].max())
            ],
            "attack_target_total_irr_range": [min(target_totals), max(target_totals)],
            "model_attack_interactions_with_nonestimable_se": int(
                inference_interactions["std_error"].isna().sum()
            ),
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("\nAll paper-result validation checks passed.")


if __name__ == "__main__":
    main()
