import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrices
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .stats_utils import mean_difference, effect_size_cohen_d, welch_ttest, spearman_correlation, welch_anova
from .model_utils import best_models

def filter_features_by_min_category_count(
    df: pd.DataFrame,
    features: list[str],
    min_count: int = 4,
    *,
    verbose: bool = True,
) -> list[str]:
    """Keep categorical features whose non-missing levels all have enough teams."""
    kept = []
    excluded = []

    for feature in features:
        if feature not in df.columns:
            excluded.append((feature, "missing column"))
            continue

        counts = df[feature].dropna().value_counts()
        if len(counts) < 2:
            excluded.append((feature, f"<2 non-missing levels: {counts.to_dict()}"))
            continue

        if counts.min() < min_count:
            excluded.append((feature, f"min category count {int(counts.min())} < {min_count}: {counts.to_dict()}"))
            continue

        kept.append(feature)

    if verbose:
        print(f"Feature count filter: min non-missing category count >= {min_count}")
        print(f"Kept ({len(kept)}): {kept}")
        if excluded:
            print("Excluded:")
            for feature, reason in excluded:
                print(f"  - {feature}: {reason}")

    return kept

def run_univariate_analysis(df: pd.DataFrame, targets: list[str], features: list[str], output_csv: str = None, plot: bool = True):
    univariate_results = []
    
    for y in targets:
        print("\n" + "="*55)
        print(f"Target: {y}")
        print("="*55 + "\n")
        
        for x in features:
            print(f"--- Feature: {x} ---")
            try:
                # Basic stats
                grp_stats = df.groupby(x)[y].agg(['count', 'mean', 'std']).dropna()
                for cat, row in grp_stats.iterrows():
                    univariate_results.append({
                        'Target': y, 'Feature': x, 'Category': cat, 
                        'Count': row['count'], 'Mean': row['mean'], 'Std': row['std']
                    })
                
                unique_vals = df[x].dropna().unique()
                if len(unique_vals) >= 2:
                    _ = mean_difference(df, x, y)
                    _ = effect_size_cohen_d(df, x, y)
                    
                    if plot:
                        plt.figure(figsize=(5, 3.5))
                        if len(unique_vals) == 2:
                            _ = welch_ttest(df, x, y)
                            map_dict = {v: i for i, v in enumerate(unique_vals)}
                            mapped_x = df[x].map(map_dict)
                            r, p = spearman_correlation(mapped_x, df[y])
                            
                            sns.regplot(
                                x=mapped_x, y=df[y], x_jitter=0.05, 
                                scatter_kws={'alpha':0.6}, line_kws={'color':'red', 'linestyle':'--'}
                            )
                            plt.xticks(ticks=list(map_dict.values()), labels=list(map_dict.keys()))
                            
                            title_str = f"{x} vs {y}\nSpearman rho={r:.3f} (p={p:.3f})" if not np.isnan(r) else f"{x} vs {y}"
                            plt.title(title_str)
                        else:
                            sns.boxplot(x=x, y=y, data=df, color="white", width=0.5, fliersize=0)
                            sns.stripplot(x=x, y=y, data=df, alpha=0.7, jitter=True)
                            plt.title(f"{x} vs {y}")
                        
                        plt.xlabel(x)
                        plt.ylabel(y)
                        plt.grid(True, linestyle='--', alpha=0.5)
                        plt.tight_layout()
                        plt.show()
                        
            except Exception as e:
                print(f"Error processing {x} on {y}: {e}")
            print("")
            
        # Run ANOVA on A1_strategy if it exists
        if "A1_strategy" in df.columns:
            print(f"--- ANOVA for A1_strategy on {y} ---")
            try:
                _ = welch_anova(df, "A1_strategy", y)
            except Exception as e:
                print(f"Error processing ANOVA: {e}")

    if output_csv and univariate_results:
        pd.DataFrame(univariate_results).to_csv(output_csv, index=False)
        print(f"Saved {output_csv}")

    return univariate_results


def run_regression_analysis(df: pd.DataFrame, targets: list[str], features: list[str], output_csv: str = None, max_main: int = 3, max_interactions: int = 1, plot: bool = True):
    regression_results = []
    
    for y in targets:
        print("\n" + "="*55)
        print(f"Target: {y} - 回帰モデル探索")
        print("="*55 + "\n")
        try:
            rank = best_models(
                df,
                y=y,
                candidates=features,
                cat_cols=features,
                max_main=max_main,
                max_interactions=max_interactions,
            )
            
            print("【モデル選択基準】 小サンプルにおける過学習を防ぐため、AICc（修正済み赤池情報量基準） -> LOOCV MSE -> BIC の順で評価し、最適なモデルを選択しています。")
            print("上位5モデルの比較テーブル:")
            metrics_df = rank[['formula', 'loocv_mse', 'AICc', 'BIC', 'loocv_r2', 'R2_in']]
            # Use pandas display functionality equivalent if display is not available
            try:
                from IPython.display import display
                display(metrics_df.head(5))
            except ImportError:
                print(metrics_df.head(5))
                
            top_models = metrics_df.head(10).copy()
            top_models["Target"] = y
            regression_results.append(top_models)
            
            best_formula = rank.iloc[0]["formula"]
            print(f"Best Formula: {best_formula}")
            
            model = smf.ols(best_formula, data=df).fit()
            try:
                display(model.summary())
            except NameError:
                print(model.summary())
            
            # VIFと残差診断
            try:
                # VIFの計算
                y_vif, X_vif = dmatrices(best_formula, df.dropna(subset=[y] + features), return_type='dataframe')
                vif_data = pd.DataFrame()
                vif_data["feature"] = X_vif.columns
                vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
                print("\n--- Variance Inflation Factor (VIF) ---")
                try:
                    display(vif_data)
                except NameError:
                    print(vif_data)

                if plot:
                    # 残差診断プロット
                    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
                    ax[0].scatter(model.fittedvalues, model.resid, alpha=0.7)
                    ax[0].axhline(0, color='red', linestyle='--')
                    ax[0].set_xlabel('Fitted Values')
                    ax[0].set_ylabel('Residuals')
                    ax[0].set_title('Residuals vs Fitted')

                    sm.qqplot(model.resid, line='s', ax=ax[1])
                    ax[1].set_title('Normal Q-Q')
                    plt.tight_layout()
                    plt.show()
            except Exception as vif_e:
                print("VIF / Plot Error:", vif_e)

        except Exception as e:
            print(f"Error in regression for {y}: {e}")

    if output_csv and regression_results:
        pd.concat(regression_results, ignore_index=True).to_csv(output_csv, index=False)
        print(f"Saved {output_csv}")

    return regression_results
