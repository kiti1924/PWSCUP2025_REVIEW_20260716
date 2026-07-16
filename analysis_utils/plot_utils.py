from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import japanize_matplotlib # 日本語フォント対応
import pandas as pd
import numpy as np

# SHAPライブラリのインポート
try:
    import shap
    has_shap = True
except ImportError:
    has_shap = False

# グローバル変数を避けるためのリスト
rf_importance_results = []

def plot_rf_importance_and_shap(df, features, target, title):
    d = df[features + [target]].copy().dropna(subset=[target])
    if d.empty:
        return
    
    X = d[features].fillna('NA_or_Missing')
    y = d[target]
    
    X_encoded = pd.get_dummies(X, drop_first=False)
    
    rf = RandomForestRegressor(n_estimators=500, max_depth=3, random_state=42)
    rf.fit(X_encoded, y)
    
    # 1. Gini Importanceの描画
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    global rf_importance_results
    for i, idx_ in enumerate(indices):
        rf_importance_results.append({
            "Target": target,
            "Feature": X_encoded.columns[idx_],
            "Gini_Importance": importances[idx_],
            "Rank": i + 1
        })
    top_n = min(15, len(indices))
    top_indices = indices[:top_n]
    
    plt.figure(figsize=(8, max(4, top_n * 0.3)))
    plt.title(f"Random Forest Feature Importance (Top {top_n})\nTarget: {title}")
    plt.barh(range(top_n), importances[top_indices], align="center", color='skyblue', edgecolor='black', alpha=0.8)
    plt.yticks(range(top_n), [X_encoded.columns[i] for i in top_indices])
    plt.gca().invert_yaxis()
    plt.xlabel("Gini Importance")
    plt.tight_layout()
    plt.show()

    # 2. SHAP Summary Plotの描画 (影響の正負を確認)
    if has_shap:
        print(f"\n▼ SHAP Summary Plot: {title} ▼")
        print("※ 赤色: 特徴量の値が高い(1:フラグあり)、青色: 値が低い(0:フラグなし)")
        print("※ 横軸(SHAP値): 右側にあるほどスコアを押し上げ、左側にあるほどスコアを押し下げます。")
        shap.initjs()
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(X_encoded)
        
        plt.figure()
        shap.summary_plot(shap_values, X_encoded, max_display=15, show=False)
        plt.title(f"SHAP Values: {title}", fontsize=12)
        plt.tight_layout()
        plt.show()
    else:
        print("【Tip】!pip install shap を実行すると、変数の正負の影響をSHAPで可視化できます。")
    print("-" * 80 + "\n")