import json
import pandas as pd

def read_and_prepare_csv_json(csv_path, json_path):
    """
    CSVとJSONの読み込み更新用関数
    """
    df = pd.read_csv(csv_path)
    spec = json.load(open(json_path, "r", encoding="utf-8"))
    
    # 分析用データのコピー
    df_A = df.copy()
    
    # Missingを全体から除外する
    if "Missing" in df_A.columns:
        df_A = df_A[df_A["Missing"] == 0] 
        
    df_M = df_A.copy()
    df_C = df_A.copy()
    
    # Retiredをdf_Cから除外する
    if "Retired" in df_C.columns:
        df_C = df_C[df_C["Retired"] == 0]
        
    print("df_A:", df_A.shape)
    print("df_M:", df_M.shape)
    print("df_C:", df_C.shape)
    
    return df, spec, df_A, df_M, df_C
