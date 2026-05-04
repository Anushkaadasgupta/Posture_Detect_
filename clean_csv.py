import pandas as pd

df = pd.read_csv("posture_data.csv")
print("Before:", len(df), "rows")

df_clean = df[df["neck_angle"] > 50]
print("After:", len(df_clean), "rows")
print("Removed:", len(df) - len(df_clean), "corrupted rows")

df_clean.to_csv("posture_data.csv", index=False)
print("Saved cleaned CSV.")