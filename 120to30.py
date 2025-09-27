import pandas as pd
import sys

if len(sys.argv) != 3:
    print("用法: python3 downsample_labels.py input.csv output.csv")
    sys.exit(1)

in_csv, out_csv = sys.argv[1], sys.argv[2]

# 讀取標註檔
df = pd.read_csv(in_csv)

# 每4幀取1幀 (120fps -> 30fps)
df_30fps = df.iloc[::4].reset_index(drop=True)

# 存檔
df_30fps.to_csv(out_csv, index=False)

print(f"✅ 已輸出標註檔: {out_csv}")
