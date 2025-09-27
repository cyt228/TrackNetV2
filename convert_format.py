import pandas as pd

# IO
csv_in = "/mnt/storage/opentt/game3_55s_1m35s_clip/labels/clip_00m55s_01m35s_prev.csv"
csv_out = "/mnt/storage/opentt/game3_55s_1m35s_clip/labels/clip_00m55s_01m35s.csv"

width = 1920
height = 1080

df = pd.read_csv(csv_in)

# change col name
df = df.rename(columns={"Frame": "frame_num", "Visible": "visible", "X": "x", "Y": "y"})

# normalize
df["x"] = df["x"] / width
df["y"] = df["y"] / height

df.to_csv(csv_out, index=False)
print(f"Saved normalized CSV -> {csv_out}")
