import pandas as pd
import numpy as np
import argparse

def evaluate(gt_file, pred_file, threshold=4, ignore_start=None, ignore_end=None, fps=None):
    gt = pd.read_csv(gt_file)
    pred = pd.read_csv(pred_file)

    # 跳過 row0
    gt = gt.iloc[1:].reset_index(drop=True)
    pred = pred.iloc[1:].reset_index(drop=True)

    ignore_frames = set()
    if ignore_start is not None and ignore_end is not None and fps is not None:
        start_frame = int(ignore_start * fps)
        end_frame = int(ignore_end * fps)
        ignore_frames = set(range(start_frame, end_frame))
        print(f"Ignoring frames {start_frame} ~ {end_frame} ({ignore_start:.1f}s ~ {ignore_end:.1f}s)")

    TP = TN = FP1 = FP2 = FN = 0
    ignored = 0

    for idx, (g, p) in enumerate(zip(gt.itertuples(index=False), pred.itertuples(index=False))):
        if idx in ignore_frames:
            ignored += 1
            continue

        vis = g[1]       # 第2欄 = visible
        x_gt, y_gt = g[2], g[3]   # 第3、第4欄
        x_pred, y_pred = p[2], p[3]

        has_pred = not (x_pred == 0 and y_pred == 0)

        if vis == 1:  # GT 有球
            if has_pred:
                dist = np.hypot(x_gt - x_pred, y_gt - y_pred)
                if dist <= threshold:
                    TP += 1
                else:
                    FP1 += 1
            else:
                FN += 1
        else:  # GT 無球
            if has_pred:
                FP2 += 1
            else:
                TN += 1

    total = TP + TN + FP1 + FP2 + FN
    acc = (TP + TN) / total if total else 0.0
    prec = TP / (TP + FP1 + FP2) if (TP + FP1 + FP2) else 0.0
    rec = TP / (TP + FP1 + FN) if (TP + FP1 + FN) else 0.0

    print("==== Confusion Matrix ====")
    print(f"Total: {total} (ignored {ignored})")
    print(f"TP : {TP}")
    print(f"TN : {TN}")
    print(f"FP1: {FP1}")
    print(f"FP2: {FP2}")
    print(f"FN : {FN}")
    print()
    print("==== Metrics ====")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--threshold", type=int, default=4)
    ap.add_argument("--ignore-start", type=float, default=None)
    ap.add_argument("--ignore-end", type=float, default=None)
    ap.add_argument("--fps", type=int, default=None)
    args = ap.parse_args()

    evaluate(args.gt, args.pred, args.threshold, args.ignore_start, args.ignore_end, args.fps)

# no ignore
# ==== Confusion Matrix ====
# Total: 1200 (ignored 0)
# TP : 556
# TN : 500
# FP1: 0
# FP2: 1
# FN : 143

# nuss@node1:~/TrackNetV2-pytorch$ python tmp.py --gt /mnt/storage/opentt/clip_00m10s_00m20s/clip_00m10s_00m20s.csv --pred ./PG1_0922_50/clip_00m10s_00m20s_predict.csv --ignore-start 6 --ignore-end 9 --fps 120 --threshold 20
# Ignoring frames 720 ~ 1080 (6.0s ~ 9.0s)
# ==== Confusion Matrix ====
# Total: 840 (ignored 360)
# TP : 503
# TN : 304
# FP1: 0
# FP2: 1
# FN : 32

# nuss@node1:~/TrackNetV2-pytorch$ python tmp.py --gt /mnt/storage/opentt/clip_00m10s_00m20s/clip_00m10s_00m20s.csv --pred ./PG1_0922_50/clip_00m10s_00m20s_predict.csv --ignore-start 0 --ignore-end 1 --fps 120 --threshold 20
# Ignoring frames 0 ~ 120 (0.0s ~ 1.0s)
# ==== Confusion Matrix ====
# Total: 1080 (ignored 120)
# TP : 466
# TN : 500
# FP1: 0
# FP2: 1
# FN : 113

# 第二段拋球刪去 111 個 FN，
# 第一段拋球刪去 30 個 FN。

# 實際對打只有一個 FN 沒有偵測到