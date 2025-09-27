import pandas as pd
import numpy as np
import argparse

def evaluate(gt_file, pred_file, threshold=4):
    gt = pd.read_csv(gt_file)
    pred = pd.read_csv(pred_file)

    # 跳過 row0
    gt = gt.iloc[1:].reset_index(drop=True)
    pred = pred.iloc[1:].reset_index(drop=True)

    TP = TN = FP1 = FP2 = FN = 0

    for g, p in zip(gt.itertuples(index=False), pred.itertuples(index=False)):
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
    print(f"Total: {total}")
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
    args = ap.parse_args()
    evaluate(args.gt, args.pred, args.threshold)
