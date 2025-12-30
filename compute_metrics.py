import os
import numpy as np
from glob import glob
import argparse



def compute_iou(a, b, thresh=0.5):
    a_bin = a >= thresh
    b_bin = b >= thresh
    inter = np.logical_and(a_bin, b_bin).sum()
    union = np.logical_or(a_bin, b_bin).sum()
    return inter / (union + 1e-8)


def compute_nss(pred, gt):
    pred = (pred - pred.mean()) / (pred.std() + 1e-8)
    return pred[gt > 0].mean()


def evaluate_and_save(human_dir, ai_dir, out_dir="./results", thresh=0.5):
    os.makedirs(out_dir, exist_ok=True)

    human_files = sorted(glob(os.path.join(human_dir, "*.npy")))

    ious, nsss = [], []

    for h_path in human_files:
        name = os.path.basename(h_path)
        a_path = os.path.join(ai_dir, name)
        if not os.path.exists(a_path):
            continue

        human = np.load(h_path)
        ai = np.load(a_path)

        human = human / (human.max() + 1e-8)
        ai = ai / (ai.max() + 1e-8)

        ious.append(compute_iou(ai, human, thresh))
        nsss.append(compute_nss(ai, human))

    ious = np.array(ious)
    nsss = np.array(nsss)

    base1 = os.path.basename(os.path.normpath(human_dir))
    base2 = os.path.basename(os.path.normpath(ai_dir))
    out_name = f"{base1}_and_{base2}.txt"
    out_path = os.path.join(out_dir, out_name)

    with open(out_path, "w") as f:
        f.write(f"Human folder: {human_dir}\n")
        f.write(f"AI folder: {ai_dir}\n")
        f.write(f"Samples: {len(ious)}\n\n")

        f.write(
            f"IoU: {ious.mean():.4f} ± {ious.std():.4f} "
            f"(range {ious.min():.4f}–{ious.max():.4f})\n"
        )
        f.write(
            f"NSS: {nsss.mean():.4f} ± {nsss.std():.4f} "
            f"(range {nsss.min():.4f}–{nsss.max():.4f})\n"
        )

    print(f"Saved results to: {out_path}")




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--ai_model",
        required=True,
        help="AI model name (e.g. lenet, resnet50, vit_base)"
    )
    parser.add_argument(
        "--human_dir",
        default="/projects/bodymaps/jliu452/UCPH_CCS3/human_attention_maps",
        help="Path to human attention maps"
    )
    parser.add_argument(
        "--ai_root",
        default="/projects/bodymaps/jliu452/UCPH_CCS3/AI/ai_attention_maps/NAT",
        help="Root directory of AI attention maps"
    )
    parser.add_argument(
        "--out_dir",
        default="./results_NAT",
        help="Output directory for txt results"
    )

    args = parser.parse_args()

    ai_dir = os.path.join(args.ai_root, args.ai_model)

    evaluate_and_save(
        human_dir=args.human_dir,
        ai_dir=ai_dir,
        out_dir=args.out_dir
    )