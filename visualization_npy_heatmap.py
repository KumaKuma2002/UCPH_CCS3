import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm


def visualize_attention_maps(
    attention_dir,
    image_dir,
    output_root,
    overlay_alpha=0.3
):
    """
    Create attention-only and attention-overlay visualizations.

    Args:
        attention_dir: folder containing .npy attention maps
        image_dir: folder containing original X-ray images
        output_root: root visualization folder
        overlay_alpha: weight of attention heatmap in overlay
    """

    attn_only_dir = os.path.join(output_root, "attention_only")
    overlay_dir = os.path.join(output_root, "attention_overlay")
    os.makedirs(attn_only_dir, exist_ok=True)
    os.makedirs(overlay_dir, exist_ok=True)

    attn_files = sorted(f for f in os.listdir(attention_dir) if f.endswith(".npy"))

    for attn_file in tqdm(attn_files):
        patient_id = os.path.splitext(attn_file)[0]

        attn_path = os.path.join(attention_dir, attn_file)
        img_path = os.path.join(image_dir, patient_id + ".jpg")

        if not os.path.exists(img_path):
            continue

        # load data
        attn = np.load(attn_path)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # normalize attention
        attn = attn / (attn.max() + 1e-8)

        # ------------------------
        # 1) attention-only
        # ------------------------
        plt.figure(figsize=(5, 5))
        plt.imshow(attn, cmap="jet")
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(
            os.path.join(attn_only_dir, patient_id + ".png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()

        # ------------------------
        # 2) attention overlay
        # ------------------------
        attn_uint8 = (attn * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(attn_uint8, cv2.COLORMAP_JET)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

        overlay = cv2.addWeighted(
            img_rgb, 1 - overlay_alpha,
            heatmap, overlay_alpha,
            0
        )

        plt.figure(figsize=(5, 5))
        plt.imshow(overlay)
        plt.axis("off")
        plt.tight_layout(pad=0)
        plt.savefig(
            os.path.join(overlay_dir, patient_id + ".png"),
            dpi=300,
            bbox_inches="tight"
        )
        plt.close()
        


if __name__ == "__main__":
    ATTENTION_DIR = "/projects/bodymaps/jliu452/UCPH_CCS3/human_attention_maps"
    IMAGE_DIR = "./GazeIntent/images/images"
    OUTPUT_ROOT = "./visualization_human"

    visualize_attention_maps(
        attention_dir=ATTENTION_DIR,
        image_dir=IMAGE_DIR,
        output_root=OUTPUT_ROOT,
        overlay_alpha=0.3
    )