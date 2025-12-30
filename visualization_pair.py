import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os

def visualize_attention(
    image_path,
    attention_path,
    output_png,
    alpha=0.3
):
    # load image (RGB)
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # load attention map
    attn = np.load(attention_path)
    attn = attn / (attn.max() + 1e-8)

    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    plt.imshow(attn, cmap="jet", alpha=alpha)
    plt.axis("off")
    
    plt.savefig(output_png, bbox_inches="tight", dpi=300)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True,
                        help="Path to original image (.jpg)")
    parser.add_argument("--attention", required=True,
                        help="Path to attention map (.npy)")
    parser.add_argument("--out", required=True,
                        help="Output png filename")
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Overlay transparency")

    
    args = parser.parse_args()
    os.makedirs("visualization_AI", exist_ok=True)
    visualize_attention(
        image_path=args.image,
        attention_path=args.attention,
        output_png=args.out,
        alpha=args.alpha
    )