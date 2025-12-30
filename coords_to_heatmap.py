import json
import os
import cv2
import numpy as np
from tqdm import tqdm


def infer_and_scale_points(xs, ys, img_w, img_h, base=224):
    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)

    if xs.size == 0 or ys.size == 0:
        return xs, ys

    mx, my = xs.max(), ys.max()

    # normalized [0,1]
    if mx <= 1.5 and my <= 1.5:
        xs = xs * (img_w - 1)
        ys = ys * (img_h - 1)

    # small coord system (e.g. 224)
    elif mx <= base + 5 and my <= base + 5:
        xs = xs * (img_w / base)
        ys = ys * (img_h / base)

    return xs, ys


def fixation_to_attention_map(xs, ys, h, w):
    """
    Paper-style human saliency map:
    large Gaussian blobs, resolution-aware.
    """
    heatmap = np.zeros((h, w), dtype=np.float32)

    # large sigma relative to image size
    sigma = 0.06 * min(h, w)

    for x, y in zip(xs, ys):
        x, y = int(round(x)), int(round(y))
        if 0 <= x < w and 0 <= y < h:
            heatmap[y, x] += 1.0

    # strong smoothing for saliency-style maps
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # normalize
    if heatmap.max() > 0:
        heatmap /= heatmap.max()

    return heatmap


def generate_human_attention_maps(
    json_path,
    image_dir,
    output_dir,
    reader_id=0
):
    os.makedirs(output_dir, exist_ok=True)

    with open(json_path, "r") as f:
        data = json.load(f)

    for entry in tqdm(data[:100]):
        img_name = entry.get("name")
        if img_name is None:
            continue

        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        h, w = img.shape

        xs = entry.get("X", [])
        ys = entry.get("Y", [])
        if len(xs) == 0 or len(ys) == 0:
            continue

        # scale coordinates
        xs, ys = infer_and_scale_points(xs, ys, w, h)

        # generate saliency-style attention map
        attention_map = fixation_to_attention_map(xs, ys, h, w)

        # save
        out_name = img_name.replace(".jpg", ".npy")
        np.save(os.path.join(output_dir, out_name), attention_map)



if __name__ == "__main__":
    JSON_FILE = "./GazeIntent/egd_nolabel_coco_224_setting_1.json"
    IMAGE_DIR = "./GazeIntent/images/images"
    OUTPUT_DIR = "./human_attention_maps"

    generate_human_attention_maps(
        json_path=JSON_FILE,
        image_dir=IMAGE_DIR,
        output_dir=OUTPUT_DIR,
        reader_id=0
    )