import json
import cv2
import os
import numpy as np
from tqdm import tqdm


def infer_and_scale_points(xs, ys, img_w, img_h):
    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)

    if xs.size == 0 or ys.size == 0:
        return xs, ys

    mx, my = float(xs.max()), float(ys.max())

    # Case A: normalized [0, 1]
    if mx <= 1.5 and my <= 1.5:
        xs = xs * (img_w - 1)
        ys = ys * (img_h - 1)
        return xs, ys

    # Case B: small coordinate system (commonly 224 or 256)
    # If points look like they are in ~[0,224] but image is larger, scale up.
    if (mx <= 260 and my <= 260) and (img_w > 300 or img_h > 300):
        # choose a base size; 224 is the most common. If your images are 256, change this.
        base = 224.0
        xs = xs * (img_w / base)
        ys = ys * (img_h / base)
        return xs, ys

    # Case C: already pixel coordinates
    return xs, ys


def draw_gaze_points(json_path, image_dir, output_dir, reader_id=0, radius=30):
    os.makedirs(output_dir, exist_ok=True)

    with open(json_path, "r") as f:
        data = json.load(f)

    for entry in tqdm(data):
        img_name = entry.get("name", None)
        if not img_name:
            continue

        img_path = os.path.join(image_dir, img_name)
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        h, w = img.shape[:2]

        xs = entry.get("X", [])
        ys = entry.get("Y", [])
        findings_all = entry.get("findings", [])

        if len(xs) == 0 or len(ys) == 0:
            continue

        # pick one radiologist stream (simple)
        labels = []
        if isinstance(findings_all, list) and len(findings_all) > reader_id:
            labels = findings_all[reader_id]
        if labels and len(labels) != len(xs):
            labels = []

        # --- scale coords to match image resolution ---
        xs_s, ys_s = infer_and_scale_points(xs, ys, w, h)

        for i, (x, y) in enumerate(zip(xs_s, ys_s)):
            x, y = int(round(x)), int(round(y))
            if not (0 <= x < w and 0 <= y < h):
                continue

            # color: red = fixation on finding; green = null/background
            color = (0, 255, 0)
            if labels and labels[i] != "null":
                color = (0, 0, 255)

            cv2.circle(img, (x, y), radius, color, -1)

        out_path = os.path.join(output_dir, img_name)
        cv2.imwrite(out_path, img)


if __name__ == "__main__":

    ############### create the attention fixation map ###################
    JSON_FILE = "./GazeIntent/egd_nolabel_coco_224_setting_1.json"
    IMAGE_FOLDER = "./GazeIntent/images/images"
    OUTPUT_FOLDER = "./coords_to_pointmap"

    draw_gaze_points(JSON_FILE, IMAGE_FOLDER, OUTPUT_FOLDER, reader_id=0)