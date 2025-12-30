import argparse
import json
import os
import cv2
import numpy as np
from tqdm import tqdm

import torch
import torchvision.models as models
import torchvision.transforms as T
import timm

from net import GradCAM, LeNet          
from vit_rollout import rollout # 


def get_patient_ids_from_json(json_path, max_samples=-1):
    with open(json_path, "r") as f:
        data = json.load(f)

    patient_ids = []
    for entry in data[:max_samples]:
        pid = entry["name"].replace(".jpg", "")
        patient_ids.append(pid)

    return patient_ids



transform = T.Compose([
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

vit_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model(model_name, ckpt, device):
    """
    Kuma model factory 

    Returns:
        model, model_type ("cnn" or "vit"), target_layer (cnn only)
    """

    
    if model_name == "lenet":
        
        model = LeNet()
        target_layer = model.conv2
        model_type = "cnn"

    elif model_name == "densenet121":
        model = models.densenet121(
            weights=None if ckpt else models.DenseNet121_Weights.IMAGENET1K_V1
        )
        target_layer = model.features[-1]
        model_type = "cnn"

    elif model_name == "resnet50":
        model = models.resnet50(
            weights=None if ckpt else models.ResNet50_Weights.IMAGENET1K_V1
        )
        target_layer = model.layer4
        model_type = "cnn"

    # ---------------- ViTs ----------------
    elif model_name in ["vit_b16", "vit_l16", "vit_t16"]:
        timm_name = {
            "vit_b16": "vit_base_patch16_224",
            "vit_l16": "vit_large_patch16_224",
            "vit_t16": "vit_tiny_patch16_224"
        }[model_name]

        model = timm.create_model(
            timm_name,
            pretrained=(ckpt is None)
        )
        model_type = "vit"
        target_layer = None

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # load checkpoint if provided
    if ckpt:
        state = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(state, strict=False)

    model.eval().to(device)
    return model, model_type, target_layer


"""
Extract the attention from CNN model and ViT model respectively
"""
@torch.no_grad()
def extract_vit_attention(model, img_rgb, device):
    H, W = img_rgb.shape[:2]

    input_tensor = vit_transform(img_rgb).unsqueeze(0).to(device)

    attn = rollout(model, input_tensor)  # (1, N)
    attn = attn[0].cpu().numpy()

    # keep only patch tokens
    num_patches = model.patch_embed.num_patches
    attn = attn[:num_patches]

    grid_size = int(np.sqrt(num_patches))
    attn = attn.reshape(grid_size, grid_size)

    attn = cv2.resize(attn, (W, H), interpolation=cv2.INTER_CUBIC)
    attn = attn / (attn.max() + 1e-8)

    return attn

def extract_cnn_attention(gradcam, input_tensor):
    cam = gradcam.generate(input_tensor)[0]
    return cam.cpu().numpy()


def generate_ai_attention_maps(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, model_type, target_layer = load_model(
        args.model, args.ckpt, device
    )

    if model_type == "cnn":
        gradcam = GradCAM(model, target_layer)

    patient_ids = get_patient_ids_from_json(args.json)[:100]
    os.makedirs(args.out_dir, exist_ok=True)

    for pid in tqdm(patient_ids):
        img_path = os.path.join(args.image_dir, pid + ".jpg")
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]

        input_tensor = transform(img_rgb).unsqueeze(0).to(device)

        if model_type == "cnn":
            cam = extract_cnn_attention(gradcam, input_tensor)
            cam = cv2.resize(cam, (w, h))

        else:  # ViT
            cam = extract_vit_attention(model, img_rgb, device)

        cam = cam / (cam.max() + 1e-8)
        np.save(os.path.join(args.out_dir, pid + ".npy"), cam)



if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=[
                            "lenet",
                            "densenet121",
                            "resnet50",
                            "vit_b16",
                            "vit_l16",
                            "vit_t16"
                        ])
    parser.add_argument("--ckpt", default=None,
                        help="Optional checkpoint path")
    parser.add_argument("--json", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--out_dir", required=True)

    args = parser.parse_args()
    generate_ai_attention_maps(args)