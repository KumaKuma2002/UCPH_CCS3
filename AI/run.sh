export MODEL=vit_l16
export TYPE=NAT

CUDA_VISIBLE_DEVICES=1 python ai_attention.py \
  --model $MODEL \
  --json ../GazeIntent/egd_nolabel_coco_224_setting_1.json \
  --image_dir ../GazeIntent/images/images \
  --out_dir ./ai_attention_maps/$TYPE/$MODEL