import torch

_attentions = []


def _attention_hook(module, input, output):
    # output: (B, heads, tokens, tokens)
    _attentions.append(output)


@torch.no_grad()
def rollout(model, x, start_layer=0):
    """
    Attention rollout for timm Vision Transformers.
    Returns CLS-to-patch attention: (B, num_patches)
    """

    global _attentions
    _attentions = []

    # register hooks
    hooks = []
    for blk in model.blocks:
        hooks.append(blk.attn.register_forward_hook(_attention_hook))

    # forward pass
    _ = model(x)

    # remove hooks
    for h in hooks:
        h.remove()

    # collect attentions
    # list of (B, heads, tokens, tokens)
    attentions = _attentions

    # average heads → (B, tokens, tokens)
    attentions = [attn.mean(dim=1) for attn in attentions]

    # add residual connection
    B, T = attentions[0].shape
    eye = torch.eye(T, device=attentions[0].device).unsqueeze(0)  # (1, T, T)

    attentions = [
        (attn + eye) / (attn + eye).sum(dim=-1, keepdim=True)
        for attn in attentions
    ]

    # rollout with batch-safe matmul
    joint_attn = attentions[start_layer]
    for attn in attentions[start_layer + 1:]:
        joint_attn = torch.bmm(attn, joint_attn)  # (B, T, T)

    # CLS token → patches
    cls_attn = joint_attn[:, 0, 1:]  # (B, num_patches)

    # normalize
    cls_attn = cls_attn / (cls_attn.max() + 1e-8)

    return cls_attn