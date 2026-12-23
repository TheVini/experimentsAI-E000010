import torch


def make(arm, model, cfg):
    """AdamW for every arm: weight decay only on the 16 hidden matrices of the blocks."""
    mats = [p for n, p in model.blocks.named_parameters() if p.ndim == 2]
    ids = {id(p) for p in mats}
    rest = [p for p in model.parameters() if id(p) not in ids]
    return [torch.optim.AdamW([{"params": mats, "weight_decay": cfg["wd"]}, {"params": rest, "weight_decay": 0.0}],
                              lr=cfg["lr"], betas=(0.9, cfg["beta2"]))]
