"""Can this machine do it? Times ResNet-50 training steps on random data (no dataset, no weights).

    python -m neu.bench
"""
import math
import time

import torch

from .config import load_config
from .models import build_model

if __name__ == "__main__":
    cfg = load_config()
    torch.set_num_threads(cfg["runtime"]["threads"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = cfg["train"]["batch_size"]
    model = build_model(0, None).to(device).train()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(bs, 3, 224, 224, device=device)
    y = torch.randint(0, 6, (bs,), device=device)
    for step in range(6):
        if step == 1:
            start = time.time()        # first step is warm-up
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
    if device == "cuda":
        torch.cuda.synchronize()
    rate = 5 * bs / (time.time() - start)

    seeds, lambdas = len(cfg["experiments"]["seeds"]), len(cfg["experiments"]["lambdas"])
    views = seeds * (1 + 2 + 2 * lambdas + 2 * lambdas + 3)     # A, B, C, C2, D
    images = views * math.ceil(0.7 * 1800) * cfg["train"]["epochs"]
    print(f"{device}: {rate:.1f} images/s at batch {bs}")
    print(f"all {seeds * (3 + 2 * lambdas)} runs at {cfg['train']['epochs']} epochs: "
          f"about {images / rate / 3600:.0f} hours of training (validation not included)")
    print("If paired batches run out of memory, lower train.batch_size for ALL conditions.")
