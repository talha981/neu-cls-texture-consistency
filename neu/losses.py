"""Training objectives (Part 1, Eq. 2 and 4-6)."""
import torch
import torch.nn.functional as F


def forward_kl(z_clean, z_filtered, stop_gradient=False):
    """D_KL(p(x) || p(T(x))). F.kl_div takes (input=log q, target=log p)."""
    log_p = F.log_softmax(z_clean, 1)
    if stop_gradient:
        log_p = log_p.detach()
    return F.kl_div(F.log_softmax(z_filtered, 1), log_p, reduction="batchmean", log_target=True)


def js_consistency(logits):
    """AugMix Jensen-Shannon term over the clean and two augmented predictions."""
    probs = [F.softmax(z, 1) for z in logits]
    log_mix = torch.clamp(sum(probs) / len(probs), 1e-7, 1).log()
    return sum(F.kl_div(log_mix, p, reduction="batchmean") for p in probs) / len(probs)


def entropy(z):
    log_p = F.log_softmax(z, 1)
    return -(log_p.exp() * log_p).sum(1).mean()


def compute_loss(condition, logits, y, lam=None, js_weight=12.0):
    """`logits` has one tensor per view, clean first. Returns (loss, parts to log)."""
    z = [v.float() for v in logits]
    parts = {}
    if condition in ("A", "D"):
        sup = F.cross_entropy(z[0], y)
    else:
        sup = 0.5 * (F.cross_entropy(z[0], y) + F.cross_entropy(z[1], y))
    loss = sup
    if condition in ("B", "C", "C2"):
        kl = forward_kl(z[0], z[1], stop_gradient=condition == "C2")
        if condition == "B":
            parts["kl"] = kl.detach()          # logged only, not optimised
        else:
            loss = sup + lam * kl
            parts["kl"] = kl.detach()
        parts["entropy_filtered"] = entropy(z[1]).detach()
    if condition == "D":
        js = js_consistency(z)
        loss = sup + js_weight * js
        parts["js"] = js.detach()
    parts.update(loss=loss.detach(), supervised=sup.detach(), entropy_clean=entropy(z[0]).detach())
    return loss, parts
