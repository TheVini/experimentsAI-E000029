"""Muon (Newton-Schulz orthogonalized momentum) and Lion, plus the optimizer factory used by E000005."""
import torch


@torch.no_grad()
def newton_schulz(g, steps):
    """Quintic Newton-Schulz iteration (Jordan et al. coefficients) approximating the orthogonal polar factor of g."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    x = x / (x.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if transposed else x).to(g.dtype)


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, momentum=0.95, ns_steps=5):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                buf = st.setdefault("m", torch.zeros_like(p))
                buf.mul_(g["momentum"]).add_(p.grad)
                upd = p.grad + g["momentum"] * buf                      # Nesterov
                upd = newton_schulz(upd, g["ns_steps"]) * max(1.0, p.shape[0] / p.shape[1]) ** 0.5
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])


class Lion(torch.optim.Optimizer):
    def __init__(self, params, lr, weight_decay, beta1=0.9, beta2=0.99):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, beta1=beta1, beta2=beta2))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                m = self.state[p].setdefault("m", torch.zeros_like(p))
                upd = (g["beta1"] * m + (1 - g["beta1"]) * p.grad).sign()
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(upd, alpha=-g["lr"])
                m.mul_(g["beta2"]).add_(p.grad, alpha=1 - g["beta2"])


def make(arm, model, cfg):
    """Return a list of optimizers (each with its own LR schedule handled by the caller)."""
    mats = [p for n, p in model.blocks.named_parameters() if p.ndim == 2]
    rest = [p for n, p in model.named_parameters() if not (n.startswith("blocks.") and p.ndim == 2)]
    if arm == "adamw":
        return [torch.optim.AdamW([{"params": mats, "weight_decay": cfg["wd"]}, {"params": rest, "weight_decay": 0.0}],
                                  lr=cfg["lr"], betas=(0.9, cfg["beta2"]))]
    if arm == "lion":
        return [Lion([{"params": mats, "weight_decay": cfg["wd"]}], lr=cfg["lr"], weight_decay=cfg["wd"], beta2=cfg["beta2"]),
                Lion([{"params": rest, "weight_decay": 0.0}], lr=cfg["lr"], weight_decay=0.0, beta2=cfg["beta2"])]
    ns = 5
    return [Muon(mats, lr=cfg["lr"], weight_decay=cfg["wd"], ns_steps=ns),
            torch.optim.AdamW(rest, lr=cfg["aux_lr"], betas=(0.9, 0.95), weight_decay=0.0)]
