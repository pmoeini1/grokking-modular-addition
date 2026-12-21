import torch

EPS = 1e-30  # guards against dividing by zero

@torch.no_grad()
def orthogonalize_(params):
    # for each weight tensor w with gradient g,
    # 1) remove the part of g along w
    # 2) rescale to the original size
    for p in params:
        if p.grad is None:
            continue
        w = p.view(-1)
        g = p.grad.view(-1)
        g_perpendicular = g - (torch.dot(w, g) / (torch.dot(w, w) + EPS)) * w
        p.grad.copy_((g_perpendicular * (g.norm() / (g_perpendicular.norm() + EPS))).view_as(p.grad))


class OrthoGrad(torch.optim.Optimizer):
    # optimizer: orthogonalize the gradients, then take its step.
    # weight decay is applied inside AdamW's step (decoupled), so the projection never touches it.
    def __init__(self, params, base_optimizer_cls=torch.optim.AdamW, **base_kwargs):
        super().__init__(params, defaults={})
        self.base_optimizer = base_optimizer_cls(self.param_groups, **base_kwargs)

    def step(self, closure=None):
        for group in self.param_groups:
            orthogonalize_(group["params"])
        return self.base_optimizer.step(closure)
