"""lf_v6 training gate (docs/LF_V6 section 5): standalone lightweight predictor for the Ouro two-round executor.
The backbone is frozen and untouched; this module only proposes the R2 lane inputs p2, p3.

Inputs (all causal, available after round 1 of the current token): h0 (embedding state), h1 = F_0(h0), the R1 probes
a10 = F_1(h0) and a30 = F_3(h0) (grouped with F_0 in round 1), and the previous token's COMMITTED states q1..q4 of the
deployed executor. Every feature enters as a difference to h1, scaled by 1/rms(h1).
Architecture: per-feature low-rank projections (H -> r), a residual MLP in r, two zero-initialised output heads (r -> H):
p_k = retract_g(h1 + rms(h1) * head_k(z), h1)  (k = 2, 3), i.e. the untrained module is exactly the 'c' executor (p = h1)
and outputs stay on the output-norm sphere of the loop (Ouro loops end with an RMSNorm).
"""
from __future__ import annotations

import torch
import torch.nn as nn

FEATS = ("h0", "a10", "a30", "q1", "q2", "q3", "q4")


class Pred(nn.Module):
    def __init__(self, H, r=256, depth=2, g=None, feats=FEATS):
        super().__init__()
        self.H, self.r, self.feats = H, r, tuple(feats)
        self.inp = nn.ModuleList([nn.Linear(H, r, bias=False) for _ in self.feats] + [nn.Linear(H, r, bias=False)])  # + h1
        self.mlp = nn.ModuleList([nn.Sequential(nn.LayerNorm(r), nn.Linear(r, 2 * r), nn.GELU(), nn.Linear(2 * r, r)) for _ in range(depth)])
        self.out = nn.ModuleList([nn.Linear(r, H) for _ in range(2)])
        for o in self.out:
            nn.init.zeros_(o.weight)
            nn.init.zeros_(o.bias)
        self.register_buffer("g", torch.ones(H) if g is None else g.float().clone())

    def rms_g(self, x):
        return (x * self.g).pow(2).mean(-1, keepdim=True).sqrt()

    def forward(self, h0, h1, a10, a30, q1, q2, q3, q4):
        F = {"h0": h0, "a10": a10, "a30": a30, "q1": q1, "q2": q2, "q3": q3, "q4": q4}
        h1 = h1.float()
        s = h1.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)
        z = self.inp[-1](h1 / s)
        for i, f in enumerate(self.feats):
            z = z + self.inp[i]((F[f].float() - h1) / s)
        for m in self.mlp:
            z = z + m(z)
        outs = []
        for o in self.out:
            p = h1 + s * o(z)
            p = p * (self.rms_g(h1) / self.rms_g(p).clamp_min(1e-12))
            outs.append(p)
        return outs

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def load_net(path):
    z = torch.load(path, map_location="cpu", weights_only=False)
    net = Pred(z["H"], r=z["r"], depth=z["depth"], feats=z["feats"])
    net.load_state_dict(z["state"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net
