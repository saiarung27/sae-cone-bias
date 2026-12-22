"""800 two-latent ReLU SAEs in the theorem's exact setting: x = a*u + b*v with a, b >= 0 and no noise.
Writes results/tiny_sae_check.csv. `good` counts runs that rebuilt the data; angles are reported for those only."""
import math, os

import pandas as pd, torch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../results/tiny_sae_check.csv")

def run(c, l1, cofire=.3, runs=100, d=8, n=128, steps=2500, p=.3, seed=0):
    g = torch.Generator().manual_seed(seed); unit = lambda t, k: t / t.norm(dim=k, keepdim=True)
    u = unit(torch.randn(runs, d, generator=g), 1); w = torch.randn(runs, d, generator=g); w = unit(w - (w * u).sum(1, keepdim=True) * u, 1)
    truth = torch.stack([u, c * u + math.sqrt(1 - c * c) * w], 1)
    dec = unit(torch.randn(runs, 2, d, generator=g), 2).requires_grad_(); enc = dec.detach().clone().requires_grad_()
    bias = torch.zeros(runs, 1, 2, requires_grad=True); opt = torch.optim.Adam([dec, enc, bias], lr=1e-2)
    def data(m):
        a = torch.rand(runs, m, generator=g) < p; both = torch.rand(runs, m, generator=g) < cofire
        b = torch.where(a, both, torch.rand(runs, m, generator=g) < p * (1 - cofire) / (1 - p))
        return torch.stack([a * (.5 + torch.rand(runs, m, generator=g)), b * (.5 + torch.rand(runs, m, generator=g))], 2)
    for t in range(steps):
        for group in opt.param_groups: group["lr"] = 1e-2 * min(1, 2 * (steps - t) / steps)
        x = data(n) @ truth; z = torch.relu(x @ enc.transpose(1, 2) + bias); r = x - z @ dec
        loss = ((r ** 2).sum(2).mean(1) + l1 * z.sum(2).mean(1)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dec /= dec.norm(dim=2, keepdim=True)
    with torch.no_grad():
        x = data(4000) @ truth; z = torch.relu(x @ enc.transpose(1, 2) + bias)
        return (dec[:, 0] * dec[:, 1]).sum(1), ((x - z @ dec) ** 2).sum((1, 2)) / (x ** 2).sum((1, 2))

if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 1); rows = []
    for l1 in (0., .02):
        for c in (.5, .8, .9, .95):
            cos, unexplained = run(c, l1); good = unexplained < (1e-3 if l1 == 0 else 5e-3); s = cos[good]
            rows.append(dict(l1=l1, true=c, runs=len(cos), good=int(good.sum()), median=s.median().item(), q10=s.quantile(.1).item(), q90=s.quantile(.9).item(),
                             max=s.max().item(), above_true=int((s > c + .01).sum()), near_true=int(((s - c).abs() < .02).sum())))
    pd.DataFrame(rows).to_csv(OUT, index=False); print(pd.DataFrame(rows).round(3).to_string())
