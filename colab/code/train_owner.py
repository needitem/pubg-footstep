"""발소리가 '본인 것인지 남의 것인지'만 배우는 작은 모델. 발소리를 찾는 일은 기존 모델이 맡는다.

먼저 train_colab.py gen 으로 장면을 만든 뒤 실행한다.
python train_owner.py --work /content/w --fold 2 --out owner.npz
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
from torch import nn


class Net(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.inp = nn.Linear(96, h); self.g1 = nn.GRU(h, h, batch_first=True); self.g2 = nn.GRU(h, h, batch_first=True); self.out = nn.Linear(h, 128)

    def forward(self, x):
        e, q = x[:, :, :32], x[:, :, 32:]
        d = torch.diff(e, dim=1, prepend=e[:, :1])
        u, _ = self.g1(torch.tanh(self.inp(torch.cat([e, 4 * d, q], -1)))); v, _ = self.g2(u)
        return self.out(u + v).unflatten(-1, (4, 32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2500); ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--miss", type=float, default=2.5, help="남의 발소리를 본인 것으로 볼 때의 벌점 배수")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    from footstep_eq.model import PARAMS as names_np
    dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(1); rng = np.random.default_rng(1); t = time.time()
    X = np.load(a.work / f"x{a.fold}.npy", mmap_mode="r"); Q = np.load(a.work / f"q{a.fold}.npy", mmap_mode="r"); net = Net(a.hidden).to(dev)

    def get(k, s=slice(None)):
        k = np.sort(k); q = torch.from_numpy(np.asarray(Q[k, s][:, :, [0, 3]], np.float32)).to(dev); tot = torch.from_numpy(np.asarray(Q[k, s], np.float32)).to(dev).sum(2)
        return torch.from_numpy(np.asarray(X[k, s], np.float32)).to(dev), q, tot

    def loss(x, q, tot):
        f = q.sum(2); y = q[:, :, 0] / (f + 1e-9)                      # 발소리 에너지 가운데 남의 몫
        w = (f / (tot + 1e-9)) * ((x[:, :, :32] * 4 + 6) / 6).clamp(.02, 1.2)   # 발소리가 실제로 들리는 곳만
        l = net(x); l = l[:, :, 0] - l[:, :, 3]
        b = a.miss * y * nn.functional.softplus(-l) + (1 - y) * nn.functional.softplus(l)
        return (w * b).sum() / (w.sum() + 1e-6)

    n = len(X); nv = n // 25; opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.steps, pct_start=.15); print("장치", dev, X.shape, flush=True)
    for i in range(a.steps):
        s = int(rng.integers(X.shape[1] - 375)); l = loss(*get(rng.choice(np.arange(nv, n), 32, replace=False), slice(s, s + 375)))
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if i % 500 == 499 or i == a.steps - 1:
            with torch.no_grad(): print(f"{i + 1}/{a.steps} 학습 {float(l):.3f} 검증 {np.mean([float(loss(*get(np.arange(j, min(j + 40, nv))))) for j in range(0, nv, 40)]):.3f} {time.time() - t:.0f}초", flush=True)
    sd = net.state_dict(); keys = ["inp.weight", "inp.bias"] + [f"{g}.{m}_l0" for g in ("g1", "g2") for m in ("weight_ih", "bias_ih", "weight_hh", "bias_hh")] + ["out.weight", "out.bias"]
    a.out.parent.mkdir(parents=True, exist_ok=True); np.savez(a.out, **{p: sd[k].cpu().numpy() for k, p in zip(keys, names_np)}); print("저장", a.out)


if __name__ == "__main__":
    main()
