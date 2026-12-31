"""학습: python -m footstep_eq.train   (학습용 PC에만 torch 필요)"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .dsp import BANDS, band_energy, log_energy, stft
from .model import HIDDEN, PARAMS

ROOT = Path(__file__).resolve().parent.parent


FOOTSTEP_BIAS = 4.0   # 소리가 겹치면 발소리를 실제보다 6 dB 크게 쳐서 발소리 쪽으로 판단


def make_examples(job):
    """장면마다 (로그 밴드 에너지, 클래스별 에너지 비율)을 만든다."""
    from .synth import scene
    seed, count = job
    rng = np.random.default_rng(seed)
    feats, targets = [], []
    for _ in range(count):
        s = scene(rng)
        feats.append(log_energy(band_energy(stft(s.sum(0)))))
        e = np.stack([band_energy(stft(x)) for x in s], 1) + np.array([0, 0, 1e-6])[None, :, None]
        e[:, 0] *= FOOTSTEP_BIAS
        targets.append(e / e.sum(1, keepdims=True))
    return np.stack(feats).astype(np.float32), np.stack(targets).astype(np.float32)


def build_net():
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Linear(2 * BANDS, HIDDEN)
            self.g1 = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
            self.g2 = nn.GRU(HIDDEN, HIDDEN, batch_first=True)
            self.out = nn.Linear(HIDDEN, 3 * BANDS)

        def forward(self, e):  # (B, T, BANDS) -> 로짓 (B, T, 3, BANDS)
            d = torch.diff(e, dim=1, prepend=e[:, :1])
            x = torch.tanh(self.inp(torch.cat([e, 4 * d], -1)))
            a, _ = self.g1(x)
            b, _ = self.g2(a)
            return self.out(a + b).unflatten(-1, (3, BANDS))

    return Net()


def save(net, path):
    s = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    keys = ["inp.weight", "inp.bias"]
    for g in ("g1", "g2"):
        keys += [f"{g}.weight_ih_l0", f"{g}.bias_ih_l0", f"{g}.weight_hh_l0", f"{g}.bias_hh_l0"]
    keys += ["out.weight", "out.bias"]
    np.savez(path, **dict(zip(PARAMS, (s[k] for k in keys), strict=True)))


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=2400)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--miss-penalty", type=float, default=3.0,
                    help="발소리를 총성으로 오인할 때의 추가 벌점(0=없음)")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "footstep.npz")
    a = ap.parse_args()

    t0 = time.time()
    workers = max(1, (os.cpu_count() or 2) - 2)
    jobs = [((a.seed, i), 24) for i in range(max(2, a.scenes // 24))]
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(make_examples, jobs))
    hold = max(1, len(parts) // 20)
    X, Y = (torch.from_numpy(np.concatenate([p[k] for p in parts[hold:]])) for k in (0, 1))
    Xv, Yv = (torch.from_numpy(np.concatenate([p[k] for p in parts[:hold]])) for k in (0, 1))
    print(f"장면 {len(X)}개 생성 {time.time() - t0:.0f}초", flush=True)

    torch.manual_seed(a.seed)
    net = build_net()
    print("파라미터 수:", sum(p.numel() for p in net.parameters()))
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-3, total_steps=a.steps)

    def loss_fn(x, y):
        # 들리는 밴드에 가중치. 무음에 가까운 밴드는 거의 무시한다.
        w = ((x * 4 + 6) / 6).clamp(0.05, 1.2) * (1 + y[:, :, 0])
        logp = net(x).log_softmax(2)
        # 발소리를 총성으로 오인하면 정작 필요한 소리가 사라지므로 더 큰 벌점을 준다.
        miss = y[:, :, 0] * logp[:, :, 1].exp()
        return (w * (a.miss_penalty * miss - (y * logp).sum(2))).sum() / w.sum()

    crop = 375  # 1초
    for i in range(a.steps):
        idx = torch.randint(len(X), (48,))
        at = int(torch.randint(X.shape[1] - crop, (1,)))
        loss = loss_fn(X[idx, at:at + crop], Y[idx, at:at + crop])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if i % 150 == 149:
            with torch.no_grad():
                print(f"step {i + 1} train {loss:.3f} val {loss_fn(Xv, Yv):.3f} "
                      f"({time.time() - t0:.0f}초)", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save(net, a.out)
    print("저장:", a.out)


if __name__ == "__main__":
    main()
