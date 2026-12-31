"""본인·남 발소리를 나누는 모델 학습 (Colab T4 / 일반 PC 공용).

python train_colab.py gen   --data 데이터셋폴더 --work 작업폴더 --fold 2
python train_colab.py train --data 데이터셋폴더 --work 작업폴더 --fold 2 --start start_models/robust_all.npz --out 모델.npz
fold: 0=B 환경으로 학습, 1=A 환경으로 학습(서로 교차 시험용), 2=전부(배포용)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve
from footstep_eq import synth as Y
from footstep_eq.dsp import *
from footstep_eq.model import PARAMS
N = 3 * SR
P = None

def unpack(data, work, fold):
    """FLAC을 한 번만 풀어 두고, 작업 프로세스들이 mmap으로 메모리를 공유한다."""
    env = {0: "B", 1: "A", 2: "AB"}[fold]; I = json.loads((data / "index.json").read_text("utf-8"))["groups"]; G = {}; n = 0
    with open(work / f"flat{fold}.bin", "wb") as f:
        for name, g in I.items():
            kind, _, e = name.partition("_")
            if e and e not in env: continue
            x, sr = sf.read(data / g["file"], dtype="int16", always_2d=True)
            if sr != SR or len(x) != sum(g["lengths"]): raise SystemExit(f"{name}: 파일이 index.json과 다릅니다. 다시 올려 주세요.")
            a = 0
            for m in g["lengths"]: f.write(np.ascontiguousarray(x[a:a + m].T).tobytes()); G.setdefault(kind, []).append((n, m)); n += 2 * m; a += m
    (work / f"flat{fold}.json").write_text(json.dumps(G)); print("소리 준비", {k: len(v) for k, v in G.items()}, f"{n * 2 / 1e9:.1f}GB", flush=True)

def init(work, fold):
    global P
    m = np.memmap(Path(work) / f"flat{fold}.bin", np.int16, "r")
    P = {k: [m[a:a + 2 * n].reshape(2, n) for a, n in v] for k, v in json.loads((Path(work) / f"flat{fold}.json").read_text()).items()}

def pick(rng,v,n=N):
    x=v[rng.integers(len(v))]/np.float32(32767); o=np.zeros((2,n),np.float32); m=x.shape[1]
    if m>=n: a=rng.integers(m-n+1); return x[:,a:a+n].copy()
    a=rng.integers(n-m+1); o[:,a:a+m]=x; return o
def run(rng,v):
    """발소리 조각을 이어 3초를 채운다(가끔은 일부만)"""
    x=v[rng.integers(len(v))]/np.float32(32767); m=x.shape[1]; o=np.tile(x,(1,N//m+2))[:,(a:=rng.integers(m)):a+N].copy()
    if rng.random()<.35: a,b=sorted(rng.integers(0,N,2)); o[:,:a]=0; o[:,max(b,a+SR//2):]=0
    return o
def lp(x,fc,order=1): f=np.fft.rfftfreq(x.shape[-1],1/SR); return np.fft.irfft(np.fft.rfft(x)/np.sqrt(1+(f/fc)**(2*order)),x.shape[-1])
def place(rng,x,p=None):
    """본인 발소리를 다른 위치의 발소리로: 거리·벽(고역 감쇠), 잔향, 좌우 시간차와 머리 그늘"""
    m=x.mean(0)
    if rng.random()<.7: m=lp(m,10**rng.uniform(2.6,4.1),int(rng.integers(1,3)))
    if rng.random()<.5:
        L=int(SR*rng.uniform(.08,.45)); t=np.arange(L)/L; ir=rng.standard_normal((2,L))*10**(-3*t); ir/=np.sqrt((ir**2).sum(1,keepdims=True)); w=rng.uniform(.1,.7); wet=np.stack([fftconvolve(m,i)[:len(m)] for i in ir])*w
    else: wet=0
    p=rng.uniform(-1,1) if p is None else p; f=np.fft.rfftfreq(len(m),1/SR); far=lp(np.fft.irfft(np.fft.rfft(m)*np.exp(-2j*np.pi*f*abs(p)*.0007),len(m)),20000*(1-.93*abs(p)))*10**(-abs(p)*rng.uniform(2,9)/20)
    return np.stack([m,far] if p<0 else [far,m])+wet
def tilt(rng,x,r=6): f=np.fft.rfftfreq(x.shape[1],1/SR); g=10**(np.interp(np.log2(f+30),np.log2([60,250,1000,4000,16000]),rng.uniform(-r,r,5))/20); return np.fft.irfft(np.fft.rfft(x)*g,x.shape[1])
def norm(x): return x/(np.abs(x).max()+1e-9)
def scene(rng,test=False,foot=None,gun=None):
    s=np.zeros((4,2,N)); db=lambda a,b:10**(rng.uniform(a,b)/20); u=rng.random
    if u()<.5:                                        # 본인: 원음 그대로(정중앙)
        x=run(rng,P['xfoot'] if not test and u()<.2 else P['foot'])
        if u()<.15: x=np.repeat(x.mean(0,keepdims=True),2,0)
        s[3]+=norm(tilt(rng,x,3 if test else 9))*db(-44,-16)
    if u()<.62 if foot is None else foot:             # 남: 위치를 입힌다. 1/4은 정면·후방 근처
        for _ in range(1 if test else rng.integers(1,3)):
            r=u(); p=(rng.uniform(.018,.12)*rng.choice([-1,1]) if u()<.92 else 0.) if u()<.35 else None
            if test or r<.6: x=place(rng,run(rng,P['xfoot'] if not test and r<.1 else P['foot']),p)
            elif r<.72: x=run(rng,P['oth']) if len(P['oth']) else place(rng,run(rng,P['foot']),p)
            elif r<.78: x=place(rng,pick(rng,P['esc']),p)
            else: x=place(rng,Y.pan(rng,Y.footsteps(rng,N)),p)
            s[0]+=norm(tilt(rng,x,3 if test else 9))*db(-48,-18)
    if u()<.62 if gun is None else gun:
        r=u()
        if test or r<.45: x=pick(rng,P['xgun'] if not test and r<.13 else P['gun'])
        elif r<.82: x=pick(rng,P['bgg'])
        else: x=Y.pan(rng,(Y.explosion if u()<.3 else Y.gunshots)(rng,N))
        if u()<.35: x=lp(x,10**rng.uniform(2.8,4))
        s[1]+=norm(tilt(rng,x,3 if test else 6))*db(-26,0)
    r=u()
    if test or r<.7: x=pick(rng,P['other']); x=x*min(db(-8,8),.5/(np.abs(x).max()+1e-9))
    elif r<.8: x=norm(pick(rng,P['amb']))*db(-50,-20)
    else: x=Y.pan(rng,Y.ambience(rng,N))*db(-56,-22)
    s[2]+=x+rng.standard_normal((2,N))*db(-95,-72)
    if not test and u()<.5:                           # 사람 목소리는 '기타'
        x=pick(rng,P['xvoice' if u()<.6 else 'voice']); x=lp(x,10**rng.uniform(3.4,4.1)) if u()<.5 else x
        if u()<.3: x=place(rng,x)
        s[2]+=norm(tilt(rng,x,6))*db(-38,-6)
    if not test:
        q=rng.standard_normal(N); t=np.arange(N)/SR
        if u()<.45:                                   # 낮게 깔리는 웅웅거림
            y=lp(q,10**rng.uniform(1.6,2.5),2); s[2]+=norm(y)*(1+rng.uniform(0,.8)*np.sin(2*np.pi*rng.uniform(.1,1.5)*t+rng.uniform(0,6)))*db(-45,-18)
        if u()<.5: s[2]+=Y.pan(rng,norm(tilt(rng,q[None],12)[0]))*db(-62,-32)       # 넓은 잡음
        if u()<.35:                                   # 총성·폭발이 지나간 뒤의 긴 잔향 -> 큰소리
            a=int(rng.integers(0,N*2//3)); z=np.zeros(N); z[a:]=q[a:]*np.exp(-(t[:N-a])/rng.uniform(.15,.8)); s[1]+=Y.pan(rng,norm(lp(z,10**rng.uniform(2.6,3.9))))*db(-38,-12)
    if not test:
        if u()<.6:                                    # 녹음 경로의 음색·대역 제한(모든 소리에 동일)
            f=np.fft.rfftfreq(N,1/SR); g=10**(np.interp(np.log2(f+30),np.log2([60,250,1000,4000,16000]),rng.uniform(-7,7,5))/20)
            if u()<.5: g=g*(f<rng.uniform(12000,20000))
            s=np.fft.irfft(np.fft.rfft(s)*g,N)
        s*=db(-14,8)
    return (s/max(1.,np.abs(s.sum(0)).max())).astype(np.float32)

def job(a):
    rng = np.random.default_rng(a); X = []; Q = []
    for _ in range(20):
        s = scene(rng); x = stft(s.sum(0)); X.append(np.concatenate([log_energy(band_energy(x)), side_ratio(x)], 1).astype(np.float16))
        e = np.stack([band_energy(stft(c)) for c in s], 1).astype(np.float64) + np.array([0, 0, 1e-6, 0])[:, None]; Q.append((e / e.max(1, keepdims=True)).astype(np.float16))
    return np.stack(X), np.stack(Q)

def gen(a):
    t = time.time(); unpack(a.data, a.work, a.fold); O = np.lib.format.open_memmap; X = Q = None; n = 0; total = a.scenes // 20 * 20
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(str(a.work), a.fold)) as e:
        for x, q in e.map(job, [(a.seed, a.fold, i) for i in range(total // 20)]):
            if X is None: X = O(a.work / f"x{a.fold}.npy", "w+", np.float16, (total,) + x.shape[1:]); Q = O(a.work / f"q{a.fold}.npy", "w+", np.float16, (total,) + q.shape[1:])
            X[n:n + 20] = x; Q[n:n + 20] = q; n += 20
            if n % 1000 == 0: print(f"장면 {n}/{total} {time.time() - t:.0f}초", flush=True)
    X.flush(); Q.flush()

def train(a):
    import torch
    from torch import nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t = time.time(); H = a.hidden; torch.manual_seed(1)
    class Net(nn.Module):
        def __init__(self):
            super().__init__(); self.inp = nn.Linear(96, H); self.g1 = nn.GRU(H, H, batch_first=True); self.g2 = nn.GRU(H, H, batch_first=True); self.out = nn.Linear(H, 128)
        def forward(self, x):
            e, q = x[:, :, :32], x[:, :, 32:]; d = torch.diff(e, dim=1, prepend=e[:, :1]); z = torch.tanh(self.inp(torch.cat([e, 4 * d, q], -1))); u, _ = self.g1(z); v, _ = self.g2(u)
            return self.out(u + v).unflatten(-1, (4, 32))
    names = ["inp.weight", "inp.bias"] + [f"{g}.{n}_l0" for g in ("g1", "g2") for n in ("weight_ih", "bias_ih", "weight_hh", "bias_hh")] + ["out.weight", "out.bias"]
    net = Net()
    if a.start:
        z = dict(np.load(a.start))
        if z["in_w"].shape[0] != H: raise SystemExit("--start 모델과 --hidden 크기가 다릅니다. --start를 빼세요.")
        if z["in_w"].shape[1] == 64:   # 3종 모델: 좌우 입력은 0, 본인 출력은 발소리 출력을 복사해 시작
            z["in_w"] = np.c_[z["in_w"], np.zeros((H, 32), np.float32)]; z["out_w"] = np.r_[z["out_w"], z["out_w"][:32]]; z["out_b"] = np.r_[z["out_b"][:32] - .7, z["out_b"][32:], z["out_b"][:32] - .7]
        net.load_state_dict({k: torch.from_numpy(z[p]) for k, p in zip(names, PARAMS)})
    net.to(dev); X = torch.from_numpy(np.load(a.work / f"x{a.fold}.npy")).to(dev); Q = torch.from_numpy(np.load(a.work / f"q{a.fold}.npy")).to(dev); W = torch.tensor([a.bias, 1, 1, a.bias / 2], device=dev)[:, None]
    def get(k, s=slice(None)):
        q = (Q[k][:, s].float() * W); q = (q / q.amax(2, keepdim=True)) ** a.power; return X[k][:, s].float(), q / q.sum(2, keepdim=True)
    def loss(x, y):
        w = ((x[:, :, :32] * 4 + 6) / 6).clamp(.05, 1.2) * (1 + y[:, :, 0]); l = net(x).log_softmax(2); p = l.exp()
        bad = 3 * y[:, :, 0] * p[:, :, 1] + a.penalty * y[:, :, 0] * p[:, :, 3] + 1.5 * y[:, :, 0] * p[:, :, 2] + y[:, :, 3] * p[:, :, 1]
        return (w * (bad - (y * l).sum(2))).sum() / w.sum()
    nv = max(4, len(X) // 25); val = torch.arange(nv, device=dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=a.steps, pct_start=.15); print("장치", dev, "장면", tuple(X.shape), flush=True)
    for i in range(a.steps):
        s = int(torch.randint(X.shape[1] - 375, (1,))); l = loss(*get(torch.randint(nv, len(X), (48,), device=dev), slice(s, s + 375))); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if i % 500 == 499 or i == a.steps - 1:
            with torch.no_grad(): print(f"{i + 1}/{a.steps} 학습 {float(l):.3f} 검증 {np.mean([float(loss(*get(v))) for v in val.split(48)]):.3f} {time.time() - t:.0f}초", flush=True)
    sd = net.state_dict(); a.out.parent.mkdir(parents=True, exist_ok=True); np.savez(a.out, **{p: sd[k].detach().cpu().numpy() for k, p in zip(names, PARAMS)}); print("저장", a.out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("gen", "train")); A = ap.add_argument
    A("--data", type=Path, required=True); A("--work", type=Path, required=True); A("--fold", type=int, choices=(0, 1, 2), default=2); A("--scenes", type=int, default=6000); A("--seed", type=int, default=74); A("--workers", type=int, default=os.cpu_count())
    A("--steps", type=int, default=2500); A("--bias", type=float, default=10); A("--power", type=float, default=1.3); A("--penalty", type=float, default=4); A("--hidden", type=int, default=96); A("--start", type=Path); A("--out", type=Path)
    a = ap.parse_args(); a.work.mkdir(parents=True, exist_ok=True)
    if a.mode == "train" and not a.out: ap.error("train에는 --out이 필요합니다.")
    (gen if a.mode == "gen" else train)(a)
