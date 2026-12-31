"""발소리를 찾는 모델(3종) 학습. Colab에서만 돌린다.

python train_finder.py --data ../footstep_dataset --new ../new_sounds --work /content/w --fold 2 --start start_models/robust_all.npz --out finder.npz
1단계: 차·비행기·행동 소리를 '기타'로 배움 → 2단계: 치우친 발소리·폭발을 더하고 배경을 키우면 벌점 → 시작 모델과 섞음(--mix)
fold: 0=B 환경으로 학습, 1=A 환경으로 학습(서로 교차 시험용), 2=전부(배포용)
"""
import argparse, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"): os.environ.setdefault(k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import soundfile as sf
from footstep_eq import synth as Y
from footstep_eq.dsp import *
from footstep_eq.model import PARAMS
from train_colab import unpack, pick, run, lp, place, tilt, norm
import train_colab as C
N = 3 * SR
P = None
OK = {0: ("S_EU", "S_2x", "D_B"), 1: ("S_mb", "S_2x", "D_A"), 2: ("S_EU", "S_2x", "S_mb", "D_A", "D_B")}
STEP, BOOM = ("jump", "door"), ("boom", "far", "near")


def unpack_new(new, work, fold):
    G = {}; n = 0
    with open(work / f"new{fold}.bin", "wb") as f:
        for name, g in json.loads((new / "index.json").read_text("utf-8"))["groups"].items():
            kind, env = name.split("@")
            if env not in OK[fold]: continue
            x, sr = sf.read(new / g["file"], dtype="int16", always_2d=True)
            if sr != SR or len(x) != sum(g["lengths"]): raise SystemExit(f"{name}: 파일이 index.json과 다릅니다. 다시 올려 주세요.")
            a = 0
            for m in g["lengths"]: f.write(np.ascontiguousarray(x[a:a + m].T).tobytes()); G.setdefault(kind, []).append((n, m)); n += 2 * m; a += m
    (work / f"new{fold}.json").write_text(json.dumps(G)); print("새 소리", {k: len(v) for k, v in G.items()}, flush=True)


def init(work, fold):
    global P
    C.init(work, fold); P = dict(C.P); P.setdefault("oth", [])
    m = np.memmap(Path(work) / f"new{fold}.bin", np.int16, "r"); Q = {k: [m[a:a + 2 * n].reshape(2, n) for a, n in v] for k, v in json.loads((Path(work) / f"new{fold}.json").read_text()).items()}
    P["pan"] = Q.pop("pan"); P["step"] = {k: Q.pop(k) for k in STEP if k in Q}; P["boom"] = {k: Q.pop(k) for k in BOOM if k in Q}; P["kind"] = Q


def scene1(rng,test=False,foot=None,gun=None):
    s=np.zeros((3,2,N)); db=lambda a,b:10**(rng.uniform(a,b)/20); u=rng.random
    if u()<.8 if foot is None else foot:
        for _ in range(1 if test else rng.integers(1,3)):
            r=u()
            if not test and r>.9: k=list(P['step']); x=pick(rng,P['step'][k[rng.integers(len(k))]]); x=place(rng,x) if u()<.75 else x
            elif test or r<.52: x=run(rng,P['xfoot'] if not test and r<.09 else P['foot']); x=place(rng,x) if u()<.75 else x
            elif r<.62: x=run(rng,P['oth']) if len(P['oth']) else run(rng,P['foot'])
            elif r<.70: x=place(rng,pick(rng,P['esc']))
            else: x=place(rng,Y.pan(rng,Y.footsteps(rng,N)))
            s[0]+=norm(tilt(rng,x,3 if test else 9))*db(-48,-18)
    if u()<.62 if gun is None else gun:
        r=u()
        if test or r<.45: x=pick(rng,P['xgun'] if not test and r<.05 else P['gun'])
        elif r<.82: x=pick(rng,P['bgg'])
        else: x=Y.pan(rng,(Y.explosion if u()<.3 else Y.gunshots)(rng,N))
        if u()<.35: x=lp(x,10**rng.uniform(2.8,4))
        s[1]+=norm(tilt(rng,x,3 if test else 6))*db(-26,0)
    r=u()
    if not test and u()<.42:
        k=sorted(P['kind']); l=k[rng.integers(len(k))]; big=l in('car','boat','plane','fall'); x=0
        for _ in range(1 if big else rng.integers(1,4)): y=pick(rng,P['kind'][l]); x=x+norm(tilt(rng,place(rng,y) if u()<(.25 if big else .5) else y,4))
        x=norm(x)*(db(-34,-4) if big else db(-46,-14))
    elif test or r<.7: x=pick(rng,P['other']); x=x*min(db(-8,8),.5/(np.abs(x).max()+1e-9))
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


def scene2(rng,test=False,foot=None,gun=None):
    s=np.zeros((3,2,N)); db=lambda a,b:10**(rng.uniform(a,b)/20); u=rng.random
    if u()<.8 if foot is None else foot:
        for _ in range(1 if test else rng.integers(1,3)):
            r=u()
            if not test and r>.9: k=list(P['step']); x=pick(rng,P['step'][k[rng.integers(len(k))]]); x=place(rng,x) if u()<.75 else x
            elif test or r<.38: x=run(rng,P['xfoot'] if not test and r<.09 else P['foot']); x=place(rng,x) if u()<.75 else x
            elif r<.62:
                x=run(rng,P['pan']) if u()<.85 or not len(P['oth']) else run(rng,P['oth'])
                if u()<.5: x=x[::-1]
                if u()<.3: x=lp(x,10**rng.uniform(2.7,4.1),int(rng.integers(1,3)))
            elif r<.70: x=place(rng,pick(rng,P['esc']))
            else: x=place(rng,Y.pan(rng,Y.footsteps(rng,N)))
            s[0]+=norm(tilt(rng,x,3 if test else 9))*db(-48,-18)
    if u()<.62 if gun is None else gun:
        r=u()
        if test or r<.45: x=pick(rng,P['xgun'] if not test and r<.05 else P['gun'])
        elif P['boom'] and r<.6: k=sorted(P['boom']); x=pick(rng,P['boom'][k[rng.integers(len(k))]]); x=place(rng,x) if u()<.4 else x
        elif r<.82: x=pick(rng,P['bgg'])
        else: x=Y.pan(rng,(Y.explosion if u()<.3 else Y.gunshots)(rng,N))
        if u()<.35: x=lp(x,10**rng.uniform(2.8,4))
        s[1]+=norm(tilt(rng,x,3 if test else 6))*db(-26,0)
    r=u()
    if not test and u()<.42:
        k=sorted(P['kind']); l=k[rng.integers(len(k))]; big=l in('car','boat','plane','fall'); x=0
        for _ in range(1 if big else rng.integers(1,4)): y=pick(rng,P['kind'][l]); x=x+norm(tilt(rng,place(rng,y) if u()<(.25 if big else .5) else y,4))
        x=norm(x)*(db(-34,-4) if big else db(-46,-14))
    elif test or r<.7: x=pick(rng,P['other']); x=x*min(db(-8,8),.5/(np.abs(x).max()+1e-9))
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
    stage, bias, seed = a; rng = np.random.default_rng(seed); X = []; Q = []
    for _ in range(20):
        s = (scene1 if stage == 1 else scene2)(rng); X.append(log_energy(band_energy(stft(s.sum(0)))).astype(np.float16))
        b = np.stack([band_energy(stft(c)) for c in s], 1).astype(np.float32) * np.array([bias, 1, 1], np.float32)[:, None] + np.array([0, 0, 1e-6], np.float32)[:, None]
        Q.append((b / b.sum(1, keepdims=True)).astype(np.float16))
    return np.stack(X), np.stack(Q)


def scenes(a, stage):
    t = time.time(); X = Q = None; n = 0; total = a.scenes // 20 * 20; O = np.lib.format.open_memmap; p = [a.work / f"{k}{a.fold}_{stage}.npy" for k in "xq"]
    if p[0].exists() and (a.work / f"done{a.fold}_{stage}").exists(): return p
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(str(a.work), a.fold)) as e:
        for x, q in e.map(job, [(stage, a.bias, (83 if stage == 1 else 97, a.fold, i)) for i in range(total // 20)]):
            if X is None: X = O(p[0], "w+", np.float16, (total,) + x.shape[1:]); Q = O(p[1], "w+", np.float16, (total,) + q.shape[1:])
            X[n:n + 20] = x; Q[n:n + 20] = q; n += 20
            if n % 400 == 0: print(f"{stage}단계 장면 {n}/{total} {time.time() - t:.0f}초", flush=True)
    X.flush(); Q.flush(); (a.work / f"done{a.fold}_{stage}").touch(); return p


def train(a, stage, start, out):
    import torch
    from footstep_eq import train as T
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu" and not a.allow_cpu: raise SystemExit("GPU가 없습니다. 런타임 유형을 T4 GPU로 바꾸세요.")
    p = scenes(a, stage); t = time.time(); T.HIDDEN = 96; torch.manual_seed(1); z = np.load(start)
    names = ["inp.weight", "inp.bias"] + [f"{g}.{n}_l0" for g in ("g1", "g2") for n in ("weight_ih", "bias_ih", "weight_hh", "bias_hh")] + ["out.weight", "out.bias"]
    w0 = {k: torch.from_numpy(z[q]) for k, q in zip(names, PARAMS)}; net, old = T.build_net(), T.build_net(); net.load_state_dict(w0); old.load_state_dict(w0); net.to(dev); old.to(dev)
    X, Q = (torch.from_numpy(np.load(f)).to(dev) for f in p); nv = max(4, len(X) // 25); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2.5e-3, total_steps=a.steps, pct_start=.15)

    def loss(x, y):
        x, y = x.float(), y.float(); w = ((x * 4 + 6) / 6).clamp(.05, 1.2) * (1 + y[:, :, 0]); l = net(x).log_softmax(2); p = l.exp()
        with torch.no_grad(): q = old(x).softmax(2)
        miss = y[:, :, 0] * (p[:, :, 1] + (q[:, :, 0] - p[:, :, 0]).clamp(min=0)); over = (1 - y[:, :, 0]) ** 2 * (p[:, :, 0] - q[:, :, 0]).clamp(min=0) if stage == 2 else 0
        return (w * (3 * miss + 2 * over - (y * l).sum(2))).sum() / w.sum()
    for i in range(a.steps):
        k = torch.randint(nv, len(X), (48,), device=dev); s = int(torch.randint(X.shape[1] - 375, (1,))); l = loss(X[k, s:s + 375], Q[k, s:s + 375]); opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if i % 500 == 499 or i == a.steps - 1:
            with torch.no_grad(): print(f"{stage}단계 {i + 1}/{a.steps} 학습 {float(l):.3f} 검증 {np.mean([float(loss(X[j:min(j + 48, nv)], Q[j:min(j + 48, nv)])) for j in range(0, nv, 48)]):.3f} {time.time() - t:.0f}초", flush=True)
    sd = net.state_dict(); np.savez(out, **{q: sd[k].cpu().numpy() for k, q in zip(names, PARAMS)}); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--data", type=Path, required=True); A("--new", type=Path, required=True); A("--work", type=Path, required=True); A("--fold", type=int, choices=(0, 1, 2), default=2)
    A("--start", type=Path, required=True); A("--out", type=Path, required=True); A("--scenes", type=int, default=4800); A("--steps", type=int, default=2500)
    A("--bias", type=float, default=5); A("--mix", type=float, default=.6, help="새 모델의 비율. 나머지는 시작 모델"); A("--workers", type=int, default=os.cpu_count()); A("--allow-cpu", action="store_true")
    a = ap.parse_args(); a.work.mkdir(parents=True, exist_ok=True); a.out.parent.mkdir(parents=True, exist_ok=True)
    unpack(a.data, a.work, a.fold); unpack_new(a.new, a.work, a.fold)
    one = train(a, 1, a.start, a.work / f"stage1_{a.fold}.npz"); two = train(a, 2, one, a.out.with_name(a.out.stem + "_raw.npz"))
    o, n = np.load(a.start), np.load(two); np.savez(a.out, **{k: ((1 - a.mix) * o[k] + a.mix * n[k]).astype(np.float32) for k in PARAMS}); print("저장", a.out, flush=True)
