"""Windows용 묶음을 만든다: python windows/build.py  ->  windows/PUBG_Footstep_Windows.zip"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE = ("__init__", "dsp", "engine", "model", "comp", "extract", "live", "start")

files = {p.name: p for p in sorted((HERE / "files").iterdir()) if p.suffix in (".bat", ".txt")}
files |= {f"footstep_eq/{n}.py": ROOT / "footstep_eq" / f"{n}.py" for n in CODE}
files |= {f"models/{n}.npz": ROOT / "models" / f"{n}.npz" for n in ("finder", "judge", "gate", "comp", "extract")}
out = HERE / "PUBG_Footstep_Windows.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name, path in files.items():
        data = path.read_bytes()
        if path.suffix in (".bat", ".txt"):   # 메모장과 cmd가 읽도록 줄바꿈을 맞춘다
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        z.writestr(f"PUBG_Footstep/{name}", data)
print(out, f"{out.stat().st_size / 1e6:.1f} MB, 파일 {len(files)}개")
