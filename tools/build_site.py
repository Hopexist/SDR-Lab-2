"""Build the website into _site/: the pages, a wheel of sdrsim, Pyodide and saved example results.

    uv run python tools/build_site.py
    python -m http.server --directory _site

Pyodide is pinned by version and SHA-256. It is downloaded once into .cache/ and never committed.
"""

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).parents[1]
SITE = ROOT / "site"
CACHE = ROOT / ".cache" / "pyodide"

PYODIDE = "314.0.8"
CDN = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/"
FILES = {
    "pyodide.mjs": "1bb8cc14f9405aaa7cd4e00c12edd0a8539de9cc026618d6ee5a9663f367dc70",
    "pyodide.asm.mjs": "22514b8be6980e28a02c8b1d6387ce8dfe666fc4edf8d547cff5dce29ff4d972",
    "pyodide.asm.wasm": "e14d49ceca9b4a0e274ea918f3a898de2d3880b6e5573a6cfe1a2267ecc70329",
    "python_stdlib.zip": "2bd3394a145bfbbe5bbc9d9d6ab9136abbb986c6fef6c142b3a2962227aa5c28",
    "pyodide-lock.json": "5dc2fc119108bc148c7457dc86e7675b5c87e1cafd420b9c34c1eaef7b36c010",
    "numpy-2.4.6-cp314-cp314-pyemscripten_2026_0_wasm32.whl": "a292c1f5d7d8a2208cd5e94fc467604c131cabcd2fc14fed6eefde121e7fabdf",  # noqa: E501
}
"""Everything the site needs from Pyodide, with SHA-256. To upgrade, change these together."""

EXAMPLES = {
    "qpsk": {
        "mode": "qpsk", "seed": 1, "ebn0_db": 6, "frequency": 0.02, "phase_deg": 40,
        "delay": 0.3, "linewidth": 1e-5,
    },
    "am": {"mode": "am", "seed": 1, "kind": "envelope", "mu": 0.8, "tone": 1500, "gamma_db": 20},
    "fm": {"mode": "fm", "seed": 1, "beta": 5, "tone": 1500, "cnr_db": 12},
}  # fmt: skip
"""Shown until Python has loaded, and used as the lab's default settings."""

BER_EXAMPLE = {
    "case": "awgn", "value": 0, "seed": 1, "start": 0, "stop": 8, "step": 1,
    "target_errors": 100, "max_bits": 1_000_000,
}  # fmt: skip


def load_bridge():
    spec = importlib.util.spec_from_file_location("bridge", SITE / "py" / "bridge.py")
    bridge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bridge)
    return bridge


def call(bridge, name: str, settings: dict):
    return json.loads(bridge.call(name, json.dumps(settings)))


def examples(bridge) -> dict:
    """Results of the default settings, from the same bridge the browser runs."""
    found = {k: {"settings": s, "result": call(bridge, "run_lab", s)} for k, s in EXAMPLES.items()}
    s = BER_EXAMPLE
    dbs = range(s["start"], s["stop"] + 1, s["step"])
    points = [call(bridge, "ber_point", {**s, "ebn0_db": db}) for db in dbs]
    found["ber"] = {"settings": s, "points": points, "theory": call(bridge, "ber_theory", s)}
    return found


def pyodide_file(name: str, sha256: str) -> Path:
    path = CACHE / PYODIDE / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name}")
        with urllib.request.urlopen(CDN + name, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise SystemExit(f"{name}: the download does not match its pinned SHA-256")
        path.write_bytes(data)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        raise SystemExit(f"{path} does not match its pinned SHA-256: delete it and try again")
    return path


def build(out: Path) -> None:
    if out.exists():
        if not (out / "build.json").exists():
            raise SystemExit(f"{out} exists and is not a build of this site, so it was left alone")
        shutil.rmtree(out)
    shutil.copytree(SITE, out, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ROOT / "docs" / "img", out / "img")

    subprocess.run(
        ["uv", "build", "--quiet", "--wheel", "--out-dir", str(out / "py")], cwd=ROOT, check=True
    )
    (out / "py" / ".gitignore").unlink(missing_ok=True)
    (wheel,) = (out / "py").glob("*.whl")

    # A versioned folder, so that an upgrade can never mix files from two versions in a cache.
    runtime = out / "pyodide" / PYODIDE
    runtime.mkdir(parents=True)
    for name, sha256 in FILES.items():
        shutil.copy(pyodide_file(name, sha256), runtime)

    bridge = load_bridge()
    (out / "examples").mkdir()
    for name, example in examples(bridge).items():
        (out / "examples" / f"{name}.json").write_text(json.dumps(example))
    downloads = [*runtime.iterdir(), wheel, out / "py" / "bridge.py"]
    manifest = {
        "pyodide": PYODIDE,
        "wheel": wheel.name,
        "bytes": {f.name: f.stat().st_size for f in downloads},
    }
    (out / "build.json").write_text(json.dumps(manifest, indent=1))
    total = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"built {out} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "_site")
    build(parser.parse_args().out.resolve())
