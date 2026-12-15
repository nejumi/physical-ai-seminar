"""Set up the seminar environment in an isolated Python 3.12 virtual environment."""

from pathlib import Path
import argparse, os, subprocess, sys, shutil

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
a = p.parse_args()
d = a.root.resolve()
env = d / "venv"
req = d / "requirements.txt"


def run(*cmd):
    subprocess.run(list(map(str, cmd)), check=True)


if not shutil.which("uv"):
    run(sys.executable, "-m", "pip", "install", "-q", "uv")
uv = shutil.which("uv") or str(Path(sys.executable).parent / "uv")
run(uv, "venv", "--allow-existing", "--python", "3.12", env)
py = env / "bin/python"
run(
    uv,
    "pip",
    "install",
    "--python",
    py,
    "torch==2.9.0",
    "torchvision==0.24.0",
    "--index-url",
    "https://download.pytorch.org/whl/cu126",
)
run(uv, "pip", "install", "--python", py, "-r", req)
repo = d / "isaac"
art = d / "art"
for name, url, ref in [
    (
        repo,
        "https://github.com/NVIDIA/Isaac-GR00T",
        "83485ee431d67abd90f3d7032e917df368bef05f",
    ),
    (
        art,
        "https://github.com/wandb/ART-Embodied",
        "7f857bf4c9f7145125b3ae0e25402d0a636512f3",
    ),
]:
    if not (name / ".git").is_dir():
        run("git", "init", "-q", name)
    if subprocess.run(
        ["git", "-C", str(name), "cat-file", "-e", ref], capture_output=True
    ).returncode:
        run("git", "-C", name, "fetch", "--depth=1", url, ref)
    run("git", "-C", name, "checkout", "-q", "--detach", ref)
run(py, d / "prepare_runtime.py", "--isaac", repo, "--art", art, "--out", d / "runtime")
# Restore the 18 Apache-licensed SO-101 meshes at their exact training revision.
import json, hashlib, urllib.request, time
from concurrent.futures import ThreadPoolExecutor

assets = d / "kit/assets"
target = assets / "so101_meshes"
target.mkdir(exist_ok=True)
checks = json.loads((assets / "mesh-hashes.json").read_text())


def mesh(item):
    name, digest = item
    path = target / name
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    uri = (
        "https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/79a68d43c43bf2a2b281495be4c0fe7759506db2/robotstudio_so101/assets/"
        + name
    )
    for trial in range(3):
        try:
            with urllib.request.urlopen(uri, timeout=45) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise IOError("Mesh checksum mismatch")
            path.write_bytes(data)
            return
        except OSError:
            if trial == 2:
                raise
            time.sleep(trial + 1)


with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(mesh, checks.items()))
print("GR00T N1.7 と MuJoCo の実行環境を準備しました。")
