"""Export verified 20 Hz expert controls and same-camera images in LeRobot v2.1."""

from pathlib import Path
import json, sys, shutil
import numpy as np
import pandas as pd

d = Path(sys.argv[1])
out = Path(sys.argv[2])
ref = Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
meta = out / "meta"
meta.mkdir(exist_ok=True)


def write(p, x):
    p.write_text(json.dumps(x, indent=2))


episodes = []
states = []
actions = []
total = 0
task = "Grab the pen and place it in the cup"
for item in json.loads((d / "episodes.json").read_text()):
    idx = item["idx"]
    sample = np.load(d / f"episode-{idx:03}.npz")
    s = sample["state"]
    a = sample["action"]
    n = len(s)
    states.append(s)
    actions.append(a)
    parquet = out / f"data/chunk-000/episode_{idx:06}.parquet"
    parquet.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "observation.state": list(s),
            "action": list(a),
            "episode_index": np.full(n, idx),
            "frame_index": np.arange(n),
            "index": np.arange(total, total + n),
            "task_index": np.zeros(n, dtype=int),
            "timestamp": np.arange(n, dtype="f") / 20,
        }
    ).to_parquet(parquet, index=False)
    video = out / f"videos/chunk-000/observation.images.webcam/episode_{idx:06}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(d / f"episode-{idx:03}.mp4", video)
    episodes.append({"episode_index": idx, "tasks": [task], "length": n})
    total += n
info = json.loads((ref / "info.json").read_text())
info.update(
    total_episodes=len(episodes),
    total_frames=total,
    total_videos=len(episodes),
    splits={"train": f"0:{len(episodes)}"},
)
vi = info["features"]["observation.images.webcam"]
vi["shape"] = [288, 384, 3]
vi["info"].update({"video.width": 384, "video.height": 288})
write(meta / "info.json", info)


def stats(values):
    ar = np.vstack(values)
    return {
        k: v.tolist()
        for k, v in dict(
            min=ar.min(0),
            max=ar.max(0),
            mean=ar.mean(0),
            std=ar.std(0),
            q01=np.quantile(ar, 0.01, axis=0),
            q99=np.quantile(ar, 0.99, axis=0),
        ).items()
    }


write(
    meta / "stats.json", {"observation.state": stats(states), "action": stats(actions)}
)
(meta / "episodes.jsonl").write_text("".join(json.dumps(v) + "\n" for v in episodes))
(meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n")
shutil.copyfile(ref / "modality.json", meta / "modality.json")
