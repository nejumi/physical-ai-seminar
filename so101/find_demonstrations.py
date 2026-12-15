"""Generate fresh simulated placements whose 20 Hz replay succeeds."""

from pathlib import Path
import sys, json, shutil
import numpy as np
import mujoco as mj
from PIL import Image

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "kit"))
import pen_cup_mujoco as sim
from workshop_media import write_mp4
from so101_vla_env import JOINTS

env = sim.Scene()
out = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else root / "experiments" / "new-demonstrations"
)
out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(55109)
fps = 20
rendopt = mj.MjvOption()
rendopt.geomgroup[3:5] = 0
rendopt.sitegroup[:] = 0


def replay(layout, actions):
    env.reset(layout)
    trace = []
    highest = 0.0
    start = env.pen_position()[2]
    for a in actions:
        trace.append(env.data.qpos.copy())
        env.data.ctrl[:] = a
        mj.mj_step(env.model, env.data, nstep=round(1 / fps / env.model.opt.timestep))
        highest = max(highest, env.pen_position()[2] - start)
    ok, _ = env.inside_cup(layout)
    return ok and highest > 0.055 and env.data.qpos[5] > 0.1, np.asarray(trace)


def pictures(layout, trace, renderer):
    env.reset(layout)
    for q in trace:
        env.data.qpos[:] = q
        mj.mj_forward(env.model, env.data)
        renderer.update_scene(env.data, camera="front_overhead", scene_option=rendopt)
        yield Image.fromarray(renderer.render())


result = []
with mj.Renderer(env.model, width=384, height=288) as renderer:
    for seed in range(34000, 34500):
        layout = sim.layout_for(seed)
        for trial in range(12):
            pick = np.array(layout.pen) + (
                [-0.007, 0.005]
                if trial == 0
                else rng.uniform([-0.015, -0.012], [0.005, 0.012])
            )
            drop = np.array(layout.cup) + (
                np.zeros(2) if trial < 3 else rng.uniform(-0.011, 0.011, 2)
            )
            data = env.rollout(layout, (pick, drop), record=True)
            if not data.grasped:
                continue
            ctrl = np.stack([t[2] for t in data.trace])
            for idx in [0, 1]:
                actions = np.r_[ctrl[idx:], np.tile(ctrl[-1], (12 + idx, 1))]
                ok, trace = replay(layout, actions)
                if ok:
                    break
            if not ok:
                continue
            i = len(result)
            np.savez_compressed(
                out / f"episode-{i:03}.npz",
                state=trace[:, :6].astype("f"),
                action=actions.astype("f"),
                seed=seed,
            )
            write_mp4(
                out / f"episode-{i:03}.mp4",
                pictures(layout, trace, renderer),
                fps,
                (384, 288),
            )
            result.append({"idx": i, "seed": seed, "n": len(trace)})
            (out / "episodes.json").write_text(json.dumps(result))
            print("teacher", i, seed, flush=True)
            break
        if len(result) >= 24:
            break
if len(result) < 24:
    raise RuntimeError(f"Only {len(result)} demonstrations")
