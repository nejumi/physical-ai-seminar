"""Exercise the policy's normal six-joint command path with a physical reference."""

from pathlib import Path
import argparse, numpy as np
from so101_vla_env import JointCalibration, SO101VLAEnvironment

q = argparse.ArgumentParser()
q.add_argument("--root", type=Path, required=True)
a = q.parse_args()
r = a.root
cal = JointCalibration.load(r / "kit/calibration.json")
# This specific seminar dataset stores MuJoCo radians in both the observations and the actions.
np.testing.assert_array_equal(cal.scale, np.ones(6))
np.testing.assert_array_equal(cal.offset, np.zeros(6))
env = SO101VLAEnvironment(
    calibration=cal,
    cameras={"webcam": "front_overhead"},
    chunk_size=8,
    max_chunks=12,
    control_hz=20.0,
)
ctrl = np.load(r / "training-demo.npy")
try:
    samples = []
    for seed in [34000, 34001, 34002, 34003, 34004, 34005]:
        obs, _ = env.reset(seed=seed)
        np.testing.assert_allclose(
            np.r_[obs["state"]["single_arm"], obs["state"]["gripper"]],
            env.scene.data.qpos[:6],
            rtol=1e-5,
        )
        for j in range(12):
            command = ctrl[np.minimum(j * 8 + np.arange(8), len(ctrl) - 1)]
            obs, reward, done, _, info = env.step(command)
            np.testing.assert_allclose(env.scene.data.ctrl[:6], command[-1], rtol=1e-5)
        samples.append(info["success"])
    print("Reference controls via policy environment:", samples, flush=True)
    if not any(samples):
        raise RuntimeError("No complete placements through policy environment")
finally:
    env.close()
