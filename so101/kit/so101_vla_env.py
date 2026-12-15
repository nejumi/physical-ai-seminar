"""Six-joint MuJoCo rollout interface for a camera-conditioned SO-101 policy."""

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from pen_cup_mujoco import Scene, TRAY_TOP, layout_for

JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)
CAMERAS = ("front_overhead", "detail", "wrist_cam")


@dataclass(frozen=True)
class JointCalibration:
    """Affine mapping from MuJoCo radians to the SFT dataset's six joint units."""

    scale: np.ndarray
    offset: np.ndarray

    @classmethod
    def load(cls, path: Path):
        raw = json.loads(path.read_text())
        if tuple(raw["joint_names"]) != JOINTS:
            raise ValueError(f"joint_names must match {JOINTS} in order")
        scale = np.asarray(raw["scale"], dtype=np.float32)
        offset = np.asarray(raw["offset"], dtype=np.float32)
        if scale.shape != (6,) or offset.shape != (6,):
            raise ValueError("scale and offset must contain six values")
        if not (np.isfinite(scale).all() and np.isfinite(offset).all()) or np.any(
            scale == 0
        ):
            raise ValueError("Calibration values must be finite with nonzero scales")
        return cls(scale=scale, offset=offset)

    def from_radians(self, radians):
        return np.asarray(radians, dtype=np.float32) * self.scale + self.offset

    def to_radians(self, values):
        return (np.asarray(values, dtype=np.float32) - self.offset) / self.scale


class SO101VLAEnvironment:
    """Execute decoded VLA chunks directly through the six MuJoCo actuators."""

    def __init__(
        self,
        *,
        calibration: JointCalibration,
        cameras: Mapping[str, str],
        chunk_size: int,
        max_chunks: int,
        control_hz: float,
        width: int = 640,
        height: int = 480,
    ):
        if not cameras or not set(cameras.values()).issubset(CAMERAS):
            raise ValueError(f"Map checkpoint camera keys to one of {CAMERAS}")
        if (
            min(chunk_size, max_chunks, width, height) < 1
            or not math.isfinite(control_hz)
            or control_hz <= 0
        ):
            raise ValueError(
                "Expected positive chunk, episode, image and control-rate values"
            )
        self.scene = Scene()
        self.calibration = calibration
        self.cameras = dict(cameras)
        self.chunk_size = chunk_size
        self.max_chunks = max_chunks
        self.control_hz = control_hz
        if self.scene.model.opt.timestep * self.control_hz > 1:
            raise ValueError("Control rate cannot exceed the physics rate")
        self.width = width
        self.height = height
        self.renderer = None
        self.layout = None
        self.images = {}
        self.frame_sink = None
        self.options = mj.MjvOption()
        self.options.geomgroup[3:5] = 0
        self.options.sitegroup[:] = 0
        self.position_indices = np.array(
            [self.scene.model.joint(name).qposadr[0] for name in JOINTS]
        )
        self.actuator_indices = np.array(
            [self.scene.model.actuator(name).id for name in JOINTS]
        )

    def reset(self, *, seed, options=None):
        if options:
            raise ValueError("SO-101 layouts are selected by environment_seed")
        self.layout = layout_for(seed)
        self.scene.reset(self.layout)
        self.chunks = self.control_steps = self.physics_steps = 0
        self.start_z = float(self.scene.pen_position()[2])
        self.peak_lift = 0.0
        self.nearest_grasp = float("inf")
        self.nearest_cup = float("inf")
        return self._observation(), {"seed": int(seed)}

    def step(self, actions):
        if self.layout is None or self.chunks == self.max_chunks:
            raise RuntimeError("Reset the environment before stepping")
        command = np.asarray(actions, dtype=np.float32)
        if (
            command.shape != (self.chunk_size, len(JOINTS))
            or not np.isfinite(command).all()
        ):
            raise ValueError(
                f"Expected a finite {self.chunk_size}×6 absolute action chunk"
            )
        model, data = self.scene.model, self.scene.data
        bounds = model.actuator_ctrlrange[self.actuator_indices]
        targets = np.clip(
            self.calibration.to_radians(command), bounds[:, 0], bounds[:, 1]
        )
        for target in targets:
            data.ctrl[self.actuator_indices] = target
            self.control_steps += 1
            stop = round(self.control_steps / (self.control_hz * model.opt.timestep))
            mj.mj_step(model, data, nstep=stop - self.physics_steps)
            self.physics_steps = stop
            if self.frame_sink is not None:
                self.renderer.update_scene(
                    self.scene.data,
                    camera=next(iter(self.cameras.values())),
                    scene_option=self.options,
                )
                self.frame_sink(self.renderer.render())
            marker = self.scene.pen_position()
            self.nearest_grasp = min(
                self.nearest_grasp, float(np.linalg.norm(marker - self.scene.tcp()))
            )
            lift = float(marker[2] - self.start_z)
            self.peak_lift = max(self.peak_lift, lift)
            if lift > 0.055:
                self.nearest_cup = min(
                    self.nearest_cup,
                    float(np.linalg.norm(marker[:2] - self.layout.cup)),
                )
        self.chunks += 1
        finished = self.chunks == self.max_chunks
        success = settled = False
        reward = 0.0
        if finished:
            in_cup, settled = self.scene.inside_cup(self.layout)
            gripper_open = data.qpos[self.position_indices[-1]] > 0.1
            success = bool(in_cup and gripper_open and self.peak_lift > 0.055)
            reward = (
                float(success)
                + 0.25 * math.exp(-self.nearest_grasp / 0.08)
                + 0.35 * min(self.peak_lift / 0.10, 1.0)
                + 0.25 * math.exp(-((self.nearest_cup / 0.05) ** 2))
            )
        return (
            self._observation(),
            reward,
            finished,
            False,
            {
                "success": success,
                "settled": settled,
                "peak_lift_m": self.peak_lift,
            },
        )

    def _observation(self):
        if self.renderer is None:
            self.renderer = mj.Renderer(
                self.scene.model, height=self.height, width=self.width
            )
        self.images = {}
        for key, camera in self.cameras.items():
            self.renderer.update_scene(
                self.scene.data, camera=camera, scene_option=self.options
            )
            self.images[key] = self.renderer.render().copy()
        state = self.calibration.from_radians(
            self.scene.data.qpos[self.position_indices]
        )
        return {
            "video": self.images,
            "state": {"single_arm": state[:5], "gripper": state[5:]},
        }

    def render(self):
        return next(iter(self.images.values()))

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
