"""MuJoCo pen-to-cup task on the public Menagerie SO-101."""

from dataclasses import dataclass
from functools import lru_cache
import math
import json
from photo_scene import build_scene
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

ASSETS = Path(__file__).resolve().parent / "assets"
PHOTO = json.loads((ASSETS / "photo-geometry.json").read_text())
SIZE = (640, 480)
FPS = 20
PEN_XY = tuple(PHOTO["pen_xy"])
CUP_XY = tuple(PHOTO["cup"][:2])
MARKER_LENGTH = PHOTO["length_m"]
MARKER_DIAMETER = 2 * max(PHOTO["radii_m"])
MARKER_MASS = 0.0251  # Proxy for dynamics only; the photograph does not measure mass.
PEN_RADIUS = MARKER_DIAMETER / 2
PEN_HALF_CYLINDER = MARKER_LENGTH / 2 - 0.003
CUP_INNER_RADIUS = PHOTO["cup"][2] - 0.003
CUP_RIM = PHOTO["cup"][3]
TRAY_TOP = 0.005
TCP_Z = -0.096
PICK_TILT = -0.45
PICK_Z = 0.001
JAW_OPEN = 0.54
JAW_RELEASE = 0.42
TRANSFER_TILT = -1.12
TRANSFER_ROLL = 1.45
RELEASE_Z = 0.140
JAW_CLOSED = -0.16
ASSETS = Path(__file__).resolve().parent / "assets"
MENAGERIE_COMMIT = "79a68d43c43bf2a2b281495be4c0fe7759506db2"


@dataclass(frozen=True)
class Layout:
    pen: tuple[float, float]
    cup: tuple[float, float]


@dataclass(frozen=True)
class Rollout:
    layout: Layout
    actions: np.ndarray
    success: bool
    grasped: bool
    reward: float
    pick_error: float
    drop_error: float
    peak_lift: float
    settled: bool
    trace: tuple = ()


def layout_for(seed):
    rng = np.random.default_rng(seed)
    pen = np.asarray(PEN_XY) + rng.uniform(-0.005, 0.005, 2)
    cup = np.asarray(CUP_XY) + rng.uniform(-0.011, 0.011, 2)
    return Layout(tuple(pen), tuple(cup))


def vec(values):
    return " ".join(f"{x:.8g}" for x in values)


def camera(parent, name, eye, target, fovy):
    look = np.subtract(target, eye)
    look /= np.linalg.norm(look)
    right = np.cross(look, (0, 0, 1))
    right /= np.linalg.norm(right)
    up = np.cross(right, look)
    ET.SubElement(
        parent,
        "camera",
        name=name,
        pos=vec(eye),
        xyaxes=vec([*right, *up]),
        fovy=str(fovy),
    )


def wood_texture():
    """Build a small deterministic walnut grain texture for the workbench."""
    import io

    rng = np.random.default_rng(1215)
    y, x = np.indices((512, 512))
    bend = 2.5 * np.sin(x * 0.009) + 1.4 * np.sin(x * 0.027 + y * 0.009)
    grain = np.interp(
        (y + bend).ravel() % 512, np.arange(512), rng.normal(size=512)
    ).reshape(512, 512)
    wide = np.sin((y + 4.3 * np.cos(x * 0.006 + y * 0.008)) * 0.09)
    tone = (grain * 5 + wide * 8 + rng.normal(0, 1.1, x.shape))[..., None]
    rgb = np.clip(np.asarray([112, 72, 50]) + tone, 0, 255).astype(np.uint8)
    stream = io.BytesIO()
    Image.fromarray(rgb).save(stream, format="PNG")
    return stream.getvalue()


def mug_mesh():
    """Smooth visual shell. The separate wall geoms provide contact surfaces."""
    count = 96
    outer = PHOTO["cup"][2]
    base = PHOTO["cup"][4]
    inner = CUP_INNER_RADIUS
    rings = (
        (base - 0.003, 0.002),
        (base, 0.006),
        (outer, CUP_RIM - 0.002),
        (outer - 0.0008, CUP_RIM),
        (inner + 0.0006, CUP_RIM),
        (inner, CUP_RIM - 0.002),
        (base - 0.003, 0.009),
        (base - 0.007, 0.006),
    )
    geometry = []
    for radius, height in rings:
        for index in range(count):
            angle = 2 * math.pi * index / count
            geometry.append(
                f"v {radius * math.cos(angle):.7f} {radius * math.sin(angle):.7f} {height:.7f}"
            )
    for index in range(count):
        angle = 2 * math.pi * index / count
        geometry.append(f"vn {math.cos(angle):.7f} {math.sin(angle):.7f} 0")
    for index in range(count):
        angle = 2 * math.pi * index / count
        geometry.append(f"vn {-math.cos(angle):.7f} {-math.sin(angle):.7f} 0")
    geometry.extend(("vn 0 0 1", "vn 0 0 -1"))
    for ring in range(len(rings)):
        next_ring = (ring + 1) % len(rings)
        for index in range(count):
            next_index = (index + 1) % count
            face = (
                (ring, index),
                (ring, next_index),
                (next_ring, next_index),
                (next_ring, index),
            )
            if ring < 3:
                normals = [i + 1 for _, i in face]
            elif ring == 5:
                normals = [i + count + 1 for _, i in face]
            else:
                normals = [count * 2 + (1 if ring < 5 else 2)] * len(face)
            vertices = [r * count + i + 1 for r, i in face]
            geometry.append(
                "f "
                + " ".join(
                    f"{vertex}//{normal}"
                    for vertex, normal in zip(vertices, normals, strict=True)
                )
            )
    return ("\n".join(geometry) + "\n").encode()


def mjcf():
    root = ET.parse(ASSETS / "so101.xml").getroot()
    root.set("model", "Macnica SO-101 pen into cup")
    root.find("compiler").set("meshdir", "")
    root.find("option").attrib.update(
        timestep=".004", iterations="25", ls_iterations="50"
    )
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth=str(SIZE[0]), offheight=str(SIZE[1]))
    ET.SubElement(visual, "quality", shadowsize="2048", offsamples="4")
    ET.SubElement(
        visual,
        "headlight",
        ambient=".32 .31 .30",
        diffuse=".40 .39 .36",
        specular=".10 .10 .10",
    )
    asset = root.find("asset")
    for material in asset.findall("material"):
        if material.get("rgba", "").startswith("1 0.82"):
            material.set("rgba", ".26 .25 .25 1")
    ET.SubElement(asset, "texture", name="walnut", type="2d", file="walnut.png")
    ET.SubElement(
        asset,
        "material",
        name="wood",
        texture="walnut",
        texrepeat="1.2 1.2",
        specular=".18",
        shininess=".32",
    )
    ET.SubElement(asset, "mesh", name="mug_wall_visual", file="mug_wall.obj")
    ET.SubElement(
        asset,
        "material",
        name="cup_shell",
        rgba=".97 .98 1 1",
        emission=".32",
        specular=".5",
        shininess=".6",
    )
    world = root.find("worldbody")
    base = world.find("body")
    base.set("pos", "0 0 .002")
    wrist_camera = base.find(".//body[@name='camera_mount']")
    for geom in list(wrist_camera.findall("geom")):
        wrist_camera.remove(geom)
    gripper = base.find(".//body[@name='gripper']")
    ET.SubElement(
        gripper,
        "site",
        name="grasp_tcp",
        pos=f"-.0015 0 {TCP_Z}",
        size=".002",
        rgba="0 0 0 0",
    )
    # Use the published jaw shapes. Increase pad friction for the small rigid object.
    for class_name in ("collision_gripper", "collision_gripper_mesh"):
        collision = root.find(f".//default[@class='{class_name}']/geom")
        collision.set("friction", "1.45 .007 .0006")
    ET.SubElement(
        world,
        "light",
        name="key",
        pos=".4 -.43 .75",
        dir="-.22 .25 -1",
        diffuse=".78 .76 .73",
        specular=".33 .32 .30",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "light",
        name="fill",
        pos="-.35 .42 .58",
        dir=".5 -.4 -1",
        diffuse=".28 .31 .34",
        castshadow="false",
    )

    build_scene(root, PHOTO)
    camera(world, "detail", (0.56, -0.30, 0.43), (0.194, 0, 0.066), 40)
    return ET.tostring(root, encoding="unicode")


def unit(value):
    return value / np.linalg.norm(value)


def wrist_orientation(xy, tilt=0.0, roll=0.0):
    # Close the jaws along the radial direction. The pen lies across the jaws.
    radial = unit(np.array([*xy, 0.0]))
    tangent = np.cross((0, 0, 1), radial)
    up = np.cos(tilt) * np.array([0.0, 0.0, 1.0]) + np.sin(tilt) * radial
    across = np.cross(tangent, up)
    return np.column_stack(
        (
            np.cos(roll) * across + np.sin(roll) * tangent,
            -np.sin(roll) * across + np.cos(roll) * tangent,
            up,
        )
    )


class Scene:
    def __init__(self):
        files = {
            mesh.name: mesh.read_bytes()
            for mesh in (ASSETS / "so101_meshes").glob("*.stl")
        }
        for filename in (
            "marker.obj",
            "tray.obj",
            "pen-face.png",
            "board-0.png",
            "board-1.png",
        ):
            files[filename] = (ASSETS / filename).read_bytes()
        files["walnut.png"] = wood_texture()
        files["mug_wall.obj"] = mug_mesh()
        self.model = mj.MjModel.from_xml_string(mjcf(), assets=files)
        self.data = mj.MjData(self.model)
        self.ik_data = mj.MjData(self.model)
        self.site = self.model.site("grasp_tcp").id
        self.gripper = self.model.body("gripper").id
        self.pen = self.model.body("pen").id
        self.pen_joint = self.model.joint("pen_free").qposadr[0]
        self.pen_dof = self.model.joint("pen_free").dofadr[0]
        self.cup = self.model.body("cup").mocapid[0]
        self.lower, self.upper = self.model.jnt_range[:5].T
        self.jpos = np.zeros((3, self.model.nv))
        self.jrot = np.zeros_like(self.jpos)
        self.home = np.array(PHOTO["home_qpos"][:5])

    def ik(self, target, orientation, seed):
        q = seed.copy()
        for _ in range(30):
            self.ik_data.qpos[:5] = q
            mj.mj_kinematics(self.model, self.ik_data)
            mj.mj_comPos(self.model, self.ik_data)
            actual = self.ik_data.xmat[self.gripper].reshape(3, 3)
            angle = 0.5 * np.cross(actual.T, orientation.T).sum(axis=0)
            delta = np.asarray(target) - self.ik_data.site_xpos[self.site]
            if np.linalg.norm(delta) < 0.00018 and np.linalg.norm(angle) < 0.02:
                break
            mj.mj_jacSite(self.model, self.ik_data, self.jpos, self.jrot, self.site)
            jac = np.concatenate((self.jpos[:, :5], 0.045 * self.jrot[:, :5]), axis=0)
            gradient = jac.T @ np.r_[delta, 0.045 * angle]
            step = np.linalg.solve(jac.T @ jac + 0.00012 * np.eye(5), gradient)
            q = np.clip(q + np.clip(step, -0.20, 0.20), self.lower, self.upper)
        return q

    def reset(self, layout):
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:6] = [*self.home, JAW_OPEN]
        self.data.ctrl[:] = self.data.qpos[:6]
        self.data.mocap_pos[self.cup] = (*layout.cup, 0.0)
        self.data.qpos[self.pen_joint : self.pen_joint + 3] = (
            *layout.pen,
            PHOTO["support_height"] + 0.0003,
        )
        tangent = np.array(PHOTO["axis"])
        q = np.empty(4)
        mj.mju_quatZ2Vec(q, tangent)
        self.data.qpos[self.pen_joint + 3 : self.pen_joint + 7] = q
        mj.mj_forward(self.model, self.data)

    def tcp(self):
        return self.data.site_xpos[self.site].copy()

    def pen_position(self):
        return self.data.xpos[self.pen].copy()

    def inside_cup(self, layout):
        matrix = self.data.xmat[self.pen].reshape(3, 3)
        center = self.pen_position()
        endpoints = np.stack(
            (
                center - matrix[:, 2] * PEN_HALF_CYLINDER,
                center + matrix[:, 2] * PEN_HALF_CYLINDER,
            )
        )
        # A long marker can stand against the wall and protrude over the rim.
        lower, upper = endpoints[np.argsort(endpoints[:, 2])]
        below_rim = lower[2] < CUP_RIM - 0.018
        if upper[2] > CUP_RIM and upper[2] > lower[2]:
            frac = np.clip((CUP_RIM - lower[2]) / (upper[2] - lower[2]), 0.0, 1.0)
            mouth_xy = lower[:2] + frac * (upper[:2] - lower[:2])
        else:
            mouth_xy = upper[:2]
        inside = (
            below_rim
            and lower[2] > 0.002
            and np.linalg.norm(lower[:2] - layout.cup) < CUP_INNER_RADIUS
            and np.linalg.norm(mouth_xy - layout.cup) < CUP_INNER_RADIUS
        )
        linear_speed = np.linalg.norm(self.data.qvel[self.pen_dof : self.pen_dof + 3])
        angular_speed = np.linalg.norm(
            self.data.qvel[self.pen_dof + 3 : self.pen_dof + 6]
        )
        settled = linear_speed < 0.045 and angular_speed < 1.2
        return bool(inside and settled), bool(settled)

    def rollout(self, layout, actions, record=False):
        self.reset(layout)
        pick, drop = np.asarray(actions, dtype=float)
        # Keep extreme Gaussian samples in the arm's tabletop workspace.
        pick = np.clip(pick, (0.12, -0.23), (0.33, -0.034))
        drop = np.clip(drop, (0.15, 0.035), (0.32, 0.18))
        pick_r = wrist_orientation(pick, PICK_TILT)
        drop_r = wrist_orientation(drop, TRANSFER_TILT, TRANSFER_ROLL)
        z_pick = TRAY_TOP + PEN_RADIUS + PICK_Z
        segments = (
            ("Approach", (*pick, 0.080), pick_r, JAW_OPEN, 0.58),
            ("Descend", (*pick, z_pick), pick_r, JAW_OPEN, 0.44),
            ("Grasp", (*pick, z_pick), pick_r, JAW_CLOSED, 0.30),
            ("Lift", (*pick, 0.151), wrist_orientation(pick, -0.55), JAW_CLOSED, 0.56),
            ("Transfer", (*drop, RELEASE_Z), drop_r, JAW_CLOSED, 0.63),
            ("Release", (*drop, RELEASE_Z), drop_r, JAW_RELEASE, 0.42),
            ("Retreat", (*drop, 0.171), drop_r, JAW_OPEN, 0.40),
            (
                "Settle",
                (0.215, -0.005, 0.155),
                wrist_orientation((0.215, -0.005), -0.50),
                JAW_OPEN,
                0.95,
            ),
        )
        trace, previous = [], self.home
        peak, pick_error, drop_error = 0.0, 0.15, 0.20
        lifted = False
        last_command = None
        tick = 0
        for phase, point, attitude, jaw, duration in segments:
            command = (point, jaw)
            target = (
                previous
                if command == last_command
                else self.ik(point, attitude, previous)
            )
            start = self.data.ctrl[:5].copy()
            steps = round(duration / self.model.opt.timestep)
            for index in range(steps):
                t = min(1.0, (index + 1) / max(1, round(steps * 0.72)))
                alpha = t * t * (3 - 2 * t)
                self.data.ctrl[:5] = start + alpha * (target - start)
                self.data.ctrl[5] = jaw
                mj.mj_step(self.model, self.data)
                if record and tick % round(1 / FPS / self.model.opt.timestep) == 0:
                    trace.append((phase, self.data.qpos.copy(), self.data.ctrl.copy()))
                tick += 1
            pen = self.pen_position()
            peak = max(peak, pen[2] - TRAY_TOP)
            if phase == "Descend":
                pick_error = float(np.linalg.norm((self.tcp() - pen)[:2]))
            if phase == "Lift":
                lifted = bool(
                    pen[2] > 0.071 and np.linalg.norm(self.tcp() - pen) < 0.075
                )
            if phase == "Transfer":
                drop_error = float(np.linalg.norm(pen[:2] - layout.cup))
            previous, last_command = target, command
        success, settled = self.inside_cup(layout)
        reward = 0.25 * math.exp(-((pick_error / 0.024) ** 2))
        reward += 0.48 * lifted + 0.3 * max(0.0, min(peak, 0.15)) / 0.15
        if lifted:
            reward += 0.36 * math.exp(-((drop_error / 0.060) ** 2))
        success = success and lifted
        reward += float(success)
        return Rollout(
            layout,
            np.asarray(actions).copy(),
            success,
            lifted,
            reward,
            pick_error,
            drop_error,
            float(peak),
            settled,
            tuple(trace),
        )


@lru_cache(maxsize=1)
def scene():
    return Scene()


def simulate(layout, action):
    return scene().rollout(layout, action)


def frames(result, title, subtitle, camera_key="front_overhead"):
    from workshop_media import font

    env = scene()
    replay = env.rollout(result.layout, result.actions, record=True)
    if (result.success, result.grasped) != (
        replay.success,
        replay.grasped,
    ) or not math.isclose(result.reward, replay.reward, abs_tol=1e-9):
        raise RuntimeError("The video replay and logged rollout disagree")
    model, data = env.model, mj.MjData(env.model)
    data.mocap_pos[env.cup] = (*result.layout.cup, 0)
    options = mj.MjvOption()
    options.geomgroup[3:5] = 0
    options.sitegroup[:] = 0
    with mj.Renderer(model, height=SIZE[1], width=SIZE[0]) as renderer:
        for index, (phase, qpos) in enumerate(replay.trace):
            data.qpos[:] = qpos
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera=camera_key, scene_option=options)
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame, "RGBA")
            draw.rectangle((0, 0, SIZE[0], 61), fill=(16, 22, 28, 236))
            draw.text((22, 8), title, font=font(23, True), fill="white")
            draw.text((23, 36), subtitle, font=font(13), fill="#b9c8d1")
            draw.rounded_rectangle((495, 15, 630, 44), 10, fill="#263848")
            draw.text((563, 30), phase, anchor="mm", font=font(15, True), fill="white")
            if index >= len(replay.trace) - 10:
                status = (
                    "IN CUP"
                    if result.success
                    else ("MISSED CUP" if result.grasped else "MISSED GRASP")
                )
                draw.rectangle(
                    (0, SIZE[1] - 36, SIZE[0], SIZE[1]), fill=(16, 22, 28, 232)
                )
                draw.text(
                    (22, SIZE[1] - 29),
                    f"{status}  /  Reward {result.reward:.2f}",
                    font=font(17, True),
                    fill="#a8f0be" if result.success else "#ffd2a3",
                )
            yield frame


def main():
    """Render a reference rollout, including intentionally offset commands."""
    import argparse
    import json

    from workshop_media import write_mp4

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=60_000)
    parser.add_argument("--pick-offset-mm", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--drop-offset-mm", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument(
        "--camera",
        choices=("front_overhead", "detail", "wrist_cam"),
        default="front_overhead",
    )
    args = parser.parse_args()
    layout = layout_for(args.seed)
    offsets = np.asarray((args.pick_offset_mm, args.drop_offset_mm)) * 0.001
    result = simulate(layout, np.asarray((layout.pen, layout.cup)) + offsets)
    subtitle = "SO-101 / photographed pen and tabletop"
    write_mp4(
        args.output,
        frames(result, "SO-101  /  Marker into cup", subtitle, args.camera),
        FPS,
        SIZE,
    )
    print(
        json.dumps(
            {
                "success": result.success,
                "grasped": result.grasped,
                "reward": result.reward,
            }
        )
    )


if __name__ == "__main__":
    main()
