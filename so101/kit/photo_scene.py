"""Build the tabletop seen in slide 33, using the two documented 600 × 250 mm stands."""

import math
import xml.etree.ElementTree as E
import numpy as np


def build_scene(root, geometry):
    asset = root.find("asset")
    world = root.find("worldbody")

    def add(parent, tag, **values):
        def fmt(v):
            if isinstance(v, (tuple, list, np.ndarray)):
                return " ".join(f"{n:.8g}" for n in v)
            return str(v)

        return E.SubElement(parent, tag, {k: fmt(v) for k, v in values.items()})

    def box(parent, name, pos, size, **attrs):
        return add(parent, "geom", type="box", name=name, pos=pos, size=size, **attrs)

    def surface(parent, name, mesh, material):
        return add(
            parent,
            "geom",
            name=name,
            type="mesh",
            mesh=mesh,
            material=material,
            contype=0,
            conaffinity=0,
            mass=0,
        )

    for i in range(2):
        name = f"board{i}"
        add(asset, "texture", name=name, type="2d", file=f"board-{i}.png")
        add(asset, "material", name=name, texture=name, specular=0.04, shininess=0.08)
        verts = [
            (x, y, z)
            for z in [-0.0005, 0]
            for x, y in [(-0.1248, -0.3), (0.1248, -0.3), (0.1248, 0.3), (-0.1248, 0.3)]
        ]
        add(
            asset,
            "mesh",
            name=name,
            vertex=np.ravel(verts),
            face="4 5 6 4 6 7 0 3 2 0 2 1 0 1 5 0 5 4 1 2 6 1 6 5 2 3 7 2 7 6 3 0 4 3 4 7",
            texcoord="0 1 0 0 1 0 1 1 0 1 0 0 1 0 1 1",
        )
        body = add(
            world, "body", name=f"stand{i}", pos=(-0.033 + i * 0.25 + 0.125, 0, 0)
        )
        box(
            body,
            f"tabletop{i}",
            (0, 0, -0.0101),
            (0.1248, 0.3, 0.010),
            rgba=".23 .16 .14 1",
            friction="1 .008 .0005",
        )
        surface(body, name + "surface", name, name)
        for x in (-0.095, 0.095):
            for y in (-0.275, 0.275):
                box(
                    body,
                    f"leg{i}_{x}_{y}",
                    (x, y, -0.0575),
                    (0.012, 0.012, 0.0375),
                    rgba=".17 .14 .13 1",
                )
    box(
        world,
        "bench_under",
        (0.4, 0, -0.108),
        (0.52, 0.55, 0.012),
        rgba=".81 .82 .80 1",
    )
    box(
        world,
        "green_mat",
        (0.376, -0.012, -0.0957),
        (0.424, 0.44, 0.0008),
        rgba=".045 .49 .38 1",
    )
    add(
        world,
        "geom",
        name="floor",
        type="plane",
        pos="0 0 -.70",
        size="5 5 .02",
        rgba=".80 .80 .83 1",
    )
    for name, file in (("tray", "tray.obj"), ("marker", "marker.obj")):
        add(asset, "mesh", name=name, file=file)
    add(
        asset,
        "material",
        name="tray_resin",
        rgba=".10 .077 .079 1",
        specular=0.25,
        shininess=0.30,
    )
    tray = add(world, "body", name="tray", pos=(0.2335, -0.162, 0))
    surface(tray, "tray_shell", "tray", "tray_resin")
    # Rounded-square tray bottom and flared wall contacts follow the same measured contour.
    box(
        tray,
        "tray_surface",
        (0, 0, 0.0025),
        (0.061, 0.061, 0.0025),
        rgba=".22 .20 .20 1",
        friction=".70 .007 .0004",
    )
    angles = np.arange(32) * 2 * np.pi / 32
    U = np.stack(
        [
            np.sign(np.cos(angles)) * np.abs(np.cos(angles)) ** 0.43,
            np.sign(np.sin(angles)) * np.abs(np.sin(angles)) ** 0.43,
        ],
        axis=1,
    )
    for j in range(32):
        pair = U[[j, (j + 1) % 32]]
        vertices = np.concatenate(
            [
                np.c_[pair * s, np.full(2, z)]
                for s, z in (
                    (0.061, 0.002),
                    (0.065, 0.005),
                    (0.080, 0.030),
                    (0.083, 0.031),
                )
            ]
        )
        m = f"tray_segment{j}"
        add(asset, "mesh", name=m, vertex=vertices.ravel())
        add(tray, "geom", type="mesh", mesh=m, group=3, friction=".70 .007 .0004")
    x, y, r, h, rb = geometry["cup"]
    wall = 0.003
    cup = add(world, "body", name="cup", mocap="true", pos=(x, y, 0))
    surface(cup, "mug_wall_render", "mug_wall_visual", "cup_shell")
    add(
        cup,
        "geom",
        name="cup_base",
        type="cylinder",
        size=(rb - 0.002, 0.003),
        pos=(0, 0, 0.003),
        material="cup_shell",
    )
    for j in range(32):
        a = j * 2 * np.pi / 32
        box(
            cup,
            f"cup_wall_{j}",
            ((r - wall / 2) * np.cos(a), (r - wall / 2) * np.sin(a), h / 2),
            (wall / 2, 0.0043, h / 2),
            euler=(0, 0, a),
            material="cup_shell",
            group=3,
        )
    for j in range(20):
        # Elliptic loop leaves a real opening and joins the body at two heights.
        ang = np.linspace(-np.pi / 2, np.pi / 2, 21)[j : j + 2]
        pts = [
            (-0.003, r - 0.001 + 0.027 * np.cos(t), h * 0.57 + 0.021 * np.sin(t))
            for t in ang
        ]
        add(
            cup,
            "geom",
            type="capsule",
            name=f"handle_{j}",
            size=".0055",
            fromto=np.ravel(pts),
            material="cup_shell",
        )
    add(asset, "texture", type="2d", name="pen_face", file="pen-face.png")
    add(
        asset,
        "material",
        name="pen_surface",
        texture="pen_face",
        specular=0.18,
        shininess=0.45,
    )
    pen = add(
        world, "body", name="pen", pos=(*geometry["pen_xy"], geometry["support_height"])
    )
    add(pen, "freejoint", name="pen_free")
    surface(pen, "photographed_marker", "marker", "pen_surface")
    # Each convex section provides a contact surface with the fitted local diameter.
    length = geometry["length_m"]
    f = np.asarray(geometry["fractions"])
    r = np.asarray(geometry["radii_m"])
    angles = np.arange(16) * 2 * np.pi / 16
    boundaries = [0, 3, 6, 8, 12, 14, 16, 19]
    volumes = []
    for i, j in zip(boundaries, boundaries[1:]):
        volumes.append(
            np.pi
            * np.sum(
                0.5
                * (r[i:j] ** 2 + r[i + 1 : j + 1] ** 2)
                * np.diff(f[i : j + 1])
                * length
            )
        )
    for n, (i, j) in enumerate(zip(boundaries, boundaries[1:])):
        vertices = np.concatenate(
            [
                np.c_[
                    r[t] * np.cos(angles),
                    r[t] * np.sin(angles),
                    np.full(len(angles), (f[t] - 0.5) * length),
                ]
                for t in range(i, j + 1)
            ]
        )
        name = f"pen_contact{n}"
        add(asset, "mesh", name=name, vertex=vertices.ravel())
        add(
            pen,
            "geom",
            name=name,
            type="mesh",
            mesh=name,
            group=3,
            mass=0.0251 * volumes[n] / sum(volumes),
            condim=6,
            friction="1.10 .008 .0006",
            solref=".008 1",
        )
    # The camera's optical center, orientation and focal length were fit to the board edges.
    rot = np.asarray(geometry["R"])
    add(
        world,
        "camera",
        name="front_overhead",
        pos=geometry["eye"],
        xyaxes=np.r_[rot[0], -rot[1]],
        fovy=geometry["fovy"],
    )
