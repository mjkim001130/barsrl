"""The appliance model the rules work with, read straight from its USD (paper App. D.1, "Inputs"; D.1.2 handle frame).

``load(scenario, name)`` returns, in the appliance (object) frame = the prim the environment spawns:

    body, part        trimesh of the body and of the moving part (door / drawer), scaled as spawned
    jtype, axis,      the joint: revolute / prismatic, opening axis, a point on the hinge, limits
    hinge, limits
    handle            grip point (part origin + the scenario's handle_offset)
    handle_frame      D.1.2: frame of the minimum-volume bounding box of the handle mesh, z along the bar,
                      x pointing away from the body, as (pos, quat wxyz) in the PART's frame
    handle_type       D.1.2: the handle class, by matching the box dimensions against the scenario's catalogue
    spawn, arm bases  where the appliance stands and where the two arm bases are, in the object frame

``opening(d)`` gives the opening sweep (the physical rule: opening carries the moving part away from the body)
and the direction the handle sets off in, shared by the support region (D.1.1 step 1) and the clearance of
eq. 10. ``pxr`` is imported inside the functions only.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .. import layout as L
from .geometry import open_stage, prim_mesh, prims_by_name, world_matrix, world_to_object


# -- where the appliance stands -----------------------------------------------------------------------------
def spawn_position(name: str, placement: dict | None = None) -> tuple[float, float, float]:
    """USD origin of the appliance in the robot root frame for a placement ``{"front_gap", "center_y"}``.

    Same arithmetic as ``bars.layout.spawn`` (which always uses the start-pose file's placement)."""
    p = placement or L.placement(name)
    x = L.TABLE_FRONT_X - p["front_gap"] - L.FRONT_OFFSET[name]
    y = p["center_y"]
    z = L.TABLE_TOP_Z + (L.AF_RISER_H + L.AF_ORIGIN_Z if name == "airfryer" else 0.0)
    return (round(x, 4), round(y, 4), round(z, 6))


# -- USD readers ----------------------------------------------------------------------------------------------
def _collect(root_prim, xc, T):
    from pxr import Usd

    out = []
    for p in Usd.PrimRange(root_prim, Usd.TraverseInstanceProxies()):
        m = prim_mesh(p, xc)
        if m is None or not len(m.vertices):
            continue
        m.apply_transform(T)
        out.append(m)
    return trimesh.util.concatenate(out) if out else None


def joint_type(stage, joint_prim: str) -> str:
    """revolute / prismatic, read from the joint itself."""
    from pxr import Usd

    for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if p.GetName() == joint_prim:
            t = p.GetTypeName()
            if t == "PhysicsRevoluteJoint":
                return "revolute"
            if t == "PhysicsPrismaticJoint":
                return "prismatic"
            raise ValueError(f"{joint_prim}: unsupported joint type {t!r}; the rules cover a hinged door and a "
                             f"sliding drawer")
    raise KeyError(f"no joint prim {joint_prim!r}")


def bar_frame(V: np.ndarray, body_centre, T_part: np.ndarray):
    """D.1.2 handle frame, defined by the bar's own shape (not by how the asset is structured).

    The bar's tightest oriented box gives  z = its length,  x = the next-longest side (stand-off from the
    panel),  y = z x x,  origin = the box centre.  Signs are fixed by the appliance: x points away from the body;
    z points up (for a bar lying flat, such that y points up).  Returns (pos, quat wxyz) in the PART's frame and
    the three box dimensions, ascending.
    """
    box = trimesh.PointCloud(V).convex_hull.bounding_box_oriented.primitive
    A, ext = box.transform[:3, :3], np.asarray(box.extents, float)
    order = np.argsort(ext)  # thinnest, middle, longest
    z = A[:, order[2]]
    x = A[:, order[1]]
    c = np.asarray(box.transform, float)[:3, 3]
    if x @ (c - np.asarray(body_centre, float)) < 0:  # x away from the body
        x = -x
    up = np.array([0.0, 0.0, 1.0])
    if abs(z @ up) > 0.3:
        if z @ up < 0:
            z = -z
    elif np.cross(z, x) @ up < 0:
        z = -z
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    R_w = np.stack([x, np.cross(z, x), z], 1)
    R_part, o_part = T_part[:3, :3], T_part[:3, 3]
    q = Rotation.from_matrix(R_part.T @ R_w).as_quat()
    return ((R_part.T @ (c - o_part)).tolist(), [float(q[3]), float(q[0]), float(q[1]), float(q[2])],
            sorted(ext.tolist()))


def classify_handle(ext, catalogue: dict, tol: float = 0.01):
    """D.1.2: which declared bar this is, by its three box dimensions. Unknown shapes are rejected."""
    best, how = None, 1e9
    for key, spec in (catalogue or {}).items():
        want = sorted([float(spec["length"]), *map(float, spec["section"])])
        d = float(np.abs(np.asarray(want) - np.asarray(sorted(ext))).max())
        if d < how:
            best, how = key, d
    if best is None or how > tol:
        raise ValueError(
            f"this handle measures {np.round(1e3 * np.asarray(sorted(ext)), 1)} mm, which matches no declared bar "
            f"(closest {best!r}, off by {1e3 * how:.0f} mm). Add it to the scenario's `handles:` block and record "
            f"a reference grasp on it once (scripts/init_pose/2_reference_grasp.py).")
    return best, how


def handle_bar(stage, xc, scale, hint: str = "handle"):
    """Centre and long axis of the handle bar in the object frame (reported only)."""
    from pxr import Usd

    cands = [p for p in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()) if hint in p.GetName().lower()]
    if not cands:
        return None, None
    prim = next((p for p in cands if p.GetName() == "big_handle"), cands[0])
    pts = []
    for q in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        m = prim_mesh(q, xc)
        if m is not None and len(m.vertices):
            pts.append(m.vertices)
    if not pts:
        return None, None
    V = np.vstack(pts) * np.asarray(scale, float)
    # the longest edge of the tightest oriented box, NOT the first principal axis: the bar's mounting posts
    # drag a principal axis off the bar by ~19 deg on one appliance
    box = trimesh.PointCloud(V).convex_hull.bounding_box_oriented.primitive
    ax = box.transform[:3, :3][:, int(np.argmax(box.extents))]
    return V.mean(0).tolist(), (ax / np.linalg.norm(ax)).tolist()


def load(scenario, name: str, placement: dict | None = None, verbose: bool = True) -> dict:
    """Geometry, joint, handle and placement of one appliance of the scenario (object frame, metres)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    o = scenario.object(name)
    path = scenario.asset(o["usd"])
    scale = tuple(float(s) for s in o["scale"])
    stage = open_stage(path)
    jtype = joint_type(stage, o["joint_prim"])
    xc = UsdGeom.XformCache(Usd.TimeCode.Default())
    byname = prims_by_name(stage)
    body_prim, part_prim, joint_prim = byname[o["body_prim"]], byname[o["part_prim"]], byname[o["joint_prim"]]
    # The object frame is the prim the environment spawns -- the stage root of this USD -- NOT the body prim. A
    # body prim may carry a scale of its own (the air fryer's does), and measuring from it would divide that out.
    T_body = world_matrix(xc, body_prim)
    body = _collect(body_prim, xc, np.eye(4))
    part = _collect(part_prim, xc, np.eye(4))
    if body is None or part is None:
        raise RuntimeError(f"{name}: no geometry under {o['body_prim']!r} / {o['part_prim']!r}")
    S = np.diag([*scale, 1.0])  # the env applies this scale to the whole appliance
    body.apply_transform(S)
    part.apply_transform(S)

    J = (UsdPhysics.RevoluteJoint if jtype == "revolute" else UsdPhysics.PrismaticJoint)(joint_prim)
    axis = {"X": [1.0, 0, 0], "Y": [0, 1.0, 0], "Z": [0, 0, 1.0]}[J.GetAxisAttr().Get()]
    lower, upper = J.GetLowerLimitAttr().Get(), J.GetUpperLimitAttr().Get()
    # the part opens toward whichever limit is non-zero; if that is the negative one, about -axis
    sign = -1.0 if (upper is not None and abs(upper) < 1e-9) else 1.0
    open_axis = (np.asarray(axis, float) * sign) * np.asarray(scale, float)
    open_axis /= np.linalg.norm(open_axis)
    # the joint frame is the body prim's: lift it into the object frame like everything else
    local0 = UsdPhysics.Joint(joint_prim).GetLocalPos0Attr().Get() or (0, 0, 0)
    hinge = (T_body @ np.append(np.asarray(local0, float), 1.0))[:3] * np.asarray(scale)
    T_part = world_matrix(xc, part_prim)
    part_origin = (S @ T_part)[:3, 3]

    # The handle, found by its geometry and identified by its dimensions: only under the MOVING part (that is
    # the handle the task arm pulls), skipping deactivated prims (a swapped-out stock pull stays in the file).
    hpts = []
    for p_ in Usd.PrimRange(part_prim, Usd.TraverseInstanceProxies()):
        if "handle" not in p_.GetName().lower() or not p_.IsActive():
            continue
        for q_ in Usd.PrimRange(p_, Usd.TraverseInstanceProxies()):
            if not q_.IsActive():
                continue
            m_ = prim_mesh(q_, xc)
            if m_ is not None and len(m_.vertices):
                hpts.append(m_.vertices)
    if not hpts:
        raise ValueError(f"{name}: nothing with 'handle' in its name carries any geometry")
    HV = np.vstack(hpts) * np.asarray(scale, float)
    bar_c, bar_ax = handle_bar(stage, xc, scale)
    offset = o.get("handle_offset")
    if offset is None:  # not given: from the handle's own geometry
        if bar_c is None:
            raise ValueError(f"{name}: no handle_offset and no prim with 'handle' in its name")
        offset = (np.asarray(bar_c, float) - part_origin).tolist()
        if verbose:
            print(f"[{name}] handle_offset derived from the handle mesh: {np.round(offset, 6).tolist()}")
    handle = part_origin + np.asarray(offset, float) * np.asarray(scale, float)

    hf_pos, hf_rot, hdims = bar_frame(HV, body.bounds.mean(0), T_part)
    htype, hhow = classify_handle(hdims, scenario.handles)
    if verbose:
        print(f"[{name}] handle {np.round(1e3 * np.asarray(hdims), 1)} mm -> type {htype!r} (within {1e3 * hhow:.1f} mm)")

    spawn = np.asarray(spawn_position(name, placement), float)
    yaw = float(scenario.env["spawn_yaw_deg"])
    sb, pb = scenario.arm_bases_world()
    shoulder = scenario.shoulder_world()
    arm = scenario.robot["support_arm"]
    reach = (arm.get("reach_m", 0.0) + arm.get("hand_extent_m", 0.0)) or None
    return dict(
        name=name, task=o["task"], usd=path, body=body, part=part, jtype=jtype, axis=open_axis.tolist(),
        hinge=hinge.tolist(), limits=(lower, upper), handle=handle.tolist(), handle_offset=list(offset),
        mass=float(o["mass_kg"]), mu=float(o["mu_with_surface"]),
        handle_bar_centre=bar_c, handle_bar_axis=bar_ax,
        handle_frame=(hf_pos, hf_rot), handle_type=htype, handle_dims=hdims,
        placement=dict(placement or L.placement(name)), spawn=spawn.tolist(), spawn_yaw_deg=yaw,
        surface=scenario.env["surface"],
        support_shoulder=(world_to_object(shoulder, spawn, yaw).tolist() if shoulder is not None else None),
        support_reach=reach,
        support_arm_base=world_to_object(sb, spawn, yaw)[:2].tolist(),
        pull_arm_base=world_to_object(pb, spawn, yaw)[:2].tolist(),
    )


def opening(d: dict):
    """(travel, unit handle direction in the object frame, at(t, pts)) for an appliance from ``load``.

    Only the SIZE of the joint range is taken from the asset, never its sign (axis and limit signs are authored
    inconsistently across assets). The physical test needs no convention: opening carries the moving part away
    from the body. ``at(t, pts)`` moves points with the part to joint value ``t`` (deg or m).
    """
    from scipy.spatial.transform import Rotation as _R

    body, part = d["body"], d["part"]
    com = body.center_mass if body.is_watertight else body.vertices.mean(0)
    ax = np.asarray(d["axis"], float)
    ax = ax / max(np.linalg.norm(ax), 1e-12)
    hinge = np.asarray(d["hinge"], float)
    lo_q, hi_q = sorted(d["limits"])
    span = max(abs(lo_q), abs(hi_q), hi_q - lo_q)

    def at(t, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        if d["jtype"] == "revolute":
            R = _R.from_rotvec(ax * np.radians(t)).as_matrix()
            return (R @ pts.T).T + (hinge - R @ hinge)
        return pts + ax * t

    pc = np.asarray(part.vertices, float).mean(0)
    travel = max([span, -span], key=lambda t: float(np.linalg.norm(at(t, pc)[0][:2] - com[:2])))
    handle = np.asarray(d["handle"], float)
    dirn = at(1e-3 * travel, handle)[0] - handle  # how the handle sets off
    dirn[2] = 0.0
    if np.linalg.norm(dirn) < 1e-9:
        raise ValueError("the handle does not move horizontally when the part opens")
    return travel, dirn / np.linalg.norm(dirn), at
