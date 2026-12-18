"""Arm feasibility, eq. 10 of the paper (App. D.1): a hand pose T is realized by a configuration q if

    FK(q) = T,   q within the joint limits,   sigma_min(J(q)) > sigma_0,
    |J(q)^T F + g(q)|_i < eta tau_i^max   for every joint i,   d(q) > d_min,

with F the hand's load (task arm: the pull cap F_pull^max along the opening direction; support arm: the press
cap F_s^{n,max} down plus palm friction mu_p F_s^{n,max} along x, both signs), g(q) the gravity torque,
eta = 0.85 (task arm, with gravity) / 0.9 (support arm, gravity off as in training), sigma_0 = 0.05 and
d_min = 20 mm. FK(q) = T is the IK of cuRobo; "within limits" is a 10 deg margin to every soft limit.

This module holds the pieces (no selection logic, that is ``planner.py``):

    Scene            what the arms must clear, in the robot base frame: table, riser, body, closed moving part,
                     the part's opening sweep (+ the task hand riding along with it)
    limit_margin, ready_distance, sigma_min, min_gap      joint-space / sphere helpers (torch tensors)
    TorqueModel      point Jacobians and gravity torque from cuRobo FK by central differences, link masses and
                     centres of mass read off the PhysX articulation (needs cuRobo + a running Isaac Lab env)
    chain_urdf, link_spheres   a cuRobo model of one arm built from the live Isaac stage (needs pxr)

torch, cuRobo and pxr are imported inside the functions that use them.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .appliance_model import opening
from .geometry import box_dist, cover_spheres
from .params import FRANKA_READY, FRANKA_TORQUE_LIMITS

READY = np.asarray(FRANKA_READY)


# -- the scene ------------------------------------------------------------------------------------------------
class Scene:
    """What the arms and hands must not hit, in the robot base frame.

    ``d`` is ``appliance_model.load(...)``, ``T_b_obj`` the appliance in the base frame, ``boxes`` the table /
    riser as {name: (centre, half extents)} in the base frame. The opening sweep is the moving part's surface
    sampled at ``n_sweep`` joint values from closed to fully open."""

    def __init__(self, d, T_b_obj, boxes, n_sweep: int = 13, n_pts: int = 3000, seed: int = 0):
        self.T_b_obj = np.asarray(T_b_obj, float)
        self.T_obj_b = np.linalg.inv(self.T_b_obj)
        self.boxes = boxes
        self.body, self.part = d["body"], d["part"]
        self.travel, self.dirn_obj, at = opening(d)
        self.dirn_base = self.T_b_obj[:3, :3] @ self.dirn_obj
        rng = np.random.default_rng(seed)
        v = np.asarray(self.part.vertices, float)
        v = v[rng.choice(len(v), min(n_pts, len(v)), replace=False)]
        self.sweep_obj = np.concatenate([at(t, v) for t in np.linspace(0.0, self.travel, n_sweep)])
        self._at, self.n_sweep = at, n_sweep
        self.body_tree = cKDTree(self.to_base(trimesh.sample.sample_surface_even(self.body, 20000, seed=seed)[0]))
        self.part_tree = cKDTree(self.to_base(trimesh.sample.sample_surface_even(self.part, 8000, seed=seed)[0]))
        self.sweep_tree = cKDTree(self.to_base(self.sweep_obj))

    def to_base(self, P):
        return (self.T_b_obj[:3, :3] @ np.asarray(P, float)[:, :3].T).T + self.T_b_obj[:3, 3]

    def to_obj(self, P):
        return (self.T_obj_b[:3, :3] @ np.asarray(P, float)[:, :3].T).T + self.T_obj_b[:3, 3]

    def add_riding(self, pts_base):
        """Add what rides along with the moving part (the task hand on the handle) to the sweep, so the support
        arm also keeps clear of where the pulling hand travels."""
        Po = self.to_obj(pts_base)
        sw = np.concatenate([self._at(t, Po) for t in np.linspace(0.0, self.travel, self.n_sweep)])
        self.sweep_obj = np.concatenate([self.sweep_obj, sw])
        self.sweep_tree = cKDTree(self.to_base(self.sweep_obj))

    def sphere_clearance(self, S, which=("table", "riser", "body", "door", "sweep")) -> dict:
        """S (N, 4) xyz r in the base frame -> {name: per-sphere clearance [m]} (negative = penetration).
        Body / door / sweep use the distance to a dense surface sample (deep penetration is already excluded by
        the IK's own collision check against the same meshes)."""
        S = np.asarray(S, float).reshape(-1, 4)
        out = {nm: box_dist(S[:, :3], c, h) - S[:, 3] for nm, (c, h) in self.boxes.items() if nm in which}
        if "body" in which:
            out["body"] = self.body_tree.query(S[:, :3])[0] - S[:, 3]
        if "door" in which:
            out["door"] = self.part_tree.query(S[:, :3])[0] - S[:, 3]
        if "sweep" in which:
            out["sweep"] = self.sweep_tree.query(S[:, :3])[0] - S[:, 3]
        return out


# -- joint space ------------------------------------------------------------------------------------------------
def limit_margin(q, lo, hi):
    """(n,) smallest distance to a joint limit [rad] (torch)."""
    import torch

    return torch.minimum(q - lo, hi - q).min(-1).values


def ready_distance(q, ready=READY) -> np.ndarray:
    """Distance (rad, wrapped) of each configuration from the Franka ready posture."""
    import torch

    q = q.detach().cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
    d = (q - ready[: q.shape[-1]] + np.pi) % (2 * np.pi) - np.pi
    return np.linalg.norm(d, axis=-1)


def sigma_min(tm, q, link):
    """Smallest singular value of the 6-D Jacobian of ``link`` (finite differences on cuRobo FK)."""
    import torch

    return torch.linalg.svdvals(tm.full_jacobian(q, link))[:, -1]


def min_gap(a, b, chunk: int = 0):
    """(B,) smallest surface-to-surface gap between sphere sets ``a`` (B, N, 4) and ``b`` (M, 4) (torch)."""
    import torch

    # the pairwise block is chunk x N x M floats; keep it around 256 MB
    chunk = chunk or max(1, int(2.5e8 / (4 * max(a.shape[1] * b.shape[0], 1))))
    out = torch.empty(a.shape[0], device=a.device)
    for i in range(0, a.shape[0], chunk):
        s = a[i:i + chunk]
        d = torch.cdist(s[..., :3], b[None, :, :3].expand(s.shape[0], -1, -1))
        d = d - s[..., 3:4] - b[None, None, :, 3]
        out[i:i + chunk] = d.flatten(1).min(1).values
    return out


# -- torques (cuRobo FK) -------------------------------------------------------------------------------------------
def _rot(qwxyz):
    import torch

    w, x, y, z = qwxyz.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


class TorqueModel:
    """Joint torques of one arm chain at the given configurations, from cuRobo FK alone (no physics step).

        tm = TorqueModel(urdf_path, base, ee_link, links_with_mass, robot, tensor_args)
        J  = tm.point_jacobian(q, link, offset_in_link)   # (b, 3, dof), base frame
        g  = tm.gravity(q)                                # (b, dof), torque the motors hold against gravity
        tau = J^T F + g                                   # F applied BY the robot at that point
        tm.ratio(tau)                                     # |tau_i| / tau_i^max

    q is in the URDF's joint order (= the IK solver's), radians. Masses / CoMs come from the PhysX view of the
    Isaac Lab articulation ``robot``.
    """

    def __init__(self, urdf_path, base, ee_link, links, robot, tensor_args, eps: float = 1e-4):
        import torch
        from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
        from curobo.types.robot import RobotConfig

        masses = robot.root_physx_view.get_masses()[0].cpu().numpy()
        coms = robot.root_physx_view.get_coms()[0].cpu().numpy()[:, :3]
        names = robot.body_names
        self.links = [n for n in links if n in names]
        self.mass = torch.tensor([masses[names.index(n)] for n in self.links], **tensor_args.as_torch_dict())
        self.com = torch.tensor(np.stack([coms[names.index(n)] for n in self.links]), **tensor_args.as_torch_dict())
        cfg = RobotConfig.from_dict({"kinematics": {
            "urdf_path": urdf_path, "base_link": base, "ee_link": ee_link,
            "link_names": list(dict.fromkeys(self.links + [ee_link])),
        }}, tensor_args)
        self.model = CudaRobotModel(cfg.kinematics)
        self.joint_names = list(self.model.joint_names)
        self.dof = len(self.joint_names)
        self.eps = eps
        self.ta = tensor_args

    def poses(self, q):
        """(link positions, link quaternions wxyz, {link: index}) at the configurations ``q``."""
        s = self.model.get_state(q.contiguous())
        return s.links_position, s.links_quaternion, {n: i for i, n in enumerate(s.link_names)}

    def link_matrix(self, q1, link) -> np.ndarray:
        """4x4 base-frame pose of ``link`` at one configuration ``q1`` (shape (1, dof))."""
        P, R, ix = self.poses(q1)
        T = np.eye(4)
        T[:3, :3] = _rot(R[0, ix[link]]).cpu().numpy()
        T[:3, 3] = P[0, ix[link]].cpu().numpy()
        return T

    def _perturbed(self, q):
        import torch

        b, d = q.shape
        e = torch.eye(d, **self.ta.as_torch_dict()) * self.eps
        return torch.cat([q[:, None, :] + e[None], q[:, None, :] - e[None]], 1).reshape(-1, d)  # (b*2d, d)

    def point_jacobian(self, q, link, offset):
        import torch

        b, d = q.shape
        p, r, idx = self.poses(self._perturbed(q))
        off = torch.as_tensor(offset, **self.ta.as_torch_dict())
        x = p[:, idx[link]] + (_rot(r[:, idx[link]]) @ off)
        x = x.view(b, 2, d, 3)
        return ((x[:, 0] - x[:, 1]) / (2 * self.eps)).transpose(1, 2)  # (b, 3, d)

    def full_jacobian(self, q, link):
        """(b, 6, dof): linear velocity of the link origin and angular velocity, base frame."""
        import torch

        b, d = q.shape
        p, r, idx = self.poses(self._perturbed(q))
        x = p[:, idx[link]].view(b, 2, d, 3)
        R = _rot(r[:, idx[link]]).view(b, 2, d, 3, 3)
        dR = R[:, 0] @ R[:, 1].transpose(-1, -2)
        w = torch.stack([dR[..., 2, 1] - dR[..., 1, 2], dR[..., 0, 2] - dR[..., 2, 0], dR[..., 1, 0] - dR[..., 0, 1]], -1)
        w = w / 2.0 / (2 * self.eps)
        v = (x[:, 0] - x[:, 1]) / (2 * self.eps)
        return torch.cat([v, w], -1).transpose(1, 2)

    def gravity(self, q, g: float = 9.81):
        b, d = q.shape
        p, r, idx = self.poses(self._perturbed(q))
        ii = [idx[n] for n in self.links]
        com_w = p[:, ii] + (_rot(r[:, ii]) @ self.com[None, :, :, None]).squeeze(-1)
        V = (g * self.mass[None] * com_w[..., 2]).sum(-1).view(b, 2, d)
        return (V[:, 0] - V[:, 1]) / (2 * self.eps)  # dV/dq = torque the motors must supply

    def ratio(self, tau):
        import torch

        lim = torch.as_tensor(FRANKA_TORQUE_LIMITS[: tau.shape[-1]], **self.ta.as_torch_dict())
        return tau.abs() / lim


# -- a cuRobo arm model from the live Isaac stage -------------------------------------------------------------------
AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}


def _tf(pos, quat) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()]).as_matrix()
    t[:3, 3] = list(pos)
    return t


def _origin(t: np.ndarray) -> str:
    xyz, rpy = t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_euler("xyz")  # URDF rpy = extrinsic xyz
    return f'<origin xyz="{" ".join(map(str, xyz))}" rpy="{" ".join(map(str, rpy))}"/>'


def joint_map(stage, root: str) -> dict:
    """child link name -> (parent link name, joint prim), for every PhysX joint under ``root``."""
    from pxr import Usd, UsdPhysics

    out = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0, b1 = j.GetBody0Rel().GetTargets(), j.GetBody1Rel().GetTargets()
            if b0 and b1:
                out[b1[0].name] = (b0[0].name, prim)
    return out


def chain_urdf(stage, robot, root: str, base: str, tip: str, name: str = "bars_arm", extra_links=(),
               freeze=frozenset(), frozen_q: dict | None = None) -> tuple[str, list[str], list[str]]:
    """URDF of ``base`` -> ``tip`` (+ ``extra_links`` and their missing ancestors), read off the live stage.

    A PhysX joint places its child at T0 . J(q) . T1^-1, so every moving joint gets an intermediate frame link.
    Joints in ``freeze`` -- and any joint the articulation does not drive -- become fixed at q = 0, or at
    ``frozen_q[name]``. Reading the model from the stage keeps cuRobo and PhysX in agreement (the planner checks
    FK against the simulation). Returns (urdf text, link names, moving joints in order).
    """
    from pxr import UsdPhysics

    jmap = joint_map(stage, root)
    links = [tip]
    while links[0] != base:
        links.insert(0, jmap[links[0]][0])
    have = set(links)
    for leaf in extra_links:
        if leaf in have:
            continue
        missing, node = [], leaf
        while node not in have:
            if node not in jmap:
                raise KeyError(f"{leaf!r}: walked up to {node!r}, which has no joint under {root}")
            missing.append(node)
            node = jmap[node][0]
        links += reversed(missing)  # parents first, as the URDF needs
        have.update(missing)
    lower, upper = robot.data.soft_joint_pos_limits[0].T.tolist()
    vel = robot.data.joint_vel_limits[0].tolist()

    xml, moving = [f'<robot name="{name}"><link name="{base}"/>'], []
    for child in links[1:]:
        parent, prim = jmap[child]
        j = UsdPhysics.Joint(prim)
        t0 = _tf(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get())
        t1 = _tf(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get())
        jn = prim.GetName()
        if prim.IsA(UsdPhysics.RevoluteJoint) and jn in robot.joint_names and jn not in freeze:
            k = robot.joint_names.index(jn)
            axis = " ".join(map(str, AXES[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()]))
            xml += [
                f'<link name="{jn}_frame"/>',
                f'<joint name="{jn}" type="revolute"><parent link="{parent}"/><child link="{jn}_frame"/>{_origin(t0)}'
                f'<axis xyz="{axis}"/><limit lower="{lower[k]}" upper="{upper[k]}" velocity="{vel[k]}" effort="150"/></joint>',
                f'<link name="{child}"/>',
                f'<joint name="{jn}_fix" type="fixed"><parent link="{jn}_frame"/><child link="{child}"/>'
                f'{_origin(np.linalg.inv(t1))}</joint>',
            ]
            moving.append(jn)
        else:  # fixed mounts, and every frozen joint at q = 0 (or at frozen_q[name])
            tj = np.eye(4)
            if frozen_q and jn in frozen_q and prim.IsA(UsdPhysics.RevoluteJoint):
                ax = np.array(AXES[UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get()], float)
                tj[:3, :3] = Rotation.from_rotvec(ax * float(frozen_q[jn])).as_matrix()
            xml += [f'<link name="{child}"/>',
                    f'<joint name="{jn}" type="fixed"><parent link="{parent}"/><child link="{child}"/>'
                    f'{_origin(t0 @ tj @ np.linalg.inv(t1))}</joint>']
    xml.append("</robot>")
    return "\n".join(xml), links, moving


def link_spheres(stage, root: str, link: str, tol: float = 0.004, max_n: int = 32) -> list[dict]:
    """Spheres covering the convex hull of the link's collision meshes (its visual meshes if it has none),
    in the link frame."""
    from pxr import Usd, UsdGeom

    cache = UsdGeom.XformCache()
    to_link = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/{link}")).GetInverse()
    points = {"/collisions/": [], "/visuals/": []}
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{root}/{link}"), Usd.TraverseInstanceProxies()):
        kind = next((k for k in points if k in str(prim.GetPath())), None)
        if kind and prim.IsA(UsdGeom.Mesh):
            t = cache.GetLocalToWorldTransform(prim) * to_link
            points[kind] += [list(t.Transform(p)) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()]
    pts = points["/collisions/"] or points["/visuals/"]
    # the STL colliders are not watertight; their hull is, and errs on the safe side
    return cover_spheres(trimesh.PointCloud(pts).convex_hull, tol, max_n) if pts else []


def collision_hull_points(stage, root: str, link: str) -> np.ndarray:
    """Vertices of the convex hull of a link's collision meshes, in the link frame ((0, 3) if none)."""
    from pxr import Usd, UsdGeom

    xc = UsdGeom.XformCache()
    T_l = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/{link}")), float).T
    pts = []
    for q in Usd.PrimRange(stage.GetPrimAtPath(f"{root}/{link}"), Usd.TraverseInstanceProxies()):
        if q.IsA(UsdGeom.Mesh) and "/collisions/" in str(q.GetPath()):
            v = np.asarray(UsdGeom.Mesh(q).GetPointsAttr().Get() or [], float)
            if len(v):
                Tm = np.linalg.inv(T_l) @ np.array(xc.GetLocalToWorldTransform(q), float).T
                pts.append((Tm[:3, :3] @ v.T).T + Tm[:3, 3])
    if not pts:
        return np.zeros((0, 3))
    H = np.concatenate(pts)
    return trimesh.PointCloud(H).convex_hull.vertices if len(H) >= 4 else H
