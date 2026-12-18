"""Selection with the arms: support-hand rule step 3 (paper App. D.1.1) and task-hand rule (App. D.1.2).

Input: the support region of ``support_region.py`` (every support pose that passed D.1.1 step 1, with its
press force of step 2), the reference grasps (``handle_grasps.json``) and the support-hand model
(``hand_model.json``). Runs inside the Isaac Lab env of the appliance (kinematics, masses and the collision
geometry are read off the live stage) with cuRobo for IK and FK. Output: one planner record (the format of
``configs/init_pose/results/support_pose_<object>.json``), the start-pose file of the training env, and
optionally the whole task-hand candidate family with its verdicts.

Task hand first (D.1.2), because its initial pose is an obstacle for the support arm:
  step 1  candidates T_cand = T_handle Rot_z(theta) Trans(lambda z + v n_perp) T_ref  (reference_grasp.family);
  step 2  contact: fingers reach the bar without penetrating it, the hand clears the table (grasp.GraspContact);
          the closing test in simulation is a separate run (candidate_check.py, scripts/init_pose/5_*);
  step 3  keep the candidates some q_task realizes (eq. 10: IK against the scene, 10 deg joint-limit margin,
          sigma_min > 0.05, arm links >= d_min from table / riser / body / closed door, pull cap + gravity
          < 0.85 tau_max), take the largest torque margin; within 5 percentage points the configuration
          closest to the Franka ready posture.
Then the support hand (D.1.1 step 3): sort the support poses by press force, ties by distance to the handle,
and take the first one some q_sup realizes (eq. 10: IK with tight tolerances, press cap + palm friction
< 0.9 tau_max with gravity off, 10 deg limit margin, sigma_min > 0.05, arm links >= d_min from the scene
including the opening sweep and the task hand riding along with it, and arm + hand >= d_min from the task
arm at its initial pose).

Isaac Lab, cuRobo and torch are imported inside ``plan``; run it through ``scripts/init_pose/4_plan.py``.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from . import appliance_model
from . import arm_rules as AR
from . import params as P
from . import reference_grasp as RG
from . import scenario as SC
from . import start_pose as SP
from .geometry import mat_to_wxyz, pose_matrix, prim_mesh, rz, trans
from .grasp import GraspContact, contact_verdicts


def add_args(parser):
    """The planner's command line (added before AppLauncher's own arguments)."""
    g = parser.add_argument_group("inputs")
    # not required=True: AppLauncher.add_app_launcher_args parses the known args before --help is handled
    g.add_argument("--object", default=None, choices=["microwave", "airfryer", "fridge"], help="required")
    g.add_argument("--region", default=str(SC.WORK_DIR / "support_region.json"), help="output of 3_support_region.py")
    g.add_argument("--hand-model", default=str(SC.DEFAULT_HAND_MODEL), help="output of 1_hand_model.py")
    g.add_argument("--grasps", default=str(SC.DEFAULT_GRASPS), help="reference grasps (2_reference_grasp.py)")
    g.add_argument("--scenario", default=str(SC.DEFAULT_SCENARIO))
    g.add_argument("--ik-reference", default=None,
                   help="json {object: {arm joint: rad}}: arm angles the env is reset to before planning; cuRobo "
                        "uses them as the IK retract (null-space) configuration. Default: the start-pose file. "
                        "configs/init_pose/results/r5_ik_reference.json reproduces the released runs")
    g = parser.add_argument_group("outputs")
    g.add_argument("--out", default=None, help="start pose in the configs/start_poses schema "
                                               "(default logs/init_pose/<object>_start_pose.json)")
    g.add_argument("--record-out", default=None, help="full planner record (default logs/init_pose/support_pose_<object>.json)")
    g.add_argument("--family-out", default=None,
                   help="every task-hand candidate with its verdict (default logs/init_pose/family_<object>.json)")
    g = parser.add_argument_group("forces (default: the scenario's release_N x 1.15 and press_cap_N)")
    g.add_argument("--pull-n", type=float, default=0.0, help="F_pull^max, N")
    g.add_argument("--press-n", type=float, default=0.0, help="F_s^{n,max}, N")
    g.add_argument("--palm-mu", type=float, default=P.MU_PALM, help="mu_p: palm friction share of the press")
    g = parser.add_argument_group("task hand (D.1.2)")
    g.add_argument("--fam-rot", default=",".join(map(str, P.FAMILY_ROT_DEG)), help="theta, deg: start,stop,step")
    g.add_argument("--fam-slide", default=",".join(map(str, P.FAMILY_SLIDE_M)), help="lambda, m: start,stop,step")
    g.add_argument("--fam-backoff", default=",".join(map(str, P.FAMILY_BACKOFF_M)), help="v, m: start,stop,step")
    g.add_argument("--left-target", type=float, default=P.ETA_TASK, help="eta of the task arm (pull cap + gravity)")
    g.add_argument("--left-seeds", type=int, default=P.TASK_IK_SEEDS)
    g.add_argument("--left-return", type=int, default=P.TASK_RETURN_SEEDS)
    g.add_argument("--hand-table-clearance", type=float, default=P.HAND_TABLE_CLEARANCE, help="m, hand to table / riser")
    g.add_argument("--finger-override", default=None, help="'joint=value,...' replaces the grasp's finger angles")
    g = parser.add_argument_group("support hand (D.1.1 step 3)")
    g.add_argument("--right-target", type=float, default=P.ETA_SUPPORT, help="eta of the support arm (press + friction)")
    g.add_argument("--max-candidates", type=int, default=P.MAX_SUPPORT_CANDIDATES)
    g.add_argument("--ik-seeds", type=int, default=P.SUPPORT_IK_SEEDS)
    g.add_argument("--right-return", type=int, default=P.SUPPORT_RETURN_SEEDS)
    g.add_argument("--ik-pos-tol", type=float, default=P.SUPPORT_IK_POS_TOL)
    g.add_argument("--ik-rot-tol", type=float, default=P.SUPPORT_IK_ROT_TOL)
    g.add_argument("--ik-chunk", type=int, default=100, help="support IK problems per solve (GPU memory)")
    g.add_argument("--arm-clearance", type=float, default=P.CORRIDOR_CLEARANCE, help="m, support arm + hand to the task arm")
    g = parser.add_argument_group("both arms (eq. 10)")
    g.add_argument("--clearance", type=float, default=P.D_MIN, help="d_min, m: arm links to the scene")
    g.add_argument("--min-limit-margin-deg", type=float, default=P.LIMIT_MARGIN_DEG)
    return parser


def _floats(s):
    return [float(v) for v in str(s).split(",")]


def rigid_from_prim(stage, path):
    """Local-to-world of a prim with any scale divided out (checked to be rotation x scale), and the scale."""
    from pxr import UsdGeom

    m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)), dtype=float).T
    s = np.linalg.norm(m[:3, :3], axis=0)
    R = m[:3, :3] / s
    skew = float(np.abs(R.T @ R - np.eye(3)).max())
    if skew > 1e-6:
        print(f"[frame] WARNING: {path} is not rotation x scale; the frame is off orthonormal by {skew:.2e}")
    t = np.eye(4)
    t[:3, :3] = R
    t[:3, 3] = m[:3, 3]
    return t, s


def check_hand_frame(stage, root: str, palm_body: str, T_palm_in_tool):
    """The tool frame of hand_model.json is defined on the stand-alone hand USD; the robot references that hand
    in. Re-derive the fingertip pad plane and the palm-pad centre from the ROBOT asset and check they land where
    the tool frame says."""
    from pxr import Usd, UsdGeom

    xc = UsdGeom.XformCache()
    T_w_palm = np.array(xc.GetLocalToWorldTransform(stage.GetPrimAtPath(f"{root}/{palm_body}")), dtype=float).T
    w_to_tool = np.linalg.inv(T_w_palm @ np.linalg.inv(T_palm_in_tool))

    def pts(link):
        out = []
        for p in Usd.PrimRange(stage.GetPrimAtPath(f"{root}/{link}"), Usd.TraverseInstanceProxies()):
            if p.IsA(UsdGeom.Mesh) and "/collisions/" in str(p.GetPath()):
                m = np.array(xc.GetLocalToWorldTransform(p), dtype=float).T
                v = np.asarray([list(q) for q in UsdGeom.Mesh(p).GetPointsAttr().Get()], float)
                out.append((w_to_tool @ m @ np.c_[v, np.ones(len(v))].T).T[:, :3])
        return np.concatenate(out) if out else np.zeros((0, 3))

    per = {n: pts(n) for n in (f"right_{f}_force_sensor_{i}" for f in ("index", "middle", "ring", "little") for i in (1, 2, 3))}
    tips = np.concatenate(list(per.values()))
    palm = pts("right_palm_force_sensor")
    lows = np.array([v[:, 2].min() for v in per.values()])  # each pad's lowest point: a tilt shows as a spread
    dz, tilt = abs(float(lows.min())), float(lows.max() - lows.min())
    dxy = float(np.linalg.norm(palm.mean(0)[:2]))
    span = float(np.linalg.norm(tips[:, :2].max(0) - tips[:, :2].min(0)))
    print(f"[frame] robot asset vs tool hand frame: lowest pad {1e3 * dz:.2f} mm off the plane, pads spread "
          f"{1e3 * tilt:.2f} mm over a {1e3 * span:.0f} mm span, palm-pad centre off by {1e3 * dxy:.2f} mm")
    assert dz < 2e-3 and dxy < 5e-3, "the hand in the robot asset is not the hand hand_model.json was built from"
    if tilt >= 2e-3:
        print(f"[frame] the pads are not coplanar ({1e3 * tilt:.1f} mm across them): the hand rests on its lowest one")


def signed_clearance(mesh, pts, rad):
    """Smallest (distance to the surface - radius) per sphere; negative means inside the mesh."""
    _, d, _ = trimesh.proximity.closest_point(mesh, pts)
    if mesh.is_watertight:
        d = np.where(mesh.contains(pts), -d, d)
    return d - rad


def plan(args, simulation_app=None) -> dict:
    """Run the task-hand and support-hand selection for ``args.object``; write the outputs; return the record.

    With a window (no ``--headless``) and ``simulation_app`` given, the result is shown until the window closes."""
    import gymnasium as gym
    import torch
    import isaaclab.sim as sim_utils
    from curobo.types.base import TensorDeviceType
    from curobo.types.math import Pose
    from curobo.types.robot import RobotConfig
    from curobo.util.usd_helper import UsdHelper
    from curobo.wrap.reacher.ik_solver import IKSolver, IKSolverConfig
    from isaaclab.utils.math import quat_error_magnitude, subtract_frame_transforms
    from pxr import Usd, UsdGeom

    from .. import layout as L
    from .sim_env import env_cfg

    name = args.object
    S = SC.load(args.scenario)
    ROOT, ENV, BASE = S.robot["stage_root"], S.env["env_root"], S.robot["base_link"]
    TA, SA, SH = S.robot["task_arm"], S.robot["support_arm"], S.robot["support_hand"]
    PULL_EE, PALM = TA["ee_link"], SA["ee_link"]
    work = SC.WORK_DIR
    out_path = Path(args.out or work / f"{name}_start_pose.json")
    record_path = Path(args.record_out or work / f"support_pose_{name}.json")
    family_path = Path(args.family_out or work / f"family_{name}.json")
    for p in (out_path, record_path, family_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    region = json.load(open(args.region))
    if name not in region or not region[name].get("feasible"):
        raise SystemExit(f"{args.region}: no feasible support region for {name}")
    R = region[name]
    cand = np.asarray(R["candidates"]["rows"], float)  # x, y, z_surface, yaw, press_N, handle_dist
    pull_cap, press_cap = S.force_limits(name)
    pull_n, press_n = args.pull_n or pull_cap, args.press_n or press_cap
    print(f"[force] {name}: pull cap {pull_n:.1f} N, press cap {press_n:.1f} N")
    hand = json.load(open(args.hand_model))
    lift = (hand["lift_mm"] + float(SH.get("safety_lift_mm", 0.0))) / 1000.0
    print(f"[right] the hand starts {1e3 * lift:.1f} mm above the surface ({hand['lift_mm']:.1f} mm from the hand's own "
          f"shape + {float(SH.get('safety_lift_mm', 0.0)):.1f} mm safety margin)")
    T_palm_in_tool = np.asarray(hand["T_palm_in_tool"], float)
    print(f"[region] {name}: {len(cand)} poses passed the contact rules, press force {cand[:, 4].min():.1f} .. "
          f"{cand[:, 4].max():.1f} N")

    # -------------------------------------------------------------------------------------- the env
    placement = dict(R.get("placement") or L.placement(name))
    reset = None
    if args.ik_reference:
        reset = dict(L.contact_pose(name))
        reset.update({k: float(v) for k, v in json.load(open(args.ik_reference))[name].items()})
        print(f"[env  ] arms reset to {args.ik_reference} ({name}) before planning: the IK retract configuration")
    cfg = env_cfg(name, device=getattr(args, "device", None) or "cuda:0", placement=placement, joint_pos=reset)
    env = gym.make(cfg_task(name), cfg=cfg)
    u = env.unwrapped
    env.reset()
    robot = u.scene["robot"]
    stage = sim_utils.get_current_stage()
    tensor_args = TensorDeviceType()

    check_hand_frame(stage, ROOT, PALM, T_palm_in_tool)
    rh_ids, rh_names = robot.find_joints(["right_(index|middle|ring|little|thumb)_.*"], preserve_order=True)
    rh_q = robot.data.joint_pos[0, rh_ids].cpu().numpy()
    print(f"[hand ] support hand joints after reset: max |q| = {np.degrees(np.abs(rh_q)).max():.2f} deg over {len(rh_ids)} joints"
          + ("" if np.abs(rh_q).max() < 1e-3 else f" -- NOT flat: {dict(zip(rh_names, np.round(np.degrees(rh_q), 1)))}"))

    # the appliance frame the region is expressed in: the spawned appliance prim, scale divided out
    T_w_obj, scale = rigid_from_prim(stage, f"{ENV}/object")
    spawn = np.asarray(R["spawn"]["pos"], float)
    off_mm = 1e3 * np.linalg.norm(T_w_obj[:3, 3] - spawn)
    print(f"[frame] appliance in sim at {np.round(T_w_obj[:3, 3], 4)}, scale {np.round(scale, 4)}; the support region "
          f"assumed {np.round(spawn, 4)} (off by {off_mm:.1f} mm)")
    if off_mm > 1.0:
        raise SystemExit("the support region was computed for another placement; rerun 3_support_region.py with it")
    root_pos, root_quat = robot.data.root_pos_w[:1], robot.data.root_quat_w[:1]
    T_w_base = pose_matrix(root_pos[0].cpu().numpy(), root_quat[0].cpu().numpy())
    T_base_w = np.linalg.inv(T_w_base)
    T_b_obj = T_base_w @ T_w_obj
    env_origin = u.scene.env_origins[0].cpu().numpy()
    if np.abs(T_w_base[:3, 3] - env_origin).max() > 1e-6 or np.abs(T_w_base[:3, :3] - np.eye(3)).max() > 1e-6:
        print("[frame] WARNING: the robot root is not at the env origin; the table / riser boxes assume it is")

    usd = UsdHelper()
    usd.load_stage(stage)
    world = usd.get_obstacles_from_stage(
        only_paths=[f"{ENV}/{n}" for n in S.env["obstacles"] if stage.GetPrimAtPath(f"{ENV}/{n}").IsValid()],
        reference_prim_path=f"{ROOT}/{BASE}").get_collision_check_world()
    print(f"[world] {len(world.cuboid or [])} cuboids, {len(world.mesh or [])} meshes")

    # table / riser boxes (robot base frame = env frame)
    boxes = {"table": ((u.scene["table"].data.root_pos_w[0] - u.scene.env_origins[0]).cpu().numpy(),
                       np.asarray(u.cfg.scene.table.spawn.size, float) / 2)}
    if "riser" in u.scene.keys():
        boxes["riser"] = ((u.scene["riser"].data.root_pos_w[0] - u.scene.env_origins[0]).cpu().numpy(),
                          np.asarray(u.cfg.scene.riser.spawn.size, float) / 2)

    d = appliance_model.load(S, name, placement)
    # The scene both arms must clear, built before either arm is planned. (Old code built it inside the task-hand
    # search only, so the support-arm check crashed when that search was switched off.)
    scene = AR.Scene(d, T_b_obj, boxes)
    print(f"[rules] opening sweep: {scene.travel:+.3f} ({'deg' if d['jtype'] == 'revolute' else 'm'}), the handle sets off "
          f"along {np.round(scene.dirn_base, 3)} (robot frame)")

    # ------------------------------------------------------------------ the task arm's cuRobo model
    hand_patterns = TA["hand_links"]
    hand_links = [b for b in robot.body_names if any(re.fullmatch(p, b) for p in hand_patterns)]
    if not hand_links:
        raise SystemExit(f"hand_links matched nothing on this robot: {hand_patterns}")
    arm_ids_l, arm_names_l = robot.find_joints(TA["joints"], preserve_order=True)
    hand_frozen = frozenset(robot.joint_names) - frozenset(arm_names_l)
    hq = {n: float(robot.data.joint_pos[0, robot.joint_names.index(n)]) for n in hand_frozen}
    grasp = RG.load_grasp(args.grasps, d["handle_type"])
    print(f"[left ] handle type {d['handle_type']!r}; reference grasp recorded on {', '.join(grasp['measured_on'])}")
    finger_q = dict(grasp.get("hand_joints", {}))
    if args.finger_override:
        finger_q.update({kv.split("=")[0]: float(kv.split("=")[1]) for kv in args.finger_override.split(",")})
        print(f"[left ] finger override: {args.finger_override}")
    # the fingers are part of the grasp: frozen at the grasp's angles in every model below, and output with it
    hq.update({k: float(v) for k, v in finger_q.items() if k in hq})
    qq = robot.data.joint_pos.clone()
    for k, v in finger_q.items():
        if k in robot.joint_names:
            qq[0, robot.joint_names.index(k)] = float(v)
    robot.write_joint_state_to_sim(qq, torch.zeros_like(qq))
    print(f"[left ] task-hand fingers frozen at the grasp's own joint values ({len(finger_q)} joints)")
    urdf_l, links_l, _ = AR.chain_urdf(stage, robot, ROOT, BASE, PULL_EE, name="bars_left", freeze=hand_frozen,
                                       extra_links=hand_links, frozen_q=hq)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f_l:
        f_l.write(urdf_l)
    sph_l = {k: s for k in links_l[2:] if (s := AR.link_spheres(stage, ROOT, k))}
    q0_l = robot.data.joint_pos[0, arm_ids_l].tolist()

    def left_cfg(links):
        sub = {k: sph_l[k] for k in links}
        return RobotConfig.from_dict({"kinematics": {
            "urdf_path": f_l.name, "base_link": BASE, "ee_link": PULL_EE, "collision_link_names": list(sub),
            "collision_spheres": sub, "collision_sphere_buffer": 0.005, "self_collision_ignore": {},
            "self_collision_buffer": {},
            "cspace": {"joint_names": arm_names_l, "retract_config": q0_l, "null_space_weight": [1.0] * len(arm_names_l),
                       "cspace_distance_weight": [1.0] * len(arm_names_l), "max_jerk": 500.0, "max_acceleration": 15.0},
        }}, tensor_args)

    # forward kinematics only (the task arm's configuration is given, not solved for)
    fk_l = IKSolver(IKSolverConfig.load_from_robot_config(left_cfg(list(sph_l)), None, tensor_args, num_seeds=1,
                                                          self_collision_check=False, self_collision_opt=False,
                                                          use_cuda_graph=False))
    fk = fk_l.fk(tensor_args.to_device([q0_l]))
    b = robot.body_names.index(PULL_EE)
    pos_b, quat_b = subtract_frame_transforms(root_pos, root_quat, robot.data.body_pos_w[:1, b], robot.data.body_quat_w[:1, b])
    err = (fk.ee_position.view(1, 3) - pos_b).norm().item()
    print(f"[left ] cuRobo vs Isaac {PULL_EE}: {1e3 * err:.3f} mm, "
          f"{np.degrees(quat_error_magnitude(fk.ee_quaternion.view(1, 4), quat_b).item()):.3f} deg")
    assert err < 1e-3, "cuRobo kinematics disagree with the simulation (task arm)"

    # ------------------------------------------------------------------ D.1.2: the task hand
    T_ref = RG.with_backoff(np.asarray(grasp["hand_in_handle"], float), float(TA.get("safety_backoff_mm", 0.0)) / 1000.0)
    print(f"[left ] starting {TA.get('safety_backoff_mm', 0.0):.0f} mm back from the reference grasp, along "
          f"{np.round(RG.radial_unit(T_ref), 2)} of the handle frame")
    off, rot = d["handle_frame"]
    T_b_handle = T_base_w @ RG.handle_frame_world(u.scene["object"], S.object(name)["part_prim"], off, rot)
    tm_l = AR.TorqueModel(f_l.name, BASE, PULL_EE, links_l, robot, tensor_args)
    q0 = torch.tensor([q0_l], device=tensor_args.device)
    hand_like = [k for k in sph_l if not k.startswith("left_link")]  # hand + adapter (rigid: fingers frozen)
    mk = AR.TorqueModel(f_l.name, BASE, PULL_EE, list(dict.fromkeys(hand_like + [PULL_EE])), robot, tensor_args)
    Pq, Rq, ix = mk.poses(q0)

    def T_of(link):
        T = np.eye(4)
        T[:3, :3] = AR._rot(Rq[0, ix[link]]).cpu().numpy()
        T[:3, 3] = Pq[0, ix[link]].cpu().numpy()
        return T

    T_ee_inv = np.linalg.inv(T_of(PULL_EE))
    sp, sp_link, hull, hull_link = [], [], [], []
    for k in hand_like:
        if k not in ix:
            continue
        Tk = T_ee_inv @ T_of(k)
        for s in sph_l[k]:
            sp.append([*(Tk[:3, :3] @ np.asarray(s["center"]) + Tk[:3, 3]), s["radius"]])
            sp_link.append(k)
        H = AR.collision_hull_points(stage, ROOT, k)
        if len(H):
            hull.append((Tk[:3, :3] @ H.T).T + Tk[:3, 3])
            hull_link += [k] * len(H)
    print(f"[fam  ] {len(sp)} hand/adapter spheres over {len(set(sp_link))} links")
    # the handle's OWN mesh from the stage (not its box: a bar on posts leaves the space the fingers go through empty)
    part_name = S.object(name)["part_prim"]
    xc = UsdGeom.XformCache()
    hms = []
    for q in Usd.PrimRange(stage.GetPrimAtPath(f"{ENV}/object/{part_name}"), Usd.TraverseInstanceProxies()):
        if not q.IsActive() or "handle" not in str(q.GetPath()).split(part_name)[-1].lower() or not q.IsA(UsdGeom.Mesh):
            continue
        m = prim_mesh(q, xc)
        if m is not None and len(m.vertices):
            hms.append(trimesh.Trimesh((T_base_w[:3, :3] @ m.vertices.T).T + T_base_w[:3, 3], m.faces, process=True))
    hmesh = trimesh.util.concatenate(hms)
    hmesh.fix_normals()
    print(f"[fam  ] handle mesh: {len(hms)} prims, {len(hmesh.faces)} faces, watertight {hmesh.is_watertight}, "
          f"extents {np.round(hmesh.extents, 3)}")
    gc = GraspContact(np.asarray(sp), sp_link, np.concatenate(hull), hull_link, hmesh, d["handle_dims"], T_b_handle, boxes,
                      d["body"], d["part"], T_b_obj)

    cands = RG.family(T_ref, _floats(args.fam_rot), _floats(args.fam_slide), _floats(args.fam_backoff))
    for c in cands:
        c["T_b"] = T_b_handle @ c["T_h"]
    ref_touch, ref_pen, ref_hull = gc.reference(T_b_handle @ T_ref)
    print(f"[fam  ] reference grasp: {ref_touch} spheres within 5 mm of the bar, deepest {1e3 * ref_pen:+.1f} mm; collider "
          f"hulls vs the handle mesh: deepest {1e3 * ref_hull:+.1f} mm")
    ref_c = gc.measure(dict(T_b=T_b_handle @ T_ref))
    for c in cands:
        gc.measure(c)
    contact_verdicts(cands, ref_touch, ref_pen, ref_c["door_pen_mm"], args.hand_table_clearance)

    # step 3: IK for every candidate, arm links clear of the scene; eq. 10 on every returned configuration
    arm_l = [k for k in sph_l if k.startswith("left_link")]
    ik_fam = IKSolver(IKSolverConfig.load_from_robot_config(
        left_cfg(arm_l), world, tensor_args, num_seeds=args.left_seeds, position_threshold=P.TASK_IK_POS_TOL,
        rotation_threshold=P.TASK_IK_ROT_TOL, self_collision_check=False, self_collision_opt=False,
        collision_cache={"obb": 30, "mesh": 10}, use_cuda_graph=False))
    sn = list(ik_fam.kinematics.joint_names)
    assert sn == list(tm_l.joint_names), (sn, tm_l.joint_names)
    ids = [robot.joint_names.index(n) for n in sn]
    lo_l, hi_l = robot.data.soft_joint_pos_limits[0, ids].T
    F_pull = pull_n * torch.tensor(scene.dirn_base, dtype=torch.float32, device=tensor_args.device)
    grip = TA["grasp_frame"]["offset"]
    K = args.left_return
    for i0 in range(0, len(cands), 40):
        chunk = cands[i0:i0 + 40]
        Tg = np.stack([c["T_b"] for c in chunk])
        r_ = ik_fam.solve_batch(Pose(tensor_args.to_device(Tg[:, :3, 3].copy()),
                                     tensor_args.to_device(np.stack([mat_to_wxyz(T[:3, :3]) for T in Tg]))), return_seeds=K)
        okm = r_.success.view(len(chunk), K)
        Qs = r_.solution.view(len(chunk), K, -1)
        for j, c in enumerate(chunk):
            Q = Qs[j][okm[j]]
            c["ik_ok"] = bool(len(Q))
            if not len(Q):
                continue
            J = tm_l.point_jacobian(Q, PULL_EE, grip)
            tq = torch.einsum("bij,i->bj", J, F_pull)
            rt = tm_l.ratio(tq + tm_l.gravity(Q))  # real arm: pull + gravity
            rs = tm_l.ratio(tq)                    # simulation: gravity off
            mg = AR.limit_margin(Q, lo_l, hi_l)
            okl = mg >= math.radians(args.min_limit_margin_deg)
            c["limit_ok"] = bool(okl.any())
            sg = AR.sigma_min(tm_l, Q, PULL_EE)
            oks = sg >= P.SIGMA0
            spheres = ik_fam.fk(Q).link_spheres_tensor.cpu().numpy().reshape(-1, 4)  # arm links only
            # the task arm rides along with the door / drawer, so its links are in the opening sweep by design
            clr = scene.sphere_clearance(spheres, which=("table", "riser", "body", "door"))
            cmin = np.min(np.stack([v.reshape(len(Q), -1).min(1) for v in clr.values()]), 0)
            okc = torch.as_tensor(cmin >= args.clearance, device=Q.device)
            c["arm_ok"] = bool((okl & oks & okc).any())
            rd = torch.as_tensor(AR.ready_distance(Q), device=Q.device)
            bad = (~okl | ~oks | ~okc).float()
            rmax = rt.max(1).values + 10.0 * bad
            near = rmax <= rmax.min() + P.TORQUE_TIE  # most torque margin; within 5 %p, the most natural branch
            k = int(torch.where(near, rd, torch.full_like(rd, 1e9)).argmin())
            c.update(sigma_min=float(sg[k]), arm_clear_mm=float(1e3 * cmin[k]), ready_dist=float(rd[k]),
                     q=Q[k].cpu().numpy().tolist(), real=rt[k].cpu().numpy().tolist(), sim=rs[k].cpu().numpy().tolist(),
                     real_max=float(rt[k].max()), limit_margin_deg=math.degrees(float(mg[k])))
            c["torque_ok"] = c["arm_ok"] and c["real_max"] <= args.left_target
    for c in cands:
        c["verdict"] = ("contact lost" if not c["contact_ok"] else "penetration" if not c["pen_ok"]
                        else "clearance" if not c["clear_ok"] else "IK" if not c.get("ik_ok")
                        else "joint limit" if not c.get("limit_ok") else "arm clearance/sigma" if not c.get("arm_ok")
                        else "torque" if not c.get("torque_ok") else "ok")
    ok_c = [c for c in cands if c["verdict"] == "ok"]
    print(f"[fam  ] {len(cands)} candidates: {dict(Counter(c['verdict'] for c in cands))}")
    taught_c = next((c for c in cands if abs(c["rot_deg"]) < 1e-9 and abs(c["slide_m"]) < 1e-9 and c["backoff_m"] < 1e-9), None)
    if taught_c is not None:
        print(f"[fam  ] reference (0 deg, 0 mm, 0 mm): verdict {taught_c['verdict']}, real {100 * taught_c.get('real_max', np.nan):.1f} %, "
              f"clearance {taught_c['clear_min_mm']:.1f} mm ({taught_c['clear_worst']}, {taught_c['clear_link']})")
    pool = ok_c or [c for c in cands if c["contact_ok"] and c.get("ik_ok") and c.get("limit_ok")]
    if not pool:
        raise SystemExit("[fam  ] no task-hand candidate keeps the contact and is reachable")
    best_real = min(c.get("real_max", 9) for c in pool)
    best_c = min((c for c in pool if c.get("real_max", 9) <= best_real + P.TORQUE_TIE), key=lambda c: c.get("ready_dist", 9))
    print(f"[fam  ] chosen: rot {best_c['rot_deg']:+.0f} deg, slide {1e3 * best_c['slide_m']:+.0f} mm, back-off "
          f"{1e3 * best_c['backoff_m']:.0f} mm, real {100 * best_c['real_max']:.1f} % (joint {int(np.argmax(best_c['real'])) + 1}), "
          f"sim {100 * max(best_c['sim']):.1f} %, hand clearance {best_c['clear_min_mm']:.1f} mm ({best_c['clear_worst']}), "
          f"arm clearance {best_c.get('arm_clear_mm', float('nan')):.1f} mm, sigma {best_c.get('sigma_min', float('nan')):.3f}, "
          f"bar penetration {best_c['bar_pen_hull_mm']:.1f} mm, limit margin {best_c['limit_margin_deg']:.1f} deg, "
          f"{'meets all rules' if ok_c else 'BEST AVAILABLE, not all rules met'}")
    # the pulling hand rides with the door / drawer: its path joins the sweep the support arm avoids
    _, P_ride = gc.bar_check(best_c["T_b"])
    scene.add_riding(P_ride[:, :3])
    print(f"[rules] task hand's path added to the opening sweep ({len(P_ride)} spheres x {scene.n_sweep} steps)")
    q_sel_l = np.asarray(best_c["q"])
    q_task = np.array([q_sel_l[sn.index(n)] for n in arm_names_l])
    left_report = dict(real_ratio=np.round(best_c["real"], 3).tolist(), sim_ratio=np.round(best_c["sim"], 3).tolist(),
                       limit_margin_deg=best_c["limit_margin_deg"], rot_deg=best_c["rot_deg"], slide_m=best_c["slide_m"],
                       backoff_m=best_c["backoff_m"], clearance_mm=best_c["clear_min_mm"], clearance_worst=best_c["clear_worst"],
                       all_filters=bool(ok_c), sigma_min=best_c.get("sigma_min"), arm_clear_mm=best_c.get("arm_clear_mm"),
                       ready_dist=best_c.get("ready_dist"), bar_pen_mm=best_c.get("bar_pen_hull_mm"), verdict=best_c["verdict"])
    _, P_ref = gc.bar_check(T_b_handle @ T_ref)
    rng = np.random.default_rng(0)
    bv = (T_b_obj @ np.c_[d["body"].vertices, np.ones(len(d["body"].vertices))].T).T[:, :3]
    pv = (T_b_obj @ np.c_[d["part"].vertices, np.ones(len(d["part"].vertices))].T).T[:, :3]
    geo = dict(taught_spheres=P_ref.tolist(), chosen_spheres=P_ride.tolist(), sphere_links=list(map(str, sp_link)),
               boxes={k: [v[0].tolist(), v[1].tolist()] for k, v in boxes.items()},
               body_pts=bv[rng.choice(len(bv), min(4000, len(bv)), replace=False)].tolist(),
               part_pts=pv[rng.choice(len(pv), min(4000, len(pv)), replace=False)].tolist(),
               taught_clear=ref_c["clear_mm"], chosen_clear=best_c["clear_mm"], taught_clear_link=ref_c["clear_link_by"],
               chosen_clear_link=best_c["clear_link_by"])
    with open(family_path, "w") as f:
        json.dump(dict(appliance=name, taught=dict(n_touch=ref_touch, pen_mm=1e3 * ref_pen), geometry=geo, target=args.left_target,
                       clearance_mm=1e3 * args.clearance,
                       chosen=dict(rot_deg=best_c["rot_deg"], slide_m=best_c["slide_m"], backoff_m=best_c["backoff_m"]),
                       candidates=[{k: v for k, v in c.items() if k not in ("T_h", "T_b")} for c in cands]),
                  f, indent=1, default=float)
    print(f"[fam  ] wrote {family_path}")

    hand_ids, hand_names = robot.find_joints(hand_patterns, preserve_order=True)
    q_hand = robot.data.joint_pos[0, hand_ids].cpu().numpy()
    for n, v in finger_q.items():
        if n in hand_names:
            q_hand[hand_names.index(n)] = v
    print("[left ] start pose: " + ", ".join(f"{n}={np.degrees(v):.1f}" for n, v in zip(arm_names_l, q_task)))
    corridor = fk_l.fk(tensor_args.to_device([q_task.tolist()])).link_spheres_tensor.reshape(-1, 4)
    corridor = corridor[corridor[:, 3] > 0]
    print(f"[left ] obstacle for the support arm: that one configuration, {corridor.shape[0]} spheres")
    cb = corridor.cpu().numpy()
    ph = (np.linalg.inv(T_b_handle)[:3, :3] @ cb[:, :3].T).T + np.linalg.inv(T_b_handle)[:3, 3]
    outside = np.linalg.norm(np.maximum(np.abs(ph) - gc.half, 0.0), axis=1) - cb[:, 3]
    touch = outside < P.TOUCH_DIST
    print(f"[left ] hand vs the bar: {int(touch.sum())} spheres within 5 mm, closest {1e3 * outside.min():+.1f} mm"
          + (f", along the bar {1e3 * ph[touch, 2].min():+.0f} .. {1e3 * ph[touch, 2].max():+.0f} mm" if touch.any() else
             " -- the hand is not on the handle"))

    # ------------------------------------------------------------------ D.1.1 step 3: the support hand
    urdf_r, links_r, _ = AR.chain_urdf(stage, robot, ROOT, BASE, PALM, name="bars_right")
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f_r:
        f_r.write(urdf_r)
    # the hand is left out of the arm's collision model against the appliance: its pads are meant to touch and
    # step 1 already put every other part of it over free air
    sph_r = {k: s for k in links_r[2:] if k != PALM and (s := AR.link_spheres(stage, ROOT, k))}
    arm_ids_r, arm_names_r = robot.find_joints(SA["joints"], preserve_order=True)
    q0_r = robot.data.joint_pos[0, arm_ids_r].tolist()
    cfg_r = RobotConfig.from_dict({"kinematics": {
        "urdf_path": f_r.name, "base_link": BASE, "ee_link": PALM, "collision_link_names": list(sph_r),
        "collision_spheres": sph_r, "collision_sphere_buffer": 0.005, "self_collision_ignore": {}, "self_collision_buffer": {},
        "cspace": {"joint_names": arm_names_r, "retract_config": q0_r, "null_space_weight": [1.0] * len(arm_names_r),
                   "cspace_distance_weight": [1.0] * len(arm_names_r), "max_jerk": 500.0, "max_acceleration": 15.0},
    }}, tensor_args)
    print(f"[right] chain {' -> '.join(links_r)}; {len(sph_r)} collision links, {sum(map(len, sph_r.values()))} spheres")
    ik = IKSolver(IKSolverConfig.load_from_robot_config(
        cfg_r, world, tensor_args, num_seeds=args.ik_seeds, position_threshold=args.ik_pos_tol,
        rotation_threshold=args.ik_rot_tol, self_collision_check=False, self_collision_opt=False,
        collision_cache={"obb": 30, "mesh": 10}, use_cuda_graph=False))

    order = np.lexsort((cand[:, 5], cand[:, 4]))  # least force first, then nearest the handle
    if len(order) > args.max_candidates:
        order = order[:args.max_candidates]
        print(f"[right] capped at the {len(order)} lowest-force poses")
    sub = cand[order]
    T_b_tool = np.stack([T_b_obj @ trans([x, y, z + lift]) @ rz(a) for x, y, z, a in sub[:, :4]])
    T_b_palm = np.einsum("bij,jk->bik", T_b_tool, T_palm_in_tool)
    pos_all = tensor_args.to_device(T_b_palm[:, :3, 3].copy())
    quat_all = tensor_args.to_device(np.stack([mat_to_wxyz(T[:3, :3]) for T in T_b_palm]))
    K = args.right_return
    ok_list, sols, t_ik = [], [], 0.0
    for i in range(0, len(sub), args.ik_chunk):
        res = ik.solve_batch(Pose(pos_all[i:i + args.ik_chunk].contiguous(), quat_all[i:i + args.ik_chunk].contiguous()),
                             return_seeds=K)
        n_ = res.success.numel() // K
        ok_list.append(res.success.view(n_, K).cpu().numpy().astype(bool))
        sols.append(res.solution.view(n_, K, -1))
        t_ik += res.solve_time
    ok_k = np.concatenate(ok_list)  # (candidates, seeds)
    q_k = torch.cat(sols)           # (candidates, seeds, dof), solver joint order
    ok_ik = ok_k.any(1)
    print(f"[right] IK: {ok_ik.sum()} / {len(sub)} poses reachable and clear of the appliance ({t_ik:.2f} s)")
    if not ok_ik.any():
        free_ik = IKSolver(IKSolverConfig.load_from_robot_config(
            cfg_r, None, tensor_args, num_seeds=args.ik_seeds, position_threshold=args.ik_pos_tol,
            rotation_threshold=args.ik_rot_tol, self_collision_check=False, self_collision_opt=False, use_cuda_graph=False))
        n = sum(int(free_ik.solve_batch(Pose(pos_all[i:i + args.ik_chunk].contiguous(),
                                             quat_all[i:i + args.ik_chunk].contiguous())).success.sum().item())
                for i in range(0, len(sub), args.ik_chunk))
        raise SystemExit(f"[right] no pose works. Ignoring the appliance, {n} / {len(sub)} are kinematically reachable, so "
                         + ("the region lies outside the support arm's workspace" if n == 0 else
                            f"the arm reaches those {n} only through the appliance"))

    # eq. 10 on every (candidate, seed); per candidate the most natural valid configuration
    rh_bodies = [n for n in robot.body_names if re.fullmatch(r"right_(?!link|adapter).*", n)]  # the whole Inspire hand
    urdf_rt, links_rt, _ = AR.chain_urdf(stage, robot, ROOT, BASE, PALM, name="bars_right_tq",
                                         freeze=frozenset(robot.joint_names) - frozenset(arm_names_r), extra_links=rh_bodies)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f_rt:
        f_rt.write(urdf_rt)
    tm_r = AR.TorqueModel(f_rt.name, BASE, PALM, links_rt, robot, tensor_args)
    assert list(tm_r.joint_names) == list(ik.kinematics.joint_names)
    tool_pt = np.linalg.inv(T_palm_in_tool)[:3, 3]  # pad-plane centre in the palm link
    flat = q_k.reshape(-1, q_k.shape[-1])
    J = tm_r.point_jacobian(flat, PALM, tool_pt)
    g = tm_r.gravity(flat)
    rs_, rr_ = [], []
    for sgn in (1.0, -1.0):
        F = torch.tensor([sgn * args.palm_mu * press_n, 0.0, -press_n], device=flat.device)
        t_ = torch.einsum("bij,i->bj", J, F)
        rs_.append(tm_r.ratio(t_).max(1).values)
        rr_.append(tm_r.ratio(t_ + g).max(1).values)
    sim_k = torch.maximum(*rs_).view(ok_k.shape).cpu().numpy()
    real_k = torch.maximum(*rr_).view(ok_k.shape).cpu().numpy()
    sim_k[~ok_k] = np.inf
    sn_r = list(ik.kinematics.joint_names)
    ids_r = [robot.joint_names.index(n) for n in sn_r]
    lo_r, hi_r = robot.data.soft_joint_pos_limits[0, ids_r].T
    lm_k = AR.limit_margin(flat, lo_r, hi_r).view(ok_k.shape).cpu().numpy()
    sg_k = AR.sigma_min(tm_r, flat, PALM).view(ok_k.shape).cpu().numpy()
    lab = np.concatenate([[k] * len(sph_r[k]) for k in sph_r])
    armmask = np.array([lb.startswith("right_link") for lb in lab])
    sph = ik.fk(flat).link_spheres_tensor.cpu().numpy()
    assert sph.shape[1] == len(lab), (sph.shape, len(lab))
    sph = sph[:, armmask]
    cl = scene.sphere_clearance(sph.reshape(-1, 4), which=("table", "riser", "body", "door", "sweep"))
    per = np.stack([v.reshape(sph.shape[0], -1).min(1) for v in cl.values()])
    cmin_k = per.min(0).reshape(ok_k.shape)
    cby_k = np.array(list(cl))[per.argmin(0)].reshape(ok_k.shape)
    rd_k = AR.ready_distance(flat).reshape(ok_k.shape)
    lim = math.radians(args.min_limit_margin_deg)
    t_ok = ok_k & (sim_k <= args.right_target)
    valid = t_ok & (lm_k >= lim) & (sg_k >= P.SIGMA0) & (cmin_k >= args.clearance)
    print(f"[right] eq. 10 over (candidate, seed): IK {ok_k.sum()}, +torque {t_ok.sum()}, +limit {(t_ok & (lm_k >= lim)).sum()}, "
          f"+sigma {(t_ok & (lm_k >= lim) & (sg_k >= P.SIGMA0)).sum()}, +arm clearance {valid.sum()} (arm clearance "
          f"worst-by: {dict(zip(*np.unique(cby_k[ok_k & (cmin_k < args.clearance)], return_counts=True)))})")
    best_seed = np.where(valid, rd_k, np.inf).argmin(1)
    rows = np.arange(len(ok_k))
    q = q_k[torch.arange(len(ok_k)), torch.as_tensor(best_seed, device=q_k.device)]
    sim_best = np.where(valid.any(1), sim_k[rows, best_seed], np.inf)
    real_best = real_k[rows, best_seed]
    print(f"[right] torque: SIM press {press_n:.0f} N + {args.palm_mu} friction, best per candidate: "
          f"{np.isfinite(sim_best).sum()} candidates have a configuration passing eq. 10")

    # arm + hand clear of the task arm at its initial pose
    idx = np.nonzero(ok_ik)[0]
    arm_sph = ik.fk(q[idx]).link_spheres_tensor  # (n, S, 4), base frame
    hand_sph = np.concatenate([[[*s["center"], s["radius"]] for s in v] for v in hand["spheres"].values()])
    hs = tensor_args.to_device(hand_sph)
    Tb = tensor_args.to_device(T_b_tool[idx])
    hw = torch.einsum("bij,nj->bni", Tb[:, :3, :3], hs[:, :3]) + Tb[:, None, :3, 3]
    hand_w = torch.cat([hw, hs[None, :, 3:].expand(len(idx), -1, -1)], -1)
    gaps = torch.minimum(AR.min_gap(arm_sph, corridor), AR.min_gap(hand_w, corridor)).cpu().numpy()
    ok_arm = gaps >= args.arm_clearance

    # hand (except the four pressing fingers) + arm clear of the table / riser / body by d_min
    names_h = [k for k, v in hand["spheres"].items() for _ in v]
    keep_h = torch.tensor([not re.fullmatch(r"right_(index|middle|ring|little)_.*", k) for k in names_h], device=hand_w.device)
    pts = torch.cat([arm_sph, hand_w[:, keep_h]], 1).cpu().numpy()
    n_, s_ = pts.shape[:2]
    flatp = pts.reshape(-1, 4)
    clr = {k: (np.linalg.norm(np.maximum(np.abs(flatp[:, :3] - c_) - h_, 0), axis=1) - flatp[:, 3]).reshape(n_, s_).min(1)
           for k, (c_, h_) in boxes.items()}
    Po = (np.linalg.inv(T_b_obj) @ np.c_[flatp[:, :3], np.ones(len(flatp))].T).T[:, :3]
    # chunked: signed_distance builds per-point candidate-triangle lists and runs out of memory on dense meshes
    sd = np.concatenate([trimesh.proximity.signed_distance(d["body"], Po[i:i + 2000]) for i in range(0, len(Po), 2000)])
    clr["body"] = (-sd - flatp[:, 3]).reshape(n_, s_).min(1)
    clear_r = np.min(np.stack(list(clr.values())), 0)
    clear_by = np.array(list(clr))[np.argmin(np.stack(list(clr.values())), 0)]
    ok8 = clear_r >= args.clearance
    print(f"[right] hand (except the pressing fingers) + arm >= {1e3 * args.clearance:.0f} mm from table / riser / body: "
          f"{ok8.sum()} / {len(ok8)} reachable poses; best {1e3 * clear_r.max():.1f} mm")
    ok_t = sim_best[idx] <= args.right_target
    ok_t_only = ok_t.copy()
    ok_t &= ok8
    mr = AR.limit_margin(q[idx], lo_r, hi_r).cpu().numpy()
    ok_lim = mr >= lim
    print(f"[right] joint-limit margin >= {args.min_limit_margin_deg:.0f} deg: {ok_lim.sum()} / {len(ok_lim)}")
    ok_t &= ok_lim
    ok_t_only &= ok_lim
    hand_clearance_enforced = True
    if not (ok_arm & ok_t).any():
        # nothing meets the hand clearance as well: it is reported, not enforced (as in the released runs)
        ok_t = ok_t_only
        hand_clearance_enforced = False
        print(f"[right] NO pose keeps the hand {1e3 * args.clearance:.0f} mm from the table / riser / body (best "
              f"{1e3 * clear_r.max():.1f} mm); that clearance is reported only")
    both = ok_arm & ok_t
    print(f"[right] torque filter: {both.sum()} / {ok_arm.sum()} poses clear of the task arm meet the SIM target")
    if both.any():
        ok_arm = both
    elif ok_arm.any():
        b_ = int(np.where(ok_arm, sim_best[idx], np.inf).argmin())
        ok_arm = np.zeros_like(ok_arm)
        ok_arm[b_] = True
        print(f"[right] NO pose meets the target; taking the lowest: {100 * sim_best[idx][b_]:.1f} %")
    print(f"[right] task-arm corridor: {ok_arm.sum()} / {len(idx)} keep {1e3 * args.arm_clearance:.0f} mm clear "
          f"(best gap {1e3 * gaps.max():.0f} mm, worst {1e3 * gaps.min():.0f} mm)")
    if not ok_arm.any():
        raise SystemExit("every reachable support pose collides with the task arm at its initial pose")
    keep = idx[ok_arm]
    best = int(keep[0])  # `sub` is sorted by force, then distance to the handle
    bi = int(np.nonzero(idx == best)[0][0])
    s_best = best_seed[best]
    right_report = dict(sim_ratio_max=float(sim_best[best]), real_ratio_max=float(real_best[best]),
                        limit_margin_deg=float(np.degrees(lm_k[best, s_best])), sigma_min=float(sg_k[best, s_best]),
                        arm_clearance_mm=float(1e3 * cmin_k[best, s_best]), ready_dist=float(rd_k[best, s_best]),
                        clearance_mm=float(1e3 * clear_r[bi]), clearance_by=str(clear_by[bi]),
                        clearance_enforced=hand_clearance_enforced)
    print(f"[right] chosen: SIM {100 * sim_best[best]:.1f} %, REAL (with gravity) {100 * real_best[best]:.1f} % of the worst "
          f"joint limit; hand clearance {1e3 * clear_r[bi]:.1f} mm ({clear_by[bi]})")
    x, y, z_surf, yaw, press_N, _ = sub[best]
    q_sel = q[best].cpu().numpy()
    T_w_tool = T_w_base @ T_b_tool[best]
    # cuRobo orders a cspace by the URDF's joints, so `solution` columns follow ik.kinematics.joint_names
    if sn_r != list(arm_names_r):
        q_sel = np.array([q_sel[sn_r.index(n)] for n in arm_names_r])

    # ------------------------------------------------------------------ check it in the simulation
    zero = torch.zeros(1, len(arm_ids_r), device=u.device)
    robot.write_joint_state_to_sim(torch.tensor(q_sel, device=u.device, dtype=torch.float32).view(1, -1), zero, joint_ids=arm_ids_r)
    u.scene.write_data_to_sim()
    u.sim.render()  # render, do not step: a physics step would move the arm off the planned configuration
    robot.update(0.0)
    dq = np.degrees(robot.data.joint_pos[0, arm_ids_r].cpu().numpy() - q_sel)
    print(f"[right] joints written vs held: max |dq| = {np.abs(dq).max():.3f} deg")
    fk_r = ik.fk(tensor_args.to_device([[q_sel[arm_names_r.index(n)] for n in sn_r]]))
    p_want = (T_w_base @ np.append(fk_r.ee_position.view(3).cpu().numpy(), 1.0))[:3]
    R_want = T_w_base[:3, :3] @ Rotation.from_quat(np.roll(fk_r.ee_quaternion.view(4).cpu().numpy(), -1)).as_matrix()
    pb_ = robot.body_names.index(PALM)
    T_sim = pose_matrix(robot.data.body_pos_w[0, pb_].cpu().numpy(), robot.data.body_quat_w[0, pb_].cpu().numpy())
    print(f"[right] cuRobo FK vs sim at the chosen joints: {1e3 * np.linalg.norm(T_sim[:3, 3] - p_want):.2f} mm, "
          f"{np.degrees(np.linalg.norm(Rotation.from_matrix(T_sim[:3, :3] @ R_want.T).as_rotvec())):.2f} deg")
    T_want = T_w_tool @ T_palm_in_tool
    print(f"[right] goal vs sim palm: {1e3 * np.linalg.norm(T_sim[:3, 3] - T_want[:3, 3]):.2f} mm, "
          f"{np.degrees(np.linalg.norm(Rotation.from_matrix(T_sim[:3, :3] @ T_want[:3, :3].T).as_rotvec())):.2f} deg")
    T_o_w = np.linalg.inv(T_w_obj)
    pads = [b_ for b_ in robot.body_names if re.fullmatch(r"right_(index|middle|ring|little)_force_sensor_[0-9]", b_)]
    zs = np.array([(T_o_w @ np.append(robot.data.body_pos_w[0, robot.body_names.index(b_)].cpu().numpy(), 1.0))[2] for b_ in pads])
    pad_lo, pad_hi = 1e3 * (zs.min() - z_surf), 1e3 * (zs.max() - z_surf)
    print(f"[right] fingertip pads in the sim sit {pad_lo:+.1f} .. {pad_hi:+.1f} mm from the top face ({len(pads)} pads)")
    whole = trimesh.util.concatenate([d["body"], d["part"]])
    T_o_tool = T_o_w @ T_sim @ np.linalg.inv(T_palm_in_tool)
    worst, deep = (1e9, None), []
    for lk, ss in hand["spheres"].items():
        c_ = np.array([s["center"] for s in ss])
        dist = signed_clearance(whole, (T_o_tool[:3, :3] @ c_.T).T + T_o_tool[:3, 3], np.array([s["radius"] for s in ss]))
        if dist.min() < worst[0]:
            worst = (float(dist.min()), lk)
        if dist.min() < -0.002:
            deep.append((lk, 1e3 * float(dist.min())))
    print(f"[right] whole hand vs the appliance in the sim: closest {1e3 * worst[0]:+.1f} mm ({worst[1]})"
          + ("; INSIDE: " + ", ".join(f"{k} {v:.1f} mm" for k, v in sorted(deep, key=lambda z: z[1])[:8]) if deep else ""))
    assert pad_lo > -2.0, (f"the support hand is {-pad_lo:.1f} mm INSIDE the appliance in the sim, though the rules placed "
                           f"it {1e3 * lift:.1f} mm above the surface")

    print(f"\n=== {name} ===")
    print(f"  press force   {press_N:.1f} N ({press_N / 4:.1f} N per finger, {press_N / 12:.1f} N per tactile pad); region "
          f"optimum {cand[:, 4].min():.1f} N")
    print(f"  object frame  palm ({x:+.3f}, {y:+.3f}, {z_surf + lift:+.3f}) m, finger yaw {yaw:.0f} deg")
    print(f"  clearance from the task arm {1e3 * gaps[np.nonzero(ok_arm)[0][0]]:.0f} mm")
    for n_, v in zip(arm_names_r, q_sel):
        print(f"    {n_:16s} {v:+.5f}   ({np.degrees(v):+7.2f} deg)")

    record = dict(
        task=cfg_task(name), appliance=name, placement=placement,
        n_region=len(cand), n_tested=len(sub), n_reachable=int(ok_ik.sum()), n_clear_of_task_arm=int(ok_arm.sum()),
        press_N=float(press_N), per_finger_N=float(press_N / 4), per_pad_N=float(press_N / 12),
        region_optimum_N=float(cand[:, 4].min()), arm_clearance_m=float(gaps[np.nonzero(ok_arm)[0][0]]),
        object_frame=dict(palm=[float(x), float(y), float(z_surf + lift)], z_surface=float(z_surf), finger_yaw_deg=float(yaw)),
        world=dict(palm=T_w_tool[:3, 3].tolist(), T_tool=T_w_tool.tolist()),
        support_arm_joints=dict(zip(arm_names_r, map(float, q_sel))),
        task_arm_joints=dict(zip(arm_names_l, map(float, q_task))),
        task_hand_joints={n: float(v) for n, v in zip(hand_names, q_hand)},
        task_arm_source=f"handle_grasps.json (recorded on {', '.join(grasp['measured_on'])})",
        ik_reference=Path(args.ik_reference).name if args.ik_reference else "env reset pose",
        grasp=dict(theta_deg=best_c["rot_deg"], lambda_m=best_c["slide_m"], v_m=best_c["backoff_m"]),
        torque=dict(left=left_report, right=right_report, pull_n=pull_n, press_n=press_n),
        reachable_poses=[dict(x=float(a), y=float(b_), yaw_deg=float(c_), press_N=float(f_), gap_m=float(gg))
                         for (a, b_, _, c_, f_, _), gg in zip(sub[keep], gaps[ok_arm])],
    )
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2)
    with open(out_path, "w") as f:
        json.dump(SP.to_start_pose(record, placement), f, indent=2)
    print(f"\nwrote {record_path}\nwrote {out_path} (configs/start_poses schema)")

    # ------------------------------------------------------------------ show it (with a window only)
    if simulation_app is not None and not getattr(args, "headless", False):
        ql = torch.tensor(q_task, device=u.device, dtype=torch.float32).view(1, -1)
        qr = torch.tensor(q_sel, device=u.device, dtype=torch.float32).view(1, -1)
        qh = torch.tensor(q_hand, device=u.device, dtype=torch.float32).view(1, -1)
        while simulation_app.is_running():
            robot.write_joint_state_to_sim(ql, torch.zeros_like(ql), joint_ids=arm_ids_l)
            robot.write_joint_state_to_sim(qr, torch.zeros_like(qr), joint_ids=arm_ids_r)
            robot.write_joint_state_to_sim(qh, torch.zeros_like(qh), joint_ids=hand_ids)
            u.scene.write_data_to_sim()
            u.sim.render()
            robot.update(0.0)
    return record


def cfg_task(name: str) -> str:
    from .sim_env import TASKS

    return TASKS[name]
