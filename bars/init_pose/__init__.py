"""Initial pose of an episode: the rules of the paper's Appendix D.1.

The start pose is not learned. Rules compute it once per appliance from the robot model, the appliance
model and two force limits; training and the real robot both start from it. See ``docs/initial_pose.md``
for the pipeline, the commands and the table that maps every paper step to the code.

Modules (pure python unless noted; Isaac Sim / Isaac Lab / cuRobo are only imported inside functions):

    params             every number of the rules, named after the paper's symbol
    geometry           small transforms, USD prim -> trimesh, sphere covers
    scenario           the scenario file: robot + environment + appliances (configs/init_pose/)
    appliance_model    appliance geometry, joint, handle frame and handle class read from its USD (D.1.2)
    surface_grid       top-surface height map, base footprint and r_c, grid shifts (inputs of eq. 11)
    hand_model         support-hand geometry in the tool frame; writes hand_model.json
    support_region     D.1.1 steps 1-2: contact rules on a 5 mm x 5 deg grid, eq. 11 press force
    figures            heat map of the support region (matplotlib)
    reference_grasp    D.1.2 reference grasps (one per handle class) and the candidate family of step 1
    grasp              D.1.2 step 2: contact tests of a task-hand candidate against the handle and the scene
    arm_rules          eq. 10: joint limits, sigma_min, torques, clearance; cuRobo arm chains (cuRobo, pxr)
    planner            D.1.1 step 3 + D.1.2 step 3: IK and selection for both arms (Isaac Lab + cuRobo + GPU)
    sim_env            builds the Isaac Lab env config of an appliance at a given placement / start pose
    candidate_check    D.1.2 step 2, last test: fingers close and hold the bar in simulation (Isaac Lab + GPU)
    grasp_refine       the later stand-off adjustment of the shipped start poses (Isaac Lab + GPU)
    start_pose         planner record -> configs/start_poses/<object>.json schema; compare two records
    placement_region   D.1.3, the placement region (closed form; with arm_kinematics, a pinocchio arm model)

Entry points, in pipeline order: ``scripts/init_pose/1_hand_model.py`` ... ``6_refine_grasp.py``.
"""
