"""Isaac Lab tasks of BARS-RL. Importing this package registers the gym ids:

    Bars-Microwave-v0, Bars-Airfryer-v0, Bars-Fridge-v0           the tasks of the paper (Franka bench)
    Bars-Airfryer-RealRig-v0                                      the air fryer with the real rig's force limits
    Bars-{Microwave,Airfryer,Fridge}-PoseNoise-v0                 + appliance placement error at reset (+-1 cm, +-3 deg)
    Bars-{Microwave,Airfryer,Fridge}-Placement-v0                 placement drawn from the placement region (App. D.1.3)
                                                                  with matching start configurations of both arms
    Bars-{Microwave,Airfryer}-SingleArm-v0                        single-arm baseline: same objective, no support arm
"""

import gymnasium as gym

_TASKS = (
    ("Microwave", "env_cfg:BarsEnvCfg"),
    ("Airfryer", "env_cfg:AirfryerEnvCfg"),
    ("Fridge", "env_cfg:FridgeEnvCfg"),
    ("Airfryer-RealRig", "env_cfg:AirfryerRealRigEnvCfg"),
    ("Microwave-PoseNoise", "env_cfg:BarsPoseNoiseEnvCfg"),
    ("Airfryer-PoseNoise", "env_cfg:AirfryerPoseNoiseEnvCfg"),
    ("Fridge-PoseNoise", "env_cfg:FridgePoseNoiseEnvCfg"),
    ("Microwave-Placement", "env_cfg:BarsPlacementEnvCfg"),
    ("Airfryer-Placement", "env_cfg:AirfryerPlacementEnvCfg"),
    ("Fridge-Placement", "env_cfg:FridgePlacementEnvCfg"),
    ("Microwave-SingleArm", "single_arm:SingleArmMicrowaveEnvCfg"),
    ("Airfryer-SingleArm", "single_arm:SingleArmAirfryerEnvCfg"),
)

for _name, _cfg in _TASKS:
    gym.register(
        id=f"Bars-{_name}-v0",
        entry_point="bars.sim.env:BarsEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"bars.sim.{_cfg}",
            "rsl_rl_cfg_entry_point": "bars.sim.agent_cfg:PPORunnerCfg",
        },
    )
