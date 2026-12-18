"""BARS-RL: bimanual opening of free-standing appliances.

Subpackages:
    bars.sim        Isaac Lab tasks, PPO config (needs Isaac Lab; ``import bars.sim`` registers the gym ids)
    bars.init_pose  the initial-pose rules of the paper's Appendix D.1
    bars.real       running an exported policy on the two real Franka arms (no Isaac needed)

Pure-python modules shared by all three:
    bars.paths      where the assets and released policies live
    bars.layout     the bench (table, mounts), where each appliance stands, and the start poses
    bars.objects    per-appliance constants (masses, friction, release force, goal ranges)
"""
