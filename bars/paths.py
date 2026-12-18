"""Repository paths. The package is meant to be installed editable (``pip install -e .``), so the
assets are found next to the source tree."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = REPO_ROOT / "assets"
OBJECTS_DIR = ASSETS_DIR / "objects"
ROBOT_DIR = ASSETS_DIR / "robots"
ROBOT_USD = ROBOT_DIR / "franka_bimanual" / "franka_bimanual.usda"
POLICIES_DIR = REPO_ROOT / "policies"
START_POSES_DIR = REPO_ROOT / "configs" / "start_poses"
