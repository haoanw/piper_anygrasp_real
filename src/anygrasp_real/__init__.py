"""PiPER 左臂真机任意物体抓取与投放系统（零真值 RGB-D + Contact-GraspNet / AnyGrasp）。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
MODELS_DIR = ROOT / "models"
THIRD_PARTY_DIR = ROOT / "third_party"
RUNS_DIR = ROOT / "runs"
