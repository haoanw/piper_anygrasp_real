"""离线验证：没开灯就直说，不会把看不见当成空的。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party")]

from anygrasp_real.segment import SensingError, check_light  # noqa: E402

ROOM = np.random.default_rng(0).integers(60, 185, (480, 640, 3))


def photo(light: float) -> SimpleNamespace:
    return SimpleNamespace(rgb_bgr=(ROOM * light).astype(np.uint8))


def test_lights_on_or_dimmed_is_fine():
    check_light(photo(1.0))
    check_light(photo(0.4))


def test_lights_off_is_said():
    with pytest.raises(SensingError, match="太暗了.*灯"):
        check_light(photo(0.08))


def test_board_full_of_black_things_is_not_dark():
    im = photo(1.0)
    im.rgb_bgr[:, :560] = 15                    # 画面里大部分是黑的东西，只有边上看得到桌面
    check_light(im)
