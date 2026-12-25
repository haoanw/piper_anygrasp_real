"""离线验证：伸下去之前看一眼夹爪。手平时偏多少量过以后，沿视线方向按量的来，左右还听照片的；看不清夹爪也照样补。"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party"), str(ROOT / "tools")]

import simkit as K  # noqa: E402
from anygrasp_real.cameras import TOP_CAMERAS, CameraView  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.pipeline import PickPipeline  # noqa: E402

CFG = load_bench_config()
UP = CFG.T_left_board[:3, 2]
OVER_BOARD = np.radians([10.29, 102.14, -79.16, -0.01, 59.09, -4.82])          # 真机停在一个物体上方时的姿势，指尖离板 8 cm


def pipeline(lift_m, real_off, photo=True):
    """real_off: 手实际比算出来的偏多少（left_base）。返回 (pipeline, 停在木板上方的手臂)。"""
    pipe = PickPipeline(CFG, snap=lambda n: None, mind=None, read_pose=None, new_run_dir=None, log=lambda m: None, save_photos=False)
    pipe.lift_m, q = lift_m, OVER_BOARD
    rng, views = np.random.default_rng(0), {}
    for n in TOP_CAMERAS:
        wood = np.clip(np.array([150, 175, 195]) + rng.normal(0, 3, (480, 640, 3)), 0, 255).astype(np.uint8)
        views[n] = CameraView(n, n, wood, np.full((480, 640), 0.7, np.float32), 605.0, 605.0, 325.0, 253.0, CFG.T_left_from_cam(n))
    moved = pipe.kin.fk_link6(q)
    moved[:3, 3] += real_off
    if photo:
        K.paint_gripper(views, moved, 0.06, pipe.checker.camera_body, rng)
    pipe._wait = lambda later, arm=None: views
    return pipe, SimpleNamespace(read=lambda: (q.copy(), 0.06), q=q)


def went_to(pipe, arm):
    """按修正后的路走到最低处，指尖比原来的计划偏了多少（left_base）。"""
    lower = pipe.kin.fk_link6(arm.q)
    lower[:3, 3] -= 0.05 * UP
    plan = SimpleNamespace(approach_path=[arm.q, pipe.kin.nudge(arm.q, lower)], lift_path=[arm.q])
    down, _ = pipe._aim(arm, plan, np.zeros(3), Path("/nonexistent"))
    return pipe._tip(down[-1]) - pipe._tip(plan.approach_path[-1])


def sight(pipe, arm):
    off = PickPipeline._usual_off(SimpleNamespace(cfg=CFG, lift_m=0.005, _tip=pipe._tip), arm.q)
    return off / np.linalg.norm(off)


def test_the_usual_error_lies_along_the_line_of_sight():
    pipe, arm = pipeline(0.005, np.zeros(3))
    off = pipe._usual_off(arm.q)
    assert abs(off @ UP - 0.005) < 1e-9
    toward = np.array([CFG.T_left_from_cam(n)[:3, 3] - pipe._tip(arm.q) for n in TOP_CAMERAS])
    assert (toward @ off / np.linalg.norm(toward, axis=1) / np.linalg.norm(off) > 0.97).all()


def test_a_known_error_is_taken_out_even_when_the_photo_cannot_show_it():
    pipe, arm = pipeline(0.005, np.zeros(3))
    real = pipe._usual_off(arm.q)
    pipe, arm = pipeline(0.005, real)
    np.testing.assert_allclose(went_to(pipe, arm), -real, atol=0.0015)                 # 手高了多少，就往下多伸多少
    pipe, arm = pipeline(0.005, real, photo=False)                                     # 照片里找不到夹爪
    np.testing.assert_allclose(went_to(pipe, arm), -real, atol=1e-4)


def test_the_photo_still_corrects_sideways():
    pipe, arm = pipeline(0.005, np.zeros(3))
    usual, s = pipe._usual_off(arm.q), sight(pipe, arm)
    side = np.cross(s, UP)
    side = 0.004 * side / np.linalg.norm(side)
    pipe, arm = pipeline(0.005, usual + side)
    np.testing.assert_allclose(went_to(pipe, arm), -(usual + side), atol=0.0018)


def test_a_photo_that_disagrees_a_lot_is_not_believed():
    pipe, arm = pipeline(0.005, np.zeros(3))
    usual, s = pipe._usual_off(arm.q), sight(pipe, arm)
    side = np.cross(s, UP)
    pipe, arm = pipeline(0.005, usual + 0.012 * side / np.linalg.norm(side))
    np.testing.assert_allclose(went_to(pipe, arm), -usual, atol=1e-4)                  # 只补平时的，不跟着照片跑


def test_nothing_measured_nothing_seen_keeps_the_plan():
    pipe, arm = pipeline(0.0, np.zeros(3), photo=False)
    np.testing.assert_allclose(went_to(pipe, arm), np.zeros(3), atol=1e-12)
