"""在真实快照上离线跑一遍感知，存下结果供规划测试用（不碰相机和机械臂）。

用法：python tools/check_snapshots.py [--shard 0/2] [--out runs/scenes] [名字里包含的字样...]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anygrasp_real.cameras import load_snapshot  # noqa: E402
from anygrasp_real.collision import CollisionChecker  # noqa: E402
from anygrasp_real.config import load_bench_config  # noqa: E402
from anygrasp_real.kinematics import PiperKinematics  # noqa: E402
from anygrasp_real.perception import perceive_scene  # noqa: E402
from anygrasp_real.segment import SensingError  # noqa: E402

LIVE = Path(os.environ.get("SIM_LIVE", "/home/phl/workspace/piper_anygrasp_real/runs"))


def start_pose(run: Path, park: np.ndarray) -> np.ndarray:
    f = run / "plan_summary.json"
    return np.radians(json.loads(f.read_text())["waypoints_deg"]["start"]) if f.exists() else park.copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "scenes")
    args = ap.parse_args()
    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    checker = CollisionChecker(cfg, kin)
    args.out.mkdir(parents=True, exist_ok=True)
    k, n = (int(v) for v in args.shard.split("/"))
    runs = [d.parent for d in sorted(LIVE.glob("web_*/snapshot")) if not args.names or any(w in d.parent.name for w in args.names)]
    for run in runs[k::n]:
        q = start_pose(run, cfg.left_arm.park)
        views = load_snapshot(cfg, run / "snapshot")
        t, img, scene = time.time(), views["cam_high"].rgb_bgr.copy(), None
        try:
            scene = perceive_scene(cfg, views, checker, q, 0.095)
            fits = " ".join(f"{c[4:]}:{f.c * 1000:+.1f}mm" for c, f in scene.board_fits.items())
            parts = []
            for o in scene.objects + scene.skipped:
                colour = (0, 220, 0) if o.graspable else (0, 0, 255)
                img[o.mask_high] = (img[o.mask_high] * 0.6 + np.array(colour) * 0.4).astype(np.uint8)
                size = (o.high - o.low) * 1000
                parts.append(f"{'可抓' if o.graspable else '跳过(' + o.reason + ')'} {size[0]:.0f}x{size[1]:.0f} 高{o.height_m * 1000:.0f}mm")
            text = f"[{fits}] " + ("; ".join(parts) or "空板")
        except SensingError as exc:
            text = "拒绝：" + str(exc)
        print(f"{run.name[13:]} {time.time() - t:.1f}s | {text}", flush=True)
        (args.out / f"{run.name}.pkl").write_bytes(pickle.dumps({"q": q, "views": views, "scene": scene, "text": text}))
        tile = img[60:400, 0:250].copy()
        cv2.putText(tile, run.name[13:] + (" REFUSED" if scene is None else ""), (4, 14), 0, 0.45, (0, 255, 255), 1)
        cv2.imwrite(str(args.out / f"{run.name}.png"), tile)


if __name__ == "__main__":
    main()
