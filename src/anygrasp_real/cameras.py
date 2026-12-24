"""双 RealSense D435（cam_high + cam_low）对齐 RGB-D 采集、时域中值滤波与点云反投影（left_base 坐标系）。"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import BenchConfig

FRAME_SIZE = (640, 480)
FPS = 30
TOP_CAMERAS = ("cam_high", "cam_low")


@dataclasses.dataclass
class CameraView:
    """单个标定相机的对齐 RGB-D 观测。"""

    name: str
    serial: str
    rgb_bgr: np.ndarray          # (H, W, 3) uint8 BGR
    depth_m: np.ndarray          # (H, W) float32 米，无效值为 NaN
    fx: float
    fy: float
    cx: float
    cy: float
    T_left_cam: np.ndarray       # (4, 4) float64 left_base_from_camera

    @property
    def rgb(self) -> np.ndarray:
        return cv2.cvtColor(self.rgb_bgr, cv2.COLOR_BGR2RGB)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def project(self, xyz_left: np.ndarray) -> np.ndarray:
        """将 left_base 3D 点投影到图像像素 (u, v)。"""
        pts = np.asarray(xyz_left, dtype=np.float64)
        p_cam = (pts - self.T_left_cam[:3, 3]) @ self.T_left_cam[:3, :3]
        z = np.where(np.abs(p_cam[..., 2]) < 1e-6, 1e-6, p_cam[..., 2])
        u = p_cam[..., 0] / z * self.fx + self.cx
        v = p_cam[..., 1] / z * self.fy + self.cy
        return np.stack([u, v], axis=-1)

    def unproject(
        self,
        mask: np.ndarray | None = None,
        *,
        z_min: float = 0.12,
        z_max: float = 1.60,
        in_left_base: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """将有效深度反投影为 (N, 3) 3D 点与对应 (N, 2) 像素坐标 (u, v)。"""
        valid = np.isfinite(self.depth_m) & (self.depth_m > z_min) & (self.depth_m < z_max)
        if mask is not None:
            valid &= mask.astype(bool)
        v, u = np.nonzero(valid)
        if len(u) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 2), dtype=np.int32)
        d = self.depth_m[v, u].astype(np.float64)
        x = (u.astype(np.float64) - self.cx) * d / self.fx
        y = (v.astype(np.float64) - self.cy) * d / self.fy
        pts_cam = np.column_stack([x, y, d])
        uv = np.column_stack([u, v]).astype(np.int32)
        if not in_left_base:
            return pts_cam, uv
        pts_left = pts_cam @ self.T_left_cam[:3, :3].T + self.T_left_cam[:3, 3]
        return pts_left, uv


def make_view(
    cfg: BenchConfig, name: str, bgr: np.ndarray, depth_m: np.ndarray, intr: dict[str, Any], *, rectified: bool = False
) -> CameraView:
    """相机的原始彩色图 + 对齐深度 → 修正过镜头畸变和深度比例的观测。rectified=True 表示已经修正过。"""
    f = tuple(float(intr[k]) for k in ("fx", "fy", "cx", "cy"))
    lens = cfg.lens(name)
    if not rectified:
        bgr, depth_m = lens.rectify(bgr, f), depth_m / np.float32(lens.depth_scale)
    return CameraView(name, str(intr["serial"]), bgr, depth_m.astype(np.float32), *f, cfg.T_left_from_cam(name))


def _capture_one_camera(cfg: BenchConfig, name: str, num_depth_frames: int = 7, warmup: int = 12) -> CameraView:
    import pyrealsense2 as rs

    serial = cfg.cam_serial(name)
    pipe = rs.pipeline()
    rs_cfg = rs.config()
    rs_cfg.enable_device(serial)
    rs_cfg.enable_stream(rs.stream.color, FRAME_SIZE[0], FRAME_SIZE[1], rs.format.bgr8, FPS)
    rs_cfg.enable_stream(rs.stream.depth, FRAME_SIZE[0], FRAME_SIZE[1], rs.format.z16, FPS)
    try:
        profile = pipe.start(rs_cfg)
    except Exception as exc:
        raise RuntimeError(
            f"无法打开相机 {name} (serial={serial})：{exc}\n"
            "提示：请检查是否仍有其他进程（例如 /home/phl/workspace/piper-coffee 的 server）占用了 RealSense 相机，"
            "可用 `/home/phl/workspace/piper-coffee/stop.sh` 先停止后再采集。"
        ) from exc

    try:
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        scale = float(profile.get_device().first_depth_sensor().get_depth_scale())
        align = rs.align(rs.stream.color)
        for _ in range(warmup):
            pipe.wait_for_frames(3000)
        depths = []
        color_bgr = None
        for _ in range(max(1, num_depth_frames)):
            raw = pipe.wait_for_frames(3000)
            aligned = align.process(raw)
            cf = aligned.get_color_frame()
            df = aligned.get_depth_frame()
            if not cf or not df:
                continue
            color_bgr = np.asanyarray(cf.get_data()).copy()
            d_m = np.asarray(df.get_data(), dtype=np.float32) * scale
            d_m[(d_m <= 0.12) | (d_m >= 1.60)] = np.nan
            depths.append(d_m)
        if color_bgr is None or not depths:
            raise RuntimeError(f"相机 {name} 未采集到有效对齐 RGB-D 帧")
        with np.errstate(all="ignore"):
            depth_med = np.nanmedian(np.stack(depths, axis=0), axis=0).astype(np.float32)
        info = {"serial": serial, "fx": intr.fx, "fy": intr.fy, "cx": intr.ppx, "cy": intr.ppy}
        return make_view(cfg, name, color_bgr, depth_med, info)
    finally:
        try:
            pipe.stop()
        except Exception:
            pass
        time.sleep(0.15)


def capture_live_views(cfg: BenchConfig, num_depth_frames: int = 7) -> dict[str, CameraView]:
    """顺序采集 cam_high 与 cam_low（顺序开关最稳定，避免 USB 带宽拥堵）。"""
    views: dict[str, CameraView] = {}
    for name in TOP_CAMERAS:
        views[name] = _capture_one_camera(cfg, name, num_depth_frames=num_depth_frames)
    return views


def save_snapshot(views: dict[str, CameraView], out_dir: Path, *, small: bool = False) -> Path:
    """small: 省地方，彩色存 JPG，深度存成 0.1 mm 一级的 PNG。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {}
    for name, view in views.items():
        if small:
            cv2.imwrite(str(out_dir / f"{name}.jpg"), view.rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cv2.imwrite(str(out_dir / f"{name}_depth.png"), np.nan_to_num(view.depth_m * 1e4).astype(np.uint16), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        else:
            cv2.imwrite(str(out_dir / f"{name}.png"), view.rgb_bgr)
            np.save(out_dir / f"{name}_depth_m.npy", view.depth_m.astype(np.float32))
        meta[name] = {
            "serial": view.serial,
            "fx": view.fx,
            "fy": view.fy,
            "cx": view.cx,
            "cy": view.cy,
            "rectified": True,       # 已修正镜头畸变和深度比例，重新加载时不再修一遍
        }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_dir


def load_snapshot(cfg: BenchConfig, snap_dir: Path) -> dict[str, CameraView]:
    meta = json.loads((snap_dir / "meta.json").read_text(encoding="utf-8"))
    views: dict[str, CameraView] = {}
    for name in TOP_CAMERAS:
        if name not in meta:
            continue
        small = (snap_dir / f"{name}_depth.png").exists()
        bgr = cv2.imread(str(snap_dir / f"{name}.{'jpg' if small else 'png'}"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"找不到快照图像 {snap_dir / name}")
        depth = cv2.imread(str(snap_dir / f"{name}_depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1e4 if small else np.load(snap_dir / f"{name}_depth_m.npy").astype(np.float32)
        depth[(depth <= 0.12) | (depth >= 1.60)] = np.nan
        views[name] = make_view(cfg, name, bgr, depth, meta[name], rectified=bool(meta[name].get("rectified")))
    return views
