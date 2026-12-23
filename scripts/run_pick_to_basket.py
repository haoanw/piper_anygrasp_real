#!/usr/bin/env python3
"""PiPER 左臂真机：将黄色木板内任意物体抓取并投放到右边竹篮。

默认运行在严格只读的 --mode observe（不使能电机、不发任何 CAN 控制帧），输出可视化验收图与规划报告。
真机执行需显式传入 --mode execute --arm 并在终端输入 ENABLE 确认。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anygrasp_real import RUNS_DIR
from anygrasp_real.cameras import capture_live_views, load_snapshot, save_snapshot
from anygrasp_real.collision import CollisionChecker
from anygrasp_real.config import load_bench_config
from anygrasp_real.grasp import ContactGraspNetEstimator, GeometricGraspEstimator
from anygrasp_real.kinematics import PiperKinematics
from anygrasp_real.perception import perceive_scene
from anygrasp_real.planner import PickToBasketPlanner
from anygrasp_real.robot_left import OperatorStopped, RobotError, SafeLeftArm
from anygrasp_real.visualize import render_overview


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PiPER 左臂黄色木板任意物体抓取 -> 右边竹篮投放")
    p.add_argument("--mode", choices=("observe", "dry-run", "execute"), default="observe", help="默认 observe（只读观测与规划）")
    p.add_argument("--arm", action="store_true", help="execute 模式必须显式加此开关")
    p.add_argument("--prompt", type=str, default="", help="可选：用语言指定木板上的特定物体；留空则自动抓木板内任意物体")
    p.add_argument("--loop", action="store_true", help="循环抓取，直到黄色木板清空")
    p.add_argument("--max-cycles", type=int, default=10, help="--loop 最大循环次数")
    p.add_argument("--speed", type=int, default=25, help="真机速度百分比（建议 15~35，最大 50）")
    p.add_argument("--step-confirm", action="store_true", help="execute 模式每步运动前按回车确认")
    p.add_argument("--no-sam", action="store_true", help="跳过 SAM 掩码精修（更快，纯 3D 聚类分割）")
    p.add_argument("--no-cgn", action="store_true", help="仅使用几何抓取（调试用）")
    p.add_argument("--snapshot", type=str, default="", help="从已有快照目录离线加载 RGB-D（不打开相机）")
    p.add_argument("--out-dir", type=str, default="", help="输出诊断文件目录")
    return p.parse_args()


def _read_current_pose(cfg, offline: bool) -> tuple[np.ndarray, float]:
    if offline:
        return cfg.left_arm.park.copy(), float(cfg.safety["gripper_open_m"])
    try:
        with SafeLeftArm(cfg.left_arm, moves=False) as arm:
            q, w = arm.read()
            if not np.isfinite(w):
                w = float(cfg.safety["gripper_open_m"])
            return q, w
    except Exception as exc:
        print(f"[警告] 读取左臂 CAN 实时关节失败（{exc}），回退使用标定停靠位 park_rad。")
        return cfg.left_arm.park.copy(), float(cfg.safety["gripper_open_m"])


def run_once(args: argparse.Namespace, cycle_idx: int, base_out: Path) -> bool:
    cfg = load_bench_config()
    kin = PiperKinematics(cfg.left_arm)
    checker = CollisionChecker(cfg, kin)
    planner = PickToBasketPlanner(cfg, kin, checker)

    cycle_dir = base_out / f"cycle_{cycle_idx:02d}"
    cycle_dir.mkdir(parents=True, exist_ok=True)

    # 1. 获取当前左臂姿态（严格只读）
    q_cur, w_cur = _read_current_pose(cfg, offline=bool(args.snapshot))
    print(f"\n=== 第 {cycle_idx} 轮 | 模式={args.mode} | 当前左臂关节(deg)={[round(float(np.rad2deg(x)), 1) for x in q_cur]} | 夹爪={w_cur*1000:.1f}mm ===")

    # 2. 采集或加载双 RealSense 对齐 RGB-D
    t0 = time.monotonic()
    if args.snapshot:
        views = load_snapshot(cfg, Path(args.snapshot))
        print(f"[相机] 已从离线快照加载：{args.snapshot}")
    else:
        views = capture_live_views(cfg, num_depth_frames=7)
        save_snapshot(views, cycle_dir / "snapshot")
        print(f"[相机] 实时双目 RGB-D 采集完成（{time.monotonic() - t0:.2f}s），已保存至 {cycle_dir / 'snapshot'}")

    # 3. 零真值 RGB-D 场景感知（木板任意物体 + 右边竹篮与提手）
    t1 = time.monotonic()
    scene = perceive_scene(cfg, views, checker, q_cur, w_cur, prompt=args.prompt, use_sam=not args.no_sam)
    print(
        f"[感知] 耗时 {time.monotonic() - t1:.2f}s | 木板内检测到 {len(scene.objects)} 个物体 | "
        f"竹篮篮沿 z={scene.basket.rim_z_m*100:.1f}cm, 拱形提手最高 z={scene.basket.handle_max_z_m*100:.1f}cm | "
        f"推荐投放点 xy=({scene.basket.drop_xy_m[0]:.3f}, {scene.basket.drop_xy_m[1]:.3f}), z={scene.basket.drop_z_m:.3f}m"
    )
    if scene.selected is None:
        render_overview(cfg, views, scene, [], None, cycle_dir / "overview.png")
        print("[完成] 黄色木板内当前没有检测到可抓取物体。")
        return False

    obj = scene.selected
    print(
        f"[目标] 选中 {obj.label} | 质心 left_base=({obj.centroid_left[0]:.3f}, {obj.centroid_left[1]:.3f}, {obj.centroid_left[2]:.3f}) m | "
        f"高度={obj.height_m*100:.1f}cm | 点数={len(obj.points_left)}"
    )

    # 4. 6-DoF 任意抓取位姿推理（Contact-GraspNet PyTorch + 几何多角度兜底）
    t2 = time.monotonic()
    candidates = []
    if not args.no_cgn:
        cgn = ContactGraspNetEstimator(forward_passes=4)
        cgn_cands = cgn.propose(cfg, views, obj, scene.scene_points_left)
        print(f"[抓取模型] Contact-GraspNet 输出 {len(cgn_cands)} 个合法 6-DoF 候选（{time.monotonic() - t2:.2f}s）")
        candidates.extend(cgn_cands)

    geo = GeometricGraspEstimator()
    geo_cands = geo.propose(cfg, obj)
    print(f"[抓取兜底] 几何多角度生成器补充 {len(geo_cands)} 个候选")
    candidates.extend(geo_cands)

    # 5. 全链路 IK + 避障轨迹规划（保护竹篮提手、咖啡机、中立柱与右臂边界）
    t3 = time.monotonic()
    plan, stats = planner.plan(scene, candidates, q_cur, w_cur)
    overview_path = render_overview(cfg, views, scene, candidates, plan, cycle_dir / "overview.png")
    print(f"[规划] 耗时 {time.monotonic() - t3:.2f}s | 统计={stats} | 可视化={overview_path}")

    if plan is None:
        (cycle_dir / "plan_summary.json").write_text(
            json.dumps({"ok": False, "stats": stats}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print("[失败] 未找到通过全链路避障与限位校验的抓取方案，请查看 overview.png。")
        return False

    summary = plan.to_summary()
    summary["ok"] = True
    summary["stats"] = stats
    (cycle_dir / "plan_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        f"[规划通过] 来源={plan.candidate.source} 置信度={plan.candidate.score:.3f} | "
        f"抓宽={plan.candidate.width_m*1000:.1f}mm (张开 {plan.open_width_m*1000:.0f}mm -> 闭合 {plan.close_target_m*1000:.0f}mm) | "
        f"IK误差={plan.ik_pos_err_mm:.2f}mm/{plan.ik_rot_err_deg:.2f}° | "
        f"全程最小障碍间隙={plan.min_obs_clearance_mm:.1f}mm"
    )

    if args.mode == "observe":
        print(f"[只读结束] observe 模式不会驱动机械臂。请检查 {overview_path} 与 {cycle_dir / 'plan_summary.json'}。")
        return True

    if args.mode == "dry-run":
        print("[DRY-RUN] 逐段离线复核全部 8 段关节轨迹：")
        for seg_name, k0, k1, op in plan.segments:
            q0, q1 = plan.waypoints[k0], plan.waypoints[k1]
            dq_deg = float(np.rad2deg(np.max(np.abs(q1 - q0))))
            print(f"  - {seg_name:22s}: {k0:14s} -> {k1:14s} | max_dq={dq_deg:5.1f}° | gripper={op*1000:4.0f}mm")
        print("[DRY-RUN 通过] 如需真机执行，请运行：--mode execute --arm")
        return True

    # === 真机执行模式（execute）===
    if not args.arm:
        raise SystemExit("安全拦截：--mode execute 必须同时显式传入 --arm。")

    if cycle_idx == 1:
        print("\n" + "=" * 72)
        print("⚠️  真机安全确认：即将驱动 PiPER 左臂 (can_l_follower) 抓取黄色木板内物体并投放到右边竹篮！")
        print(f"   速度={args.speed}% | 夹持力={cfg.safety['grip_force_n']}N | 随时按 Ctrl-C 立即锁停。")
        print(f"   可视化检查图：{overview_path}")
        print("=" * 72)
        ans = input("确认工作台人员已撤离、急停在手边，请输入 ENABLE 开始执行：").strip()
        if ans != "ENABLE":
            print("已取消真机执行。")
            return False

    speed_rad_s = float(np.clip(args.speed / 50.0 * 0.55, 0.18, 0.65))
    with SafeLeftArm(
        cfg.left_arm,
        moves=True,
        speed_percent=args.speed,
        grip_force_n=float(cfg.safety["grip_force_n"]),
    ) as arm:
        def _confirm(step_desc: str) -> None:
            if args.step_confirm:
                input(f"  [单步确认] 回车执行：{step_desc} ...")

        wp = plan.waypoints
        print("[执行 1/8] 打开夹爪并移至木板上方安全中转位...")
        _confirm("张开夹爪 + 移至木板上方")
        arm.set_gripper(plan.open_width_m, wait_s=0.7)
        arm.move_to(wp["transit_pick"], max_joint_speed_rad_s=speed_rad_s, label="transit_pick")

        print("[执行 2/8] 移至预抓位...")
        _confirm("移至预抓位")
        arm.move_to(wp["pregrasp"], max_joint_speed_rad_s=speed_rad_s * 0.85, label="pregrasp")

        print("[执行 3/8] 缓慢直线接近抓取点...")
        _confirm("接近抓取点")
        arm.move_path(plan.approach_path or [wp["grasp"]], max_joint_speed_rad_s=speed_rad_s * 0.55, label="approach_grasp")

        print(f"[执行 4/8] 闭合夹爪（目标 {plan.close_target_m*1000:.1f}mm）...")
        _confirm("闭合夹爪")
        held_w = arm.adaptive_pinch(plan.open_width_m, min_width_m=0.001)
        print(f"   实测夹爪开度 = {held_w*1000:.1f} mm")
        if held_w < float(cfg.safety["min_held_width_m"]):
            print("   [提示] 实测开度过小，可能未夹到物体，先安全抬起回停靠位。")
            arm.set_gripper(float(cfg.safety["gripper_open_m"]), wait_s=0.6)
            arm.move_to(wp["pregrasp"], max_joint_speed_rad_s=speed_rad_s * 0.7, label="abort_pregrasp")
            arm.move_to(wp["park"], max_joint_speed_rad_s=speed_rad_s * 0.8, label="abort_park")
            return False

        print("[执行 5/8] 垂直抬起物体...")
        _confirm("垂直抬起物体")
        arm.move_path(plan.lift_path or [wp["lift"]], max_joint_speed_rad_s=speed_rad_s * 0.65, label="lift_object")

        print("[执行 6/8] 飞越竹篮提手移至篮子上方...")
        _confirm("移至竹篮上方")
        arm.move_to(wp["above_basket"], max_joint_speed_rad_s=speed_rad_s * 0.75, label="above_basket")

        print("[执行 7/8] 下降至安全投放点并松开夹爪...")
        _confirm("下降并松开投放")
        arm.move_to(wp["drop"], max_joint_speed_rad_s=speed_rad_s * 0.60, label="drop")
        arm.set_gripper(float(cfg.safety["gripper_open_m"]), wait_s=0.8)

        print("[执行 8/8] 撤离竹篮并返回左臂停靠位...")
        _confirm("撤离并回停靠位")
        arm.move_to(wp["retreat_basket"], max_joint_speed_rad_s=speed_rad_s * 0.75, label="retreat_basket")
        arm.move_to(wp["park"], max_joint_speed_rad_s=speed_rad_s * 0.85, label="park")
        print("[完成] 本轮抓取并投放到右边竹篮已安全完成！")
    return True


def main() -> None:
    args = _parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base_out = Path(args.out_dir) if args.out_dir else (RUNS_DIR / f"{stamp}_{args.mode}")
    base_out.mkdir(parents=True, exist_ok=True)

    cycles = args.max_cycles if args.loop else 1
    try:
        for i in range(1, cycles + 1):
            ok = run_once(args, i, base_out)
            if not ok:
                break
            if args.loop and args.mode == "execute":
                time.sleep(0.8)
    except OperatorStopped as exc:
        print(f"\n[急停保持] {exc}")
        sys.exit(130)
    except RobotError as exc:
        print(f"\n[硬件安全拦截] {exc}")
        sys.exit(2)


if __name__ == "__main__":
    main()
