# PiPER 左臂真机任意物体抓取项目（`piper_anygrasp_real`）

独立项目路径：`/home/phl/workspace/piper_anygrasp_real`

## 功能简介
- 直接复用已完成标定的双 RealSense D435 外参（`config/cameras.json`）与 PiPER 左臂运动学/偏置/碰撞模型（`config/rig.json`、`models/piper/`）。
- **零真值纯 RGB-D 感知**：自动剔除画面左下角左臂自身点云，在黄色木板区域（`config/task_roi.json`）内自动发现任意物体（3D 连通聚类 + SAM ViT-Base 掩码精修，支持 `--prompt` 语言筛选），同时实时测量右边竹篮及**拱形提手**的 3D 高度并规划避开提手的安全投放点。
- **任意抓取推理**：RTX 4090 上运行 **Contact-GraspNet PyTorch**（融合 `cam_high` + `cam_low` 点云，过滤 `<12mm` 退化宽度）+ 多角度几何切片兜底。
- **全链路碰撞与硬件安全**：每段轨迹均检查 6 轴限位余量、桌面/木板/中立柱/咖啡机/右臂边界/腕部相机自碰撞以及实测 RGB-D 障碍（含竹篮提手），支持 Ctrl-C 立即锁停。

## 运行前提
若 `piper-coffee` 网页后台正在占用 RealSense 相机，请先停止它：
```bash
/home/phl/workspace/piper-coffee/stop.sh
```

## 常用命令
1. **只读观测与可视化验收（默认，绝不动机械臂）**：
```bash
cd /home/phl/workspace/piper_anygrasp_real
.venv/bin/python scripts/run_pick_to_basket.py --mode observe
```
2. **离线轨迹复核（Dry-Run）**：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode dry-run
```
3. **真机单次抓取（建议首次加 `--step-confirm` 单步回车确认、低速 `--speed 20`）**：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode execute --arm --speed 20 --step-confirm
```
4. **真机连续清空黄色木板内所有物体到右边竹篮**：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode execute --arm --speed 25 --loop
```
