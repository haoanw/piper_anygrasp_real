# PiPER 左臂抓取任意物体，放进右边竹篮（`piper_anygrasp_real`）

把物体放到黄色木板上，左臂自己找到它、挑抓法、抓起来放进竹篮，再拍照核对；没抓到就换一种抓法重来。不需要事先认识物体，也不需要为新物体训练。

## 它是怎么抓的
1. **拍照**：左臂转开，俯视相机（`cam_high`、`cam_low`）拍彩色图和深度图。
2. **找物体**：SAM 画出木板上每个东西的轮廓，配合深度算出形状。深度图边缘不准，按真实照片量出来的规律修正。
3. **想抓法**：在物体的立体形状上枚举几百到几千种抓法（方向、倾角、位置、深浅），去掉放不下手指、手臂够不着的。
4. **挑抓法**：打分网络看两指之间和周围的形状，预测每种抓法的成功率。它是在物理仿真里试抓几万次训练出来的。
5. **规划**：从成功率最高的开始，找一条全程不碰东西的路：伸下去、抬起、绕过提手、放进篮子、回来。
6. **伸手前看一眼夹爪**：停在物体上方时再拍一张，把照片里夹爪的位置和计算的比一比，差几毫米就补几毫米。看不清就按标定走；差得离谱会提醒检查标定。
7. **执行和核对**：手指提前碰到东西就退回，不硬抓；夹空了、半路掉了都能发现；拍照确认后再决定重试还是抓下一个。每个物体最多换 3 种抓法。

## 能抓什么、不能抓什么
| 情况 | 说明 |
|---|---|
| 大小 | 至少有一处窄于 8.5 cm（夹爪最多张开 9.5 cm）。大盘子、大碗可以夹边沿 |
| 很薄 | 高出木板不到 2.5 mm 的抓不了；薄片要贴着板面夹，对高度误差很敏感 |
| 透明、反光 | 深度相机测不到，只会报告看见了，不会去抓 |
| 位置 | 两台相机都偏右，木板左边一条看不全：贴着板面能看全 90%，10 cm 高的东西只剩 70% 的位置能看全。放在木板中间偏右最好；把 `cam_high` 往左转约 10° 再重新标定，能看全的位置会变成 100% / 93% |
| 软的、会变形的 | 没有专门测试过 |

## 使用
开始之前看一眼网页里的画面：木板要和黄框对齐（挪过的话推回去），竹篮放在圈里，左臂底座左边留出约 35 cm 空地（拍照时手臂会往那边转开）。

如果 `piper-coffee` 的网页后台占着相机，先停掉它：
```bash
/home/phl/workspace/piper-coffee/stop.sh
```

网页控制台（端口 8792，没有密码，只应在可信的网络里开）：
```bash
./start_web.sh
```

只看不动：拍照、规划、出图，不发任何控制指令：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode observe
```

抓一个。**这台机器没有实体急停按钮**：网页上点右上角红色「急停」，命令行按 Ctrl-C，手臂会停在原地。第一次建议低速，每一步按回车确认，人守在旁边：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode execute --arm --speed 20 --step-confirm
```

一直抓到木板清空：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode execute --arm --speed 25 --loop
```

用以前存下的照片离线规划，不开相机也不读手臂：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode observe --snapshot runs/<某次运行>/snapshot
```

## 成绩（物理仿真，物体都没参与过训练）
整套流程（拍照、选抓法、规划、抓、放、核对、重试），2026-12-23 用全新的随机摆法考的：

| 考试 | 物体数 | 第一次就抓成 | 重试后进篮子 |
|---|---|---|---|
| 物体整个看得见 | 230 | 97% | 98% |
| 物体被画面切掉一部分 | 80 | 79% | 86% |
| 一次摆 2~4 个（110 场） | 291 | | 96% |
| 只考薄片，整个看得见 | 127 | 95% | 98% |
| 只考薄片，被画面切掉一部分 | 32 | 41% | 50% |
| 标定误差加倍，整个看得见 | 108 | 98% | 98% |
| 夹爪读数偏 5.4 mm，整个看得见 | 109 | 98% | 99% |

几种选抓法的办法在同一批 75 个物体上比，每个物体只选一种抓法，不重试：

| 办法 | 抓成 |
|---|---|
| Contact-GraspNet 原版 | 30 ± 5% |
| Contact-GraspNet，用仿真试抓的结果微调了输出层 | 60 ± 5% |
| 枚举抓法 + 手写公式 | 84 ± 4% |
| 枚举抓法 + 打分网络（现在用的） | 90 ± 3% |
| 枚举抓法和微调后的 GraspNet 合在一起 + 打分网络 | 87 ± 3% |

- 原版 GraspNet 提的抓法约八成是这只手臂够不着的，微调主要改掉了这一点。只调了输出层（CPU）；整个网络一起调要用显卡，没有做。
- 打分网络用 60、180、599 种物体训练，在没见过的物体上都是约 90%，**再加物体种类已经没有用**。剩下的失败主要是物体没拍全。
- 伸手前看一眼夹爪，值得：标定误差加倍时，同样的摆法开和关对比，第一次就抓成的比例，普通物体 93% → 98%（97 个），薄片 79% → 90%（92 个）。误差只有平时的约 3 mm 时看不出差别。

仿真里加了标定误差（约 3 mm、1.5°）、随机的摩擦、重量和夹持力，照片按真实相机的毛病做旧。**但仿真不等于真机**，上真机后要重新统计。

## 代码
| 文件 | 内容 |
|---|---|
| `src/anygrasp_real/pipeline.py` | 主流程，网页、命令行和仿真测试共用 |
| `src/anygrasp_real/perception.py`、`segment.py`、`lens.py` | 找物体、修正深度、镜头畸变 |
| `src/anygrasp_real/sampler.py`、`grasp.py` | 枚举抓法、排序；可以掺入 Contact-GraspNet 提的抓法 |
| `src/anygrasp_real/grasp_net.py` + `.npz` | 打分网络，纯 numpy，不占显卡 |
| `src/anygrasp_real/planner.py`、`collision.py`、`kinematics.py` | 走法、避障、逆运动学 |
| `src/anygrasp_real/gripper_view.py` | 伸手前从照片里量夹爪的真实位置 |
| `src/anygrasp_real/robot_left.py` | 手臂驱动和安全保护 |

## 工具（都不碰相机和机械臂）
| 命令 | 用途 |
|---|---|
| `tools/closed_loop_test.py` | 整套流程的仿真考试 |
| `tools/compare_graspers.py` | 同一批物体上比较几种选抓法的办法 |
| `tools/collect_grasps.py`、`train_quality.py` | 仿真试抓攒数据、训练打分网络 |
| `tools/graspnet_data.py`、`finetune_graspnet.py` | 仿真试抓攒数据、微调 Contact-GraspNet |
| `tools/check_snapshots.py` | 在真实照片上检查识别 |
| `tools/calibrate_from_photos.py`、`handeye.py` | 用已有照片标定相机、手臂和木板 |
| `tools/web_test.py` | 用仿真手臂把网页的每个按钮点一遍 |

重新训练打分网络（只用 CPU）：
```bash
for k in $(seq 0 21); do nice -n 19 .venv/bin/python tools/collect_grasps.py $k/22 runs/grasps/new_$k.pkl 1200 2 & done; wait
.venv/bin/python tools/train_quality.py prep runs/grasps/new_*.pkl
.venv/bin/python tools/train_quality.py curves
for k in 0 1 2; do .venv/bin/python tools/train_quality.py fit $k & done; wait
.venv/bin/python tools/train_quality.py join
```

仿真用的物体（谷歌扫描的 1030 件日用品，约 160 MB）这样下载：
```bash
mkdir -p assets_web && cd assets_web
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/kevinzakka/mujoco_scanned_objects.git gso && cd gso
git sparse-checkout set --no-cone "/LICENSE" "/README.md" "/models/*/model_collision_*.obj"
git checkout main
```

## 许可证
- 扫描物体：Google Scanned Objects，CC-BY 4.0，用的时候要署名；MuJoCo 版由 Kevin Zakka 整理（MIT）。
- **Contact-GraspNet 只允许非商用**，微调出来的权重也一样。默认流程没有用到它。
