# PiPER 左臂抓取任意物体，放进右边竹篮（`piper_anygrasp_real`）

把东西放到木板上，一样、好几样、堆成一堆都行。左臂自己找到它们、挑抓法、一个个抓起来放进竹篮，再拍照核对；没抓到就换一种抓法重来。不需要事先认识物体，也不需要为新物体训练。

![网页控制台：左边是木板，中间是认出来的东西，右边是竹篮和急停](docs/page.jpg)

*网页控制台：左边是俯视相机拍到的木板，中间是认出来的东西，右边是竹篮和急停。这里点选了三样，按编号的顺序抓，别的不碰。*

## 它是怎么抓的
1. **拍照**：左臂在旁边的拍照位，俯视相机（`cam_high`、`cam_low`）拍彩色图和深度图。
2. **找木板**：照着四个角的圆钉对准木板现在的位置（误差 2 毫米内），木板挪了一点、转了一点、掉了头都不用改设置。
3. **找物体**：SAM 把每个地方都画上几十个大大小小的轮廓，两种小网络（`outline_net.py`）一起投票，从里面挑出正好是一样东西的那些，所以堆在一起、互相压着也分得开。再配合深度算出形状，深度图边缘不准，按真实照片量出来的规律修正。没有边界的影子、从洞里看见的木板、木板边上的假深度、垂在木板上方的手臂线缆都不算东西。
4. **想抓法**：在物体的立体形状上枚举几百到几千种抓法（方向、倾角、位置、深浅），去掉放不下手指、手臂够不着的。
5. **挑抓法**：打分网络看两指之间和周围的形状，预测每种抓法的成功率。它是在物理仿真里试抓几万次训练出来的。
6. **规划**：没被压着的先抓，从成功率最高的开始，找一条全程不碰东西的路：伸下去、抬起、绕过提手、放进篮子。
   - 有一截伸出画面的，把握不到一半就不硬抓，网页会说往哪挪。仿真里这样硬抓 18 次只成 3 次，还容易把东西推下木板。
7. **伸手前看一眼**：伸过去的路上和停在物体上方时各拍一张。
   - 夹爪：照片里的位置和计算的比一比，左右差几毫米就补几毫米。高低从照片里看不出来，按 `runs/touch.json` 里的数补，平时就是照着真机照片估的 4.5 毫米。
   - 物体：被人拿走了、挪远了，就不往下伸，重新认；只挪了几毫米，就跟着挪过去抓。
   - 人手：木板上方有手，就停着等手拿开；30 秒还在就停止这一轮。
8. **接着抓下一个**：手臂往竹篮搬的时候，另一个进程已经在算下一个。松手时拍一张快照，确认刚抓的不在了、下一个没动过，就直接从竹篮上方去抓下一个，不回原位。旁边的东西动了、但不碍着下一个，也不停；下一个被手臂挡着看不见，就先往那边走，伸下去之前看见它没动才抓。真有妨碍才转开重新认一遍。
9. **出了岔子**：手指提前碰到东西就退回，不硬抓；夹空了、半路掉了，看手指的读数就能发现，不会算成放进了竹篮；手指几乎合到底、读数分不出来的（软玩具夹扁了只有几毫米），看松手时的照片，照片也说不准就重新认一遍；没抓就不见了的（被碰下木板，或者和别的一起抓走了）也会说出来。每个物体一轮最多试 3 次，还不行就先跳过，说明原因；再点一次会重新试。

## 能抓什么、不能抓什么
| 情况 | 说明 |
|---|---|
| 大小 | 至少有一处窄于 8.5 cm（夹爪最多张开 9.5 cm）。大盘子、大碗可以夹边沿 |
| 很薄 | 高出木板不到 2.5 mm 的抓不了；薄片要贴着板面夹，对高度误差很敏感 |
| 灰的薄片 | 紧贴着高的东西时会被当成影子，等高的拿走了才认得出来 |
| 透明、反光 | 深度相机测不到，只会报告看见了，不会去抓 |
| 位置 | 两台相机都偏右，木板左边一条看不全：贴着板面能看全 90%，10 cm 高的东西只剩 70% 的位置能看全。放在木板中间偏右最好；把 `cam_high` 往左转约 10° 再重新标定，能看全的位置会变成 100% / 93% |
| 堆在一起 | 可以。先抓没被压着的，拿走一个再认一遍露出来的。同样是黑的、又紧挨着的，有时会认成一个 |
| 软的、会变形的 | 真机上抓过毛绒玩具、塑料蔬菜；软塌塌的薄东西最容易失败 |

## 安装（换一台电脑时看）
要有：Linux、Python 3.12、NVIDIA 显卡（认东西占约 3 GB 显存；没有也能跑，认一次要 20 秒左右）、两台 RealSense 相机、接在 CAN 口 `can_l_follower` 上的 PiPER 左臂。
```bash
git clone git@github.com:heliang-pu/piper_anygrasp_real.git && cd piper_anygrasp_real
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/hf download facebook/sam-vit-base config.json preprocessor_config.json model.safetensors      # 认东西用的 SAM，358 MB，GitHub 放不下
.venv/bin/python -m pytest -q tests      # 单元测试，不碰相机和手臂
.venv/bin/python scripts/run_pick_to_basket.py --mode observe --snapshot tools/sim_base/snapshot      # 拿仓库里的一张照片试一遍：认东西、选抓法、规划，出一张示意图
```

- `config/` 里的标定只对现在这张桌子、这两台相机、这只左臂有效。换了任何一样，都要重新标定（`tools/calibrate_from_photos.py`）再上真机。
- 命令行里用文字指定抓什么（`--prompt`）还要一个模型，约 600 MB：`.venv/bin/hf download google/owlv2-base-patch16-ensemble`。网页用不到。
- 不在仓库里的：`runs/` 里的抓取记录和训练数据；仿真用的物体模型，下载方法见「工具」最后。

## 使用
左臂底座左边留出约 35 cm 空地（拍照时手臂会往那边转开）。如果 `piper-coffee` 的网页后台占着相机，先停掉它：
```bash
/home/phl/workspace/piper-coffee/stop.sh
```

网页控制台（端口 8792，没有密码，只应在可信的网络里开）：
```bash
./start_web.sh        # 停掉用 ./stop_web.sh
```

1. 把东西放进画面上的虚线框里，手拿开，轮廓会自动圈出来。左臂断电趴着也没关系，开始后它会先慢慢起来。
2. 点画面里的东西，按你点的顺序抓；什么都不点就是全部。虚线轮廓的抓不了，点它看原因。
3. 按「全部抓走」或「抓选中的」。要点两下：第一下问周围有没有人，第二下才动。
4. 想停：「抓完这个就停」会放好手上这个；红色「急停」或 Esc 会马上停住。**这台机器没有实体急停按钮**，第一次用从 25% 开始，人守在旁边。
5. 急停时手里夹着东西：按「左臂回原位」，它不会松手；用手接住，再按「松开夹爪」。

堆在一起的也直接点。虚线的压在别的东西下面，要先抓走上面的。手机上也能用：

| 一堆东西 | 手机 |
|:---:|:---:|
| <img src="docs/page_heap.jpg" width="600" alt="一堆东西：八样现在能抓，虚线的三样压在下面"> | <img src="docs/page_phone.jpg" width="180" alt="手机上的样子"> |

这几张截图用的是 2026-12-24 真机拍下的照片，认出哪些东西、哪些能抓，都是程序自己算的；截图时没有接手臂。一堆东西那张里，遥控器中间被压住了，所以只圈出上半截。


- 手的高度：手的真实高度和关节角算出来的差几毫米，抓矮东西时要补上。**不用量，直接抓就行**，默认按照片估的 4.5 毫米补（`runs/touch.json`）。重新标定、动过手臂底座或相机以后，如果矮东西老是抓空，可以点「记录」里的「量手的高度」：左臂合着手指，在空木板上轻点 3 下，大约 40 秒，量好的数自动存进去。
- 「重新看一遍」只拍照、只规划，不动手臂。
- 每次抓取的照片、计划和经过存在 `runs/web_日期_时间/` 里。

命令行也能用。只看不动：拍照、规划、出图，不发任何控制指令：
```bash
.venv/bin/python scripts/run_pick_to_basket.py --mode observe
```

抓一个，每一步按回车确认。按 Ctrl-C 手臂会停在原地：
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

## 真机成绩
2026-12-24 晚上，旧版（c366719），用户自己放的东西（遥控器、充电头、铝罐、黑盒子、塑料板、软玩具……）抓了 81 次。去掉 7 次东西已经被人拿走、挪走，或者另有原因不能算的，74 次里成了 50 次（68%）。

没成的主要原因是**手比关节角算出来的高约 5 毫米**（两台相机看手指的深度、碰到木板时的读数都是这个数），矮的、圆边的从上面滑过去。另有 3 次是同一个遥控器：木板往左挪过，它伸出了画面左边，每碰一次就更往外跑。

拿现在的打分网络重新给这 74 次打分，按手的真实高度算：

| 打分 | 次数 | 真的抓成 |
|---|---|---|
| 80 分以上 | 34 | 31（91%） |
| 50~80 分 | 18 | 12（67%） |
| 50 分以下 | 22 | 7（32%） |

和 4c7b057 的打分网络比，在这 74 次上没有更准，也没有更差（排对先后的本事 AUC 0.83 → 0.82，差别在误差里）。

同样这些东西，现在的版本自己选的抓法平均 88 分。

2026-12-27 晚上，现在的版本第一次上真机，用户自己放的东西，速度 100%：12 样东西抓了 13 次，成了 10 次（77%）。1 次夹空，换一种抓法就抓起来了；另有 2 样没抓成：一样是半圆的薄钢圈，反光，照出木头的颜色，先被认成两截（去夹的是 29×13×9 mm 的一截），夹空以后又被当成木纹漏掉，其实还在木板上；一样是网格笔筒，一半伸出画面左边，夹着筒壁抬起时滑掉，之后在木板上找不到了。一次放两样的时候，平均 5.3 秒和 6.3 秒一个。次数还太少，说明不了比旧版好多少。

钢圈被漏掉的原因已经改了：矮于 8 毫米、颜色又像木板的，以前一律当成木纹，现在网络有 75% 以上的把握就留下。换上以后那张照片里的钢圈认得出来；当晚存下的 23 张照片新旧两版各认一遍，只有这一张不同，9 张空木板一个假东西也没有。另外 153 张真机照片、335 张仿真照片上也没有多出假东西（这条规则在那些照片上本来就一次也没起过作用）。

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

一个接一个地抓（仿真，2026-12-24，网页默认的走法，按人选的顺序，速度 100%）：

| 考试 | 物体数 | 进篮子 | 掉在旁边 | 留在木板上 | 每抓一次 | 平均每个物体 |
|---|---|---|---|---|---|---|
| 一次摆 2~8 个，散开（46 场） | 191 | 166 | 8 | 17 | 5.6 秒 | 12.1 秒 |
| 一次挤着摆 5~8 个（18 场） | 116 | 88 | 7 | 21 | 5.3 秒 | 14.7 秒 |

堆成一堆（仿真，2026-12-24 夜里，倒成一堆、互相压着的 5~8 个，同样的堆新旧两版各考一遍，轮廓用真实的，不考认轮廓）：

| 考试 | 版本 | 物体数 | 进篮子 | 掉在旁边 | 留在木板上 | 平均每个物体 |
|---|---|---|---|---|---|---|
| 34 堆 | 旧版 e1304e5 | 217 | 199（92%） | 13 | 5 | 11.5 秒 |
| 34 堆 | f1e138c | 217 | 209（96%） | 6 | 2 | 11.7 秒 |
| 另外 15 堆 | f1e138c | 94 | 92 | | | 11.6 秒 |
| 另外 15 堆 | e71e03a | 94 | 93 | | | 10.4 秒 |
| 27 堆，个头照着真机抓过的来，带真手的偏差 | 装着的旧版 c366719 | 182 | 178（98%） | 2 | 2 | 10.3 秒 |
| 27 堆，同上 | 新版 8367131 | 182 | 178（98%） | 4 | 0 | 9.2 秒 |

堆成一堆，用真正的 SAM 认轮廓（仿真，2026-12-27，5~8 个一堆，同样的 81 堆新旧两版各考一遍；55 堆里一半是斜面、尖头、几块拼成的怪东西，26 堆是普通东西）：

| 版本 | 物体数 | 进篮子 | 掉在旁边 | 留在木板上 | 每个试几次 | 平均每个物体 |
|---|---|---|---|---|---|---|
| 4c7b057 | 530 | 484（91%） | 24 | 22 | 1.47 | 12.7 秒 |
| 现在（两个网络都重新训练过） | 530 | 497（94%） | 17 | 16 | 1.33 | 11.6 秒 |

这些差别不算稳：多进篮子的 2.5 个百分点可能是碰巧（95% 的范围 −0.4 ~ +5.7），每个物体少试 0.10 次（−0.19 ~ −0.01）。另一份独立的考试（同一天，51 场 338 个普通东西，成堆、紧挨着、伸出画面，轮廓直接给对的）里看不到差别：进篮子 312 对 313，每个试 1.10 对 1.11 次，9.7 对 9.6 秒。实在的进步是下面的认轮廓。

认轮廓，在没训练过的照片上（真机照片分三批，轮流拿一批当考题，用其余的训练）：

| 考试 | 物体数 | 以前的做法 | 加上互相参考的网络 | SAM 自己的上限 |
|---|---|---|---|---|
| 真机照片 142 张 | 532 | 79% | 84% | 94% |
| 仿真照片 327 张 | 1424 | 73% | 78% | 87% |

真机抓过的 81 张照片逐张对照：60 张认得一样，21 张不同，大多变好。变差的是同一堆的 3 张（12-24 23:49，遥控器压着带支架的相机）：以前相机的黑色部分单独算一个，现在有一块算进了遥控器。

真机照片里很多是同样的东西反复出现，实际没有 532 样。再加仿真照片，只有仿真的考分还在涨，真机的不涨了；要再往上，得有更多真机照片。

“平均每个物体”把开头认物体、最后核对和没抓成重来的时间都算进去了。散开摆时约 18%、挤着摆时约 31% 的抓取会半路滑掉（大多在刚抬起来的时候），掉在木板上的会重新抓。

真机空跑（2026-12-24，左臂真的动，抓的是假想的盒子，不夹东西），从一个物体到下一个物体的时间：

| 速度 | 平均一个 | 关节最多落后指令 |
|---|---|---|
| 25% | 11.1 秒 | 2° |
| 50% | 7.2 秒 | 8° |
| 75% | 5.9 秒 | 16° |
| 100% | 5.2 秒 | 23° |

再测一次（左臂会动，先清场）：`curl -X POST -H 'Content-Type: application/json' -d '{"speed": 50, "count": 5}' http://127.0.0.1:8792/api/dry`，结果在网页的「记录」里。黑着灯也能跑。

两种挑抓法的办法在同一批 75 个物体上比，每个物体只选一种抓法，不重试：

| 办法 | 抓成 |
|---|---|
| 枚举抓法 + 手写公式 | 84 ± 4% |
| 枚举抓法 + 打分网络（现在用的） | 90 ± 3% |

- 打分网络用 60、180、599 种物体训练，在没见过的物体上都是约 90%，**再加物体种类已经没有用**。剩下的失败主要是物体没拍全。
- 2026-12-27 又加了 12 万次试抓，一半是斜面、尖头、拼起来的东西，还有靠着木板边的。斜面东西上，它说九成以上把握的，真抓住的从 87% 升到 95%，不会再对着一抬就滑的楔子反复试。只抓一次的成功率没有变化（同样 608 个物体各抓 5 遍，差 −0.5 ± 0.7 个百分点）：更大的网络、更久的训练、斜着手去贴斜面，都试过，没有用。
- 伸手前看一眼夹爪，值得：标定误差加倍时，同样的摆法开和关对比，第一次就抓成的比例，普通物体 93% → 98%（97 个），薄片 79% → 90%（92 个）。误差只有平时的约 3 mm 时看不出差别。

仿真里加了标定误差（约 3 mm、1.5°）、随机的摩擦、重量和夹持力，照片按真实相机的毛病做旧。**但仿真不等于真机**，上真机后要重新统计。

## 代码
| 文件 | 内容 |
|---|---|
| `src/anygrasp_real/pipeline.py` | 主流程，网页、命令行和仿真测试共用 |
| `src/anygrasp_real/brain.py`、`mind.py` | 木板上有什么、谁是谁、下一个抓谁；在另一个进程里算，不耽误手臂 |
| `src/anygrasp_real/changes.py` | 两张照片之间哪里变了：东西还在不在、挪了多少、有没有人手 |
| `src/anygrasp_real/touch.py` | 轻点木板，量手的真实高度 |
| `src/anygrasp_real/dryrun.py` | 空跑测速：真的左臂，假想的盒子 |
| `src/anygrasp_real/motion.py` | 把路径点变成不停顿的运动 |
| `src/anygrasp_real/board.py` | 木板现在在哪 |
| `src/anygrasp_real/perception.py`、`segment.py`、`lens.py` | 找物体、修正深度、镜头畸变 |
| `src/anygrasp_real/outline_net.py` + `.npz`、`scene_net.npz` | 从 SAM 的轮廓里挑出正好是一样东西的。两种网络一起投票：一种每个轮廓各看各的（纯 numpy），一种让同一张照片里的轮廓互相参考（torch，跟 SAM 用同一块显卡，几十毫秒） |
| `src/anygrasp_real/sampler.py`、`grasp.py` | 枚举抓法、排序 |
| `src/anygrasp_real/grasp_net.py` + `.npz` | 打分网络，纯 numpy，不占显卡 |
| `src/anygrasp_real/planner.py`、`collision.py`、`kinematics.py` | 走法、避障、逆运动学 |
| `src/anygrasp_real/gripper_view.py` | 伸手前从照片里量夹爪的真实位置 |
| `src/anygrasp_real/robot_left.py` | 手臂驱动和安全保护 |
| `src/anygrasp_real/web/` | 网页控制台：页面、相机、读手臂状态 |
| `config/`、`models/` | 相机、手臂、木板的标定；手臂的模型 |
| `third_party/` | 手臂驱动，见「许可证」 |
| `tools/sim_base/` | 仿真的底图：一份真机照片，和拼出来的空木板 |

## 工具（都不碰相机和机械臂）
| 命令 | 用途 |
|---|---|
| `tools/closed_loop_test.py` | 整套流程的仿真考试；`heap` 是堆成一堆，各种考法写在文件开头 |
| `tools/train_outlines.py`、`train_scene.py` | 训练挑轮廓的两种网络 |
| `tools/compare_graspers.py` | 同一批物体上比较手写公式和打分网络挑的抓法 |
| `tools/collect_grasps.py`、`train_quality.py` | 仿真试抓攒数据、训练打分网络 |
| `tools/check_snapshots.py` | 在真实照片上检查识别 |
| `tools/calibrate_from_photos.py`、`handeye.py` | 用已有照片标定相机、手臂和木板 |
| `tools/web_test.py` | 用仿真手臂把网页的每个按钮点一遍 |
| `tools/rehearsal.py 1 --auto 50 --asleep` | 彩排：全用真的代码，只把相机和 CAN 换成仿真，按真实时间从断电趴着抓到木板清空；`--stop 100` 试急停 |
| `.venv/bin/python -m pytest -q tests` | 起身、回原位、急停、重试、记账、碰撞的单元测试，几秒钟 |

重新训练打分网络。采集只用 CPU；训练 CPU、显卡都行（`DEVICE=cuda`，8 GB 够用）。`SHAPES=sloped` 时一半是斜面、尖头、几块拼成的东西，还会堆在木板边上；不同几次采集的数据分别 `prep`，训练时用 `EXTRA="目录 目录"` 接在一起：
```bash
for k in $(seq 0 21); do nice -n 19 .venv/bin/python tools/collect_grasps.py $k/22 runs/grasps/new_$k.pkl 1200 2 & done; wait
.venv/bin/python tools/train_quality.py prep runs/grasps/new_*.pkl
.venv/bin/python tools/train_quality.py curves
for k in 0 1 2; do .venv/bin/python tools/train_quality.py fit $k & done; wait
.venv/bin/python tools/train_quality.py join
```

重新训练挑轮廓的网络（只用 CPU，十来分钟）。每张照片一个 npz：SAM 的全部轮廓、高度图、每样东西的真实轮廓，格式见 `tools/train_outlines.py` 的 `load()`。仿真照片几千张，真机照片几十张，真机的每张多算几倍：
```bash
.venv/bin/python tools/train_outlines.py prep <仿真照片的目录> runs/seg_sim.npz
.venv/bin/python tools/train_outlines.py prep <真机照片的目录> runs/seg_real.npz
OUT=runs/net_1.npz .venv/bin/python tools/train_outlines.py fit runs/seg_sim.npz "runs/seg_real.npz*4"
OUT=runs/net_2.npz GROWN=0.1 .venv/bin/python tools/train_outlines.py fit runs/seg_sim.npz "runs/seg_real.npz*10"
.venv/bin/python tools/train_outlines.py join src/anygrasp_real/outline_net.npz runs/net_1.npz runs/net_2.npz
```

第二种（轮廓互相参考的）要用显卡，8 GB 就够，每个网络 5 分钟左右。照片还是上面那些：
```bash
for s in sim real; do .venv/bin/python tools/train_scene.py prep <照片的目录> runs/scene_$s.npz; done
DEVICE=cuda COLOR=1 SEED=1 .venv/bin/python tools/train_scene.py fit runs/scene_color.npz runs/scene_sim.npz "runs/scene_real.npz*4"
DEVICE=cuda COLOR=0 SEED=2 .venv/bin/python tools/train_scene.py fit runs/scene_plain.npz runs/scene_sim.npz "runs/scene_real.npz*4"
.venv/bin/python tools/train_scene.py join src/anygrasp_real/scene_net.npz runs/scene_color.npz runs/scene_plain.npz
.venv/bin/python tools/train_scene.py exam src/anygrasp_real/scene_net.npz <没训练过的照片算好的 npz>
```

仿真用的物体（谷歌扫描的 1030 件日用品，约 160 MB）这样下载。采集训练数据和 `OBJECTS=robotwin` 的考试还要 RoboTwin 的物体模型，用环境变量 `SIM_OBJECTS` 指到它的 `assets/objects`：
```bash
mkdir -p assets_web && cd assets_web
git clone --filter=blob:none --no-checkout --depth 1 https://github.com/kevinzakka/mujoco_scanned_objects.git gso && cd gso
git sparse-checkout set --no-cone "/LICENSE" "/README.md" "/models/*/model_collision_*.obj"
git checkout main
```

## 许可证
- `third_party/pyAgxArm`：松灵官方的手臂 SDK，LGPL-3.0，2026-09-04 的版本，没有改动。不要换成最新的，新版改了关节限位。
- `third_party/robosyn`：我们队 RoboSynChallenge 参赛代码里连接真机的那几个文件，Apache-2.0，来源见里面的 `SOURCE.md`。
- 扫描物体：Google Scanned Objects，CC-BY 4.0，用的时候要署名；MuJoCo 版由 Kevin Zakka 整理（MIT）。
