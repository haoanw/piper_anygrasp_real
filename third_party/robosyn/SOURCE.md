# 来源

我们队（fmc3-no1）RoboSynChallenge 参赛仓库里连接真机的几个文件，不是主办方的代码。Apache-2.0（见 [LICENSE](LICENSE)），取自 2026-11-23 的版本，内容没有改动：

| 这里 | 原来的位置 |
|---|---|
| `real_robot/__init__.py`、`real_robot/hardware.py`、`real_robot/conversions.py` | `policy/fmc3_no1/real_robot/` |
| `reset_arms.py` | `scripts/sim2real/reset_arms.py` |

本项目只通过 `src/anygrasp_real/robot_left.py` 用它们：连接手臂、读关节、发关节和夹爪目标。`reset_arms.py` 只是放在一起备用，本项目的代码没有调用它。
