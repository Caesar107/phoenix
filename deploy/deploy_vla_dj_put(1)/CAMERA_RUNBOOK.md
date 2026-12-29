# LB-DC-0008 VLA 环境与相机运行手册

更新日期：2026-11-24。本文记录当前实际配置，不沿用旧 joint26/26 维说明。

## 结论与当前状态

- 当前模型协议是 `rokae-tea-snack16-v1`，不是旧 26 维协议。
- 云端推理服务正在 evo-cloud 的 `127.0.0.1:8001` 监听，健康检查返回 `OK`。
- 真机重启后，本机到云端的 `127.0.0.1:8001` SSH 隧道尚未恢复。
- 三台 Orbbec 的 USB、序列号和角色映射均正确。
- 本次检查结束后没有保留相机进程；需要按下文单一入口重新启动。
- 暂停非 dry-run 真机运动。相机逐轮健康门禁和动作执行节拍问题修复前，不应运行 `run.py --go`。

昨天的相机异常不只是 ROS 配置问题。内核日志在 2026-11-23 15:34 和
16:11 两次记录到 Orbbec `component_container` 卡在 USB xHCI 提交路径并触发
`hard LOCKUP`；相机日志在锁死前 8–12 秒同时停止。11 月 24 日另有一次外部
Docker stop/restart 请求，容器被强杀后相机没有自动恢复。

## 当前有效栈

| 项目 | 当前值 |
| --- | --- |
| 真机 | `evolabs@192.168.22.231`，主机名 `LB-DC-0008` |
| 系统 | Ubuntu 24.04.5 LTS，kernel `7.0.0-42-generic` |
| 部署目录 | `/home/evolabs/zml/deploy_vla_dj_put` |
| Conda | `/home/evolabs/miniconda3/envs/zml_perception`，Python 3.12.16 |
| 关键 Python 包 | numpy 2.5.4，OpenCV 5.0.0，websockets 17.4 |
| ROS | Jazzy，`ROS_DOMAIN_ID=0`，`rmw_zenoh_cpp`，discovery `LOCALHOST` |
| Zenoh | 本机 router `127.0.0.1:7447` |
| 相机容器 | `evo_dev_evolabs`，image `evo_dev-amd64:20261103` |
| 云端 | `root@8.130.155.172 -p 1020`，策略端口 8001 |
| 模型 | `pi05_rokae_tea_snack_new16_lora/pi05/10000` |
| Prompt | `Pour tea into the cup.` |
| 状态/动作 | 16D：`[L7, Lclosure, R7, Rclosure]` |
| 动作块 | `(50, 16)`，contract 声明 30 FPS |

Conda 若打印 `anaconda-auth` / `pydantic_core.ArgsKwargs` 插件错误，使用：

```bash
source ~/miniconda3/etc/profile.d/conda.sh
export CONDA_NO_PLUGINS=true
conda activate zml_perception
```

## 三路相机唯一配置

| 角色 | 序列号 | ROS topic | 当前输出 | USB 控制器 |
| --- | --- | --- | --- | --- |
| waist/head | `CPB94630004L` | `/clawbot_cam_waist/color/image_raw` | RGB 1280×800 @ 30 | Intel xHCI 00:14.0 |
| left wrist | `AY696630025` | `/clawbot_cam_left/color/image_raw` | RGB 1920×1080 @ 30 | Intel xHCI 00:14.0 |
| right wrist | `AY6H3630185` | `/clawbot_cam_right/color/image_raw` | RGB 1920×1080 @ 30 | Renesas xHCI 06:00.0 |

模型使用三路 RGB，均不旋转 180°。当前 `rotation=0` 与
`joint26/contract.json` 的 `rotate180=false` 一致。`lib/cameras.py` 顶部旧注释中
“head must rot180 / no wrist cameras”是过时信息，不可据此改配置。

真实配置来源：

- `/etc/linkerbot_config/device/LB-DC-0008_camera.json`
- `joint26/site.json`
- `joint26/contract.json`
- `config.py`
- `scripts/start_cameras.sh`
- `/evo/scripts/sensors/cameras_run_collection.sh`

三路当前为 `standalone`，不是跨相机硬同步。腕相机自动曝光开启、50 Hz
anti-flicker。waist 启动时有 `gmsl_trigger_fps_ illegal: 3000` 警告，虽然最终进入
STANDALONE，仍需修 launch 参数或驱动。

## 相机只允许一个所有者

collection UI 和本部署的 `scripts/start_cameras.sh` 不能同时使用。部署脚本会清理
已有 collection/Orbbec 进程，脚本退出时也会停止它自己启动的三路相机。

推理期间统一由部署脚本管理：

```bash
cd /home/evolabs/zml/deploy_vla_dj_put
tmux new -s vla-cameras
source ~/miniconda3/etc/profile.d/conda.sh
export CONDA_NO_PLUGINS=true
conda activate zml_perception
bash scripts/start_cameras.sh
```

保持该 tmux/终端运行。不要在之后执行以下操作：

- collection UI 再次 Start Cameras；
- `luban_framework/scripts/service.sh stop`；
- `docker restart evo_dev_evolabs`；
- 再开第二份 `scripts/start_cameras.sh`。

退出相机：在相机 tmux 中按 `Ctrl+C`。脚本的退出清理会停止三路相机。

`scripts/prep_vla_station.sh` 当前先停 framework、最后却默认假定相机仍保留，逻辑
不可靠。若必须运行它，应在启动相机之前运行；不要在相机启动后再运行。

## 每次推理前的只读相机预检

另开终端执行：

```bash
cd /home/evolabs/zml/deploy_vla_dj_put
source ~/miniconda3/etc/profile.d/conda.sh
export CONDA_NO_PLUGINS=true
conda activate zml_perception
python tools/camera_preflight.py --seconds 5
```

该工具不会导入机器人 SDK、不会连接机械臂、不会发布控制命令。它检查：

- 三条唯一 topic 是否都有新帧；
- FPS 是否至少 25；
- 最新帧接收年龄是否不超过 250 ms；
- 三路 ROS header 时间差的 P95 和最新值是否不超过 40 ms；
- header 是否重复、图像是否接近全黑/全白；
- encoding、stride、分辨率和实际送入模型的 224×224 画面。

输出目录为 `_logs/camera_preflight/<时间>/`，其中：

- `report.json`：数值结果和 PASS/FAIL 原因；
- `montage_raw.png`：三路原始视野拼图；
- `montage_policy224.png`：模型实际看到的三路 224×224 拼图；
- 每路 `*_raw.png` 和 `*_policy224.png`。

只有结果为 `PASS` 且人工确认两张 montage 视角正常，才可继续调试推理。

本次临时实测结果：waist 30.04 FPS、left 29.96 FPS、right 29.38 FPS；接收年龄
分别约 25/6/16 ms；三路最新帧时间差均值 21.3 ms、P95 28.8 ms。画面非黑、颜色
和方向正常。左腕画面被手本体遮挡较多，右腕边缘也有手本体，这是安装视野问题。

## 云端服务和隧道

云端当前服务：

```text
python .../serve_tea_snack16.py --kind pi05 \
  --run-file /opt/evo-training/tea_release_ca3e8c68/serving-run.json --port 8001
```

在真机建立隧道：

```bash
ssh -N \
  -L 127.0.0.1:8001:127.0.0.1:8001 \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -p 1020 root@8.130.155.172
```

另一个终端确认：

```bash
curl -fsS --max-time 3 http://127.0.0.1:8001/healthz
```

应输出 `OK`。当前 Mac 上必须显式使用 `~/.ssh/id_rsa_evo` 才能登录云端；真机本身
目前没有这把私钥，不能假定它已经具备免密隧道能力。

## 当前推理代码的阻断项

在下列两项修复和验证前，不运行非 dry-run：

1. `run.py` 只在开头等到过一次三路画面。运行中断流后，`lib/cameras.py` 会持续
   返回最后缓存帧；真实运行没有执行 250 ms freshness、40 ms skew 或冻结门禁。
2. contract 声明动作 30 Hz，但 11 月 23 日两次实跑每 8 点平均约 5.1 秒，实际仅
   1.56 waypoint/s，慢约 19 倍。每个 chunk 在约 5 秒内开环执行，期间不重新观测。

此外：

- 25° 跳变保护只覆盖第一个 chunk；
- 运行日志没有保存真实三路输入和 header 时间戳，昨天的实际画面无法复盘；
- `run.py` 不带 `--go` 时使用 dummy 图，不是实机相机 dry-run；
- `dry_run.py --live` 使用 `/joint_states`，与真实 SDK 状态路径不同，不能替代实机
  闭环验证。

建议生产代码下一步加入：逐轮 freshness/skew/freeze fail-stop、每个 waypoint 前健康
检查、运动前强制保存并确认三路 montage、每个 chunk 的图像时间戳/state/actions
记录，以及动作节拍重构。

## 机械臂复位与保持手型

`tools/goto_init.py` 和 `tools/goto_teleop_home.py` 固定只复位机械臂，
不连接双手、不下发 ready/close，双手保持复位前的手型。
不需要再附加 `--no-hand` / `--no-hands`，旧参数仍兼容。

```bash
python tools/goto_init.py --go --right
bash scripts/goto_teleop_home.sh --go
```

去掉 `--go` 只打印目标。`goto_init.py --go` 仅复位左臂，
`goto_teleop_home.sh --go --left-only` 也仅复位左臂。

当前左右 ready 的 hw255 均为 `[255,0,81,81,81,81]`，统一定义在
`lib/grip.py`；复位不调用该手势。`run.py --go` 启动和策略 ready 仍使用它。

## USB/系统层整改

软件门禁只能防止旧帧继续推理，不能解决内核 xHCI 锁死。系统层优先项：

1. 推理相机改为 color-only，关闭 depth/IR/RTP；腕相机优先降到 1280×720 @ 30。
2. 不让 waist 和 left 继续共用同一个 Intel xHCI；把三台相机分散到独立控制器。
3. 补齐并验证 Renesas uPD720202 的 `renesas_usb_fw.mem`；当前开机回退到 ROM。
4. 修复 `/run/user/1000/luban-zenoh-router-1000` 的属主/启动依赖，消除开机时
   `Permission denied` 和首次业务启动失败。
5. 降低 Orbbec 每帧 INFO 日志并加轮转；现有相机日志约 8.5 GB。
6. 修复 waist 的 `gmsl_trigger_fps=3000` 参数警告后再做 30 分钟以上稳定性测试。

每次系统或 Docker 重启后，都重新检查 Zenoh、相机和隧道，不依赖旧进程：

```bash
ss -ltn 'sport = :7447'
pgrep -af 'cameras_run_collection|clawbot_cam_.*_container|component_container'
ss -ltn 'sport = :8001'
```

随后按“唯一所有者启动 → camera_preflight PASS → 人工看 montage”的顺序恢复。
