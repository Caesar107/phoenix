# deploy_vla_dj_put

LB-DC-0008 上的茶/零食 VLA 部署。当前有效协议为
`rokae-tea-snack16-v1`，不要再按旧 joint26/26 维文档操作。

## 当前契约

- 云端入口：本机 SSH 隧道后的 `ws://127.0.0.1:8000`
- checkpoint：Phoenix 双臂 Joint96，step 5000，去噪 5 步
- prompt：`prepare tea and a snack`
- 观测：waist、left wrist、right wrist 三路原始 RGB，不旋转、不在本地缩放。服务端整幅缩进 256 并补黑边，不裁剪。发给模型的夹爪是 0/1
- state：`float32[16] = [L7, Lclosure, R7, Rclosure]`
- action：`float32[32,16]` 绝对臂关节弧度 + 双手 closure 0–1
- RTC：每轮执行 16 步，推理时把还没执行完的 8 步作为 `action_prefix`。回放速度 0.5（`--arm-speed 50`）
- 真机用 `python run_prefetch.py --go --yes`（默认带 RTC 预取）。`run.py` 是同步重规划，不发前缀
- ROS：domain 0、`rmw_zenoh_cpp`、LOCALHOST discovery

详细环境、相机序列号、唯一启动流程、故障证据和恢复步骤见
[`CAMERA_RUNBOOK.md`](CAMERA_RUNBOOK.md)。

## Conda

```bash
source ~/miniconda3/etc/profile.d/conda.sh
export CONDA_NO_PLUGINS=true
conda activate zml_perception
cd /home/evolabs/zml/deploy_vla_dj_put
```

`CONDA_NO_PLUGINS=true` 用于绕开当前 base Conda 的 `anaconda-auth` /
`pydantic_core.ArgsKwargs` 插件冲突。

## 无运动检查

云端 dummy 冒烟：

```bash
python dry_run.py --dummy --steps 1
```

相机由唯一的专用终端启动并保持运行：

```bash
bash scripts/start_cameras.sh
```

另开终端做只读相机预检：

```bash
python tools/camera_preflight.py --seconds 5
```

预检结果和三路预览保存在 `_logs/camera_preflight/<时间>/`。

## 机械臂复位，保持手型

两种复位入口固定只操作机械臂，不连接双手、不下发手势，双手保持当前手型。
旧的 `--no-hand` / `--no-hands` 参数可继续使用，但已无需添加。

```bash
python tools/goto_init.py --go --right   # 双臂到 assets/init_q.txt 初始角
bash scripts/goto_teleop_home.sh --go    # 双臂到 teleop_params.yaml home
```

去掉 `--go` 可只打印目标。`goto_init.py` 不加 `--right` 时只复位左臂；
`goto_teleop_home.sh --left-only` 也可只复位左臂。

手势定义统一在 `lib/grip.py`：左右 ready 均为 hw255
`[255,0,81,81,81,81]`，用于推理启动/策略要求 ready 时。
复位工具不再调用 ready，也不会执行 `init_q.txt` 中的 grip 通道。
本次没有改变推理启动时的 ready 流程和闭合抓取手势。

## 当前禁止直接真跑

暂不运行 `python run.py --go ...`，原因是：

1. 真实闭环尚未接入逐轮相机 freshness/skew/freeze fail-stop；断流后可能继续使用
   缓存旧帧。
2. contract 声明 30 Hz，但 2026-11-23 实跑只有约 1.56 waypoint/s，动作块开环
   时间约 5 秒。
3. 2026-11-23 内核日志记录到 Orbbec 进程在 USB xHCI 路径触发 hard LOCKUP，
   系统层稳定性仍需整改和长时间复测。

`run.py` 不带 `--go` 会自动使用 dummy 图，并不能验证真实相机。
`dry_run.py --live` 依赖 `/joint_states`，与真实 SDK 状态路径不同，也不能替代真实
闭环验证。

## 主要文件

```text
config.py                    本站 IP、ROS、隧道端口
joint26/contract.json        当前 16D 协议
joint26/site.json            唯一相机 topic 和时效阈值
scripts/start_cameras.sh     专用三路 Orbbec 前台进程
tools/camera_preflight.py    只读相机预检，不连接机器人
dry_run.py                   云端 dummy/fixture/live 推理工具，不运动
run.py                       SDK 实机闭环；整改完成前不要 --go
lib/cameras.py               实机相机订阅
lib/joint26_io.py            双臂/双手状态与执行
CAMERA_RUNBOOK.md            当前完整操作手册
```

旧的 `joint26/README.txt`、`assets/joint26_real_observation.npz` 和历史
`artifacts/step*` 含旧 26D 或 dummy 内容，不作为当前运行依据。
