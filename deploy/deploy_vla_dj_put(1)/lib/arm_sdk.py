"""Rokae 左臂：连接、MoveAbsJ、FK/IK、软限位（自包含，不依赖 rulebase）。"""

from __future__ import annotations

import math
import subprocess
import time
from pathlib import Path
from typing import Any

from rokae.xCoreSDK_python import (
    CartesianPosition,
    Cobot_7,
    CoordinateType,
    Event,
    MotionControlMode,
    MoveAbsJCommand,
    OperateMode,
    OperationState,
    PowerState,
    PyString,
    PyTypeVectorArrayDouble2,
    StopLevel,
)
from rokae.xCoreSDK_python.EventInfoKey import MoveExecution

from lib.constants import ARM_IP, ARM_SIDE, DEFAULT_MOVE_SPEED, SOFT_LIMIT_MARGIN_RAD

DEFAULT_MOVE_ZONE = 0.0
# 恢复碰撞检测默认：灵敏度偏低一点，柔顺停（下压结束后用）
DEFAULT_COLLISION_SENSITIVITY = [0.5] * 7
DEFAULT_COLLISION_BEHAVIOUR = StopLevel.suppleStop
DEFAULT_COLLISION_COMPLIANCE = 0.5


def check_ec(ec: dict, what: str) -> None:
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"{what} 失败: ec={ec}")


def _ec_code(ec: dict) -> int:
    return int(ec.get("ec", 0) or 0)


def _motion_blocked(ec: dict) -> bool:
    """-17 当前上下电不允许；-60611 正在生成诊断。"""
    return _ec_code(ec) in (-17, -60611)


def stop_onboard_stack_if_running() -> None:
    """只停占臂/控制权的 luban 进程。

    禁止调用 ``service.sh stop``：它会把 Orbbec / clawbot_cam_* 一并杀掉，
    导致随后 ``run.py`` 卡在 ``[cam] waiting``。相机由 ``scripts/start_cameras.sh`` 单独管。
    """
    patterns = (
        "launch_onboard_nodes",
        "run_real_services.sh",
        "robotskill_framework.service_main",
        "api_bridge.service_main",
        "move_group",
        "/lib/control/control",
        "/lib/controller_manager/ros2_control_node",
        "hand_gesture_primitives/gesture_node.launch.py",
    )
    print("[臂] 停 luban 控制栈（保留相机）…", flush=True)
    for pat in patterns:
        subprocess.run(["pkill", "-TERM", "-f", pat], check=False, capture_output=True)
    time.sleep(1.0)
    for pat in ("launch_onboard_nodes", "run_real_services.sh", "robotskill_framework.service_main"):
        subprocess.run(["pkill", "-KILL", "-f", pat], check=False, capture_output=True)


def release_rt_control_occupier() -> None:
    subprocess.run(
        ["systemctl", "--user", "stop", "real-executor.service"],
        check=False,
        capture_output=True,
    )
    subprocess.run(
        ["pkill", "-f", "real_executor_server.py"], check=False, capture_output=True
    )
    time.sleep(1.0)


def force_leave_rt(arm: Cobot_7, *, label: str = "arm") -> None:
    """把仍停在 rtControlling 的臂踢回 NrtCommandMode（luban/RT 残留时必需）。"""
    ec: dict = {}
    st = arm.operationState(ec)
    if st != OperationState.rtControlling:
        return
    print(f"[{label}] 仍在 rtControlling，尝试退出 RT…", flush=True)
    release_rt_control_occupier()
    for i in range(8):
        try:
            arm.stop(ec)
        except Exception:
            pass
        try:
            # 先切回非实时；断电/上电前也可能需要
            arm.setMotionControlMode(MotionControlMode.NrtCommandMode, ec)
        except Exception as exc:
            print(f"  [{label}] NrtCommandMode try{i}: {exc}", flush=True)
        time.sleep(0.4)
        st = arm.operationState(ec)
        if st != OperationState.rtControlling:
            print(f"[{label}] 已离开 RT → {st}", flush=True)
            return
    # 最后手段：示教器侧常见「下电再 Nrt」
    try:
        arm.setPowerState(False, ec)
        time.sleep(0.5)
        arm.setMotionControlMode(MotionControlMode.NrtCommandMode, ec)
        time.sleep(0.5)
    except Exception as exc:
        print(f"  [{label}] power-cycle leave RT: {exc}", flush=True)
    st = arm.operationState(ec)
    if st == OperationState.rtControlling:
        raise RuntimeError(
            f"{label} 仍在 rtControlling。先跑: bash scripts/prep_vla_station.sh"
        )


def connect(side: str = ARM_SIDE) -> Cobot_7:
    print(f"[左臂] 连接 {ARM_IP} …")
    arm = Cobot_7(ARM_IP)
    ec: dict = {}
    if arm.powerState(ec) == PowerState.estop:
        raise RuntimeError("左臂急停，请先恢复")
    print("[左臂] 已连接")
    return arm


def disconnect(arm: Cobot_7) -> None:
    ec: dict = {}
    try:
        arm.stop(ec)
    except Exception:
        pass
    try:
        arm.setPowerState(False, ec)
        arm.setOperateMode(OperateMode.manual, ec)
        arm.disconnectFromRobot(ec)
    except Exception as exc:
        print(f"  断开警告: {exc}")
    print("[左臂] 已断开")


def get_joints(arm: Cobot_7) -> list[float]:
    ec: dict = {}
    j = list(arm.jointPos(ec))
    check_ec(ec, "jointPos")
    return j


def get_flange_pose6(arm: Cobot_7) -> list[float]:
    ec: dict = {}
    pose = list(arm.posture(CoordinateType.flangeInBase, ec))
    check_ec(ec, "posture")
    return pose


def _arm_power_name(ps: Any) -> str:
    try:
        return str(ps.name)
    except Exception:
        return str(ps)


def recover_arm_for_motion(
    arm: Cobot_7,
    *,
    speed: float = DEFAULT_MOVE_SPEED,
    force: bool = False,
) -> bool:
    """非真急停时恢复可控：清伺服报警 → recoverState → 自动模式上电。

    J7 拧压钉子时常触发控制器「轴角/跟随超差」类告警，臂会进 gstop/掉电；
    随后 moveStart 报 ec=-17（当前上下电状态不允许）。此时臂仍可控，应恢复后继续。
    真急停 (estop) 不自动硬闯，返回 False。
    """
    ec: dict = {}
    ps = arm.powerState(ec)
    st = arm.operationState(ec)
    if ps == PowerState.estop and not force:
        print("[左臂] 真急停，跳过自动恢复（需示教器/按钮恢复）")
        return False
    if (
        not force
        and ps == PowerState.on
        and st in (OperationState.idle, OperationState.moving, OperationState.jog)
    ):
        return True

    print(
        f"[左臂] 尝试恢复可控 power={_arm_power_name(ps)} state={st}",
        flush=True,
    )
    try:
        arm.clearServoAlarm(ec)
    except Exception as exc:
        print(f"  clearServoAlarm: {exc}", flush=True)
    try:
        # item=1：急停/安全停类恢复
        arm.recoverState(1, ec)
    except Exception as exc:
        print(f"  recoverState: {exc}", flush=True)

    if st == OperationState.moving:
        try:
            arm.stop(ec)
            time.sleep(0.2)
        except Exception:
            pass

    try:
        arm.setOperateMode(OperateMode.automatic, ec)
        arm.setPowerState(True, ec)
        time.sleep(1.0 if ps == PowerState.on else 2.0)
        if arm.powerState(ec) != PowerState.on:
            print(f"  [警告] 恢复后仍未上电: {ec}", flush=True)
            return False
        arm.setMotionControlMode(MotionControlMode.NrtCommandMode, ec)
        arm.setDefaultConfOpt(False, ec)
        pct = _speed_to_joint_pct(speed)
        arm.setDefaultSpeed(_joint_pct_to_mm_s(pct), ec)
        print("[左臂] 已恢复可控（可继续下压/抬高）", flush=True)
        return True
    except Exception as exc:
        print(f"  [警告] 恢复失败: {exc}", flush=True)
        return False


def prepare_motion(arm: Cobot_7, speed: float = DEFAULT_MOVE_SPEED) -> None:
    ec: dict = {}
    st = arm.operationState(ec)
    if st == OperationState.rtControlling:
        force_leave_rt(arm)
        st = arm.operationState(ec)
    if st == OperationState.drag:
        raise RuntimeError("当前拖动模式，请先退出拖动")
    if st == OperationState.moving:
        arm.stop(ec)
        time.sleep(0.5)

    arm.setOperateMode(OperateMode.automatic, ec)
    check_ec(ec, "automatic")
    time.sleep(0.3)
    arm.setPowerState(True, ec)
    check_ec(ec, "power on")
    time.sleep(2.0)
    if arm.powerState(ec) != PowerState.on:
        raise RuntimeError(f"上电失败: {ec}")
    arm.setMotionControlMode(MotionControlMode.NrtCommandMode, ec)
    check_ec(ec, "NrtCommand")
    st = arm.operationState(ec)
    if st == OperationState.rtControlling:
        raise RuntimeError("上电后仍 rtControlling。先: bash scripts/prep_vla_station.sh")
    arm.setDefaultConfOpt(False, ec)
    pct = _speed_to_joint_pct(speed)
    mm_s = _joint_pct_to_mm_s(pct)
    arm.setDefaultSpeed(mm_s, ec)
    print(
        f"[臂] 运动就绪 (MoveAbsJ jointSpeed={pct * 100:.0f}%, "
        f"defaultSpeed={mm_s:.0f} mm/s, Conf=off)"
    )


def _speed_to_joint_pct(speed: float) -> float:
    """调用方 speed：50 → 50% 关节速度；≤1 视为比例。"""
    s = float(speed)
    if s <= 0:
        return 0.1
    if s <= 1.0:
        return min(s, 1.0)
    return min(s / 100.0, 1.0)


def _joint_pct_to_mm_s(pct: float) -> float:
    """SDK setDefaultSpeed / MoveAbsJ.speed：末端 mm/s，分档对应关节速度 %。"""
    p = max(0.0, min(float(pct), 1.0)) * 100.0
    if p <= 10:
        return 80.0
    if p <= 15:
        return 100.0
    if p <= 30:
        return 150.0
    if p <= 50:
        return 400.0
    if p <= 80:
        return 800.0
    return 1000.0


def unwrap_joints_nearest(
    current: list[float],
    target: list[float],
    soft_limits: list[list[float]] | None = None,
    *,
    margin_rad: float = SOFT_LIMIT_MARGIN_RAD,
) -> list[float]:
    """把目标关节展开到相对当前最近的 ±360° 等价角，避免回程翻腕。"""
    out: list[float] = []
    n = min(len(current), len(target))
    for i in range(n):
        c = float(current[i])
        t = float(target[i])
        cands = [t + k * 2.0 * math.pi for k in range(-2, 3)]

        def _in_lim(x: float) -> bool:
            if not soft_limits or i >= len(soft_limits):
                return True
            lo, hi = soft_limits[i]
            if abs(lo) > 1e100 or abs(hi) > 1e100:
                return True
            return (lo + margin_rad) <= x <= (hi - margin_rad)

        valid = [x for x in cands if _in_lim(x)]
        if not valid:
            valid = cands
        out.append(min(valid, key=lambda x: abs(x - c)))
    if len(target) > n:
        out.extend(float(v) for v in target[n:])
    return out


def _make_abs_j_cmd(joints: list[float], speed: float):
    """MoveAbsJ：走构造函数 speed(mm/s)；jointSpeed=-1 不用百分比字段（与示教脚本一致）。"""
    pct = _speed_to_joint_pct(speed)
    mm_s = _joint_pct_to_mm_s(pct)
    cmd = MoveAbsJCommand(list(joints), mm_s, DEFAULT_MOVE_ZONE)
    cmd.jointSpeed = -1.0
    return cmd, mm_s, pct


def move_abs_j(
    arm: Cobot_7,
    joints: list[float],
    speed: float = DEFAULT_MOVE_SPEED,
    timeout: float = 20.0,
) -> None:
    ec: dict = {}
    if arm.operationState(ec) == OperationState.moving:
        arm.stop(ec)
        time.sleep(0.5)
    arm.moveReset(ec)
    cmd_id = PyString()
    cmd, mm_s, pct = _make_abs_j_cmd(joints, speed)
    print(f"  MoveAbsJ {mm_s:.0f} mm/s (~{pct * 100:.0f}%)", flush=True)
    t_block0 = time.time()
    while True:
        recover_arm_for_motion(arm, speed=speed)
        ec = {}
        arm.moveReset(ec)
        arm.moveAppend(cmd, cmd_id, ec)
        if _motion_blocked(ec):
            waited = time.time() - t_block0
            print(
                f"  [左臂] 等待可运动（诊断/上下电）ec={ec} 已等 {waited:.0f}s",
                flush=True,
            )
            time.sleep(1.0)
            continue
        check_ec(ec, "moveAppend")
        arm.moveStart(ec)
        if _motion_blocked(ec):
            waited = time.time() - t_block0
            print(
                f"  [左臂] 等待可运动（诊断/上下电）ec={ec} 已等 {waited:.0f}s",
                flush=True,
            )
            time.sleep(1.0)
            continue
        check_ec(ec, "moveStart")
        break
    if not wait_motion_done(arm, timeout=timeout, cmd_id=cmd_id.content()):
        raise TimeoutError(f"MoveAbsJ 超时 ({timeout}s)")


def move_abs_j_no_estop(
    arm: Cobot_7,
    joints: list[float],
    speed: float = DEFAULT_MOVE_SPEED,
    timeout: float = 3.0,
    *,
    recover_on_fail: bool = True,
) -> bool:
    """下压用：不主动 stop/急停；失败或超时返回 False（不抛）。

    拧压时 J7 易触发跟随/轴角超差 → 运动失败并可能 gstop；
    默认失败后自动 recover_arm_for_motion，便于循环里跳过本步继续下一步。
    """
    ec: dict = {}

    def _fail(reason: str) -> bool:
        print(f"  [下压步进] 跳过本步: {reason}", flush=True)
        if recover_on_fail:
            recover_arm_for_motion(arm, speed=speed)
        return False

    try:
        # 下压前若已掉电/gstop，先恢复（否则 moveStart 直接 -17）
        ps = arm.powerState(ec)
        if ps != PowerState.on:
            if not recover_arm_for_motion(arm, speed=speed):
                return _fail(f"臂不可控 power={_arm_power_name(ps)}")

        # 不调用 arm.stop；仅在空闲时 append
        st = arm.operationState(ec)
        if st == OperationState.moving:
            tw = time.time()
            while time.time() - tw < 1.5:
                if arm.operationState(ec) != OperationState.moving:
                    break
                time.sleep(0.05)
        arm.moveReset(ec)
        cmd_id = PyString()
        cmd, _mm_s, _pct = _make_abs_j_cmd(joints, speed)
        arm.moveAppend(cmd, cmd_id, ec)
        if ec.get("ec", 0) not in (0, None):
            # -17：上下电状态不允许 → 恢复后重试一次
            if int(ec.get("ec", 0) or 0) == -17 and recover_on_fail:
                if recover_arm_for_motion(arm, speed=speed):
                    ec = {}
                    arm.moveReset(ec)
                    arm.moveAppend(cmd, cmd_id, ec)
            if ec.get("ec", 0) not in (0, None):
                return _fail(f"moveAppend {ec}")
        arm.moveStart(ec)
        if ec.get("ec", 0) not in (0, None):
            if int(ec.get("ec", 0) or 0) == -17 and recover_on_fail:
                if recover_arm_for_motion(arm, speed=speed):
                    ec = {}
                    arm.moveStart(ec)
            if ec.get("ec", 0) not in (0, None):
                return _fail(f"moveStart {ec}")
        try:
            ok = bool(wait_motion_done(arm, timeout=timeout, cmd_id=cmd_id.content()))
            if ok:
                return True
            # 超时：常见于轴角/跟随超差拧不动
            return _fail("到位超时（可能轴角/跟随超差，非急停）")
        except RuntimeError as exc:
            return _fail(str(exc))
    except Exception as exc:
        return _fail(f"{type(exc).__name__}: {exc}")


def disable_collision_detection(arm: Cobot_7) -> None:
    """临时关闭碰撞检测（放置接近 + 下压）。"""
    ec: dict = {}
    arm.disableCollisionDetection(ec)
    check_ec(ec, "disableCollisionDetection")
    print("[左臂] 碰撞检测已关")


def enable_collision_detection(
    arm: Cobot_7,
    *,
    sensitivity: list[float] | None = None,
    behaviour: StopLevel | None = None,
    fallback_compliance: float = DEFAULT_COLLISION_COMPLIANCE,
) -> None:
    """恢复碰撞检测。"""
    ec: dict = {}
    sens = list(sensitivity or DEFAULT_COLLISION_SENSITIVITY)
    if len(sens) != 7:
        raise ValueError("sensitivity 必须长度 7")
    beh = behaviour if behaviour is not None else DEFAULT_COLLISION_BEHAVIOUR
    arm.enableCollisionDetection(sens, beh, fallback_compliance, ec)
    check_ec(ec, "enableCollisionDetection")
    print(f"[左臂] 碰撞检测已恢复 sens={sens[0]} behaviour={beh}")


def _event_error_code(info: Any) -> int | None:
    if not info:
        return None
    raw = info.get(MoveExecution.Error, info.get("error"))
    if raw is None:
        return None
    if isinstance(raw, dict):
        code = raw.get("ec", raw.get("value", 0))
        return int(code) if code is not None else None
    if isinstance(raw, (int, float)):
        return int(raw)
    if hasattr(raw, "value") and callable(raw.value):
        try:
            return int(raw.value())
        except (TypeError, ValueError):
            pass
    try:
        return int(raw)
    except (TypeError, ValueError):
        return -1 if raw else 0


def wait_motion_done(
    arm: Cobot_7,
    timeout: float = 20.0,
    cmd_id: str | None = None,
    start_timeout: float = 8.0,
) -> bool:
    deadline = time.time() + timeout
    t0 = time.time()
    ec: dict = {}
    saw_moving = False
    while time.time() < deadline:
        info = arm.queryEventInfo(Event.moveExecution, ec)
        if not isinstance(info, dict):
            info = {}
        err = _event_error_code(info)
        cid = info.get(MoveExecution.ID, info.get("cmdID"))
        same = cmd_id is None or cid == cmd_id
        if err not in (0, None) and (same or cid):
            raise RuntimeError(f"运动失败: ec={err} cmd={cid}")
        reach = info.get(MoveExecution.ReachTarget, info.get("reachTarget"))
        if cmd_id is not None and cid == cmd_id and reach:
            return True
        st = arm.operationState(ec)
        if st == OperationState.moving:
            saw_moving = True
        elif saw_moving and cmd_id is None:
            return True
        if cmd_id and not saw_moving and time.time() - t0 > start_timeout and cid != cmd_id:
            raise RuntimeError(f"运动 {cmd_id} 未启动（state={st}）")
        time.sleep(0.1)
    return False


def sdk_xyz_to_model_cp(xyz: list[float], fk_rpy: list[float]) -> CartesianPosition:
    cp = CartesianPosition()
    cp.trans = [xyz[0], xyz[2], -xyz[1]]
    cp.rpy = list(fk_rpy)
    return cp


def calc_fk(arm: Cobot_7, joints: list[float]):
    ec: dict = {}
    fk = arm.model().calcFk(list(joints)[:7], ec)
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"calcFk 失败: {ec}")
    return fk


def calc_fk_sdk_xyz(arm: Cobot_7, joints: list[float]) -> list[float]:
    """model FK → SDK 臂系法兰 xyz [x前, y高↓, z横]。"""
    fk = calc_fk(arm, joints)
    # model.trans 与 calcIk 一致： [x, z, -y] ↔ sdk [x,y,z]
    t = list(fk.trans)
    return [float(t[0]), float(-t[2]), float(t[1])]


def model_fk_rpy(arm: Cobot_7, joints: list[float]) -> list[float]:
    return list(calc_fk(arm, joints).rpy)


def _within_soft(q: list[float], lim: list[list[float]] | None) -> bool:
    if not lim:
        return True
    return all(lim[i][0] - 1e-5 <= q[i] <= lim[i][1] + 1e-5 for i in range(7))


def calc_ik_joints(
    arm: Cobot_7,
    sdk_xyz: list[float],
    fk_rpy: list[float],
    ref_joints: list[float] | None = None,
    *,
    elbow_step_deg: float = 2.0,
    close_max_deg: float = 25.0,
) -> list[float]:
    """逆解：优先当前 elbow → 小范围扫 → ±90° → 全周。

    裸 calcIk 常跳到另一构型（关节突变），易触发 -50101。
    ref_joints 默认取当前实关节。
    """
    ref = list(ref_joints)[:7] if ref_joints is not None else list(get_joints(arm))[:7]
    model = arm.model()
    lim: list[list[float]] | None = None
    try:
        _, lim = get_soft_limits(arm)
    except Exception:
        pass

    seed_elb = 0.0
    try:
        seed_elb = float(calc_fk(arm, ref).elbow)
    except Exception:
        pass

    best_q: list[float] | None = None
    best_sc: tuple[int, float] | None = None
    close_max = math.radians(max(float(close_max_deg), 1.0))

    def consider(elb: float) -> list[float] | None:
        nonlocal best_q, best_sc
        cp = sdk_xyz_to_model_cp(sdk_xyz, fk_rpy)
        cp.hasElbow = True
        cp.elbow = float(elb)
        ec: dict = {}
        try:
            q = list(model.calcIk(cp, ec))
        except Exception:
            return None
        if ec.get("ec", 0) not in (0, None):
            return None
        sc = (0 if _within_soft(q, lim) else 1, sum(abs(q[i] - ref[i]) for i in range(7)))
        if best_sc is None or sc < best_sc:
            best_sc = sc
            best_q = q
        return q

    def _scan(half_rad: float, step_rad: float) -> None:
        elb = seed_elb - half_rad
        while elb <= seed_elb + half_rad + 1e-12:
            consider(elb)
            elb += step_rad

    def _soft_and_close(q: list[float] | None) -> bool:
        if q is None or not _within_soft(q, lim):
            return False
        return all(abs(q[i] - ref[i]) <= close_max for i in range(7))

    def _done() -> bool:
        return best_sc is not None and best_sc[0] == 0

    # 1) 当前 elbow 一次
    q_seed = consider(seed_elb)
    if _soft_and_close(q_seed):
        return list(q_seed)

    # 2) 小范围 ±20° / 5°
    _scan(math.radians(20.0), math.radians(5.0))
    if _done() and best_q is not None and _soft_and_close(best_q):
        return list(best_q)

    # 3) ±90°（原 near）
    step = math.radians(max(float(elbow_step_deg), 0.5))
    _scan(math.radians(90.0), step)
    if _done():
        return list(best_q)  # type: ignore[arg-type]

    # 4) 全周
    elb = -math.pi
    while elb <= math.pi + 1e-12:
        consider(elb)
        elb += step

    if best_q is not None:
        return list(best_q)

    ec: dict = {}
    joints = model.calcIk(sdk_xyz_to_model_cp(sdk_xyz, fk_rpy), ec)
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"calcIk 不可达 xyz={[round(v, 4) for v in sdk_xyz]}: {ec}")
    return list(joints)


def get_soft_limits(arm: Cobot_7) -> tuple[bool, list[list[float]]]:
    limits = PyTypeVectorArrayDouble2()
    ec: dict = {}
    enabled = bool(arm.getSoftLimit(limits, ec))
    if ec.get("ec", 0) not in (0, None):
        raise RuntimeError(f"getSoftLimit 失败: {ec}")
    pairs = limits.get() if hasattr(limits, "get") else limits.content()
    return enabled, [[float(a), float(b)] for a, b in pairs]


def joints_within_soft_limits(
    joints: list[float],
    soft_limits: list[list[float]],
    *,
    margin_rad: float = SOFT_LIMIT_MARGIN_RAD,
) -> tuple[bool, list[str]]:
    fails: list[str] = []
    n = min(len(joints), len(soft_limits))
    for i in range(n):
        lo, hi = soft_limits[i]
        if abs(lo) > 1e100 or abs(hi) > 1e100:
            continue
        j = float(joints[i])
        if j < lo + margin_rad or j > hi - margin_rad:
            fails.append(
                f"j{i+1}={math.degrees(j):.1f}° "
                f"限[{math.degrees(lo):.1f},{math.degrees(hi):.1f}]°"
            )
    return (not fails), fails


def assert_xyz_reached(
    arm: Cobot_7, want_xyz: list[float], label: str, tol_m: float = 0.02
) -> list[float]:
    got = get_flange_pose6(arm)
    err = math.sqrt(sum((got[i] - want_xyz[i]) ** 2 for i in range(3)))
    if err > tol_m:
        raise RuntimeError(
            f"{label} 未到位: {err * 1000:.1f}mm "
            f"got={[round(v, 4) for v in got[:3]]} want={[round(v, 4) for v in want_xyz]}"
        )
    return got
