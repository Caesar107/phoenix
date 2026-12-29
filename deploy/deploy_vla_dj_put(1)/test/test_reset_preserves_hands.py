"""Exercise reset --go paths with fake arms; any hand SDK access fails."""

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ForbiddenHandModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        raise AssertionError(f"reset accessed hand API: {self.__name__}.{name}")


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResetPreservesHands(unittest.TestCase):
    def exercise_reset(self, tool_name, cli_args, expected_sides):
        tool = load_tool(tool_name)
        if tool_name == "goto_teleop_home":
            # The reset behavior is independent of the host's teleop YAML.
            # Use an existing path for its file check and fake only the loader.
            cli_args = [*cli_args, "--teleop-params", __file__]
            home_loader = patch.object(
                tool, "load_home_positions", return_value=([0.1] * 7, [-0.1] * 7)
            )
        else:
            home_loader = contextlib.nullcontext()
        sdk = types.ModuleType("lib.arm_sdk")
        sdk.stop_onboard_stack_if_running = MagicMock()
        sdk.release_rt_control_occupier = MagicMock()
        sdk.prepare_motion = MagicMock()
        sdk.force_leave_rt = MagicMock()
        sdk.get_joints = MagicMock(return_value=[0.0] * 7)
        sdk.get_soft_limits = MagicMock(return_value=(False, []))
        sdk.unwrap_joints_nearest = MagicMock(side_effect=lambda cur, target, *rest: target)
        sdk.move_abs_j = MagicMock()
        sdk.disconnect = MagicMock()

        arms = {side: MagicMock(name=f"fake_{side}_arm") for side in ("left", "right")}
        for arm in arms.values():
            arm.powerState.return_value = "on"
        rokae_sdk = types.ModuleType("rokae.xCoreSDK_python")
        rokae_sdk.Cobot_7 = MagicMock(
            side_effect=lambda ip: arms["left" if ip == tool.LEFT_IP else "right"]
        )
        rokae_sdk.PowerState = types.SimpleNamespace(estop="estop")

        io_module = ForbiddenHandModule("lib.joint26_io")
        io_module.DualArms = MagicMock(
            side_effect=lambda sides: types.SimpleNamespace(arms={side: arms[side] for side in sides})
        )
        fake_estop = MagicMock()
        fake_estop.tripped = False

        fake_modules = {
            "lib.arm_sdk": sdk,
            "lib.joint26_io": io_module,
            "lib.robot_state": ForbiddenHandModule("lib.robot_state"),
            "linkerbot": ForbiddenHandModule("linkerbot"),
            "rokae.xCoreSDK_python": rokae_sdk,
        }
        import lib

        with (
            home_loader,
            patch.dict(sys.modules, fake_modules),
            patch.object(lib, "arm_sdk", sdk, create=True),
            patch.object(tool, "ESTOP", fake_estop),
            patch.object(sys, "argv", [tool_name, "--go", "--yes", *cli_args]),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            result = tool.main()

        self.assertEqual(result, 0)
        self.assertEqual(sdk.move_abs_j.call_count, len(expected_sides))
        for call, side in zip(sdk.move_abs_j.call_args_list, expected_sides):
            self.assertIs(call.args[0], arms[side])
            self.assertEqual(len(call.args[1]), 7)
        self.assertEqual(sdk.disconnect.call_count, len(expected_sides))
        for call in fake_estop.attach_hand.call_args_list:
            self.assertIsNone(call.args[0], "reset must never attach a hand")

    def test_init_left_only(self):
        self.exercise_reset("goto_init", [], ("left",))

    def test_init_both_arms(self):
        self.exercise_reset("goto_init", ["--right"], ("left", "right"))

    def test_teleop_both_arms(self):
        self.exercise_reset("goto_teleop_home", [], ("left", "right"))

    def test_teleop_left_only(self):
        self.exercise_reset("goto_teleop_home", ["--left-only"], ("left",))


if __name__ == "__main__":
    unittest.main()
