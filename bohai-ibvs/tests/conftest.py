"""Offline value objects for mocked calls only. No vendor code or ABI layout."""
from ctypes import Structure, c_int
from types import ModuleType, SimpleNamespace
import pytest
import sys


class Result(c_int):
    sucess, move_error, para_error = 0, 101, 102


class Modes(c_int):
    Enable, ProgramStop, ProgramRun_MotionStop, ProtectiveStop = range(4)


class Coordinate(c_int):
    baseCoordinate, jointCoordinate = range(2)


class State(Structure):
    _fields_ = [("robotMode", Modes)]


class Tool(Structure):
    _fields_ = []


class Point:
    @property
    def coordinateType(self):
        return self._coordinate

    @coordinateType.setter
    def coordinateType(self, code):
        self._coordinate = Coordinate(code)


# Only pytest installs this stand-in. Production imports require the actual SDK.
sdk_types = ModuleType("basestruct")
sdk_types.CRresult = Result
sdk_types.RobotModes = Modes
sdk_types.RobotStateData = State
sdk_types.TCPMsg = Tool
sdk_types.PointControlPara = Point
sdk_types.CoordinateType = Coordinate
sdk_types.PointTransType = SimpleNamespace(pointTransStop=0)
sdk_types.PoseTranType = SimpleNamespace(poseTranMoveToTargetPose=0)
sdk_types.MotiontriggerMode = SimpleNamespace(MovetriggerbyOnlyRpc=0)
sys.modules["basestruct"] = sdk_types


@pytest.fixture(autouse=True)
def mock_endpoints(monkeypatch):
    monkeypatch.setenv("IBVS_ROBOT_IP", "robot.invalid")
    monkeypatch.setenv("IBVS_ROBOT_PASSWORD", "mock-only")
    monkeypatch.setenv("IBVS_ESD_IP", "driver.invalid")
