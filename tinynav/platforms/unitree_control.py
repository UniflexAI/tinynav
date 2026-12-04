from __future__ import annotations

import argparse
import json
import math
import os
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.geometry_msgs.msg.dds_ import Twist_
from unitree_sdk2py.idl.std_msgs.msg.dds_ import String_
from unitree_sdk2py.rpc.client import Client
from std_msgs.msg import Float32, String
from enum import Enum
import time

# go2/b2 are quadrupeds sharing the same SportClient gait API (Move/StandUp/
# StandDown/BalanceStand/ClassicWalk). go2w/b2w are the wheeled variants of the
# same chassis and share the go2/b2 SportClient. G1 and R1 use humanoid
# lowstate messages and model-specific locomotion commands.
_QUADRUPED_ROBOT_MODELS = ('go2', 'go2w', 'b2', 'b2w')
_SUPPORTED_ROBOT_MODELS = _QUADRUPED_ROBOT_MODELS + ('g1', 'r1')
_R1_MODE_TARGETS = {'zero_torque': 0, 'stance': 4, 'start': 811}
ROBOT_TYPE = os.environ["ROBOT_TYPE"].strip().lower()
if ROBOT_TYPE not in _SUPPORTED_ROBOT_MODELS:
    raise ValueError(f"Unsupported ROBOT_TYPE: {ROBOT_TYPE!r}, expected one of {_SUPPORTED_ROBOT_MODELS}")


class _R1LocoClient(Client):
    # The pinned SDK wheel omits its R1 namespace. Use the packaged RPC client
    # with the protocol defined in the SDK's r1/loco/r1_loco_api.py.
    _GET_FSM = 7001
    _SET_FSM = 7101
    _SET_VELOCITY = 7105
    _LIE_TO_STAND = 701
    _STAND_TO_LIE = 702

    def __init__(self):
        super().__init__("sport", False)

    def Init(self):
        self._SetApiVerson("1.0.0.0")
        self._RegistApi(self._GET_FSM, 0)
        self._RegistApi(self._SET_FSM, 0)
        self._RegistApi(self._SET_VELOCITY, 0)

    def Move(self, vx, vy, vyaw):
        payload = json.dumps({"velocity": [vx, vy, vyaw], "duration": 1.0})
        code, _ = self._Call(self._SET_VELOCITY, payload)
        return code

    def StopMove(self):
        return self.Move(0.0, 0.0, 0.0)

    def GetFsmId(self):
        code, payload = self._Call(self._GET_FSM, "{}")
        if code != 0:
            return None
        try:
            state = json.loads(payload)
        except (TypeError, ValueError):
            return None
        value = state.get("data") if isinstance(state, dict) else None
        return value if type(value) is int else None

    def SetFsmId(self, state):
        code, _ = self._Call(self._SET_FSM, json.dumps({"data": state}))
        return code

    def Lie2StandUp(self):
        return self.SetFsmId(self._LIE_TO_STAND)

    def StandUp2Lie(self):
        return self.SetFsmId(self._STAND_TO_LIE)


def _build_sport_client(robot_model: str):
    if robot_model in ('go2', 'go2w'):
        from unitree_sdk2py.go2.sport.sport_client import SportClient
        return SportClient()
    if robot_model in ('b2', 'b2w'):
        from unitree_sdk2py.b2.sport.sport_client import SportClient
        return SportClient()
    if robot_model == 'g1':
        from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
        return LocoClient()
    if robot_model == 'r1':
        return _R1LocoClient()
    raise ValueError(f"Unsupported robot model: {robot_model}")


def _lowstate_type_and_topic(robot_model: str):
    if robot_model in _QUADRUPED_ROBOT_MODELS:
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_
        return LowState_, "rt/lowstate"
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
    return LowState_, "rt/lowstate"


class RobotStatus(Enum):
    STANDUP = "standup"
    SITTING = "sitting"


class Ros2UnitreeManagerNode(Node):
    def __init__(self, networkInterface: str | None = None, robot_model: str = ROBOT_TYPE):
        super().__init__('ros2_unitree_manager')
        if robot_model not in _SUPPORTED_ROBOT_MODELS:
            raise ValueError(f"Unsupported robot model: {robot_model!r}, expected one of {_SUPPORTED_ROBOT_MODELS}")
        self.robot_model = robot_model
        self.is_quadruped = robot_model in _QUADRUPED_ROBOT_MODELS

        if networkInterface is None:
            networkInterface = "eth10" if robot_model == "r1" else "enP8p1s0"
        self.channel = ChannelFactoryInitialize(0, networkInterface)
        self.sport_client = _build_sport_client(robot_model)
        self.sport_client.SetTimeout(2.0 if robot_model == "r1" else 10.0)
        self.sport_client.Init()
        if self.is_quadruped:
            self.sport_client.ClassicWalk(True)
        self._robot_status = RobotStatus.SITTING
        self.battery = None
        self.last_twist_time = None
        self.logger = self.get_logger()

        if robot_model == "r1":
            self._r1_fsm_id = None
            self._r1_fsm_at = 0.0
            self._r1_target = None
            self._r1_deadline = 0.0
            self._r1_error = None
            self._r1_status_pub = self.create_publisher(String, '/robot_control_state', 1)
            # App commands use its ROS domain. Device RPCs use Unitree's DDS domain.
            self.twist_subscriber = self.create_subscription(Twist, '/cmd_vel', self.TwistMessageHandler, 1)
            self.action_subscriber = self.create_subscription(String, '/service/command', self.ActionMessageHandler, 10)
        else:
            self.twist_subscriber = ChannelSubscriber("rt/cmd_vel", Twist_)
            self.twist_subscriber.Init(self.TwistMessageHandler, 10)
            self.action_subscriber = ChannelSubscriber("rt/service/command", String_)
            self.action_subscriber.Init(self.ActionMessageHandler, 10)

        lowstate_type, lowstate_topic = _lowstate_type_and_topic(robot_model)
        lowstate_subscriber = ChannelSubscriber(lowstate_topic, lowstate_type)
        lowstate_subscriber.Init(self.LowStateMessageHandler, 10)

        # Latched and sent only on change: lowstate arrives at ~500Hz, and every
        # message costs the backend's Python executor whatever the callback does.
        self.publisher_battery = self.create_publisher(
            Float32, '/battery',
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.publisher_robot_status = self.create_publisher(String, '/robot_status', 10)

        self._status_timer = self.create_timer(1.0, self._publish_robot_status)

    # twist message handler
    def TwistMessageHandler(self, msg: Twist_):
        if self.robot_model == "r1":
            velocity = (msg.linear.x, msg.linear.y, msg.angular.z)
            if not all(math.isfinite(value) for value in velocity):
                return
            if self._r1_fsm_id != _R1_MODE_TARGETS['start'] or self._r1_target is not None:
                return
            if not any(velocity):
                self.sport_client.StopMove()
            elif time.monotonic() - self._r1_fsm_at < 2.0:
                self.sport_client.Move(*velocity)
            return
        current_time = time.time()
        if self.last_twist_time is not None:
            time_interval = current_time - self.last_twist_time
            self.logger.debug(f"cmd_vel callback time interval: {time_interval*1000:.2f} ms")
        self.last_twist_time = current_time

        if  (msg.linear.x != 0 or msg.linear.y != 0 or msg.angular.z != 0):
            self.logger.debug(f"Moving with velocity: {msg.linear.x}, {msg.linear.y}, {msg.angular.z}")
            self.sport_client.Move(msg.linear.x, msg.linear.y, msg.angular.z)
        else:
            self.sport_client.StopMove()
        time.sleep(0.02)

    def ActionMessageHandler(self, msg: String_):
        self.logger.info(f"ActionMessageHandler received: {msg.data!r}")
        parts = msg.data.split()
        if len(parts) == 2 and parts[0] == "play":
            action_key = parts[1]
            if self.robot_model == 'r1' and action_key in _R1_MODE_TARGETS:
                self._request_r1_mode(action_key)
                return
            if self.robot_model == 'r1' and self._r1_target is not None:
                return
            if action_key == "sit":
                if self.is_quadruped:
                    code = self.sport_client.StandDown()
                    self.logger.info(f"Sitting: StandDown code={code}")
                elif self.robot_model == 'r1':
                    code = self.sport_client.StandUp2Lie()
                    if code != 0:
                        self.logger.warning(f"R1 StandUp2Lie failed: code={code}")
                        return
                    self._r1_fsm_id = None
                else:
                    code = self.sport_client.StandUp2Squat()
                    self.logger.info(f"Sitting: StandUp2Squat code={code}")
                self._robot_status = RobotStatus.SITTING
            elif action_key == "stand":
                if self.is_quadruped:
                    code1 = self.sport_client.StandUp()
                    code2 = self.sport_client.BalanceStand()
                    self.logger.info(f"Standing: StandUp code={code1}, BalanceStand code={code2}")
                elif self.robot_model == 'r1':
                    code = self.sport_client.Lie2StandUp()
                    if code != 0:
                        self.logger.warning(f"R1 Lie2StandUp failed: code={code}")
                        return
                    self._r1_fsm_id = None
                else:
                    code1 = self.sport_client.Damp()
                    time.sleep(0.5)
                    code2 = self.sport_client.Squat2StandUp()
                    self.logger.info(f"Standing: Damp code={code1}, Squat2StandUp code={code2}")
                self._robot_status = RobotStatus.STANDUP

    def _request_r1_mode(self, action):
        if self._r1_target is not None:
            return
        current = self.sport_client.GetFsmId()
        self._r1_fsm_id = current
        self._r1_fsm_at = time.monotonic()
        target = _R1_MODE_TARGETS[action]
        self._r1_error = None
        if current is None:
            self._r1_error = "R1 mode readback is unavailable"
        elif action == "start" and current not in (_R1_MODE_TARGETS['stance'], target):
            self._r1_error = "Start requires Stance"
        elif current != target:
            if current == _R1_MODE_TARGETS['start']:
                self.sport_client.StopMove()
            code = self.sport_client.SetFsmId(target)
            if code == 0:
                self._r1_target = target
                self._r1_deadline = time.monotonic() + 8.0
            else:
                self._r1_error = f"R1 rejected {action} (SDK code {code})"
        self._publish_r1_control_state()

    def _publish_r1_control_state(self):
        self._r1_status_pub.publish(String(data=json.dumps({
            "fsmId": self._r1_fsm_id,
            "transitioning": self._r1_target is not None,
            "error": self._r1_error,
        })))

    def _publish_robot_status(self):
        if self.robot_model == "r1":
            self._r1_fsm_id = self.sport_client.GetFsmId()
            self._r1_fsm_at = time.monotonic()
            if self._r1_target is not None:
                if self._r1_fsm_id == self._r1_target:
                    self._r1_target = None
                elif self._r1_fsm_at >= self._r1_deadline:
                    self._r1_error = f"R1 did not confirm FSM {self._r1_target}"
                    self._r1_target = None
            self._publish_r1_control_state()
        msg = String()
        msg.data = self._robot_status.value
        self.publisher_robot_status.publish(msg)

    def LowStateMessageHandler(self, msg):
        if not self.is_quadruped:
            # Humanoid lowstate has no battery field.
            return
        try:
            soc = float(msg.bms_state.soc)
            if soc == self.battery:
                return
            # Recorded only once sent: lowstate starts before the publisher exists,
            # and a value marked sent but never published would stay unsent.
            self.publisher_battery.publish(Float32(data=soc))
            self.battery = soc
        except Exception as e:
            self.logger.error(f"Error in LowStateMessageHandler: {e}")
            import traceback
            traceback.print_exc()


def main(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--network-interface",
                        help="Robot network interface (default: eth10 for R1, enP8p1s0 otherwise)")
    parsed_args, ros_args = parser.parse_known_args(args=args)

    rclpy.init(args=ros_args)
    node = Ros2UnitreeManagerNode(parsed_args.network_interface)
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
