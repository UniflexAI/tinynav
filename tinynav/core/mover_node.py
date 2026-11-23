"""mover_node: the detector's tracked instances as movers in the world, on /perception/movers.

Each depth frame with its pose and its detector mask (matched by stamp, as the planner matches
them) is one step: every tracked instance of a class mover_classes knows, whose track scores its
class's min_score, is lifted by its class (mover_lift), and the tracks are filtered by id
(mover_tracker.MoverFilter). A frame whose mask does not come -- the detector silent for
DETECTOR_SILENT_NS, or MASK_WAIT_NS of poses past it -- only advances the tracks. The movers are
published with the frame's stamp; readers forecast them (mover_tracker.forecast).

A separate process from the detector and the planner: its numpy holds the GIL, which in either would
slow the 2D rate or the planning loop.
"""
import os

# Must precede the numpy import: OpenBLAS threads gain nothing at these sizes and spin on a CPU
# shared with nav.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import signal
import threading
import time
import traceback

import numpy as np
import rclpy
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from tinynav.core.math_utils import msg2np
from tinynav.core.mover_classes import canonical, group_of, mover_class_names, parkable_class_names, spec
from tinynav.core.mover_lift import depth_view, lift
from tinynav.core.mover_tracker import MoverFilter, Obs
from tinynav.core.movers_msg import MOVERS_TOPIC, MoversFrame, encode
from tinynav.core.occupancy_layers import (DETECTOR_SILENT_NS, MASK_WAIT_NS, REWIND_NS, DetectionMasks,
                                           classify_visibility)

#: Poses kept for their depth frames, and depth frames kept waiting for theirs and a mask.
POSES_KEPT = 20
PENDING_KEPT = 2


def _unless_rewound(held: dict, stamp_ns: int) -> dict:
    """`held` ({stamp ns: msg}), or an empty dict when `stamp_ns` is REWIND_NS before its newest: a bag
    played --loop, whose end's messages would otherwise outlast every new one as the oldest."""
    return {} if held and stamp_ns < max(held) - REWIND_NS else held


class MoverNode(Node):
    def __init__(self):
        super().__init__('mover_node')
        self.bridge = CvBridge()
        self.K = None
        self.filter = MoverFilter()
        # Only instances_at is read here: frame() groups each instance itself (group_of, min_score).
        self._masks = DetectionMasks(mover_class_names(), parkable_class_names())
        self._said_mismatch = False
        # The callbacks only file their inputs; process_forever takes them, as the planner does.
        self._inputs = threading.Condition()
        self._pending, self._poses = {}, {}
        self.pub = self.create_publisher(String, MOVERS_TOPIC, 10)
        self.create_subscription(Image, '/object_detection/instance_mask', self._on_mask, 10)
        self.create_subscription(Detection2DArray, '/object_detection/detections', self._on_detections, 10)
        self.create_subscription(Image, '/slam/depth', self._on_depth, QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(Odometry, '/slam/odometry_visual', self._on_pose, QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE))
        self.create_subscription(CameraInfo, '/camera/camera/infra2/camera_info', self._on_info, 10)

    @staticmethod
    def _ns(stamp):
        return stamp.sec * 1_000_000_000 + stamp.nanosec

    def _on_info(self, msg):
        self.K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_mask(self, msg):
        mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
        with self._inputs:
            self._masks.add_mask(self._ns(msg.header.stamp), mask)
            self._inputs.notify()

    def _on_detections(self, msg):
        dets = [d for d in msg.detections if d.results and d.id.isdigit()]
        with self._inputs:
            self._masks.add_classes(self._ns(msg.header.stamp),
                                    {int(d.id): d.results[0].hypothesis.class_id for d in dets},
                                    {int(d.id): d.results[0].hypothesis.score for d in dets})
            self._inputs.notify()

    def _on_depth(self, msg):
        with self._inputs:
            self._pending = _unless_rewound(self._pending, self._ns(msg.header.stamp))
            self._pending[self._ns(msg.header.stamp)] = msg
            if len(self._pending) > PENDING_KEPT:
                del self._pending[min(self._pending)]
            self._inputs.notify()

    def _on_pose(self, msg):
        with self._inputs:
            self._poses = _unless_rewound(self._poses, self._ns(msg.header.stamp))
            self._poses[self._ns(msg.header.stamp)] = msg
            if len(self._poses) > POSES_KEPT:
                del self._poses[next(iter(self._poses))]
            self._inputs.notify()

    def _take_ready(self):
        """(depth msg, odom msg, instances or None) of the newest waiting depth frame that is ready,
        dropping it and every older one; or None. Ready as the planner's: its pose is here and its mask
        is, or the detector is silent, or the poses ran MASK_WAIT_NS past it. Under _inputs."""
        if not self._pending or not self._poses or self.K is None:
            return None
        newest_pose = max(self._poses)
        for stamp in sorted(self._pending, reverse=True):
            odom = self._poses.get(stamp)
            if odom is None or not (self._masks.has_mask(stamp)
                                    or self._masks.silent_since(stamp, DETECTOR_SILENT_NS)
                                    or newest_pose - stamp > MASK_WAIT_NS):
                continue
            depth = self._pending[stamp]
            for s in [s for s in self._pending if s <= stamp]:
                del self._pending[s]
            shape = (depth.height, depth.width)
            inst = self._masks.instances_at(stamp, shape)
            if self._masks.shape_mismatch and not self._said_mismatch:
                self._said_mismatch = True
                mask_shape, depth_shape = self._masks.shape_mismatch
                self.get_logger().warning(f'instance masks are {mask_shape}, depth {depth_shape}: no frame '
                                          'gets a mask, and no mover is lifted')
            return depth, odom, inst
        return None

    def process_forever(self):
        """The worker thread (a daemon): one frame per ready depth frame. A failure while rclpy runs
        ends the process, as the planner's does."""
        try:
            while True:
                with self._inputs:
                    got = self._take_ready()
                    while got is None:
                        self._inputs.wait()
                        got = self._take_ready()
                depth_msg, odom_msg, inst = got
                depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='32FC1')
                T, _ = msg2np(odom_msg)
                now = depth_msg.header.stamp.sec + depth_msg.header.stamp.nanosec * 1e-9
                self.pub.publish(String(data=encode(self.frame(depth, T, self.K, now, inst))))
        except BaseException:
            if rclpy.ok():
                traceback.print_exc()
                os._exit(1)

    def frame(self, depth, T, K, now, inst) -> MoversFrame:
        """One step: `inst` is DetectionMasks.instances_at's (mask, classes, scores) for this depth
        frame (z-depth, m), or None for a frame without a mask; `T` its camera-to-world (optical)."""
        t0 = time.perf_counter()
        meas = None
        if inst is not None:
            mask, classes, scores = inst
            view = depth_view(mask, depth)
            meas = {}
            for i, name in classes.items():
                score = scores.get(i, 1.0)
                if group_of(name, score) == 0:
                    continue
                got = lift(mask, i, depth, K, T, spec(name), view=view)
                if got is not None:
                    meas[i] = Obs(got, canonical(name), score)
        t1 = time.perf_counter()
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        # A track is judged seen past at its own centre's height, no higher than the camera's: over
        # something lower than the camera it sees the floor or a wall beyond, not past it.
        self.filter.step(now, meas, lambda p: classify_visibility(
            np.column_stack([p[:, :2], np.minimum(p[:, 2], T[2, 3])]), depth, T, fx, fy, cx, cy))
        t2 = time.perf_counter()
        return MoversFrame(stamp=now, pub_wall=time.time(), movers=self.filter.movers(),
                           timing={'lift_ms': (t1 - t0) * 1e3, 'filter_ms': (t2 - t1) * 1e3,
                                   'total_ms': (time.perf_counter() - t0) * 1e3})


def main(args=None):
    # As object_detection_node: KeyboardInterrupt on SIGINT, not rclpy's handler.
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    node = MoverNode()
    threading.Thread(target=node.process_forever, name='movers', daemon=True).start()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
