import os

# Must precede the numpy import (cv2 pulls it in). The mask decode's small matmul gains nothing from
# OpenBLAS threads, and on a CPU shared with nav they spin: 3.5 ms -> 0.7 ms per frame on Orin Nano.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import asyncio
import json
import logging
import platform
import signal
import sys
import time

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from tinynav.core.byte_track import ByteTracker, TrackOutput, rotation_homography
from tinynav.core.math_utils import msg2np
from tinynav.core.models_trt import YoloSegTRT
from tinynav.core.mover_classes import canonical

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

#: The open-vocabulary engine (mover_classes' vocabulary), its names in <stem>.names.json beside it.
DEFAULT_ENGINE = f"/tinynav/tinynav/models/yoloe26n_seg_movers_dynamic_{platform.machine()}.plan"

_COLORS = np.random.default_rng(0).integers(64, 256, (80, 3)).astype(np.uint8)


def put_label(img: np.ndarray, text: str, org: tuple[int, int], color, scale: float = 0.5) -> None:
    """Draw text on a filled background whose top-left corner is at org."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y), (x + tw + 4, y + th + base + 4), color, -1)
    cv2.putText(img, text, (x + 2, y + th + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


#: How far (ns) a pose's stamp may be from an image's and still be its pose for the tracker's turn.
#: A frame whose pose has not come yet gets no turn; the next one with a pose takes it (CameraTurn).
POSE_MATCH_NS = 60_000_000
#: Poses kept for that lookup.
POSES_KEPT = 30


def pose_near(poses, stamp_ns, tol_ns=POSE_MATCH_NS):
    """The value of `poses` ({stamp ns: pose}) whose stamp is nearest `stamp_ns`, within `tol_ns`; or None."""
    if not poses:
        return None
    s = min(poses, key=lambda k: abs(k - stamp_ns))
    return poses[s] if abs(s - stamp_ns) <= tol_ns else None


class CameraTurn:
    """The camera's turn between the frames the tracker is fed, from the poses heard so far.

    A frame with no pose within POSE_MATCH_NS gets no turn and keeps the last pose found, so the next
    frame that has one gets the whole turn since then: VIO poses can come for every other image. A
    stamp older than the newest held (a bag played --loop) starts over. One thread (the node's).
    """

    def __init__(self):
        self._poses: dict[int, np.ndarray] = {}
        self._R_prev = None
        self._t_prev = None

    def add_pose(self, stamp_ns: int, R: np.ndarray) -> None:
        """Hold the camera-to-world rotation `R` (optical frame) stamped `stamp_ns`."""
        if self._poses and stamp_ns < max(self._poses):
            self._poses = {}
        self._poses[stamp_ns] = R
        while len(self._poses) > POSES_KEPT:
            del self._poses[min(self._poses)]

    def turn(self, stamp_ns: int, K) -> np.ndarray | None:
        """rotation_homography from the last frame with a pose to this one, or None without a pose,
        an earlier one, or `K`."""
        if self._t_prev is not None and stamp_ns < self._t_prev:
            self._R_prev = None
        self._t_prev = stamp_ns
        R = pose_near(self._poses, stamp_ns)
        if R is None:
            return None
        H = None if self._R_prev is None or K is None else rotation_homography(K, self._R_prev, R)
        self._R_prev = R
        return H


def label_outputs(out: TrackOutput, masks: np.ndarray, class_names: list[str], shape=None):
    """(label, rows) of the tracks `out` with their masks (M, H, W), in `out`'s order: `label` uint8 (H, W),
    0 the background and each track's id over its mask, a higher score over a lower one where they
    overlap; `rows` (track id, class name, score, box (4,)), highest score first. `shape` (H, W) is
    the label's when there are no masks to take it from."""
    label = np.zeros(masks.shape[1:] if len(masks) else shape, dtype=np.uint8)
    order = np.argsort(out.scores, kind="stable")
    for i in order:
        label[masks[i]] = out.ids[i]
    rows = [(int(out.ids[i]), class_names[int(out.classes[i])], float(out.scores[i]), out.boxes[i])
            for i in order[::-1]]
    return label, rows


def draw_tracks(gray: np.ndarray, label: np.ndarray, rows) -> np.ndarray:
    """BGR copy of gray with each track's mask half-transparent and its box labelled #id class score."""
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    on = label > 0
    vis[on] = vis[on] // 2 + _COLORS[label[on] % len(_COLORS)] // 2
    for tid, name, score, (x1, y1, x2, y2) in rows:
        color = tuple(int(c) for c in _COLORS[tid % len(_COLORS)])
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        put_label(vis, f"#{tid} {name} {score:.2f}", (int(x1), max(int(y1) - 20, 0)), color)
    return vis


class ObjectDetectionNode(Node):
    """YOLO instance segmentation on the left camera image, its instances tracked (byte_track).

    Publishes, all stamped with the input image header:
      /object_detection/detections     vision_msgs/Detection2DArray; Detection2D.id is the track id (1..255),
                                       class_id the track's class (mover_classes.canonical), score its mean
      /object_detection/instance_mask  mono8, 0 = background, k = track k (higher score wins overlaps)
      /object_detection/visualization  bgr8 debug overlay, drawn only while someone subscribes
      /object_detection/timing         std_msgs/String JSON: stamp (s), pub_wall (s, time.time()), infer_ms,
                                       track_ms, decode_ms, total_ms, n_det, n_out

    Reads /slam/odometry_visual and the image's camera_info for the camera's turn between frames, which
    the tracker carries its tracks with; without them it tracks uncompensated.

    Every detection at or above the tracker's `new` score has a track id on the frame it is seen;
    those between `conf_low` and it carry one only while they keep a track alive. The tracks' 3D state
    is mover_node's, a separate process: run in this one, its numpy work holds the GIL and slows the
    2D rate.
    """

    def __init__(self, engine_path: str | None = None, conf_low: float = 0.1,
                 image_topic: str = "/camera/camera/infra1/image_rect_raw"):
        super().__init__("object_detection_node")
        self.model = YoloSegTRT(engine_path or DEFAULT_ENGINE, conf=conf_low)
        # Prompts that name one thing are one class to the tracker's vote and to every reader.
        self.class_names = sorted({canonical(n) for n in self.model.names})
        self._to_class = np.array([self.class_names.index(canonical(n)) for n in self.model.names])
        self.tracker = ByteTracker()
        # The camera's turn between frames, for the tracker (rotation_homography): its rotation from
        # the visual odometry (optical frame), its intrinsics from the image's camera_info.
        self._K, self._turns = None, CameraTurn()
        self.create_subscription(Odometry, "/slam/odometry_visual", self._on_pose, 10)
        self.create_subscription(CameraInfo, image_topic.rsplit("/", 1)[0] + "/camera_info", self._on_info, 10)
        self.bridge = CvBridge()
        self._async_loop = asyncio.new_event_loop()
        self.det_pub = self.create_publisher(Detection2DArray, "/object_detection/detections", 10)
        self.mask_pub = self.create_publisher(Image, "/object_detection/instance_mask", 10)
        self.vis_pub = self.create_publisher(Image, "/object_detection/visualization", 1)
        self.timing_pub = self.create_publisher(String, "/object_detection/timing", 10)
        # Best-effort depth 1: always process the newest frame, drop stale ones when inference falls behind.
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, image_topic, self.image_callback, qos)
        self.stats = {}  # exponential moving averages, ms
        self.last_t = None
        self.create_timer(2.0, self.log_stats)
        logger.info(f"YOLO seg on {platform.machine()}, classes {self.class_names}, waiting for {image_topic}")

    def _on_pose(self, msg: Odometry):
        T, _ = msg2np(msg)
        self._turns.add_pose(msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec, T[:3, :3])

    def _on_info(self, msg: CameraInfo):
        self._K = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _update(self, key: str, value: float, alpha: float = 0.1):
        self.stats[key] = value if key not in self.stats else (1 - alpha) * self.stats[key] + alpha * value

    def image_callback(self, msg: Image):
        t0 = time.perf_counter()
        gray = self.bridge.imgmsg_to_cv2(msg, "mono8")
        det, coef, protos = self._async_loop.run_until_complete(self.model.detect(gray))
        det[:, 5] = self._to_class[det[:, 5].astype(int)]
        t1 = time.perf_counter()
        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        out = self.tracker.update(stamp_ns * 1e-9, det, H=self._turns.turn(stamp_ns, self._K))
        t2 = time.perf_counter()
        masks = self.model.masks(det[out.det_idx], coef[out.det_idx], protos, gray.shape)
        label, rows = label_outputs(out, masks, self.class_names, gray.shape)
        t3 = time.perf_counter()

        det_msg = Detection2DArray(header=msg.header)
        for tid, name, score, (x1, y1, x2, y2) in rows:
            d = Detection2D(header=msg.header, id=str(tid))
            d.bbox.center.position.x = float(x1 + x2) / 2
            d.bbox.center.position.y = float(y1 + y2) / 2
            d.bbox.size_x = float(x2 - x1)
            d.bbox.size_y = float(y2 - y1)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = name
            hyp.hypothesis.score = score
            d.results.append(hyp)
            det_msg.detections.append(d)
        self.det_pub.publish(det_msg)
        mask_msg = self.bridge.cv2_to_imgmsg(label, "mono8")
        mask_msg.header = msg.header
        self.mask_pub.publish(mask_msg)
        t4 = time.perf_counter()
        self.timing_pub.publish(String(data=json.dumps({
            "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, "pub_wall": time.time(),
            "infer_ms": (t1 - t0) * 1e3, "track_ms": (t2 - t1) * 1e3, "decode_ms": (t3 - t2) * 1e3,
            "total_ms": (t4 - t0) * 1e3, "n_det": len(det), "n_out": len(rows)})))

        self._update("infer", (t1 - t0) * 1e3)
        self._update("track", (t2 - t1) * 1e3)
        self._update("decode", (t3 - t2) * 1e3)
        self._update("publish", (t4 - t3) * 1e3)
        if self.last_t is not None:
            self._update("interval", (t0 - self.last_t) * 1e3)
        self.last_t = t0

        if self.vis_pub.get_subscription_count() > 0:
            vis = draw_tracks(gray, label, rows)
            s = self.stats
            put_label(vis, f"infer {s['infer']:.1f} ms | {len(rows)} tracks | {gray.shape[0]}x{gray.shape[1]}", (0, 0), (0, 255, 255))
            vis_msg = self.bridge.cv2_to_imgmsg(vis, "bgr8")
            vis_msg.header = msg.header
            self.vis_pub.publish(vis_msg)

    def log_stats(self):
        if "interval" in self.stats:
            s = self.stats
            logger.info(f"fps {1e3 / s['interval']:.1f} | infer {s['infer']:.2f} ms | track {s['track']:.2f} ms"
                        f" | decode {s['decode']:.2f} ms | publish {s['publish']:.2f} ms")

    def destroy_node(self):
        self._async_loop.close()
        super().destroy_node()


def main(args=None):
    # rclpy's own SIGINT handler invalidates the context under an in-flight callback's publish();
    # raise KeyboardInterrupt instead (also when SIGINT was inherited as ignored, e.g. `cmd &`).
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    parser = argparse.ArgumentParser(description='Run TinyNav YOLO instance segmentation node.')
    parser.add_argument('--engine', default=None, help=f'TensorRT plan (default: {DEFAULT_ENGINE})')
    parser.add_argument('--conf_low', type=float, default=0.1,
                        help="Lowest score kept: the tracker's second match; new tracks need its own 0.25.")
    parser.add_argument('--image_topic', default='/camera/camera/infra1/image_rect_raw', help='Left camera mono8 image.')
    parsed_args = parser.parse_args(args=sys.argv[1:] if args is None else args)

    node = ObjectDetectionNode(parsed_args.engine, parsed_args.conf_low, parsed_args.image_topic)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
