"""Read-only ROS observer for the Nano 544x640 rectified stereo pair."""

import base64, threading, time, traceback
from collections import deque
import cv2, numpy as np, rclpy
from sensor_msgs.msg import Image, CameraInfo, Imu
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data as sensor
from early import Snapshot
from motion import Causal
import server
from finish82 import compose

clock = time.monotonic
lock = threading.Condition()
left = {}
right = {}
poses = {}
fused = {}
early = {}
gyro = deque(maxlen=135)
K = None
bf = None


def stamp(m):
    s = m.header.stamp
    return s.sec * 10**9 + s.nanosec


def collect(d, m):
    if isinstance(m, Image) and (
        (m.width, m.height) != (544, 640) or m.encoding not in ("mono8", "8UC1")
    ):
        return
    with lock:
        d[stamp(m)] = (clock(), m)
        while len(d) > (6 if d is right else 64):
            d.pop(next(iter(d)))
        lock.notify()


def info(m):
    global K, bf
    if m.width == 544 and m.height == 640 and m.k[0] > 0:
        K = np.float32(m.k).reshape(3, 3)
        if m.p[3] < 0:
            bf = -float(m.p[3]) * 0.5


def angular(m):
    a = m.angular_velocity
    with lock:
        gyro.append((stamp(m), (a.x, a.y, a.z)))


def mono(m):
    return np.ndarray((640, 544), "u1", buffer=m.data, strides=(m.step, 1))


matcher = cv2.StereoSGBM_create(
    0, 16, 5, 200, 800, 1, 31, 10, 18, 2, cv2.STEREO_SGBM_MODE_SGBM
)


def stereo(l, r):
    a, b = [
        cv2.resize(mono(m), (136, 160), interpolation=cv2.INTER_AREA) for m in (l, r)
    ]
    disp = matcher.compute(a, b)[:, 23:113].astype("f") / 16
    z = np.divide(bf * 0.5, disp, out=np.zeros_like(disp), where=disp > 0.5)
    if np.count_nonzero(z) < 0.15 * z.size:
        return None
    return cv2.resize(z, (360, 640), interpolation=0)


def jpg(a):
    return base64.b64encode(cv2.imencode(".jpg", a, [1, 90])[1]).decode()


def output(model, source, key, ds, data, kind):
    arrived, m = source
    model.shared = data
    rgb = model.step(cv2.cvtColor(model.recent[0], cv2.COLOR_GRAY2BGR))
    risk = np.ascontiguousarray(model.snapshot["risk"][::-1], dtype="uint8")
    small = jpg(cv2.resize(mono(m)[:, 92:452], (144, 256)))
    normal = jpg(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    clean = jpg(cv2.cvtColor(model.clean, cv2.COLOR_RGB2GRAY))
    start = clock()
    shaded = jpg(compose(model))
    now = clock()
    times.append(now)
    speed = (
        np.linalg.norm(data[0][:3, 3] - model.mapper.bank[1][0][:3, 3])
        if len(model.mapper.bank) > 1
        else 0.0
    )
    return dict(
        id=time.monotonic_ns() // 1000,
        ts=now,
        cam=small,
        img=normal,
        clean=clean,
        shaded=shaded,
        styleMs=round(1000 * (now - start), 2),
        people=len(model.mapper.visible),
        # Inverse depth in follow-distance units for client-only orbit.
        orbit=base64.b64encode(
            np.clip(
                cv2.resize(
                    model.mapper.view_inv, (36, 64), interpolation=cv2.INTER_AREA
                )
                * 128,
                0,
                255,
            ).astype("uint8")
        ).decode(),
        intrinsics=model.mapper.K[:2].reshape(-1).tolist(),
        risk=base64.b64encode(risk).decode(),
        fps=round((len(times) - 1) / max(0.001, now - times[0]), 2),
        ms=round(1000 * (now - arrived)),
        lag=round((key - ds) / 1e6),
        kind=kind,
        moving=bool(0.015 < speed < 0.75),
        ok=bool(model.mapper.ok),
    )


def run():
    model = Causal()
    cv2.setNumThreads(1)
    rclpy.init()
    n = rclpy.create_node("go2_v81_view")
    for topic, d in [("infra1", left), ("infra2", right)]:
        n.create_subscription(
            Image,
            "/camera/camera/" + topic + "/image_rect_raw",
            lambda m, d=d: collect(d, m),
            sensor,
        )
    n.create_subscription(CameraInfo, "/camera/camera/infra2/camera_info", info, sensor)
    n.create_subscription(CameraInfo, "/slam/camera_info", info, sensor)
    n.create_subscription(
        Odometry, "/slam/odometry", lambda m: collect(fused, m), sensor
    )
    n.create_subscription(
        Odometry, "/slam/odometry_visual", lambda m: collect(poses, m), sensor
    )
    n.create_subscription(Imu, "/go2_v77_dryrun/imu", angular, sensor)
    threading.Thread(target=rclpy.spin, args=(n,), daemon=True).start()
    server.start()
    prev = 0
    deadline = 0
    reader = None
    while rclpy.ok():
        if not server.active():
            times.clear()
            time.sleep(0.1)
            continue
        time.sleep(max(0, deadline - clock()))
        if reader is None:
            try:
                reader = Snapshot()
            except (OSError, ValueError):
                pass
        if reader:
            reader.get(early)
        with lock:
            key = max(left, default=0)
            if key <= prev or K is None or clock() - left[key][0] > 0.15:
                server.state = "等待左目图像和标定"
                lock.wait(0.03)
                continue
            if clock() - left[key][0] > 0.041:
                lock.wait_for(lambda: max(left, default=0) > key, timeout=0.011)
                key = max(left)
            ts = max((s for s in fused if s <= key), default=0)
            fallback = not ts or clock() - fused[ts][0] > 0.65 or key - ts > 1100000000
            if fallback:
                ts = max((s for s in poses if s <= key), default=0)
                if not ts or clock() - poses[ts][0] > 2.0:
                    server.state = "等待视觉里程计"
                    lock.wait(0.03)
                    continue
            anchor = poses if fallback else fused
            ds = max((s for s in early if s <= key and s in left), default=0)
            ref = min(
                (s for s in fused if s <= key), key=lambda x: abs(x - ds), default=0
            )
            use = ds > 0 and abs(ref - ds) < 65000000
            if not use:
                ds = max(
                    (s for s in early if s in poses and s <= key and s in left),
                    default=0,
                )
            source = left[key]
            f = anchor[ts][1]
            samples = list(gyro)
            lag = key - ts
            local = fallback or lag > 230000000
            if local and (not samples or abs(samples[-1][0] - key) > 120000000):
                server.state = "等待惯性数据"
                lock.wait(0.025)
                continue
            rk = min(right, key=lambda s: abs(s - key), default=0)
            if (local or key - ds > 430000000) and bf and abs(key - rk) >= 5000000:
                lock.wait_for(lambda: key in right, timeout=0.009)
                if key in right:
                    rk = key
            if (local or key - ds > 430000000) and bf and abs(key - rk) < 5000000:
                kind = "pair"
                ds = key
                pose = f
                old = source[1]
                other = right[rk][1]
            elif not local and ds and key - ds <= 600000000:
                kind = "early"
                dep = early[ds][1]
                old = left[ds][1]
                pose = fused[ref][1] if use else poses[ds][1]
            else:
                server.state = "等待新鲜深度"
                lock.wait(0.012)
                continue
        if not 0 < key - prev < 500000000:
            model.reset()
        deadline = clock() + 0.158
        try:
            if kind == "pair":
                dep = stereo(source[1], other)
                if dep is None:
                    server.state = "双目纹理不足"
                    continue
            data = model.predict(
                key, source[1], ds, dep, pose, old, K, f, samples, prev, ts
            )
            if data is None:
                server.state = "深度无效"
                continue
            prev = key
            frame = output(model, source, key, ds, data, kind)
            server.state = "在线"
            frame["visualOnly"] = bool(fallback)
            frame["poseLag"] = round(lag / 1e6)
            server.publish(frame)
        except Exception:
            server.state = "重置可视化"
            traceback.print_exc()
            model.reset()
            prev = 0
            time.sleep(0.3)


times = deque(maxlen=31)
if __name__ == "__main__":
    run()
