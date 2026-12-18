"""Single-scene adapter for the pinned TravelUAV evaluation observation protocol.

See AirVLNSimulatorClientTool.py (State, Imu, move_path_by_waypoints), env_uav.py
(makeActions) and env_vector_uav.py (_format_obs_at). Only the local UE4 scene
is accessed. Keep these arrays in the original wire channel order until display.
"""
from collections import deque
from contextlib import closing
from copy import deepcopy
import math
import select
import time

import msgpack
import numpy as np

from .sim import Rpc, Simulator, VEHICLE, pose, vec, xyz


CAMERAS = ("FrontCamera", "LeftCamera", "RightCamera", "RearCamera", "DownCamera")
RECORD_CAMERAS = ("FrontCameraRecord", "DownCameraRecord")


def _rotation(q):
    # IMU body to NED, in the same xyzw convention as the upstream Imu sensor.
    x, y, z, w = q
    return [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
            [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
            [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]


def _images(rpc, cameras, side, *, metadata=None):
    requests = [dict(camera_name=camera, image_type=kind, pixels_as_float=kind == 2,
                     compress=False) for camera in cameras for kind in (0, 2)]
    replies = rpc("simGetImages", requests, VEHICLE, False)
    if len(replies) != len(requests):
        raise RuntimeError("incomplete TravelUAV camera batch")
    rgb, depth = [], []
    for i, camera in enumerate(cameras):
        color, distance = replies[2*i:2*i+2]
        if any((r["width"], r["height"]) != (side, side) for r in (color, distance)):
            raise RuntimeError(f"unexpected camera dimensions for {camera}")
        raw = bytes(color["image_data_uint8"])
        values = np.asarray(distance["image_data_float"], dtype=np.float32)
        if len(raw) != side*side*3 or values.size != side*side:
            raise RuntimeError(f"truncated image for {camera}")
        rgb.append(np.frombuffer(raw, dtype=np.uint8).reshape(side, side, 3))
        depth.append((np.clip(values.reshape(side, side), 0, 100) / 100 * 255).astype(np.uint8))
        if metadata is not None:
            for reply in (color, distance):
                metadata.append((reply["time_stamp"], xyz(reply["camera_position"]),
                                 xyz(reply["camera_orientation"], "xyzw")))
    return rgb, depth


# Local NED offsets and optical orientations from TravelUAV's settings.
_MOUNTS = (((1, 0, 0), np.eye(3)),
           ((0, -1, 0), [[0, 1, 0], [-1, 0, 0], [0, 0, 1]]),
           ((0, 1, 0), [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
           ((-1, 0, 0), np.diag([-1, -1, 1])),
           ((0, 0, 0), [[0, 0, -1], [0, 1, 0], [1, 0, 0]]))


def _camera_check(metadata, state, previous_stamp):
    """Check both exposures of every camera against the paused vehicle pose."""
    if len(metadata) != 2*len(_MOUNTS):
        raise RuntimeError("missing camera pose at launch")
    body = np.asarray(_rotation(state["orientation"]))
    errors, angles, stamps = [], [], []
    for i, (stamp, position, orientation) in enumerate(metadata):
        offset, mount = _MOUNTS[i//2]
        if not (.99 < math.hypot(*orientation) < 1.01 and all(map(math.isfinite, position))):
            raise RuntimeError("invalid camera pose at launch")
        errors.append(math.dist(position, state["position"] + body @ offset))
        relative = (body @ mount).T @ _rotation(orientation)
        angles.append(math.degrees(math.acos(np.clip((relative.trace()-1)/2, -1, 1))))
        stamps.append(stamp)
    synced = min(stamps) == max(stamps) == state["timestamp"] > previous_stamp
    return dict(timestamp=state["timestamp"], camera_min=min(stamps), camera_max=max(stamps),
                max_error_m=max(errors), max_angle_deg=max(angles), down_error_m=max(errors[-2:]),
                accepted=synced and max(errors) <= .10 and max(angles) <= 1.)


class _PathRpc(Rpc):
    """One asynchronous moveOnPath RPC, independent of sensor reads.

    TravelUAV pauses before all seven points are visited. Waiting synchronously
    for the return value at that pause would deadlock the next policy step.
    """
    def start(self, points, *, lookahead=3.0):
        self.seq += 1
        args = [[vec(p) for p in points], 1.0, 3e38, 1,
                dict(is_rate=False, yaw_or_rate=0.0), lookahead, 1.0, VEHICLE]
        self.sock.sendall(msgpack.packb([0, self.seq, "moveOnPath", args], use_bin_type=True))
        self.done = False

    def check(self):
        if self.done or not select.select([self.sock], [], [], 0)[0]:
            return
        data = self.sock.recv(4096)
        if not data:
            raise EOFError("AirSim path RPC disconnected")
        self.reader.feed(data)
        for kind, seq, error, result in self.reader:
            if (kind, seq) != (1, self.seq) or error is not None:
                raise RuntimeError(f"moveOnPath: {error or 'unexpected reply'}")
            self.done = True


class TravelSimulator(Simulator):
    """Run the 7-point predictor / 5-observation closed loop of TravelUAV."""

    skydive_only = False
    sync_start = False

    def _state(self):
        data = self.rpc("getMultirotorState", VEHICLE)
        contact = self.rpc("simGetCollisionInfo", VEHICLE)
        if (self.skydive_only and hasattr(self, "previous_hit") and contact["has_collided"]
                and contact["time_stamp"] != self.previous_hit):
            self.collision = True
        kin = data["kinematics_estimated"]
        state = {key: xyz(kin[key]) for key in (
            "position", "linear_velocity", "linear_acceleration",
            "angular_velocity", "angular_acceleration")}
        state["orientation"] = xyz(kin["orientation"], "xyzw")
        if not all(math.isfinite(x) for field in state.values() for x in field):
            raise RuntimeError("invalid AirSim kinematics")
        state.update(timestamp=data["timestamp"],
                     collision={"has_collided": contact["has_collided"],
                                "object_name": data["collision"]["object_name"]},
                     gps_location=[data["gps_location"][key]
                                   for key in ("latitude", "longitude", "altitude")])
        return state

    def _sample(self, imu_name):
        state = self._state()
        raw = self.rpc("getImuData", imu_name, VEHICLE)
        q = xyz(raw["orientation"], "xyzw")
        if not all(map(math.isfinite, q)):
            raise RuntimeError("invalid AirSim IMU orientation")
        imu = dict(time_stamp=raw["time_stamp"], rotation=_rotation(q), orientation=q,
                   linear_acceleration=xyz(raw["linear_acceleration"]),
                   angular_velocity=xyz(raw["angular_velocity"]))
        return {"state": state, "imu": imu}

    def _with_images(self, item, *, start_metadata=None):
        if start_metadata is None:
            rgb, depth = _images(self.rpc, CAMERAS, 256)
        else:
            rgb, depth = _images(self.rpc, CAMERAS, 256, metadata=start_metadata)
        item.update(instruction=self.instruction, teacher_action=None,
                    trajectory_dir=self.trajectory_dir, rgb=rgb, depth=depth)
        if not self.skydive_only:
            item["rgb_record"], item["depth_record"] = _images(self.rpc, RECORD_CAMERAS, 1024)
        return item

    def begin(self, task):
        self.start_checks = []
        c = self.rpc
        if not c("ping") or VEHICLE not in c("listVehicles"):
            raise RuntimeError("expected TravelUAV SimpleFlight scene")
        self.instruction = task.instruction
        self.trajectory_dir = str(task.folder)
        start = task.reference[0]
        kin = pose(start["position"], start["orientation"])
        if self.skydive_only:
            # Clear any unexecuted tail of the preceding path before a new start.
            c("simPause", False)
            c("reset")
            c("simPause", True)
            for key in ("linear_velocity", "angular_velocity", "linear_acceleration", "angular_acceleration"):
                kin[key] = vec([0, 0, 0])
        # env_uav._setTrajectorys applies setPoses three times before spawning.
        for _ in range(3):
            c("simSetKinematics", kin, True, VEHICLE)
            c("simContinueForFrames", 1)
            c("simPause", True)
        if not self.skydive_only:
            self._capture_start(start)
        self.collision = False
        self.spawned = c("simSpawnObject", "aerodive_"+task.seq.replace("-", ""),
                         task.asset, pose(task.position, task.orientation),
                         vec([task.scale]*3), False, False)
        if not self.spawned:
            raise RuntimeError("TravelUAV object spawn failed")
        c("simContinueForFrames", 1)
        c("simPause", True)
        actual = xyz(c("simGetObjectPose", self.spawned)["position"])
        if not math.dist(actual, task.position) <= 0.1:
            raise RuntimeError("TravelUAV object spawn mismatch")
        if self.skydive_only:
            # At 10x speed even the warmup frame can move an unarmed body.
            # Reapply the requested start while paused, after the last frame advance.
            c("simSetKinematics", kin, True, VEHICLE)
            self._capture_start(start)
            if self.sync_start:
                item = self._sync_start(start, kin)
                self.previous_hit = c("simGetCollisionInfo", VEHICLE)["time_stamp"]
                return item
            self.previous_hit = c("simGetCollisionInfo", VEHICLE)["time_stamp"]
        return self._with_images({"sensors": self.last_sensors})

    def _sync_start(self, start, kin):
        # Setting kinematics while paused can leave the renderer at the old pose.
        # The untrusted batch is diagnostic only. Only a new aligned frame can
        # become observation zero. Warmup states never enter the flight history.
        previous = self.initial["timestamp"]
        for attempt in range(6):
            if attempt:
                self.rpc("simContinueForFrames", 1)
                try:
                    time.sleep(.04)
                finally:
                    self.rpc("simPause", True)
                self.rpc("simSetKinematics", kin, True, VEHICLE)
                self._capture_start(start)
            metadata = []
            item = self._with_images({"sensors": self.last_sensors}, start_metadata=metadata)
            check = _camera_check(metadata, self.initial, previous)
            check["down_center_m"] = float(np.median(item["depth"][-1][108:148, 108:148]))*100/255
            self.start_checks.append(check)
            if attempt and check["accepted"]:
                return item
            previous = max(previous, check["camera_max"], self.initial["timestamp"])
        raise RuntimeError("AirSim start cameras out of sync after five frame advances")

    def _capture_start(self, start):
        self.last_sensors = self._sample("")
        self.initial = self.last_sensors["state"]
        if math.dist(self.initial["position"], start["position"]) > 0.5:
            raise RuntimeError("TravelUAV start pose mismatch")
        self.states = [self.initial]

    def hold(self):
        """Brake in AirSim and sample the resulting hover before pausing for a decision."""
        self.rpc("enableApiControl", True, VEHICLE)
        self.rpc("armDisarm", True, VEHICLE)
        self.rpc("simPause", False)
        try:
            self.rpc("hover", VEHICLE)
            deadline = time.monotonic() + 2
            steady = 0
            while steady < 3 and time.monotonic() < deadline:
                sensors = self._sample("Imu")
                if self.collision:
                    break
                speed = math.hypot(*sensors["state"]["linear_velocity"])
                steady = steady+1 if speed < .25 else 0
                time.sleep(.01)
        finally:
            self.rpc("simPause", True)
        self.last_sensors = self._sample("Imu")
        self.states.append(self.last_sensors["state"])
        settled = steady >= 3 and math.hypot(*self.last_sensors["state"]["linear_velocity"]) < .3
        return self._with_images({"sensors": self.last_sensors}), settled

    def _track(self, motion, points, *, descent=False):
        samples = []
        recent = deque(maxlen=20)
        distance = 10000.0
        started = time.perf_counter()
        while len(samples) < 5:
            time.sleep(0.005)
            if time.perf_counter() - started > 5:
                raise TimeoutError("TravelUAV moveOnPath exceeded five seconds")
            motion.check()
            sensors = self._sample("Imu")
            if self.skydive_only and self.collision:
                samples.append({"sensors": sensors})
                break
            position = sensors["state"]["position"]
            recent.append(position)
            # Official path collision is a stuck detector. Direct contact
            # remains in state.collision, and Assist checks depth separately.
            if len(recent) == recent.maxlen and math.dist(recent.popleft(), position) < 0.1:
                break
            if descent:
                # During braking, horizontal motion can increase the 3D distance
                # to all five points before any vertical progress is made.
                if position[2] >= points[len(samples)][2]:
                    samples.append({"sensors": sensors})
                continue
            new_distance = math.dist(position, points[len(samples)])
            if new_distance > distance:
                samples.append({"sensors": sensors})
                distance = 10000.0
            else:
                distance = new_distance
        return samples

    def follow(self, world, *, descent=False, tracking=None):
        if tracking is not None and not descent:
            raise ValueError("progress tracking applies only to a vertical descent")
        points = np.asarray(world, dtype=np.float64)
        if points.shape != (7, 3) or not np.isfinite(points).all():
            raise ValueError("expected seven finite 3D waypoints in world NED")
        state = self.last_sensors["state"]
        lookahead = 3.0
        if descent:
            if (points[0, 2] <= state["position"][2] or np.any(np.diff(points[:, 2]) <= 0)
                    or not np.all(points[:, :2] == points[0, :2])):
                raise ValueError("expected a vertical descent in NED")
            # The standard 3 m lookahead can exceed the entire short final path.
            # Limit it to the third point of this controller-generated segment.
            lookahead = min(3., float(points[2, 2] - state["position"][2]))
        kin = pose(state["position"], state["orientation"])
        for key in ("linear_velocity", "angular_velocity"):
            kin[key] = vec(state[key])
        with closing(_PathRpc(self.port)) as motion:
            self.rpc("enableApiControl", True, VEHICLE)
            self.rpc("armDisarm", True, VEHICLE)
            self.rpc("simPause", False)
            try:
                self.rpc("simSetKinematics", kin, False, VEHICLE)
                initial = self._state()
                motion.start(points, lookahead=lookahead)
                if tracking is not None:
                    from .descent_progress import track
                    samples = track(self,motion,points,initial,tracking)
                else:
                    samples = self._track(motion, points, descent=descent)
            finally:
                self.rpc("simPause", True)
        if tracking is None:
            self.collision = len(samples) < 5 or (self.skydive_only and self.collision)
        if self.collision and tracking is None:
            last = samples[-1]["sensors"] if samples else self.last_sensors
            samples.extend({"sensors": deepcopy(last)} for _ in range(5-len(samples)))
        self.last_sensors = samples[-1]["sensors"]
        self.states.extend(item["sensors"]["state"] for item in samples)
        self._with_images(samples[-1])
        return samples, self.collision
