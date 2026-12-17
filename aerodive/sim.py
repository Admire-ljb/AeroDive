"""Local TravelUAV UE4 simulation. No external aircraft or flight controller."""
import math
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import msgpack
from PIL import Image

VEHICLE = "Drone_1"


class Rpc:
    """Synchronous AirSim MsgPack-RPC. One outstanding request per connection."""
    def __init__(self, port):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        self.reader = msgpack.Unpacker(raw=False, max_buffer_size=32 << 20)
        self.seq = 0

    def __call__(self, method, *args):
        self.seq += 1
        self.sock.sendall(msgpack.packb([0, self.seq, method, args], use_bin_type=True))
        while True:
            for kind, seq, error, result in self.reader:
                if (kind, seq) != (1, self.seq) or error is not None:
                    raise RuntimeError(f"{method}: {error or 'unexpected reply'}")
                return result
            data = self.sock.recv(262144)
            if not data:
                raise EOFError("AirSim disconnected")
            self.reader.feed(data)

    def close(self):
        self.sock.close()


def vec(values):
    return {k+"_val": float(v) for k, v in zip("xyzw", values)}


def pose(pos, q):
    return dict(position=vec(pos), orientation=vec(q))


def xyz(v, dims="xyz"):
    return [v[k+"_val"] for k in dims]


def yaw(state):
    x, y, z, w = state["orientation"]
    return math.degrees(math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))


def wrap(deg):
    return (deg+180) % 360-180


def destination(state, forward, right, up):
    a = math.radians(yaw(state))
    x, y, z = state["position"]
    return [x+forward*math.cos(a)-right*math.sin(a),
            y+forward*math.sin(a)+right*math.cos(a), z-up]


class Simulator:
    def __init__(self, port=41551):
        self.port = port
        self.rpc = Rpc(port)
        self.spawned = None
        self.states = []
        self.collision = False

    def observe(self):
        raw = self.rpc("simGetGroundTruthKinematics", VEHICLE)
        state = dict(position=xyz(raw["position"]), orientation=xyz(raw["orientation"], "xyzw"))
        if not all(map(math.isfinite, state["position"] + state["orientation"])):
            raise RuntimeError("invalid AirSim pose")
        self.states.append(state)
        return state

    def frame(self):
        req = dict(camera_name="FrontCamera", image_type=0, pixels_as_float=False, compress=False)
        r, = self.rpc("simGetImages", [req], VEHICLE, False)
        size = r["width"], r["height"]
        bgr = bytes(r["image_data_uint8"])
        if min(size) <= 0 or len(bgr) != 3*size[0]*size[1]:
            raise RuntimeError("bad FrontCamera response")
        return Image.frombytes("RGB", size, bgr, "raw", "BGR")

    def begin(self, task):
        c = self.rpc
        if not c("ping") or VEHICLE not in c("listVehicles"):
            raise RuntimeError("expected TravelUAV SimpleFlight scene")
        c("simPause", False)
        c("reset")
        c("enableApiControl", True, VEHICLE)
        c("armDisarm", True, VEHICLE)
        c("simPause", True)
        start = task.reference[0]
        kin = pose(start["position"], start["orientation"])
        for field in ("linear_velocity", "linear_acceleration", "angular_velocity", "angular_acceleration"):
            kin[field] = vec((0, 0, 0))
        c("simSetKinematics", kin, True, VEHICLE)
        self.spawned = c("simSpawnObject", "aerodive_"+task.seq.replace("-", ""),
                         task.asset, pose(task.position, task.orientation), vec([task.scale]*3), False, False)
        if not self.spawned:
            raise RuntimeError("TravelUAV object spawn failed")
        actual = xyz(c("simGetObjectPose", self.spawned)["position"])
        error = math.dist(actual, task.position)
        if not math.isfinite(error) or error > 0.1:
            raise RuntimeError("TravelUAV spawn position mismatch")
        c("simContinueForFrames", 3)
        time.sleep(0.35)
        c("simPause", True)
        c("simSetKinematics", kin, True, VEHICLE)
        self.initial = self.observe()
        if math.dist(self.initial["position"], start["position"]) > 0.5:
            raise RuntimeError("start pose mismatch")
        self.previous_hit = c("simGetCollisionInfo", VEHICLE)["time_stamp"]
        for _ in range(2):
            self.frame()
        return self.frame()

    def feedback(self):
        s = self.states[-1]
        return dict(displacement_ned_m=[round(a-b, 2) for a, b in zip(s["position"], self.initial["position"])],
                    yaw_from_start_deg=round(wrap(yaw(s)-yaw(self.initial)), 2), collision=self.collision)

    def act(self, name, args, publish):
        s = self.states[-1]
        if name == "turn":
            command = ("rotateToYaw", wrap(yaw(s)+args[0]), 10.0, 2.0, VEHICLE)
        elif name == "move":
            point = destination(s, *args)
            command = ("moveToPosition", *point, 4.0, 17.0, 0,
                       dict(is_rate=False, yaw_or_rate=yaw(s)), -1.0, 1.0, VEHICLE)
        else:
            raise ValueError(name)
        # Separate RPC streams keep the image and telemetry path live during a blocking motion.
        with closing(Rpc(self.port)) as motion, ThreadPoolExecutor(max_workers=1) as pool:
            self.rpc("simPause", False)
            try:
                future = pool.submit(motion, *command)
                refresh = 0.0
                while not future.done():
                    self.observe()
                    hit = self.rpc("simGetCollisionInfo", VEHICLE)
                    if hit["has_collided"] and hit["time_stamp"] != self.previous_hit:
                        self.collision = True
                        self.rpc("cancelLastTask", VEHICLE)
                        break
                    now = time.monotonic()
                    if now > refresh:
                        publish(self.frame())
                        refresh = now + 1/15
                    time.sleep(0.012)
                ok = bool(future.result(timeout=25))
            finally:
                self.rpc("simPause", True)
            self.observe()
            publish(self.frame())
            return ok and not self.collision

    def close(self):
        try:
            if self.spawned:
                self.rpc("simDestroyObject", self.spawned)
            self.rpc("simPause", True)
        finally:
            self.rpc.close()
