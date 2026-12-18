import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import msgpack
import numpy as np

from aerodive.sim import VEHICLE, pose, vec
from aerodive.travel_sim import CAMERAS, RECORD_CAMERAS, TravelSimulator, _images, _PathRpc, _camera_check


def _mock_images(rpc, cameras, side):
    return [f"color-{side}"] * len(cameras), [f"depth-{side}"] * len(cameras)


def _sensors(x):
    return {"state": {"position": [x, 0, 0], "orientation": [0, 0, 0, 1],
                      "linear_velocity": [0.1, 0, 0], "angular_velocity": [0, 0, 0]},
            "imu": {"rotation": np.eye(3).tolist()}}


class TravelSimulatorTests(unittest.TestCase):
    def setUp(self):
        with patch("aerodive.sim.Rpc"):
            self.sim = TravelSimulator(41601)
        self.sim.last_sensors = _sensors(0)
        self.sim.instruction = "Find the tree"
        self.sim.trajectory_dir = "fixture"
        self.world = [[x, 0, 0] for x in range(1, 8)]

    def test_wire_cameras(self):
        for cameras in (CAMERAS, RECORD_CAMERAS):
            with self.subTest(cameras=cameras):
                replies = []
                for i in range(len(cameras)):
                    replies.extend([dict(width=2, height=2, image_data_uint8=bytes([i, 30, 160])*4),
                                    dict(width=2, height=2, image_data_float=[-1, 50, 100, 120])])
                rpc = Mock(return_value=replies)
                frames, depth = _images(rpc, cameras, 2)
                method, requests, vehicle, external = rpc.call_args.args
                self.assertEqual((method, vehicle, external), ("simGetImages", VEHICLE, False))
                self.assertEqual([r["camera_name"] for r in requests], [c for c in cameras for _ in range(2)])
                self.assertEqual([r["image_type"] for r in requests], [0, 2]*len(cameras))
                self.assertEqual([r["pixels_as_float"] for r in requests], [False, True]*len(cameras))
                for i, (image, distance) in enumerate(zip(frames, depth)):
                    self.assertEqual(image.shape, (2, 2, 3))
                    self.assertEqual(image[0, 0].tolist(), [i, 30, 160])
                    self.assertEqual(distance.tolist(), [[0, 127], [255, 255]])
                    self.assertEqual(distance.dtype, np.uint8)
                replies[0]["image_data_uint8"] = b""
                with self.assertRaises(RuntimeError):
                    _images(rpc, cameras, 2)

    def test_all_ten_launch_exposures_must_match(self):
        c = math.sqrt(.5)
        state = dict(position=[0,0,0], orientation=[0,0,0,1], timestamp=100)
        mounts = [([1,0,0],[0,0,0,1]), ([0,-1,0],[0,0,-c,c]), ([0,1,0],[0,0,c,c]),
                  ([-1,0,0],[0,0,1,0]), ([0,0,0],[0,-c,0,c])]
        meta = [(100,p,q) for p,q in mounts for _ in range(2)]
        self.assertTrue(_camera_check(meta,state,99)["accepted"])
        self.assertFalse(_camera_check(meta,state,100)["accepted"])
        for i, (stamp,p,q) in enumerate(meta):
            for bad in [(99,p,q), (100,[*p[:2],15],q), (100,p,[1,0,0,0])]:
                self.assertFalse(_camera_check(meta[:i]+[bad]+meta[i+1:],state,99)["accepted"])

    @patch("aerodive.travel_sim.time.sleep")
    def test_sync_discards_first_and_rejects_persistent_lag(self, sleep):
        s = self.sim
        s.start_checks = []
        s.initial = dict(timestamp=100)
        s._capture_start = Mock()
        s._with_images = Mock(side_effect=lambda *a,**kw: dict(
            depth=[np.zeros((256,256))], number=len(s.start_checks)))
        with patch("aerodive.travel_sim._camera_check", side_effect=[
                dict(accepted=False,camera_max=100),dict(accepted=False,camera_max=101),
                dict(accepted=True,camera_max=102)]):
            self.assertEqual(s._sync_start({}, {})["number"],2)
        self.assertEqual(s._capture_start.call_count,2)
        with patch("aerodive.travel_sim._camera_check", return_value=dict(accepted=False,camera_max=100)):
            with self.assertRaisesRegex(RuntimeError,"out of sync"):
                s._sync_start({}, {})
        self.assertEqual(s._capture_start.call_count,7)

    @patch("aerodive.travel_sim._images", side_effect=_mock_images)
    def test_begin(self, images):
        q = [0, 0, math.sqrt(0.5), math.sqrt(0.5)]
        kin = pose([1, 2, 3], q)
        for k in ("linear_velocity", "angular_velocity", "linear_acceleration", "angular_acceleration"):
            kin[k] = vec([0, 0, 0])
        data = dict(kinematics_estimated=kin, timestamp=80, collision={"object_name": ""},
                    gps_location=dict(latitude=1, longitude=2, altitude=3))
        task = SimpleNamespace(reference=[dict(position=[1, 2, 3], orientation=q)],
                               seq="fake", instruction="Find the tree", asset="target", scale=1,
                               position=[4, 5, 6], orientation=q, folder="fixture")
        responses = dict(ping=True, listVehicles=[VEHICLE], getMultirotorState=data,
                         simGetCollisionInfo={"has_collided": False},
                         getImuData=dict(kin, time_stamp=100), simSpawnObject="target",
                         simGetObjectPose=pose(task.position, q))
        self.sim.rpc.side_effect = lambda method, *args: responses.get(method)
        obs = self.sim.begin(task)
        names = [call.args[0] for call in self.sim.rpc.call_args_list]
        self.assertEqual(names[2:11], ["simSetKinematics", "simContinueForFrames", "simPause"]*3)
        self.assertEqual(names.count("simContinueForFrames"), 4)
        self.assertEqual(obs["instruction"], task.instruction)
        self.assertEqual(self.sim.states, [obs["sensors"]["state"]])
        self.assertEqual(obs["sensors"]["state"]["position"], [1, 2, 3])
        np.testing.assert_allclose(obs["sensors"]["imu"]["rotation"],
                                   [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-12)
        self.assertEqual(CAMERAS, ("FrontCamera", "LeftCamera", "RightCamera", "RearCamera", "DownCamera"))
        self.assertEqual(RECORD_CAMERAS, ("FrontCameraRecord", "DownCameraRecord"))
        self.assertEqual([c.args[1:] for c in images.call_args_list], [(CAMERAS, 256), (RECORD_CAMERAS, 1024)])

    def test_async_command(self):
        path = _PathRpc.__new__(_PathRpc)
        path.seq = 0
        path.sock = Mock()
        path.reader = msgpack.Unpacker(raw=False)
        path.start(self.world)
        request = msgpack.unpackb(path.sock.sendall.call_args.args[0], raw=False)
        self.assertEqual(request[:3], [0, 1, "moveOnPath"])
        self.assertEqual(request[3], [[vec(p) for p in self.world], 1.0, 3e38, 1,
                                     dict(is_rate=False, yaw_or_rate=0.0), 3.0, 1.0, VEHICLE])
        path.sock.recv.return_value = msgpack.packb([1, 1, "bad path", None])
        with patch("aerodive.travel_sim.select.select", return_value=([path.sock], [], [])):
            with self.assertRaisesRegex(RuntimeError, "bad path"):
                path.check()

    @patch("aerodive.travel_sim._images", side_effect=_mock_images)
    @patch("aerodive.travel_sim.time.sleep")
    @patch("aerodive.travel_sim._PathRpc")
    def test_follow_five_local_minima(self, motion, sleep, images):
        positions = [x + delta for x in range(1, 6) for delta in (-0.25, 0, 0.25)]
        self.sim._sample = Mock(side_effect=[_sensors(x) for x in positions])
        self.sim._state = Mock()
        obs, collision = self.sim.follow(self.world)
        self.assertFalse(collision)
        self.assertEqual([p["sensors"]["state"]["position"][0] for p in obs],
                         [1.25, 2.25, 3.25, 4.25, 5.25])
        self.assertEqual(sleep.call_count, len(positions))
        self.assertEqual(sleep.call_args.args, (0.005,))
        self.assertEqual([i for i, item in enumerate(obs) if "rgb" in item], [4])
        self.assertEqual(obs[-1]["instruction"], self.sim.instruction)
        self.assertEqual(obs[-1]["rgb_record"], ["color-1024"]*2)
        self.assertEqual(obs[-1]["depth"], ["depth-256"]*5)
        self.assertEqual(len(self.sim.states), 5)
        np.testing.assert_array_equal(motion.return_value.start.call_args.args[0], self.world)
        self.assertEqual(motion.return_value.start.call_args.kwargs["lookahead"], 3.)
        self.assertEqual(self.sim.rpc.call_args.args, ("simPause", True))
        motion.return_value.close.assert_called_once()

    @patch("aerodive.travel_sim._images", side_effect=_mock_images)
    @patch("aerodive.travel_sim.time.sleep")
    @patch("aerodive.travel_sim._PathRpc")
    def test_short_descent_tracks_z_during_horizontal_braking(self, motion, sleep, images):
        self.sim.skydive_only = True
        self.sim._state = Mock()
        path = [[0, 0, .34*i] for i in range(1, 8)]
        braking = [_sensors(.05*i) for i in range(1, 12)]
        down = [_sensors(.3) for _ in range(5)]
        for i, obs in enumerate(down, 1):
            obs["state"]["position"][2] = .34*i+.01
        self.sim._sample = Mock(side_effect=braking+down)
        result, hit = self.sim.follow(path, descent=True)
        self.assertFalse(hit)
        self.assertEqual(self.sim._sample.call_count,16)
        self.assertAlmostEqual(motion.return_value.start.call_args.kwargs["lookahead"], 1.02)
        self.assertAlmostEqual(result[-1]["sensors"]["state"]["position"][2], 1.71)

    def test_descent_rejects_horizontal_or_ascending_path(self):
        for path in (self.world, [[0,0,-i] for i in range(1,8)]):
            with self.assertRaises(ValueError):
                self.sim.follow(path, descent=True)
        self.sim.rpc.assert_not_called()

    @patch("aerodive.travel_sim._images", side_effect=_mock_images)
    @patch("aerodive.travel_sim.time.sleep")
    @patch("aerodive.travel_sim._PathRpc")
    def test_stuck_pads_and_preserves_last_state(self, motion, sleep, images):
        self.sim._state = Mock()
        for prefix, expected in [([], 0), ([1, 1.2], 1.2)]:
            with self.subTest(prefix=prefix):
                self.sim._sample = Mock(side_effect=[_sensors(x) for x in prefix+[1.3]*20])
                obs, collision = self.sim.follow(self.world)
                self.assertTrue(collision)
                self.assertEqual(len(obs), 5)
                self.assertEqual(obs[-1]["sensors"]["state"]["position"][0], expected)
                self.assertIsNot(obs[0]["sensors"], obs[-1]["sensors"])
                self.assertEqual([i for i, item in enumerate(obs) if "rgb" in item], [4])

    @patch("aerodive.travel_sim._PathRpc")
    @patch("aerodive.travel_sim.time.perf_counter", side_effect=[0.0, 5.01])
    def test_timeout_is_not_a_collision(self, perf, motion):
        self.sim._state = Mock()
        with self.assertRaises(TimeoutError):
            self.sim.follow(self.world)
        self.assertEqual(self.sim.rpc.call_args.args, ("simPause", True))
        self.assertFalse(self.sim.collision)
        self.assertEqual(self.sim.states, [])
        motion.return_value.close.assert_called_once()

    def test_malformed_waypoints(self):
        for bad in (self.world[:6], self.world + [[8, 0, 0]], [[1, 2, float("nan")]]*7):
            with self.assertRaises(ValueError):
                self.sim.follow(bad)
        self.sim.rpc.assert_not_called()


if __name__ == "__main__":
    unittest.main()
