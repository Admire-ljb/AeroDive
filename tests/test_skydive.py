import math
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from aerodive.bridge import Stream
from aerodive.sim import Simulator, attitude, steady
from aerodive.skydive import initial_bearing, observation


def pose(x, y, z, heading=0):
    angle = math.radians(heading)/2
    return dict(position=[x, y, z], orientation=[0, 0, math.sin(angle), math.cos(angle)],
                speed_mps=0)


class TestSkydive(unittest.TestCase):
    def test_aircraft_relative_axes(self):
        origin = pose(300, 50, -100, 90)
        before = pose(300, 53, -100, 180)
        current = pose(292, 53, -104, 180)
        result = observation(origin, before, current, 90, False)
        self.assertEqual(result["start_fru_m"], [3, 8, 4])
        self.assertEqual(result["last_move_fru_m"], [8, 0, 4])
        self.assertEqual(result["course"], dict(initial_deg=90, along_m=8, right_m=-3,
                                                turn_to_parallel_deg=0))
        self.assertEqual(result["yaw_from_start_deg"], 90)
        # The motion report must not expose global location or consume object data.
        self.assertEqual(result, observation(pose(0, 0, 0, 90), pose(0, 3, 0, 180),
                                            pose(-8, 3, -4, 180), 90, False))

    def test_course_only_from_public_language(self):
        self.assertEqual(initial_bearing("at a yaw angle of -231.0 degrees"), 129)
        self.assertEqual(initial_bearing("yaw angle of 199 degrees"), -161)
        self.assertIsNone(initial_bearing("a green tent"))
        s = pose(0, 0, 0)
        self.assertNotIn("course", observation(s, s, s, None, False))
        self.assertEqual(observation(s, s, pose(0, 0, 0, 175), -170, False)
                         ["course"]["turn_to_parallel_deg"], 15)

    def test_braking_and_pitch(self):
        state = pose(0, 0, 0)
        self.assertTrue(steady(state))
        self.assertFalse(steady(dict(state, speed_mps=3.5)))
        a = math.radians(8)
        state.update(orientation=[0, math.sin(a), 0, math.cos(a)])
        self.assertAlmostEqual(attitude(state)[0], 16)
        self.assertFalse(steady(state))

    @patch("aerodive.sim.time.sleep")
    def test_settle_monitors_motion_and_collisions(self, sleep):
        sim = Simulator.__new__(Simulator)
        state = pose(0, 0, 0)
        sim.observe = Mock(side_effect=[state, dict(state, speed_mps=1), state, state, state])
        sim.check_contact = Mock(return_value=False)
        sim.frame = Mock()
        self.assertTrue(sim.settle(Mock()))
        self.assertEqual(sim.observe.call_count, 5)
        sim.observe = Mock(return_value=state)
        sim.check_contact = Mock(return_value=True)
        self.assertFalse(sim.settle(Mock()))
        self.assertEqual(sim.observe.call_count, 1)

    def test_frame_barrier(self):
        frame = Image.new("RGB", (256, 256))
        stream = Stream(Mock(), frame, Mock())
        stream.first_id = stream.encoded_id = 2
        self.assertEqual(stream.wait_encoded(timeout=0), 2)
        stream.publish(frame)
        with self.assertRaises(TimeoutError):
            stream.wait_encoded(timeout=0)
        stream.first_id = 3
        with self.assertRaises(TimeoutError):
            stream.wait_encoded(timeout=0)
        # Encoder may skip frame 3 and encode the repeat with ID 4.
        stream.encoded_id = 4
        self.assertEqual(stream.wait_encoded(timeout=0), 4)
        stream.fail(EOFError("closed"))
        with self.assertRaises(EOFError):
            stream.wait_encoded(timeout=0)

    def test_loopback_counts_only_results(self):
        def append(text):
            return dict(kind="event", event=dict(type="input.text.append", text=text))

        fake = Mock()
        fake.read.side_effect = [append("Wait for pyrua.result"), append('{"type":"pyrua.result"}'),
                                 EOFError("end")]
        stream = Stream(fake, Image.new("RGB", (4, 4)), Mock())
        stream.listen()
        self.assertEqual(stream.feedback, 1)
