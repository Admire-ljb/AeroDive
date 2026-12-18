"""Replay duplicate states, real downward motion, contact and a true stall."""
import json
import unittest
from unittest.mock import Mock, patch

from aerodive.depth_landing import descend, verified_hover
from aerodive.skydive_only import landing_loopback_text
from aerodive.travel_sim import TravelSimulator
from scripts.compare_landing import trace


def obs(ms,down=0.,x=0.):
    return {"state":dict(timestamp=ms*1000000,position=[x,0,-14+down],
                         linear_velocity=[0,0,1],angular_velocity=[0,0,0],orientation=[0,0,0,1])}


class ProgressTests(unittest.TestCase):
    def setUp(self):
        with patch("aerodive.sim.Rpc"):
            self.sim = TravelSimulator(41720)
        self.sim.skydive_only=True
        self.sim.last_sensors = obs(0)
        self.sim.states=[self.sim.last_sensors["state"]]
        self.sim._state = Mock(return_value=self.sim.states[0])
        self.sim._with_images = Mock()
        self.path = [[0,0,-14+j] for j in range(1,8)]
        for name in ("aerodive.travel_sim._PathRpc","aerodive.travel_sim.time.sleep"):
            p=patch(name)
            p.start()
            self.addCleanup(p.stop)

    def test_repeated_sensor_frames_do_not_end_descent(self):
        data=[obs(1000,1),obs(2000,2)]+[obs(2000,2)]*25+[obs(1000*i,i) for i in range(3,6)]
        self.sim._sample=Mock(side_effect=data)
        # Reproduce the false positive on the exact same simulated polling stream.
        old=self.sim._track(Mock(),self.path,descent=True)
        self.assertEqual(len(old),2)
        self.sim._sample=Mock(side_effect=data)
        stats={}
        samples,hit=self.sim.follow(self.path,descent=True,tracking=stats)
        self.assertFalse(hit)
        self.assertEqual(stats["duplicate_ticks"],25)
        self.assertGreater(stats["legacy_stall_windows"],0)
        self.assertEqual(stats["outcome"],"complete")
        self.assertEqual(len(samples),5)
        self.assertEqual([s["timestamp"] for s in self.sim.states], [i*10**9 for i in range(6)])
        self.assertEqual(self.sim.rpc.call_args.args,("simPause",True))

    def test_frequent_distinct_polls_are_not_stalls(self):
        self.sim._sample=Mock(side_effect=[obs(4*i,i*.004) for i in range(1,1251)])
        stats={}
        samples,hit=self.sim.follow(self.path,descent=True,tracking=stats)
        self.assertFalse(hit)
        self.assertEqual(len(samples),5)
        self.assertGreater(stats["legacy_stall_windows"],0)
        self.assertEqual(stats["duplicate_ticks"],0)

    def test_no_progress_or_contact_preserves_actual_samples(self):
        calls=iter([obs(1000,1),obs(2000,2),obs(2400,2.02,1),obs(3600,1.96,2),obs(4000,2.,3)])
        self.sim._sample=Mock(side_effect=calls)
        ep=[{"sensors":self.sim.last_sensors}]
        raw=json.loads(landing_loopback_text(3,4))
        with patch("aerodive.depth_landing.read_clearance",return_value=14.):
            reason,event=descend(self.sim,ep,raw,10,direct=True,measured=True)
        self.assertEqual(reason,"descent_stalled")
        self.assertFalse(self.sim.collision)
        self.assertFalse(verified_hover(event["controller"]))
        self.assertEqual(event["state_samples"],3)
        self.assertEqual(event["controller"]["segments"][0]["samples"],3)
        self.assertEqual(len(self.sim.states),4)
        self.assertEqual(trace([s["position"] for s in self.sim.states],[event],[0,0,0])["landing_net_down_m"],2.)

    def test_duplicate_tick_with_contact_ends_immediately(self):
        def contact(_):
            self.sim.collision=True
            return obs(0)
        self.sim._sample=Mock(side_effect=contact)
        stats={}
        samples,hit=self.sim.follow(self.path,descent=True,tracking=stats)
        self.assertTrue(hit)
        self.assertEqual(len(samples),1)
        self.assertEqual(stats["outcome"],"contact")
        self.assertEqual(len(self.sim.states),2)

    def test_no_clock_progress_raises_timeout_without_collision(self):
        self.sim._sample=Mock(return_value=obs(0))
        with patch("aerodive.descent_progress.time.monotonic",side_effect=[0.,.1,5.01]):
            with self.assertRaises(TimeoutError):
                self.sim.follow(self.path,descent=True,tracking={})
        self.assertFalse(self.sim.collision)
        self.assertEqual(self.sim.rpc.call_args.args,("simPause",True))
