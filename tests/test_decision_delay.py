"""The pause diagnostic must detect motion without touching the control state."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from aerodive.sim import vec

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    import check_decision_delay as audit


class DecisionDelayTests(unittest.TestCase):
    @staticmethod
    def state(stamp, x, speed):
        return dict(timestamp=stamp, kinematics_estimated=dict(
            position=vec([x,0,-8]), linear_velocity=vec([speed,0,0]),
            orientation=vec([0,0,0,1])))

    @patch.object(audit.time, "sleep")
    def test_paused_with_nonzero_velocity(self, sleep):
        sim=Mock()
        state=self.state(123,4,1)
        hit=dict(has_collided=False,time_stamp=0)
        sim.rpc.side_effect=[state,hit,state,hit]
        check=audit.dwell(sim,8.)
        sleep.assert_called_once_with(8.)
        self.assertEqual((check["clock_ns"],check["drift_m"],check["dv_mps"]), (0,0,0))
        self.assertFalse(check["hit_changed"])
        self.assertEqual([call.args[0] for call in sim.rpc.call_args_list],
                         ["getMultirotorState","simGetCollisionInfo"]*2)

    def test_detects_clock_motion_and_contact_change(self):
        sim=Mock()
        sim.rpc.side_effect=[self.state(123,4,1),dict(has_collided=False,time_stamp=0),
                             self.state(1000000123,4.75,0),dict(has_collided=True,time_stamp=15)]
        check=audit.dwell(sim,0)
        self.assertEqual((check["clock_ns"],check["drift_m"],check["dv_mps"]),
                         (1000000000,.75,1))
        self.assertTrue(check["hit_changed"])
