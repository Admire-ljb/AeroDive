import math
import unittest
from unittest.mock import Mock, patch

from aerodive.recovery import brake, check_after_move, disturbed, tilt


def state(deg=0, speed=0, omega=0, tick=0, pos=(0,0,-20)):
    a=math.radians(deg)/2
    return dict(position=list(pos),timestamp=tick*100000000,orientation=[math.sin(a),0,0,math.cos(a)],
                linear_velocity=[0,0,speed],angular_velocity=[omega,0,0])


class RecoveryTests(unittest.TestCase):
    def test_trigger_and_bypass(self):
        self.assertAlmostEqual(tilt(state(52.24)),52.24)
        self.assertTrue(disturbed(state(52)))
        self.assertTrue(disturbed(state(0,5.18)))
        sim=Mock(collision=False,last_sensors={"state":state(10,1)})
        self.assertIsNone(check_after_move(sim,[],{}))
        sim.rpc.assert_not_called()
        sim.collision=True
        self.assertEqual(check_after_move(sim,[],{}),"collision")

    def run_brake(self, final=None, depth=11., samples=None, collision=False):
        first=state(52,5)
        sim=Mock(port=41694,collision=collision,last_sensors={"state":first},states=[first])
        sim._state.side_effect=samples or [state(tick=i) for i in range(1,4)]
        sim._sample.return_value={"state":final or state(tick=4)}
        with patch("aerodive.recovery._Brake") as rpc, patch("aerodive.recovery.read_clearance",
                                                             return_value=depth) as reads:
            rpc.return_value.done=False
            _,meta,reason=brake(sim)
            rpc.return_value.start.assert_called_once()
        self.assertEqual(len(sim.states),2)
        self.assertEqual(sim.rpc.call_args.args,("simPause",True))
        self.assertEqual(sim.rpc.call_count,2)
        return meta,reason,reads.call_count

    def test_success_and_invalid_clearance(self):
        meta,reason,reads=self.run_brake()
        self.assertTrue(meta["settled"])
        self.assertEqual((reason,reads),(None,1))
        self.assertEqual(self.run_brake(depth=None)[1:],("clearance_unavailable",2))

    def test_failure_limits(self):
        for final in (state(28),state(0,.5),state(0,0,.6),state(pos=(6,0,-20)),
                      state(pos=(0,0,-13)),state(tick=60)):
            self.assertEqual(self.run_brake(final)[1:],("attitude_unstable",0))
        self.assertEqual(self.run_brake(collision=True)[1:],("collision",0))
        self.assertEqual(self.run_brake(samples=[state(tick=1),state(tick=1),state(tick=2),
                                                state(tick=60)])[1:],("attitude_unstable",0))

    def test_exception_restores_pause(self):
        sim=Mock(last_sensors={"state":state()})
        sim._state.side_effect=OSError("stream interrupted")
        with patch("aerodive.recovery._Brake"), self.assertRaises(OSError):
            brake(sim)
        self.assertEqual(sim.rpc.call_args.args,("simPause",True))
