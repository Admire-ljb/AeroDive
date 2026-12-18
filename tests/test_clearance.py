"""V3.7 vetoes only. No route, detector, or reference trajectory in the guard."""
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from aerodive import clearance, skydive_only as policy
from aerodive.profiles import CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS
from aerodive.altitude import CruiseAltitude, LIMIT_M, BIAS_M
from aerodive.travel_session import interact


def move(x=1., z=0.):
    return dict(stage="cruise",predict_done=False,waypoint=[x,0,z,5],
                trajectory=[[i*x,0,i*z] for i in range(1,8)])


LAND = json.loads(policy.landing_loopback_text(3,4))
STOP = dict(predict_done=True)


class ClearanceTests(unittest.TestCase):
    def test_all_points_and_short_escape(self):
        self.assertIsNone(clearance.rejection(move(0,-1),.8,0))
        self.assertIsNone(clearance.rejection(move(),6.,.9))
        self.assertEqual(clearance.rejection(move(),5.9,0),"low_path")
        self.assertIsNone(clearance.rejection(move(),5.63,.99,airborne=True))
        self.assertEqual(clearance.rejection(move(),4.9,.99,airborne=True),"low_path")
        self.assertEqual(clearance.rejection(move(1,.01),5.63,.99,airborne=True),"low_path")
        self.assertIsNone(clearance.rejection(move(.25),4.2,0))
        self.assertEqual(clearance.rejection(move(.25),3.2,0),"low_path")
        path=move()
        path["trajectory"][-1][2]=1.1
        self.assertEqual(clearance.rejection(path,7.,0),"low_path")
        path=move(0,-1)
        path["trajectory"][0][2]=.2
        self.assertEqual(clearance.rejection(path,2.,0),"low_path")

    def test_prevent_low_braking_but_allow_verified_stationary_hover(self):
        for h,v in [(3.15781,.64),(3.41,.64),(4.9,.25),(2.99,0)]:
            self.assertEqual(clearance.rejection(LAND,h,v),"unsafe_brake")
        self.assertIsNone(clearance.rejection(LAND,3.9,.0))
        self.assertIsNone(clearance.rejection(LAND,24.,.99))
        self.assertIsNone(clearance.rejection(STOP,None,0))

    def test_history_prioritizes_loss_and_ignores_vertical_movement(self):
        self.assertTrue(policy.CLEARANCE_CONTEXT.startswith(policy.SCENE_CONTEXT))
        self.assertNotIn("Prefer level flight",policy.CLEARANCE_CONTEXT)
        self.assertIn("fallen",policy.history_hint([[i,0,.1*i] for i in range(6)]))
        self.assertEqual(policy.history_hint([[0,0,-i] for i in range(20)]),"")
        self.assertEqual(policy.history_hint([[i,0,0] for i in range(20)]),"")
        repeated=[[i%12,0,0] for i in range(16)]
        self.assertIn("Repeated", policy.history_hint(repeated))
        # Typical tracking loss at altitude must not mask a repeated search.
        high=[[i%12,0,-30+.1*i] for i in range(30)]
        reminders={}
        self.assertIn("Repeated",policy.history_hint(high[:16],reminders))
        self.assertFalse(policy.history_hint(high[:25],reminders))
        self.assertIn("Repeated",policy.history_hint(high[:26],reminders))
        self.assertIn("fallen",policy.history_hint([[i,0,.1*i] for i in range(30)],reminders))
        self.assertEqual(reminders,{"repeat":26,"loss":30})

    def simulate(self, commands, initial=2., speed=0., unresolved=False, profile=CLEARANCE_MAPS):
        def obs(pos,velocity=0.):
            state=dict(position=list(pos),linear_velocity=[velocity,0,0],orientation=[0,0,0,1])
            return dict(sensors=dict(state=state),rgb=[],instruction="Find a vehicle.")
        episodes=[obs([0,0,-initial],speed)]
        sim=Mock(collision=False)
        sim.states=episodes
        sim.last_sensors=episodes[0]["sensors"]
        def follow(points,**kw):
            if "tracking" in kw:
                kw["tracking"].update(outcome="complete")
            samples=[obs(p) for p in points[:5]]
            sim.last_sensors=samples[-1]["sensors"]
            return samples,False
        sim.follow.side_effect=follow
        # A completed vertical approach still ends in the normal V3.4 hold.
        sim.hold.side_effect=lambda: (obs(sim.last_sensors["state"]["position"]),True)
        depth=lambda sim:None if unresolved else -sim.last_sensors["state"]["position"][2]
        args=SimpleNamespace(profile=profile,policy="skydive",turns=200,seconds=7200)
        feed=Mock()
        decisions=Mock(side_effect=[(feed,str(i),dict(c,step=i),i,0)
                                    for i,c in enumerate(commands,1)])
        with tempfile.TemporaryDirectory() as tmp, patch("aerodive.travel_session.mosaic"), \
                patch("aerodive.travel_session.decision_link",return_value=nullcontext(decisions)), \
                patch("aerodive.travel_session.score",return_value=dict(success=False,oracle=False)), \
                patch("aerodive.depth_landing.read_clearance",side_effect=depth), \
                patch("aerodive.clearance.read_clearance",side_effect=depth) as reads:
            # The test goal lies on a vetoed path and must not yield oracle credit.
            result=interact(SimpleNamespace(position=[29,0,-initial]),Path(tmp),sim,episodes,None,args)
            self.assertEqual(json.loads((Path(tmp)/"session.json").read_text())["context"],
                             {ALTITUDE_MAPS:policy.ALTITUDE_CONTEXT, RECOVERY_MAPS:policy.RECOVERY_CONTEXT,
                              COLOR_MAPS:policy.RECOVERY_CONTEXT, DESCENT_MAPS:policy.IDENTITY_CONTEXT,
                              CLEARANCE_MAPS:policy.CLEARANCE_CONTEXT}[profile])
            events=[json.loads(x) for x in (Path(tmp)/"events.jsonl").read_text().splitlines()]
        return sim,events,result,reads.call_count

    def test_level_hold_and_direct_landing(self):
        sim,events,_,_=self.simulate([move(),move(0,-1),move(),LAND,STOP],profile=ALTITUDE_MAPS)
        blocked,climb,cruise,land,stop=events
        self.assertEqual(blocked["world_waypoints"],[])
        self.assertNotIn("altitude",blocked)
        self.assertEqual(climb["altitude"]["target_m"],5.)
        self.assertIn("Selected height 5.0",cruise["observation"]["refined_prompt"])
        self.assertNotIn("preflight",cruise["observation"])
        self.assertEqual(cruise["trajectory"],move()["trajectory"])
        self.assertLess(cruise["fifth_point_error_m"],1e-5)
        self.assertAlmostEqual(cruise["world_waypoints"][4][2],-7-BIAS_M)
        self.assertEqual(land["controller"]["outcome"],"hover")
        self.assertIsNone(land["altitude"]["target_m"])
        self.assertEqual(stop["termination"],"stop")
        self.assertEqual(sim.follow.call_count,3)

    def test_recovery_profile_preserves_tracking_and_landing(self):
        _,v38,_,_=self.simulate([move(0,-1),move(),LAND,STOP],profile=ALTITUDE_MAPS)
        _,v39,_,_=self.simulate([move(0,-1),move(),LAND,STOP],profile=RECOVERY_MAPS)
        for old,new in zip(v38,v39):
            for key in ("controller","world_waypoints","altitude","termination"):
                self.assertEqual(old.get(key),new.get(key))
            self.assertNotIn("recovery",new)
        self.assertIn("shadows",v39[2]["observation"]["refined_prompt"])
        self.assertIn("close object",v39[3]["observation"]["refined_prompt"])

    def test_color_variant_keeps_v39_prompts_and_actions(self):
        commands = [move(), move(0,-1), move(), LAND, STOP]
        def run(profile):
            _,events,result,_ = self.simulate(commands, profile=profile)
            for event in events:
                del event["elapsed_s"]
            return events,result
        self.assertEqual(run(RECOVERY_MAPS),run(COLOR_MAPS))

    def test_identity_prompt_keeps_color_control_and_final_check(self):
        commands=[move(0,-1),move(),LAND,STOP]
        _,old,_,_=self.simulate(commands,profile=COLOR_MAPS)
        _,new,_,_=self.simulate(commands,profile=DESCENT_MAPS)
        for a,b in zip(old,new):
            for name in ("altitude","world_waypoints","termination","preflight"):
                self.assertEqual(a.get(name),b.get(name))
        self.assertIn("two independent spatial clues",policy.IDENTITY_CONTEXT)
        self.assertIn("placement",new[2]["observation"]["refined_prompt"])
        self.assertIn("same-colour lookalike",new[3]["observation"]["refined_prompt"])
        self.assertEqual(new[2]["controller"]["segments"][0]["tracking"]["outcome"],"complete")
        self.assertEqual(new[3]["termination"],"stop")

    def test_stabilizing_cannot_authorize_stop(self):
        def brake(sim):
            return dict(sensors=sim.last_sensors,rgb=[],instruction="Find a vehicle."),dict(settled=True),None
        with patch("aerodive.recovery.disturbed",return_value=True), \
                patch("aerodive.recovery.brake",side_effect=brake):
            _,events,_,_=self.simulate([move(0,-1),STOP,STOP],profile=RECOVERY_MAPS)
        self.assertEqual(events[0]["state_samples"],6)
        self.assertEqual(len(events[0]["world_waypoints"]),7)
        self.assertNotIn("controller",events[0])
        self.assertIn("Emergency braking",events[1]["observation"]["refined_prompt"])
        self.assertEqual(events[-1]["termination"],"incomplete_descent")

    def test_only_explicitly_level_segments_are_held(self):
        def obs(z):
            return {"sensors":{"state":{"position":[0,0,z]}}}
        hold=CruiseAltitude()
        ep=[obs(20)]
        up=move(0,-1)
        self.assertEqual(hold.plan(up,ep)[0],up["trajectory"])
        ep.append(obs(16))
        points,meta=hold.plan(move(),ep)
        self.assertEqual(meta["correction_m"],LIMIT_M)
        self.assertEqual([p[:2] for p in points],[p[:2] for p in move()["trajectory"]])
        self.assertEqual([p[2] for p in points[4:]],[-LIMIT_M]*3)
        self.assertEqual(hold.plan(move(.25),ep)[1]["correction_m"],0)
        ep.append(obs(14.4))
        self.assertEqual(hold.plan(move(),ep)[1]["correction_m"],0)
        ep.append(obs(18))
        self.assertEqual(hold.plan(move(),ep)[1]["mode"],"released")
        self.assertIsNone(hold.target_m)
        for cmd in (move(0,0),dict(move(),stage="take off"),move(.9,.1)):
            self.assertEqual(hold.plan(cmd,ep)[0],cmd["trajectory"])
        tail=move()
        tail["trajectory"][6][2]=.01
        self.assertEqual(hold.plan(tail,ep)[1]["mode"],"explicit")
        self.assertIsNone(CruiseAltitude().target_m)

    def test_veto_remains_paused_then_model_climbs_and_lands(self):
        sim,events,_,_=self.simulate([move(),move(0,-1),LAND,STOP])
        blocked,climb,landing,stop=events
        self.assertEqual(blocked["replan_reason"],"low_path")
        self.assertEqual(blocked["state_samples"],0)
        self.assertEqual(blocked["world_waypoints"],[])
        self.assertNotIn("controller",blocked)
        self.assertIn("Action rejected",climb["observation"]["refined_prompt"])
        for k in ("history_waypoint","stage","prompt","orientation"):
            self.assertEqual(climb["observation"][k],blocked["observation"][k])
        self.assertNotIn("preflight",climb["observation"])
        self.assertEqual(climb["trajectory"],move(0,-1)["trajectory"])
        self.assertEqual(landing["controller"]["outcome"],"hover")
        self.assertEqual(stop["termination"],"stop")
        self.assertEqual(sim.follow.call_count,2)
        sim.hold.assert_called_once_with()

    def test_low_brake_is_not_a_hover_or_stop(self):
        sim,events,_,_=self.simulate([LAND,STOP,STOP],3.16,.64)
        self.assertEqual(events[0]["replan_reason"],"unsafe_brake")
        self.assertTrue(events[1]["stop_rejected"])
        self.assertEqual(events[-1]["termination"],"incomplete_descent")
        sim.hold.assert_not_called()
        sim.follow.assert_not_called()

    def test_stationary_and_invalid_depth(self):
        _,events,_,_=self.simulate([LAND,STOP],3.9)
        self.assertEqual(events[-1]["termination"],"stop")
        sim,events,_,reads=self.simulate([move()],unresolved=True)
        self.assertEqual(events[-1]["termination"],"clearance_unavailable")
        self.assertEqual(reads,2)
        sim.follow.assert_not_called()

    def test_veto_budget_never_adds_oracle_waypoints(self):
        sim,events,result,_=self.simulate([move(5)]*3)
        self.assertFalse(result["oracle"])
        self.assertEqual(events[-1]["termination"],"clearance_limit")
        sim.follow.assert_not_called()
