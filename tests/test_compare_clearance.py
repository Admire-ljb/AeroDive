"""Offline checks for paired map reports and decisions rejected before execution."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aerodive.profiles import (BASELINE, REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS,
                               CLEARANCE_MAPS, MAP_CASES, LANDING_PROTOCOLS)
from aerodive.travel import save
from scripts import compare_landing as report


def blocked(stage="landing", **fields):
    return dict(dict(stage=stage, predict_done=False, replan_reason="low clearance",
                     state_samples=0, world_waypoints=[]), **fields)


class ClearanceComparisonTests(unittest.TestCase):
    def test_rejected_proposals_leave_landing_origin_and_pose_index_unchanged(self):
        points = [[x,0,0] for x in range(6)] + [[5,0,3]]
        events = [blocked(), dict(stage="cruise",predict_done=False), blocked("cruise"),
                  dict(stage="landing",predict_done=False,waypoint=[0,0,1,5],
                       trajectory=[[0,0,z] for z in range(1,8)],state_samples=1,
                       controller=dict(mode="direct",outcome="hover",segments=[{}])),
                  dict(predict_done=True)]
        result = report.trace(points, events, [5,0,7])
        self.assertEqual(result["replans"], 2)
        self.assertEqual(result["decisions"], 5)
        self.assertEqual(result["first_landing_xy_m"], 0)
        self.assertEqual(result["landing_moves"], 1)
        self.assertEqual(result["landing_net_down_m"], 3)
        self.assertEqual(result["depth_hovers"], 1)
        self.assertEqual(result["final_m"], 4)
        old = report.trace(points, [events[i] for i in (1,3,4)], [5,0,7])
        self.assertEqual(old["replans"], 0)
        self.assertEqual(result, dict(old, decisions=5, replans=2))

    def test_contradictory_or_empty_replans_are_rejected(self):
        for fields in (dict(state_samples=1), dict(world_waypoints=[[0,0,1]]),
                       dict(predict_done=True), dict(controller={}),
                       dict(replan_reason=" "), dict(replan_reason=True)):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError,"replan"):
                report.trace([[0,0,0]], [blocked(**fields)], [1,0,0])

    def test_clearance_pilot_matches_three_prior_profiles_without_changing_old_pairs(self):
        versions = [REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS]
        manifest = [dict(scene=scene, split=split, offset=offset, id=f"case-{i}")
                    for i,(scene,split,offset) in enumerate(MAP_CASES)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(report, "ROOT", Path(tmp)), \
                patch.object(report, "run_folder", side_effect=lambda p: Path(tmp)/p), \
                patch.object(report.Task, "read", return_value=SimpleNamespace(position=[5,0,0])):
            (Path(tmp)/BASELINE).mkdir()
            save(Path(tmp)/BASELINE/"manifest.json", list(reversed(manifest)))
            for profile in versions:
                root = Path(tmp)/profile
                (root/"records").mkdir(parents=True)
                save(root/"run.json", dict(profile=profile, axes="launch_frd", use_gt=False,
                     always_help=False, landing_protocol=LANDING_PROTOCOLS[profile]))
                for row in manifest:
                    seq = row["id"]
                    folder = root/"sessions"/seq
                    folder.mkdir(parents=True)
                    save(folder/"trajectory.json", [dict(position=[0,0,0])])
                    event = blocked("cruise") if profile == CLEARANCE_MAPS else dict(predict_done=True)
                    event["termination"] = "waypoint_limit"
                    (folder/"events.jsonl").write_text(json.dumps(event), encoding="utf8")
                    result = dict(closest_m=5,distance_to_object_m=5,termination="waypoint_limit",
                                  success=False,oracle=False,ne_m=5)
                    save(root/"records"/(seq+".json"), dict(id=seq,profile=profile,run=profile,result=result))
            for i,pilot in enumerate(versions, 1):
                records = list(report.compare(pilot))
                self.assertEqual([(r["id"],r["profile"],r["replans"]) for r in records],
                                 [(m["id"],p,int(p==CLEARANCE_MAPS)) for m in manifest for p in versions[:i]])
