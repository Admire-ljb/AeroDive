import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from aerodive.bridge import heading_plan, parse, pixels
from aerodive.sim import destination, wrap
from aerodive.travel import export, load, score, split_ids, summary


def path(*xs):
    return [{"position": [x, 0, 0]} for x in xs]


class Tests(unittest.TestCase):
    def test_commands(self):
        self.assertEqual(parse("move(-3,2,1.5)"), ("move", [-3, 2, 1.5]))
        self.assertEqual(parse("turn(-180)"), ("turn", [-180]))
        self.assertEqual(parse(" stop() "), ("stop", []))

    def test_reject_bad_input(self):
        for text in ["turn(1);stop()", "move(True,0,0)", "move(18,18,18)", "turn(1e400)",
                     "__import__('os')", "x.stop()", "turn(x=0)", "move(0,0,0)", "turn(1+2)",
                     "move(1,2,open('file'))", "stop", "turn(181)", "turn('4')", "state(1)"]:
            with self.subTest(text=text), self.assertRaises((SyntaxError, ValueError)):
                parse(text)

    def test_pose(self):
        state = dict(position=[0, 0, 0], orientation=[0, 0, math.sqrt(.5), math.sqrt(.5)])
        xyz = destination(state, 4, 2, 3)
        self.assertLess(math.dist(xyz, [-2, 4, -3]), 1e-6)
        self.assertEqual(wrap(270), -90)

    def test_color_frame(self):
        data = pixels(Image.new("RGB", (256, 256), (255, 0, 0)))
        self.assertEqual(len(data), 2764800)
        self.assertEqual(data[:3], bytes(3))
        self.assertEqual(data[3*280:3*281], bytes([255, 0, 0]))

    def test_heading(self):
        actions = heading_plan("at a yaw angle of 252.0 degrees")
        self.assertEqual(actions[0], "turn(-108.00)")
        self.assertEqual(actions[-1], "stop()")
        for command in actions:
            parse(command)

    def test_metrics_and_export(self):
        task = SimpleNamespace(reference=path(0, 120), position=[115, 0, 0], seq="episode", folder="/original")
        s = score(task, path(0, 125, 100), "stop")
        self.assertTrue(s["success"])
        self.assertAlmostEqual(s["spl"], 100/150)
        self.assertEqual(s["ne_m"], 20)
        other = score(task, path(0, 113, 80), "collision")
        self.assertTrue(other["oracle"])
        self.assertFalse(other["success"])
        self.assertEqual(summary([s, other])["SR_pct"], 50)
        self.assertEqual(summary([s, other])["OSR_pct"], 100)
        with tempfile.TemporaryDirectory() as tmp:
            export(task, path(0, 113, 80), other, Path(tmp))
            folder = Path(tmp)/"predictions/oracle_episode"
            self.assertEqual(load(folder/"ori_info.json")["ori_traj_dir"], "/original")
            self.assertEqual(load(folder/"log/000002.json")["sensors"]["state"]["position"][0], 80)

    def test_stop_and_boundary(self):
        task = SimpleNamespace(reference=path(0, 10), position=[30, 0, 0], seq="short")
        self.assertEqual(score(task, path(0, 10), "stop")["spl"], 0)
        self.assertTrue(score(task, path(0, 10), "stop")["success"])
        self.assertFalse(score(task, path(0, 10), "turn_limit")["success"])
        self.assertFalse(score(task, path(0, 10), "turn_limit")["oracle"])

    def test_pinned_splits(self):
        seen = split_ids("TropicalIsland", "seen")
        unseen = split_ids("TropicalIsland", "unseen")
        self.assertEqual((len(seen), len(unseen)), (165, 266))
        self.assertFalse(set(seen) & set(unseen))
        self.assertTrue(seen[0].startswith("002420"))
        self.assertTrue(unseen[0].startswith("003bcd"))


if __name__ == "__main__":
    unittest.main()
