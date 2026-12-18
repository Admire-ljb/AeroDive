"""Offline checks of batch isolation and preflight authentication failures."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from aerodive.profiles import (BASELINE, V2, TRAVEL, SOLO, LANDING, LANDING_V2, DEPTH, VERIFY, PROBE,
                               DIRECT, REACQUIRE, REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS, MAP_CASES, LANDING_PROTOCOLS, RUN_PROFILES, PROFILES,
                               PILOT_CASES, budget, run_folder, evaluation_rows)
from aerodive.profiles import ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS
from aerodive.travel import load, save

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]/"scripts"), *sys.path]):
    import full_eval as batch


class Profiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        patcher = patch.object(batch, "run_folder", side_effect=lambda p: self.root/run_folder(p).name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.out = batch.run_folder(V2)
        self.args = SimpleNamespace(profile=V2, collect_only=False, after=None)
        self.row = dict(id="ep1", scene="TropicalIsland", split="seen", offset=0)

    def test_legacy_run_and_records_cannot_enter_v2(self):
        self.assertNotEqual(run_folder(BASELINE), run_folder(V2))
        self.assertEqual((batch.PORTS[BASELINE], batch.PORTS[V2]), (41561, 41562))
        folder = self.root/"old-run"
        session = folder/"sessions"/"ep1"
        session.mkdir(parents=True)
        save(folder/"run.json", dict(policy="skydive", split="seen", scene="TropicalIsland",
                                     ids=["ep1"], turns=32, seconds=240))
        save(session/"result.json", dict(id="ep1", success=False, oracle=False))
        with self.assertRaisesRegex(ValueError, "configuration mismatch"):
            batch.adopt(folder, self.row, {}, V2)
        batch.adopt(folder, self.row, {}, BASELINE)  # valid legacy metadata, no predictions yet
        (self.out/"records").mkdir(parents=True)
        save(self.out/"records"/"ep1.json", self.row)
        with self.assertRaisesRegex(ValueError, "mixed profiles"):
            batch.worker(self.args, [self.row])

    def test_solo_launch_and_budget(self):
        self.assertIn(SOLO, PROFILES)
        self.assertEqual(SOLO, "skydive-only")
        self.assertEqual(run_folder(SOLO).name, "full-skydive-only-launch")
        self.assertEqual(len(set(map(run_folder, PROFILES))), len(PROFILES))
        self.assertEqual(set(batch.PORTS), set(RUN_PROFILES))
        self.assertEqual(len(set(batch.PORTS.values())), len(RUN_PROFILES))
        self.assertNotIn(PROBE, RUN_PROFILES)
        self.assertIn(PROBE, PROFILES)
        with self.assertRaisesRegex(ValueError, "not a runnable profile"):
            batch.worker(SimpleNamespace(profile=PROBE), [])
        self.assertEqual(budget(SOLO), budget(TRAVEL))
        self.assertEqual(budget(SOLO), (200, 7200))
        with patch.object(batch, "ROOT", self.root), patch("builtins.print"), \
                patch.object(batch.socket, "socket"), patch.object(batch.socket, "create_connection"), \
                patch.object(batch.time, "sleep"), patch.object(batch.subprocess, "Popen") as launch:
            launch.return_value.poll.return_value = None
            batch.launch(self.row["scene"], SOLO)
        self.assertTrue((self.root/"logs"/f"TropicalIsland.{SOLO}.ue.log").is_file())
        cmd = launch.call_args.args[0]
        self.assertTrue(launch.call_args.kwargs["start_new_session"])
        self.assertEqual(cmd[cmd.index("--port")+1], "41566")
        self.assertEqual(cmd[cmd.index("--clock")+1], "10")

    def test_collect_preserves_scored_pilot_without_starting_flights(self):
        self.args.profile = DESCENT_MAPS
        self.args.collect_only = True
        out = batch.run_folder(DESCENT_MAPS)
        rows = [dict(id=str(i), scene=scene, split=split, offset=offset)
                for i, (scene, split, offset) in enumerate(MAP_CASES)]
        with patch.object(batch, "ROOT", self.root), patch.object(batch, "launch") as launch:
            batch.worker(self.args, rows)
            self.assertEqual(load(out/"manifest.json"), rows)
            self.assertEqual(load(out/"progress.json")["overall"]["completed"], 0)
            for row in rows:
                folder = self.root/row["id"]
                folder.mkdir()
                save(folder/"run.json", dict(axes="launch_frd", landing_protocol=LANDING_PROTOCOLS[DESCENT_MAPS]))
                save(out/"records"/(row["id"]+".json"), dict(row, profile=DESCENT_MAPS, run=folder.name))
            scored = dict(profile=DESCENT_MAPS, status="complete", updated="original score time")
            save(out/"progress.json", scored)
            batch.worker(self.args, rows)
            self.assertEqual(load(out/"progress.json"), scored)
            launch.assert_not_called()

    def test_reacquire_cross_map_batch_is_separate_and_bounded(self):
        rows = [dict(id=f"{s}-{t}-{i}", scene=s, split=t, offset=i)
                for s in ["TropicalIsland", *(a[0] for a in MAP_CASES)]
                for t in ("seen", "unseen") for i in range(4)]
        selected = evaluation_rows(REACQUIRE_MAPS, reversed(rows))
        self.assertEqual(evaluation_rows(CONTEXT_MAPS, rows), selected)
        self.assertEqual(budget(CONTEXT_MAPS), budget(REACQUIRE_MAPS))
        self.assertNotEqual(run_folder(CONTEXT_MAPS), run_folder(REACQUIRE_MAPS))
        self.assertNotEqual(LANDING_PROTOCOLS[CONTEXT_MAPS], LANDING_PROTOCOLS[REACQUIRE_MAPS])
        self.assertEqual(evaluation_rows(SEARCH_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(SEARCH_MAPS), budget(REACQUIRE_MAPS))
        self.assertEqual(evaluation_rows(CLEARANCE_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(CLEARANCE_MAPS), budget(REACQUIRE_MAPS))
        self.assertEqual(evaluation_rows(ALTITUDE_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(ALTITUDE_MAPS), budget(REACQUIRE_MAPS))
        self.assertEqual(evaluation_rows(RECOVERY_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(RECOVERY_MAPS), budget(REACQUIRE_MAPS))
        self.assertEqual(evaluation_rows(COLOR_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(COLOR_MAPS), budget(RECOVERY_MAPS))
        self.assertEqual(evaluation_rows(DESCENT_MAPS, reversed(rows)), selected)
        self.assertEqual(budget(DESCENT_MAPS), budget(COLOR_MAPS))
        maps = (REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS)
        self.assertEqual(len({run_folder(p) for p in maps}), len(maps))
        self.assertEqual(len({LANDING_PROTOCOLS[p] for p in maps}), len(maps))
        self.assertEqual(len({batch.scene_port(r["scene"], p)
                              for r in selected for p in maps}), len(maps)*5)
        self.assertEqual(len(selected), 5)
        self.assertEqual(len({r["scene"] for r in selected}), 5)
        self.assertTrue(all(r["scene"] != "TropicalIsland" and r["offset"] == 0 for r in selected))
        self.assertEqual(sum(r["split"] == "seen" for r in selected), 3)
        self.assertEqual(budget(REACQUIRE_MAPS), budget(REACQUIRE))
        self.assertEqual(LANDING_PROTOCOLS[REACQUIRE_MAPS], LANDING_PROTOCOLS[REACQUIRE])
        self.assertNotEqual(run_folder(REACQUIRE_MAPS), run_folder(REACQUIRE))
        self.assertEqual(len({batch.scene_port(r["scene"], REACQUIRE_MAPS) for r in selected}), 5)
        with self.assertRaises(ValueError):
            batch.scene_port("TropicalIsland", REACQUIRE_MAPS)

    def test_landing_is_limited_to_five_even_with_a_full_manifest(self):
        rows = [dict(id=f"{s}-{i}", scene="TropicalIsland", split=s, offset=i)
                for s in ("seen", "unseen") for i in range(10)]
        rows.append(dict(self.row, scene="Other"))
        pilot = evaluation_rows(LANDING, list(reversed(rows)))
        self.assertEqual(len(pilot), 5)
        self.assertEqual(evaluation_rows(LANDING_V2, rows), pilot)
        self.assertEqual(evaluation_rows(VERIFY, rows), pilot)
        self.assertEqual(evaluation_rows(PROBE, rows), pilot)
        self.assertEqual(evaluation_rows(DIRECT, rows), pilot)
        self.assertEqual(evaluation_rows(REACQUIRE, rows), pilot)
        self.assertEqual(budget(REACQUIRE), budget(DIRECT))
        self.assertEqual(budget(DIRECT), budget(VERIFY))
        self.assertEqual(budget(PROBE), budget(VERIFY))
        self.assertEqual(evaluation_rows(DEPTH, rows), pilot)
        self.assertEqual(budget(VERIFY), budget(DEPTH))
        self.assertNotEqual(run_folder(VERIFY), run_folder(DEPTH))
        self.assertNotEqual(run_folder(LANDING_V2), run_folder(LANDING))
        self.assertEqual([r["id"] for r in pilot], ["seen-0","unseen-0","seen-1","unseen-1","seen-2"])
        self.assertEqual(evaluation_rows(SOLO, rows), rows)
        self.assertEqual(budget(LANDING), budget(SOLO))
        self.assertNotEqual(run_folder(LANDING), run_folder(SOLO))
        args = SimpleNamespace(profile=LANDING, collect_only=False, after=None)
        with patch.object(batch, "ready", return_value=True), patch.object(batch, "launch"), \
                patch.object(batch, "stop_group"), patch.object(batch.traceback, "print_exc"), \
                patch.object(batch.shutil, "disk_usage", return_value=SimpleNamespace(free=100*1024**3)), \
                patch.object(batch, "evaluate", side_effect=RuntimeError("disconnect")) as call_eval:
            batch.worker(args, rows)
        call_eval.assert_called_once()
        out = batch.run_folder(LANDING)
        self.assertEqual(load(out/"manifest.json"), pilot)
        self.assertEqual(load(out/"progress.json")["status"], "incomplete")
        self.assertEqual(load(out/"progress.json")["overall"]["total"], len(PILOT_CASES))

    def test_cleanup_checks_descendants_even_if_launcher_has_exited(self):
        child = Mock(pid=12345, _aerodive_pgid=12345, **{"poll.return_value": 0})
        with patch.object(batch.Path, "exists", return_value=False), \
                patch.object(batch.os, "killpg", create=True) as kill, \
                patch.object(batch.signal, "SIGKILL", 9, create=True), \
                patch.object(batch.time, "sleep") as sleep:
            # Launcher is gone. One descendant stays alive for an extra poll.
            kill.side_effect = [None, None, None, ProcessLookupError()]
            batch.stop_group(child)
            batch.stop_group(child)
        self.assertEqual(kill.call_args_list, [call(child.pid, 0), call(child.pid, batch.signal.SIGTERM),
                                              call(child.pid, 0), call(child.pid, 0)])
        sleep.assert_called_once()
        child.wait.assert_called_once()

    def test_cleanup_escalates_only_if_group_still_alive(self):
        child = Mock(pid=12345, _aerodive_pgid=12345)
        with patch.object(batch, "group_alive", side_effect=[True, True, True, False]), \
                patch.object(batch.os, "killpg", create=True) as kill, \
                patch.object(batch.signal, "SIGKILL", 9, create=True), \
                patch.object(batch.time, "monotonic", side_effect=[0, 19, 19]):
            batch.stop_group(child)
        self.assertEqual(kill.call_args_list, [call(child.pid, batch.signal.SIGTERM), call(child.pid, 9)])

    def test_cleanup_never_signals_unmanaged_or_reused_pid(self):
        child = Mock(pid=12345, _aerodive_pgid=12345, **{"poll.return_value": 0})
        with patch.object(batch.Path, "exists", return_value=True), \
                patch.object(batch.signal, "SIGKILL", 9, create=True), \
                patch.object(batch.os, "killpg", create=True) as kill:
            batch.stop_group(SimpleNamespace(pid=56789))
            batch.stop_group(child)
        kill.assert_not_called()

    def test_solo_rejects_mixed_or_unverified_decision_sources(self):
        folder = self.root/"attempt"
        session = folder/"sessions"/"ep1"
        session.mkdir(parents=True)
        save(session/"result.json", dict(id="ep1", success=False, oracle=False))
        meta = dict(profile=SOLO, policy="skydive", split="seen", scene="TropicalIsland",
                    ids=["ep1"], turns=200, seconds=7200, decision_source="skydive",
                    always_help=False, use_gt=False, axes="launch_frd")
        save(folder/"run.json", meta)
        batch.adopt(folder, self.row, {}, SOLO)  # validated, still waiting for predictions
        for field, value in (("decision_source", "dino"), ("always_help", True), ("use_gt", True),
                             ("use_gt", 0), ("profile", TRAVEL), ("turns", 32),
                             ("axes", "instruction_bearing")):
            for missing in (True, False):
                with self.subTest(field=field, missing=missing):
                    invalid = dict(meta, **{field: value})
                    if missing:
                        del invalid[field]
                    save(folder/"run.json", invalid)
                    with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                        batch.adopt(folder, self.row, {}, SOLO)

    def test_auth_block_retries_same_episode_without_spending_attempts(self):
        attempts, reports = [], []

        def reject(cmd, **kwargs):
            attempts.append(cmd)
            session = Path(cmd[cmd.index("--out")+1])/"sessions"/"ep1"
            session.mkdir(parents=True)
            code = 401 if len(attempts) == 1 else 403
            (session/"freefall.log").write_text(f"freefall: Skydive offer failed (HTTP {code} error)")
            return Mock(**{"wait.return_value": 1, "poll.return_value": 1})

        def backoff(stop, seconds):
            reports.append(load(self.out/"progress.json"))
            self.assertEqual(seconds, 1800)
            if len(reports) >= 2:
                stop.touch()

        with patch("builtins.print"), \
                patch.object(batch, "import_batches") as imports, \
                patch.object(batch, "release_initial_scene") as release, \
                patch.object(batch.shutil, "disk_usage", return_value=SimpleNamespace(free=100*1024**3)), \
                patch.object(batch, "ready", return_value=True), \
                patch.object(batch, "launch", return_value=None), \
                patch.object(batch, "stop_group"), \
                patch.object(batch.subprocess, "Popen", side_effect=reject), \
                patch.object(batch, "wait_for_retry", side_effect=backoff), \
                patch.object(batch.time, "sleep", side_effect=AssertionError("unexpected sleep")):
            batch.worker(self.args, [self.row, dict(self.row, id="ep2", offset=1)])
        imports.assert_not_called()
        release.assert_not_called()
        self.assertEqual([r["http_status"] for r in reports], [401, 403])
        for report, cmd in zip(reports, attempts):
            self.assertEqual(report["status"], "auth_blocked")
            self.assertEqual(report["active"]["id"], "ep1")
            self.assertEqual(report["profile"], V2)
            self.assertEqual(report["errors"], {})
            self.assertEqual(report["overall"]["completed"], 0)
            self.assertEqual(cmd[cmd.index("--profile")+1], V2)
            self.assertEqual(cmd[cmd.index("--port")+1], "41562")
        self.assertEqual(load(self.out/"progress.json")["status"], "paused")

    def test_only_offer_auth_failures_trigger_backoff(self):
        log = self.root/"freefall.log"
        log.write_text("other request HTTP 403\nSkydive offer failed (HTTP 500 error)")
        batch.check_offer(log)
        stop = self.root/"PAUSE"
        with patch.object(batch.time, "sleep", side_effect=lambda seconds: stop.touch()) as sleep:
            batch.wait_for_retry(stop, 1800)
        sleep.assert_called_once_with(5)
