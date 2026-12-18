"""Replace the TravelUAV MLLM waypoint head with a Skydive session."""
from contextlib import closing, contextmanager, ExitStack
import json
import math
import queue
import shutil
import time

from PIL import Image
from pyrualean.skydive.sim_pipe import SimPipe, send_feedback, send_instruction

from .bridge import Stream
from .profiles import (LANDING_PROTOCOLS, LANDING_V2, DEPTH_PROFILES, VERIFY, DIRECT_PROFILES, REACQUIRE_PROFILES,
                       CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS,
                       RUN_PROFILES, SOLO_PROFILES, budget)
from . import skydive_only
from .travel import save, score
from .travel_io import displacement, mosaic, parse_waypoint, prepare
from .travel_sim import CAMERAS, TravelSimulator


CONTEXT = """You are the high-level waypoint predictor in a TravelUAV simulation.
For each observation predict ONE local displacement to the fifth upcoming waypoint
(roughly five metres along the flight path). A separate trajectory controller
executes the plan. A separate detector handles termination.
Respond through computer.text with exactly one JSON array of FOUR finite numbers
[dx,dy,dz,distance_m]. The first three numbers form a direction which will be
normalized. The last is the nonnegative length of this displacement in metres.
Do not send positions, a series of points, commands, stop signals or prose.
Wait for the next observation in pyrua.result before predicting again.

The five square camera views are front, left, right across the top, then rear and
down across the bottom. They move with the drone. Ignore black margins.
Use the Stage, Previous displacement, Current position, Instruction and images.
Output directions and history_waypoint triples use the SAME fixed axes as Current
position. X follows the initial horizontal direction to the target, Y points to its
right, and Z is down (negative to ascend). The camera may face a different direction.
Previous displacement is normalized. Orientation is the change in pitch, roll and
yaw since the start, in radians. Each observation supersedes the previous one."""


def transmit_observation(pipe, observation, cid=None, *, step=None):
    # Keep the local target, reference, world-frame path, DINO inputs, and scores
    # out of transport packets. Large histories stay readable as streamed JSON.
    message = {k: observation[k] for k in (
        "prompt", "refined_prompt", "history_waypoint", "orientation", "stage")}
    if step is not None:
        message["step"] = step
    if cid is not None:
        message.update(type="pyrua.result", command_id=cid, succeeded=True, status="SUCCESS")
    text = json.dumps(message, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    send_instruction(pipe, text)


def acknowledge(pipe, cid, ok):
    pipe.event(dict(type="sim.result", command_id=cid, succeeded=ok))


def prediction(feed, seen, deadline, frame, *, step=None, check_descent=False):
    """Reject malformed or queued old actions without moving or advancing the task."""
    pipe = feed.pipe
    expires = min(deadline, time.monotonic()+60)
    reminder = ("Predict one JSON array [dx,dy,dz,distance_m] via computer.text." if step is None
                else f"Send one JSON decision for step {step} via computer.text. Include predict_done.")
    errors = 0
    while time.monotonic() < expires:
        try:
            packet = feed.mail.get(timeout=max(0, min(expires-time.monotonic(), 8)))
        except queue.Empty:
            if not pipe.loopback:
                send_instruction(pipe, reminder)
            continue
        if isinstance(packet, Exception):
            raise packet
        cid = packet["command_id"]
        if cid in seen:
            continue
        seen.add(cid)
        cmd = packet["command"]
        try:
            if packet.get("frame") is not None and packet["frame"] < frame:
                raise ValueError("wait for the latest observation")
            text = cmd.get("text") if cmd["type"] == "computer.text" else None
            raw = parse_waypoint(text) if step is None else skydive_only.parse_decision(text, step)
            if check_descent:
                skydive_only.validate_descent(raw)
        except ValueError as exc:
            acknowledge(pipe, cid, False)
            send_feedback(pipe, dict(type="pyrua.result", command_id=cid, succeeded=False, status="ERROR",
                                     error=f"{exc}. {reminder}"))
            errors += 1
            if errors >= 4:
                raise RuntimeError("four invalid Skydive waypoint replies") from exc
            continue
        return cid, raw
    raise TimeoutError("no valid Skydive waypoint before the deadline")


@contextmanager
def _channel(args, directory, image, segment):
    """One Freefall connection, with separate counters for any reconnects."""
    loopback = args.policy == "loopback"
    pipe = SimPipe(args.binary, loopback=loopback, timeout=args.seconds+30,
                   session_config=directory/"session.json", stderr_log=directory/"freefall.log")
    feed = None
    try:
        with pipe:
            feed = Stream(pipe, image, movie=None, render=Image.Image.tobytes)
            feed.reader.start()
            feed.writer.start()
            try:
                yield feed
            finally:
                feed.stop.set()
                feed.writer.join(timeout=3)
    finally:
        if feed is not None:
            stats = feed.stats()
            stats.update(segment=segment, returncode=pipe.process.poll())
            name = f"transport-{segment}.json" if segment else "transport.json"
            save(directory/name, stats)


@contextmanager
def decision_link(args, directory, deadline):
    """Only retry I/O while paused. AirSim motion is outside the retry boundary."""
    solo = args.profile in SOLO_PROFILES
    loopback = args.policy == "loopback"
    seen, segment, feed, cid = set(), 0, None, None
    with ExitStack() as stack:
        def request(step, observation, image):
            nonlocal feed, cid, segment
            while True:
                if feed is None:
                    # An offer rejection must reach the worker's authentication backoff.
                    feed = stack.enter_context(_channel(args, directory, image, segment))
                try:
                    if cid is not None:
                        feed.publish(image)
                    frame = feed.wait_encoded()
                    if cid is not None:
                        acknowledge(feed.pipe, cid, True)
                    transmit_observation(feed.pipe, observation, cid, step=step if solo else None)
                    if loopback:
                        text = (skydive_only.landing_loopback_text(step, args.turns)
                                if args.profile in LANDING_PROTOCOLS else
                                skydive_only.loopback_text(step, args.turns) if solo else
                                "[0,0,-1,5]" if step == 1 else "[1,0,0,5]")
                        command = dict(type="computer.text", text=text)
                        update = dict(op="ready", command_id=f"test-{step}", command=command)
                        feed.pipe.event(dict(type="computer.commands", batch_seq=step, updates=[update, update]))
                    cid, raw = prediction(feed, seen, deadline, frame, step=step if solo else None,
                                          check_descent=args.profile in (LANDING_V2, *DEPTH_PROFILES))
                    return feed, cid, raw, frame, segment
                except (EOFError, ConnectionError, TimeoutError) as exc:
                    if not solo or loopback or step == 1 or segment >= 2 or time.monotonic() >= deadline:
                        raise
                    # Preserve the accepted actions, pose, history and step. Only the
                    # new connection's command IDs and frame counter start over.
                    stack.__exit__(type(exc), exc, exc.__traceback__)
                    segment += 1
                    save(directory/f"reconnect-{segment}.json", dict(step=step, error=type(exc).__name__))
                    seen.clear()
                    feed, cid = None, None
        yield request


def export_episode(folder, task, episodes, result):
    """Match save_to_dataset_eval including the image cadence and IMU logs."""
    tag = "success_" if result["success"] else "oracle_" if result["oracle"] else ""
    path = folder/"predictions"/(tag+task.seq)
    (path/"log").mkdir(parents=True)
    save(path/"ori_info.json", {"ori_traj_dir": str(task.folder)})
    shutil.copyfile(task.folder/"object_description.json", path/"object_description.json")
    for i, obs in enumerate(episodes):
        save(path/"log"/f"{i:06d}.json", dict(frame=i, sensors=obs["sensors"]))
        if "rgb" not in obs:
            continue
        for j, camera in enumerate(CAMERAS):
            name = camera.lower()
            # Upstream saves the raw wire array through cv2.imwrite (BGR).
            for subdir, array in [(name, obs["rgb"][j][:, :, ::-1]), (name+"_depth", obs["depth"][j])]:
                (path/subdir).mkdir(exist_ok=True)
                Image.fromarray(array).save(path/subdir/f"{i:06d}.png")


def evaluate_travel(task, directory, models, args):
    with closing(TravelSimulator(args.port)) as sim:
        sim.skydive_only = args.profile in SOLO_PROFILES
        sim.sync_start = args.profile in REACQUIRE_PROFILES
        try:
            episodes = [sim.begin(task)]
        finally:
            if sim.sync_start:
                save(directory/"start_sync.json", sim.start_checks)
        try:
            result = interact(task, directory, sim, episodes, models, args)
        finally:
            save(directory/"trajectory.json", sim.states)
    if args.policy == "loopback":
        print("TravelUAV + RTC loopback passed", len(episodes), "samples", flush=True)
        return None
    export_episode(args.out, task, episodes, result)
    save(directory/"result.json", result)
    return result


def policy_mosaic(views, profile):
    """Convert the raw AirSim bytes exactly once, only at the RGB3 boundary."""
    if profile in (COLOR_MAPS, DESCENT_MAPS):
        views = [tile[:,:,::-1].copy() for tile in views]
    return mosaic(views)


def interact(task, directory, sim, episodes, models, args):
    """Only a movement decision advances the 7-point / 5-state flight cycle."""
    if args.profile not in RUN_PROFILES:
        raise ValueError(f"not a runnable profile: {args.profile}")
    config = directory/"session.json"
    solo = args.profile in SOLO_PROFILES
    landing = args.profile in LANDING_PROTOCOLS
    depth = args.profile in DEPTH_PROFILES
    verify = args.profile == VERIFY
    direct = args.profile in DIRECT_PROFILES
    reacquire = args.profile in REACQUIRE_PROFILES
    # V3.10 and V3.11 share V3.9's altitude, clearance and recovery controls.
    measured = args.profile == DESCENT_MAPS
    policy_profile = RECOVERY_MAPS if args.profile in (COLOR_MAPS,DESCENT_MAPS) else args.profile
    recovery = policy_profile == RECOVERY_MAPS
    if recovery:
        from .recovery import check_after_move
    guarded = policy_profile in (CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS)
    hold = None
    if policy_profile in (ALTITUDE_MAPS, RECOVERY_MAPS):
        from .altitude import CruiseAltitude
        from .clearance import rejection
        hold = CruiseAltitude()
    rejections = 0
    reminders = {}
    if guarded:
        from .clearance import inspect_action, MAX_REJECTIONS, feedback
    map_prompt = {CONTEXT_MAPS: (skydive_only.SCENE_CONTEXT, skydive_only.scene_hint),
                  SEARCH_MAPS: (skydive_only.SEARCH_CONTEXT, skydive_only.search_hint),
                  CLEARANCE_MAPS: (skydive_only.CLEARANCE_CONTEXT, skydive_only.scene_hint),
                  ALTITUDE_MAPS: (skydive_only.ALTITUDE_CONTEXT, skydive_only.altitude_hint),
                  RECOVERY_MAPS: (skydive_only.RECOVERY_CONTEXT, skydive_only.recovery_hint)}
    map_context, map_hint = map_prompt.get(policy_profile, (None, None))
    if measured:
        map_context, map_hint = skydive_only.IDENTITY_CONTEXT, skydive_only.identity_hint
    previous_control = None
    cycles = 0
    max_cycles = budget(args.profile)[0]
    pending = False
    context = skydive_only.CONTEXT if solo else CONTEXT
    if landing:
        context = skydive_only.DESCENT_CONTEXT if args.profile == LANDING_V2 else skydive_only.LANDING_CONTEXT
    if depth:
        from .depth_landing import verified_hover, descend
        context = (map_context if map_context else
                   skydive_only.REACQUIRE_CONTEXT if reacquire else
                   skydive_only.DIRECT_CONTEXT if direct else skydive_only.VERIFY_CONTEXT
                   if verify else skydive_only.DEPTH_CONTEXT)
    save(config, {"context": context})
    loopback = args.policy == "loopback"
    if solo:
        basis = skydive_only.PublicFrame(episodes[0])
        observation = skydive_only.landing_observation(
            basis, episodes, "take off", False, depth=depth, verify=verify, direct=direct,
            reacquire=reacquire, map_hint=map_hint)
        plans = []
    else:
        from .travel_assist import TravelJudge, object_description
        caption = object_description(task)
        if not caption:
            raise ValueError("missing official object description")
        judge = TravelJudge(task, episodes[0])
        observation, rotation = prepare(episodes, task.position)
    first = policy_mosaic(episodes[0]["rgb"], args.profile)
    first.save(directory/"000.png")
    # The camera arrays and all sensor logs are saved in the official layout.
    # Only the five latest MLLM tiles are streamed while the simulator is paused.
    start = time.monotonic()
    with decision_link(args, directory, start+args.seconds) as request, \
            (directory/"events.jsonl").open("w", encoding="utf8") as log:
        image = first
        for step in range(1, args.turns+1):
            feed, cid, raw, frame, segment = request(step, observation, image)
            pipe = feed.pipe
            record = dict(step=step, decision_frame=frame, observation=observation, segment=segment)
            rejected = None
            execution = {}
            if guarded and not raw["predict_done"]:
                rejected, record["preflight"] = inspect_action(sim, raw)
                if hold is not None and not rejected:
                    prior = hold.target_m
                    points, meta = hold.plan(raw, episodes)
                    reading = record["preflight"]
                    rejected = rejection(dict(raw, trajectory=points), reading["clearance_m"],
                                         reading["speed_mps"], airborne=reading["airborne"])
                    if rejected:
                        hold.target_m = prior
                    else:
                        record["altitude"] = meta
                        if raw["stage"] != "landing":
                            execution["execution_points"] = points
            if rejected:
                # Remain paused. Count the reply in the turn budget, never in
                # the flight history, planned oracle path or verified hovers.
                rejections += 1
                record.update(raw, replan_reason=rejected, state_samples=0, world_waypoints=[])
                reason = ("clearance_unavailable" if rejected == "invalid_clearance" else
                          "clearance_limit" if rejections >= MAX_REJECTIONS else None)
            elif direct and raw["predict_done"] and not verified_hover(previous_control):
                # Never convert an early stop into a blind descent. Allow one
                # stationary correction, without allowing a repeated stop to pass.
                reason = "incomplete_descent" if pending else None
                pending = True
                record.update(predict_done=True, stop_pending=True, stop_rejected=True)
            elif landing and not direct and skydive_only.needs_visual_check(
                    raw, observation["stage"], pending, step == args.turns):
                # No simulation call, new sensor sample, extra path or fabricated stage.
                pending = True
                reason = None
                record.update(predict_done=True, stop_pending=True)
            elif solo:
                rejections = 0
                if depth and raw.get("stage") == "landing":
                    reason, decision = descend(sim, episodes, raw, max_cycles-cycles, direct=direct,
                                               measured=measured)
                    cycles += len(decision["controller"]["segments"])
                else:
                    reason, decision = skydive_only.apply_decision(sim, episodes, basis, raw, **execution)
                    cycles += int(not raw["predict_done"])
                    if recovery and reason is None and not raw["predict_done"]:
                        reason = check_after_move(sim, episodes, decision)
                        if "recovery" in decision:
                            hold.target_m = None
                record.update(decision)
                if landing:
                    record.update(stop_pending=False, reviewed_stop=pending)
                    pending = False
                plans.extend(decision.get("world_waypoints", []))
            else:
                target = displacement(raw)
                world = models.trajectory(episodes, target, rotation)
                previous = episodes[-1]
                observations, hit = sim.follow(world)
                episodes.extend(observations)
                detected = models.done(episodes, caption)
                reason = judge.update(previous, observations, world, hit, detected)
                for obs in (previous, episodes[-1]):
                    obs.pop("rgb_record", None)
                    obs.pop("depth_record", None)
                record.update(waypoint=raw.tolist(), displacement_m=target.tolist(),
                              world_waypoints=world.tolist(), detected=detected,
                              early_end=judge.early_end, planned_oracle=judge.oracle)
            if reason is None and (step == args.turns or (depth and cycles >= max_cycles)):
                reason = "waypoint_limit"
            record.update(termination=reason, elapsed_s=time.monotonic()-start)
            print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=log, flush=True)
            if reason is not None:
                acknowledge(pipe, cid, True)
                send_feedback(pipe, dict(type="pyrua.result", command_id=cid, succeeded=True,
                                         status="COMPLETE"))
                break
            if rejected:
                previous_control = None
                observation = basis.observation(episodes, observation["stage"])
                observation["refined_prompt"] += "\n" + feedback(rejected)
            elif landing:
                stage = observation["stage"] if pending else raw["stage"]
                previous_control = record.get("controller")
                observation = skydive_only.landing_observation(
                    basis, episodes, stage, pending, depth=depth, controller=previous_control,
                    verify=verify, direct=direct, reacquire=reacquire, map_hint=map_hint)
                if guarded and not pending and previous_control is None:
                    if hold is not None:
                        observation["refined_prompt"] += "\n" + hold.hint()
                    if "recovery" in record:
                        observation["refined_prompt"] += (
                            "\nEmergency braking restored stability. Check all new views for obstacles. "
                            "Choose a clear route away from the hazard. This was not a landing.")
                    hint = skydive_only.history_hint(observation["history_waypoint"], reminders)
                    if hint:
                        observation["refined_prompt"] += "\n" + hint
            elif solo:
                observation = basis.observation(episodes, raw["stage"])
            else:
                observation, _ = prepare(episodes, task.position, judge.stage(episodes))
            image = policy_mosaic(episodes[-1]["rgb"], args.profile)
        if loopback:
            until = time.monotonic()+4
            while time.monotonic() < until and (feed.acks < step or feed.feedback < step):
                time.sleep(.02)
            if feed.acks != step or feed.feedback != step or not feed.received:
                raise RuntimeError(f"TravelUAV loopback incomplete: {feed.stats()}")
    if solo:
        result = score(task, sim.states, reason)
        result["sampled_oracle"] = result["oracle"]
        # Official OSR uses the planned points. Neither distance nor success is
        # evaluated until the policy session has been closed.
        result["oracle"] = result["success"] or any(math.dist(p, task.position) < 20 for p in plans)
        return result
    return score(task, sim.states, reason, judge=judge)
