"""Video and command loop over PyRUA's Freefall SimPipe."""
import ast
import json
import math
import queue
import re
import subprocess
import threading
import time

from PIL import Image
from pyrualean.skydive.sim_pipe import SimPipe, send_feedback, send_instruction

from . import skydive
from .profiles import BASELINE, V2
from .sim import wrap
from .travel import save

GUIDE = """You are the pilot of one virtual drone in a TravelUAV simulation.
Follow the task using the first-person FrontCamera image and your motion feedback.
The central square is the full 90 degree view. Black side margins contain no information.
Each computer.text must contain exactly ONE literal call, no prose or code fences.
turn(degrees) rotates in place, positive right, negative left, from -180 to 180.
move(forward, right, up) moves by meters relative to your current heading. Use three
numbers, negative for the opposite direction. Total length <= 24 m. Example move(10,0,2).
state() reports displacement in north, east, down meters and relative yaw since reset.
stop() ends the task. Stop when you identify the described object and are within 20 m.
Avoid contact with terrain and trees. A collision ends the episode. The given target
angle is relative to the initial view. Use the heading and visual landmarks to search.
Wait for each pyrua.result before acting. Output only calls through computer.text.
Do not ask the user for information. Begin now."""


def parse(text):
    if not isinstance(text, str) or len(text) > 160:
        raise ValueError("expected a short call")
    call = ast.parse(text.strip(), mode="eval").body
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)) or call.keywords:
        raise ValueError("one positional call required")
    name = call.func.id
    if len(call.args) != {"state": 0, "turn": 1, "move": 3, "stop": 0}.get(name):
        raise ValueError("use state(), turn(deg), move(forward,right,up) or stop()")
    args = []
    for arg in call.args:
        value = ast.literal_eval(arg)
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError("finite numeric literals required")
        args.append(float(value))
    if (name == "turn" and abs(args[0]) > 180) or (name == "move" and not 0 < math.hypot(*args) <= 24):
        raise ValueError("motion outside bounds")
    return name, args


def heading_plan(instruction):
    # Language-only comparator. Fixed distance budget, no access to target or trajectory.
    m = re.search(r"yaw angle of ([-+0-9.]+) degrees", instruction)
    if not m:
        raise ValueError("no bearing in instruction")
    angle = wrap(float(m.group(1)))
    return [f"turn({angle:.2f})"] + ["move(18,0,0)"]*9 + ["stop()"]


def pixels(image):
    canvas = Image.new("RGB", (1280, 720))
    canvas.paste(image.resize((720, 720), Image.Resampling.BILINEAR), (280, 0))
    return canvas.tobytes()


class Stream:
    def __init__(self, pipe, first, movie, render=pixels):
        self.pipe = pipe
        self.render = render
        self.latest = self.render(first)
        self.condition = threading.Condition()
        self.first_id = None
        self.encoded_id = 0
        self.failure = None
        self.movie = movie
        self.stop = threading.Event()
        self.mail = queue.Queue()
        self.sent = self.received = self.acks = self.feedback = self.updates = 0
        self.last_luma = None
        self.times = []
        self.reader = threading.Thread(target=self.listen, daemon=True)
        self.writer = threading.Thread(target=self.transmit, daemon=True)

    def publish(self, image):
        frame = self.render(image)
        with self.condition:
            self.latest = frame
            self.first_id = None
            self.updates += 1

    def wait_encoded(self, timeout=5):
        """Wait for a local encoder notice for the current pixels or a repeat.

        Freefall counts input frames from 1 and can skip superseded frames.
        This does not acknowledge delivery to the remote model.
        """
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.failure or (self.first_id is not None and self.encoded_id >= self.first_id),
                timeout=timeout)
            if self.failure:
                raise self.failure
            if not ready:
                raise TimeoutError("no encoder notice for decision frame")
            return self.encoded_id

    def fail(self, exc):
        self.mail.put(exc)
        with self.condition:
            self.failure = exc
            self.condition.notify_all()

    def listen(self):
        try:
            while not self.stop.is_set():
                p = self.pipe.read()
                if p["kind"] == "action":
                    self.mail.put(p)
                elif p["kind"] == "frame":
                    self.received += 1
                    self.last_luma = p.get("luma")
                    with self.condition:
                        self.encoded_id = p["frame"]
                        self.condition.notify_all()
                elif p["kind"] == "event":
                    event = p["event"]
                    if event["type"] == "computer.command.results":
                        self.acks += len(event["results"])
                    if event["type"] == "input.text.append":
                        try:
                            result = json.loads(event.get("text", ""))
                        except json.JSONDecodeError:
                            continue  # The task text may also mention pyrua.result.
                        if isinstance(result, dict) and result.get("type") == "pyrua.result":
                            self.feedback += 1
        except Exception as exc:
            self.fail(exc)

    def transmit(self):
        try:
            tick = time.monotonic()
            while not self.stop.is_set():
                with self.condition:
                    frame = self.latest
                    if self.first_id is None:
                        self.first_id = self.sent + 1
                self.pipe.frame(frame, b"RGB3")
                self.times.append(time.monotonic())
                self.sent += 1
                if self.movie is not None:
                    self.movie.stdin.write(frame)
                tick = max(tick + 1/15, time.monotonic())
                self.stop.wait(max(0, tick - time.monotonic()))
        except Exception as exc:
            self.fail(exc)

    def stats(self):
        seconds = self.times[-1] - self.times[0] if len(self.times) > 1 else 0
        return dict(frames_sent=self.sent, frame_notices=self.received, published_changes=self.updates,
                    send_hz=(self.sent-1)/seconds if seconds else None, loopback_acks=self.acks,
                    loopback_feedback=self.feedback, last_luma=self.last_luma)


def run(sim, first, instruction, out, policy, turns, seconds, binary="freefall", *, profile=BASELINE):
    loopback = policy != "skydive"
    if policy == "loopback":
        plan = ["state()", "turn(30)", "move(6,0,0)", "stop()"]
    elif policy == "heading":
        plan = heading_plan(instruction)
    else:
        plan = []
    adapted = profile == V2
    guide = skydive.GUIDE if adapted else GUIDE
    bearing = skydive.initial_bearing(instruction) if adapted else None
    prompt = f"{guide}\nBudget: {turns} commands.\nTask: {instruction}"
    if bearing is not None:
        prompt += f"\nNormalized initial direction: {bearing:+.2f} degrees relative to start."
    config = out/"session.json"
    save(config, {"context": prompt})
    first.save(out/"000.png")
    reason = "turn_limit"
    completed = set()
    started = time.monotonic()
    with SimPipe(binary, loopback=loopback, timeout=seconds+30, session_config=config,
                 stderr_log=out/"freefall.log") as pipe, (out/"events.jsonl").open("w", encoding="utf8") as log, \
            subprocess.Popen(["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                              "rgb24", "-s", "1280x720", "-r", "15", "-i", "-", "-vf", "crop=720:720",
                              "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "18",
                              "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out/"camera.mp4")],
                             stdin=subprocess.PIPE) as movie:
        feed = Stream(pipe, first, movie)
        feed.reader.start()
        feed.writer.start()
        try:
            if adapted:
                feed.wait_encoded()
                initial = skydive.observation(sim.initial, sim.initial, sim.initial, bearing, False)
                send_instruction(pipe, f"Task: {instruction}\nState: {json.dumps(initial)}\n"
                                 "Use turn, move, state or stop. Begin now with one computer.text call.")
            else:
                send_instruction(pipe, "Task: " + instruction + "\nUse turn, move, state or stop now.")
            for turn in range(1, turns+1):
                if loopback:
                    text = plan[turn-1]
                    update = dict(op="ready", command_id=f"c{turn}", command=dict(type="computer.text", text=text))
                    pipe.event(dict(type="computer.commands", batch_seq=turn, updates=[update, update]))
                wait_start = time.monotonic()
                while True:
                    remaining = started + seconds - time.monotonic()
                    if remaining <= 0:
                        if not completed or loopback:
                            raise TimeoutError("no complete policy exchange before deadline")
                        reason = "timeout"
                        break
                    try:
                        p = feed.mail.get(timeout=min(remaining, 5))
                    except queue.Empty:
                        if time.monotonic()-wait_start > 45:
                            raise TimeoutError("no Skydive command in 45 seconds")
                        if not loopback:
                            send_instruction(pipe, "Continue now. Send one computer.text action or stop().")
                        continue
                    if isinstance(p, Exception):
                        raise p
                    if p["command_id"] not in completed:
                        break
                if reason == "timeout":
                    break
                cid = p["command_id"]
                cmd = p["command"]
                before = sim.states[-1]
                completed.add(cid)
                ok, error, name = True, None, None
                try:
                    if cmd["type"] != "computer.text":
                        raise ValueError("use computer.text for a single call")
                    name, args = parse(cmd.get("text"))
                except (SyntaxError, TypeError, ValueError) as e:
                    ok, error = False, str(e)
                if name in ("turn", "move"):
                    ok = sim.act(name, args, feed.publish)
                    if not ok:
                        error = "collision" if sim.collision else "motion timed out"
                if name == "stop":
                    reason = "stop"
                if sim.collision:
                    reason = "collision"
                frame = sim.frame()
                frame.save(out/f"{turn:03d}.png")
                feed.publish(frame)
                info = {}
                if adapted:
                    info["decision_frame"] = feed.wait_encoded()
                    current = sim.states[-1]
                    state = skydive.observation(sim.initial, before, current, bearing, sim.collision)
                    state.update(settled=sim.settled, speed_mps=round(current["speed_mps"], 2))
                else:
                    state = sim.feedback()
                response = dict(type="pyrua.result", command_id=cid, succeeded=ok,
                                status="SUCCESS" if ok else "ERROR", state=state,
                                results=[dict(method=name, value=ok)], remaining=turns-turn)
                if error:
                    response.update(error=error, tools="move(forward,right,up), turn(degrees), state(), stop()")
                    if adapted and error == "motion outside bounds":
                        response["error"] += ": turn within +/-180, move vector length in (0,24] m. Reduce the step."
                pipe.event(dict(type="sim.result", command_id=cid, succeeded=ok))
                send_feedback(pipe, response)
                print(json.dumps(dict(t=time.monotonic()-started, command=cmd, frame=p.get("frame"),
                                      **info, **response), ensure_ascii=False), file=log, flush=True)
                if loopback and not ok and not sim.collision and policy == "loopback":
                    raise RuntimeError(str(error))
                if reason in ("collision", "stop"):
                    break
            if loopback:
                until = time.monotonic()+4
                while (feed.acks < len(completed) or feed.feedback < len(completed) or not feed.received
                       or feed.sent < 5) and time.monotonic() < until:
                    time.sleep(0.02)
                if feed.acks != len(completed) or feed.feedback != len(completed) or not feed.received:
                    raise RuntimeError(f"RTC verification failed: {feed.stats()}")
        finally:
            feed.stop.set()
            feed.writer.join(timeout=3)
            save(out/"transport.json", feed.stats())
    if movie.returncode:
        raise RuntimeError("camera recording failed")
    return reason
