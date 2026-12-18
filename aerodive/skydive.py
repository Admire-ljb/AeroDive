"""Skydive v2 observation contract. Only public text and observed motion enter here."""
import math
import re

from .sim import attitude, wrap, yaw


GUIDE = """You pilot one virtual drone. Find the described object using the full central
90-degree square FrontCamera view and measured motion. Ignore the black side bars.
Use exactly ONE literal call via computer.text, no prose. Wait for its pyrua.result
and the new view before issuing another. On ERROR, check actual motion and replan.
turn(degrees) rotates in place, right positive, range -180 to 180.
move(forward,right,up) uses meters relative to current heading. Negative up descends.
Vector length must be >0 and <=24 m including vertical and sideways components.
state() repeats the current observation. Each call costs one command, including stop().
stop() ends the task immediately. Success requires stopping within a 20 m SPHERE.

The task angle is approximate and fixed at launch. Use its normalized value at first.
start_fru_m is displacement along the ORIGINAL forward, right and up axes.
last_move_fru_m is measured motion in the heading BEFORE the last call.
up is height change since launch, never height above terrain or the object.
course.along_m is progress from launch along the initial direction, NOT range left.
course.right_m is signed lateral drift. turn_to_parallel_deg only aligns heading.
Pitch is positive nose-up. Each reply includes remaining commands.

Use long moves only over clearly open space. Collision ends the episode.
Near clutter or the described landmark use short 2-6 m moves. Compare successive
views for parallax and apparent size. Budget several commands for the final approach.
Getting directly above an object or seeing it near the bottom edge is insufficient.
If it slips below the image, avoid a long blind advance. Reacquire it with a small
back or side step. Descend gradually only with visible clearance. Check both estimated
horizontal and vertical separation before stopping. Aim comfortably inside 20 m.
Stop promptly when close and reserve the final command for stop()."""


def initial_bearing(instruction):
    match = re.search(r"yaw angle of\s+([+-]?\d+(?:\.\d+)?)\s+degrees", instruction)
    if match and math.isfinite(angle := float(match[1])):
        return wrap(angle)
    return None


def displacement(start, end, heading):
    dn, de, down = (b-a for a, b in zip(start["position"], end["position"]))
    c, s = math.cos(math.radians(heading)), math.sin(math.radians(heading))
    return [round(x, 2) for x in (dn*c + de*s, -dn*s + de*c, -down)]


def observation(initial, before, current, bearing, collision):
    origin_yaw = yaw(initial)
    heading = wrap(yaw(current) - origin_yaw)
    pitch, roll = attitude(current)
    state = dict(start_fru_m=displacement(initial, current, origin_yaw),
                 last_move_fru_m=displacement(before, current, yaw(before)),
                 yaw_from_start_deg=round(heading, 2), pitch_up_deg=round(pitch, 2),
                 roll_deg=round(roll, 2), collision=collision)
    if bearing is not None:
        along, right, _ = displacement(initial, current, origin_yaw + bearing)
        state["course"] = dict(initial_deg=bearing, along_m=along, right_m=right,
                               turn_to_parallel_deg=round(wrap(bearing-heading), 2))
    return state
