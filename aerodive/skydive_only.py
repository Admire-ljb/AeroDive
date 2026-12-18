"""TravelUAV-compatible policy boundary with no access to a Task or evaluator."""
import json
import math

import numpy as np

from .sim import yaw
from .travel_io import displacement, relative_inputs


CONTEXT = """You alone pilot a virtual drone in a TravelUAV simulation. Decide the stage,
direction, distance, seven-point trajectory and when to stop. The goal is to stop
within a 20 metre 3D sphere around the object in the instruction. A collision
ends the episode. No other planner, object detector or landing controller acts.

Each input has an integer step. Reply via computer.text with ONE JSON object
echoing that step. Wait for the next observation in pyrua.result after each plan.
To STOP at your current position, send only {"step":N,"predict_done":true}.
This ends the task immediately. Decide from what you see, including the down view.
To MOVE, return all of these fields, with numeric JSON values and no prose:
{"step":N,"predict_done":false,"stage":"STAGE","waypoint":[dx,dy,dz,distance_m],
"trajectory":[[x1,y1,z1],[x2,y2,z2],[x3,y3,z3],[x4,y4,z4],[x5,y5,z5],[x6,y6,z6],[x7,y7,z7]]}
Replace the placeholders. Choose STAGE from take off, cruise, left, right, landing.
The Stage in the next input repeats your choice. The first Stage is take off.
waypoint describes the fifth point by direction and length in metres. The seven
trajectory points are the full path to execute. Each is an XYZ displacement
in metres FROM YOUR CURRENT POSITION, not from the preceding point. Give a smooth
path with points roughly one metre apart. The simulator follows it to the fifth
point, then replans with you. Make point five agree with the waypoint.

The instruction, waypoint, trajectory and motion history all use ONE fixed frame.
X is forward at launch, Y right at launch, Z DOWN. Positive angles turn from X
toward Y. Interpret the task bearing yourself. The simulator applies no extra
bearing rotation. Negative Z climbs. Axes stay fixed when the camera turns. The five camera
views are front, left, right across the top, then rear and down below. Orientation
is change in pitch, roll and yaw from launch in radians. Previous displacement is
normalized. History triples and current position are relative to launch."""

STAGES = ("take off", "cruise", "left", "right", "landing")


LANDING_CONTEXT = CONTEXT.replace(
    "This ends the task immediately. Decide from what you see, including the down view.",
    "After landing this is final. Before landing, the first stop requests one stationary visual check.",
) + """

Inspect the down and front views for the described target at EVERY step, including
launch. Match the object and nearby landmarks. A sighting starts your approach.
Choose stage landing, predict_done=false and give your own seven waypoints.
Reduce horizontal travel, bring the object near the centre of the down view,
then descend in short clear segments (positive Z) while keeping it in view.
Inspect the new view after each segment. If the object passes behind, correct
back toward it. If lost or obstructed, reposition to reacquire it.
Estimate both horizontal and vertical separation from apparent scale and motion.
Even directly overhead you may be too high. Aim to hover comfortably inside the
20 m sphere with clearance. Avoid touching ground or the object. The landing label
alone does not move you. Send predict_done=true only when you judge you are close.
On a stationary check you can confirm stop or fly a new approach. A confirmed
stop is final. The limit is 200 decisions including any stationary checks."""


DESCENT_CONTEXT = LANDING_CONTEXT.replace(
    "Choose stage landing, predict_done=false and give your own seven waypoints.",
    "While aligning horizontally use cruise, left or right. Use take off for clearance.",
) + """

Reserve landing for an actual descent. Use predict_done=false and a path of
your choice. The direction dz, distance and fifth Z offset must all be positive.
No landing point can be above your current height. Aim for a controlled descent,
recheck the down view, then decide again. If descent is unsafe, choose another
stage or stop if already close. A position Z of zero means launch height only."""
DESCENT_CONTEXT += """
At each observation, use your ACTUAL new position from history. Points 6 and 7
of the previous plan were look-ahead only. Do not assume you reached them.
When clearance allows, aim for an estimated 12 to 15 metre hover with margin
for visual range uncertainty. Never descend blindly to meet a distance estimate."""


_DEPTH_BASE = CONTEXT.replace(
    "No other planner, object detector or landing controller acts.",
    "You identify the target. Only a landing you request has automatic vertical control.",
).replace(
    "This ends the task immediately. Decide from what you see, including the down view.",
    "After landing this is final. Otherwise the first stop requests one stationary visual check.",
)

_DEPTH_SEARCH = """
At launch and at EVERY observation check the front and down views for the
described object and landmarks. When found, use cruise, left or right to
centre it in the down view. If it passes behind, turn back toward it.
Do not fly past the object or climb when already above it. If the descent path
is clear and the target is underneath, initiate landing before requesting stop."""

_DESCENT_COMMAND = """

SPECIAL CASE for stage landing only: issue a vertical descent request
{"step":N,"stage":"landing","predict_done":false,"waypoint":[0,0,1,5],
"trajectory":[[0,0,1],[0,0,2],[0,0,3],[0,0,4],[0,0,5],[0,0,6],[0,0,7]]}."""

_DEPTH_REQUEST = _DESCENT_COMMAND + """
The request triggers continuous vertical flight at fixed horizontal position.
The onboard controller replaces this nominal path with depth-controlled segments
to hover about 4 metres above the surface below. It may interrupt for hazards."""

DEPTH_CONTEXT = _DEPTH_BASE + "\n" + _DEPTH_SEARCH + _DEPTH_REQUEST + """
Wait for the new observation. Inspect it to verify target identity and proximity.
Send predict_done=true if close to the correct target. Otherwise correct alignment
or resume search, using take off for clearance. Do not repeat landing at low height.
No target coordinates or object detector are available. Never touch the ground."""

VERIFY_CONTEXT = _DEPTH_BASE + """

Find the specific object named in the instruction. Scene details help you search.
Check the down view even at launch. The object may start directly underneath or
be hundreds of metres away. There is no minimum travel distance.

SEARCH. Use the initial bearing in the fixed launch frame, [cos(angle),sin(angle)]
with the angle in degrees. Follow that line while scanning the five views. Keep
clear of terrain and trees. Continue beyond similar scenery when the object is
absent. Use actual motion history to correct drift and revisit a missed sighting.

VERIFY. Before landing or stopping, identify a distinct object outline AND a
diagnostic part or shape, such as head with torso, body with legs or a pitched
roof with an opening. Account for overhead foreshortening. Colour alone, rocks,
shadows, gaps in foliage and matching terrain are weak evidence. If uncertain,
move a few metres along the search direction for a second angle. Check that the
same object remains recognizable as it shifts between views. If it resolves into
terrain, reject it and continue the search. An unmistakable object directly
below at launch needs no extra pass.

ALIGN. Use cruise, left or right to bring the verified object near the centre
of the down view. Recover it if it passed behind you. Only request landing when
it is aligned and the path down is clear. Landing commits to a full descent.
""" + _DEPTH_REQUEST + """

RECHECK. A hover confirms clearance above a surface only. Inspect the new views
for the same object at the expected larger scale. Stop only if its identity and
proximity are both clear. If the view shows a false match, regain clearance with
take off and resume search on the original bearing. Avoid repeat descents at
the same spot. Never touch the ground. Return the specified JSON only."""


DIRECT_CONTEXT = _DEPTH_BASE.replace(
    "After landing this is final. Otherwise the first stop requests one stationary visual check.",
    "STOP is valid only immediately after a verified hover and your final visual check.",
) + """

SEARCH. Read the whole instruction. Follow the initial bearing in the fixed
launch frame using [cos(angle),sin(angle)] in degrees. Scan all five current
views, including down at launch. Choose a safe altitude for visibility. Watch
for rising terrain, cliffs and trees ahead. Gain clearance before crossing them.

IDENTIFY. Combine the named object's outline, appearance and scale with the
described surroundings and bearing. Judge the evidence together in the current
images. At a distance some details may be hidden. A colour patch, matching
scenery or a clearing alone is insufficient. If uncertain, look from a better
horizontal angle at a safe altitude. Keep track of sightings and turn back if
one passes behind. Do not descend to explore an unconfirmed location.

APPROACH. Once you recognize the object, centre it in the down view using
cruise, left or right as needed. As soon as it is underneath and the descent
path is clear, send ONE landing request, even at launch. Do not ask to stop
instead. The controller executes the entire descent without another request.
""" + _DEPTH_REQUEST + """

FINISH. Wait for the controller feedback and fresh views. Only after verified
hover, confirm the same object is close and send predict_done=true. A hover
alone does not establish identity. If the object is wrong or the descent was
interrupted, check the views, regain clearance as needed and reposition.
Never touch the surface. Return only the requested JSON."""


REACQUIRE_CONTEXT = _DEPTH_BASE.replace(
    "After landing this is final. Otherwise the first stop requests one stationary visual check.",
    "STOP is valid only immediately after a verified hover and your final visual check.",
) + """

DOWN FIRST. The lower RIGHT square looks straight down. The lower LEFT looks
back. At step 1, take off is a default label, not a required move. Inspect the
centre and edges of DOWN before climbing or following the bearing. The target
can already be beneath you. Repeat this check before every new move.

IDENTIFY. Use the full description and visible setting. From above a person
may be a tiny head and shoulders, a shelter just its roof seams and footprint,
an animal its back and head. Look for a distinct shape and characteristic
detail at the current scale. A large nearby object may be cropped. A colour
patch, shadow or matching background alone is weak evidence. If unsure, take
a short clear lateral look at the same height and check the same candidate.

SEARCH. Use the launch bearing [cos(angle),sin(angle)] in degrees while the
target is absent. Check the front and side views for rising terrain, trees and
obstacles. Maintain safe clearance. As a candidate moves from front to DOWN,
shorten the next horizontal move. Remember the actual history_waypoint position
where the match was clearest. Track the object across views as yaw changes.

RECOVER. If it crossed the centre, slipped out of DOWN or appeared behind
after a pass, check REAR and DOWN before continuing. If needed, retrace a short
clear section toward that last sighting using its position minus your CURRENT
position in launch axes. Recheck after the move. Avoid repeated reversals over
the same false match. Resume the search if the evidence resolves into terrain.

ALIGN. Use cruise, left or right to centre the recognized object below. When
aligned and the vertical path is clear, request landing immediately, even at
launch or high above it. Do not fly past it for another look or descend to
test an uncertain match. A single landing commits to the full descent.
""" + _DEPTH_REQUEST + """

FINISH. After verified hover, inspect the fresh images for the same nearby
object and send predict_done=true if confirmed. Clearance alone does not
prove identity. If mistaken or interrupted, check hazards, regain clearance
as needed and reposition. Never touch the surface. Output only the JSON."""


SCENE_CONTEXT = _DEPTH_BASE.replace(
    "After landing this is final. Otherwise the first stop requests one stationary visual check.",
    "STOP is valid only immediately after a verified hover and your final visual check.",
) + """

Before each action silently check the route, the object and the surrounding
layout. Only return the required JSON. DOWN is the lower right square, REAR
the lower left. Check DOWN first, even at launch. The initial stage is a
label. If already aligned over a confirmed target, request landing now.

CLEAR ROUTE. Plan in the fixed launch axes. Use the initial bearing in degrees
as [cos(angle),sin(angle)]. Compare your proposed direction with current yaw
in radians to inspect the camera facing the move, including REAR for backing
up. Check both flanks and DOWN for walls, overhangs, poles, wires, trees and
roof edges. Allow clearance along all seven points and room to brake.
When boxed in or near street level, avoid a long sideways or diagonal move.
If open above, climb vertically in short stages until clear of nearby hazards,
then cross. Under cover, back out along known free space first. In narrow
streets follow the open corridor, shorten the path near corners and recheck
before turning. Use only enough height for clearance and object visibility.
After a detour correct lateral drift using actual motion history.

WHICH OBJECT? Identify the requested class, shape and distinguishing details.
Compare similar candidates by placement, orientation and nearby landmarks.
Look for specific spatial relationships in the instruction, for example
what surface it is on and which feature lies beside it. A common colour or
generic scenery is weak evidence. Reject candidates with conflicting geometry.
If uncertain, take a short safe lateral view at constant height. Track the
same object across views. If it passes behind, check REAR and retrace a clear
section toward the last strong sighting. Keep searching if it was a lookalike.

ALIGN. Seeing an object ahead is a reason to approach. Slow down and track
it into DOWN. Check it is near the centre and the vertical path is clear.
Use cruise, left or right to correct alignment first. When identity, setting
and alignment agree, send one landing request for a full descent. Do not
descend just to inspect an uncertain candidate.
""" + _DEPTH_REQUEST + """

FINAL CHECK. Verified hover confirms clearance only. Before predict_done=true,
locate the same close object in the fresh DOWN image, allowing for cropping,
and cross-check its surroundings in the other views against the instruction.
Use the approach views for context if a landmark is now out of frame.
A shadow, empty surface or similar object visible only ahead cannot justify
stopping. If identity, placement or proximity fails, withhold STOP, regain
safe clearance and reposition. Do not repeat landing over the same false match.
Never touch the surface."""


CLEARANCE_CONTEXT = SCENE_CONTEXT + """

FLIGHT MARGIN. Check DOWN for an aligned target first. Otherwise, if close
to the ground and clear above, climb vertically in short stages BEFORE
crossing. Continue climbing when needed for visibility and obstacle clearance.
Check for roofs and wires before each climb. Under cover, use known open
space to back out. Leave room to brake. A rejected path has not moved you.
Keep all seven points clear. Below transit height a short retreat is limited
to 2 m including lookahead. For a vertical climb use e.g. [0,0,-1,5] with
points [0,0,-1] through [0,0,-7] only when the full column is clear.

Z is positive down relative to launch. Check actual history_waypoint triples.
Even level commands can lose height. Regain lost margin early, especially
on rising terrain. Do not descend back to launch level after a detour.

REPEATED SEARCH. If you revisit the same stretch without new evidence,
check REAR and DOWN once for a missed target. If absent, skip rejected
lookalikes and choose a fresh clear view along the search direction.
Avoid reversing repeatedly. Obstacle clearance, tracking a real sighting
and final alignment take priority. Output only the requested JSON."""


ALTITUDE_CONTEXT = CLEARANCE_CONTEXT.replace(
    "Even level commands can lose height. Regain lost margin early, especially\n"
    "on rising terrain. Do not descend back to launch level after a detour.",
    """CHOOSE A CRUISE HEIGHT. Unless already aligned for landing, first choose
a safe viewing height from the scene. As rough guides above launch, consider
15-20 m for open roads, 20-30 m among trees or suburbs, 30-50 m in dense
cities. These are flexible. Height above launch is minus history Z and
does not measure ground clearance. Prefer clear corridors to climbing above
skyscrapers. If already high or the target is in reach, adapt immediately.

Reach your chosen level with successive safe vertical climbs, checking the
views between them. Use cruise, left or right with waypoint dz and ALL seven
Z offsets zero for level transit, search and alignment. The simulator offsets
small tracking losses by up to 0.8 m per move. Allow overhead room. Your last
explicit vertical motion sets the level at point five. Choose a new level or
detour for terrain, obstacles or visibility. Avoid drifting low or repeatedly
changing height without evidence. Once the target and surroundings match
and it is centred below with a clear path, request landing immediately."""
)


RECOVERY_CONTEXT = ALTITUDE_CONTEXT[:ALTITUDE_CONTEXT.index("WHICH OBJECT?")] + """
FIND SMALL TARGETS. At every step read the instruction again. In DOWN scan
the centre and the strip about to leave the view. Trace road edges, openings
and shadows between buildings. A small object at height may cover only a
few pixels. Use the expected ground layout to narrow the search, then look
for its footprint, orientation, parts and colour in that area. Check the
camera facing the move and REAR for the same object. When it crosses below,
do not keep flying forward. Use actual displacement and yaw to bring it back.

WHICH INSTANCE? Compare the best candidate with other nearby objects.
Check the requested class, distinctive shape or parts and surface colour
away from glass, glare and shadows. Verify a specific spatial relation from
the instruction, e.g. how it sits relative to a lane, pole or building.
Generic surroundings, the first object of its class, or a patch of colour
alone are weak matches. A contradictory detail rules it out. A small shadowed
silhouette deserves a second look if its setting fits. Move a short distance
at constant height for another angle, checking the SAME object against fixed
landmarks. If evidence fails, continue along the search line and skip this
lookalike. Avoid repeated reversals near walls.

ALIGN. Use level cruise or lateral moves to centre the verified target in
DOWN. Commit to one full landing as soon as identity, placement and a clear
vertical path agree. Never descend to test a guess.
""" + _DEPTH_REQUEST + """

FINAL CHECK. A verified hover confirms clearance only. Re-identify the object
in the close DOWN view. Check its colour, shape, placement and surroundings
against the instruction and approach views. If the wrong instance or only
its shadow is below, withhold STOP and safely regain clearance to search
elsewhere. Confirm STOP immediately on a clear close match.
""" + ALTITUDE_CONTEXT[ALTITUDE_CONTEXT.index("FLIGHT MARGIN."):]


IDENTITY_CONTEXT = RECOVERY_CONTEXT[:RECOVERY_CONTEXT.index("WHICH INSTANCE?")] + """
WHICH INSTANCE? Use colour and shape to find candidates. Before committing
to one, silently compare how each candidate relates to its surroundings.
Start with its exact support and placement: on the road, at its edge or
outside it? Check its orientation relative to markings, kerbs and nearby
objects. Then check the most distinctive landmark relationship actually
given in the instruction. Look across DOWN and the side or approach views.
Use two independent spatial clues when supplied. Common objects elsewhere
in the scene are weak evidence. Do not invent extra landmark requirements.

If the colour fits but geometry contradicts the description, skip that
instance and continue along the search direction. A partially hidden clue
can be checked by a short clear level move, keeping the candidate in sight.
Avoid circling. When the layout and object agree, align promptly even if
lighting or glare changes the apparent colour. Check DOWN and REAR if passed.

""" + RECOVERY_CONTEXT[RECOVERY_CONTEXT.index("ALIGN. Use level cruise"):]


def identity_hint(pending, controller, *, initial):
    if pending or initial:
        return recovery_hint(pending, controller, initial=initial)
    if controller:
        if controller["outcome"]=="hover":
            return ("Verified hover. Recheck the same object's exact placement and landmark "
                    "layout using the approach and current views. STOP only on a match. "
                    "A same-colour lookalike requires safe repositioning.")
        return recovery_hint(pending, controller, initial=initial)
    return ("Inspect DOWN and the trailing edge. Same colour? Verify placement, orientation "
            "and the described landmark relation. Centred, confirmed and clear? Land now.")


def recovery_hint(pending, controller, *, initial):
    if controller and controller["outcome"] == "hover" and not pending:
        return ("Verified hover. Recheck the close object itself, its colour and placement. "
                "STOP only on a match. If it conflicts, leave safely and resume the search.")
    if pending or controller or initial:
        return altitude_hint(pending, controller, initial=initial)
    return ("Scan DOWN including shadows and trailing edge. Check REAR if passed. "
            "Verify identity and landmark placement. Centred, confirmed and clear? Land now.")


def altitude_hint(pending, controller, *, initial):
    if initial and not pending and not controller:
        return ("Check DOWN for an aligned target first. Otherwise choose your cruise height "
                "from the scene and climb in clear space before crossing.")
    return scene_hint(pending, controller, initial=initial)


def history_hint(history, last_sent=None):
    """Rate-limit each reminder independently, using only public position samples."""
    points = np.asarray(history, dtype=float).reshape(-1,3)
    def due(kind):
        if last_sent is None:
            return True
        if len(points)-last_sent.get(kind,-10) < 10:
            return False
        last_sent[kind]=len(points)
        return True

    # Launch Z is only a cue for a reminder. The preflight veto independently
    # uses the actual surface under the drone, including on rising terrain.
    if (len(points) >= 6 and points[-1,2] >= -.5
            and points[-1,2]-points[-6,2] > .25 and due("loss")):
        return ("Actual height has fallen over the last five moves. Check DOWN and "
                "the travel direction. Restore clearance if needed before crossing.")
    if len(points) >= 13:
        # Exclude hovering and vertical takeoff from horizontal revisits.
        revisits = 0
        for i in range(len(points)-3,len(points)):
            if (math.dist(points[i,:2],points[i-1,:2]) >= 1 and
                    np.min(np.linalg.norm(points[:i-9,:2]-points[i,:2],axis=1)) <= 5):
                revisits += 1
        if revisits >= 2 and due("repeat"):
            return ("Repeated ground track. Check DOWN and REAR for a missed sighting. "
                    "If absent, use a fresh safe route. Keep clearance first.")
    return ""


SEARCH_CONTEXT = _DEPTH_BASE.replace(
    "After landing this is final. Otherwise the first stop requests one stationary visual check.",
    "STOP is valid only immediately after a verified hover and your final visual check.",
) + """

At every step check DOWN (lower right) first, even at launch. Take off is
the initial label. You may already be above the object. Use the initial
bearing [cos(angle),sin(angle)] in degrees in launch axes. Account for yaw
in radians to check the view facing the motion, both flanks and the path
through all seven points. REAR is lower left. Leave room to brake.

HEIGHT. Z measures displacement from launch, not height above terrain.
Prefer level flight along open corridors where objects remain distinct.
Avoid climbing to clear entire buildings. Bypass them along visible gaps.
If blocked, climb only as far as needed in short steps where open above.
Remember the last clear cruising Z. Once past an obstacle, check DOWN and
ahead for roofs, trees and wires. If clear, gradually return toward that
level while moving forward in cruise (+Z lowers). Stop lowering as terrain
rises or clearance becomes uncertain. Never stack climbs to repeat a search.

SEARCH. Read history_waypoint as actual XYZ triples. Compare recent XY
positions with earlier passes. Remember the furthest point along the bearing
and the last convincing sighting. If a candidate passed behind, check REAR
and retrace a clear section once. If the same area repeats without stronger
evidence, break the loop now. Skip rejected objects, shift sideways to a
fresh clear sightline and progress beyond the searched stretch. If motion
stalls, change route instead of repeating a blocked command.

IDENTITY. Separate the named object from lookalikes. Check outline, parts
and distinguishing appearance. Verify a specific spatial relation from the
instruction such as orientation to lane markings or placement beside a
landmark. Generic scenery and shared colour are weak evidence. A visible
contradiction rules out a candidate. For ambiguity use one short clear
lateral view at the same height, then commit or continue. Track the same
object into DOWN. Never descend to test a guess.

ALIGN. Shorten the approach and centre the recognized object below. As soon
as it is aligned and the vertical path is clear, request landing once for
the full descent, even from high above. Do not fly another pass.
""" + _DEPTH_REQUEST + """

STOP. Verified hover confirms clearance only. Check the fresh DOWN image
for the same close object, allowing for cropping. Cross-check its placement
using side and approach views. If confirmed send predict_done=true now.
If wrong, regain safe clearance and move on. Never touch the surface.
Return only the required JSON."""


def search_hint(pending, controller, *, initial):
    if pending:
        return ("STOP deferred. Confirm identity and position in DOWN. If aligned and "
                "clear, request landing. Otherwise continue on a safe new path.")
    if controller:
        if controller["outcome"] == "hover":
            return ("Verified hover. Confirm the same close object in DOWN and its "
                    "landmark relation before STOP. Reject mismatches and move on.")
        return ("Descent interrupted. STOP unavailable. Recover clearance, check "
                "the obstruction and choose a clear approach.")
    if initial:
        return ("Check DOWN before climbing. Match shape and landmark placement. "
                "Land if centred and clear. Otherwise choose a clear level route.")
    return ("Check DOWN, shape and placement. Confirmed and aligned? Land now. "
            "Keep useful height. If XY repeats, cover fresh ground safely.")


def scene_hint(pending, controller, *, initial):
    if pending:
        return ("Stop deferred. Check the actual object, layout and DOWN alignment. "
                "Request landing only on a confirmed clear match. Otherwise navigate safely.")
    if controller:
        if controller["outcome"] == "hover":
            return ("Verified hover. STOP only if the close object in DOWN and nearby "
                    "landmarks match the instruction. If only ahead or inconsistent, "
                    "check clearance and reposition.")
        return ("Descent interrupted. Check hazards and recover clearance before moving. "
                "Recheck identity and alignment. STOP is unavailable.")
    if initial:
        return ("Check DOWN for the target first. Inspect the intended travel direction. "
                "If low among obstacles, gain clearance in open space before crossing.")
    return ("Check the whole path and flanks. Match object and landmark layout. "
            "Track into DOWN or look back if passed. Centred and clear? Land now.")


def direct_hint(pending, controller, *, reacquire=False, initial=False):
    if pending:
        return ("Stop deferred. No verified hover. If you recognize the object and it is "
                "aligned below, choose landing now. Otherwise continue searching safely.")
    if controller:
        if controller["outcome"] == "hover":
            return ("Verified hover. Inspect the new images. Confirm stop now if this is "
                    "the correct object and it is close. Otherwise regain clearance and search.")
        return ("Descent interrupted. Stop is unavailable. Check obstacles, clearance and "
                "alignment before moving. Request landing again only when clear and aligned.")
    if reacquire:
        check = ("Check DOWN (lower right) before takeoff. You may start above the target."
                 if initial else "Check DOWN first. If you passed a candidate, check REAR "
                 "and correct toward its last sighting using motion history.")
        return check + " Recognized, centred below and clear? Request landing now."
    return ("Use the instruction and current views together. Once the target is recognized "
            "and aligned below, use landing immediately for one full descent.")


def verification_hint(pending, controller):
    if pending:
        return ("Stationary check. This is the same view. Look for a distinct outline and "
                "a characteristic part. If uncertain, move for another angle before committing.")
    if controller:
        status = "Hover reached." if controller["outcome"] == "hover" else "Descent interrupted."
        return (status+" Check the actual object in the new views. Stop only on a close, "
                "recognizable match. If lost or mistaken, regain clearance and resume searching.")
    return ("Check the object itself before landing or stopping. If only the scenery or colour "
            "matches, continue along the instructed bearing.")


def validate_descent(decision):
    """Check agreement with the model's chosen action. Never rewrite its waypoints."""
    if decision["predict_done"] or decision["stage"] != "landing":
        return
    direction, distance = decision["waypoint"][2:]
    path = decision["trajectory"]
    if direction <= 0 or distance <= 0 or path[4][2] <= 0 or any(p[2] < 0 for p in path):
        raise ValueError("landing requires positive dz, distance and fifth Z, with all Z offsets >= 0. "
                         "Use cruise for alignment or take off to climb. Recheck the view and decide")


def landing_observation(basis, episodes, stage, pending, *, depth=False, controller=None,
                        verify=False, direct=False, reacquire=False, map_hint=None):
    """Keep the TravelUAV fields. Only the model's last action selects the reminder."""
    observation = basis.observation(episodes, stage)
    if direct and map_hint is not None:
        observation["refined_prompt"] += "\n" + map_hint(
            pending, controller, initial=len(episodes) == 1)
    elif direct:
        observation["refined_prompt"] += "\n" + direct_hint(
            pending, controller, reacquire=reacquire, initial=len(episodes) == 1)
    elif verify:
        observation["refined_prompt"] += "\n" + verification_hint(pending, controller)
    elif depth and pending:
        observation["refined_prompt"] += (
            "\nStationary check. If the target is below but still far, use landing for automatic "
            "descent. Align first if needed. Confirm stop only when close to the correct object.")
    elif depth and controller:
        status = ("Hover reached." if controller["outcome"] == "hover" else
                  "Descent interrupted. Check clearance before any further motion.")
        observation["refined_prompt"] += (
            "\n"+status+" Verify the target in the new views. If close, confirm stop now. "
            "Otherwise reposition or search. Use take off if needed for clearance.")
    elif pending:
        observation["refined_prompt"] += (
            "\nStationary check. No movement since your stop request. Recheck the down view and "
            "3D range. If still high, choose landing and plan a clear descent (+Z). "
            "Confirm predict_done=true only if already close. You may resume searching.")
    elif stage == "landing":
        observation["refined_prompt"] += (
            "\nCheck alignment, clearance and scale again. Descend (+Z) if high and clear. "
            "Stop in a close hover. If the target is lost, reacquire it.")
    return observation


def needs_visual_check(decision, stage, pending, last_step):
    """One paused observation for an unconfirmed stop outside the landing stage."""
    return decision["predict_done"] and stage != "landing" and not pending and not last_step


def landing_loopback_text(step, turns):
    """Offline only. Climb, request a check, descend, then stop above the start."""
    if step == turns or step == 2:
        return json.dumps(dict(step=step, predict_done=True))
    if step == 3:
        return json.dumps(dict(step=step, predict_done=False, stage="landing", waypoint=[0,0,1,2.5],
                               trajectory=[[0,0,i/2] for i in range(1,8)]))
    return loopback_text(step, turns)


def _rotation(angle):
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


class PublicFrame:
    """Launch-relative axes. Only the policy interprets the instruction's bearing."""
    def __init__(self, initial):
        self.start = _rotation(yaw(initial["sensors"]["state"]))

    def observation(self, episodes, stage):
        return relative_inputs(episodes, self.start.T, np.eye(3), stage)

    def world(self, current, trajectory):
        pos = current["sensors"]["state"]["position"]
        return np.asarray(trajectory) @ self.start.T + pos


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate fields")
    return obj


def _vector(value, length):
    return (isinstance(value, list) and len(value) == length and
            all(type(v) in (int, float) and math.isfinite(v) for v in value))


def parse_decision(text, step):
    """An invalid or stale response cannot cause motion or count as a stop."""
    if not isinstance(text, str) or len(text) > 4096:
        raise ValueError("expected a short JSON decision")
    try:
        decision = json.loads(text, object_pairs_hook=_unique)
        if (not isinstance(decision, dict) or type(decision.get("step")) is not int
                or decision["step"] != step or type(decision.get("predict_done")) is not bool):
            raise ValueError(f"expected step {step} and boolean predict_done")
        if decision["predict_done"]:
            if set(decision) != {"step", "predict_done"}:
                raise ValueError("stop requires only step and predict_done")
            return decision
        if set(decision) != {"step", "predict_done", "stage", "waypoint", "trajectory"}:
            raise ValueError("move requires step, predict_done, stage, waypoint and trajectory")
        if decision["stage"] not in STAGES:
            raise ValueError("unknown stage")
        raw, points = decision["waypoint"], decision["trajectory"]
        if not _vector(raw, 4) or raw[3] < 0:
            raise ValueError("waypoint needs four finite numbers with nonnegative distance")
        if not isinstance(points, list) or len(points) != 7 or not all(_vector(p, 3) for p in points):
            raise ValueError("trajectory requires seven XYZ triples")
        return decision
    except (OverflowError, RecursionError, json.JSONDecodeError) as exc:
        raise ValueError("invalid JSON or number") from exc


def apply_decision(sim, episodes, basis, decision, *, execution_points=None):
    """Preserve the submitted path and log the actual world points separately."""
    if decision["predict_done"]:
        return "stop", dict(predict_done=True)
    points = decision["trajectory"]
    world = basis.world(episodes[-1], points if execution_points is None else execution_points)
    target = displacement(decision["waypoint"])
    observations, hit = sim.follow(world)
    episodes.extend(observations)
    record = dict(**decision, displacement_m=target.tolist(), world_waypoints=world.tolist(),
                  fifth_point_error_m=math.dist(target, points[4]))
    return ("collision" if hit else None), record


def loopback_text(step, turns):
    """Local protocol test only. Fly once, then stop on the following observation."""
    if step == turns:
        return json.dumps(dict(step=step, predict_done=True))
    return json.dumps(dict(step=step, predict_done=False, stage="take off", waypoint=[0,0,-1,5],
                           trajectory=[[0,0,-i] for i in range(1,8)]))
