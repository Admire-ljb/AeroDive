"""Keep baseline and Skydive experiments in separate result trees."""
from .travel import ROOT

BASELINE = "baseline"
V2 = "skydive-v2"
TRAVEL = "travel-mllm"
SOLO = "skydive-only"
LANDING = "skydive-landing"
LANDING_V2 = "skydive-landing-v2"
DEPTH = "skydive-depth"
VERIFY = "skydive-verify"
PROBE = "skydive-probe"  # Archived results only.
DIRECT = "skydive-direct"
REACQUIRE = "skydive-reacquire"
REACQUIRE_MAPS = "skydive-reacquire-maps"
CONTEXT_MAPS = "skydive-context-maps"
SEARCH_MAPS = "skydive-search-maps"
CLEARANCE_MAPS = "skydive-clearance-maps"
ALTITUDE_MAPS = "skydive-altitude-maps"
RECOVERY_MAPS = "skydive-recovery-maps"
COLOR_MAPS = "skydive-color-maps"
DESCENT_MAPS = "skydive-descent-maps"
MAP_PROFILES = (REACQUIRE_MAPS, CONTEXT_MAPS, SEARCH_MAPS, CLEARANCE_MAPS, ALTITUDE_MAPS, RECOVERY_MAPS, COLOR_MAPS, DESCENT_MAPS)
REACQUIRE_PROFILES = (REACQUIRE, *MAP_PROFILES)
DIRECT_PROFILES = (DIRECT, *REACQUIRE_PROFILES)
DEPTH_PROFILES = (DEPTH, VERIFY, *DIRECT_PROFILES)
LANDING_PROTOCOLS = {LANDING: "visual-v1", LANDING_V2: "visual-v2", DEPTH: "depth-v3",
                     VERIFY: "depth-v3.1-verify", PROBE: "depth-v3.2-probe",
                     DIRECT: "depth-v3.3-direct",
                     REACQUIRE: "depth-v3.4-reacquire", REACQUIRE_MAPS: "depth-v3.4-reacquire",
                     CONTEXT_MAPS: "depth-v3.5-context", SEARCH_MAPS: "depth-v3.6-search",
                     CLEARANCE_MAPS: "depth-v3.7-clearance",
                     ALTITUDE_MAPS: "depth-v3.8-altitude",
                     RECOVERY_MAPS: "depth-v3.9-recovery",
                     COLOR_MAPS: "depth-v3.10-color",
                     DESCENT_MAPS: "depth-v3.11-descent"}
SOLO_PROFILES = (SOLO, *LANDING_PROTOCOLS)
TRAVEL_PROFILES = (TRAVEL, *SOLO_PROFILES)
PROFILES = (BASELINE, V2, *TRAVEL_PROFILES)
RUN_PROFILES = tuple(p for p in PROFILES if p != PROBE)

# Match the five previously evaluated cases in their original order.
PILOT_CASES = (("seen", 0), ("unseen", 0), ("seen", 1), ("unseen", 1), ("seen", 2))
MAP_CASES = (("ModernCityMap", "seen", 0), ("ModularPark", "unseen", 0),
             ("NewYorkCity", "seen", 0), ("Carla_Town04", "unseen", 0),
             ("Carla_Town07", "seen", 0))


def pilot_cases(profile):
    if profile in MAP_PROFILES:
        return MAP_CASES
    return tuple(("TropicalIsland", split, index) for split, index in PILOT_CASES)


def evaluation_rows(profile, manifest):
    if profile not in LANDING_PROTOCOLS:
        return manifest
    index = {(r["scene"], r["split"], r["offset"]): r for r in manifest}
    rows = [index[key] for key in pilot_cases(profile)]
    if len({r["id"] for r in rows}) != 5:
        raise ValueError("landing pilot needs five distinct tasks")
    return rows


def budget(profile):
    # The long deadline is a transport watchdog. It does not generate a score.
    return (200, 7200) if profile in TRAVEL_PROFILES else (32, 240)


def run_folder(profile):
    return ROOT / "runs" / {BASELINE: "full", V2: "full-skydive-v2",
                            TRAVEL: "full-travel-mllm", SOLO: "full-skydive-only-launch",
                            LANDING: "pilot-skydive-landing-v1",
                            LANDING_V2: "pilot-skydive-landing-v2",
                            DEPTH: "pilot-skydive-depth-v3",
                            VERIFY: "pilot-skydive-depth-v31-verify",
                            PROBE: "pilot-skydive-depth-v32-probe",
                            DIRECT: "pilot-skydive-depth-v33-direct",
                            REACQUIRE: "pilot-skydive-depth-v34-reacquire",
                            REACQUIRE_MAPS: "pilot-skydive-depth-v34-maps",
                            CONTEXT_MAPS: "pilot-skydive-depth-v35-maps",
                            SEARCH_MAPS: "pilot-skydive-depth-v36-maps",
                            CLEARANCE_MAPS: "pilot-skydive-depth-v37-maps",
                            ALTITUDE_MAPS: "pilot-skydive-depth-v38-maps",
                            RECOVERY_MAPS: "pilot-skydive-depth-v39-maps",
                            COLOR_MAPS: "pilot-skydive-depth-v310-maps",
                            DESCENT_MAPS: "pilot-skydive-depth-v311-maps"}[profile]
