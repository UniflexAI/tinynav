import os

def use_ego():
    planner = os.environ.get("TINYNAV_PLANNER", "dwa").strip().lower()
    if planner not in {"dwa", "ego"}:
        raise ValueError("TINYNAV_PLANNER must be dwa or ego")
    return planner == "ego"
