"""nuScenes camera keyframes with ego pose, scene-description labels, object counts and the intermediate
camera sweeps of each sample (for denser video).
"""

import json
import math
from collections import defaultdict
from pathlib import Path
import pandas as pd
from factor_pipeline.adapters.base import count_row, register_adapter

COUNTS = {"vehicle.car": "n_car", "vehicle.truck": "n_truck", "vehicle.bus": "n_bus", "vehicle.motorcycle": "n_motorcycle", "vehicle.bicycle": "n_bicycle", "human.pedestrian": "n_pedestrian"}
CHANNELS = {"CAM_FRONT": "camera_file", "LIDAR_TOP": "lidar_file"}


def _keywords(description):
    """Labels from a scene description: rainy (not "after rain"), night or day, and parking lot."""
    d = description.lower()
    return {"weather": "rain" if "rain" in d and "after rain" not in d else None, "lighting": "night" if "night" in d else "day", "scene": "parking lot" if "parking lot" in d else None}


def _pose(p):
    """Ego position and yaw (from the quaternion) of an ego-pose record."""
    w, x, y, z = p["rotation"]
    return {"ego_x": p["translation"][0], "ego_y": p["translation"][1], "ego_yaw": math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))}


@register_adapter("nuscenes")
def load_nuscenes(root, version="v1.0-mini", channels=CHANNELS):
    """One row per keyframe of each camera channel: scene, time, files, ego pose, labels, object counts and
    the list of sweep files belonging to the sample.
    """
    t = {n: json.loads((Path(root) / version / f"{n}.json").read_text()) for n in ("scene", "log", "sample", "sample_data", "sample_annotation", "instance", "category", "ego_pose")}
    poses = {p["token"]: p for p in t["ego_pose"]}
    logs = {log["token"]: log["location"] for log in t["log"]}
    scenes = {s["token"]: s for s in t["scene"]}
    category = {c["token"]: ".".join(c["name"].split(".")[:2]) for c in t["category"]}
    instance = {i["token"]: category[i["category_token"]] for i in t["instance"]}
    files, objects, sweeps = defaultdict(dict), defaultdict(list), defaultdict(list)
    for sd in t["sample_data"]:
        channel = sd["filename"].split("/")[1]
        if sd["is_key_frame"] and channel in channels:
            files[sd["sample_token"]][channels[channel]] = sd["filename"]
            if channel == "CAM_FRONT":
                files[sd["sample_token"]] |= _pose(poses[sd["ego_pose_token"]])
        elif channel == "CAM_FRONT":
            sweeps[sd["sample_token"]].append([sd["timestamp"], sd["filename"]])
    for a in t["sample_annotation"]:
        objects[a["sample_token"]].append(instance[a["instance_token"]])
    rows = []
    for s in t["sample"]:
        scene = scenes[s["scene_token"]]
        rows.append({"item_id": s["token"], "split": version, "sequence_id": scene["name"], "timestamp": s["timestamp"], "location": logs[scene["log_token"]], "description": scene["description"], **_keywords(scene["description"]), **files[s["token"]], "cam_sweeps": json.dumps(sorted(sweeps[s["token"]])), **count_row(objects[s["token"]], COUNTS, ("vehicle", "human"))})
    return pd.DataFrame(rows)
