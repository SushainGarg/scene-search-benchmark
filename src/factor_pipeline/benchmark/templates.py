"""Text templates: per-field query templates (v1), object-count query templates and nouns, and the prompt
templates used for prompt ensembling ("a photo of {}", ...).
"""

from .constants import COUNT_BINS
from .constants import DEFAULT_DENSITY

def default_template(field, value):
    """"<value> <field>"."""
    return f"{value} {field}"

def vehicle_count_template(name):
    """Template that phrases a count as an amount word (from ``COUNT_BINS``) of ``name``."""

    def _f(v):

        v = int(v)

        for threshold, label in COUNT_BINS:

            if v <= threshold:
                return f"{label} amount of {name}"

        return f"{DEFAULT_DENSITY} amount of {name}"

    return _f

def road_surface_template(v):
    """Road-surface value as text."""
    return " ".join(v.split("|")) + " road surface"

def weather_environment_template(v):
    """Text for a combined ``<weather>_<environment>`` value."""

    weather, environment = v.split("_", 1)

    return f"{weather} weather on a {environment}"


QUERY_TEMPLATES = {
    "weather": lambda v: f"{v} weather",
    "environment": lambda v: f"{v} Driving environment",
    "lighting_conditions": lambda v: f"Natural Lighting Similar to {v}",
    "traffic_density": lambda v: f"{v} traffic density",
    "exposure": lambda v: f"{v} exposure",
    "degradation": lambda v: f"{v} image degradation",
    "lighting_group": lambda v: f"{v} lighting",
    "scene": lambda v: f"{v} road scene",
    "lighting": lambda v: f"{v} lighting",
    "road_surface": road_surface_template,
    "weather_environment": weather_environment_template,
}

COUNT_NOUNS = {"n_car": ("car", "cars"), "n_van": ("van", "vans"), "n_truck": ("truck", "trucks"), "n_bus": ("bus", "buses"), "n_motorcycle": ("motorcycle", "motorcycles"), "n_bicycle": ("bicycle", "bicycles"), "n_pedestrian": ("pedestrian", "pedestrians")}

COUNT_TEMPLATES = {"absence": ("a road with no {many}", lambda n: {"max": 0}), "presence": ("a {one} on the road", lambda n: {"min": 1}), "at_least": ("{n} or more {many} on the road", lambda n: {"min": n})}

PROMPT_TEMPLATES =["a photo of {}.", "a dashcam photo of {}.", "a driving scene with {}.", "a photo taken from a car with {}."]
