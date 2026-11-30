"""Label fields used by the original (v1) query builders."""

TEMP_CLASSES = ["weather", "environment", "lighting_conditions", 
                "exposure", "degradation", "road_surface", 
                "num_cars", "num_trucks", "num_vans", "num_buss",
                "num_motorcycles","num_pedestrians","num_bicycles",
                "traffic_density", "lighting_group", "weather_environment",
                "has_van", "has_car", "has_pedestrian"]
# Some composite queries for onjects like bridges, roundabouts etc.., and use clip to label k =x
# Dino also to label for bridges -> K = x => Compare the 
# 10-20 Queries 
# Bridges, Roundabouts.... 
# CLASSES = ["weather", "environment", "lighting_conditions", 
#             "exposure", "degradation", "road_surface", 
#             "traffic_density", "lighting_group", "weather_environment"]

CLASSES = ["weather", "environment", "lighting_conditions", 
            "exposure", "degradation", "traffic_density"]

COUNT_BINS = [
    (2, "sparse"),
    (8, "moderate"),
]

DEFAULT_DENSITY = "dense"