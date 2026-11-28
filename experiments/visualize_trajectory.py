# experiments/visualize_trajectory.py

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import open3d as o3d
import plotly.graph_objects as go


# =========================================================
# PATHS / PROJECT IMPORTS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

sys.path.insert(0, str(SRC))

from nbv_wildlife.environment import create_forest
from nbv_wildlife.visibility import VisibilityEngine
from nbv_wildlife.viewpoints import CameraPose
from nbv_wildlife.targets import (
    generate_random_targets,
    compute_target_visibility,
)


DATA_DIR = ROOT / "outputs" / "wildlife_exploration"

CSV_PATH = DATA_DIR / "step_history.csv"
JSON_PATH = DATA_DIR / "run_summary.json"

OUTPUT_HTML = DATA_DIR / "trajectory_replay.html"


# =========================================================
# LOAD EXPERIMENT
# =========================================================

if not CSV_PATH.exists():
    raise FileNotFoundError(CSV_PATH)

if not JSON_PATH.exists():
    raise FileNotFoundError(JSON_PATH)

df = pd.read_csv(CSV_PATH)
summary = json.loads(JSON_PATH.read_text(encoding="utf-8"))

df = df.sort_values("step").reset_index(drop=True)

params = summary["parameters"]

forest_seed = params["forest_seed"]
target_seed = params["target_seed"]

width = params["width"]
depth = params["depth"]

num_trees = params["num_trees"]
num_targets = params["num_targets"]

altitude = params["altitude"]
threshold = params["observable_fraction_threshold"]


# =========================================================
# RECONSTRUCT EXACT SEEDED FOREST
# =========================================================

print("Reconstructing the experimental forest...")

forest = create_forest(
    width=width,
    depth=depth,
    num_trees=num_trees,
    seed=forest_seed,
)

engine = VisibilityEngine(forest.combined_mesh)


# =========================================================
# RECONSTRUCT ACTUAL TARGET LOCATIONS
# =========================================================

print("Reconstructing wildlife proxy targets...")

targets = generate_random_targets(
    width=width,
    depth=depth,
    num_targets=num_targets,
    seed=target_seed,
)

target_centers = np.array([
    target.center for target in targets
])

target_dimensions = np.array([
    target.dimensions for target in targets
])


# =========================================================
# RECOMPUTE VISIBILITY THROUGH THE RECORDED TRAJECTORY
# =========================================================

print("Recalculating cumulative target visibility...")

cumulative_visibility = []

observed_union = np.zeros(
    sum(len(t.surface_points) for t in targets),
    dtype=bool
)

target_sample_counts = [
    len(t.surface_points) for t in targets
]

for i, row in df.iterrows():

    pose = CameraPose(
        position=np.array([
            row["x"],
            row["y"],
            row["z"],
        ], dtype=float),

        yaw=float(row["yaw"]),
        pitch=float(row["pitch"]),
    )

    visibility = compute_target_visibility(
        engine,
        targets,
        pose,
    )

    observed_union |= visibility

    fractions = []
    offset = 0

    for target, count in zip(
        targets,
        target_sample_counts
    ):

        block = observed_union[
            offset:offset + count
        ]

        fractions.append(
            float(np.mean(block))
        )

        offset += count

    cumulative_visibility.append(
        fractions
    )

cumulative_visibility = np.array(
    cumulative_visibility
)

print("Visibility reconstruction complete.")


# =========================================================
# MESH COMBINING HELPER
# =========================================================

def combine_meshes(meshes):

    vertices = []
    triangles = []
    vertex_colors = []

    offset = 0

    for mesh in meshes:

        v = np.asarray(mesh.vertices)
        t = np.asarray(mesh.triangles)

        vertices.append(v)

        triangles.append(t + offset)

        if len(mesh.vertex_colors) == len(v):

            colors = np.asarray(
                mesh.vertex_colors
            )

        else:

            colors = np.tile(
                [0.5, 0.5, 0.5],
                (len(v), 1)
            )

        vertex_colors.append(colors)

        offset += len(v)

    if not vertices:

        return (
            np.empty((0, 3)),
            np.empty((0, 3), dtype=int),
            np.empty((0, 3))
        )

    return (
        np.vstack(vertices),
        np.vstack(triangles),
        np.vstack(vertex_colors)
    )


def rgb_to_hex(rgb):

    rgb = np.clip(
        np.asarray(rgb) * 255,
        0,
        255
    ).astype(int)

    return "#{:02x}{:02x}{:02x}".format(
        rgb[0], rgb[1], rgb[2]
    )


# =========================================================
# FOREST MESHES
# =========================================================

print("Preparing 3D forest geometry...")

tree_meshes = forest.tree_meshes

trunk_meshes = tree_meshes[0::2]
crown_meshes = tree_meshes[1::2]

trunk_v, trunk_f, trunk_c = combine_meshes(
    trunk_meshes
)

crown_v, crown_f, crown_c = combine_meshes(
    crown_meshes
)


# =========================================================
# GROUND
# =========================================================

ground_x = [
    -width / 2,
    width / 2,
    width / 2,
    -width / 2,
]

ground_y = [
    -depth / 2,
    -depth / 2,
    depth / 2,
    depth / 2,
]

ground_z = [0, 0, 0, 0]


ground = go.Mesh3d(
    x=ground_x,
    y=ground_y,
    z=ground_z,

    i=[0, 0],
    j=[1, 2],
    k=[2, 3],

    color="#403629",
    opacity=1,

    name="Forest floor",
    hoverinfo="skip",
)


# =========================================================
# TRUNKS
# =========================================================

trunks = go.Mesh3d(
    x=trunk_v[:, 0],
    y=trunk_v[:, 1],
    z=trunk_v[:, 2],

    i=trunk_f[:, 0],
    j=trunk_f[:, 1],
    k=trunk_f[:, 2],

    vertexcolor=[
        rgb_to_hex(c)
        for c in trunk_c
    ],

    flatshading=False,

    lighting=dict(
        ambient=0.45,
        diffuse=0.8,
        specular=0.12,
        roughness=0.9,
    ),

    name="Tree trunks",
    hoverinfo="skip",
)


# =========================================================
# CANOPY / FOLIAGE
# =========================================================

foliage = go.Mesh3d(
    x=crown_v[:, 0],
    y=crown_v[:, 1],
    z=crown_v[:, 2],

    i=crown_f[:, 0],
    j=crown_f[:, 1],
    k=crown_f[:, 2],

    vertexcolor=[
        rgb_to_hex(c)
        for c in crown_c
    ],

    flatshading=False,

    lighting=dict(
        ambient=0.4,
        diffuse=0.85,
        specular=0.1,
        roughness=1.0,
    ),

    name="Tree foliage",
    hoverinfo="skip",
)


# =========================================================
# DRONE ROUTE
# =========================================================

route = go.Scatter3d(
    x=[],
    y=[],
    z=[],

    mode="lines+markers",

    line=dict(
        color="#00ffae",
        width=7,
    ),

    marker=dict(
        size=3,
        color="#00ffae",
    ),

    name="Exploration path",
)


# =========================================================
# DRONE MARKER
# =========================================================

drone = go.Scatter3d(
    x=[df.iloc[0]["x"]],
    y=[df.iloc[0]["y"]],
    z=[df.iloc[0]["z"]],

    mode="markers",

    marker=dict(
        size=9,
        color="#ffe600",
        symbol="diamond",
        line=dict(
            color="black",
            width=2
        )
    ),

    name="Drone",
)


# =========================================================
# TARGET COLORS
# =========================================================

def target_color(fraction):

    if fraction < threshold:

        return "#ff3333"  # poorly observed

    elif fraction < 0.70:

        return "#ffae00"  # partially observed

    else:

        return "#39ff75"  # well observed


def target_labels(fractions):

    labels = []

    for i, fraction in enumerate(fractions):

        labels.append(
            f"T{i} | {fraction:.0%}"
        )

    return labels


# Target markers are lifted above ground for visibility.
# Their X/Y are exact simulated target positions.

target_marker_z = (
    target_centers[:, 2] + 1.2
)


target_markers = go.Scatter3d(
    x=target_centers[:, 0],
    y=target_centers[:, 1],
    z=target_marker_z,

    mode="markers+text",

    marker=dict(
        size=11,

        color=[
            target_color(v)
            for v in cumulative_visibility[0]
        ],

        symbol="circle",

        line=dict(
            color="white",
            width=2
        ),
    ),

    text=target_labels(
        cumulative_visibility[0]
    ),

    textposition="top center",

    hovertext=[
        (
            f"Wildlife proxy {i}<br>"
            f"Actual center: "
            f"{target_centers[i]}<br>"
            f"Dimensions: "
            f"{target_dimensions[i]}"
        )

        for i in range(num_targets)
    ],

    hoverinfo="text",

    name="Wildlife proxies",
)


# =========================================================
# START POSITION
# =========================================================

start_marker = go.Scatter3d(
    x=[df.iloc[0]["x"]],
    y=[df.iloc[0]["y"]],
    z=[df.iloc[0]["z"]],

    mode="markers+text",

    marker=dict(
        size=7,
        color="white",
        symbol="circle",
    ),

    text=["START"],

    textposition="bottom center",

    name="Starting position",
)


# =========================================================
# TRACE ORDER
# =========================================================

# 0 Ground
# 1 Trunks
# 2 Foliage
# 3 Route
# 4 Drone
# 5 Targets
# 6 Start marker

DYNAMIC_TRACES = [3, 4, 5]


# =========================================================
# ANIMATION FRAMES
# =========================================================

print("Building animation frames...")

frames = []

for i in range(len(df)):

    row = df.iloc[i]

    fractions = cumulative_visibility[i]

    observable_count = int(
        np.sum(fractions >= threshold)
    )

    title = (
        f"NBV Wildlife Exploration | "
        f"Step {int(row['step'])} | "
        f"Target visibility "
        f"{row['target_union_fraction']:.1%} | "
        f"Observable {observable_count}/{num_targets}"
    )

    frames.append(

        go.Frame(

            name=str(i),

            data=[

                # Route up to current step
                go.Scatter3d(
                    x=df["x"].iloc[:i+1],
                    y=df["y"].iloc[:i+1],
                    z=df["z"].iloc[:i+1],

                    mode="lines+markers",

                    line=dict(
                        color="#00ffae",
                        width=7
                    ),

                    marker=dict(
                        size=3,
                        color="#00ffae"
                    ),
                ),

                # Drone
                go.Scatter3d(
                    x=[row["x"]],
                    y=[row["y"]],
                    z=[row["z"]],

                    mode="markers",

                    marker=dict(
                        size=9,
                        color="#ffe600",
                        symbol="diamond",
                        line=dict(
                            color="black",
                            width=2
                        )
                    ),
                ),

                # Targets colored by accumulated visibility
                go.Scatter3d(
                    x=target_centers[:, 0],
                    y=target_centers[:, 1],
                    z=target_marker_z,

                    mode="markers+text",

                    marker=dict(
                        size=11,

                        color=[
                            target_color(v)
                            for v in fractions
                        ],

                        symbol="circle",

                        line=dict(
                            color="white",
                            width=2
                        ),
                    ),

                    text=target_labels(fractions),

                    textposition="top center",

                    hovertext=[
                        (
                            f"Wildlife proxy {t}<br>"
                            f"Visibility: {fractions[t]:.1%}<br>"
                            f"Threshold: {threshold:.0%}"
                        )

                        for t in range(num_targets)
                    ],

                    hoverinfo="text",
                ),

            ],

            traces=DYNAMIC_TRACES,

            layout=go.Layout(
                title=title
            ),
        )
    )


# =========================================================
# SLIDER
# =========================================================

slider_steps = []

for i in range(len(df)):

    slider_steps.append(

        dict(

            method="animate",

            label=str(
                int(df.iloc[i]["step"])
            ),

            args=[

                [str(i)],

                dict(

                    mode="immediate",

                    frame=dict(
                        duration=0,
                        redraw=True
                    ),

                    transition=dict(
                        duration=0
                    ),
                ),
            ],
        )
    )


# =========================================================
# FIGURE
# =========================================================

fig = go.Figure(

    data=[
        ground,
        trunks,
        foliage,
        route,
        drone,
        target_markers,
        start_marker,
    ],

    frames=frames,
)


fig.update_layout(

    title="NBV Wildlife Exploration",

    scene=dict(

        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        zaxis_title="Altitude (m)",

        aspectmode="data",

        camera=dict(

            eye=dict(
                x=1.7,
                y=1.7,
                z=1.2,
            )
        ),

        bgcolor="#142018",

        xaxis=dict(
            backgroundcolor="#18231b",
            gridcolor="#35483b",
        ),

        yaxis=dict(
            backgroundcolor="#18231b",
            gridcolor="#35483b",
        ),

        zaxis=dict(
            backgroundcolor="#18231b",
            gridcolor="#35483b",
        ),
    ),

    paper_bgcolor="#101710",

    font=dict(
        color="white"
    ),

    height=900,

    legend=dict(
        bgcolor="rgba(15,25,15,0.8)"
    ),

    updatemenus=[

        dict(

            type="buttons",

            showactive=False,

            x=0.05,
            y=1.08,

            buttons=[

                dict(
                    label="▶ Play",

                    method="animate",

                    args=[

                        None,

                        dict(
                            frame=dict(
                                duration=800,
                                redraw=True
                            ),

                            transition=dict(
                                duration=300
                            ),

                            fromcurrent=True,

                            mode="immediate",
                        ),
                    ],
                ),

                dict(
                    label="⏸ Pause",

                    method="animate",

                    args=[

                        [None],

                        dict(
                            mode="immediate",

                            frame=dict(
                                duration=0,
                                redraw=False
                            ),

                            transition=dict(
                                duration=0
                            ),
                        ),
                    ],
                ),
            ],
        )
    ],

    sliders=[

        dict(

            active=0,

            steps=slider_steps,

            x=0.1,
            y=0.02,

            len=0.85,

            currentvalue=dict(
                prefix="Exploration step: "
            ),
        )
    ],
)


# =========================================================
# EXPORT
# =========================================================

OUTPUT_HTML.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.write_html(
    str(OUTPUT_HTML),
    auto_open=True,
)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 60)

print("3D NBV REPLAY READY")

print("=" * 60)

print(f"Forest trees: {num_trees}")
print(f"Targets: {num_targets}")
print(f"Steps: {len(df)}")

print(
    f"Final cumulative target visibility: "
    f"{df.iloc[-1]['target_union_fraction']:.2%}"
)

print(
    f"Targets observable: "
    f"{np.sum(cumulative_visibility[-1] >= threshold)}/{num_targets}"
)

print(f"\nSaved to:\n{OUTPUT_HTML}")
print("=" * 60)