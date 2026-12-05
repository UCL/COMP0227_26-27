"""Assessment 3: your functions. The tools call them from this file:

    inventory.py    lift_detections(), associate_detections_with_objects(), fit_box_to_object()
                    (Part 1: the inventory)
    scene_graph.py  compute_relationships_between_objects(), compute_blocking_relationships(),
                    cannot_be_carried_out(), carrying_order()
                    (Part 2: what rests on what; clearing the room)

Until you write them, each is a placeholder that returns something of the right form but naive, so the whole
pipeline runs from the start (and scores badly): replace them one at a time, and watch the scores change. The tools' own helpers are yours to
use (import them as below): inventory.py's voxels() and dilate() and its constants; score_inventory.py's
footprint() (a box's corners seen from above), area(), clip() (the overlap of two footprints) and z_range();
scene_graph.py's supports() and rests_on(). Replica's world has z up, in metres.
"""
from __future__ import annotations

import numpy as np

from inventory import ERODE, MAX_DEPTH, MIN_PIXELS, STRIDE, VOXEL, dilate, voxels  # noqa: F401
from scene_graph import MIN_OVER, NEAR, ON_GAP, SEAT, rests_on, supports  # noqa: F401
from score_inventory import area, clip, footprint, z_range  # noqa: F401

_warned: set = set()


def _placeholder(name: str) -> None:
    if name not in _warned:
        _warned.add(name)
        print(f"\033[93mAssessment 3: {name}() in queryable_map.py is still the placeholder\033[0m")


# ---------------------------------------------------------------------------------------------
# Part 1: the inventory
# ---------------------------------------------------------------------------------------------

def lift_detections(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, T_world_camera: np.ndarray) -> np.ndarray | None:
    """The 3D points of a detection, in the world: an N x 3 array, or None if too little of it can be lifted.

    mask: H x W bool, the detection's pixels. depth: H x W, metres along the camera's z (0: no depth).
    K: 3 x 3 intrinsics. T_world_camera: 4 x 4, the camera's pose (camera to world), true or pySLAM's.
    Think about the mask's edge (it often lies on what is behind the object), depth far from the rest of the
    mask's, and how many pixels you need (MIN_PIXELS, MAX_DEPTH, ERODE, STRIDE are suggestions)."""
    _placeholder("lift_detections")  # placeholder: one point, 1 m in front of the camera
    return (T_world_camera @ np.array([0.0, 0.0, 1.0, 1.0]))[None, :3]


def associate_detections_with_objects(cls: str, cells: set, centre: np.ndarray, objects: list[dict], min_overlap: float, radius: float):
    """The object of `objects` that a new detection belongs to, or None to start a new object.

    cls: the detection's class. cells: its points' voxels (voxels(): VOXEL-sized cells, as (i, j, k) tuples).
    centre: the median of its points. Each object is a dict with "class", "cells" (its voxels so far),
    "dilated" (those and their neighbours), "centre", "frames" (the frames it was seen in) and "points".
    min_overlap and radius: inventory.py's --min-overlap and --radius, if your rule needs them."""
    _placeholder("associate_detections_with_objects")  # placeholder: one object per class
    return next((o for o in objects if o["class"] == cls), None)


def fit_box_to_object(points: np.ndarray) -> dict:
    """A box round an object's points (M x 3, world), upright (z up): a dict with "center" (3,), "sizes" (3,)
    (along the box's own axes: x, y, z), "rotation" (3 x 3, the box's axes as columns, a turn about z only)
    and "yaw" (radians, that turn)."""
    _placeholder("fit_box_to_object")  # placeholder: a 0.5 m cube at the points' mean
    return dict(center=points.mean(axis=0), sizes=np.full(3, 0.5), rotation=np.eye(3), yaw=0.0)


# ---------------------------------------------------------------------------------------------
# Part 2: the scene graph
# ---------------------------------------------------------------------------------------------

def compute_relationships_between_objects(nodes: list[dict]) -> list[dict]:
    """The edges between the objects: a list of {"subject": id, "relation": "on" or "next to", "object": id}.

    Each node is a dict with "id", "label" (Replica's class name), "center", "sizes", "rotation" and
    "corners" (the box's 8 corners). "A on B": A rests on B; give each A at most one B (what it rests on
    directly: a book on a book on a table is on the book). The true graph is made with the model answer's
    rule from the true boxes: check yours on them with scene_graph.py EXPORT/objects.json."""
    _placeholder("compute_relationships_between_objects")  # placeholder: no edges
    return []


def compute_blocking_relationships(nodes: list[dict], edges: list[dict], plan: dict) -> list[dict]:
    """What must be moved first: a list of {"subject": B, "relation": "blocks", "object": A}, by node id, for
    each object B that must be moved out of the way before A can be carried out of the room.

    The nodes are as above, and the edges are those of your compute_relationships_between_objects(). The plan is the room's floor without its furniture (the run's floor_plan.png and
    floor_plan.json): "free", an (H, W) bool array, True where there is floor and no wall, row r and column c
    being the cell centred on x = x0 + (c + 0.5) * cell, y = y0 + (r + 0.5) * cell; "cell", "x0", "y0" (m);
    "floor_z", the floor's height; "doors", a list holding one {"x", "y"}, the centre of the door the robot must use; "carry_width" (m),
    how wide a path the robot needs to carry an object out; and "fixed_classes", the classes (Replica's names,
    as in each node's "label") of the objects too heavy to move: they stay, are worked round like the walls,
    and are never in these edges. Every object is carried along a path carry_width wide from where it is to a
    door; what rests on something goes before what it rests on. Note that your boxes may not reach down to the floor (the camera
    sees the tops of things)."""
    _placeholder("compute_blocking_relationships")  # placeholder: nothing blocks anything
    return []


def cannot_be_carried_out(nodes: list[dict], edges: list[dict], plan: dict) -> list[int]:
    """Which objects can the robot not carry out of the door? A list of node ids: the heavy ones
    (plan["fixed_classes"]: they are not scored, as you are given them), and the light ones that the walls and
    the heavy objects close off from the door. Light objects resting on a heavy one can be carried out, if the
    robot can get to them. The nodes and plan are as above; the edges are yours, with the "blocks" edges added."""
    _placeholder("cannot_be_carried_out")  # placeholder: everything can be carried out
    return []


def carrying_order(nodes: list[dict], edges: list[dict]) -> list[int]:
    """In what order should the objects be carried out? A list of the nodes' ids, first first. Objects that
    cannot be carried out may be included or left out: the score leaves them out. What is scored:
    whatever rests on something is carried out before what it rests on (the books before the table they are on),
    directly or through others; and whatever blocks an object's path is moved before it, unless they
    block each other, directly or through others (then either order counts). Beyond that the order is yours: say in the report what
    else decides it."""
    _placeholder("carrying_order")  # placeholder: in the inventory's order
    return [n["id"] for n in nodes]
