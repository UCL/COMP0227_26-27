"""A scene graph of the room: the inventory's objects as nodes, and how they stand to each other as edges.

    python sim/scene_graph.py EXPORT/inventory_DET_true.json [--query "book on table"] [--score]
    python sim/scene_graph.py EXPORT/objects.json --query "book on table"          # the true graph

In the spirit of ConceptGraphs (Gu et al., ICRA 2024), which builds a graph of the objects it maps and
answers questions about it: there, the edges between nearby objects are labelled by a language model
from the objects' captions; here they come from the geometry of the boxes, so that they can be checked
against the room's annotations, and the questions are written in a fixed form.

Edges (all from upright boxes, Replica's z up):
  A on B       A rests on B: most of A's footprint lies over B's, B is lower (its centre is below A's)
               and at least as large seen from above, and A's bottom is no more than ON_GAP above B's
               top and not below B's bottom (a cushion sits inside the sofa's box, whose top is the
               backrest), and B's centre is no more than SEAT above A's bottom (else the box of a lamp
               arching over the sofa would carry its cushions). Of several such B, the highest: a book
               on a book on a table is on the book.
  A next to B  neither is on the other, their heights overlap, and their footprints, each widened by
               NEAR/2, overlap.
  B blocks A   B must be moved before A can be carried out of the room (compute_blocking_relationships(),
               on the run's floor plan, floor_plan.png and floor_plan.json, if it has one).

Heavy objects: some classes (FIXED_CLASSES, by Replica's name) are too heavy to move. They stay where they
are, obstacles like the walls: they are never in a "blocks" edge and are not carried out. The light objects
standing on the floor that walls and heavy objects close off from the door, and whatever rests on them,
cannot be carried out either (cannot_be_carried_out(), on the floor plan; it may list the heavy objects too,
which are not scored). What rests on a heavy object that the robot can get to is carried out.

Queries: "WHAT on WHERE", e.g. "book on table" or "* on cabinet": for every object of class WHERE, the
objects of class WHAT that rest on it, directly or through others (the books of a stack on the table
count, and the pot on the top book). Classes are Replica's names (the inventory's detector names are
mapped back through its class map).

With --score (an inventory): the graph is compared with the true graph through the inventory's matches
(score_inventory.py's EXPORT/inventory_..._score.json): an "on" edge is right if its two objects are
matched and the first rests on the second in the true graph, directly or through others; a "blocks" edge
if the true graph has it between the two; the true edges between objects of the inventory's classes are
the ones to find; an object that cannot be carried out is right if it is matched to one that cannot in
the true graph. The query, if given, is answered on both graphs, true object by true object.

The true graph is the run's true_graph.json, or, for a room whose shipped true_graph.json predates the
fixed objects (it has no "trapped"), configs/true_graph_<scene>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import assessment
from assessment import ROOT
from score_inventory import area, clip, footprint, z_range

ON_GAP = 0.08         # m: A's bottom at most this far above B's top
SEAT = 0.10           # m: B's centre at most this far above A's bottom (an armchair's cushion: 6 cm; a floor
                      # lamp arching over the sofa, whose box holds the sofa's cushions: 17-19 cm)
MIN_OVER = 0.5        # the fraction of A's footprint that must lie over B's
NEAR = 0.3            # m: "next to" when the footprints come within this of each other
STRUCTURE = {"wall", "floor", "ceiling", "window", "blinds", "undefined", "wall-plug", "switch", "vent", "door",
             "pillar", "rug", "picture", "stair", "handrail"}  # not objects that things rest on or that one
                                                                # asks about here, nor that one moves
FIXED_CLASSES = {"sofa", "cabinet", "base-cabinet", "wall-cabinet", "shelf", "tv-stand", "refrigerator", "countertop",
                 "sink", "stair", "pillar", "bed"}  # too heavy to move: they stay, obstacles like the walls


def load_nodes(path: str | Path) -> tuple[list[dict], dict]:
    """The objects of an inventory (inventory.py) or of the truth (objects.json), as nodes with a label in
    Replica's names. Returns (nodes, the file's settings or {})."""
    data = json.loads(Path(path).read_text())
    settings = data.get("settings", {})
    class_map = settings.get("class_map")
    back = {}
    if class_map:  # the detector's name -> Replica's (the first one, where several map to one)
        for replica, det in class_map.items():
            back.setdefault(det, replica)
    nodes = []
    for o in data["objects"]:
        label = back.get(o["class"], o["class"]) if class_map else o["class"]
        if label in STRUCTURE:
            continue
        nodes.append({"id": o["id"], "label": label, "class": o["class"], "center": o["center"], "sizes": o["sizes"],
                      "rotation": o["rotation"], "corners": o["corners"]})
    return nodes, settings


def widened(o: dict, by: float) -> dict:
    return dict(o, sizes=(np.asarray(o["sizes"]) + by).tolist())


def compute_relationships_between_objects(nodes: list[dict]) -> list[dict]:
    """The edges of the graph: {"subject", "relation", "object"} by node id. Yours: queryable_map.py."""
    return assessment.required(assessment.code().compute_relationships_between_objects(nodes), "compute_relationships_between_objects")


def load_plan(export: str | Path) -> dict | None:
    """The run's floor plan (make_floor_plan.py): floor_plan.json's fields, "free", an (H, W) bool array
    from floor_plan.png, and "fixed_classes", the classes that cannot be moved (Replica's names: compare
    them with a node's "label"). None if the run has none."""
    export = Path(export)
    if not (export / "floor_plan.json").exists():
        return None
    plan = json.loads((export / "floor_plan.json").read_text())
    plan["free"] = cv2.imread(str(export / "floor_plan.png"), cv2.IMREAD_GRAYSCALE) > 127
    plan["fixed_classes"] = sorted(FIXED_CLASSES)
    return plan


def compute_blocking_relationships(nodes: list[dict], edges: list[dict], plan: dict) -> list[dict]:
    """"B blocks A" edges: {"subject": B, "relation": "blocks", "object": A}. Yours: queryable_map.py."""
    if not hasattr(assessment.code(), "compute_blocking_relationships"):
        print(f"\033[93mno compute_blocking_relationships() in {assessment.path()}: no 'blocks' edges\033[0m")
        return []
    return assessment.required(assessment.code().compute_blocking_relationships(nodes, edges, plan),
                               "compute_blocking_relationships")


def cannot_be_carried_out(nodes: list[dict], edges: list[dict], plan: dict) -> list[int]:
    """The light objects that walls and heavy objects close off from the door, and what rests on them, by node
    id. Yours: queryable_map.py, which may list the heavy objects too: they are dropped here, as they are given."""
    if not hasattr(assessment.code(), "cannot_be_carried_out"):
        print(f"\033[93mno cannot_be_carried_out() in {assessment.path()}: nothing closed in\033[0m")
        return []
    heavy = {n["id"] for n in nodes if n["label"] in FIXED_CLASSES}
    ids = assessment.required(assessment.code().cannot_be_carried_out(nodes, edges, plan), "cannot_be_carried_out")
    return [int(k) for k in ids if int(k) not in heavy]


def not_carried(nodes: list[dict], trapped) -> set[int]:
    """The ids of the objects that are not carried out: the heavy ones (by label) and those closed in."""
    return {n["id"] for n in nodes if n["label"] in FIXED_CLASSES} | set(trapped)


def without(pairs: list[tuple[int, int]], out: set[int]) -> list[tuple[int, int]]:
    return [(a, b) for a, b in pairs if a not in out and b not in out]


def blocking_pairs(edges: list[dict]) -> tuple[list[tuple[int, int]], int]:
    """The (B, A) of the "blocks" edges that are not in a cycle (B blocks A, directly or through others, and
    A blocks B), and how many are."""
    nxt: dict[int, set] = {}
    for e in edges:
        if e["relation"] == "blocks":
            nxt.setdefault(e["subject"], set()).add(e["object"])

    def reaches(a, b):
        seen, todo = set(), [a]
        while todo:
            k = todo.pop()
            for j in nxt.get(k, ()):
                if j == b:
                    return True
                if j not in seen:
                    seen.add(j)
                    todo.append(j)
        return False
    pairs = [(e["subject"], e["object"]) for e in edges if e["relation"] == "blocks"]
    acyclic = [(b, a) for b, a in pairs if not reaches(a, b)]
    return acyclic, len(pairs) - len(acyclic)


def supports(edges: list[dict]) -> dict[int, int]:
    return {e["subject"]: e["object"] for e in edges if e["relation"] == "on"}


def rests_on(a: int, b: int, on: dict[int, int]) -> bool:
    """Whether a rests on b, directly or through others."""
    seen = set()
    while a in on and a not in seen:
        seen.add(a)
        a = on[a]
        if a == b:
            return True
    return False


def answer(query: str, nodes: list[dict], edges: list[dict]) -> list[tuple[dict, list[dict]]]:
    """'WHAT on WHERE': for each node labelled WHERE, the nodes labelled WHAT ('*': any) resting on it."""
    what, where = (s.strip() for s in query.split(" on ", 1))
    on = supports(edges)
    out = []
    for b in (n for n in nodes if n["label"] == where):
        out.append((b, [a for a in nodes if (what == "*" or a["label"] == what) and rests_on(a["id"], b["id"], on)]))
    return out


def carrying_order(nodes: list[dict], edges: list[dict]) -> list[int]:
    """The order to carry the objects out in (node ids, first first). Yours: queryable_map.py (None if it has
    none)."""
    f = getattr(assessment.code(), "carrying_order", None)
    return f(nodes, edges) if f else None


def order_score(order: list[int], pairs: list[tuple[int, int]]) -> tuple[int, int]:
    """(right, of): of the pairs (A, B) with A resting on B, directly or through others, and both in the order,
    how many the order carries A out before B."""
    pos = {k: i for i, k in enumerate(order)}
    both = [(a, b) for a, b in pairs if a in pos and b in pos]
    return sum(pos[a] < pos[b] for a, b in both), len(both)


def resting_pairs(nodes: list[dict], edges: list[dict]) -> list[tuple[int, int]]:
    on = supports(edges)
    return [(a["id"], b["id"]) for a in nodes for b in nodes if a is not b and rests_on(a["id"], b["id"], on)]


def scene_name(export: str | Path) -> str | None:
    """The Replica scene of a run (e.g. "room_0"), from its run.json; None if it does not say."""
    run = Path(export) / "run.json"
    scene = json.loads(run.read_text()).get("run", {}).get("scene") if run.exists() else None
    return Path(scene).name if scene else None


def true_graph_data(export: str | Path) -> dict | None:
    """true_graph.json of the run, if it has the fixed objects ("trapped"); else the scene's
    configs/true_graph_<scene>.json (the shipped runs' true graphs predate them); else None."""
    own = Path(export) / "true_graph.json"
    if own.exists():
        data = json.loads(own.read_text())
        if "trapped" in data:
            return data
    scene = scene_name(export)
    other = ROOT / "configs" / f"true_graph_{scene}.json"
    return json.loads(other.read_text()) if scene and other.exists() else None


def true_graph(export: str | Path) -> tuple[list[dict], list[dict], list[int]]:
    """The room's true graph: its annotated objects (objects.json), the edges between them made by the
    model answer (true_graph.json, which comes with the room) and the objects that cannot be carried out."""
    export = Path(export)
    data = true_graph_data(export)
    if data is None:
        why = "an old true_graph.json (no \"trapped\")" if (export / "true_graph.json").exists() else "no true_graph.json"
        raise SystemExit(f"{export} has {why}, and no configs/true_graph_<scene>.json for its scene "
                         f"({scene_name(export)}) (it comes with the provided runs)")
    nodes, _ = load_nodes(export / "objects.json")
    return nodes, data["edges"], data.get("trapped", [])


def describe(n: dict) -> str:
    return f"{n['label']} {n['id']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("objects", help="an inventory (inventory.py) or the truth (EXPORT/objects.json)")
    ap.add_argument("--query", help='"WHAT on WHERE", e.g. "book on table" or "* on cabinet" (Replica\'s class names)')
    ap.add_argument("--score", action="store_true", help="an inventory: compare its graph with the true one (see above)")
    ap.add_argument("--write-truth", action="store_true", help=argparse.SUPPRESS)  # staff: objects.json -> true_graph.json
    ap.add_argument("--code", help="the file with your functions (default: Assessments/Assessment_03/queryable_map.py)")
    args = ap.parse_args()
    assessment.use(args.code)

    nodes, settings = load_nodes(args.objects)
    edges = compute_relationships_between_objects(nodes)
    plan = load_plan(settings.get("export") or Path(args.objects).parent)
    trapped = []
    if plan is not None:
        edges = edges + compute_blocking_relationships(nodes, edges, plan)
        trapped = cannot_be_carried_out(nodes, edges, plan)
    if args.write_truth:  # with the model answer's compute_relationships_between_objects(): the true graph that comes with the room
        out = Path(args.objects).with_name("true_graph.json")
        out.write_text(json.dumps({"edges": edges, "trapped": sorted(trapped), "fixed_classes": sorted(FIXED_CLASSES),
                                   "made_by": str(assessment.path())}, indent=1))
        print(f"true graph: {sum(e['relation'] == 'on' for e in edges)} 'on' and "
              f"{sum(e['relation'] == 'blocks' for e in edges)} 'blocks' edges, {len(trapped)} objects closed in, "
              f"written to {out}")
        return
    by_id = {n["id"]: n for n in nodes}
    n_on = sum(e["relation"] == "on" for e in edges)
    n_blocks = sum(e["relation"] == "blocks" for e in edges)
    out = Path(args.objects).with_name(Path(args.objects).stem + "_graph.json")
    out.write_text(json.dumps({"nodes": [{k: n[k] for k in ("id", "label", "class", "center", "sizes")} for n in nodes],
                               "edges": edges, "trapped": sorted(trapped),
                               "settings": {"on_gap": ON_GAP, "min_over": MIN_OVER, "near": NEAR}}, indent=1))
    print(f"{len(nodes)} objects, {n_on} 'on', {len(edges) - n_on - n_blocks} 'next to' and {n_blocks} 'blocks' edges; "
          f"written to {out}" + ("" if plan is not None else " (no floor plan: no 'blocks' edges)"))
    for e in edges:
        if e["relation"] in ("on", "blocks"):
            print(f"  {describe(by_id[e['subject']])} {e['relation']} {describe(by_id[e['object']])}")
    if trapped:
        print(f"cannot be carried out: {', '.join(describe(by_id[k]) for k in sorted(trapped) if k in by_id)}")

    truth_data = true_graph_data(Path(args.objects).parent) if not settings else None
    if truth_data is not None:
        # the room's true objects: compare these edges with the true graph's (a check of compute_relationships_between_objects() alone)
        truth, ttrapped = truth_data["edges"], set(truth_data.get("trapped", []))
        key = lambda e: (e["subject"], e["relation"], e["object"]) if e["relation"] != "next to" else \
            (min(e["subject"], e["object"]), "next to", max(e["subject"], e["object"]))
        mine, true = {key(e) for e in edges}, {key(e) for e in truth}
        for rel in ("on", "next to", "blocks"):
            m, t = {k for k in mine if k[1] == rel}, {k for k in true if k[1] == rel}
            print(f"\033[92mSummary: '{rel}' on the true objects: {len(m & t)} of your {len(m)} edges are in the true graph, "
                  f"which has {len(t)}\033[0m")
            for k in sorted(t - m):
                print(f"  missed: {describe(by_id[k[0]])} {rel} {describe(by_id[k[2]])}")
            for k in sorted(m - t):
                print(f"  extra:  {describe(by_id[k[0]])} {rel} {describe(by_id[k[2]])}")
        mine_t = set(trapped)
        print(f"\033[92mSummary: cannot be carried out, on the true objects: {len(mine_t & ttrapped)} of your {len(mine_t)} "
              f"are in the true graph, which has {len(ttrapped)}\033[0m")
        for k in sorted(ttrapped - mine_t):
            print(f"  missed: {describe(by_id[k])}")
        for k in sorted(mine_t - ttrapped):
            print(f"  extra:  {describe(by_id[k])}")
        order = carrying_order(nodes, edges)
        if order is not None:
            out_t = not_carried(nodes, ttrapped)
            right, of = order_score(order, without(resting_pairs(nodes, truth), out_t))
            bpairs, cyclic = blocking_pairs(truth)
            bright, bof = order_score(order, without(bpairs, out_t))
            print(f"\033[92mSummary: removal order on the true objects: {right} of {of} things resting on others carried "
                  f"out before what they rest on; {bright} of {bof} blocking objects moved before what they block "
                  f"(and {cyclic} 'blocks' edges in cycles, either way)\033[0m")

    if args.query:
        print(f"Query: {args.query}")
        for b, items in answer(args.query, nodes, edges):
            print(f"  {describe(b)}: {len(items)}" + (f" ({', '.join(describe(a) for a in items)})" if items else ""))

    if args.score:
        if not settings:
            raise SystemExit("--score is for an inventory (it needs the inventory's settings and matches)")
        inv_path = Path(args.objects)
        matches = json.loads(inv_path.with_name(inv_path.stem + "_score.json").read_text())["matches"]
        to_true = {m["inventory_id"]: m["true_id"] for m in matches}
        tnodes, tedges, ttrapped = true_graph(settings["export"])
        ton = supports(tedges)
        tby = {n["id"]: n for n in tnodes}
        detectable = set(settings["class_map"])
        right = [e for e in edges if e["relation"] == "on" and e["subject"] in to_true and e["object"] in to_true
                 and rests_on(to_true[e["subject"]], to_true[e["object"]], ton)]
        found_inv = [(to_true[e["subject"]], to_true[e["object"]]) for e in right]
        on_true = [e for e in tedges if e["relation"] == "on" and tby[e["subject"]]["label"] in detectable
                   and tby[e["object"]]["label"] in detectable]
        # a true edge is found if a right predicted edge joins its two objects (or the subject rests, through
        # a merged stack, on the object)
        inv_on = supports([{"subject": to_true[e["subject"]], "relation": "on", "object": to_true[e["object"]]}
                           for e in edges if e["relation"] == "on" and e["subject"] in to_true and e["object"] in to_true])
        found = [e for e in on_true if rests_on(e["subject"], e["object"], inv_on)]
        print(f"\033[92mSummary: edges 'on': {len(right)} of {n_on} right; {len(found)} of {len(on_true)} true edges between objects of "
              f"the inventory's classes found\033[0m")
        # why each true edge was missed: an object missing from the inventory (the inventory's fault), or both
        # there and the edge not made (the rule's, or the boxes')
        in_inv = set(to_true.values())
        why = {"found": 0, "subject not in the inventory": 0, "object not in the inventory": 0,
               "both in the inventory, no edge": 0}
        for e in on_true:
            if e in found:
                mark = "found"
            elif e["subject"] not in in_inv:
                mark = "subject not in the inventory"
            elif e["object"] not in in_inv:
                mark = "object not in the inventory"
            else:
                mark = "both in the inventory, no edge"
            why[mark] += 1
            print(f"  true: {describe(tby[e['subject']])} on {describe(tby[e['object']])}: {mark}")
        print("\033[92mSummary: true 'on' edges: " + ", ".join(f"{v} {k}" for k, v in why.items()) + "\033[0m")
        # "blocks": right if the true graph has the edge between the matched objects
        tblocks = {(e["subject"], e["object"]) for e in tedges if e["relation"] == "blocks"}
        pblocks = {(to_true[e["subject"]], to_true[e["object"]]) for e in edges
                   if e["relation"] == "blocks" and e["subject"] in to_true and e["object"] in to_true}
        b_right = sum(1 for e in edges if e["relation"] == "blocks" and e["subject"] in to_true
                      and e["object"] in to_true and (to_true[e["subject"]], to_true[e["object"]]) in tblocks)
        b_true = [(b, a) for b, a in tblocks if tby[b]["label"] in detectable and tby[a]["label"] in detectable]
        bwhy = {"found": 0, "subject not in the inventory": 0, "object not in the inventory": 0,
                "both in the inventory, no edge": 0}
        for b, a in sorted(b_true):
            mark = "found" if (b, a) in pblocks else "subject not in the inventory" if b not in in_inv else \
                "object not in the inventory" if a not in in_inv else "both in the inventory, no edge"
            bwhy[mark] += 1
            print(f"  true: {describe(tby[b])} blocks {describe(tby[a])}: {mark}")
        print(f"\033[92mSummary: edges 'blocks': {b_right} of {n_blocks} right; {bwhy['found']} of {len(b_true)} true edges "
              f"between objects of the inventory's classes found\033[0m")
        print("\033[92mSummary: true 'blocks' edges: " + ", ".join(f"{v} {k}" for k, v in bwhy.items()) + "\033[0m")
        # cannot be carried out: right if matched to a true object that cannot be
        ttrapped = set(ttrapped)
        ptrapped = {to_true[k] for k in trapped if k in to_true}
        t_right = sum(1 for k in trapped if k in to_true and to_true[k] in ttrapped)
        t_true = {k for k in ttrapped if tby[k]["label"] in detectable}
        t_found = t_true & ptrapped
        for k in sorted(t_true):
            mark = "found" if k in t_found else "not in the inventory" if k not in in_inv else "in the inventory, not found"
            print(f"  true: {describe(tby[k])} cannot be carried out: {mark}")
        print(f"\033[92mSummary: cannot be carried out: {t_right} of {len(trapped)} right; {len(t_found)} of {len(t_true)} true "
              f"ones of the inventory's classes found\033[0m")
        if args.query:
            what, where = (s.strip() for s in args.query.split(" on ", 1))
            pred = {to_true.get(b["id"]): len(items) for b, items in answer(args.query, nodes, edges)}
            print(f"Query on the true objects: {args.query}")
            ok = 0
            truth_answers = answer(args.query, tnodes, tedges)
            for b, items in truth_answers:
                p = pred.get(b["id"])
                ok += p == len(items)
                print(f"  {describe(b)}: true {len(items)}, inventory " + ("(not in the inventory)" if p is None else str(p)))
            print(f"Summary: {ok} of {len(truth_answers)} {where}s with the right count of {what}")
        order = carrying_order(nodes, edges)
        order = [to_true[k] for k in order if k in to_true] if order is not None else None
        out_t = not_carried(tnodes, ttrapped)
        kept, of = order_score(order, without(resting_pairs(tnodes, tedges), out_t)) if order is not None else (0, 0)
        bpairs, cyclic = blocking_pairs(tedges)
        bkept, bof = order_score(order, without(bpairs, out_t)) if order is not None else (0, 0)
        if order is not None:
            print(f"\033[92mSummary: removal order of the matched objects: {kept} of {of} things resting on others "
                  f"carried out before what they rest on; {bkept} of {bof} blocking objects moved before what they "
                  f"block\033[0m")
        out.with_name(out.stem + "_score.json").write_text(json.dumps(
            {"on_right": len(right), "on_predicted": n_on, "on_true": len(on_true), "on_found": len(found),
             "on_missed": {k: v for k, v in why.items() if k != "found"},
             "blocks_right": b_right, "blocks_predicted": n_blocks, "blocks_true": len(b_true),
             "blocks_found": bwhy["found"], "blocks_missed": {k: v for k, v in bwhy.items() if k != "found"},
             "trapped_right": t_right, "trapped_predicted": len(trapped), "trapped_true": len(t_true),
             "trapped_found": len(t_found),
             "removal_on": [kept, of], "removal_blocks": [bkept, bof]}, indent=1))


if __name__ == "__main__":
    main()
