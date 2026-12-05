# Changes to the course version of pySLAM

The `pyslam` folder is pinned to a tagged version of pySLAM's course branch, `comp0227-2026`. This page
lists what changed for you in each version, newest first. The versions are named after the lab they were
made for (`comp0227-2026-lab02`, ...); until 13 October they were numbered (`comp0227-2026.3`, ...), and
the old numbers are given in brackets. To update to the latest one, from the
`COMP0227_26-27` folder:

```bash
git pull
git submodule update --init --depth 1 pyslam replica
cd pyslam
pixi run build          # always, on every platform (native Windows too, since comp0227-2026-lab05)
```

`build` brings the environment up to date and installs the new ready-made C++ modules; nothing you
installed before (models, data) is lost. **Do not skip it:** without it the C++ modules of your old
version keep running with the new code (since comp0227-2026-lab02 pySLAM warns about it).

## Assessment 3 (5 December 2026): pySLAM unchanged

**Updating**
- `git pull`. Nothing else: `pyslam` and `replica` stay where they were, and `pixi run build` has
  nothing new to do.

**What changed**
- `Assessments/Assessment_03/`: the sheet and `queryable_map.py`, the file you write your functions in.
- `sim/`: the Assessment 3 tools (`inventory.py`, `score_inventory.py`, `scene_graph.py`, `check_lift.py`,
  `make_route.py`, `make_floor_plan.py`); `explore_demo.py` and `preview_route.py` take the robot's size
  (`--radius`). See `sim/README.md`.
- `configs/`: the Assessment 3 routes and start pose, and the true graphs of room_0 and office_3.

## Renderer fix for WSL2 (1 December 2026): pySLAM unchanged

**Updating**
- `git pull`, then `git submodule update --init --depth 1 pyslam replica`: `replica` moves to the fixed
  renderer. `pixi run build` has nothing new to do: pySLAM stays at `comp0227-2026-lab06`.

**What changed**
- The simulator's renderer now works on WSL2, whose OpenGL is only version 4.1 (issue #5); on other
  machines it renders the same images as before, slightly faster.
- The Replica viewer (`replica/wgpu-renderer/viewer.py`) runs in pySLAM's environment on Wayland
  without crashing.

## Lab 07 (1 December 2026): pySLAM unchanged

**Updating**
- `git pull` brings the new tools; `git submodule update --init --depth 1 pyslam replica` and `pixi run build`
  have nothing new to do: pySLAM stays at `comp0227-2026-lab06`.

**Lab 07: open-vocabulary maps of rooms**
- New in `sim/`: `add_objects.py`, `make_boxes.py`, `clip_query.py`, `semantic_map.py` and `vggt_poses.py`.
  See [sim/README.md](./sim/README.md).
- Your file for Activity 4 is `Labs/Lab_07_-_Open-Vocabulary_Maps/fusion.py`.
- `export.py`: `objects.json` also lists the object ids seen in the frames that have no annotation.
- CLIP's weights (0.35 GB) download the first time you use it, into `~/.cache/clip`.

## comp0227-2026-lab06 (24 November 2026)

**Updating**
- Update with `git submodule update --init --depth 1 pyslam replica`: **`replica` is new**, the Replica
  renderer the simulator draws with (7 MB). Do not add `--recursive`. Then `pixi run build`, as always.
- pySLAM's code is Lab 05's. The default level gains the renderer's two packages (`wgpu-py`, `pyglfw`), so
  `build` installs them and downloads new ready-made C++ modules (about 30 MB); nothing compiles.
- On Linux, `-e full` gains `gsplat`, for training Gaussian splats on an NVIDIA GPU (Lab 06, Activity 4).
- Native Windows: on a UCL-managed laptop, Microsoft Defender may block the Python that pixi installs
  ("Access is denied"). Use WSL2 there.

**Lab 06: dense models of rooms**
- New folders `sim/` and `configs/`: a simulated robot in a Replica room, with pySLAM, and the tools to build
  dense models from its runs (`tsdf.py`, `splat.py`, `view_splat.py`). See [sim/README.md](./sim/README.md).
- The room and the provided run go in `data/` (not in the repository); the sheet says where to download them.

**Fixes**
- Linux, CPU levels: on a machine with a system-wide CUDA compiler (`/usr/bin/nvcc`), building pySLAM's C++
  core picked the system Python instead of pixi's and failed (`pyconfig.h: No such file`). If that happened to
  you, run `./clean.sh` in `pyslam`, then `pixi run build`.

## comp0227-2026-lab05 (2 November 2026)

**Updating**
- `pixi run build` after updating, as always. Native Windows now types the same commands as Linux and macOS:
  `pixi run build`, `pixi run slam`, `pixi run -e semantics ...`. `-e default-win` from earlier sheets still works.
- This version has new C++ modules, because of the freeze fix below. `build` downloads them ready-made (2-3 MB)
  on Linux, macOS and native Windows; nothing compiles.
- The `semantics` level gains one small package for the trackers, `lap` (1.4 MB), which pixi installs the first
  time you use the level after the update. The detector's weights are Lab 04's (`models-detection`).
- **Native Windows now has the `semantics` level**, with the detectors and trackers (YOLO, YOLOE, SAM, SORT,
  ByteTrack, BoT-SORT) and SegFormer and CLIP for segmentation. It runs on the CPU. The depth models, Detic and
  the other detectron2 methods are still Linux and macOS only, and say so.

**Lab 05: objects over time**
- `pixi run -e semantics object-tracking` tracks the objects of a sequence (`--tum`, `--video`, `--images`) with
  ByteTrack, BoT-SORT or SORT (`--tracker BYTETRACK|BOTSORT|SORT`) on YOLO's or YOLOE's detections, in two
  windows, `Tracks` and `Timeline`. `--second-stage off` turns off ByteTrack's and BoT-SORT's matching of
  low-score boxes. The trackers' settings files are `settings/trackers/bytetrack.yaml`, `botsort.yaml` and
  `sort.yaml`.
- `--predict own` uses `predict_box()` in `pyslam/semantics/track_utils.py`, the function you write in Activity 4.
- `--save DIR` keeps the tracks. `--evaluate DIR` scores a tracker on a MOTChallenge sequence (MOTA, IDF1, HOTA).
- `pixi run slam ... --tracks DIR` lifts the saved tracks into the map with each frame's pose and depth, draws
  each identity's path in the Map Viewer, and at the end merges the static tracks into objects
  (`--static-radius`, `--merge-radius`), with the merge of Lab 04's `--detections`.

**Fixes**
- **The freeze is fixed.** Now and then a SLAM run stopped advancing, used no CPU and ignored Ctrl-C. The cause
  was a deadlock between Python and the local map, and it no longer happens. If a run still freezes, close the
  terminal, run the command again, and tell us.
- macOS: `pixi run doctor` now reports hidden `.pth` files ("pyslam package"), which make Python ignore pySLAM's
  own install (`No module named 'pyslam'` outside the pySLAM folder). TROUBLESHOOTING gives the `chflags`
  command that fixes them.

## comp0227-2026-lab04 (27 October 2026)

**Updating**
- `pixi run build` after updating, as always. Nothing compiles: the ready-made C++ modules are those of Lab 02.
- Lab 04 needs the `semantics` level and three networks: `pixi run -e semantics models-detection` installs the
  level first if you do not have it (about 6 GB), then downloads the weights (0.35 GB) and checks each network
  (`3/3 components of 'detection' OK`). Part 2 also needs your copy of Replica `room0`; with `R` set to its
  folder, `pixi run -e semantics models-detection --set ../Labs/Lab_04_-_Things_in_Images/room0 --images $R`
  checks it (`4/4`).

**Lab 04: things in images, masks and boxes**
- `pixi run -e semantics object-detection` runs YOLO, YOLOE (classes named with `--prompt`) or SAM (a mask for
  `--point` or `--box`) on one image (`--test`, `--image`), on a labelled set (`--evaluate DIR --images PATH`:
  AP50 per class, mAP50 and mAP50:95), or on a sequence (`--tum`, `--video`, `--images`; `--save DIR` keeps
  the detections). `--nms own` uses `nms()` in `pyslam/semantics/detection_utils.py`, the function you write
  in Activity 5. `--list` lists the methods and COCO's 80 classes.
- The labelled set of Part 2 is in this repository, `Labs/Lab_04_-_Things_in_Images/room0`: the true boxes of
  59 Replica `room0` images. The images themselves come from your own copy of Replica.
- `pixi run slam ... --detections DIR` lifts the saved detections into the map with each frame's pose and
  depth, draws them in the Map Viewer, and at the end merges them into objects (`--merge-radius`,
  `--lift-depth median|centre`, `--min-score`).

**Semantic segmentation (Lab 02)**
- The `YOLO` method was given its images with red and blue swapped; it now gets them the right way round, so
  its results change.
- `semantic-segmentation` now says why a method cannot run: it needs another level, its models are not
  installed yet, or it does not exist on native Windows.
- `CLIP` runs through `open_clip` with the same OpenAI weight file (934 MB), with the same labels and speed;
  `f3rm` is no longer installed.

**Running**
- On native Windows, `slam-evaluation` now also keeps the thread stacks of a frozen run in its log.
- If a SLAM run stops part-way and uses no CPU (the rare freeze in `docs/TROUBLESHOOTING.md`), Ctrl-C does not
  stop it. Close the terminal (on Linux and macOS, Ctrl-\ also works), open a new one, set `R` and `S` again,
  and run the command again.

## comp0227-2026-lab03.1 (20 October 2026, hotfix)

**Updating**
- `pixi run build` after updating, as always. Nothing compiles: the ready-made C++ modules are those of Lab 02.
- If `pixi run -e depth models-depth` ended with `4/5 components of 'depth' OK` and `Not installed: RAFT-Stereo`,
  run it again after updating: it downloads only RAFT-Stereo's weights (192 MB). RAFT-Stereo is a stereo
  network that Lab 03 does not use, so the lab itself was not affected.

**Setting up**
- A fresh Ubuntu, such as a new WSL2 install, has no `unzip`. `pixi run -e depth models-depth` then could not
  unpack RAFT-Stereo's weights (`unzip: command not found`) and reported that component as not installed, and
  `scripts/download_replica.sh` would have stopped after its 12 GB download. Both now unpack the zip with
  Python when there is no `unzip`. Nothing else changed since comp0227-2026-lab03.

## comp0227-2026-lab03 (20 October 2026)

**Updating**
- `pixi run build` after updating, as always. Nothing compiles: the ready-made C++ modules are those of Lab 02.

**Lab 03: depth in images and in SLAM**
- `pixi run -e depth depth-prediction` predicts the depth of one image (`--test kitti`, `--image FILE`;
  `--method DEPTH_ANYTHING_V2 | DEPTH_ANYTHING_V3 | DEPTH_PRO`, `--scene indoor|outdoor`, `--size`) or of a
  whole sequence (`--tum`, `--video`, `--images`), scores it against the sequence's own depth images
  (AbsRel, delta < 1.25, median scale; as the network gives it and with its scale removed), and saves the
  maps for SLAM (`--save NAME`, read back with `--load NAME`). `--keypoints METHOD` reads the depth at the
  ORB keypoints through `pyslam/depth_estimation/depth_sampling.py`, the function you complete in Activity 6.
  `--list` lists the methods. `--load` runs at the default level, also on native Windows; the networks need
  the `depth` level (`pixi run -e depth models-depth`, about 7 GB of weights; `models-depth-small` installs
  only the small Depth Anything V2 models, 0.2 GB).
- `pixi run slam-evaluation --predicted-depth LIST` runs monocular, RGB-D and pseudo-RGB-D SLAM on a TUM
  sequence in one report; `pixi run python scripts/trajectory_errors.py RESULTS` recomputes every run's
  trajectory error without and with a fitted scale, and prints the scale.
- `--associations` and `--predicted-depth` accept the name of the list or a path inside the sequence folder.
  `--mask-classes "tv monitor"` (a class name with a space) now reaches SLAM intact.

**Depth networks in metres**
- Depth Anything V2's metric models gave depths 2x too short indoors and 1.6x too short outdoors (the wrong
  maximum depth), Depth Anything 3's metric scaling used the wrong focal length, and both were given BGR images as if
  RGB: all fixed. Depth Pro runs on a Mac's GPU (2 s per image instead of 37 s) and reports the focal length it
  used or estimated.

**Running**
- `slam-evaluation` stops a run that has frozen (the rare hang in docs/TROUBLESHOOTING.md) and runs it
  again once: a run that has had no new frame, written no file and used almost no CPU for 100 times its
  mean time per frame (at least a minute). The frozen run's log is kept as `logs/log_stalled_1.txt` in its
  folder, with every thread's stack on Linux and macOS: please send it to the course team.
  `--stall-factor N` changes the 100; `--stall-factor 0` turns the check off.

## comp0227-2026-lab02 (12 October 2026, updated 13 October; was comp0227-2026.3)

**Updating**
- pySLAM now prints a yellow warning, and `pixi run doctor` a FAIL, when its C++ modules are older than the
  code: run `pixi run build`. On a Mac, modules left over from before comp0227-2026-lab01 made SLAM
  spend about 7 minutes loading its vocabulary before the first frame, which looked like a hang.
- macOS: `pixi run doctor` finds the files of `.pixi` marked hidden, which stops windows from opening
  (`Could not find the Qt platform plugin "cocoa"`), and gives the fix: `chflags -R nohidden .pixi`.

**Lab 02: semantic segmentation**
- `pixi run semantic-segmentation` segments one image (`--test kitti`, `--image FILE`) or a sequence
  (`--video`, `--images`, `--tum`) and can save the label maps (`--save DIR`). DeepLabV3 runs at the
  default level; SegFormer, YOLO, RF-DETR, CLIP and Detic need the semantics level
  (`pixi run -e semantics ...`). `--list` lists the methods.
- `pixi run slam --semantic-mask DIR` keeps the detector off the masked classes (people and vehicles by
  default; `--mask-classes`, `--mask-dilation`, `--mask-after-init`), also on the right image of a stereo
  pair. `pixi run slam-evaluation --semantic-mask DIR` compares SLAM with and without the mask.

**Running**
- Monocular SLAM: the final trajectory's frames now follow the map's later scale changes (after a loop
  closure), as their keyframes do. The trajectory as ORB-SLAM2/3 compute it is saved next to it
  (`trajectory_final_as_tracked.txt`) with its error, to compare. Stereo and RGB-D are unchanged.
- Loop closing: when a new loop came while the global bundle adjustment of the previous one was still
  running, no later global bundle adjustment reached the map (Linux). Fixed.
- `slam-evaluation` finds KITTI sequences under `<dataset_base_path>/sequences/`, as SLAM does.
- `slam-evaluation` puts the report, the tables and the runs straight into `results/eval_<date>/`, as the
  lab sheets say (they were in a subfolder such as `video/` or `tum/`).
- The end of a run prints the share of the frames tracked next to the trajectory error, and warns when
  tracking was lost for more than 10% of the sequence: the error covers only the tracked frames, so a run
  that lost track early can show a small one. A run in which SLAM never initialised says so, instead of
  ending in a Python error.
- `report.html` says what each table is (ATE RMSE and max in metres, tracked and lost in % of the frames),
  which way is better, and shows the best value of each row in bold. On native Windows the report was not
  written at all; it is now.
- Windows PowerShell: an `associations.txt` made with `python scripts/associate.py ... > associations.txt`
  is saved as UTF-16, which SLAM could not read. It now can.
- docs/TROUBLESHOOTING.md: a rare hang part-way through a run (every thread idle), and what to do: stop it
  and run it again.

## comp0227-2026-lab01 (7 October 2026; was comp0227-2026.2)

**Windows without WSL2 (experimental).** pySLAM's default level now also runs on Windows itself, on the
CPU: about 15 GB of disk, and about 4 GB of memory for `pixi run slam` with its windows. It is meant for
laptops where WSL2 does not fit, and is experimental because it has not yet run on a slow laptop with
little memory. See [SETUP.md](./SETUP.md#windows-native-or-wsl2).

**Installing**
- Ready-made C++ modules for every supported system (Linux with or without an NVIDIA GPU, macOS, Windows):
  `pixi run build` no longer compiles anything, and takes minutes instead of up to an hour.
- One ORB vocabulary file for all systems (`ORBvoc.dbow3.bin`, a 31 MB download): it loads in a fraction
  of a second, also on macOS, where the old one took minutes.
- `pixi run models...` tries a broken download again after a pause, and says clearly what failed.
- `pixi run doctor` also runs on Windows; `pixi run doctor --run` shows the progress of its test run.

**Running**
- A quieter console: tracking's step-by-step messages go to `logs/tracking.log` (`--verbose` shows them
  again). The console keeps a progress line every 100 frames, warnings and errors.
- Monocular loop closing rejects loops with an implausible scale, and tracking restarts cleanly after the
  map is corrected: fewer lost frames after a loop closure, and a lower trajectory error on long sequences.
- Less memory for the windows on macOS and Windows.
- The TensorFlow-based features (DELF, LF-Net, ContextDesc, GeoDesc, and HDC-DELF place recognition) are
  available on Linux and macOS with `pixi run models-tf`; pySLAM runs them in an environment of their own.

## comp0227-2026-lab00 (6 October 2026; was comp0227-2026.1)

The version the course started with: installation with pixi, and ready-made C++ modules for Linux and
macOS. Compared with upstream pySLAM it fixes, among others: memory leaks (the main process grew to over
6 GB on KITTI 06), a crash from a race between keyframe updates, a deadlock in the global bundle
adjustment, loop closing with features other than ORB, the pure-Python core, and Ctrl+Z freezing a run
(it is now ignored). Settings files without the image size work, as in ORB-SLAM2.

Tracking waits while the global bundle adjustment corrects the map after a loop closure. Before, the
correction could be held up for a long time, and tracking was lost after the loop. (This fix came on the
morning of Lab 00 as comp0227-2026.1; the version before it, comp0227-2026.0, is no longer tagged.)
