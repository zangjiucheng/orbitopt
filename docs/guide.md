---
title: Mission Control
nav_order: 3
permalink: /guide.html
description: Use the 3D view, timeline and verification reports in Mission Control.
---

# Using Mission Control

Mission Control links a 3D view, timeline, charts and verification reports.
[Install orbitopt](quickstart.md#installation), then run `orbitopt`.

## Home

Mission Control opens on **Home**, a page with three cards:

- **Mission Control:** open any built-in mission directly, or enter the
  **Missions** workspace.
- **Flight Lab:** open **Runs**, **Vehicles** or **Compare**.
- **Optimization Studio:** open **Optimize**, **Robust** or Preferences.

Home loads no 3D engine, so the window is ready in about a second. PyVista and
VTK load the first time you open a mission or a flight run; the badge at the
bottom right changes from **3D ENGINE · STANDBY** to **READY**. Optimize,
Robust, Vehicles and Compare never load them. Click the **ORBITOPT** mark in
the top bar, or press **Command/Ctrl+0**, to return to Home.

<figure>
<img src="assets/mission-control-landing.png" alt="Mission Control's Home page with cards for Mission Control, Flight Lab and the Optimization Studio" />
</figure>

<figure>
<img src="assets/mission-control-starship-landing.png" alt="Mission Control showing a Starship landing scene and its timeline" />
<figcaption>Sentinel-2 cloudless 2024 by EOX IT Services GmbH, containing modified Copernicus Sentinel data 2024 (CC BY-NC-SA 4.0).</figcaption>
</figure>

## Install and open

Built-in scenes open from packaged data. The title bar offers to recompute a
scene if it was made with older code; computed scenes are cached. Open a JSON
scene with *File › Open scene file…*, or use `orbitopt view <mission>` for the
single-scene viewer.

## The window

- **Workspace bar:** switch between **Missions**, **Runs**, **Vehicles**,
  **Compare**, **Optimize**, **Robust**, **Environment** and **Multi-body**. Runs, Vehicles and Compare are the
  [Flight Lab](flightlab.md) views; Optimize is the
  [Optimization Studio](agent/studio.md). The **ORBITOPT** mark returns to Home.
- **Context list:** select a mission, saved run or catalog vehicle.
- **3D view:** select a body; use **CENTER** to change the reference body.
- **Charts:** click or drag the distance chart to change time; the launch-window
  chart shows screened candidates when available.
- **Inspector:** in Missions, inspect bodies, maneuvers and the selected
  candidate. Runs uses **Flight** for flight data. **Verification** shows
  checks and tolerances in both workspaces.
- **Timeline:** play, scrub and zoom through the mission.
- **Bodies strip above the plots:** focus and follow a body or site without
  changing Inspector tabs. In Runs, double-click a telemetry plot to expand it;
  scroll to zoom, right-drag to pan and hover for exact values.

Panels share the selected body and mission time. The breadcrumb shows the
current workspace and selection. Use the top-bar panel buttons to show or
hide the context list and inspector; `I` also toggles the inspector.

Press **Command/Ctrl+K** to search missions, runs, vehicles and workspaces.
**Command/Ctrl+1–8** selects the eight workspaces in order and
**Command/Ctrl+0** returns to Home;
**Command/Ctrl+B** toggles the context list and **Command/Ctrl+Shift+B** the
inspector. Vehicles and Compare hide the scene controls and inspector.
See [Vehicle view](flightlab.md#vehicle-view) for profiles and flight overlays.

## Environment and multi-body studies

Open **Environment** to compare two force-model stacks on the same orbit.
Review the models and their validity limits, then click **Run the comparison**.
The result has **Force profiles**, **Divergence**, **Environment** and
**Verification** tabs. See [Space environment](space-environment.md) for model
selection, provenance and replay.

Open **Multi-body**, select a system preset and initial state, then click
**Run study**. Inspect **Trajectory**, **Hill region**, **Poincare**, **Orbit
family** and **Study**. The trajectory toolbar switches between synodic and
inertial frames. See [Multi-body astrodynamics](multibody.md) for units,
interfaces and the recorded qualification.

## Moving around in 3D

| Control | Action |
|---|---|
| Left-drag | Rotate |
| Scroll or right-drag | Zoom |
| Shift-drag or middle-drag | Pan |
| Click a body | Select it |
| Command/Ctrl-click a second body | Measure distance |
| Tab / Shift+Tab | Focus next / previous body |
| `T` / `M` / `R` | Track / focus / reset camera |

The *View* menu also offers fixed camera angles. Selecting a maneuver jumps
to and frames its burn.

## Time and the timeline

### Playing

`Space` plays or pauses forward; `Shift+Space` plays backward. Use
`Shift+Left/Right` for the previous or next event, and `Home` to restart.

### The track

| Control | Action |
|---|---|
| Scroll on track / right-drag | Zoom around cursor / pan |
| Drag the overview bracket | Pan the visible interval |
| Click or drag the ruler | Move time; dragging pauses playback |
| Drag the playhead | Nudge without jumping |
| Shift-drag | Scrub ten times finer |
| Click / double-click an event or phase | Jump / zoom to it |
| `=` / `-` / `0` | Zoom in / out / fit mission |
| Left / Right | Step 1% of visible interval; `Alt` steps 0.1% |

### Going to a time

Click the MET readout or press `G`. Enter an elapsed time such as
`T+22:32:34`, `6m35s` or `1d 02:00:00`; use `+30s` for a relative jump, or
enter a UTC date for a mission with a calendar epoch. A bare number uses the
timeline's unit. Invalid input is outlined in red.

## Time warp

The ladder selects a rate from 0.1× to 10,000,000×; 1× is real time.
Use `,` and `.` to step between levels, `[` and `]` to fine-tune, and `/`
to return to 1×. The clock enables auto-slow near events.

## Reading the flight

### Flight-data labels

Press `L` to toggle labels. **H** is height above the ellipsoid, or **R** is
distance from the scene center. **V** is inertial speed; **surf** is speed
relative to the rotating ground below 120 km. Labels also show cumulative Δv
and the current burn.

### Inspector

Select a body, maneuver or candidate to see its details. Click a maneuver to
jump to its time. The Verification tab lists model assumptions, residuals and
tolerances.

### Charts

The distance chart follows the playhead; clicking or dragging changes mission
time. The launch-window chart shows candidates for supported missions.

## Earth imagery

*View › High-res Earth imagery* enables streamed Sentinel-2 tiles near Earth.
They are cached under `~/Library/Caches/orbitopt/tiles` on macOS or
`~/.cache/orbitopt/tiles` on Linux. Set `ORBITOPT_TILE_CACHE` to change the
cache location or `ORBITOPT_EARTH_TILES=off` to disable downloads.

{: .note }
> Sentinel-2 cloudless 2024 by EOX IT Services GmbH contains modified
> Copernicus Sentinel data 2024 and is licensed
> [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
> for non-commercial use. Attribution appears when tiles are displayed.

## Candidates and verification

For optimized missions, select a trajectory to inspect its screening arc and
verification. The badge reads **VERIFIED**, **VERIFY FAILED** or **NOT
CHECKED**. GOES opens unchecked; use its Verification tab to run the TudatPy
re-flight. Verification is conditional on its model and tolerances.

Each check in the Verification tab is labelled as numerical consistency,
model agreement or historical validation; a kind of evidence with no check
reads **not checked**, never passed. See [verification](verification.md).

The Starship Flight 15 report includes independent re-flight, recovery
dispersions, loads and timeline checks. It fails for the assumed 10% lift
reduction. See [mission examples](examples.md) for the assumptions and the
difference between a prediction and a historical comparison.

## Launch missions

A Flight Lab run can also open as a mission in the main view, one continuous
timeline from the pad to orbit: export it with `orbitopt flight to-scene
run/ -o scene.json`, or run a `flight-lab` or `two-stage-leo` config with
`orbitopt run`, then open the scene with *File › Open scene file…*.

- The **phase row** tiles the whole mission: on the pad, boost, staging,
  upper-stage burn, then parking orbit and propagation (a two-body display
  coast after engine cutoff, labelled as display data, not verification).
- Each **stage handoff** carries a verdict. At separation the state and mass
  must be continuous between the stages; at engine cutoff the insertion is
  checked against the target orbit. The verdict appears in the event's note
  on the timeline and in the Verification tab's **MISSION HANDOFFS** section.
- A separation fork adds **Upper stage** and **First stage** timeline lanes.
  A declared recovery stage replaces the booster debris arc with the flown
  return. The [full-mission gate](verification.md#full-mission-verification-gate-e2-03-task-256)
  lists insertion, propagation and touchdown verdicts separately.

See [Flight Lab](flightlab.md#mission-pipeline) for the gates.

## Your own missions

```bash
orbitopt validate my_mission.yaml
orbitopt run my_mission.yaml
orbitopt view my_mission.yaml
```

See [mission configs](quickstart.md#mission-configs). After editing code, use
the title-bar **Reload** button or Command/Ctrl+R to restart the compute worker
and recompute the current mission.

## Keyboard shortcuts

Press `F1` in the app for the complete reference. In addition to the controls
above, `I` toggles the inspector and Command/Ctrl+Q quits.

## Troubleshooting

- **A mission takes minutes to open:** a custom or recomputed scene is being
  calculated; subsequent loads can use the cache.
- **No satellite imagery:** check the View setting, network connection and
  `ORBITOPT_EARTH_TILES`; tiles appear only near Earth.
- **Black 3D area in a screenshot:** use `scripts/capture_screenshots.py`,
  which captures and composites the OpenGL view.
- For other problems, [open an issue](https://github.com/zangjiucheng/orbitopt/issues)
  with the mission and steps to reproduce.
