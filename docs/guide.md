---
title: Mission Control
nav_order: 3
permalink: /guide.html
description: The pages, controls and shortcuts of the desktop app.
---

# Using Mission Control

Mission Control is the desktop app. This page describes its pages and controls. To
learn the process on a real mission, read
[A project from start to finish](project.md).

[Install orbitopt](quickstart.md#installation), then run `orbitopt` in the directory
where you want your results.

## Research, the home page

The app opens on **Research**. The tree on the left follows NASA's GMAT. It has
what you build with, then your missions, then the output. The right side shows the node
that you select.

<figure>
<img src="assets/research-answer.png" alt="The Research page with the tree of resources, missions and output on the left and the Earth to Mars mission on the right" />
</figure>

| Part of the tree | What it holds |
|---|---|
| **Resources** | The rockets, the launch sites and the missions that come with OrbitOpt. |
| **Missions** | Your tours and launches to orbit. A solved tour unfolds into its steps. |
| **Method runs** | Runs that [improve the search method](improve-method.md). |
| **Output** | Flights, optimizations, robust pairs and studies, one folder for each kind. |

The text beside a node is its result or its state.

### Start something new

Click **New** and choose one of these. Each opens a form, and nothing starts before you
press its button.

| Entry | What it does |
|---|---|
| **Solve a tour** | Finds a route between planets. It takes minutes and asks no model. |
| **Launch to orbit** | Flies a rocket [into an Earth orbit](mission-configs.md#launch-into-an-earth-orbit). It takes minutes and asks no model. |
| **Improve the method** | Runs the [search for a better method](improve-method.md). It takes hours and may use a model. |
| **Set up by chat** | Writes any of the three with you, [in a chat](#set-up-work-by-chat). |

You can also start from a resource. Select a rocket or a launch site and click
**Launch to orbit…**. The form opens with it filled in.

### Set up work by chat

**New › Set up by chat** shows the new task as a script, with a chat beside it. **Change
by chat** in a form does the same with what the form holds.

<figure>
  <a href="assets/research-chat.png"><img src="assets/research-chat.png" alt="The Research page with a method run as a script on the left, its changed lines marked, and the chat that changed it on the right."></a>
  <figcaption>A method run that the chat has changed and nobody has started.</figcaption>
</figure>

1. Say what you want, for example "Improve the method with 100 programs in at most 6
   hours" or "Find a route to Jupiter with a launch in 2031".
2. The model answers and changes the script. The changed lines are marked. The chat lists
   the numbers and dates that you did not give, so check those.
   Under the script, the page warns when the caps of a method run are too low for its
   programs.
3. Click **Review and start**. The script goes into the form of its task. The form shows
   the caps, and its button starts the work.

The chat cannot start anything. A method run that uses a model still asks you before it
starts.

The chat uses the model that the `LLM_*` variables describe, as
[Providers](agent/providers.md#configuration-from-the-environment) explains. Each message
spends some of its tokens. It sends the script, the chat, and the names, scores and
states of your five latest missions and method runs. Without a model you can still edit the script by hand.

A script holds one task: `method`, `tour` or `orbit`.

```yaml
script: orbitopt.research/1

method:
  suite: gravity-assist
  programs: 100
  runs: 10
  seed: 0
  max_evaluations: 40000000
  max_minutes: 360
  model:
    max_calls: 80
    max_tokens: 500000
```

`model: null` asks no model and costs nothing. A run without a `name` gets one from the
suite and the time. **Save as…** and **Open…** keep a script in a file.

### Work on a mission

A solved tour has six steps in the tree: **Route**, **Launch**, **Ascent**, **3D view**,
**Reliability** and **Arrival**. Select a step to see its result or to compute it.
**3D view** plays the mission, and **Back to the mission card** returns from there.
**Change the question** copies the question into the form.

A launch to orbit shows how far the search is, then the checks of the flight. **Watch
in 3D** plays it, and **Change it** copies the launch into the form.

A method run shows the score of the best program against the first one, the cost so
far, and the program itself.

### Look at output

Select a flight and click **Open in 3D** to replay it with its telemetry, or
**Compare…** to put it beside another one. Other output has a button that opens it on
the page that made it.

### Choose the folders

The tree covers `./runs`, `~/orbitopt` and the folders that you chose on other pages.
**Folders** has **Add a folder…**, which also keeps it for the next start, and **Show
one folder only…**. New work is saved in the folder under the buttons. `orbitopt runs`
prints the same list in a terminal.

## Advanced pages

The **Advanced** menu has the pages for special subjects:

| Page | Use it to |
|---|---|
| **Missions** | Play the built-in missions and your own scenes in 3D. |
| **Optimize** | Solve a [mathematical problem](agent/studio.md) from a description. Its **Uncertainty** node adds [uncertain parameters](optimization/uncertainty.md#solve-with-uncertainty-in-optimize). |
| **Environment** | Compare two [force models](space-environment.md) on one orbit. |
| **Multi-body** | Study [three-body orbits](multibody.md). |

**Command/Ctrl+1** to **Command/Ctrl+4** open these pages in menu order.
**Command/Ctrl+0** returns to Research. **Command/Ctrl+K** searches missions, flights,
vehicles and pages.

## The 3D window

Missions and flights share this window.

<figure>
<img src="assets/mission-control-starship-landing.png" alt="Mission Control showing a Starship landing scene and its timeline" />
<figcaption>Sentinel-2 cloudless 2024 by EOX IT Services GmbH, containing modified Copernicus Sentinel data 2024 (CC BY-NC-SA 4.0).</figcaption>
</figure>

- **List on the left:** select a mission or a flight. **Command/Ctrl+B** hides it.
- **3D view:** click a body to select it. **CENTER** changes the body that stays in
  the middle.
- **Inspector on the right:** bodies, maneuvers and the selected candidate. For a flight,
  **Flight** has the flight data. **Verification** lists the checks and their limits.
  `I` or **Command/Ctrl+Shift+B** hides the inspector.
- **Bodies strip:** follow a body without changing the inspector.
- **Charts:** click or drag to change the time. For a flight, double-click a plot to
  enlarge it.
- **Timeline:** play the mission and move through it.

All parts show the same body at the same time. To open a scene file, use
*File › Open scene file…* or `orbitopt view`. If a scene was made with older code, the
title bar offers to compute it again.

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

See [mission configs](mission-configs.md#mission-configs). After editing code, use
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
