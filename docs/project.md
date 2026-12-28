---
title: A project from start to finish
nav_order: 2.2
description: Take one mission from a question to a checked flight, from launch site to orbit around Mars.
---

# A project from start to finish

In this tutorial you plan a spacecraft's trip to Mars. You start with a question,
"what is the cheapest way to Mars in the winter of 2028?", and end with a flight
from Cape Canaveral into an orbit around Mars that you can play in 3D.

A project in orbitopt is one directory. Each step reads what the earlier steps left
there, and adds its own result.

| Step | Question it answers | Result for this project | Time |
|---|---|---|---|
| [1. Route](#1-ask-for-the-route) | When to leave, and how much delta-v? | 4,046 m/s, 302 days | 17 s |
| [2. Launch](#2-choose-a-launch) | Which rocket and site can start it? | Falcon 9, Cape Canaveral | 6 s |
| [3. Ascent](#3-fly-the-ascent) | Does the rocket reach the parking orbit? | 183 by 185 km | 4 min |
| [4. Reliability](#4-add-errors) | What if nothing goes exactly to plan? | 99.9% stay on course | 4 s |
| [5. Arrival](#5-fly-the-arrival) | Does the real burn end in the orbit? | 400 by 44,500 km | 10 s |
| [6. 3D view](#6-watch-the-mission) | What does it look like? | Liftoff to Mars orbit | |

The times are from an Apple laptop. No step asks a language model or costs money.

## Before you start

1. [Install orbitopt](quickstart.md#installation) with the locked environment.
2. Download the rocket simulator that step 3 needs. The script checks its SHA-256
   digest.

   ```bash
   python scripts/fetch_opentsiolkovsky.py
   ```

Every step works in the app and on the command line. Both write the same files, so
you can change between them at any point. To follow along in the app, run `orbitopt`
in the directory where you want your results. It opens on the **Research** page; after
solving the route, choose **Help › Tutorials › Launch, Ascent & Arrival…** for an
in-app walkthrough of steps 2–5.

## 1. Ask for the route

In the app, click **New › Solve a tour**. Set **Launch from** to Earth. If the preview
shows intermediate planets, click **Remove flybys**. Set **Go to** to Mars and
**Launch between** to 2028-10-01 and 2029-03-01. Select **Normal, 32 searches** and
click **Solve**. The [first tour tutorial](quickstart.md#first-tour-in-the-app)
uses the same route with **Quick**, which runs eight searches.

On the command line:

```bash
orbitopt solve tour --planets earth,mars \
  --launch-from 2028-10-01 --launch-to 2029-03-01 -o runs/mars-2028
```

```text
Earth → Mars
  total delta-v  4,045.6 m/s
  flight time    302 days (0.8 years)

  2028-11-25  launch  Earth      3,010.1 m/s
  2029-09-23  arrival Mars       1,035.5 m/s  into an orbit of 400 by 44,500 km altitude

  searches   32 of 32 searches ended within 1% of the lowest cost found. ...
  re-flight  PASSED: every leg and burn computed again by other means
  planets    PASSED: positions compared with INPOP19a, read through TudatPy
```

Read three lines before you go on:

- **searches** says how many independent searches agree. If only a few do, a cheaper
  route may exist. Ask again with `--effort thorough`, which runs 192 searches.
- **re-flight** says whether a separate calculation gives the same route.
- **planets** compares the planet positions with a precise ephemeris.

Agreement between searches is not a proof that the route is the cheapest one.

Use **Add flyby** to insert a planet before the destination. **Restore flybys**
brings back the stops you just removed. On the command line, list the planets in order, such as
`--planets earth,venus,earth,earth,jupiter`.

<figure>
  <a href="assets/research-answer.png"><img src="assets/research-answer.png" alt="The Research page with the Earth to Mars answer. In the tree on the left, the mission unfolds into Route, Launch, Ascent, 3D view, Reliability and Arrival, each with its result."></a>
  <figcaption>The finished project on the Research page. The tree shows each step and its result.</figcaption>
</figure>

## 2. Choose a launch

The route begins with the speed that is left after the spacecraft escapes Earth.
This step finds a rocket and a site that can provide it.

In the app, open the **Launch** step, choose the site, the rocket and a mass of
1,500 kg, and click **Plan the launch**. On the command line, you can first compare all
sites and rockets:

```bash
orbitopt solve launch runs/mars-2028 --payload-kg 2500
```

The table shows the most payload that each rocket can send on this route. A Falcon 9
from Cape Canaveral can send 3,982 kg by public estimates. Leave a margin, because
step 3 uses a more careful model. Plan the launch with a spacecraft of 1,500 kg:

```bash
orbitopt solve launch runs/mars-2028 \
  --site cape-canaveral --vehicle falcon-9 --payload-kg 1500
```

```text
Falcon 9 Block 5 (expendable) from Cape Canaveral / Kennedy Space Center with 1,500 kg
  WORKS: the launch and the route agree

  liftoff        2028-11-25 11:59:36 UTC, heading 81.0 deg
  parking orbit  185 km, 50 min until the escape burn (the stage can wait 360)
  escape burn    2028-11-25 12:59:53 UTC, 3,628.9 m/s from the parking orbit, by the rocket
```

If the launch does not work, the output says why. Choose a stronger rocket, a lighter
spacecraft or another site, and run the command again.

## 3. Fly the ascent

Step 2 treats the climb to orbit as a simple arc. This step searches for a steering
program, flies the rocket with it, and starts the route again from the orbit that the
flight reached.

In the app, open the **Ascent** step and click **Fly the ascent**. On the command line:

```bash
orbitopt solve ascent runs/mars-2028
```

```text
  WORKS: the ascent was flown and checked, and the route follows from its orbit

                                  simple arc                 flown
  Liftoff, UTC           2028-11-25 11:59:36   2028-11-25 11:45:06
  Time to orbit                      600.0 s               462.0 s
  Lowest altitude                   185.0 km              183.2 km
  Escape burn                    3,628.9 m/s           3,629.4 m/s
  ...
  most payload to this C3: about 2,476 kg by this model, 3,982 kg by the public table
```

The flown rocket can carry less than the public table says. That is why step 2 left a
margin.

Falcon 9 is the only rocket with an ascent model. With any other rocket, skip this
step. The later steps then use the simple arc.

## 4. Add errors

So far every burn was exact. This step flies the mission 1,000 times with errors in
the launch, the burns and the navigation. The spacecraft keeps 100 m/s for
corrections.

In the app, open the **Reliability** step and click **Fly them**. On the command line:

```bash
orbitopt solve reliability runs/mars-2028
```

```text
999 of 1,000 flights stay on course with 100 m/s for corrections: 99.9%, between 99.4% and 100.0% with 95% confidence.

  reserve that is enough for
     50% of flights  26 m/s (24 to 27)
     90% of flights  54 m/s (50 to 58)
     99% of flights  82 m/s (77 to 90)
```

Use the table to choose the reserve, then try it with `--reserve 80`. The percentage
is the chance to stay on course with a spacecraft that works. It does not include
failures of the rocket or the engine.

## 5. Fly the arrival

The route counts the burn at Mars as instant. A real engine takes minutes. This step
flies the approach and the burn, and checks the orbit at the end.

In the app, open the **Arrival** step and click **Fly the arrival**. On the command line:

```bash
orbitopt solve arrival runs/mars-2028
```

```text
The spacecraft reaches its orbit at Mars: 400 by 44,500 km, inclination 30.9 degrees, once around in 35.0 hours.
  Braking burn                    1,069 m/s in 23 min
  The same burn in an instant     1,035 m/s
  Mass in the final orbit         1,066 kg, 432 kg burned
```

The longer burn costs 35 m/s more than the route counted, with the correction of the
approach. If the engine is too weak, the output says so. Try `--thrust 2000`.

## 6. Watch the mission

In the app, click **Watch the whole mission** on the **Arrival** step. On the command line:

```bash
orbitopt view runs/mars-2028/arrival.scene.json
```

Press `Space` to play. The timeline has every event from liftoff to the orbit at
Mars. [Using Mission Control](guide.md#moving-around-in-3d) lists the controls.

<figure>
  <a href="assets/research-arrival.png"><img src="assets/research-arrival.png" alt="The Arrival step of the project, with the burn, the final orbit and its checks."></a>
  <figcaption>The Arrival step in the app.</figcaption>
</figure>

<figure>
  <a href="assets/project-3d.png"><img src="assets/project-3d.png" alt="The mission in the 3D window at liftoff, with the maneuvers on the right and the timeline below."></a>
  <figcaption>The mission in 3D at liftoff.</figcaption>
</figure>

## Come back to the project

The directory holds everything, so you can close the app at any time.

- **Find it.** The **Research** page lists all work on this computer.
  `orbitopt runs` prints the same list.
- **Continue it.** Run the same `solve tour` command again. An interrupted search goes
  on, and a finished one is shown again.
- **Change it.** Click **Change the question** in the app. On the command line, name
  the old directory and the fields to replace. The new answer gets its own directory:

  ```bash
  orbitopt solve tour runs/mars-2028 --launch-to 2028-12-31 -o runs/mars-2028-early
  ```

- **Share it.** Copy the directory. It has the question, the answer, the checks and the
  search program.

| File in `runs/mars-2028` | Content |
|---|---|
| `question.json`, `answer.json` | What you asked, and the route. |
| `check.json` | The two checks of the route. |
| `solver.py`, `seeds/` | The search program, and the result of each search. |
| `launches/` | Each planned launch, with its flown ascent. |
| `reliability.json` | The flights with errors. |
| `arrival.json` | The flown arrival. |
| `scene.json`, `arrival.scene.json` | The 3D views. |

If you plan another launch, the reliability and arrival results no longer fit it. The
app then shows **mission changed since**. Run those two steps again.

## Know what the result means

Each step ends with a list named **not modelled**. Read it before you use a number.
The result is a checked preliminary design. The rocket data are public estimates, and
between the planets only the Sun pulls on the spacecraft. [Verification](verification.md)
explains what a passed check covers.

## Next steps

- When searches disagree or take too long, [improve the search method](improve-method.md).
- To launch a satellite into orbit around Earth, see
  [Launch into an Earth orbit](mission-configs.md#launch-into-an-earth-orbit).
- To inspect the flown ascent in detail, see [Flight Lab](flightlab.md).
