# Probability-of-Area (POA) Search Theory — How It Works

This explains the algorithm implemented in `canvas_box_movement.html`: a real
search-and-rescue technique called **Probability of Area (POA)** mapping,
adapted into a "hide from the AI" mini-game. It's the same math the US
Coast Guard uses to decide where to send boats/helicopters when looking for
someone lost at sea — here it's used to decide where red-triangle troops go
looking for your box.

---

## 1. The core idea, in one sentence

> Instead of knowing where the target is, keep a **map of how likely it is
> to be in each spot**, and update that map whenever you get new information —
> either evidence ("I heard something over there") or a completed search
> ("I looked there and found nothing").

That map is called a **POA grid**. It's just a 2D array of numbers, one per
grid cell, and — this is the important invariant — **all the numbers always
add up to 1**. That's what "probability" means here: 1 = "the target is
*somewhere* in this area," split up across all the cells according to how
likely each one is.

```
Uniform prior (no evidence yet — "could be anywhere"):

┌──────┬──────┬──────┬──────┐
│ 0.0625│ 0.0625│ 0.0625│ 0.0625│    16 cells, each holds 1/16 = 0.0625
├──────┼──────┼──────┼──────┤       Total = 16 × 0.0625 = 1.0 ✓
│ 0.0625│ 0.0625│ 0.0625│ 0.0625│
├──────┼──────┼──────┼──────┤
│ 0.0625│ 0.0625│ 0.0625│ 0.0625│
├──────┼──────┼──────┼──────┤
│ 0.0625│ 0.0625│ 0.0625│ 0.0625│
└──────┴──────┴──────┴──────┘
```

Everything else in the file is one of two operations on this grid:

| Operation | When it happens | What it does |
|---|---|---|
| **Bayesian evidence update** | player moves, uses flashlight, drops smoke | boosts belief *near* the evidence, shrinks it *far away* |
| **Search (negative) update** | a troop finishes walking to a cell and finds nothing | shrinks belief *in that cell*, boosts belief *everywhere else* |

Plus one background process that runs every frame regardless:

| Operation | When it happens | What it does |
|---|---|---|
| **Diffusion + decay** | every frame | spreads belief to neighbors and drifts it back toward uniform — "the trail goes cold" |

---

## 2. Evidence: turning player actions into a Bayesian update

### The likelihood curve

Each evidence type (`walkNoise`, `sprintNoise`, `light`, `smoke`) is a
little bell curve centered on wherever the evidence happened:

```
likelihood
   1.0 |        ___
       |      /     \
       |    /         \
       |  /             \
 floor |_/_______________\____________
       0     sigma     2σ      3σ        <- distance from the source (px)
```

- **`sigma`** — how far the curve reaches before flattening out. A
  flashlight (`sigma: 160`) is visible from much farther away than a
  footstep (`sigma: 55`).
- **`floor`** — the curve never touches 0. Far from the source, likelihood
  flattens out at `floor` instead — because real evidence is never 100%
  conclusive. Strong evidence (light, `floor: 0.35`) rules out distant cells
  much harder than weak evidence (footsteps, `floor: 0.85`, barely rules
  anything out).
- **`rate`** — how fast exposure "convinces" the model, used as an exponent
  so holding still next to a flashlight for 3 seconds narrows things down
  more than 0.1 seconds of it.

### The update formula

For every cell, multiply its current probability by that cell's likelihood,
then rescale the whole grid so it sums back to 1 (this rescaling step is
called **renormalizing**):

```
posterior(cell) = prior(cell) × likelihood(cell)
                  ────────────────────────────────
                  sum over all cells of the above
```

This is literally **Bayes' rule**: *prior* (what we believed before) times
*likelihood* (how well this cell explains the new evidence) gives the
*posterior* (updated belief).

### Worked example

Say the player is standing still, sprinting stops, and a `walkNoise` event
fires (`sigma=55, floor=0.85`) for one frame (`dt ≈ 0.016s`, `rate=1.5`):

```
exponent = dt × rate = 0.016 × 1.5 = 0.024   (tiny — one frame is a sliver of evidence)

Cell right next to the player (distance ≈ 0px):
  proximity  = exp(-0² / (2×55²))            = 1.0
  likelihood = 0.85 + (1 - 0.85) × 1.0        = 1.0
  weight     = 1.0^0.024                      = 1.0   (no change — already max likely)

Cell 200px away:
  proximity  = exp(-200² / (2×55²))          ≈ 0.0000...  (≈ 0)
  likelihood = 0.85 + 0.15 × 0                = 0.85
  weight     = 0.85^0.024                     ≈ 0.9959   (shrinks by ~0.4%)
```

One frame barely moves the needle — that's intentional. Evidence *rate*
compounds: standing there sprinting for a full second applies that shrink
~60 times in a row (once per frame), which is why sustained noise/light
narrows the map down hard, while a half-second blip barely does anything.

### Why smoke is different

`walkNoise`/`sprintNoise`/`light` all fire **at the player's current
position** every frame they're active — move away, and the *next* evidence
event is somewhere else. Smoke is dropped once (`Q` key) and then sits at
that fixed point, still emitting its own evidence events every frame,
fading out over 6 seconds. It's a deliberate decoy: it keeps pointing
troops at a spot you've already left.

---

## 3. Diffusion & decay: why old evidence goes stale

Every single frame — whether or not new evidence came in — two things
happen to the whole grid:

```
 DIFFUSION                          DECAY
 spread belief to neighbors         drift back toward "could be anywhere"

 before:      after:                before:        after:
 ┌───┬───┬───┐ ┌───┬───┬───┐        ┌───┬───┬───┐  ┌───┬───┬───┐
 │ 0 │ 0 │ 0 │ │.01│.02│.01│        │.01│.09│.01│  │.03│.06│.03│
 ├───┼───┼───┤ ├───┼───┼───┤        ├───┼───┼───┤  ├───┼───┼───┤
 │ 0 │ 1 │ 0 │ │.02│.90│.02│        │.09│.60│.09│  │.06│.42│.06│
 ├───┼───┼───┤ ├───┼───┼───┤        ├───┼───┼───┤  ├───┼───┼───┤
 │ 0 │ 0 │ 0 │ │.01│.02│.01│        │.01│.09│.01│  │.03│.06│.03│
 └───┴───┴───┘ └───┴───┴───┘        └───┴───┴───┘  └───┴───┴───┘
 (a sharp spike        (spike leaks   (still peaked,     (relaxing toward
  of certainty)        into neighbors) but softening)     flat/uniform)
```

- **Diffusion** blurs each cell with its neighbors — this represents "the
  target could have moved since we last had a clue."
- **Decay** blends every cell toward the uniform baseline (`1 / total
  cells`) — this represents "the longer it's been since new evidence, the
  less we should trust our old read."

Both use the same trick as `dt` in the movement code: `1 - Math.exp(-rate *
dt)` produces a blend factor that gives the *same result after the same
amount of real time* no matter the frame rate (60fps taking many small
steps vs. 30fps taking fewer bigger ones converge to the same answer).

**This is what you'll visually see**: stand still with the flashlight off
and no smoke active, and the hot orange spot around you will visibly cool
off and spread out over the next several seconds — belief is decaying back
toward "unknown."

---

## 4. Troops: the "search" half of search theory

Evidence updates are things that happen *to* the grid. Troops are things
that *act on* the grid — they're the actual searchers.

### Choosing where to go

Troops are assigned all at once by `reassignAllTroops()`, which runs
whenever at least one troop needs a new target (just arrived, or its old
target became invalid). It works cell-by-cell, hottest first:

1. Find the single most-likely cell that no one has claimed yet this pass.
2. Of the troops still waiting for an assignment, send whichever one can
   reach *that* cell fastest (closest, since all troops share one speed).
3. Repeat for the next-most-likely remaining cell, and so on, until every
   troop has a target.

```
 Grid with two hot zones (numbers are relative probability):

 ┌────┬────┬────┬────┬────┐
 │ .01│ .01│ .01│ .30│ .05│
 ├────┼────┼────┼────┼────┤
 │ .40│ .10│ .01│ .10│ .01│
 ├────┼────┼────┼────┼────┤
 │ .01│ .01│ .01│ .01│ .01│
 └────┴────┴────┴────┴────┘

 Pass 1 — hottest cell is .40: whichever troop is CLOSEST to it gets sent there.
 Pass 2 — next-hottest is .30: whichever troop is closest AMONG THE REMAINING
          (not-yet-assigned) troops gets sent there.
 Pass 3 — next-hottest unclaimed is one of the .10 cells: last troop goes there.
```

This ordering matters: cells are always claimed strictly by **how hot they
are**, never by proximity. Distance only ever decides *which* troop is sent
to a given cell, not *which cell gets chosen*. That combination is what
fixes two separate bugs that showed up during development (see the box
below) while still spreading troops across different hot zones instead of
all dog-piling one spot, the way real search teams split a map into
sectors.

> **Defect log — troop coordination**
> - **Bug 1: "the furthest troop picks the highest-probability cell."**
>   An early version had each troop independently grab the single highest
>   unclaimed cell — whichever troop happened to be processed first in the
>   array won it, even if a different troop standing right next to it could
>   have reached it far sooner. Fix: stopped picking per-troop, and instead
>   resolved all troops' targets together in `reassignAllTroops()`.
> - **Bug 2: "troops keep sweeping instead of committing to the hottest
>   square."** The first fix for Bug 1 scored every (troop, cell) pairing as
>   `probability ÷ distance` and greedily took the best-scoring pairing
>   first. That let a troop settle for a mediocre-but-close cell over a
>   genuinely hot one that was merely a bit farther, so troops looked like
>   they were wandering between low-value cells instead of committing to
>   real hot zones, and sometimes nobody at all ended up covering the single
>   hottest cell. Fix: went back to strict hottest-first ordering (above),
>   using distance only to pick *which* troop goes to a given cell, not
>   which cell gets picked.

### Sweeping a cell (arrival)

When a troop reaches its target cell's center, it **sweeps**:

1. **Ground truth check** — is the player actually within
   `TROOP_DETECT_RADIUS` of the troop right now? If yes, roll the dice with
   probability `TROOP_POD` (probability of detection) — if it hits, the
   player is caught.
2. **If not caught** — apply the real search-theory "negative update"
   (below), then go pick a new target.

### The negative update (Koopman's formula)

This is the actual equation used in real search-and-rescue planning after a
search sortie comes back empty-handed:

```
                p × (1 - POD)                              p_j
p_searched' = ─────────────────         p_other_j' = ───────────────
                1 − p × POD                            1 − p × POD

where p = the searched cell's probability BEFORE this update,
      POD = probability of detection (0.85 here)
```

Both halves divide by the **same denominator**, which is exactly what keeps
the grid summing to 1: whatever probability got removed from the searched
cell gets redistributed proportionally across every other cell.

### Worked example

Troop sweeps a cell holding `p = 0.10` (with `POD = 0.85`):

```
denominator = 1 − (0.10 × 0.85) = 1 − 0.085 = 0.915

searched cell:  0.10 × (1 − 0.85) / 0.915  =  0.10 × 0.15 / 0.915  ≈ 0.0164
                (dropped from 0.10 to ~0.016 — searched and came up empty)

another cell that held 0.02:  0.02 / 0.915  ≈  0.0219
                (bumped up from 0.02 to ~0.022 — "well, it's not over there,
                 so it's relatively more likely to be somewhere else")
```

Do this enough times across enough cells, and the grid squeezes down toward
wherever the player *hasn't* been searched — combined with the evidence
updates constantly re-injecting belief around wherever the player currently
is, generating genuine cat-and-mouse pressure.

### Getting caught

If a troop's ground-truth check succeeds, `capturePlayer()` fires: the box
teleports to a random new spot, smoke clears, and — importantly — the POA
grid resets to uniform. Getting found ends that search; a brand new one
starts from "could be anywhere," exactly like the very first frame of the
whole demo.

---

## 5. One full frame, start to finish

```
┌─────────────────────────────────────────────────────────────────────┐
│ loop(now)                                                            │
│                                                                       │
│  dt = time since last frame (clamped, frame-rate independent)        │
│                                                                       │
│  1. update(dt)                                                       │
│       └─ read held keys → move the box → clamp to canvas bounds      │
│                                                                       │
│  2. updateSearchModel(dt)                                            │
│       ├─ moving?           → applyEvidence(walkNoise / sprintNoise)  │
│       ├─ flashlight on?    → applyEvidence(light)                    │
│       ├─ smoke clouds?     → applyEvidence(smoke) per cloud, fading  │
│       └─ diffuseAndDecay(dt)   (always — spreads + relaxes belief)   │
│                                                                       │
│  3. updateTroops(dt)                                                 │
│       for each troop with a target: step toward it, or if arrived   │
│         → sweepCell() → caught, or negative update, then clear      │
│           its target                                                 │
│       if ANY troop now needs a target (just arrived / invalidated): │
│         → reassignAllTroops() re-plans ALL troops together,          │
│           hottest cell first, closest troop per cell                 │
│                                                                       │
│  4. draw()                                                           │
│       heatmap → grid lines → smoke → flashlight glow → box →         │
│       troops (+ dashed line to target) → debug text → CAUGHT banner  │
│                                                                       │
│  5. requestAnimationFrame(loop)  → repeat forever                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 6. Code map

| Concept | Function | Section in the file |
|---|---|---|
| POA grid storage | `poa`, `cols`, `rows`, `initSearchGrid()` | 1 / 2 |
| Bayesian evidence update | `applyEvidence()` | 5 |
| "Trail goes cold" | `diffuseAndDecay()` | 5 |
| Smoke decoys | `spawnSmoke()`, the smoke loop in `updateSearchModel()` | 5 |
| Troop target selection (hottest-first, closest-troop-wins) | `reassignAllTroops()` | 6 |
| Search-and-not-found update | `sweepCell()` | 6 |
| Getting caught / round reset | `capturePlayer()` | 6 |
| Troop movement | `updateTroops()` | 6 |
| Heatmap rendering | the POA loop at the top of `draw()` | 7 |

---

## 7. Tuning cheat-sheet

| Want... | Change |
|---|---|
| Evidence to travel further/less far | `sigma` on that evidence type |
| Evidence to be more/less conclusive | `floor` — lower = more conclusive |
| Evidence to narrow belief faster/slower | `rate` |
| Belief to go stale faster/slower | `DECAY_RATE` |
| Belief to blur across the map faster/slower | `DIFFUSION_RATE` |
| Troops to search faster | `TROOP_SPEED` |
| Troops to be easier/harder to evade at close range | `TROOP_DETECT_RADIUS`, `TROOP_POD` |
| More/fewer simultaneous searchers | `TROOP_COUNT` |

---

## 8. Terms worth searching if you want to go deeper

- **Probability of Area (POA)** — the belief-distribution-over-a-grid model used here
- **Probability of Detection (POD)** — chance a search actually finds the target *given it's really there*
- **Probability of Success (POS)** — POA × POD, cumulative — the real metric SAR planners optimize
- **Bayesian search theory** — the general math family this all comes from (B.O. Koopman's WWII-era work on optimal search)
- **Koopman's formula** — the exact negative-update equation used in `sweepCell()`
