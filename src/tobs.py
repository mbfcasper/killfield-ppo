"""The observation contract between the feature code (tfeat2.py) and the networks (tnet.py).

One place for every size and index, so the two sides cannot drift. Settled in
tasks/002-gpu-ppo-2026-11-23/features-v1.md ("Settled after the two reviews").
Tier 1 additions are specified in tasks/005-search-plan-2026-11-24/spec-tobs-v2.md.

Conventions
- Seats are 0 and 1. A "subject" is the tank a block describes; an "observer" is the seat deciding.
- Egocentric frame of a tank: forward is where its barrel points, right is 90 degrees clockwise on screen.
- Lengths are in cells (pixels / scale), times in frames divided by the stated scale, flags are 0 or 1.
- Everything in `pub`, `rel`, `glob`, `bullets` and `maze` is a function of the public state: the maze, both
  poses over time, the bullets. Nothing there reads a button. `priv` holds what only the subject knows about
  itself; a network may read priv[observer] and must not read priv[other seat].
- Every table is exact: it comes from the simulation's own physics, not from an approximation.

Moves: the 9 held throttle/turn buttons, index = 3 * throttle + turn, throttle 0 reverse / 1 none / 2 forward,
turn 0 left / 1 none / 2 right (the engine's 18 actions are 2 * move + fire).
Shots: fire after turning by SHOT_TURNS[k] steps of 10 degrees (negative is left), throttle neutral. In the
engine a frame turns the tank and then fires from the turned pose, so "turn + fire" pressed now releases a shot
turned by one step in this same frame. SHOT_DELAY[k] is the number of frames spent only turning before the frame
in which fire is pressed; the bullet is created in that frame and first moves in the following one.

The feature code implements this interface (src/tfeat2.py):
    feat = FeatureState(sim)            # sim is a tsim.TensorSim
    feat.reset(env_ids)                 # after sim.reset(env_ids): clear histories, rebuild forecasts
    feat.after_step(sim, actions)       # after every sim.step(actions): histories, shot bookkeeping, forecasts
    obs = feat.observe(sim)             # -> Obs for the current frame
"""
from dataclasses import dataclass

import torch

VERSION = 2

MAX_W, MAX_H = 12, 10
CELLS = MAX_W * MAX_H
SLOTS = 10                      # bullets in flight, both tanks
ACTIONS = 18
MOVES = 9
SHOTS = 5
SHOT_TURNS = (0, -1, 1, -2, 2)  # in 10-degree steps
SHOT_DELAY = (0, 0, 0, 1, 1)    # frames of turning before the frame that fires
HORIZON = 48                    # frames for dodge and shot tables
FORECAST = 75                   # wall-only trajectories, including settlement and closest pass
RAYS = 16
HISTORY = 4                     # frames of observed motion
MAZE_PLANES = 6                 # valid, wall north, east, south, west, dead-end depth / 5

# pub[n, 2, PUB]: the subject's public block, in its own frame. Slices in order.
PUB_STATE = 9       # cell fraction x, y; absolute heading sin, cos; (heading mod 10 degrees) / 10; ammo left / 5;
                    # own bullets in flight that have bounced / 5; frames since its last shot / HORIZON (capped at 1); alive
PUB_MOTION = 3 * HISTORY   # per past frame, newest first: forward displacement / (4 px * scale / 50), sideways
                           # displacement / the same, heading change / 10 degrees; all three clamped to [-2, 2]
PUB_RAYS = RAYS     # distance to the wall surface (true thickness) along 16 directions from the hull centre,
                    # every 22.5 degrees starting forward, / 8 and capped at 1
PUB_NEXT = 4        # would the hull touch a wall next frame when moving forward, reverse, turning left, right
PUB_PLACE = 4       # cell x / MAX_W, cell y / MAX_H, dead-end depth of the cell / 5, open sides of the cell / 4
DODGE_COLS = 4      # per held move, against the bullets in flight (wall-only forecasts, the firer immune until
                    # the first bounce): frame of the first hit / HORIZON (1 if none within HORIZON); closest
                    # clearance between hull centre and any dangerous bullet over the horizon / 4, capped at 1;
                    # 1 if the first hit is by the subject's own bullet; frame the move is first stopped by a wall
                    # / HORIZON (1 if never)
PUB_DODGE = MOVES * DODGE_COLS
SHOT_COLS = MOVES + 4   # per shot against the other tank: for each of the other tank's 9 held moves, 1 if this
                        # bullet hits it within HORIZON; then the earliest such hit / HORIZON (1 if none); the
                        # frame it would hit the shooter standing still / HORIZON (1 if never); bounces before its
                        # first hit / 4 (capped); 1 if the release is possible (ammo left at the release)
PUB_SHOTS = SHOTS * SHOT_COLS
V1_PUB = PUB_STATE + PUB_MOTION + PUB_RAYS + PUB_NEXT + PUB_PLACE + PUB_DODGE + PUB_SHOTS

# Appended in this order. An event in frame t has urgency 12 / (12 + t), zero if absent.
PUB_IMPACT = SHOTS * MOVES   # first target hit, shot-major then held move, through frame 48
PUB_INCOMING = SHOTS         # existing bullets vs shooter turning to release and then stationary, through 48
PUB_SETTLEMENT = 2           # existing bullets vs stationary subject, then inferred held move, through 75
PUB_SNAP = 1                 # absolute wrapped change in last observed heading > 15 degrees
PUB = V1_PUB + PUB_IMPACT + PUB_INCOMING + PUB_SETTLEMENT + PUB_SNAP

# priv[n, 2, PRIV]: what only the subject knows about itself.
PRIV = 6            # trigger released; pushing a wall; sliding along a wall; last action throttle - 1, turn - 1, fire

# rel[n, 2, REL]: seat i's view of the other tank j.
V1_REL = 12         # j's position forward, right / 8; distance / 12; j's heading relative to i sin, cos; how far
                    # j's barrel points away from i sin, cos; maze path length i -> j / 40 (1 if unreachable);
                    # first step of a shortest path forward, right; j fired in the last frame; straight line i -> j
                    # crosses no wall

REL = V1_REL + 2 + 3  # second shortest-path edge (forward, right), zero when absent; other seat's signed
                      # forward speed, absolute turn and shots/frame x 25, exponentially averaged (tau=16)

# glob[n, GLOB]: the round.
GLOB = 6            # settlement frames left / 75 (0 while both live); frame of the round / 1000; bullets in flight
                    # / SLOTS; maze width / MAX_W; maze height / MAX_H; cell size in pixels / 100

# bullets[n, 2, SLOTS, BUL] with bullet_mask[n, 2, SLOTS]: every bullet in flight, in seat i's frame, unsorted.
V1_BUL = 18         # position forward, right / 8; direction forward, right; fired by i; has bounced; life left / 250;
                    # closest pass to i over its forecast: frame / HORIZON, gap / 4 (capped); the same two for j;
                    # how many of i's 9 held moves it hits / 9; how many of j's / 9; frames to its next bounce /
                    # HORIZON (1 if none); its position in 8 frames forward, right / 8; in 24 frames forward, right / 8


BUL = V1_BUL + 6    # closest dangerous frame 1..75 to the observed centre (earliest tie): urgency, gap / 4
                    # capped at 1, bullet-minus-centre forward/right / 8, post-step unit velocity forward/right.
                    # No dangerous frame: (0, 1, 0, 0, 0, 0); inactive rows are all zero.

# The leaf network of the search reads only what costs a lookup: no tables.
LEAF_PUB = PUB_STATE + PUB_MOTION + PUB_RAYS + PUB_NEXT + PUB_PLACE     # the first columns of pub
LEAF_REL = V1_REL   # leaf consumes the original relative prefix
LEAF_BUL = 11       # the first columns of a bullet: position, direction, fired by i, bounced, life, both closest passes

# Contract 3 appends these columns in both full and compact leaf views.
# Distances are open maze edges. Margins compare other minus own distance.
TOPO_VERSION = 3
# Nearest core junction / 20 (capped, one if absent), passage size / 30
# (capped), degree-one cells capped at two / 2, mouths capped at two / 2.
# On a junction the four values are 0, 0, 0, 1.
TOPO_PUB = ("junction_distance", "segment_length", "segment_dead_ends", "exits")
# Reachable share after blocking the peer, then also its open neighbors
# except self (both one in a shared cell); top two mouth margins / 10
# clipped to [-1,1] (empty best 0, absent second -1); winning mouths / 2;
# strictly closer share of reachable cells; first escape edge forward/right.
TOPO_REL = ("pocket", "pocket_r1", "best_margin", "second_margin", "winning_exits",
            "voronoi_strict", "escape_dir_fwd", "escape_dir_right")


def widths(version=VERSION, *, leaf=False):
    pub, rel = (LEAF_PUB, LEAF_REL) if leaf else (PUB, REL)
    if version == TOPO_VERSION:
        return pub + len(TOPO_PUB), rel + len(TOPO_REL)
    if version != VERSION:
        raise ValueError(f"Unsupported observation contract {version}")
    return pub, rel


def network_columns(x, block, version, leaf):
    base = PUB if block == "pub" else REL
    prefix = (LEAF_PUB if block == "pub" else LEAF_REL) if leaf else base
    if version == VERSION:
        return x[..., :prefix]
    if version != TOPO_VERSION:
        raise ValueError(f"Unsupported observation contract {version}")
    extra = len(TOPO_PUB if block == "pub" else TOPO_REL)
    if leaf and x.size(-1) == prefix + extra:
        return x
    if x.size(-1) != base + extra:
        raise ValueError(f"Contract 3 requires full {block} with {base + extra} columns")
    return torch.cat((x[..., :prefix], x[..., base:]), -1) if leaf else x


@dataclass
class Obs:
    """One frame of observations for n environments. Shapes in the comments."""
    pub: torch.Tensor          # [n, 2, PUB] float
    priv: torch.Tensor         # [n, 2, PRIV] float
    rel: torch.Tensor          # [n, 2, REL] float; rel[:, i] is seat i's view of seat 1 - i
    glob: torch.Tensor         # [n, GLOB] float
    bullets: torch.Tensor      # [n, 2, SLOTS, BUL] float
    bullet_mask: torch.Tensor  # [n, 2, SLOTS] bool
    cell: torch.Tensor         # [n, 2] long: cell index x * MAX_H + y of each tank
    maze: torch.Tensor         # [n, MAZE_PLANES, MAX_H, MAX_W] float: static planes of the current maze
    maze_id: torch.Tensor      # [n] long: changes exactly when an environment's maze changes


def empty_obs(n, device="cpu", dtype=torch.float32, *, version=VERSION):
    """Zeros of the right shapes: a stand-in for tests of code that only needs the contract."""
    z = lambda *shape, dt=dtype: torch.zeros(*shape, device=device, dtype=dt)
    pub, rel = widths(version)
    return Obs(pub=z(n, 2, pub), priv=z(n, 2, PRIV), rel=z(n, 2, rel), glob=z(n, GLOB),
               bullets=z(n, 2, SLOTS, BUL), bullet_mask=z(n, 2, SLOTS, dt=torch.bool),
               cell=z(n, 2, dt=torch.long), maze=z(n, MAZE_PLANES, MAX_H, MAX_W), maze_id=z(n, dt=torch.long))
