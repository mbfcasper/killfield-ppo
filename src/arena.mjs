// Headless arena: play two bots of an unpacked Killfield page against each other.
//
//   node src/arena.mjs --root <unpacked> --left neon3 --right hybrid --seeds 1000-1009 \
//        --rounds 10 [--max-round-frames 3000] [--out matches.jsonl]
//
// A match is one engine handle on one seed, playing `--rounds` rounds in a row, as the page's
// Watch mode does: seat 0 is "left", seat 1 is "right". The bots are driven by the page's own
// modules, in the order its viewer.js uses (tick() and tickV4Match(), Watch branch):
//   - Laika and the Killfield planner run inside kf_step;
//   - a network or search policy reads its observation, picks one of 18 button actions, and the
//     arena hands it to kf_set_hybrid_action;
//   - a Neon bot keeps its own copy of the match: it is told both seats' buttons each frame, or,
//     against an engine-side bot whose buttons are not visible, the observed poses and bullets.
// There is no opening pause and no actuation delay in Watch mode, and no round time limit in the
// engine: a round ends only by a kill. `--max-round-frames` stops a match whose round has run that
// long with both tanks alive and marks it "stalled".
//
// Output: one JSON line per match, then a {"done":true} line. Needs Node 22 or newer.
// Nothing here runs on the Mac (see ../AGENTS.md).

import fs from "node:fs";
import path from "node:path";
import { register } from "node:module";
import { HEADER, readMaze, readTanks } from "./engine_maze.mjs";
import { fileURLToPath, pathToFileURL } from "node:url";
import { performance } from "node:perf_hooks";

export const BOTS = [
  "laika", "killfield", "hybrid", "hybrid_night2", "anchor_v3", "prism2", "c9",
  "neon1", "neon15", "neon2", "neon3", "neon3_agg", "v6n", "v6s", "wheel08",
];
// Bots that decide inside kf_step: their buttons are not visible to the arena or to a Neon bot.
const ENGINE_BOTS = new Set(["laika", "killfield", "v6n", "v6s"]);
// V6N (a pure network) and V6S (the same weights with a search) live in a fork of the engine,
// kfv6-runtime.wasm, from the page killfield_v6n.html (--v6-dir). As in that page, a match with a V6
// bot runs wholly on the fork, the other seat included; every other match runs on kf_engine.wasm.
const V6_BOTS = new Set(["v6n", "v6s"]);
// [kind, maxFrames] exactly as the page's viewer.js passes them to loadV4().
const NEON = { neon1: [0, 100000], neon15: [1, 750], neon2: [2, 750], neon3: [3, 750], neon3_agg: [4, 750] };
const HYBRID_FAMILY = {
  hybrid: ["assets/hybrid.json", "assets/hybrid.bin"],
  anchor_v3: ["assets/anchor_v3.json", "assets/anchor_v3.bin"],
  hybrid_night2: ["assets/hybrid_night2.json", "assets/hybrid_night2.bin"],
};
const MIME = { ".wasm": "application/wasm", ".json": "application/json", ".js": "text/javascript" };

/** Quarter-octave histogram of durations, in microseconds, so runs can be merged exactly. */
export class Timing {
  constructor() { this.n = 0; this.sum = 0; this.max = 0; this.hist = {}; }
  add(ms) {
    this.n += 1; this.sum += ms; if (ms > this.max) this.max = ms;
    const bin = ms <= 0.001 ? 0 : Math.max(0, Math.floor(4 * Math.log2(ms * 1000)));
    this.hist[bin] = (this.hist[bin] ?? 0) + 1;
  }
  toJSON() { return { n: this.n, sum: +this.sum.toFixed(3), max: +this.max.toFixed(3), hist: this.hist }; }
}

function renderBuffer(wasm, handle) {
  return new Float32Array(wasm.memory.buffer, wasm.kf_render_ptr(handle), wasm.kf_render_len(handle));
}
function tanksOf(buf) {
  const base = HEADER + (buf[5] | 0) * 4;
  return Array.from({ length: buf[6] | 0 }, (_, i) => {
    const o = base + i * 6;
    return { x: buf[o], y: buf[o + 1], rotation: buf[o + 2], alive: buf[o + 3] > 0.5 };
  });
}
function bulletsOf(buf) {
  const base = HEADER + (buf[5] | 0) * 4 + (buf[6] | 0) * 6;
  return Array.from({ length: buf[7] | 0 }, (_, i) => ({ x: buf[base + i * 2], y: buf[base + i * 2 + 1] }));
}

/** An external bot (the brief of task 003, heuristic bots): the public frame as plain objects. */
function publicContext(buf, seat, cache) {
  const round = buf[9] | 0, nWalls = buf[5] | 0;
  if (cache.round !== round || cache.nWalls !== nWalls) {
    cache.walls = Array.from({ length: nWalls }, (_, i) => {
      const p = HEADER + 4 * i;
      return [buf[p], buf[p + 1], buf[p + 2], buf[p + 3]];
    });
    cache.round = round; cache.nWalls = nWalls;
  }
  const tanks = tanksOf(buf);
  return {
    frame: buf[8] | 0, round, seat, mazeW: buf[0] | 0, mazeH: buf[1] | 0, scale: buf[2], halfT: buf[3],
    walls: cache.walls, tanks, me: tanks[seat], opp: tanks[1 - seat], bullets: bulletsOf(buf),
  };
}

// Resolve wheel-page dependencies relative to their own import map. Both pages
// use the same bare keys for input.js and constants.js.
export async function loadWheelPage(directory) {
  const root = path.resolve(directory);
  const manifestPath = path.join(root, "manifest.json");
  const manifest = fs.existsSync(manifestPath) ? JSON.parse(fs.readFileSync(manifestPath, "utf8")) : null;
  const folder = manifest ? path.join(root, "modules") : root;
  const wheelImports = {};
  for (const name of ["wheel06", "wheel-arena", "input", "constants", "pad"]) {
    const key = `killfield/src/${name}.js`;
    const file = manifest ? manifest.modules[key].file : key.replaceAll("/", "__");
    wheelImports[key] = pathToFileURL(path.join(folder, file)).href;
  }
  // A distinct ESM instance keeps the original Neon import map in its own hook.
  const hook = new URL("./arena_hooks.mjs", import.meta.url);
  hook.searchParams.set("wheel", folder);
  register(hook, { data: { scoped: wheelImports, prefix: pathToFileURL(folder + path.sep).href } });
  const [{ WheelBot }, { joystickButtons }] = await Promise.all([
    import(wheelImports["killfield/src/wheel06.js"]), import(wheelImports["killfield/src/input.js"]),
  ]);
  return {
    make(getBuffer, header, seat) {
      return new WheelBot(getBuffer, header, seat, { decisions: 0, decisionMax: 0, late: 0 });
    },
    fired(bot, oldRotation) {
      const { x, y, r } = bot.me;
      bot.fired({ x, y, r, a: (oldRotation - 90) * Math.PI / 180 });
    },
    controls(bot, command, oldRotation) {
      let rotation = NaN, action = 8;
      if (bot.me?.live && command?.angle != null) {
        const angle = command.angle;
        rotation = ((angle * 180 / Math.PI + 90) % 360 + 360) % 360;
        const radius = command.go ? 0.85 : 0.15;
        const stick = joystickButtons(radius * Math.cos(angle), radius * Math.sin(angle), oldRotation, 360);
        const throttle = command.reverse || stick.backup ? 0 : stick.forward ? 2 : 1;
        const turn = stick.turnLeft ? 0 : stick.turnRight ? 2 : 1;
        action = 6 * throttle + 2 * turn;
      }
      return { fire: Boolean(bot.me?.live && command?.fire), rotation, action };
    },
  };
}

/** Set up the globals the page's modules expect, and load the engine. `extDir` holds external bots:
 *  the bot named "x-NAME" is <extDir>/NAME/bot.mjs. */
export async function createArena(root, { extDir = null, v6Dir = null, wheelDir = null } = {}) {
  root = path.resolve(root);
  const manifest = JSON.parse(fs.readFileSync(path.join(root, "manifest.json"), "utf8"));
  const pageDir = path.join(root, "page");
  const modulesDir = path.join(root, "modules");
  const baseURI = pathToFileURL(pageDir + path.sep).href;
  globalThis.document = { baseURI };
  globalThis.location = { href: baseURI };

  // The page serves its embedded files through a fetch() override; here they are on disk.
  // Anything that is not one of those files is refused: the bots get no network.
  globalThis.fetch = async (resource) => {
    const url = new URL(typeof resource === "string" || resource instanceof URL ? resource : resource.url, baseURI);
    url.search = ""; url.hash = "";
    if (url.protocol !== "file:" || !url.href.startsWith(baseURI)) throw new Error(`fetch refused: ${url.href}`);
    const file = fileURLToPath(url);
    if (!fs.existsSync(file)) return new Response(null, { status: 404 });
    return new Response(fs.readFileSync(file), {
      headers: { "Content-Type": MIME[path.extname(file)] ?? "application/octet-stream" },
    });
  };

  const urlOf = (file) => pathToFileURL(path.join(modulesDir, file)).href;
  const imports = {}, shims = {};
  for (const [specifier, entry] of Object.entries(manifest.modules)) {
    (specifier.startsWith("node:") ? shims : imports)[specifier] = urlOf(entry.file);
  }
  register("./arena_hooks.mjs", import.meta.url, {
    data: { imports, shims, c9Prefix: pathToFileURL(path.join(modulesDir, "c9") + path.sep).href },
  });

  const load = async (file) => (await WebAssembly.instantiate(fs.readFileSync(file), {})).instance.exports;
  const publicWasm = await load(path.join(pageDir, "kf_engine.wasm"));
  const v6Wasm = v6Dir ? await load(path.join(v6Dir, "kfv6-runtime.wasm")) : null;
  const v6Weights = v6Dir ? new Uint8Array(fs.readFileSync(path.join(v6Dir, "v6n.kfv6"))) : null;
  if (v6Weights && v6Weights.byteLength !== v6Wasm.kf_v6_weights_len()) throw new Error("v6n.kfv6 has the wrong size");
  // The engine of the match being played (the closures below read it through this variable).
  let wasm = publicWasm;
  const ranked = await import("killfield/src/ranked.js");
  const { HybridPolicy } = await import("killfield/src/hybrid.js");
  const rays = ranked.KILLFIELD_RAYS ?? 512;

  let currentHandle = null;
  const models = {};
  const model = (name) => (models[name] ??= HybridPolicy.load(...HYBRID_FAMILY[name]));
  let wheelPage;
  let v4Module = null;
  const factories = {};

  /** A function that makes one seat's policy, or null for an engine-side bot. */
  async function factory(name, wheelMirror = false) {
    const key = wheelMirror ? name + ":wheel" : name;
    if (Object.hasOwn(factories, key)) return factories[key];
    let made;
    if (V6_BOTS.has(name) && !v6Dir) throw new Error(`bot "${name}" needs --v6-dir`);
    if (ENGINE_BOTS.has(name)) made = null;
    else if (HYBRID_FAMILY[name]) { const policy = await model(name); made = () => policy; }
    else if (name === "wheel08") {
      if (!wheelDir) throw new Error("wheel08 needs --wheel-dir");
      wheelPage ??= await loadWheelPage(wheelDir);
      made = (_, seat) => wheelPage.make(() => renderBuffer(wasm, currentHandle), HEADER, seat);
    } else if (NEON[name]) {
      v4Module ??= await import("killfield/src/v4bot.js");
      const [kind, maxFrames] = NEON[name];
      if (wheelMirror) {
        // Keep the Neon page's policy loader and model selection. The author's
        // v0.8 native core fixes its mirror's collision tests at wheel headings.
        // A separate loader instance isolates its cached WASM module.
        const mirrorPage = path.resolve(wheelDir, "page");
        if (!fs.existsSync(path.join(mirrorPage, "src/v4bot_core.wasm"))) {
          throw new Error("wheel08 vs Neon needs the unpacked v0.8 page assets in --wheel-dir/page");
        }
        const wrapper = new URL(imports["killfield/src/v4bot.js"]);
        wrapper.searchParams.set("wheel-mirror", mirrorPage);
        const mirror = await import(wrapper.href);
        globalThis.document.baseURI = pathToFileURL(mirrorPage + path.sep).href;
        try {
          made = await mirror.loadV4(kind, { maxFrames });
        } finally {
          globalThis.document.baseURI = baseURI;
        }
      } else {
        made = await v4Module.loadV4(kind, { maxFrames });
      }
    } else if (name === "c9") {
      const { loadC9 } = await import("killfield/src/c9.js");
      made = await loadC9(() => renderBuffer(wasm, currentHandle));
      // C9 was written for Node, where fs.readFileSync returns a Buffer and JSON.parse(buffer) reads
      // its text. The page's browser shim hands out plain Uint8Arrays, on which JSON.parse throws
      // ("Unexpected non-whitespace character after JSON at position 3"), so as packaged C9's
      // constructor fails in readPolicyWeights (c9/p2_models/index.mjs). Hand its JSON files back as
      // Buffers over the same bytes, which is what its own Node environment gives it. The wasm and
      // weight entries stay the page's objects: its digest and compile caches are keyed by them.
      for (const [key, bytes] of globalThis.__c9Vfs) {
        if (key.endsWith(".json")) {
          globalThis.__c9Vfs.set(key, Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength));
        }
      }
    } else if (name === "prism2") {
      const [{ loadPrism2 }, hybrid, anchor, night] = await Promise.all([
        import("killfield/src/prism2.js"), model("hybrid"), model("anchor_v3"), model("hybrid_night2"),
      ]);
      made = await loadPrism2(hybrid, anchor, night);
    } else if (name.startsWith("x-")) {
      if (!extDir) throw new Error(`bot "${name}" needs --ext-dir`);
      const file = path.resolve(extDir, name.slice(2), "bot.mjs");
      const { createBot } = await import(pathToFileURL(file).href);
      made = (seed, seat) => {
        // The bot gets a generator seed of its own, not the match seed.
        const bot = createBot({ seat, rngSeed: (Math.imul(seed >>> 0, 2654435761) + 97 * seat + 12345) >>> 0 });
        const cache = { round: -1, nWalls: -1, walls: null };
        let lastRound = -1;
        const policy = {
          errors: [], invalid: 0,
          act(_observation, _mask, _dodge, seatNow) {
            const buf = renderBuffer(wasm, currentHandle);
            const ctx = publicContext(buf, seatNow, cache);
            if (buf[14] > 0.5 || !ctx.me?.alive) return 8;
            try {
              if (ctx.round !== lastRound) { lastRound = ctx.round; bot.newRound?.(ctx); }
              // The raw public render buffer goes along for bots written against the page's buffer (Apex).
              const action = bot.act(ctx, buf);
              if (Number.isInteger(action) && action >= 0 && action < 18) return action;
              policy.invalid += 1;
            } catch (error) {
              if (policy.errors.length < 3) policy.errors.push(String(error?.stack ?? error).slice(0, 600));
              policy.invalid += 1;
            }
            return 8;
          },
        };
        return policy;
      };
    } else throw new Error(`unknown bot "${name}"; known: ${BOTS.join(", ")}, or x-NAME with --ext-dir`);
    factories[key] = made;
    return made;
  }

  /** Play one match; `left` sits in seat 0 and `right` in seat 1. */
  async function playMatch({ seed, left, right, rounds, maxRoundFrames = 3000, trace = 0, record = null }) {
    const names = [left, right];
    const wheelMatch = names.includes("wheel08");
    if (wheelMatch && !wheelDir) throw new Error("wheel08 needs --wheel-dir");
    const make = [];
    for (const name of names) make.push(await factory(name, wheelMatch && Object.hasOwn(NEON, name)));
    wasm = names.some((name) => V6_BOTS.has(name)) ? v6Wasm : publicWasm;
    const v4 = v4Module ?? { action18ToMask: null, maskToAction18: null };
    let laikaMask = 0;
    names.forEach((name, seat) => { if (name === "laika") laikaMask |= 1 << seat; });
    const handle = wasm.kf_new(seed >>> 0, laikaMask);
    currentHandle = handle;
    const policies = [null, null];
    names.forEach((name, seat) => {
      if (name === "killfield") {
        // Only Laika's script is simulated exactly by the planner; any other opponent gets the
        // "assume it holds its current buttons" model, as in the page.
        wasm.kf_attach_mpc(handle, seat, seat === 0 ? 7 : 11, rays, names[1 - seat] === "laika" ? 0 : 1);
      } else if (V6_BOTS.has(name)) {
        // As the page's kfv5.js: the weights go into the handle, then the agent is attached to the seat.
        // The pointer first: asking for it can grow the memory, which detaches the old buffer.
        const at = wasm.kf_v6_weights_ptr(handle);
        new Uint8Array(wasm.memory.buffer, at, v6Weights.byteLength).set(v6Weights);
        const ok = name === "v6s" ? wasm.kf_attach_v6_search(handle, seat, 0.5, 0) : wasm.kf_attach_v6(handle, seat);
        if (ok !== 1) throw new Error(`could not attach ${name}`);
      } else if (name !== "laika") {
        policies[seat] = make[seat](seed >>> 0, seat);
        if (policies[seat]?.isV4) policies[seat].start(seed >>> 0, seat);
      }
    });
    const v4Match = policies.some((policy) => policy?.isV4);
    // tickV4Match stages Neon's action before dispatchWheel, in either seat.
    const dispatchOrder = v4Match && left === "wheel08" ? [1, 0] : [0, 1];
    const timing = [new Timing(), new Timing()];
    const stepTiming = new Timing();
    // The V6 bots decide in kf_plan_vectors, which the page's tick() calls first in every frame; kf_step
    // then applies what they staged. With one V6 seat that call is its decision time.
    const v6Seats = [0, 1].filter((seat) => V6_BOTS.has(names[seat]));
    const planTiming = new Timing();
    const result = { seed, left, right, rounds: [], frames: 0, stalled: false, desyncFrame: -1 };
    let roundFrames = 0;
    let firstDeath = null;
    // --trace N: keep the frames of up to N rounds that an external bot did not win, for its author.
    const traced = trace > 0 ? [0, 1].filter((seat) => names[seat].startsWith("x-")) : [];
    let roundTrace = [];
    const r2 = (v) => Math.round(v * 100) / 100;
    // --record: every round as a replayable record (maze, start poses, both seats' buttons each frame until the
    // round is scored), for imitation data replayed through src/tsim.py. A seat decided inside the engine has no
    // visible buttons: `known` says which seats can be replayed.
    // A V6 seat's buttons are read from the engine fork after kf_plan_vectors (kf_planned_action), so they are
    // recorded too when the fork exports it.
    const known = names.map((name) => !ENGINE_BOTS.has(name)
      || (V6_BOTS.has(name) && typeof wasm.kf_planned_action === "function"));
    const planned = [null, null];
    let rec = null;

    try {
      while (result.rounds.length < rounds) {
        if (v6Seats.length) {
          const start = performance.now();
          wasm.kf_plan_vectors(handle);
          const spent = performance.now() - start;
          if (typeof wasm.kf_planned_action === "function") {
            for (const seat of v6Seats) planned[seat] = wasm.kf_planned_action(handle, seat);
          }
          planTiming.add(spent);
          if (v6Seats.length === 1) timing[v6Seats[0]].add(spent);
        }
        const pre = renderBuffer(wasm, handle);
        const frozen = pre[14] > 0.5;
        const tanks = tanksOf(pre);
        const actions = [null, null];
        const wheelPlans = wheelMatch ? [] : null;
        const wheelRecord = record && wheelMatch
          ? { fire_now: [false, false], rotation: [null, null], snapped_heading: [null, null] } : null;
        if (record && roundFrames === 0 && !frozen) {
          rec = {
            seed, round: result.rounds.length + 1, left, right, known, ...readMaze(pre),
            tanks: readTanks(pre).map(([x, y, rotation]) => [x, y, rotation]), frames: [],
          };
        }
        for (let seat = 0; seat < 2; seat++) {
          const policy = policies[seat];
          if (!policy) continue;
          if (names[seat] === "wheel08") {
            const start = performance.now();
            const command = policy.act();
            timing[seat].add(performance.now() - start);
            wheelPlans[seat] = wheelPage.controls(policy, command, tanks[seat].rotation);
            continue;
          }
          if (!policy.isV4) {
            const { observation, mask, dodge } = ranked.readObservation(wasm, handle, seat);
            const start = performance.now();
            const chosen = policy.act(observation, mask, dodge, seat);
            timing[seat].add(performance.now() - start);
            // tick() applies every chosen action; tickV4Match() only a live tank's.
            if (!v4Match || (!frozen && tanks[seat]?.alive)) actions[seat] = chosen;
            continue;
          }
          if (frozen || !tanks[seat]?.alive) continue;
          const start = performance.now();
          const buttons = policy.act();
          timing[seat].add(performance.now() - start);
          actions[seat] = v4.maskToAction18(buttons);
        }
        let wheelInput;
        for (const seat of dispatchOrder) {
          if (names[seat] !== "wheel08") {
            if (actions[seat] !== null) wasm.kf_set_hybrid_action(handle, seat, actions[seat]);
            continue;
          }
          const { fire, rotation, action } = wheelPlans[seat];
          const bot = policies[seat];
          const mirror = policies[1-seat]?.isV4 ? policies[1-seat] : null;
          const diverged = () => { if (result.desyncFrame < 0) result.desyncFrame = result.frames + 1; };
          if (fire && tanks[seat].alive && !frozen) {
            if (wheelRecord) wheelRecord.fire_now[seat] = true;
            const fired = wasm.kf_set_fire_immediate(handle, seat, 1);
            wasm.kf_set_fire_immediate(handle, seat, 0);
            if (mirror) {
              const mirrored = mirror.fireImmediate(seat, true);
              mirror.fireImmediate(seat, false);
              if (Boolean(mirrored) !== Boolean(fired)) diverged();
            }
            if (fired) wheelPage.fired(bot, tanks[seat].rotation);
          }
          let executed = action;
          if (Number.isFinite(rotation)) {
            if (wheelRecord) wheelRecord.rotation[seat] = Math.fround(rotation);
            const snapped = wasm.kf_set_rotation_if_clear(handle, seat, rotation);
            if (mirror && Boolean(mirror.setRotationIfClear(seat, rotation)) !== Boolean(snapped)) diverged();
            if (snapped) {
              executed = 6 * Math.floor(action / 6) + 2;
              if (wheelRecord) wheelRecord.snapped_heading[seat] = Math.fround(rotation);
            }
          }
          actions[seat] = executed;
          const throttle = Math.floor(executed / 6), turn = (executed % 6) / 2;
          wheelInput = { forward: +(throttle === 2), backup: +(throttle === 0),
            turnLeft: +(turn === 0), turnRight: +(turn === 2), fire: 0 };
          wasm.kf_set_input(handle, seat, wheelInput.forward, wheelInput.backup,
            wheelInput.turnLeft, wheelInput.turnRight, 0, 1);
        }

        const inferred = [];
        if (v4Match) {
          const m0 = actions[0] === null ? 0 : v4.action18ToMask(actions[0]);
          const m1 = actions[1] === null ? 0 : v4.action18ToMask(actions[1]);
          for (let seat = 0; seat < 2; seat++) {
            const policy = policies[seat];
            if (!policy?.isV4) continue;
            if (ENGINE_BOTS.has(names[1 - seat])) inferred.push([policy, seat === 0 ? m0 : m1]);
            else if (wheelInput) policy.stepContinuous(seat === 0 ? m0 : m1, 1-seat, wheelInput);
            else policy.step(m0, m1);
          }
        }

        const start = performance.now();
        const flags = wasm.kf_step(handle);
        stepTiming.add(performance.now() - start);
        roundFrames += 1;
        result.frames += 1;
        const buf = renderBuffer(wasm, handle);
        const now = tanksOf(buf);

        if (v4Match) {
          let desync = false;
          if (inferred.length) {
            const bullets = bulletsOf(buf);
            for (const [policy, ownMask] of inferred) {
              if (policy.stepObserved(ownMask, now, bullets) < 0) desync = true;
            }
          }
          for (const policy of policies) {
            if (!policy?.isV4) continue;
            for (let i = 0; i < 2; i++) {
              const [x, y, heading, alive] = policy.tank(i);
              if (wheelInput && now[i] && (Boolean(alive) !== now[i].alive ||
                  Math.abs((now[i].rotation - heading + 540) % 360 - 180) > 0.01)) desync = true;
              if (now[i] && (Math.abs(now[i].x - x) > 0.01 || Math.abs(now[i].y - y) > 0.01)) desync = true;
            }
          }
          if (desync && result.desyncFrame < 0) result.desyncFrame = result.frames;
        }

        if (rec) {
          // A seat without a chosen action this frame (a dead or frozen Neon tank) is replayed as no buttons.
          // V6 seats: the action the fork planned (applied inside kf_step, never set from here).
          const shown = [0, 1].map((seat) => (V6_BOTS.has(names[seat]) ? planned[seat] : actions[seat]) ?? 8);
          rec.frames.push({ a: shown, fl: flags, t: readTanks(buf), ...wheelRecord });
          if (flags & 64) {
            rec.winner = buf[15] | 0;
            record(rec);
            rec = null;
          }
        }
        if (traced.length) {
          // One frame: the buttons each seat pressed (null = decided inside the engine or no input),
          // then the state after the step.
          roundTrace.push([actions[0], actions[1],
            now.map((t) => [r2(t.x), r2(t.y), r2(t.rotation), t.alive ? 1 : 0]),
            bulletsOf(buf).map((bullet) => [r2(bullet.x), r2(bullet.y)])]);
        }
        if (firstDeath === null) {
          const dead = [0, 1].filter((seat) => now[seat] && !now[seat].alive);
          if (dead.length) firstDeath = { seat: dead.length === 2 ? 2 : dead[0], frame: roundFrames };
        }
        if (flags & 64) {
          // w: 0 or 1 = that seat won, 2 = double KO. d: who died first (2 = same frame).
          result.rounds.push({
            w: buf[15] | 0, f: roundFrames, d: firstDeath?.seat ?? -1, df: firstDeath?.frame ?? -1,
          });
        }
        if ((flags & 64) && traced.length) {
          const winner = buf[15] | 0;
          if (traced.some((seat) => winner !== seat) && (result.traces?.length ?? 0) < trace) {
            (result.traces ??= []).push({
              round: result.rounds.length, winner, firstDeath, scale: buf[2], halfT: buf[3],
              mazeW: buf[0] | 0, mazeH: buf[1] | 0,
              walls: Array.from({ length: buf[5] | 0 }, (_, i) => Array.from(buf.subarray(HEADER + 4 * i, HEADER + 4 * i + 4))),
              frames: roundTrace,
            });
          }
        }
        if (flags & 1) { roundFrames = 0; firstDeath = null; roundTrace = []; }
        if (firstDeath === null && roundFrames > maxRoundFrames) { result.stalled = true; break; }
      }
    } finally {
      for (const policy of policies) policy?.close?.();
      wasm.kf_free(handle);
      currentHandle = null;
    }
    result.ms = [timing[0], timing[1]];
    result.stepMs = stepTiming;
    if (v6Seats.length) result.planMs = planTiming;
    for (let seat = 0; seat < 2; seat++) {
      if (policies[seat]?.errors?.length || policies[seat]?.invalid) {
        (result.botErrors ??= {})[seat] = { invalid: policies[seat].invalid, errors: policies[seat].errors };
      }
    }
    return result;
  }

  return { manifest, playMatch, factory };
}

export function parseSeeds(text) {
  const seeds = [];
  for (const part of String(text).split(",")) {
    const [first, last = first] = part.split("-").map(Number);
    if (!Number.isInteger(first) || !Number.isInteger(last) || last < first) throw new Error(`bad seeds: ${text}`);
    for (let seed = first; seed <= last; seed++) seeds.push(seed);
  }
  return seeds;
}

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    if (!argv[i].startsWith("--") || argv[i + 1] === undefined) throw new Error(`bad argument: ${argv[i]}`);
    args[argv[i].slice(2)] = argv[i + 1];
  }
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  for (const need of ["root", "left", "right", "seeds"]) {
    if (!args[need]) {
      console.error("usage: node src/arena.mjs --root <unpacked> --left <bot> --right <bot> --seeds A-B "
        + "[--rounds 10] [--max-round-frames 3000] [--out file.jsonl] [--ext-dir DIR] [--v6-dir DIR] [--wheel-dir DIR] [--trace N] [--record file.jsonl]\nbots: "
        + BOTS.join(", ")
        + ", x-NAME (an external bot, <ext-dir>/NAME/bot.mjs)");
      process.exit(2);
    }
  }
  const rounds = Number(args.rounds ?? 10);
  const maxRoundFrames = Number(args["max-round-frames"] ?? 3000);
  const seeds = parseSeeds(args.seeds);
  const arena = await createArena(args.root, { extDir: args["ext-dir"] ?? null, v6Dir: args["v6-dir"] ?? null, wheelDir: args["wheel-dir"] });
  const out = args.out ? fs.openSync(args.out, "w") : null;
  const recordOut = args.record ? fs.openSync(args.record, "w") : null;
  const record = recordOut === null ? null : (rec) => fs.writeSync(recordOut, JSON.stringify(rec) + "\n");
  const emit = (line) => { if (out === null) console.log(line); else fs.writeSync(out, line + "\n"); };
  const started = performance.now();
  const tally = [0, 0, 0];
  let frames = 0;
  for (const seed of seeds) {
    const match = await arena.playMatch({
      seed, left: args.left, right: args.right, rounds, maxRoundFrames, trace: Number(args.trace ?? 0), record,
    });
    for (const round of match.rounds) tally[round.w] += 1;
    frames += match.frames;
    emit(JSON.stringify(match));
  }
  const seconds = (performance.now() - started) / 1000;
  emit(JSON.stringify({
    done: true, left: args.left, right: args.right, seeds: args.seeds, rounds, maxRoundFrames,
    pageSha256: arena.manifest.pageSha256, engine: [args.left, args.right].some((name) => name === "v6n" || name === "v6s") ? "kfv6-runtime" : "kf_engine",
    node: process.version, seconds: +seconds.toFixed(1), frames,
  }));
  if (out !== null) fs.closeSync(out);
  if (recordOut !== null) fs.closeSync(recordOut);
  console.error(`${args.left} vs ${args.right}, seeds ${args.seeds}: left ${tally[0]}, right ${tally[1]}, `
    + `double ${tally[2]}, ${frames} frames in ${seconds.toFixed(1)} s`);
  process.exit(0); // the Neon runtime may keep the event loop alive
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => { console.error(error); process.exit(1); });
}
