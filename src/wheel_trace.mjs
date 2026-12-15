// Engine oracle for test_wheel_sim.py. Read maze-bank seeds on stdin and emit one trace per line.
import fs from "node:fs";
import { readMaze, readTanks, readBullets } from "./engine_maze.mjs";

const [wasmPath, frameCount] = process.argv.slice(2);
const wasm = (await WebAssembly.instantiate(fs.readFileSync(wasmPath), {})).instance.exports;
const view = h => new Float32Array(wasm.memory.buffer, wasm.kf_render_ptr(h), wasm.kf_render_len(h));

function trace(seed, scenario, learner = -1) {
  let h = wasm.kf_new(seed, 0);
  let state = (seed ^ 0x4f17b31d) >>> 0;
  function random() {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 4294967296;
  }
  try {
    const start = view(h);
    const maze = readMaze(start);
    const tanks = readTanks(start).map(t => t.slice(0, 3));
    const frames = [];
    let reset = false;
    let wallPhase = "approach";
    // A ten-cell column takes at most 200 frames to traverse in reverse.
    const limit = {tap: 7, wall: 220}[scenario] ?? Number(frameCount);
    for (let t = 0; t < limit; t++) {
      if (reset) {
        wasm.kf_free(h);
        h = wasm.kf_new(seed, 0);
      }
      const before = view(h);
      const frozen = Boolean(before[14]), previous = readTanks(before);
      const commands = [];
      for (let seat = 0; seat < 2; seat++) {
        let tap = random() < 0.2;
        let heading = random() < 0.7 ? Math.floor(random() * 128) * 2.8125 : null;
        let throttle = Math.floor(random() * 3), turn = Math.floor(random() * 3);
        let stepFire = 0;
        if (seat === learner) {
          const action = 6 * throttle + 2 * turn + Number(random() < 0.2);
          wasm.kf_set_hybrid_action(h, seat, action);
          commands.push({tap: false, heading: null, fired: 0, snapped: 0, action});
          continue;
        }
        if (scenario === "tap") {
          // The second tap encounters a held trigger. Its release permits another step shot.
          tap = true;
          heading = t === 0 ? 371.250001 : (t === 1 ? -180 : null);
          throttle = turn = 1;
          stepFire = Number(t < 2);
        }
        if (scenario === "wall") {
          // Seat 0 backs its shorter rear against a horizontal wall, then tries to
          // swing its longer barrel into that wall. Seat 1 stays still.
          tap = false;
          heading = seat === 0 ? {approach: 180, align: 92.8125, fallback: 0}[wallPhase] : null;
          throttle = seat === 0 && wallPhase === "approach" ? 0 : 1;
          turn = seat === 0 && wallPhase === "fallback" ? 2 : 1;
        }
        let fired = 0;
        if (tap && previous[seat][3] && !frozen) {
          fired = wasm.kf_set_fire_immediate(h, seat, 1);
          wasm.kf_set_fire_immediate(h, seat, 0);
        }
        // An accepted press rebuilds the render buffer with the new bullet already visible.
        const muzzle = fired ? readBullets(view(h)).at(-1) : null;
        const snapped = heading === null ? 0 : wasm.kf_set_rotation_if_clear(h, seat, heading);
        if (heading === null) throttle = turn = 1;
        const action = 6 * throttle + 2 * turn + stepFire;
        if (snapped) turn = 1;
        wasm.kf_set_input(h, seat, +(throttle === 2), +(throttle === 0),
                          +(turn === 0), +(turn === 2), stepFire, 1);
        commands.push({tap, heading, fired, snapped, action, muzzle});
      }
      const flags = wasm.kf_step(h);
      const buf = view(h);
      const current = readTanks(buf);
      frames.push({reset, commands, flags, tanks: current, bullets: readBullets(buf),
                   end: buf[13], frozen: buf[14], winner: buf[15]});
      if (scenario === "wall") {
        if (wallPhase === "fallback") break;
        if (wallPhase === "align") wallPhase = "fallback";
        else if (current[0][1] === previous[0][1]) wallPhase = "align";
      }
      // Check one fully frozen frame too, then replay from this same bank maze.
      reset = frozen;
    }
    return {seed, scenario, ...maze, tanks, frames};
  } finally {
    wasm.kf_free(h);
  }
}

const seeds = JSON.parse(fs.readFileSync(0, "utf8"));
console.log(JSON.stringify(trace(seeds[0], "tap")));
console.log(JSON.stringify(trace(seeds[0], "wall")));
for (const learner of [0, 1]) console.log(JSON.stringify(trace(seeds[0], "mixed", learner)));
for (const seed of seeds) console.log(JSON.stringify(trace(seed, "wheel")));
