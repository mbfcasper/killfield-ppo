// Dump mazes and reference traces from the real engine (kf_engine.wasm), for the tensor port.
//
//   node src/dump_engine.mjs mazes  --wasm kf_engine.wasm --seeds 1-200000 --out mazes.jsonl
//   node src/dump_engine.mjs traces --wasm kf_engine.wasm --seeds 500000-500199 --frames 900 --out traces.jsonl [--fire 0.12]
//
// mazes:  one line per seed, the first round of kf_new(seed): maze size, the wall strokes as two
//         bit strings, both spawn cells and headings. src/tsim.py builds its maze bank from these.
// traces: one line per seed: the same maze and start poses, then one record per frame until the
//         round is scored or --frames ran out. Both seats press random button actions (held for a
//         random number of frames), applied with kf_set_hybrid_action as the page does. Each record
//         has the actions, the engine's step flags, both tank poses and every bullet position after
//         the step. tasks/002-gpu-ppo-*/parity.py replays them through src/tsim.py.
//
// The wasm is the public engine (github.com/Cichlider/killfield, viewer/kf_engine.wasm, sha256
// 7aea2a29...541d at commit 0ccc4ab). Positions come from the render buffer, so they are float32.
// Runs on the run machine, never on the Mac.

import fs from "node:fs";
import { readBullets, readMaze, readTanks } from "./engine_maze.mjs";

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) args[argv[i].replace(/^--/, "")] = argv[i + 1];
  return args;
}
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function main() {
  const [mode, ...rest] = process.argv.slice(2);
  const args = parseArgs(rest);
  if (!["mazes", "traces"].includes(mode) || !args.wasm || !args.seeds || !args.out) {
    console.error("usage: node src/dump_engine.mjs mazes|traces --wasm kf_engine.wasm --seeds A-B --out file.jsonl [--frames 900]");
    process.exit(2);
  }
  const [first, last] = args.seeds.split("-").map(Number);
  const frames = Number(args.frames ?? 900);
  const fireRate = Number(args.fire ?? 0.12);     // chance a frame to hold the trigger
  const wasm = (await WebAssembly.instantiate(fs.readFileSync(args.wasm), {})).instance.exports;
  const view = (handle) => new Float32Array(wasm.memory.buffer, wasm.kf_render_ptr(handle), wasm.kf_render_len(handle));
  const out = fs.openSync(args.out, "w");

  for (let seed = first; seed <= last; seed++) {
    const handle = wasm.kf_new(seed >>> 0, 0);
    const start = view(handle);
    const maze = readMaze(start);
    const tanks = readTanks(start);
    const record = { seed, ...maze, tanks: tanks.map(([x, y, rotation]) => [x, y, rotation]) };
    if (mode === "traces") {
      // Random buttons, each seat holding an action for 1 to 12 frames; firing is rarer than moving.
      const random = mulberry32(seed ^ 0x5bd1e995);
      const held = [8, 8], left = [0, 0];
      record.frames = [];
      for (let f = 0; f < frames; f++) {
        for (let seat = 0; seat < 2; seat++) {
          if (left[seat] <= 0) {
            const throttle = random() < 0.7 ? 2 : random() < 0.5 ? 0 : 1;
            const turn = Math.floor(random() * 3);
            held[seat] = 6 * throttle + 2 * turn;
            left[seat] = 1 + Math.floor(random() * 12);
          }
          left[seat] -= 1;
          const action = held[seat] + (random() < fireRate ? 1 : 0);
          wasm.kf_set_hybrid_action(handle, seat, action);
          held[seat + 2] = action;
        }
        const flags = wasm.kf_step(handle);
        const buf = view(handle);
        record.frames.push({
          a: [held[2], held[3]], fl: flags, t: readTanks(buf), b: readBullets(buf),
          ec: buf[13], fz: buf[14] > 0.5 ? 1 : 0, win: buf[15],
        });
        if (flags & 64) break; // the round was scored
      }
    }
    fs.writeSync(out, JSON.stringify(record) + "\n");
    wasm.kf_free(handle);
  }
  fs.closeSync(out);
  console.error(`${mode}: seeds ${first}-${last} -> ${args.out}`);
}

main().catch((error) => { console.error(error); process.exit(1); });
