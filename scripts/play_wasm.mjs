// Play two exported bots against each other on the Killfield engine, headless, in Node 22 or newer.
//
//   node scripts/play_wasm.mjs --engine kf_engine.wasm --left BOT_DIR --right BOT_DIR \
//        [--seeds 1-20] [--rounds 1] [--temperature 0.25] [--search] [--max-round-frames 3000]
//
// BOT_DIR is an exported bot folder (bot.mjs, kfbot.wasm, kfnet.bin), for example an unzipped release asset.
// kf_engine.wasm is the engine of https://github.com/Cichlider/killfield (viewer/kf_engine.wasm).
// Every seed is one match on that seed's maze sequence: seat 0 is --left, seat 1 is --right, both bots read the
// engine's public render buffer each frame and their buttons go to kf_set_hybrid_action, as the Killfield page does.
// --search turns on search step 1 (settlement solver and safety veto) for both bots.
// Prints one line per match and the totals: wins of each side, double KOs, stalled rounds, decision times and the
// bots' observer desyncs (frames where a bot's own copy of the game disagreed with the engine; 0 is expected).
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";

const HEADER = 138; // render buffer: 18 header slots + 120 paint slots, then the walls, tanks and bullets

function parseArgs(argv) {
  const args = { seeds: "1-10", rounds: "1", temperature: "0.25", "max-round-frames": "3000" };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (key === "search") args.search = true;
    else args[key] = argv[++i];
  }
  if (!args.engine || !args.left || !args.right) {
    console.error("usage: node scripts/play_wasm.mjs --engine kf_engine.wasm --left DIR --right DIR " +
                  "[--seeds A-B] [--rounds N] [--temperature T] [--search] [--max-round-frames F]");
    process.exit(2);
  }
  return args;
}

// The public frame in the shape src/kfbot.mjs reads (its readContext).
function context(buf, seat, cache) {
  const round = buf[9], count = buf[5] | 0, base = HEADER + 4 * count;
  if (cache.round !== round) {
    cache.round = round;
    cache.walls = Array.from({ length: count }, (_, i) => Array.from(buf.subarray(HEADER + 4 * i, HEADER + 4 * i + 4)));
  }
  const tanks = [0, 1].map((s) => {
    const p = base + 6 * s;
    return { x: buf[p], y: buf[p + 1], rotation: buf[p + 2], alive: buf[p + 3] > 0.5 };
  });
  const bulletBase = base + 6 * (buf[6] | 0);
  const bullets = Array.from({ length: buf[7] | 0 }, (_, i) => ({ x: buf[bulletBase + 2 * i], y: buf[bulletBase + 2 * i + 1] }));
  return { round, frame: buf[8], mazeW: buf[0], mazeH: buf[1], walls: cache.walls, tanks, bullets, seat,
           frozen: buf[14] > 0.5 };
}

const args = parseArgs(process.argv.slice(2));
const [first, last] = args.seeds.split("-").map(Number);
const rounds = Number(args.rounds), maxRoundFrames = Number(args["max-round-frames"]);
const temperature = Number(args.temperature), search = !!args.search;
const engine = (await WebAssembly.instantiate(fs.readFileSync(args.engine), {})).instance.exports;
const view = (h) => new Float32Array(engine.memory.buffer, engine.kf_render_ptr(h), engine.kf_render_len(h));
const makers = await Promise.all([args.left, args.right].map(async (dir) =>
  (await import(pathToFileURL(path.resolve(dir, "bot.mjs")).href)).createBot));

const total = { left: 0, right: 0, doubleKO: 0, stalled: 0, ms: [0, 0], decisions: [0, 0], desyncs: [0, 0] };
for (let seed = first; seed <= last; seed++) {
  const handle = engine.kf_new(seed >>> 0, 0);
  const bots = [0, 1].map((seat) => makers[seat]({ seat, rngSeed: (seed * 2 + seat + 1) >>> 0, temperature,
                                                    settle: search, safety: search }));
  const caches = [{}, {}];
  const results = [];
  let roundFrames = 0;
  while (results.length < rounds) {
    const buf = view(handle);
    for (let seat = 0; seat < 2; seat++) {
      const ctx = context(buf, seat, caches[seat]);
      const start = performance.now();
      const action = await bots[seat].act(ctx);
      if (!ctx.frozen && ctx.tanks[seat].alive) {
        total.ms[seat] += performance.now() - start;
        total.decisions[seat] += 1;
      }
      engine.kf_set_hybrid_action(handle, seat, action);
    }
    const flags = engine.kf_step(handle);
    roundFrames += 1;
    if (flags & 64) results.push(view(handle)[15] | 0); // the round was scored: 0 or 1 won, 2 = double KO
    if (flags & 1) roundFrames = 0;                     // a new round started
    if (roundFrames > maxRoundFrames) { results.push(-1); roundFrames = 0; break; }
  }
  engine.kf_free(handle);
  bots.forEach((bot, seat) => { total.desyncs[seat] += bot.desyncs ?? 0; });
  for (const r of results) {
    if (r === 0) total.left++; else if (r === 1) total.right++; else if (r === 2) total.doubleKO++; else total.stalled++;
  }
  console.log(JSON.stringify({ seed, rounds: results }));
}
const ms = [0, 1].map((s) => +(total.ms[s] / Math.max(1, total.decisions[s])).toFixed(2));
console.log(JSON.stringify({ left: args.left, right: args.right, leftWins: total.left, rightWins: total.right,
                             doubleKO: total.doubleKO, stalled: total.stalled, meanMsPerDecision: ms,
                             desyncs: total.desyncs }));
