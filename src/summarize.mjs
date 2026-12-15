// Summarize a folder of arena results (the .jsonl files run_matrix.mjs writes).
//
//   node src/summarize.mjs <results-dir> [--json summary.json] [--md summary.md]
//
// For every pair of bots it reports the first bot's wins, losses and double KOs over both seat
// orders, its win-minus-loss margin with a 95 % interval bootstrapped by seed (a seed counts only
// when both seat orders were played on it), who died first, and round length. For every bot it
// reports the time per decision merged over all its matches. Files without a final {"done":true}
// line are incomplete and left out.

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { BOTS } from "./arena.mjs";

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

function mergeTiming(into, timing) {
  if (!timing || !timing.n) return;
  into.n += timing.n; into.sum += timing.sum; into.max = Math.max(into.max, timing.max);
  for (const [bin, count] of Object.entries(timing.hist)) into.hist[bin] = (into.hist[bin] ?? 0) + count;
}
/** Upper edge, in ms, of the quarter-octave bin (in microseconds) holding quantile q. */
function quantile(timing, q) {
  if (!timing.n) return null;
  const bins = Object.keys(timing.hist).map(Number).sort((a, b) => a - b);
  let seen = 0;
  for (const bin of bins) {
    seen += timing.hist[bin];
    if (seen >= q * timing.n) return Math.min(timing.max, 2 ** ((bin + 1) / 4) / 1000);
  }
  return timing.max;
}
const emptyTiming = () => ({ n: 0, sum: 0, max: 0, hist: {} });
const order = (name) => { const i = BOTS.indexOf(name); return i < 0 ? BOTS.length : i; };

export function summarize(dir) {
  const files = fs.readdirSync(dir).filter((name) => name.endsWith(".jsonl")).sort();
  const pairs = new Map();   // "a|b" (a before b in BOTS) -> seed -> { ab: match | null, ba: match | null }
  const decide = new Map();  // bot -> timing of its decisions
  const step = new Map();    // "a|b" -> timing of kf_step
  const meta = { files: 0, incomplete: [], pageSha256: new Set(), node: new Set(), seconds: 0, frames: 0 };

  for (const name of files) {
    const lines = fs.readFileSync(path.join(dir, name), "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l));
    const done = lines.at(-1);
    if (!done?.done) { meta.incomplete.push(name); continue; }
    meta.files += 1; meta.pageSha256.add(done.pageSha256); meta.node.add(done.node);
    meta.seconds += done.seconds; meta.frames += done.frames;
    for (const match of lines.slice(0, -1)) {
      const [a, b] = [match.left, match.right].sort((x, y) => order(x) - order(y) || (x < y ? -1 : 1));
      const key = `${a}|${b}`;
      if (!pairs.has(key)) { pairs.set(key, new Map()); step.set(key, emptyTiming()); }
      const bySeed = pairs.get(key);
      if (!bySeed.has(match.seed)) bySeed.set(match.seed, { ab: null, ba: null });
      // In a mirror match (a === b) the first order seen is "ab", the repeat "ba".
      const slot = match.left === a && bySeed.get(match.seed).ab === null ? "ab" : "ba";
      bySeed.get(match.seed)[slot] = match;
      [match.left, match.right].forEach((bot, seat) => {
        if (!decide.has(bot)) decide.set(bot, emptyTiming());
        mergeTiming(decide.get(bot), match.ms[seat]);
      });
      mergeTiming(step.get(key), match.stepMs);
    }
  }

  const rows = [];
  for (const [key, bySeed] of pairs) {
    const [a, b] = key.split("|");
    const mirror = a === b;
    const total = { rounds: 0, win: 0, loss: 0, double: 0, firstKill: 0, firstDeath: 0, sameFrame: 0,
      frames: 0, leftRounds: 0, leftWin: 0, rightRounds: 0, rightWin: 0, stalled: 0, desync: 0, matches: 0 };
    const perSeed = [];
    let unpaired = 0;
    for (const [, both] of bySeed) {
      const complete = mirror ? both.ab !== null : both.ab !== null && both.ba !== null;
      if (!complete) { unpaired += 1; continue; }
      let seedRounds = 0, seedMargin = 0;
      for (const [slot, match] of Object.entries(both)) {
        if (match === null) continue;
        const aSeat = slot === "ab" ? 0 : 1; // seat of bot a in this match
        total.matches += 1;
        if (match.stalled) total.stalled += 1;
        if (match.desyncFrame >= 0) total.desync += 1;
        for (const round of match.rounds) {
          total.rounds += 1; seedRounds += 1; total.frames += round.f;
          const won = round.w === aSeat, lost = round.w === 1 - aSeat;
          if (won) { total.win += 1; seedMargin += 1; }
          else if (lost) { total.loss += 1; seedMargin -= 1; }
          else total.double += 1;
          if (round.d === 1 - aSeat) total.firstKill += 1;
          else if (round.d === aSeat) total.firstDeath += 1;
          else if (round.d === 2) total.sameFrame += 1;
          if (aSeat === 0) { total.leftRounds += 1; if (won) total.leftWin += 1; }
          else { total.rightRounds += 1; if (won) total.rightWin += 1; }
        }
      }
      if (seedRounds) perSeed.push([seedMargin, seedRounds]);
    }
    if (!total.rounds) continue;
    // Bootstrap the margin by seed: resample seeds, recompute sum(margin) / sum(rounds).
    const random = mulberry32(20261123);
    const draws = [];
    for (let i = 0; i < 2000; i++) {
      let margin = 0, rounds = 0;
      for (let k = 0; k < perSeed.length; k++) {
        const [m, r] = perSeed[Math.floor(random() * perSeed.length)];
        margin += m; rounds += r;
      }
      draws.push(margin / rounds);
    }
    draws.sort((x, y) => x - y);
    rows.push({
      a, b, seeds: perSeed.length, unpaired, matches: total.matches, rounds: total.rounds,
      win: total.win, loss: total.loss, double: total.double,
      winRate: total.win / total.rounds, lossRate: total.loss / total.rounds, doubleRate: total.double / total.rounds,
      margin: (total.win - total.loss) / total.rounds, marginLow: draws[49], marginHigh: draws[1949],
      firstKillRate: total.firstKill / total.rounds, firstDeathRate: total.firstDeath / total.rounds,
      meanSettleFrames: total.frames / total.rounds,
      winAsLeft: total.leftRounds ? total.leftWin / total.leftRounds : null,
      winAsRight: total.rightRounds ? total.rightWin / total.rightRounds : null,
      stalledMatches: total.stalled, desyncMatches: total.desync,
      stepMeanMs: step.get(key).n ? step.get(key).sum / step.get(key).n : null,
      stepP99Ms: quantile(step.get(key), 0.99),
    });
  }
  rows.sort((x, y) => order(x.a) - order(y.a) || order(x.b) - order(y.b));

  const timing = [...decide].filter(([, t]) => t.n).map(([bot, t]) => ({
    bot, decisions: t.n, meanMs: t.sum / t.n, p50Ms: quantile(t, 0.5), p99Ms: quantile(t, 0.99), maxMs: t.max,
  })).sort((x, y) => order(x.bot) - order(y.bot));

  return {
    files: meta.files, incomplete: meta.incomplete, pageSha256: [...meta.pageSha256], node: [...meta.node],
    cpuSeconds: +meta.seconds.toFixed(1), frames: meta.frames, pairs: rows, timing,
  };
}

const pct = (x) => (x === null ? "" : (100 * x).toFixed(1));
const ms = (x) => (x === null ? "" : x < 0.1 ? x.toFixed(3) : x < 10 ? x.toFixed(2) : x.toFixed(1));

export function markdown(summary) {
  const out = [];
  out.push(`Results from ${summary.files} complete files (${summary.incomplete.length} incomplete), `
    + `${summary.frames} frames, ${summary.cpuSeconds} CPU-seconds; page sha256 ${summary.pageSha256.join(", ")}; `
    + `Node ${summary.node.join(", ")}.`, "");
  out.push("## Pairings", "",
    "Rates are the first bot's, over both seat orders. Margin = win minus loss, with a 95 % interval bootstrapped by seed.",
    "First kill = the share of rounds in which the second bot died first.", "",
    "| first | second | seeds | rounds | win % | loss % | double % | margin (95 %) | first kill % | win % left | win % right | settle frames | stalled | desync |",
    "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|");
  for (const r of summary.pairs) {
    out.push(`| ${r.a} | ${r.b} | ${r.seeds} | ${r.rounds} | ${pct(r.winRate)} | ${pct(r.lossRate)} | ${pct(r.doubleRate)} | `
      + `${(100 * r.margin).toFixed(1)} (${(100 * r.marginLow).toFixed(1)} to ${(100 * r.marginHigh).toFixed(1)}) | `
      + `${pct(r.firstKillRate)} | ${pct(r.winAsLeft)} | ${pct(r.winAsRight)} | ${r.meanSettleFrames.toFixed(0)} | `
      + `${r.stalledMatches} | ${r.desyncMatches} |`);
  }
  out.push("", "## Time per decision", "",
    "Wall time of one call to the bot's act(), in milliseconds, on the machine that ran the matches. "
    + "Laika and the Killfield planner decide inside the engine step and have no row.", "",
    "| bot | decisions | mean | p50 | p99 | max |", "|---|---:|---:|---:|---:|---:|");
  for (const t of summary.timing) {
    out.push(`| ${t.bot} | ${t.decisions} | ${ms(t.meanMs)} | ${ms(t.p50Ms)} | ${ms(t.p99Ms)} | ${ms(t.maxMs)} |`);
  }
  out.push("", "## Engine step", "",
    "Wall time of kf_step per pairing (it contains the Killfield planner and Laika when they play).", "",
    "| first | second | mean ms | p99 ms |", "|---|---|---:|---:|");
  for (const r of summary.pairs) out.push(`| ${r.a} | ${r.b} | ${ms(r.stepMeanMs)} | ${ms(r.stepP99Ms)} |`);
  return out.join("\n") + "\n";
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [dir, ...rest] = process.argv.slice(2);
  if (!dir) { console.error("usage: node src/summarize.mjs <results-dir> [--json file] [--md file]"); process.exit(2); }
  const summary = summarize(dir);
  const text = markdown(summary);
  for (let i = 0; i < rest.length; i += 2) {
    if (rest[i] === "--json") fs.writeFileSync(rest[i + 1], JSON.stringify(summary, null, 1) + "\n");
    else if (rest[i] === "--md") fs.writeFileSync(rest[i + 1], text);
  }
  process.stdout.write(text);
}
