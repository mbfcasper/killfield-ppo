// Run many arena pairings in parallel, both seat orders on the same seeds, then summarize.
//
//   node src/run_matrix.mjs --root <unpacked> --pairs neon3:hybrid,neon3:c9 --seeds 100000-100099 \
//        --out <results-dir> [--rounds 10] [--jobs 4] [--chunk 10] [--max-round-frames 3000]
//
// Each pair A:B becomes two series, A in seat 0 and B in seat 0, cut into chunks of `--chunk`
// seeds; each chunk is one `node src/arena.mjs` process writing <left>__<right>__<first>-<last>.jsonl.
// A chunk whose file already ends in {"done":true} is skipped, so an interrupted run resumes.
// At the end it writes summary.json and summary.md into the results folder.

import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { BOTS, parseSeeds } from "./arena.mjs";
import { markdown, summarize } from "./summarize.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));

function parseArgs(argv) {
  const args = {};
  for (let i = 0; i < argv.length; i += 2) {
    if (!argv[i].startsWith("--") || argv[i + 1] === undefined) throw new Error(`bad argument: ${argv[i]}`);
    args[argv[i].slice(2)] = argv[i + 1];
  }
  return args;
}

function isDone(file) {
  if (!fs.existsSync(file)) return false;
  const text = fs.readFileSync(file, "utf8").trimEnd();
  const last = text.slice(text.lastIndexOf("\n") + 1);
  try { return JSON.parse(last).done === true; } catch { return false; }
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  for (const need of ["root", "pairs", "seeds", "out"]) {
    if (!args[need]) {
      console.error("usage: node src/run_matrix.mjs --root <unpacked> --pairs A:B,C:D --seeds FIRST-LAST --out <dir> "
        + "[--rounds 10] [--jobs N] [--chunk 10] [--max-round-frames 3000]\nbots: " + BOTS.join(", "));
      process.exit(2);
    }
  }
  const rounds = String(args.rounds ?? 10);
  const maxRoundFrames = String(args["max-round-frames"] ?? 3000);
  const chunk = Number(args.chunk ?? 10);
  const jobs = Number(args.jobs ?? Math.max(1, os.cpus().length - 1));
  const seeds = parseSeeds(args.seeds);
  fs.mkdirSync(args.out, { recursive: true });

  const queue = [];
  for (const pair of args.pairs.split(",")) {
    const [a, b] = pair.split(":");
    for (const name of [a, b]) {
      if (!BOTS.includes(name) && !/^x-[a-z0-9-]+$/.test(name)) throw new Error(`unknown bot "${name}" in ${pair}`);
    }
    const orders = a === b ? [[a, b]] : [[a, b], [b, a]];
    for (let i = 0; i < seeds.length; i += chunk) {
      const part = seeds.slice(i, i + chunk);
      const range = `${part[0]}-${part.at(-1)}`;
      if (part.at(-1) - part[0] !== part.length - 1) throw new Error("--seeds must be one contiguous range");
      for (const [left, right] of orders) {
        const safe = (name) => name.replace(/[^a-z0-9_.-]/gi, "-");
        const file = path.join(args.out, `${safe(left)}__${safe(right)}__${range}.jsonl`);
        if (!isDone(file)) queue.push({ left, right, range, file });
      }
    }
  }
  const total = queue.length;
  console.error(`${total} chunks to run, ${jobs} at a time`);
  const started = Date.now();
  let finished = 0, failed = 0;

  await new Promise((resolve) => {
    let running = 0;
    const next = () => {
      if (queue.length === 0 && running === 0) return resolve();
      while (running < jobs && queue.length) {
        const job = queue.shift();
        running += 1;
        const child = spawn(process.execPath, [
          path.join(here, "arena.mjs"), "--root", args.root, "--left", job.left, "--right", job.right,
          "--seeds", job.range, "--rounds", rounds, "--max-round-frames", maxRoundFrames, "--out", job.file + ".part",
          ...(args["ext-dir"] ? ["--ext-dir", args["ext-dir"]] : []),
          ...(args["v6-dir"] ? ["--v6-dir", args["v6-dir"]] : []),
          ...(args["wheel-dir"] ? ["--wheel-dir", args["wheel-dir"]] : []),
          ...(args.trace ? ["--trace", args.trace] : []),
          ...(args.record ? ["--record", job.file.replace(/\.jsonl$/, ".rec.jsonl.part")] : []),
        ], { stdio: ["ignore", "ignore", "pipe"] });
        let stderr = "";
        child.stderr.on("data", (data) => { stderr += data; });
        child.on("close", (code) => {
          running -= 1; finished += 1;
          if (code === 0 && isDone(job.file + ".part")) {
            fs.renameSync(job.file + ".part", job.file);
            const rec = job.file.replace(/\.jsonl$/, ".rec.jsonl");
            if (fs.existsSync(rec + ".part")) fs.renameSync(rec + ".part", rec);
          }
          else { failed += 1; fs.writeFileSync(job.file + ".err", `exit ${code}\n${stderr}`); }
          const minutes = ((Date.now() - started) / 60000).toFixed(1);
          console.error(`[${finished}/${total}, ${minutes} min] ${stderr.trim().split("\n").at(-1)}`);
          next();
        });
      }
    };
    next();
  });

  const summary = summarize(args.out);
  fs.writeFileSync(path.join(args.out, "summary.json"), JSON.stringify(summary, null, 1) + "\n");
  fs.writeFileSync(path.join(args.out, "summary.md"), markdown(summary));
  process.stdout.write(markdown(summary));
  if (failed) { console.error(`${failed} chunks failed; see the .err files`); process.exit(1); }
}

main().catch((error) => { console.error(error); process.exit(1); });
