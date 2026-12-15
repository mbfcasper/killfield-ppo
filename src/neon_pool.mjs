// Binary stdin/stdout worker for tcpurival.py. Only stderr is for diagnostics.
import { performance } from "node:perf_hooks";
import { createArena } from "./arena.mjs";

// Optional third argument: which Neon policy this worker hosts (neon3 by default, or neon3_agg).
const [root, capacityArg, kindArg] = process.argv.slice(2);
const kind = kindArg || "neon3";
const capacity = Number(capacityArg);
const ROW = 128, BULLETS = 10;
const IDLE = 0, START = 1, OBSERVE = 2;

function write(bytes) {
  return new Promise((resolve, reject) => {
    process.stdout.write(bytes, (error) => error ? reject(error) : resolve());
  });
}

async function main() {
  if (!root || !Number.isSafeInteger(capacity) || capacity < 1) throw Error("expected root and capacity");
  console.log = console.error;
  const arena = await createArena(root);
  if (kind !== "neon3" && kind !== "neon3_agg") throw Error("unsupported Neon kind " + kind);
  const make = await arena.factory(kind);
  const { action18ToMask, maskToAction18 } = await import("killfield/src/v4bot.js");
  const bots = new Array(capacity);
  const seats = new Uint8Array(capacity);
  const synced = new Uint8Array(capacity);
  const frame = Buffer.alloc(capacity * ROW);
  const reply = Buffer.alloc(20 + 3 * capacity);

  function decide() {
    const started = performance.now();
    let calls = 0, actMs = 0;
    for (let i = 0; i < capacity; i++) {
      const p = i * ROW, out = 20 + i * 3, flag = frame[p];
      reply[out] = 0;
      reply[out + 1] = 8; // neutral action
      reply[out + 2] = 0;
      if (flag === IDLE) continue;
      let live = true;
      if (flag === START) {
        const seed = frame.readUInt32LE(p + 4), seat = frame[p + 1];
        if (seat > 1) throw Error("invalid seat");
        bots[i] ??= make(seed, seat);
        bots[i].start(seed, seat);
        seats[i] = seat;
        synced[i] = 1;
      } else if (flag === OBSERVE) {
        if (!synced[i]) throw Error("unstarted or desynced slot");
        const tanks = [0, 1].map((seat) => {
          const t = p + 8 + 16 * seat;
          return { x: frame.readFloatLE(t), y: frame.readFloatLE(t + 4),
            rotation: frame.readFloatLE(t + 8), alive: frame.readFloatLE(t + 12) !== 0 };
        });
        const count = frame.readFloatLE(p + 40);
        if (!Number.isInteger(count) || count < 0 || count > BULLETS) throw Error("invalid bullet count");
        const bullets = Array.from({ length: count }, (_, j) => ({
          x: frame.readFloatLE(p + 48 + j * 8), y: frame.readFloatLE(p + 52 + j * 8),
        }));
        if (bots[i].stepObserved(frame[p + 2], tanks, bullets) < 0) {
          synced[i] = 0;
          reply[out + 2] = 1;
          continue;
        }
        live = tanks[seats[i]].alive && frame.readFloatLE(p + 44) === 0;
      } else {
        throw Error("invalid slot command");
      }
      if (live) {
        const before = performance.now();
        const mask = bots[i].act();
        actMs += performance.now() - before;
        calls++;
        const action = maskToAction18(mask);
        reply[out] = action18ToMask(action); // what TensorSim actually applies
        reply[out + 1] = action;
      }
    }
    reply.writeUInt32LE(calls, 0);
    reply.writeDoubleLE(actMs / 1000, 4);
    reply.writeDoubleLE((performance.now() - started) / 1000, 12);
  }

  let used = 0;
  try {
    await write(Buffer.from("NEONv1\r\n"));
    for await (const chunk of process.stdin) {
      let pos = 0;
      while (pos < chunk.length) {
        const n = chunk.copy(frame, used, pos, pos + Math.min(chunk.length - pos, frame.length - used));
        used += n;
        pos += n;
        if (used === frame.length) {
          decide();
          await write(reply);
          used = 0;
        }
      }
    }
    if (used) throw Error("partial frame at EOF");
  } finally {
    for (const bot of bots) bot?.close();
  }
}

main().then(() => process.exit(0), (error) => { console.error(error); process.exit(1); });
