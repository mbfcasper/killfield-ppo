// stdin/stdout are length-prefixed binary messages. See twheel.py for the host.
import { serialize, deserialize } from "node:v8";
import { loadWheelPage } from "./arena.mjs";
import { HEADER } from "./engine_maze.mjs";

const [directory, width] = process.argv.slice(2);
const page = await loadWheelPage(directory);
const slots = new Array(Number(width));
const frameHeaderBytes = 5; // opcode and u32 row count
const frameRowBytes = 8 + 31*4; // slot, seat, flags, then float32 public state
const replyHeaderBytes = 20; // u32 count and two float64 timers in seconds
const bytes = process.stdin[Symbol.asyncIterator]();
let chunk = Buffer.alloc(0);
async function read(size, eof = false) {
  const result = Buffer.allocUnsafe(size);
  let offset = 0;
  while (offset < size) {
    if (!chunk.length) {
      const next = await bytes.next();
      if (next.done) {
        if (eof && !offset) return null;
        throw Error("truncated wheel packet");
      }
      chunk = next.value;
    }
    const count = chunk.copy(result, offset, 0, size-offset);
    chunk = chunk.subarray(count);
    offset += count;
  }
  return result;
}

function start(seat, render) {
  return { render, bot: page.make(() => render, HEADER, seat) };
}

// Only sent when a slot begins a round. Wall bits use the sim's padded strides.
// Each occupied edge supplies one stroke. The two v0.8 maps rasterize their
// union, including where the engine would draw a border stroke twice.
function geometry(data) {
  const [w, h, scale, half, xLines, yLines] = data;
  const x = data.slice(6, 6+xLines), y = data.slice(6+xLines, 6+xLines+yLines);
  const hbase = 6+xLines+yLines, vbase = hbase + yLines*(xLines-1);
  const walls = [];
  for (let j = 0; j <= h; j++)
    for (let i = 0; i < w; i++)
      if (data[hbase+j*(xLines-1)+i]) walls.push(x[i], y[j], x[i+1], y[j]);
  for (let i = 0; i <= w; i++)
    for (let j = 0; j < h; j++)
      if (data[vbase+i*(yLines-1)+j]) walls.push(x[i], y[j], x[i], y[j+1]);
  const render = new Float32Array(HEADER + walls.length + 12 + 20);
  render.set([w, h, scale, half, 0, walls.length/4, 2, 0, 0, 1]);
  render.set(walls, HEADER);
  const display = 0.0055 * Math.min(692/(w+.125), 400/(h+.125));
  for (let seat = 0; seat < 2; seat++) {
    const t = HEADER+walls.length+seat*6;
    render[t+4] = seat;
    render[t+5] = display;
  }
  return render;
}

function decide(packet) {
  const n = packet.readUInt32LE(1), reply = Buffer.alloc(replyHeaderBytes + n*8);
  const startTime = performance.now();
  let decisionMs = 0, geomOffset = frameHeaderBytes + frameRowBytes*n;
  for (let i = 0; i < n; i++) {
    let offset = frameHeaderBytes + frameRowBytes*i;
    const id = packet.readUInt32LE(offset), seat = packet[offset+4];
    const fresh = packet[offset+5], shot = packet[offset+6];
    if (id >= slots.length || seat > 1) throw Error("invalid wheel slot or seat");
    offset += 8;
    if (fresh) {
      const size = packet.readUInt32LE(geomOffset);
      geomOffset += 4;
      const geometryData = Array.from({length: size}, (_, j) => packet.readFloatLE(geomOffset+j*4));
      slots[id] = start(seat, geometry(geometryData));
      geomOffset += size*4;
    }
    const { bot, render } = slots[id];
    const base = HEADER + render[5]*4;
    if (!fresh && shot) page.fired(bot, render[base+6*seat+2]);
    for (let t = 0; t < 2; t++) {
      for (let j = 0; j < 4; j++) render[base+6*t+j] = packet.readFloatLE(offset+(4*t+j)*4);
    }
    render[7] = packet.readFloatLE(offset+32);
    if (!Number.isInteger(render[7]) || render[7] < 0 || render[7] > 10) throw Error("invalid bullet count");
    render[14] = packet.readFloatLE(offset+36);
    render[8] = packet.readFloatLE(offset+40);
    for (let j = 0; j < 2*render[7]; j++) render[base+12+j] = packet.readFloatLE(offset+44+4*j);
    const before = performance.now();
    const command = bot.act();
    decisionMs += performance.now()-before;
    const controls = page.controls(bot, command, render[base+6*seat+2]);
    const pos = replyHeaderBytes + 8*i;
    reply[pos] = Number(controls.fire && !render[14]);
    reply[pos+1] = controls.action;
    reply.writeFloatLE(controls.rotation, pos+4);
  }
  if (geomOffset !== packet.length) throw Error("invalid wheel frame length");
  reply.writeUInt32LE(n);
  reply.writeDoubleLE(decisionMs/1000, 4);
  reply.writeDoubleLE((performance.now()-startTime)/1000, 12);
  return reply;
}

// Geometry is derived entirely from the render buffer. Rebuild both maps on
// restore, and reattach their current destination tables.
function snapshot() {
  return serialize(slots.map(slot => {
    if (!slot) return null;
    const { buffer, arena, map, ...state } = slot.bot;
    return { render: slot.render, state, routes: [map, arena].map(m => ({ goal: m.goal, next: m.next })) };
  }));
}

process.stdout.write("WHEEL1\r\n");
for (;;) {
  const header = await read(4, true);
  if (!header) break;
  const packet = await read(header.readUInt32LE());
  let reply;
  switch (packet[0]) {
    case 1: reply = decide(packet); break;
    case 2: reply = snapshot(); break;
    case 3: {
      const saved = deserialize(packet.subarray(1));
      if (saved.length !== slots.length) throw Error("wheel worker capacity changed");
      saved.forEach((entry, i) => {
        if (!entry) return;
        slots[i] = start(entry.state.seat, entry.render);
        slots[i].bot.reset(entry.render);
        Object.assign(slots[i].bot, entry.state);
        Object.assign(slots[i].bot.map, entry.routes[0]);
        Object.assign(slots[i].bot.arena, entry.routes[1]);
      });
      reply = Buffer.alloc(0);
      break;
    }
    default: throw Error("unknown wheel packet");
  }
  const length = Buffer.alloc(4);
  length.writeUInt32LE(reply.length);
  process.stdout.write(length);
  await new Promise((resolve, reject) => process.stdout.write(reply, err => err ? reject(err) : resolve()));
}
