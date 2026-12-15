// The maze and tank poses of the current round, read from the engine's render buffer, in the record format that
// src/tsim.py's MazeBank.from_records and tasks/002-gpu-ppo-*/parity.py read. Shared by dump_engine.mjs (engine
// dumps for the tensor port) and arena.mjs --record (games between bots, replayed in the tensor simulation).

export const HEADER = 138; // render buffer: 18 header slots + 120 paint slots (viewer.js, c9.js)
const MOVIE_WIDTH = 692, MOVIE_HEIGHT = 480, HEIGHT_TO_BOTTOM = 80;

/** The maze of the current round, from the render buffer's wall strokes. */
export function readMaze(buf) {
  const w = buf[0] | 0, h = buf[1] | 0, nWalls = buf[5] | 0;
  // setup_battle: scale = min((480 - 80) / (h + 0.125), 692 / (w + 0.125)); grid lines are floored.
  const scale = Math.min((MOVIE_HEIGHT - HEIGHT_TO_BOTTOM) / (h + 0.125), MOVIE_WIDTH / (w + 0.125));
  const xLine = new Map(), yLine = new Map();
  for (let k = 0; k <= w; k++) xLine.set(Math.floor(k * scale), k);
  for (let k = 0; k <= h; k++) yLine.set(Math.floor(k * scale), k);
  const hw = new Uint8Array((h + 1) * w); // [line j][column x]: stroke from x to x+1 on grid line j
  const vw = new Uint8Array((w + 1) * h); // [line i][row y]: stroke from y to y+1 on grid line i
  for (let k = 0; k < nWalls; k++) {
    const p = HEADER + 4 * k;
    const x1 = buf[p], y1 = buf[p + 1], x2 = buf[p + 2], y2 = buf[p + 3];
    if (y1 === y2) {
      const j = yLine.get(y1), x = xLine.get(Math.min(x1, x2));
      if (j === undefined || x === undefined || x >= w) throw new Error(`unmapped horizontal stroke ${[x1, y1, x2, y2]}`);
      hw[j * w + x] = 1;
    } else {
      const i = xLine.get(x1), y = yLine.get(Math.min(y1, y2));
      if (i === undefined || y === undefined || y >= h || x1 !== x2) throw new Error(`unmapped vertical stroke ${[x1, y1, x2, y2]}`);
      vw[i * h + y] = 1;
    }
  }
  return { w, h, scale, halfT: buf[3], hw: Array.from(hw).join(""), vw: Array.from(vw).join("") };
}

/** Both tanks as [x, y, rotation, alive]. */
export function readTanks(buf) {
  const base = HEADER + (buf[5] | 0) * 4;
  return [0, 1].map((i) => {
    const o = base + i * 6;
    return [buf[o], buf[o + 1], buf[o + 2], buf[o + 3] > 0.5 ? 1 : 0];
  });
}

/** Every bullet in flight as [x, y], in creation order. */
export function readBullets(buf) {
  const base = HEADER + (buf[5] | 0) * 4 + (buf[6] | 0) * 6;
  return Array.from({ length: buf[7] | 0 }, (_, i) => [buf[base + 2 * i], buf[base + 2 * i + 1]]);
}
