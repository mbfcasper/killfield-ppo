// One Wasm instance per seat. The arena imports this file from each external bot directory.
// Four ways to run: Node (the arena screen and the tests, assets beside this file); a packaged page (the assets are
// <script> elements, see build_kfbot_page.mjs) where each seat's bot runs in its own Web Worker, so two bots, or a
// bot and the page, use different CPU cores; that Worker (this same module, fed the assets by message); and any
// other browser page (assets fetched beside this file, bots on the calling thread).
const local = import.meta.url.startsWith("file:") && typeof process === "object" && process.versions?.node;
const inWorker = !local && typeof WorkerGlobalScope === "function" && self instanceof WorkerGlobalScope;
// The packager rewrites this one id prefix per bot (r21, r22, ...).
const assetId = name => "r21-" + name;
const pageKey = assetId("").slice(0, -1);
const inPage = !local && !inWorker && typeof document === "object" && !!document.getElementById(assetId("kfbot.wasm"));

function decodeBase64(text) {
  if (typeof Uint8Array.fromBase64 === "function") return Uint8Array.fromBase64(text);
  const bytes = atob(text);
  const result = new Uint8Array(bytes.length);
  for (let i=0; i<result.length; i++) result[i] = bytes.charCodeAt(i);
  return result;
}
// The base64 payload of a packaged asset element (the text after "data:...;base64,").
function elementPayload(name) {
  const url = document.getElementById(assetId(name)).textContent.trim();
  return url.slice(url.indexOf(",") + 1);
}
async function asset(name) {
  if (local) {
    const { readFile } = await import("node:fs/promises");
    return readFile(new URL(name, import.meta.url));
  }
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error("actor asset unavailable: " + name);
  return new Uint8Array(await response.arrayBuffer());
}

// In the page the network is decoded only when a bot runs on the page's own thread (no Workers); a Worker gets
// both assets in its init message.
let module = null, weights = null;
if (inPage) module = await WebAssembly.compile(decodeBase64(elementPayload("kfbot.wasm")));
else if (!inWorker) [module, weights] = await Promise.all([
  asset("kfbot.wasm").then(bytes => WebAssembly.compile(bytes)), asset("kfnet.bin"),
]);
let report = null;
let comparePolicy = true;
// Used by the offline arena screen to count every decision exactly.
export function onDecision(callback, options = {}) {
  report = callback;
  comparePolicy = options.comparePolicy ?? true;
}

function readContext(buf, seat, cache) {
  const round = buf[9], count = buf[5], base = 138 + 4 * count;
  if (cache.round !== round) {
    cache.round = round;
    cache.walls = Array.from({length: count}, (_, i) => Array.from(buf.subarray(138 + 4*i, 142 + 4*i)));
  }
  const tanks = [0, 1].map(s => {
    const p = base + 6*s;
    return {x: buf[p], y: buf[p+1], rotation: buf[p+2], alive: buf[p+3] > .5};
  });
  const bullets = Array.from({length: buf[7]}, (_, i) => ({
    x: buf[base+12+2*i], y: buf[base+13+2*i],
  }));
  return {round, frame: buf[8], mazeW: buf[0], mazeH: buf[1], walls: cache.walls,
          tanks, bullets, seat, frozen: buf[14] > .5};
}

const env = local ? process.env : {};

// The two-Worker forward (kfbot_net.h). A helper Worker that loaded the same network computes the upper rows of
// each large matrix while the bot's own Worker computes the lower rows; they talk through a MessageChannel, so no
// shared memory (and no cross-origin isolation) is needed. The bot waits for the rows inside its WebAssembly call
// through JSPI (WebAssembly.Suspending / promising; Chromium 137+). Without JSPI, or with a kfbot.wasm that does not
// import rows_wait, every bot stays on one core.
const jspi = typeof WebAssembly.Suspending === "function" && typeof WebAssembly.promising === "function";
const splits = m => !!m && WebAssembly.Module.imports(m).some(i => i.module === "kfbot" && i.name === "rows_wait");
const noRows = {rows_post() { throw new Error("rows_post without a row helper"); },
                rows_wait() { throw new Error("rows_wait without a row helper"); }};

// The bot's end of the channel, made once per channel and bound to each new instance (one per game).
function rowsClient(port) {
  let wasm = null, waiting = null, sequence = 0;
  const replies = [];
  const next = () => replies.length ? Promise.resolve(replies.shift()) : new Promise((resolve, reject) => {
    const timer = setTimeout(() => { waiting = null; reject(new Error("the row helper did not answer in 5 s")); }, 5000);
    waiting = data => { clearTimeout(timer); resolve(data); };
  });
  const client = {
    ready: false,
    bind(exports) { wasm = exports; },
    imports: {
      rows_post(layer, inputs, x0, x1, x2, n, from, to, relu) {
        const memory = wasm.memory.buffer;
        const xs = [x0, x1, x2].slice(0, inputs).map(p => new Float32Array(memory, p, n).slice());
        port.postMessage({id: ++sequence, layer, inputs, from, to, relu, xs}, xs.map(x => x.buffer));
      },
      rows_wait: new WebAssembly.Suspending(async (y0, y1, y2, from, to) => {
        for (;;) {
          const m = await next();
          if (m.id !== sequence) continue;  // the late answer of a call that was given up
          if (m.error) throw new Error("row helper: " + m.error);
          const memory = wasm.memory.buffer;
          m.ys.forEach((y, k) => new Float32Array(memory, [y0, y1, y2][k] + 4*from, to - from).set(y));
          return;
        }
      }),
    },
  };
  port.onmessage = ({data}) => {
    if (data.ready) { client.ready = true; return; }
    if (waiting) { const resolve = waiting; waiting = null; resolve(data); } else replies.push(data);
  };
  return client;
}

// The helper's end: its own instance of the network, answering row requests in order.
function serveRows(port) {
  const wasm = new WebAssembly.Instance(module, {kfbot:{now:() => performance.now(), ...noRows}}).exports;
  wasm._initialize();
  const ptr = wasm.kf_alloc(weights.byteLength);
  if (!ptr) throw new Error("row helper weight allocation failed");
  try {
    new Uint8Array(wasm.memory.buffer, ptr, weights.byteLength).set(weights);
    if (!wasm.kf_init(ptr, weights.byteLength, 0, 1)) throw new Error("invalid weights for the row helper");
  } finally { wasm.kf_free(ptr); }
  weights = null;
  const inputs = wasm.kf_rows_in(), outputs = wasm.kf_rows_out();
  const inMax = wasm.kf_rows_dims(0), outMax = wasm.kf_rows_dims(1);
  port.onmessage = ({data: m}) => {
    try {
      const memory = wasm.memory.buffer;
      m.xs.forEach((x, k) => new Float32Array(memory, inputs + 4*k*inMax, x.length).set(x));
      if (!wasm.kf_rows(m.layer, m.inputs, m.from, m.to, m.relu)) throw new Error("row request rejected");
      const ys = m.xs.map((_, k) =>
        new Float32Array(wasm.memory.buffer, outputs + 4*(k*outMax + m.from), m.to - m.from).slice());
      port.postMessage({id: m.id, ys}, ys.map(y => y.buffer));
    } catch (e) { port.postMessage({id: m.id, error: String(e?.message ?? e)}); }
  };
  port.postMessage({ready: true});
}

const matrixKeys = ["TOTAL_MS","KL","GAIN","COMMIT","REUSE","ARGMAX","ITERATIONS","NODE_CAP",
  "DANGER_WEIGHT","DODGE_WEIGHT","SHOT_WEIGHT","RADIUS","SHOT_RANGE","DKO_COST","STALL_COST",
  "STALL_START","STALL_RAMP","SETTLE_RISK","FORECAST_TICKS","DODGE_TICKS","SHOT_TICKS"];

function configureMatrix(wasm, options) {
  const ptr=wasm.kf_alloc(8*matrixKeys.length);
  if (!ptr) throw new Error("matrix configuration allocation failed");
  try {
    const values=new Float64Array(wasm.memory.buffer,ptr,matrixKeys.length);
    values.set(new Float64Array(wasm.memory.buffer,wasm.kf_matrix_defaults(),values.length));
    for (const [i,key] of matrixKeys.entries()) {
      const value=options[key] ?? env["KFBOT_SEARCH_"+key];
      if (value!==undefined) values[i]=Number(value);
    }
    if (!wasm.kf_matrix_config(ptr)) throw new Error("invalid matrix search configuration");
  } finally { wasm.kf_free(ptr); }
}

function matrixReport(wasm) {
  const v=new Float64Array(wasm.memory.buffer,wasm.kf_matrix_log(),55);
  const [nodes,stage,a,b,c,hits,extensions,baseline,n,m]=v;
  const slice=(at,len)=>Array.from(v.subarray(at,at+len));
  return {nodes,stage,stageMs:[a,b,c],hits,extensions,baseline,
    actions:[slice(10,n),slice(15,m)],mix:[slice(20,n),slice(25,m)],
    values:Array.from({length:n},(_,i)=>slice(30+5*i,m))};
}
export function samplingTemperature(t = Number(env.KFBOT_TEMPERATURE ?? 1),
                                    argmax = (env.KFBOT_ARGMAX ?? env.R21_ARGMAX) === "1") {
  if (!Number.isFinite(t) || t < 0) throw new Error("expected a finite nonnegative bot temperature");
  return argmax ? 0 : t;
}

export function createBot({seat, rngSeed, temperature, argmax, heads = env.KFBOT_HEADS === "1",
  matrix = env.KFBOT_SEARCH === "1", matrixOptions = {},
  settle = env.KFBOT_SETTLE === "1", safety = env.KFBOT_SAFETY === "1", shadow = env.KFBOT_SHADOW === "1",
  settleMs = Number(env.KFBOT_SETTLE_MS ?? 6), safetyHorizon = Number(env.KFBOT_SAFETY_HORIZON ?? 12),
  rows = null, splitLocal = .5, splitMode = "on"}) {
  if (seat !== 0 && seat !== 1) throw new Error("invalid actor seat");
  // rows: a rowsClient whose helper holds the same network (page Workers only).
  const client = rows && jspi && splits(module) ? rows : null;
  const wasm = new WebAssembly.Instance(module, {kfbot:{now:() => performance.now(), ...(client?.imports ?? noRows)}})
    .exports;
  client?.bind(wasm);
  wasm._initialize();
  const ptr = wasm.kf_alloc(weights.byteLength);
  if (!ptr) throw new Error("actor weight allocation failed");
  try {
    new Uint8Array(wasm.memory.buffer, ptr, weights.byteLength).set(weights);
    if (!wasm.kf_init(ptr, weights.byteLength, seat, rngSeed >>> 0)) throw new Error("invalid actor weights");
  } finally { wasm.kf_free(ptr); }
  if (!wasm.kf_configure(samplingTemperature(temperature, argmax), +heads,+matrix))
    throw new Error("matrix search and evaluation heads require weights with public heads");
  if (matrix) configureMatrix(wasm,matrixOptions);
  if (!Number.isInteger(safetyHorizon) || safetyHorizon<1 || safetyHorizon>12 ||
      !wasm.kf_search_config(+settle,+safety,+shadow,safetyHorizon,settleMs))
    throw new Error("expected a safety horizon of 1–12 frames and a finite nonnegative settlement budget");
  let split = !!client && wasm.kf_split(0, splitLocal) === 1;
  const decideSplit = split ? WebAssembly.promising(wasm.kf_decide) : null;
  // splitMode: "on" splits every decision; "ab" alternates decision by decision (the buttons are the same either way);
  // "auto" times both modes in blocks of 16 decisions (the first 128 of a game, then 64 of every 2,048), leaving out
  // the first 4 after each switch because a CPU's clock follows its recent load, and otherwise uses the faster mode.
  let decisions = 0, lastMode = "idle", previousMode = "idle", sinceSwitch = 0;
  const tally = {split: {n: 0, ms: 0}, one: {n: 0, ms: 0}};
  const mean = t => t.n ? t.ms / t.n : Infinity;
  function splitThis() {
    if (!(split && client.ready) || splitMode === "off") return false;
    if (splitMode === "on") return true;
    if (splitMode === "ab") return decisions % 2 === 0;
    if (decisions < 128 || decisions % 2048 < 64) return Math.floor(decisions / 16) % 2 === 0;
    return mean(tally.split) < mean(tally.one);
  }
  const search = new Float64Array(wasm.memory.buffer, wasm.kf_decision(), 6);
  const evalView = heads ? new Float32Array(wasm.memory.buffer, wasm.kf_evaluation(), 5) : null;
  const actorView = heads ? new Float32Array(wasm.memory.buffer, wasm.kf_actor_logits(), 18) : null;
  let lastFrame, lastRound, executed = 8, desync = 0;
  let setupMs = 0;
  const frame = new Float64Array(wasm.memory.buffer, wasm.kf_input(), 28);

  function publicFrame(ctx) {
    if (ctx.tanks.length !== 2 || ctx.bullets.length > 10) throw new Error("unsupported public frame");
    ctx.tanks.forEach((t, s) => frame.set([t.x, t.y, t.rotation, +t.alive], 4*s));
    ctx.bullets.forEach((b, i) => frame.set([b.x, b.y], 8+2*i));
  }
  function newRound(ctx) {
    const start = performance.now(), {mazeW: w, mazeH: h} = ctx;
    const scale = Math.min(400/(h+.125), 692/(w+.125));
    const xs = Array.from({length:w+1}, (_, i) => Math.floor(i*scale));
    const ys = Array.from({length:h+1}, (_, i) => Math.floor(i*scale));
    const hw = new Uint8Array(wasm.memory.buffer, wasm.kf_hw(), 132);
    const vw = new Uint8Array(wasm.memory.buffer, wasm.kf_vw(), 130);
    hw.fill(0); vw.fill(0);
    for (const [x1,y1,x2,y2] of ctx.walls) {
      const x = xs.indexOf(Math.min(x1,x2)), y = ys.indexOf(Math.min(y1,y2));
      if (x < 0 || y < 0) throw new Error("wall outside public grid");
      if (y1 === y2 && Math.max(x1,x2) === xs[x+1]) hw[12*y+x] = 1;
      else if (x1 === x2 && Math.max(y1,y2) === ys[y+1]) vw[10*x+y] = 1;
      else throw new Error("unexpected wall stroke");
    }
    publicFrame(ctx);
    if (!wasm.kf_new_round(w,h)) throw new Error("invalid round geometry");
    lastFrame = ctx.frame; lastRound = ctx.round; executed = 8;
    setupMs = performance.now()-start;
  }
  function observe(ctx) {
    if (lastRound !== ctx.round) newRound(ctx);
    if (ctx.frame === lastFrame) return;
    if (ctx.frame !== lastFrame+1) throw new Error("actor missed a public frame");
    publicFrame(ctx);
    const result = wasm.kf_observe(executed, ctx.bullets.length);
    if (result < 0) throw new Error("invalid actor observation");
    desync += result;
    lastFrame = ctx.frame;
  }
  function act(ctx) {
    const start = performance.now(), before = desync;
    const priorSetup = lastRound === ctx.round ? setupMs : 0;
    observe(ctx);
    const active = !ctx.frozen && ctx.tanks[seat].alive;
    if (matrix && active) wasm.kf_matrix_start(start-priorSetup);
    // With a ready helper the decision runs as a promising call and act returns a promise of the button.
    const splitting = active && splitThis();
    if (active) decisions++;
    lastMode = !active ? "idle" : splitting ? "split" : "one";
    if (active) {
      sinceSwitch = lastMode === previousMode ? sinceSwitch + 1 : 0;
      previousMode = lastMode;
    }
    if (splitting) {
      wasm.kf_split(1, splitLocal);
      return decideSplit(0).then(button => { wasm.kf_split(0, splitLocal); return finish(button); }, error => {
        wasm.kf_split(0, splitLocal);
        split = false;
        lastMode = "one";
        console.warn("Killfield bot: the two-Worker forward failed, one core from now on:", String(error?.message ?? error));
        return finish(wasm.kf_decide(0));
      });
    }
    return finish(active ? wasm.kf_decide(0) : 8);

    function finish(button) {
      executed = button;
      if (active && (splitMode !== "auto" || sinceSwitch >= 4)) {
        const t = tally[lastMode];
        t.n++;
        t.ms += performance.now() - start;
      }
      if ((report || shadow) && active) {
        const ms=performance.now()-start+priorSetup;
        const plain=comparePolicy || shadow ? wasm.kf_plain_button() : search[3];
        const [mode, length, veto, , proposed, searchMs]=search;
        const row={seat, frame:ctx.frame, round:ctx.round, ms, desync:desync-before, mode, length, veto,
          plain, proposed, executed, searchMs, shadow, logits:actorView, evaluation:evalView};
        if (matrix && mode===3 && (env.KFBOT_SEARCH_LOG || !local)) row.matrix=matrixReport(wasm);
        if (matrix && mode===3) {
          const stats=new Float64Array(wasm.memory.buffer,wasm.kf_matrix_log(),56);
          row.nodes=stats[0]; row.stage=stats[1]; row.publicMs=stats[55];
          row.stageMs=Array.from(stats.subarray(2,5));
        }
        if (report) report(row,ctx);
        else if (shadow && mode) console.debug("Killfield shadow",row);
      }
      setupMs = 0;
      return executed;
    }
  }
  return {act, newRound, observe, get desyncs() { return desync; }, get lastMode() { return lastMode; },
    applied(action) { executed = action; }};
}

// The page's bot settings, read once per game.
function pageSettings() {
  const query = new URLSearchParams(location.search);
  const argmax = query.get("r21-choice") === "argmax";
  // Sampling temperature over the 18 buttons: ?kf-temp=T, else the packager's --bot-temperature for this bot, else its
  // --temperature, else 1 (0 = argmax).
  const temperature = query.has("kf-temp") ? Number(query.get("kf-temp")) :
    (globalThis.KF_PAGE_TEMPERATURES?.[pageKey] ?? globalThis.KF_PAGE_TEMPERATURE ?? 1);
  // Settlement + safety layers: on when the packager baked --search in, unless ?kf-search=0 (or forced by =1).
  const search = (query.get("kf-search") ?? (globalThis.KF_PAGE_SEARCH ? "1" : "0")) === "1";
  const matrix = query.has("kf-matrix") ? query.get("kf-matrix")==="1" : search && !!globalThis.KF_PAGE_MATRIX;
  // Two cores per bot (the row helper): the packager's --split mode, else off; ?kf-split=0 (off), 1 (on), ab or auto
  // overrides it (see createBot). ?kf-split-local=F keeps the share F of each matrix's rows in the bot's own Worker.
  const baked = globalThis.KF_PAGE_SPLIT === true ? "on" : globalThis.KF_PAGE_SPLIT || "off";
  const asked = query.get("kf-split");
  const splitMode = {"0": "off", "1": "on"}[asked] ?? (["off", "on", "ab", "auto"].includes(asked) ? asked : baked);
  const split = splitMode !== "off";
  const splitLocal = query.has("kf-split-local") ? Number(query.get("kf-split-local")) : .5;
  return {temperature, argmax, settle: search, safety: search, matrix, split, splitMode, splitLocal,
    matrixOptions: globalThis.KF_PAGE_MATRIX_OPTIONS ?? {}};
}

// Counters the page and its tests read: per bot (decisions made in Workers, their time, decisions the viewer
// needed before the answer came, frames whose public state changed after it was sent), and the viewer's waits.
function stats() {
  const all = globalThis.KF_PAGE_STATS ??= {bots: {}, rounds: [], waits: 0, waitFrames: 0, waitMs: 0, steps: 0};
  return all.bots[pageKey] ??= {workers: 0, helpers: 0, decisions: 0, splitDecisions: 0, ms: 0, maxMs: 0, misses: 0,
                                mismatches: 0, errors: 0, desyncs: 0, modes: {}};
}

// The Worker side: the same createBot, driven by messages in order (init, then per game reset, act, applied, close).
// A bot Worker may also get rows (its end of the helper channel); a helper Worker gets init, then serve.
if (inWorker) {
  let bot = null, seat = 0, cache = {}, link = null;
  const handlers = {
    hello() { self.postMessage({t: "hello"}); },
    async init(m) {
      module = await WebAssembly.compile(decodeBase64(m.wasm));
      weights = decodeBase64(m.net);
    },
    rows(m) { link = rowsClient(m.port); },
    serve(m) { serveRows(m.port); },
    reset(m) {
      seat = m.seat;
      cache = {};
      bot = null;
      bot = createBot({...m.config, seat, rngSeed: m.rngSeed, rows: m.config.split ? link : null});
    },
    async act(m) {
      const start = performance.now();
      let action = 8, error;
      try { action = await bot.act(readContext(m.buf, seat, cache)); }
      catch (e) { error = String(e?.stack ?? e); }
      self.postMessage({t: "action", gen: m.gen, id: m.id, action, ms: performance.now() - start, error,
                        mode: bot?.lastMode ?? "idle"});
    },
    applied(m) {
      bot.observe(readContext(m.buf, seat, cache));
      bot.applied(m.action);
    },
    close(m) { self.postMessage({t: "closed", gen: m.gen, seat, desyncs: bot?.desyncs ?? 0}); },
  };
  let chain = Promise.resolve();
  self.onmessage = ({data}) => {
    chain = chain.then(() => handlers[data.t](data)).catch(e =>
      self.postMessage({t: "error", gen: data.gen, message: String(e?.stack ?? e)}));
  };
}

// Page side: one Worker per seat for this bot, created on first use and kept while a game uses it. The Worker runs
// this module from its own data: URL (Chromium 156 refuses blob: module Workers in a file:// page but takes data:),
// or else from a blob: copy; the first that answers a probe is used.
async function workerSource() {
  if (!inPage || !import.meta.url.startsWith("data:") ||
      new URLSearchParams(location.search).get("kf-workers") === "0") return null;
  const blob = () => URL.createObjectURL(new Blob(
    [decodeBase64(import.meta.url.slice(import.meta.url.indexOf(",") + 1))], {type: "text/javascript"}));
  for (const url of [() => import.meta.url, blob]) {
    let probe = null;
    try {
      const source = url();
      probe = new Worker(source, {type: "module"});
      const ok = await new Promise(resolve => {
        const timer = setTimeout(() => resolve(false), 10000);
        probe.onmessage = ({data}) => { clearTimeout(timer); resolve(data?.t === "hello"); };
        probe.onerror = () => { clearTimeout(timer); resolve(false); };
        probe.postMessage({t: "hello"});
      });
      if (ok) return source;
    } catch { /* try the next way */ }
    finally { probe?.terminate(); }
  }
  return null;
}
const workerURL = await workerSource();
const useWorkers = !!workerURL;
if (inPage) console.info("Killfield bot", pageKey, useWorkers ? "runs in Web Workers (" + workerURL.slice(0, 5) + ")"
                                                              : "runs on the page thread");
const pool = new Map();
let generation = 0;

function leaseWorker(seat) {
  let entry = pool.get(seat);
  if (!entry) {
    const worker = new Worker(workerURL, {type: "module", name: `kfbot ${pageKey} seat ${seat}`});
    entry = {seat, worker, leases: 0, owner: null, failed: false};
    const own = entry;
    worker.onmessage = ({data}) => {
      // A game's close answer comes after the viewer has moved on: count it here, and end a Worker no game uses.
      if (data.t === "closed") {
        stats().desyncs += data.desyncs;
        console.info("R2.1 observer desyncs", pageKey, data.seat, data.desyncs);
        if (own.leases === 0 && pool.get(own.seat) === own) {
          worker.terminate();
          own.helper?.terminate();
          pool.delete(own.seat);
        }
        return;
      }
      own.owner?.receive(data);
    };
    worker.onerror = event => {
      stats().errors++;
      own.failed = true;
      console.error("Killfield bot worker failed", pageKey, seat, event.message);
      own.owner?.receive({t: "failed"});
    };
    worker.postMessage({t: "init", wasm: elementPayload("kfbot.wasm"), net: elementPayload("kfnet.bin")});
    // The row helper: a second Worker with the same network, joined to the bot Worker by a MessageChannel.
    if (pageSettings().split && jspi && splits(module)) {
      const helper = new Worker(workerURL, {type: "module", name: `kfbot ${pageKey} seat ${seat} rows`});
      const channel = new MessageChannel();
      helper.onerror = event => {
        stats().errors++;
        console.error("Killfield row helper failed", pageKey, seat, event.message);
      };
      helper.onmessage = ({data}) => {
        if (data.t !== "error") return;
        stats().errors++;
        console.error("Killfield row helper", pageKey, seat, data.message);
      };
      helper.postMessage({t: "init", wasm: elementPayload("kfbot.wasm"), net: elementPayload("kfnet.bin")});
      helper.postMessage({t: "serve", port: channel.port2}, [channel.port2]);
      worker.postMessage({t: "rows", port: channel.port1}, [channel.port1]);
      entry.helper = helper;
      stats().helpers++;
    }
    pool.set(seat, entry);
    stats().workers++;
  }
  entry.leases++;
  return entry;
}
// newGame releases every policy before it creates the next ones, in the same task: a Worker the next game takes
// again stays; the others end once they have answered their close (each holds a copy of its network).
function releaseWorker(entry) {
  entry.leases--;
}

const frameKey = buf => buf[9] + ":" + buf[8];
function sameFrame(a, b) {
  if (!b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i] && !(Number.isNaN(a[i]) && Number.isNaN(b[i]))) return false;
  return true;
}

// The viewer asks for a frame's button once the frame exists (request, right after the step that made it) and
// steps only when every bot has answered (ensure); act and applied are then the same calls as on the page thread.
function workerPolicy(renderBuffer, seat) {
  const entry = leaseWorker(seat), mine = stats(), gen = ++generation;
  let key = null, sent = null, answer, closed = false;
  const policy = {
    isR21: true,
    receive(m) {
      if (m.t === "failed") { answer ??= 8; return; }
      if (m.gen !== gen) return;
      if (m.t === "action") {
        mine.decisions++;
        if (m.mode === "split") mine.splitDecisions++;
        const mode = mine.modes[m.mode] ??= {n: 0, ms: 0};
        mode.n++;
        mode.ms += m.ms;
        mine.ms += m.ms;
        mine.maxMs = Math.max(mine.maxMs, m.ms);
        if (m.error) { mine.errors++; console.error("Killfield bot", pageKey, seat, m.error); }
        if (m.id === key) answer = m.action;
      } else if (m.t === "error") {
        mine.errors++;
        console.error("Killfield bot", pageKey, seat, m.message);
      }
    },
    request(buf) {
      if (frameKey(buf) === key) return;
      key = frameKey(buf);
      sent = buf.slice();
      answer = entry.failed ? 8 : undefined;
      entry.worker.postMessage({t: "act", gen, id: key, buf: sent});
    },
    ensure(buf) {
      if (frameKey(buf) !== key) policy.request(buf);
      else if (!sameFrame(buf, sent)) { mine.mismatches++; sent = buf.slice(); }
      return answer !== undefined;
    },
    act() {
      const buf = renderBuffer();
      if (frameKey(buf) !== key) policy.request(buf);
      if (answer === undefined) { mine.misses++; return 8; }
      return answer;
    },
    // Play can return neutral without calling act, or apply a delayed choice.
    applied(action) { entry.worker.postMessage({t: "applied", gen, buf: renderBuffer().slice(), action}); },
    close() {
      if (closed) return;
      closed = true;
      entry.worker.postMessage({t: "close", gen});
      if (entry.owner === policy) entry.owner = null;
      releaseWorker(entry);
    },
  };
  entry.owner = policy;
  entry.worker.postMessage({t: "reset", gen, seat, rngSeed: crypto.getRandomValues(new Uint32Array(1))[0],
                            config: pageSettings()});
  return policy;
}

function threadPolicy(renderBuffer, seat) {
  if (inPage) weights ??= decodeBase64(elementPayload("kfnet.bin"));
  const rngSeed = crypto.getRandomValues(new Uint32Array(1))[0];
  const bot = createBot({seat, rngSeed, ...pageSettings()});
  const cache = {};
  const ctx = () => readContext(renderBuffer(), seat, cache);
  let previous = 0;
  return {
    isR21: true,
    request() {},
    ensure() { return true; },
    act() { return bot.act(ctx()); },
    // Play can return neutral without calling act, or apply a delayed choice.
    applied(action) {
      bot.observe(ctx());
      bot.applied(action);
      if (bot.desyncs !== previous) {
        previous = bot.desyncs;
        console.debug("R2.1 observer desyncs", seat, previous);
      }
    },
    close() { console.info("R2.1 observer desyncs", seat, bot.desyncs); },
  };
}

export function pagePolicy(renderBuffer, seat) {
  return useWorkers ? workerPolicy(renderBuffer, seat) : threadPolicy(renderBuffer, seat);
}
