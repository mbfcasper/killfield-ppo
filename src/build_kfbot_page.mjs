// Patch only the caller's Neon3.html at packaging time, outside the checkout.
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

// LABEL names the controller and the file (default R2.1). --search turns the settlement and safety layers on by
// default in the page; ?kf-search=0 or ?kf-search=1 in the page URL overrides it.
// --also LABEL=DIR adds another bot directory (its own kfbot.wasm and kfnet.bin, run by this kfbot.mjs; the search
// setting applies to every bot, --matrix to one bot only). --drop a,b,... removes those controllers from the three
// controller pickers (the viewer still loads them). --split splits each bot's large matrices between its Worker and a
// helper Worker (two cores per bot, no shared memory, so it works in a page opened as a file; needs WebAssembly JSPI,
// else the bot stays on one core); ?kf-split=0 or ?kf-split=1 overrides it. --bot-temperature LABEL=T gives one bot its
// own sampling temperature instead of --temperature.
const usage = "usage: node build_kfbot_page.mjs Neon3.html ASSET_DIR OUTPUT_DIR [LABEL] [--search | --matrix] " +
              "[--also LABEL=DIR]... [--drop CONTROLLER,...] [--temperature T] [--bot-temperature LABEL=T]... [--split [on|ab|auto]]";
const args = process.argv.slice(2);
const matrix = args.includes("--matrix");
const search = matrix || args.includes("--search");
// --split [MODE]: on, ab or auto (default on), baked in as the page's split mode.
const splitAt = args.indexOf("--split");
const split = splitAt < 0 ? null : ["on", "ab", "auto"].includes(args[splitAt + 1]) ? args[splitAt + 1] : "on";
const positional = [], extra = [], drop = [];
// The bots' default sampling temperature over the 18 buttons (0 = argmax); ?kf-temp=T overrides it in the page.
let temperature = null;
const botTemperature = {};
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--search" || args[i] === "--matrix") continue;
  if (args[i] === "--split") { if (["on", "ab", "auto"].includes(args[i + 1])) i++; continue; }
  if (args[i] === "--also") {
    const also = /^([A-Za-z0-9.]+)=(.+)$/.exec(args[++i] ?? "");
    if (!also) throw new Error(usage);
    extra.push({label:also[1], assets:also[2]});
  } else if (args[i] === "--temperature") {
    temperature = Number(args[++i]);
    if (!Number.isFinite(temperature) || temperature < 0) throw new Error(usage);
  } else if (args[i] === "--bot-temperature") {
    const own = /^([A-Za-z0-9.]+)=(.+)$/.exec(args[++i] ?? "");
    if (!own || !Number.isFinite(Number(own[2])) || Number(own[2]) < 0) throw new Error(usage);
    botTemperature[own[1]] = Number(own[2]);
  } else if (args[i] === "--drop") {
    const names = (args[++i] ?? "").split(",").filter(Boolean);
    if (!names.length || names.some(name => !/^[a-z0-9_]+$/.test(name))) throw new Error(usage);
    drop.push(...names);
  } else positional.push(args[i]);
}
const [input, assets, destination, label = "R2.1"] = positional;
if (!input || !assets || !destination || positional.length > 4 || !/^[A-Za-z0-9.]+$/.test(label)) throw new Error(usage);
// The first bot keeps the r21 controller and asset ids; the others are r22, r23, ...
const bots = [{label, assets}, ...extra].map((bot, i) => ({...bot, key:"r2" + (i + 1)}));
if (bots.length > 9) throw new Error("at most nine bots");
if (new Set(bots.map(bot => bot.label)).size !== bots.length) throw new Error("bot labels must differ");
if (matrix && bots.length > 1) throw new Error("--matrix supports one bot");
for (const name of Object.keys(botTemperature))
  if (!bots.some(bot => bot.label === name)) throw new Error("--bot-temperature names no bot: " + name);
const directory = await fs.realpath(destination);
const game = await fs.realpath(fileURLToPath(new URL("../", import.meta.url)));
const parent = path.dirname(game);
const repo = path.basename(parent) === "games" ? path.dirname(parent) : game;
if (directory === repo || directory.startsWith(repo + path.sep)) throw new Error("output must be outside the repository");
const output = path.join(directory, `KillfieldBot-${bots.map(bot => bot.label).join("-")}.html`);
let html = await fs.readFile(input, "utf8");
const mapScript = /<script type="importmap">([\s\S]*?)<\/script>/;
const match = mapScript.exec(html);
if (!match) throw new Error("missing import map");
const map = JSON.parse(match[1]);
const viewerKey = "killfield/viewer.js", botKey = key => `killfield/src/${key}.js`;
const pageBots = "KF_PAGE_BOTS";
const isBot = value => `${pageBots}.has(${value})`;
const codeURL = text => "data:text/javascript;base64," + Buffer.from(text).toString("base64");
let viewer = Buffer.from(map.imports[viewerKey].split(",")[1], "base64").toString("utf8").replaceAll("\r\n","\n");
function edit(pattern, replacement) {
  const hits = viewer.match(new RegExp(pattern.source, "g"));
  if (hits?.length !== 1) throw new Error("unrecognized Neon3 viewer hook " + pattern);
  viewer = viewer.replace(pattern, replacement);
}
edit(/function createSeatPolicy\(controller\) \{/, `function createSeatPolicy(controller, seat = 0) {
  if (${isBot("controller")}) return ${pageBots}.get(controller)(renderBuffer, seat);`);
edit(/createSeatPolicy\(c\);/, "createSeatPolicy(c, i);");
// Play normally fixes the human on seat 1. Only R2.1 exposes a Play seat
// picker. Human controls, prediction, colors and streaks follow that seat.
edit(/const policy = createSeatPolicy\(opponent\);/, `const botSeat = ${isBot("opponent")} ? Number(document.getElementById("r21-play-seat").value) : 0;
    MODES.play.humanTank = 1 - botSeat;
    const policy = createSeatPolicy(opponent, botSeat);`);
edit(/seatPolicies\[0\] = policy;/, "seatPolicies[botSeat] = policy;");
edit(/function syncPlayOpponentControls\(\) \{/, `function syncPlayOpponentControls() {
  document.getElementById("r21-seat-field").hidden = mode !== "play" || !${isBot("playOpponentSelect.value")};`);
edit(/playOpponentSelect\.addEventListener\("change", newGame\);/, `playOpponentSelect.addEventListener("change", newGame);
  document.getElementById("r21-play-seat").addEventListener("change", newGame);`);
edit(/seat === 1 \? "human" : playOpponentSelect\.value/, 'seat === MODES.play.humanTank ? "human" : playOpponentSelect.value');
edit(/return seat === 1 \? "red" : "black";/, 'return seat === (mode === "play" ? MODES.play.humanTank : 1) ? "red" : "black";');
edit(/return mode === "play" \|\| mode === "replay" \? HUMAN_SEAT : 0;/,
     'return mode === "play" ? MODES.play.humanTank : mode === "replay" ? HUMAN_SEAT : 0;');
edit(/const CONTROLLER_NAMES = \{/, "const CONTROLLER_NAMES = { " + bots.map(bot => `${bot.key}: "${bot.label} 网络",`).join(" "));
edit(/function isCasualController\(controller\) \{/, `function isCasualController(controller) { if (${isBot("controller")}) return true;`);
edit(/  initialiseThemedPickers\(\);/, bots.map(bot => `  casualPolicyFactories.set("${bot.key}", true);\n`).join("") +
     "  initialiseThemedPickers();");
// Queueing and opening pauses are owned by the viewer. Forward only this
// seat's applied button, while the render buffer still holds the pre-step state.
edit(/if \(decision\) opponentDriver\.apply\(wasm, handle, decision\.action\);/, `if (decision) {
      const seat = 1 - MODES.play.humanTank;
      if (seatPolicies[seat]?.isR21) {
        seatPolicies[seat].applied(decision.action);
        wasm.kf_set_hybrid_action(handle, seat, decision.action);
      } else opponentDriver.apply(wasm, handle, decision.action);
    }`);
edit(/if \(!policy\) continue;\n    const \{ observation/, `if (!policy) continue;
    if (policy.isR21) { pending.push([seat,policy.act()]); continue; }
    const { observation`);
edit(/if \(policy && !policy\.isV4\) \{/, `if (policy?.isR21) {
      const action = policy.act();
      if (!isFrozen && tanks[seat]?.alive) actions[seat] = action;
      continue;
    }
    if (policy && !policy.isV4) {`);
// Bots in Web Workers (kfbot.mjs): after every step the viewer sends the new frame to each network seat that will
// act on it, and before a step it waits (holding the frame on screen, the simulation slowed instead of skipped)
// until every such seat has answered. Watch acts every frame; Play acts once the opening pause is over. A bot on the
// page thread answers at once, as before.
const kfHelpers = `
function kfActs(seat) {
  if (mode === "replay") return false;
  if (mode === "play") return seat === 1 - MODES.play.humanTank && opponentDriver !== null && opponentDriver.pause === 0;
  return true;
}
function kfEachBot(callback) {
  const buf = renderBuffer();
  let ready = true;
  for (let seat = 0; seat < seatPolicies.length; seat++) {
    const policy = seatPolicies[seat];
    if (policy?.isR21 && kfActs(seat) && callback(policy, buf) === false) ready = false;
  }
  return ready;
}
const kfBotsReady = () => kfEachBot((policy, buf) => policy.ensure(buf));
const kfPrefetch = () => kfEachBot((policy, buf) => { policy.request(buf); });
function kfStats() {
  return globalThis.KF_PAGE_STATS ??= {bots: {}, rounds: [], waits: 0, waitFrames: 0, waitMs: 0, steps: 0};
}
let kfWaitSince = null;
function kfWaited(now, waiting) {
  const stats = kfStats();
  if (waiting) {
    stats.waitFrames++;
    if (kfWaitSince === null) { kfWaitSince = now; stats.waits++; }
  } else if (kfWaitSince !== null) {
    stats.waitMs += now - kfWaitSince;
    kfWaitSince = null;
  }
}
`;
edit(/    for \(let i = 0; i < budget\.steps; i\+\+\) \{\n      previousRenderState = captureRenderState\(renderBuffer\(\)\);\n      tick\(\);\n    \}\n    accumulator = budget\.remainder;/,
`    let kfWaiting = false;
    for (let i = 0; i < budget.steps; i++) {
      if (!kfBotsReady()) { kfWaiting = true; break; }
      previousRenderState = captureRenderState(renderBuffer());
      tick();
      kfStats().steps++;
      kfPrefetch();
    }
    kfWaited(now, kfWaiting);
    accumulator = kfWaiting ? STEP_MS : budget.remainder;`);
// Round results for tests and anyone reading the console: [winner, seat 0 controller, seat 1 controller, mode].
edit(/function applyRoundEnd\(winner\) \{/, `function applyRoundEnd(winner) {
  kfStats().rounds.push(
    [winner, controllerForSeat(0), controllerForSeat(1), mode]);`);
// Use the existing Play delay queue without generating the Hybrid features.
const rankedKey = "killfield/src/ranked.js";
const ranked = Buffer.from(map.imports[rankedKey].split(",")[1], "base64").toString("utf8");
const compute = "if (computePolicy) {";
if (ranked.split(compute).length !== 2) throw new Error("unrecognized Play driver");
map.imports[rankedKey] = codeURL(ranked.replace(compute,
  'if (computePolicy && this.policy?.isR21) { this.queue.push({action:this.policy.act(), logits:null}); } else ' + compute));
// One module per bot, so each has its own weights: the copy for key rNN reads the rNN-* asset elements.
const botSource = await fs.readFile(new URL("./kfbot.mjs", import.meta.url), "utf8");
const assetHook = '"r21-" + name';
if (botSource.split(assetHook).length !== 2) throw new Error("unrecognized kfbot.mjs asset loader");
map.imports[viewerKey] = codeURL(bots.map((bot, i) => `import { pagePolicy as kfPagePolicy${i} } from "${botKey(bot.key)}";\n`)
  .join("") + `const ${pageBots} = new Map([${bots.map((bot, i) => `["${bot.key}", kfPagePolicy${i}]`).join(", ")}]);\n` +
  kfHelpers + viewer);
for (const bot of bots) map.imports[botKey(bot.key)] = codeURL(botSource.replace(assetHook, `"${bot.key}-" + name`));

for (const [tag, attr] of [["button","data-value"], ["option","value"]]) {
  const anchor = new RegExp("<" + tag + "\\b[^>]*\\b" + attr + '="neon3"[^>]*>', "g");
  if (Array.from(html.matchAll(anchor)).length !== 3) throw new Error("unexpected number of " + tag + " pickers");
  const item = bot => (tag === "button" ? `<button type="button" role="option" data-value="${bot.key}" aria-selected="false">` :
                                         `<option value="${bot.key}">`) + bot.label + " 网络</" + tag + ">";
  html = html.replace(anchor, original => bots.map(item).join("") + original);
  for (const name of drop) {
    const element = new RegExp("(\\n[ \\t]*)?<" + tag + "\\b[^>]*\\b" + attr + '="' + name + '"[^>]*>[^<]*</' + tag + ">", "g");
    if (Array.from(html.matchAll(element)).length !== 3) throw new Error("cannot drop " + name + " from the " + tag + " pickers");
    html = html.replace(element, "");
  }
}
// Written piece by piece: several networks are more than one JavaScript string can hold.
const embedded = [];
const playField = '<button id="instant-turn"';
if (html.split(playField).length !== 2) throw new Error("unrecognized Play controls");
html = html.replace(playField, '<label id="r21-seat-field" hidden>' + (bots.length === 1 ? label : "网络") +
    ' seat <select id="r21-play-seat">' +
    '<option value="0">0</option><option value="1">1</option></select></label>\n' + playField);
for (const bot of bots)
  for (const [file, mime] of [["kfbot.wasm","application/wasm"], ["kfnet.bin","application/octet-stream"]])
    embedded.push('<script type="application/octet-stream" id="' + bot.key + "-" + file + '">data:' + mime + ";base64,",
                  {file: path.join(bot.assets, file)}, "</script>\n");
if (search) embedded.push("<script>globalThis.KF_PAGE_SEARCH = true;</script>\n");
if (split) embedded.push("<script>globalThis.KF_PAGE_SPLIT = " + JSON.stringify(split) + ";</script>\n");
if (Object.keys(botTemperature).length)
  embedded.push("<script>globalThis.KF_PAGE_TEMPERATURES = " + JSON.stringify(Object.fromEntries(
    bots.filter(bot => bot.label in botTemperature).map(bot => [bot.key, botTemperature[bot.label]]))) + ";</script>\n");
if (temperature !== null) embedded.push("<script>globalThis.KF_PAGE_TEMPERATURE = " + temperature + ";</script>\n");
if (matrix) {
  const options = {};
  for (const [name, text] of Object.entries(process.env)) {
    const match = /^KFBOT_SEARCH_([A-Z_]+)$/.exec(name);
    if (!match || match[1] === "LOG") continue;
    const value = Number(text);
    if (!Number.isFinite(value)) throw new Error("invalid numeric search setting " + name);
    options[match[1]] = value;
  }
  embedded.push('<script>globalThis.KF_PAGE_MATRIX = true; globalThis.KF_PAGE_MATRIX_OPTIONS = ' +
                JSON.stringify(options) + ';</script>\n');
}
const at = mapScript.exec(html);
const out = await fs.open(output, "wx");
try {
  await out.write(html.slice(0, at.index));
  for (const part of embedded) {
    if (typeof part === "string") { await out.write(part); continue; }
    // Base64 of whole 3-byte groups concatenates into the base64 of the whole file.
    const data = await fs.readFile(part.file), chunk = 3 * (1 << 24);
    for (let i = 0; i < data.length; i += chunk) await out.write(data.subarray(i, i + chunk).toString("base64"));
  }
  await out.write('<script type="importmap">' + JSON.stringify(map) + "</script>");
  await out.write(html.slice(at.index + at[0].length));
} finally { await out.close(); }
console.log(output);
