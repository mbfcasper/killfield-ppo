// Offline test driver. No fixture actions or oracle are compiled into the page.
import fs from "node:fs";
import readline from "node:readline";
import { pathToFileURL } from "node:url";

export async function openWasm(file) {
  const {instance} = await WebAssembly.instantiate(fs.readFileSync(file), {kfbot:{now:() => performance.now(), rows_post() { throw new Error("no row helper"); }, rows_wait() { throw new Error("no row helper"); }}});
  instance.exports._initialize?.();
  return instance.exports;
}
export function reset(wasm, {w,h,hw,vw,tanks}) {
  const a = new Uint8Array(wasm.memory.buffer, wasm.kf_hw(),132);
  const b = new Uint8Array(wasm.memory.buffer, wasm.kf_vw(),130);
  a.fill(0); b.fill(0);
  for (let y=0;y<=h;y++) for (let x=0;x<w;x++) a[12*y+x]=Number(hw[y*w+x]);
  for (let x=0;x<=w;x++) for (let y=0;y<h;y++) b[10*x+y]=Number(vw[x*h+y]);
  const input = new Float64Array(wasm.memory.buffer,wasm.kf_input(),8);
  tanks.forEach(([x,y,r],s) => input.set([x,y,r,1],4*s));
  if (!wasm.kf_new_round(w,h)) throw new Error("fixture spawn rejected");
}
async function timeFeatures(wasm, traces, records=8, frames=300) {
  if (!traces) throw new Error("expected --timing TRACES [RECORDS FRAMES]");
  let rng=101, seen=0, samples=0;
  const buttons=() => {
    rng=(Math.imul(rng,1664525)+1013904223)>>>0;
    return Math.floor(rng*18/4294967296);
  };
  const times=Array.from({length:11},()=>[]);
  const lines=readline.createInterface({input:fs.createReadStream(traces)});
  for await (const line of lines) {
    reset(wasm,JSON.parse(line));
    for (let i=0;i<frames;i++) {
      const a=buttons(), b=buttons(), count=wasm.kf_timing_step(a,b);
      if (count<0) break;
      const start=process.hrtime.bigint();
      wasm.kf_timing_features(a,b);
      const ms=Number(process.hrtime.bigint()-start)/1e6;
      if (++samples>64) times[count].push(ms);
    }
    if (++seen>=records) break;
  }
  if (samples<=64) throw new Error("no frames after warm-up");
  console.log("bullets  frames  median_ms  p99_ms");
  for (const [count,ms] of times.entries()) {
    if (!ms.length) continue;
    ms.sort((a,b)=>a-b);
    const mid=(ms[(ms.length-1)>>1]+ms[ms.length>>1])/2;
    console.log(count,ms.length,mid.toFixed(4),ms[Math.ceil(.99*ms.length)-1].toFixed(4));
  }
}
async function main() {
  const wasm = await openWasm(process.argv[2]);
  if (process.argv[3]==="--timing") return timeFeatures(wasm,...process.argv.slice(4));
  if (process.argv[3]) {
    const data=fs.readFileSync(process.argv[3]), p=wasm.kf_alloc(data.length);
    if (!p) throw new Error("out of memory");
    new Uint8Array(wasm.memory.buffer,p,data.length).set(data);
    if (!wasm.kf_init(p,data.length,0,42)) throw new Error("bad weights");
    wasm.kf_free(p);
  }
  const view = new Float64Array(wasm.memory.buffer,wasm.kf_obs(),wasm.kf_obs_bytes()/8);
  for await (const line of readline.createInterface({input:process.stdin})) {
    const request=JSON.parse(line);
    if (request.logits) {
      if (view.length!==request.logits.length) throw new Error("input size mismatch");
      view.set(request.logits);
      const seats=[0,1].map(s => {
        const ptr=wasm.kf_logits(s,+(s===0));
        if (!ptr) throw new Error("forward rejected");
        return Array.from(new Float32Array(wasm.memory.buffer,ptr,18));
      });
      console.log(JSON.stringify(seats));
    } else {
      if (request.round) reset(wasm, request.round);
      if (request.fixture) {
        const input=new Float64Array(wasm.memory.buffer,wasm.kf_fixture(),3+2*7+10*9);
        if (input.length!==request.fixture.length) throw new Error("bad feature fixture length");
        input.set(request.fixture);
        wasm.kf_fixture_step(...request.actions,Number(request.recovered));
      } else if (request.actions) wasm.kf_replay_step(...request.actions);
      wasm.kf_features();
      console.log(JSON.stringify(Array.from(view)));
    }
  }
}
if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) await main();
