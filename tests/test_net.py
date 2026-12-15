"""Compare production Wasm logits, outcome probabilities and value with PyTorch."""
import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

from wasm_io import flatten


# Exercise the production exports on the same observation and cached maze
# in both modes. The Node process owns one instance for the entire file.
DRIVER = """
import fs from "node:fs";
import {pathToFileURL} from "node:url";
const [module, helper, weights, mode, split] = process.argv.slice(1);
const {openWasm} = await import(pathToFileURL(helper));
const wasm = await openWasm(module), data = fs.readFileSync(weights);
const ptr = wasm.kf_alloc(data.length);
if (!ptr) throw new Error("weight allocation failed");
new Uint8Array(wasm.memory.buffer, ptr, data.length).set(data);
if (!wasm.kf_init(ptr, data.length, 0, 42)) throw new Error("invalid weights");
wasm.kf_free(ptr);
const view = new Float64Array(wasm.memory.buffer, wasm.kf_obs(), wasm.kf_obs_bytes()/8);
function read(ptr, n) {
  if (!ptr) throw new Error("forward rejected");
  return Array.from(new Float32Array(wasm.memory.buffer, ptr, n));
}
for (const frame of JSON.parse(fs.readFileSync(0, "utf8"))) {
  if (frame.length !== view.length) throw new Error("observation size mismatch");
  view.set(frame);
  const result = {plain: [], fused: [], evaluation: []};
  if (mode === "heads") wasm.kf_configure(1, 0, 0);
  for (const seat of [0,1]) result.plain.push(read(wasm.kf_logits(seat, +(seat===0)),18));
  if (mode === "heads") {
    if (!wasm.kf_configure(1, 1, 0)) throw new Error("missing evaluation heads");
    for (const seat of [0,1]) {
      result.fused.push(read(wasm.kf_logits(seat, 0),18));
      result.evaluation.push(read(wasm.kf_evaluation(),5));
    }
    if (split === "search") {
      if (!wasm.kf_configure(1,0,1)) throw new Error("matrix configuration failed");
      result.peer = [];
      result.pollUs = [];
      for (const seat of [0,1]) {
        const ev = read(wasm.kf_test_search_heads(seat),5);
        result.pollUs.push(Array.from(new Float64Array(wasm.memory.buffer,wasm.kf_test_poll_max()+6*8,2),
                                     t=>1000*t));
        if (JSON.stringify(ev)!==JSON.stringify(result.evaluation[seat]) ||
            JSON.stringify(read(wasm.kf_actor_logits(),18))!==JSON.stringify(result.plain[seat]))
          throw new Error("split search heads disagree with the reference paths");
        result.peer.push(read(wasm.kf_test_peer_logits(),18));
      }
    }
  }
  console.log(JSON.stringify(result));
}
"""


def log_softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def clear_margin_misses(expected, actual, tolerance):
    best = np.sort(expected, axis=1)[:, -2:]
    clear = best[:, 1] - best[:, 0] > 2 * tolerance
    return int((clear & (expected.argmax(1) != actual.argmax(1))).sum())


def check(wasm, directory, metadata, search=False):
    dtype = metadata["dtype"]
    fmt = metadata.get("format", 1)
    heads = fmt in (3, 4)
    if search:
        arch = metadata["architecture"]
        with (directory / "kfnet.bin").open("rb") as stream:
            header = struct.unpack("<4s9I", stream.read(40))
        encoding = {"int8": 1, "float16": 2, "bfloat16": 3, "float32": 4}[dtype]
        expected_header = (b"KFR2", fmt, encoding, metadata["contract"],
                           arch["width"], arch["seat_blocks"], arch["pair_blocks"],
                           arch["bullet_width"], arch["maze_width"], int(arch["gated_norm"]))
        if header != expected_header or not heads:
            raise ValueError(f"unexpected public-head header {header}")
    tolerance = {"float16": 0.05, "float32": 0.0005, "int8": None, "bfloat16": 0.1}[dtype]
    rows = json.loads((directory / "reference.json").read_text())
    if not rows:
        raise ValueError(f"empty reference in {directory}")
    max_error, agreements, decisive_misses, total_kl = 0, 0, 0, 0.0
    driver = Path(__file__).resolve().with_name("wasm_io.mjs")
    result = subprocess.run(["node", "--input-type=module", "-e", DRIVER, wasm, driver,
                             directory / "kfnet.bin", "heads" if heads else "plain", "search" if search else ""],
                            input=json.dumps([flatten(row).tolist() for row in rows], allow_nan=False),
                            text=True, stdout=subprocess.PIPE, check=True)
    outcome_errors, value_errors, peer_kl, poll_us = [], [], [], []
    for row, line in zip(rows, result.stdout.splitlines(), strict=True):
        ref = np.asarray(row["logits"], dtype=np.float64)
        outputs = json.loads(line)
        if search:
            poll_us.extend(outputs["pollUs"])
            actual = np.asarray(outputs["peer"])
            expected = np.asarray(row["public_logits"])[::-1]
            if actual.shape != (2, 18) or not np.isfinite(actual).all():
                raise ValueError("invalid public opponent logits")
            if dtype in ("int8", "bfloat16"):
                lp = log_softmax(expected)
                kl = (np.exp(lp)*(lp-log_softmax(actual))).sum(1)
                peer_kl.extend(kl)
            if tolerance is not None and np.abs(actual-expected).max() > tolerance:
                raise ValueError("public opponent logits exceed float tolerance")
            if dtype == "bfloat16":
                decisive_misses += clear_margin_misses(expected, actual, tolerance)
        if heads:
            evaluation = np.asarray(outputs["evaluation"], dtype=float)
            expected = np.asarray(row["outcome"])
            if (evaluation.shape != (2, 5) or expected.shape != (2, 4)
                    or np.asarray(row["v"]).shape != (2,) or not np.isfinite(evaluation).all()
                    or np.any(evaluation[:, :4] < 0)
                    or not np.allclose(evaluation[:, :4].sum(1), 1, atol=1e-6)):
                raise ValueError("invalid evaluation")
            if (not np.allclose(evaluation[0, :4], evaluation[1, [1, 0, 2, 3]], rtol=0, atol=1e-6)
                    or abs(evaluation[0, 4] + evaluation[1, 4]) > 1e-6):
                raise ValueError("public outcomes or value disagree under seat reversal")
            outcome_errors.extend(abs(evaluation[:, :4] - expected))
            value_errors.extend(abs(evaluation[:, 4] - row["v"]))
            if dtype in ("int8", "bfloat16") and outputs["plain"] != outputs["fused"]:
                raise ValueError(f"fused {dtype} pass changed actor logits")
        for mode in (("plain", "fused") if heads else ("plain",)):
            actual = np.asarray(outputs[mode], dtype=np.float64)
            for values in (ref, actual):
                if values.shape != (2, 18) or not np.isfinite(values).all():
                    raise ValueError("invalid logits")
            max_error = max(max_error, float(np.abs(ref - actual).max()))
            same = ref.argmax(1) == actual.argmax(1)
            agreements += int(same.sum())
            if tolerance is not None:
                decisive_misses += clear_margin_misses(ref, actual, tolerance)
            log_p = log_softmax(ref)
            total_kl += float((np.exp(log_p) * (log_p - log_softmax(actual))).sum())
    passed = True
    if search:
        rows_us, setup_us = np.max(poll_us, axis=0)
        print(f"{dtype} public_max_row_group_us={rows_us:.1f} public_max_setup_or_heads_us={setup_us:.1f}")
    if heads:
        errors = np.asarray(outcome_errors)
        mae = errors.mean(0)
        value_max = np.max(value_errors)
        print(f"{dtype} outcome_max_abs={errors.max():.8g} v_max_abs={value_max:.8g} "
              f"win_MAE={mae[0]:.8g} loss_MAE={mae[1]:.8g}")
        if tolerance is None:
            passed = max(mae[:2]) <= 0.05 and errors.max() <= 0.25 and value_max <= 0.30
        else:
            passed = max(errors.max(), value_max) <= tolerance
    count = 2 * len(rows) * (2 if heads else 1)
    mean_kl = total_kl / count
    print(f"{dtype} max_abs={max_error:.8g} argmax={agreements}/{count} mean_KL={mean_kl:.8g}",
          end=" ")
    if dtype == "int8":
        print("(PyTorch || Wasm)")
        if search:
            print(f"public opponent mean_KL={np.mean(peer_kl):.8g}")
            passed &= np.mean(peer_kl) < .05
        agreement_gate, kl_gate = (.95, .01) if fmt == 4 else (.90, .05)
        return passed and agreements / count >= agreement_gate and mean_kl < kl_gate
    print(f"clear_margin_misses={decisive_misses}")
    if dtype == "bfloat16":
        passed &= mean_kl < 1e-4
        if search:
            print(f"public opponent mean_KL={np.mean(peer_kl):.8g}")
            passed &= np.mean(peer_kl) < 1e-4
    return passed and max_error <= tolerance and decisive_misses == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wasm", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--search", action="store_true", help="verify the optional pair pass on a test WASM")
    parser.add_argument("float32", type=Path, nargs="?", help="legacy float16 / float32 comparison")
    args = parser.parse_args()
    directories = [(args.directory, None)]
    if args.float32 is not None:
        directories = [(args.directory, "float16"), (args.float32, "float32")]
    passed = True
    for directory, expected in directories:
        metadata = json.loads((directory / "kfnet.json").read_text())
        if expected and expected != metadata["dtype"]:
            parser.error(f"expected {expected} at {directory}")
        passed &= check(args.wasm, directory, metadata, args.search)
    raise SystemExit(int(not passed))


if __name__ == "__main__":
    main()
