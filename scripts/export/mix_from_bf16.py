"""Turn a headed bf16 export (KFR2 v3, coefficient code 3) into a mixed int8 + bf16 export (KFR2 v4, code 1).

    python mix_from_bf16.py BF16_DIR OUT_DIR --keep seat.0,seat.2.a,pair.0,pair.2.a,actor [--version NAME]

The listed matrices keep their bfloat16 bits (v4 mode 3); every other large matrix becomes per-row int8 (mode 0,
`src/kfexport.py`'s pack_rows of the bf16 values widened to float32); all other coefficients (biases, norms, the
maze, bullet and private layers, the heads) are copied as float32. Keeping pair.2.a, seat.0, pair.0 and seat.2.a out
of int8 brought T1.0's KL to float from 0.0119 to 0.0010 (8,000 states).

The released file was made from the bf16 export, so the int8 rows are quantised from the bf16 export rather than from float32:
bf16 keeps 8 significant bits, so a weight moves by at most |w| * 2^-9 <= row max / 512 before rounding, against an
int8 step of row max / 127 (at most a quarter step, and only near a rounding boundary does it change the code).
`src/kfexport.py --dtype int8 --heads --int8-profile` writes the same layout from a checkpoint (mode "bfloat16").
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from kfexport import pack_rows  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--keep", required=True, help="matrices kept in bf16 (names without .weight)")
    parser.add_argument("--version")
    args = parser.parse_args()
    meta = json.loads((args.source / "kfnet.json").read_text())
    blob = (args.source / "kfnet.bin").read_bytes()
    magic, version, word, contract = struct.unpack_from("<4sIII", blob, 0)
    if (magic, version, word) != (b"KFR2", 3, 3) or contract != meta["contract"] or meta["dtype"] != "bfloat16":
        raise SystemExit("expected a headed bf16 export (KFR2 v3, coefficient code 3)")
    large = {t["name"].removesuffix(".weight") for t in meta["tensors"] if t["dtype"] == "bfloat16"}
    keep = set(filter(None, args.keep.split(",")))
    if keep - large:
        raise SystemExit(f"not a large matrix: {sorted(keep - large)}")
    out = bytearray(struct.pack("<4sIII", b"KFR2", 4, 1, contract))
    out += blob[16:40]  # width, seat/pair blocks, bullet/maze widths, gated: unchanged
    entries, modes = [], {}

    def put(name, arr, dtype=None):
        entries.append(dict(name=name, shape=list(arr.shape), offset=len(out), dtype=dtype or arr.dtype.name,
                            bytes=arr.nbytes))
        out.extend(arr.tobytes(order="C"))

    pos = 40
    for t in meta["tensors"]:
        if t["offset"] != pos:
            raise SystemExit(f"unexpected layout at {t['name']}")
        raw = blob[pos:pos + t["bytes"]]
        pos += t["bytes"]
        if t["dtype"] == "bfloat16":
            bits = np.frombuffer(raw, "<u2").reshape(t["shape"])
            base = t["name"].removesuffix(".weight")
            if base in keep:
                out.extend(struct.pack("<I", 3))
                put(t["name"], bits, "bfloat16")
                modes[base] = "bfloat16"
            else:
                out.extend(struct.pack("<I", 0))
                q, scales = pack_rows((bits.astype("<u4") << 16).view("<f4"))
                put(t["name"], q)
                put(t["name"] + ".scale", scales)
                modes[base] = "int8"
        elif t["dtype"] == "float32":
            put(t["name"], np.frombuffer(raw, "<f4").reshape(t["shape"]))
        else:
            raise SystemExit(f"unexpected dtype {t['dtype']} for {t['name']}")
    if pos != len(blob):
        raise SystemExit("trailing bytes in the source")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "kfnet.bin").write_bytes(out)
    source_sha = hashlib.sha256(blob).hexdigest()
    metadata = {**{k: v for k, v in meta.items() if k != "tensors"}, "version": args.version or meta["version"],
                "format": 4, "dtype": "int8",
                "mixed_from": dict(kfnet_sha256=source_sha, version=meta["version"], keep_bf16=sorted(keep)),
                "modes": modes, "tensors": entries}
    (args.out / "kfnet.json").write_text(json.dumps(metadata, indent=2) + "\n")
    kept = sum(int(np.prod(e["shape"])) for e in entries if e["dtype"] == "bfloat16")
    quant = sum(int(np.prod(e["shape"])) for e in entries if e["dtype"] == "int8")
    print(f"{metadata['version']}: {len(out):,} bytes, bf16 {kept:,} weights, int8 {quant:,} weights, "
          f"source {source_sha}, out {hashlib.sha256(out).hexdigest()}")


if __name__ == "__main__":
    main()
