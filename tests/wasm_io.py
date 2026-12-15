"""One long-lived Node instance, line-delimited RPC for reference tests."""
import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
FIELDS = ("pub", "priv", "rel", "glob", "bullets", "bullet_mask", "cell", "maze")


def flatten(obs):
    return np.concatenate([np.asarray(obs[k], dtype=np.float64).reshape(-1) for k in FIELDS])


def fixture(sim):
    """C test input, slot-major and in the simulator's original slot order."""
    def rows(names):
        return np.stack([getattr(sim, key)[0].numpy() for key in names], axis=-1).ravel()

    return np.concatenate((
        rows(("frame", "end_count", "frozen")),
        rows(("tx", "ty", "trot", "alive", "trigger_released", "hit_something", "wall_sliding")),
        rows(("bx", "by", "bvx", "bvy", "b_bounced", "b_active", "b_owner", "b_life", "b_id")),
    )).tolist()


@contextmanager
def runner(wasm, *args):
    command = ["node", Path(__file__).with_suffix(".mjs"), wasm, *args]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as process:
        def request(**message):
            process.stdin.write(json.dumps(message, allow_nan=False) + "\n")
            process.stdin.flush()
            result = process.stdout.readline()
            if not result:
                raise RuntimeError(f"Node driver exited with status {process.wait()}")
            return json.loads(result)

        try:
            yield request
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Node driver failed")

