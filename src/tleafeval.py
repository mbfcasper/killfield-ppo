"""Round-held-out leaf ranking and out-of-fold temperature / win-shift calibration."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import logsumexp
from scipy.stats import rankdata
import torch

from tleaf import (ShardViews, add_data_on, batch, fit_symmetric, input_fields,
                   load_resident, model_from_config, partition, read_shard, row_metadata, shifted, sidecar_path)


def probabilities(logits):
    return np.exp(logits - logsumexp(logits, axis=-1, keepdims=True))


def metrics(p, y):
    """Multiclass Brier is the sum of four squared errors per seat row."""
    n = len(y)
    auc = brier = nll = None
    if n:
        truth = p[np.arange(n), y]
        brier = float(np.mean((p*p).sum(1) + 1 - 2*truth))
        nll = float(-np.log(np.maximum(truth, np.finfo(float).tiny)).mean())
        keep = y < 2
        won = y[keep] == 0
        w, l = int(won.sum()), int((~won).sum())
        if w and l:
            ranks = rankdata((p[:, 0] - p[:, 1])[keep], method="average")
            auc = float((ranks[won].sum() - w*(w+1)/2) / (w*l))
    return dict(rows=n, brier=brier, log_loss=nll, auc=auc)


def calibrated(logits, inverse_temp, shift):
    z = logits * inverse_temp
    z[:, 0] += shift
    return z


def fit(logits, y):
    rows = np.arange(len(y))
    def objective(params):
        z = calibrated(logits, *params)
        norm = logsumexp(z, axis=1)
        loss = np.mean(norm - z[rows, y])
        residual = np.exp(z - norm[:, None])
        residual[rows, y] -= 1
        return loss, np.array([(residual * logits).sum(1).mean(), residual[:, 0].mean()])
    opt = minimize(objective, (1., 0.), jac=True, method="L-BFGS-B", bounds=((.05, 20.), (-10., 10.)))
    if not opt.success:
        raise RuntimeError(f"Calibration fit failed: {opt.message}")
    return opt.x


def folds_by_round(rounds, k):
    keys, inverse = np.unique(rounds, return_inverse=True)
    k = min(k, len(keys))
    if k < 2:
        raise ValueError("Cross-validation needs at least two held-out rounds and two folds")
    assignment = np.random.default_rng(17).permutation(len(keys)) % k
    return assignment[inverse]


def report(p, y, first, end):
    def buckets(distance):
        edges = (0, 25, 50, 75, 150, 300)
        results = {}
        for lo, hi in zip(edges, (*edges[1:], np.inf)):
            mask = (distance >= lo) & (distance < hi)
            name = f"{lo}+" if np.isinf(hi) else f"{lo}-{hi}"
            results[name] = metrics(p[mask], y[mask])
        return results
    near = (first >= 0) & (first < 150)
    return dict(all=metrics(p, y), first_death=buckets(first), round_end=buckets(end),
                first_0_150=metrics(p[near], y[near]))


@torch.inference_mode()
def evaluate(data, paths, device, batch_size, folds, data_on="auto", *, sidecars=None, select=False):
    data = Path(data)
    manifest = json.loads((data / "manifest.json").read_text())
    if manifest["format"] in ("killfield-leaf-v2", "killfield-leaf-v3"):
        args = argparse.Namespace(data=data, models=paths, device=device, batch=batch_size, folds=folds,
                                  data_on=data_on, sidecars=sidecars, select=select)
        return evaluate_v2(args, manifest)
    models = {}
    for path in paths:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        if ck["manifest"] != manifest:
            raise ValueError(f"{path} used a different dataset")
        mode = ck["config"]["mode"]
        if mode in models:
            raise ValueError(f"Duplicate model {mode}")
        net = model_from_config(ck["config"], manifest)
        net.load_state_dict(ck["ema"])
        models[mode] = net.to(device).eval()
    preds = {name: [] for name in ("T0.5", *models)}
    meta = {k: [] for k in ("outcome", "round", "to_first", "to_end")}
    inputs = sorted(set().union(*(input_fields(m) for m in models)))
    fields = [*inputs, *meta, "teacher"]
    files = [s for s in manifest["shards"] if s["split"] == "holdout"]
    resident = load_resident(data, files, fields, device, data_on)
    for j, shard in enumerate(files):
        cols = resident[j] if resident is not None else read_shard(data / shard["file"], fields, "cpu")
        for k, parts in meta.items():
            a = cols[k].cpu().numpy()
            parts.append(a.ravel() if k == "outcome" else a.repeat(2))
        probs = cols["teacher"].cpu().numpy().astype(np.float64)
        preds["T0.5"].append(np.log(np.maximum(probs, np.finfo(float).tiny)).reshape(-1, 4))
        features = {k: cols[k] for k in inputs}
        shard_logits = {mode: [] for mode in models}
        for i in range(0, len(probs), batch_size):
            x = batch(features, slice(i, i+batch_size), device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                for mode, model in models.items():
                    shard_logits[mode].append(model(x)["outcome"])
        for mode, parts in shard_logits.items():
            preds[mode].append(torch.cat(parts).cpu().numpy().reshape(-1, 4))
    meta = {k: np.concatenate(parts) for k, parts in meta.items()}
    y, first, end = (meta[k] for k in ("outcome", "to_first", "to_end"))
    fold = folds_by_round(meta["round"], folds)
    results, gate = {}, {}
    for name, parts in preds.items():
        logits = np.concatenate(parts).astype(np.float64)
        raw = report(probabilities(logits), y, first, end)
        fitted = np.empty_like(logits)
        params = []
        for j in np.unique(fold):
            test = fold == j
            inv, shift = fit(logits[~test], y[~test])
            fitted[test] = probabilities(calibrated(logits[test], inv, shift))
            params.append(dict(fold=int(j), temperature=1/inv, win_logit_shift=shift))
        results[name] = dict(raw=raw, calibrated=report(fitted, y, first, end), fits=params)
        if name not in ("probe", "T0.5"):
            base = results["T0.5"]["raw"]["first_0_150"]["auc"]
            auc = raw["first_0_150"]["auc"]
            delta = None if auc is None or base is None else auc - base
            gate[name] = dict(raw_auc_gain=delta, passes=None if delta is None else delta >= .03)
    return dict(heldout_rounds=len(np.unique(meta["round"])), models=results, gate=gate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--device", default="cuda")
    add_data_on(p)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--sidecars")
    p.add_argument("--select", action="store_true", help="only score E3, E4b and E4 for input selection")
    args = p.parse_args()
    result = evaluate(args.data, args.models, torch.device(args.device), args.batch, args.folds, args.data_on,
                      sidecars=args.sidecars, select=args.select)
    print(json.dumps(result, indent=2, allow_nan=False))


BUCKETS = {"all": None, "0-25": (0,25), "25-50": (25,50), "50-75": (50,75),
           "75-150": (75,150), "0-150": (0,150), "150+": (150,np.inf), "0-75": (0,75)}


def binary_auc(score, positive):
    w = int(positive.sum())
    l = len(score)-w
    if not w or not l:
        return None
    return float((rankdata(score)[positive].sum() - w*(w+1)/2) / (w*l))


def slice_metrics(p, meta, teacher):
    y, t = meta["outcome"], meta["to_first"]
    warm = meta["temperature"] >= 1
    masks = dict(all=np.ones(len(y), bool), branch_end=meta["branch_end"].astype(bool),
                 clean=~meta["perturbed"].astype(bool), cold=~warm, warm=warm,
                 future_clean=meta["future_clean"], future_clean_warm=meta["future_clean"] & warm)
    masks.update(trap=meta["is_trap"], crossed=meta["crossed"])
    results = {}
    for name, rows in masks.items():
        results[name] = {}
        for bucket, bounds in BUCKETS.items():
            keep = rows & (y < 4)
            if name != "crossed":
                keep &= ~meta["sibling"]
            if bounds is not None:
                keep &= (t >= bounds[0]) & (t < bounds[1])
            pred, label = p[keep], y[keep]
            m = metrics(pred, label)
            m["dk_auc"] = binary_auc(pred[:, 2], label == 2)
            if name == "branch_end":
                a = pred[:, 0] - pred[:, 1]
                b = teacher[keep, 0] - teacher[keep, 1]
                m["pearson"] = (float(np.corrcoef(a,b)[0,1])
                                if len(a)>1 and np.ptp(a)>0 and np.ptp(b)>0 else None)
            results[name][bucket] = m
    return results


def gate_values(model):
    all_rows = model["slices"]["all"]
    branch = model["slices"]["branch_end"]["all"]
    pooled = model["pooled_calibration"]
    return {"auc_0_25": all_rows["0-25"]["auc"], "brier_0_25": all_rows["0-25"]["brier"],
            "auc_25_50": all_rows["25-50"]["auc"], "auc_50_75": all_rows["50-75"]["auc"],
            "auc_0_150": all_rows["0-150"]["auc"], "brier_0_150": all_rows["0-150"]["brier"],
            "dk_auc_0_75": all_rows["0-75"]["dk_auc"], "branch_r": branch["pearson"],
            "branch_auc": branch["auc"], "min_temperature": pooled["temperature"],
            "max_temperature": pooled["temperature"], "max_abs_shift": abs(pooled["shift"]),
            "nll_gap": abs(model["raw_nll"]-model["calibrated_nll"])}


# Gemini's absolute gate was set on v1 data, where T0.5 had 0.778 AUC at 0-150; T0.5 itself fails 0.763 on v2 data.
# The reviews of 2026-11-27 (GPT, Gemini): judge against the same-data teacher, one-sided (a leaf may beat it).
V1_ABSOLUTE = {"auc_0_25": .910, "brier_0_25": .395, "auc_25_50": .790, "auc_50_75": .738, "auc_0_150": .763,
               "brier_0_150": .542}
RELATIVE = {"auc_0_25": -.015, "auc_25_50": -.015, "auc_50_75": -.015, "auc_0_150": -.015,
            "brier_0_25": .026, "brier_0_150": .010, "dk_auc_0_75": -.020, "branch_auc": -.020}


def gate_v2(values, baseline):
    # Inclusive intervals except for the explicitly strict NLL criterion.
    bounds = {"branch_r": (.90,None), "min_temperature": (.95,None), "max_temperature": (None,1.05),
              "max_abs_shift": (None,.02), "nll_gap": (None,.003)}
    for key, tolerance in RELATIVE.items():
        ref = baseline[key]
        bounds[key] = (None,None) if ref is None else ((ref+tolerance, None) if tolerance < 0 else (None, ref+tolerance))
    report = {}
    for key, (lo, hi) in bounds.items():
        v, ref = values[key], baseline[key]
        ok = (v is not None and (lo is not None or hi is not None) and
              (lo is None or lo <= v) and (hi is None or (v < hi if key=="nll_gap" else v <= hi)))
        report[key] = dict(value=v, passes=bool(ok), low=lo, high=hi, teacher=ref,
                           v1_absolute=V1_ABSOLUTE.get(key),
                           low_minus_teacher=None if lo is None or ref is None else lo-ref,
                           high_minus_teacher=None if hi is None or ref is None else hi-ref)
    return report


@torch.inference_mode()
def model_logits(path, root, manifest, files, args):
    device = torch.device(args.device)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck["manifest"] != manifest or not ck["complete"]:
        raise ValueError(f"Incompatible or incomplete checkpoint {path}")
    cfg = ck["config"]
    net = model_from_config(cfg, manifest)
    net.load_state_dict(ck["ema"])
    net = net.to(device).eval()
    views = ShardViews(root, files, cfg["mode"], cfg["inputs"], [], device, args.data_on)
    parts = []
    for j, n in enumerate(views.lengths):
        cols = views[j]
        for i in range(0, n, args.batch):
            x = batch(cols, slice(i,i+args.batch), device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
                parts.append(net(x)["outcome"].cpu().numpy().reshape(-1,4))
    return np.concatenate(parts).astype(np.float64), net.cost(), cfg["inputs"]


def pooled_calibration(logits, y, rounds, weights):
    """Cluster-score bootstrap around the pooled symmetric calibration fit."""
    params = fit_symmetric(logits, y, weights)
    inv, shift = 1/params["temperature"], params["shift"]
    p = probabilities(shifted(logits, inv, shift))
    classes = (np.arange(4) >= 2).astype(float)
    centered = np.stack((logits - (p*logits).sum(1, keepdims=True),
                         classes - p[:, 2:].sum(1, keepdims=True)), -1)
    info = np.einsum("ic,icj,ick->jk", p*weights[:,None], centered, centered)
    groups, index = np.unique(rounds, return_inverse=True)
    scores = np.zeros((len(groups), 2))
    np.add.at(scores, index, weights[:,None]*centered[np.arange(len(y)), y])
    if np.linalg.matrix_rank(info) < 2 or len(groups) < 2:
        return dict(**params, ci95=None)
    influence = (scores - scores.mean(0)) @ np.linalg.inv(info)
    rng = np.random.default_rng(738)
    draws = np.array([influence[rng.integers(len(groups), size=len(groups))].sum(0) for _ in range(500)])
    draws += [inv, shift]
    draws[:, 0] = 1/draws[:, 0].clip(.05, 20)
    draws[:, 1] = draws[:, 1].clip(-10., 10.)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return dict(**params, ci95=dict(temperature=[lo[0], hi[0]], shift=[lo[1], hi[1]]))


def row_strategy(matrix):
    """Maximize the guaranteed payoff against all pure column replies."""
    n, m = matrix.shape
    problem = linprog([0.]*n + [-1.], A_ub=np.column_stack((-matrix.T, np.ones(m))), b_ub=np.zeros(m),
                      A_eq=[[*np.ones(n), 0.]], b_eq=[1.], bounds=[(0, 1)]*n + [(None, None)], method="highs")
    if not problem.success:
        raise RuntimeError(problem.message)
    return problem.x[:-1], problem.x[-1]


def family_scores(leaf, ref):
    i, j = np.triu_indices(leaf.size, 1)
    truth = np.sign(ref.ravel()[i] - ref.ravel()[j])
    rank = np.sign(leaf.ravel()[i] - leaf.ravel()[j])
    comparable = truth != 0
    agree = ((1 + rank[comparable]*truth[comparable])/2).mean() if comparable.any() else None
    row, _ = row_strategy(leaf)
    col, _ = row_strategy(-leaf.T)
    _, optimal = row_strategy(ref)
    return dict(agreement=agree, row_regret=max(0., optimal-(row@ref).min()),
                column_regret=max(0., (ref@col).max()-optimal))


def utility(p, frame):
    return p[:, 0]-p[:, 1]-.15*p[:, 2]-.5*np.clip((frame-400)/400, 0, 1)*p[:, 3]


def sibling_report(logits, teacher_logits, meta, calibration, expected_side=None):
    # One matrix has one utility convention (physical seat zero) and one reference per child.
    m = {k: v[::2] for k, v in meta.items()}
    idx = np.flatnonzero(m["sibling"])
    if not len(idx):
        return {}
    leaf = utility(probabilities(logits[::2]), m["frame"])
    z = teacher_logits[::2]
    if calibration:
        z = shifted(z, 1/calibration["temperature"], calibration["shift"])
    teacher = utility(probabilities(z), m["frame"])
    groups = {}
    for i in idx:
        key = (m["round"][i], m["parent_frame"][i], m["depth"][i])
        groups.setdefault(key, []).append(i)
    samples = {}
    for (_, _, depth), children in groups.items():
        g = np.array(children)
        a, b = m["action0"][g], m["action1"][g]
        order = g[np.lexsort((b, a))]
        shape = len(np.unique(a)), len(np.unique(b))
        if ((expected_side is not None and shape != (expected_side, expected_side))
                or np.prod(shape) != len(g) or len(set(zip(a,b))) != len(g)):
            raise ValueError("Incomplete or duplicate sibling matrix")
        mat = leaf[order].reshape(shape)
        refs = {"teacher": teacher[order]}
        y = m["outcome"][order]
        if (y < 4).all():
            refs["settled"] = utility(np.eye(4)[y], m["frame"][order])
        elif (y < 4).any():
            raise ValueError("Partial settled reference matrix")
        slices = ["all", f"depth_{depth}", "all_children_live" if m["live"][g].all() else "death_in_prefix"]
        if m["is_trap"][g[0]]:
            slices.append("trap")
        if m["crossed"][g].any():
            slices.append("crossed")
        for reference, value in refs.items():
            scores = family_scores(mat, value.reshape(shape))
            for name in slices:
                samples.setdefault(f"{reference}/{name}", []).append((m["source"][g[0]], scores))
    out = {}
    for name, families in samples.items():
        ids, inverse = np.unique([r for r, _ in families], return_inverse=True)
        out[name] = dict(families=len(families), source_rounds=len(ids))
        for field in families[0][1]:
            values = np.array([s[field] for _, s in families], dtype=float)
            counts = np.bincount(inverse, np.isfinite(values), minlength=len(ids))
            sums = np.bincount(inverse, np.nan_to_num(values), minlength=len(ids))
            rng = np.random.default_rng(733)
            draws = []
            for _ in range(500):
                take = rng.integers(len(ids), size=len(ids))
                n = counts[take].sum()
                if n:
                    draws.append(sums[take].sum()/n)
            out[name][field] = dict(mean=float(sums.sum()/counts.sum()) if counts.any() else None,
                                    ci95=np.quantile(draws, [.025,.975]).tolist() if draws and len(ids)>1 else None)
    return out


def evaluate_v2(args, manifest):
    import sys
    root = Path(args.data)
    split = "train" if args.select else "holdout"
    files = [s for s in manifest["shards"] if s["split"]==split]
    rows = row_metadata(root, files)
    meta = {k: [] for k in ("round", "outcome", "to_first", "temperature", "perturbed", "branch_end", "frame",
                            "source", "sibling", "live", "future_clean", "is_trap", "crossed", "depth", "sampling_weight",
                            "parent_frame", "action0", "action1")}
    teacher_parts, probe_parts = [], []
    if args.sidecars and not args.select:
        record = json.loads((Path(args.sidecars)/"index.json").read_text())
        if record["manifest"] != manifest:
            raise ValueError("Probe trained on a different dataset")
    for shard, row in zip(files, rows):
        with np.load(root/shard["file"]) as src:
            n = len(row["round"])
            for key in meta:
                if key in row:
                    a = row[key]
                elif key.startswith("action"):
                    a = src["action_pair"][:, int(key[-1])] if row["sibling"][0] else np.full(n, -1)
                elif key in src:
                    a = src[key]
                else:
                    a = np.full(n, 1 if key=="sampling_weight" else False)
                meta[key].append(a.ravel() if key=="outcome" else a.repeat(2))
            teacher_parts.append(src["teacher_logits"].reshape(-1,4))
            if args.sidecars and not args.select:
                with np.load(sidecar_path(args.sidecars, shard)) as side:
                    if (side["source_sha256"].item()!=shard["sha256"] or side["weights"].tolist()!=record["weights"]
                            or np.any(side["train_parity"]==row["source"]%2)):
                        raise ValueError("Invalid out-of-fold probe predictions")
                    p = side["outcome"].reshape(-1,4).astype(np.float64)
                    probe_parts.append(np.log(np.maximum(p,np.finfo(float).tiny)))
    meta = {k: np.concatenate(v) for k,v in meta.items()}
    teacher_logits = np.concatenate(teacher_parts).astype(np.float64)
    teacher = probabilities(teacher_logits)
    labels = meta["outcome"]
    if args.select:
        near = (meta["to_first"] >= 0) & (meta["to_first"] < 25)
        scores = {}
        for path in args.models:
            ck = torch.load(path, map_location="cpu", weights_only=True)
            cfg = ck["config"]
            if "validation" not in cfg:
                raise ValueError("Validation selection requires models fitted on the new split")
            _, valid = partition(rows, cfg["validation"])
            test = near & np.concatenate(valid).repeat(2) & ~meta["sibling"] & meta["future_clean"]
            logits, _, inputs = model_logits(path, root, manifest, files, args)
            scores[inputs] = metrics(probabilities(logits[test]), labels[test])["auc"]
        if not {"r1234","r12345"} <= set(scores) or None in scores.values():
            raise ValueError("Selection needs E3/E4 and held-out wins and losses at 0-25")
        # Cheapest first; a costlier set must earn its WASM time (Gemini, 2026-11-27): the straight shot over
        # rank 4 by 0.002, three shots over the straight shot by 0.003, three shots over rank 4 by 0.004.
        best = "r1234"
        if scores.get("r1234s0") is not None and scores["r1234s0"] >= scores["r1234"] + .002:
            best = "r1234s0"
        need = .003 if best == "r1234s0" else .004
        if scores["r12345"] >= scores[best] + need:
            best = "r12345"
        return dict(criterion="validation 0-25 raw AUC, cost-justified margins 0.002 / 0.003 / 0.004",
                    scores=scores, inputs=best)
    natural = ~meta["sibling"] & (labels < 4)
    group, y, weight = meta["source"][natural], labels[natural], meta["sampling_weight"][natural]
    folds = folds_by_round(group, args.folds)
    results, gates = {}, {}

    def evaluate_one(name, logits, cost, inputs, calibration=None):
        p = probabilities(logits)
        z = logits[natural]
        fitted = np.empty_like(z)
        params = []
        for fold in np.unique(folds):
            test = folds == fold
            fit = fit_symmetric(z[~test], y[~test], weight[~test])
            fitted[test] = probabilities(shifted(z[test], 1/fit["temperature"], fit["shift"]))
            params.append(dict(fold=int(fold), **fit))
        def weighted_nll(prob):
            return float(np.average(-np.log(prob[np.arange(len(y)), y].clip(1e-300)), weights=weight))
        result = dict(slices=slice_metrics(p, meta, teacher), fits=params, inputs=inputs, **cost,
                      pooled_calibration=pooled_calibration(z, y, group, weight),
                      siblings=(sibling_report(logits, teacher_logits, meta, calibration,
                                               manifest.get("config", {}).get("matrix_side")) if name!="T0.5" else {}),
                      raw_nll=weighted_nll(p[natural]), calibrated_nll=weighted_nll(fitted))
        results[name] = result
        values = gate_values(result)
        checks = gate_v2(values, gate_values(results["T0.5"]))
        gates[name] = dict(passes=all(v["passes"] for v in checks.values()), criteria=checks)
        print(name, " ".join(f"{k}={'PASS' if v['passes'] else 'FAIL'}" for k,v in checks.items()), file=sys.stderr)

    evaluate_one("T0.5", teacher_logits, manifest["teacher_cost"], "public teacher head")
    width = manifest["teacher_width"]
    if probe_parts:
        evaluate_one("probe", np.concatenate(probe_parts), dict(parameters=(width+1)*12, macs=2*width*12),
                     "opposite-parity public trunk")
    for path in args.models:
        name = Path(path).stem
        if name in results:
            raise ValueError(f"Duplicate model {name}")
        logits, cost, inputs = model_logits(path, root, manifest, files, args)
        calibration = torch.load(path, map_location="cpu", weights_only=True).get("calibration")
        evaluate_one(name, logits, cost, inputs, calibration)
    return dict(heldout_rounds=len(np.unique(meta["round"])), source_rounds=len(np.unique(group)),
                legacy_clean_pairs=sum(len(r["round"]) for r in rows if r["legacy"]), models=results, gate=gates)


if __name__ == "__main__":
    main()
