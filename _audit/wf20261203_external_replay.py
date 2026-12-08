"""Reconstruct WF08 physical errors on the original external partitions; retain each prediction."""
import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

from _audit.wf20261201_03_risk_ablation_full import publish
from _audit.wf20261202_08_external_absolute import DATA, eval_fold, load_timber, load_wheat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/workflow/codex/outbox/WF-20261203-02-external-replay.json"
ARCHIVE = ROOT / "_audit/res_prospective_blind_2026_12_02.json"
PREREG = ROOT / "_audit/prereg_prospective_2026_12_02.json"
METHODS = ("grid8", "di_pls", "coral_full", "v1", "v2")


def partitions(n, m, seed, paired):
    if paired:
        perm = np.random.default_rng(seed).permutation(n)
        for k, ev in enumerate(np.array_split(perm, 5)):
            cal = np.setdiff1d(perm, ev)
            pool = np.random.default_rng(seed + k).permutation(cal)[:max(20, len(cal) // 2)]
            yield cal, pool, ev
    else:
        for k in range(5):
            perm = np.random.default_rng(seed + k).permutation(m)
            yield np.arange(n), perm[:m // 2], perm[m // 2:]


def metrics(pred, truth):
    errors = pred - truth
    rmsep = float(np.sqrt(np.mean(errors**2)))
    ss = float(np.sum((truth - truth.mean())**2))
    return dict(rmsep=rmsep, bias=float(np.mean(errors)), r2=1-float(errors @ errors)/ss if ss else None,
                rpd=float(truth.std(ddof=1))/rmsep if rmsep else None,
                true_min=float(truth.min()), true_max=float(truth.max()), pred_min=float(pred.min()),
                pred_max=float(pred.max()), outside=int(np.sum((pred < truth.min()) | (pred > truth.max()))))


def replay(name, source, target, seed, paired, mode, archived):
    xs, ys, ids, cens_s = source
    xt, yt, idt, cens_t = target
    folds = []
    for i, (cal, pool, ev) in enumerate(partitions(len(ys), len(yt), seed, paired)):
        if mode == "drop":
            cal, ev = cal[~cens_s[cal]], ev[~cens_t[ev]]
        cal_ids, pool_ids, ev_ids = ids[cal], idt[pool], idt[ev]
        if set(ev_ids) & (set(pool_ids) | set(cal_ids)):
            raise ValueError(f"{name} {i}: evaluation specimen overlaps calibration/adaptation")
        rec = eval_fold(xs[cal], ys[cal], xt[pool], xt[ev], yt[ev])
        truth = yt[ev].ravel()
        inverse = np.expm1 if "Wheat" in name else np.asarray
        r = archived["repeats"][i]
        if mode == "half" and [len(cal), len(pool), len(ev)] != [r[k] for k in ("n_cal","n_pool","n_eval")]:
            raise ValueError(f"{name} {i}: archived sizes differ")
        row = {"fold": i, "cal_ids": cal_ids.tolist(), "pool_ids": pool_ids.tolist(),
               "eval_ids": ev_ids.tolist(), "y_model_scale": truth.tolist(),
               "source_mean": rec["_mu"], "source_sd": rec["_sd"], "methods": {}}
        for method in METHODS:
            p = rec[method]
            if mode == "half":
                if not np.isclose(p["rmsep_std"], r[method], atol=1e-8, rtol=1e-8):
                    raise ValueError(f"{name} fold {i} {method}: {p['rmsep_std']} vs archived {r[method]}")
                if method in ("v1", "v2") and (p["op"] != r[method+"_op"] or p["tc"] != r[method+"_tc"]):
                    raise ValueError(f"{name} fold {i} {method}: archived winner differs")
            model_pred = np.asarray(p["pred_std"]) * rec["_sd"] + rec["_mu"]
            row["methods"][method] = {"pred_std": p["pred_std"], "rmsep_std": p["rmsep_std"],
                                      "operator": p["op"], "tc": p["tc"],
                                      **metrics(inverse(model_pred), inverse(truth))}
        folds.append(row)
    summary = {}
    for method in METHODS:
        records = [fold["methods"][method] for fold in folds]
        n = np.array([len(fold["eval_ids"]) for fold in folds])
        rm = np.array([rec["rmsep"] for rec in records])
        summary[method] = {key:float(np.mean([rec[key] for rec in records]))
                           for key in ("rmsep","bias","r2","rpd","rmsep_std")}
        summary[method].update(fold_sd=float(rm.std(ddof=1)), pooled_rmsep=float(np.sqrt(np.average(rm**2,weights=n))),
                               outside=sum(rec["outside"] for rec in records), evaluation_appearances=int(n.sum()))
    return {"folds":folds, "fold_means":summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUT, type=Path, help="New path for the immutable replay")
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"output exists; supply a new --output path: {output}")
    doc = json.loads(ARCHIVE.read_bytes())
    prereg = json.loads(PREREG.read_bytes())
    if (hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != "ab8ea0a1cb940db0e589f836a92975f1da5f5b2eb6a36e8a85a0f7f269a82dd1"
            or hashlib.sha256(PREREG.read_bytes()).hexdigest() != doc["prereg_sha256"]):
        raise ValueError("External archive or registration checksum differs")
    for path, expected in prereg["code_sha256"].items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen code differs: {path}")
    seeds = {t["name"]:t["seed"] for t in prereg["tasks"]}
    wheat = load_wheat("half")
    si, sm = wheat["intact"], wheat["milled"]
    mapping = {s:i for i,s in enumerate(sm["ids"])}
    if (len(mapping) != len(sm["ids"]) or len(set(si["ids"]))!=len(si["ids"])
            or set(si["ids"]) != set(sm["ids"])):
        raise ValueError("Wheat physical IDs must match one-to-one")
    positions = [mapping[s] for s in si["ids"]]
    for key in ("raw", "censored", "countries"):
        np.testing.assert_array_equal(si[key], sm[key][positions])
    ids, country, cens = si["ids"], si["countries"], si["censored"]
    out = {"prereg_sha256":doc["prereg_sha256"],"code_sha256":prereg["code_sha256"],
           "protocol":"Frozen base folds. Complete cases remove censored calibration and evaluation labels "
                      "within original partitions and retain the same unlabeled adaptation spectra.",
           "tasks":{}, "selection_frequency_wheat_v2":{}}
    for mode in ("half","rms","drop"):
        raw = si["raw"].copy()
        if mode == "rms":
            raw[cens] *= 2 / np.sqrt(2)
        y = np.log1p(raw)[:,None]
        i = (si["X"], y, ids, cens)
        m = (sm["X"][positions], y, ids, cens)
        for name, source, target, paired in (
            ("P1_WheatDON_Milled_to_Intact",m,i,True), ("P2_WheatDON_Intact_to_Milled",i,m,True),
            ("P3_WheatDON_Austria_to_France_Intact",tuple(a[country=="Austria"] for a in i),
             tuple(a[country=="France"] for a in i),False)):
            out["tasks"].setdefault(name,{})[mode] = replay(name,source,target,seeds[name],paired,mode,doc["tasks"][name])
            print(mode, name, "done", flush=True)
    tb = load_timber()
    physical = pd.read_csv(DATA/"z4736103_timber_micronir"/"reference data.txt",
                           sep="\t",decimal=",",encoding="latin1").sort_values("spiecimen code")
    board_ids = physical["spiecimen code"].astype(str).to_numpy()
    np.testing.assert_array_equal(physical["density (kg/m³)"].to_numpy(),tb["dens"].ravel())
    np.testing.assert_array_equal(physical["test type"].to_numpy(),tb["groups"])
    if len(set(board_ids)) != len(board_ids):
        raise ValueError("Duplicate timber specimens")
    standard = np.isin(tb["groups"],["I","II","III"])
    data = (tb["X"],tb["dens"],board_ids,np.zeros(len(board_ids),dtype=bool))
    name = "P6_Timber_Std_to_Mod_Density"
    out["tasks"][name] = {"half":replay(name,tuple(a[standard] for a in data),tuple(a[~standard] for a in data),
                                        seeds[name],False,"half",doc["tasks"][name])}
    out["selection_frequency_wheat_v2"] = dict(Counter(f["methods"]["v2"]["operator"] for name,row in out["tasks"].items()
                                                        if "Wheat" in name for f in row["half"]["folds"]))
    publish(output, out)
    print(output, flush=True)


if __name__ == "__main__":
    main()
