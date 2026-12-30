"""Replay fixed 21-, 71- and 72-input ensembles on S and T from their stored matrices."""
import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from replay_s import FOLDER, FrozenRFFEnsemble, matrices
from verify_cohort_s import HISTORY, IDS, PREDICTIONS, bootstrap, observed, read_csv

DATA = FOLDER.parent
HERE = DATA / "peak_current"
CONTROL = "matched_revised71"
METHODS = ("original21", "tuned5060", "directional72", "adjacent71", CONTROL)
INPUT_HASH = "63ffc089a8fa53870e9ca1bfcaa6724d7334df2f1c935fd26c61309257b39299"


def designs():
    with np.load(FOLDER / "fit_inputs.npz", allow_pickle=False) as cache:
        train = matrices(cache, "train")
        stest = matrices(cache, "test")
        y = cache["train_y"]
        if cache["ids"].tolist() != IDS:
            raise ValueError("S identity order")
        hashes = cache["fields_sha256"].tolist()
    if y.shape != (5060, 2) or not np.isfinite(y).all() or len(set(hashes)) != 2048:
        raise ValueError("Invalid training responses or repeated S identifiers")
    tfile = HERE / "T_inputs.npz"
    if hashlib.sha256(tfile.read_bytes()).hexdigest() != INPUT_HASH:
        raise ValueError("Unexpected T design archive")
    with np.load(tfile, allow_pickle=False) as c:
        ttest = {CONTROL:c["x"], "adjacent71":c["a"], "directional72":c["b"],
                 "original21":c["b"][:,:21]}
    for design in (train, stest, ttest):
        design["tuned5060"] = design[CONTROL][:,:21]
        for key in METHODS:
            if not np.isfinite(design[key]).all():
                raise ValueError("Nonfinite inputs for " + key)
        np.testing.assert_array_equal(design["original21"],design["tuned5060"][:len(design["original21"])])
        np.testing.assert_array_equal(np.flatnonzero((design["adjacent71"] != design[CONTROL]).any(0)),
                                      [56,57,58,59])
    x = np.concatenate([d["tuned5060"] for d in (train,stest,ttest)])
    if len(np.unique(x,axis=0)) != len(x):
        raise ValueError("Repeated 21-input rows in the fitting and evaluation sets")
    return train, y, {"S":stest,"T":ttest}, hashes


@torch.no_grad()
def refit(train, y, tests):
    """Fit once per method. Neither S nor T response enters the fitting procedure."""
    result = {"S":{}, "T":{}}
    for key in METHODS:
        x = train[key]
        gamma, ridge = (1e-7, 5e-5) if x.shape[1]==71 else (0.001,0.1)
        if key == "tuned5060":
            gamma, ridge = 0.003, 0.5
        fit = FrozenRFFEnsemble(x, y[:len(x)], members=12, features=96,
                                gamma=gamma, ridge=ridge, seed=2646).eval()
        for cohort, design in tests.items():
            mu = fit(torch.as_tensor(design[key], dtype=torch.float32))[0]
            result[cohort][key] = mu.double().numpy()
    return result


def records(group, hashes, design):
    if group == "S":
        _, rows = read_csv(FOLDER/"predictions.csv", PREDICTIONS)
        ids = [r[0] for r in rows]
        if ids != IDS or [r[1] for r in rows] != hashes:
            raise ValueError("S design and prediction order differ")
        y = observed(read_csv(FOLDER/"S_history.csv", HISTORY)[1])
        forecasts = {key:np.asarray([[r[PREDICTIONS.index(key+suffix)]
                        for suffix in ("_J_A_cm2","_I_K_s")] for r in rows],float)
                     for key in METHODS if key != "tuned5060"}
    else:
        with np.load(DATA/"transfer/T.npz", allow_pickle=False) as a:
            ids = a["ids"].tolist()
            if ids != [f"T{i:04}" for i in range(1,2049)] or set(hashes) & set(a["stack_sha256"].tolist()):
                raise ValueError("T identities or stack overlap")
            np.testing.assert_array_equal(design["original21"],a["x21"])
            y = observed([[i,*v] for i,h in zip(ids,a["history"],strict=True) for v in h],ids)
            np.testing.assert_allclose(y,a["observed"],atol=1e-9,rtol=1e-10)
            forecasts = dict(zip(a["methods"].tolist(),a["forecast"].transpose(1,0,2),strict=True))
    with (DATA/"transfer/case_scores.csv").open(encoding="utf8") as f:
        ref = [r for r in csv.DictReader(f) if r["group"]==group and r["fit"]=="tuned5060"]
    if [r["id"] for r in ref] != ids:
        raise ValueError("Unmatched 21-input control IDs")
    np.testing.assert_allclose(y,np.array([[r["FE_J"],r["FE_I"]] for r in ref],float),rtol=1e-9)
    forecasts["tuned5060"] = np.array([[r["J"],r["I"]] for r in ref],float)
    return ids, y, forecasts


def rank(v):
    """Highest first, preserving the original ID order in a tie."""
    return np.argsort(np.argsort(-np.asarray(v),kind="stable")) + 1


def summarize(y,p):
    y,p = np.asarray(y,float),np.asarray(p,float)
    if y.ndim != 2 or y.shape[1] != 2 or p.shape != y.shape or len(y)<2:
        raise ValueError("Expected paired responses")
    if not np.isfinite([y,p]).all() or (y <= 0).any() or np.any(np.ptp(y,axis=0)==0):
        raise ValueError("Invalid endpoints")
    r2 = 1 - ((p-y)**2).sum(0)/((y-y.mean(0))**2).sum(0)
    j,q = y[:,0],p[:,0]
    k,d = math.ceil(len(j)/100),math.ceil(len(j)/10)
    r,s = rank(j),rank(q)
    tail = r<=k
    return dict(n=len(j),R2_J=r2[0],R2_I=r2[1],MAE_J_A_cm2=np.mean(abs(q-j)),
                top1_n=k,top1_hits=int(sum(tail & (s<=k))),
                top10_n=d,top10_hits=int(sum((r<=d)&(s<=d))),
                top1_in_predicted_top10=int(sum(tail & (s<=d))),
                top1_underpredicted=int(sum(q[tail]<j[tail])),
                top1_MAE_A_cm2=np.mean(abs(q[tail]-j[tail])),
                median_top1_relative_error=np.median((q[tail]-j[tail])/j[tail]),
                max_J_A_cm2=j.max(),predicted_at_max_A_cm2=q[j.argmax()])


def paired_current(group, y, preds):
    """Compare errors on the same cases for fits using the same 5,060 training pairs."""
    j = y[:, 0]
    baseline = abs(preds["tuned5060"][:, 0] - j)
    delta = baseline - abs(preds[CONTROL][:, 0] - j)
    rng = np.random.default_rng(49491)
    draws = [delta[rng.integers(0, len(j), size=(250, len(j)))].mean(axis=1)
             for _ in range(40)]
    lo, hi = np.quantile(np.concatenate(draws), [.025, .975])
    return dict(group=group, reference="tuned5060", comparison=CONTROL, n=len(j),
                reduction_MAE_A_cm2=delta.mean(), p025=lo, p975=hi,
                smaller_error=int(sum(delta > 0)), tied=int(sum(delta == 0)),
                larger_error=int(sum(delta < 0)))


def compute():
    torch.set_num_threads(1)
    train, yfit, tests, hashes = designs()
    replay = refit(train,yfit,tests)
    stats, cases, paired = [], [], []
    for group in ("S","T"):
        ids,y,preds = records(group,hashes,tests[group])
        current = y[:,0]
        fe_rank = rank(current)
        ranks = {k:rank(preds[k][:,0]) for k in METHODS}
        for key in METHODS:
            p = preds[key]
            np.testing.assert_allclose(replay[group][key],p,atol=.012,rtol=.0002,err_msg=group+key)
            metrics = summarize(y,p)
            summary = dict(group=group,fit=key,n_fit=len(train[key]),**metrics)
            stats.append(summary)
            print(group,key,'R2(J)',round(metrics['R2_J'],4),'top 1% hits',metrics['top1_hits'],
                  'top 10% hits',metrics['top10_hits'])
            if key == CONTROL:
                ci = bootstrap(y,p)[:,0]
                print('  Conditional 95% case bootstrap interval',ci)
                expected = [.38701094,.81413303] if group=="S" else [.04274213,.52575436]
                np.testing.assert_allclose(ci,expected,rtol=1e-6,atol=1e-7)
        paired.append(paired_current(group, y, preds))
        for i,name in enumerate(ids):
            row=dict(group=group,id=name,FE_J_A_cm2=current[i],FE_rank=int(fe_rank[i]))
            for key in METHODS:
                row[key+"_J_A_cm2"]=preds[key][i,0]
                row[key+"_rank"]=int(ranks[key][i])
            cases.append(row)
    return {"scores.csv":stats,"case_ranks.csv":cases,"paired_errors.csv":paired}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,help="Write fresh copies in a new directory outside data/")
    out = cli.parse_args().out
    if out:
        if out.resolve().is_relative_to(DATA.resolve()):
            cli.error("Choose a directory outside data/")
        out.mkdir(parents=True,exist_ok=False)
    for name,rows in compute().items():
        if out:
            with (out/name).open("x",encoding="utf8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
        else:
            with (HERE/name).open(encoding="utf8",newline="") as f:
                reader=csv.DictReader(f)
                if reader.fieldnames != list(rows[0]):
                    raise ValueError("Unexpected table columns")
                saved=list(reader)
            for key,val in rows[0].items():
                if isinstance(val,str):
                    if [r[key] for r in saved] != [r[key] for r in rows]:
                        raise ValueError("Row labels differ")
                else:
                    np.testing.assert_allclose([float(r[key]) for r in saved],
                                               [r[key] for r in rows],rtol=1e-9,atol=1e-9)
    print("S and T replay complete for five fits and 4,096 assemblies.")


if __name__=="__main__":
    main()
