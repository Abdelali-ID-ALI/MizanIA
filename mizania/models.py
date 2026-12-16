"""Daily plan features and two independently calibrated CPU detectors."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as skops
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import IsolationForest

from .detect import Alert

FEATURES = ("reject_rate","duplicate_rate","completeness","revenue_gap_ratio",
            "usage_blocks_per_event","mean_bill_cents","mean_lag_days","volume_change")
FLOORS = [.005,.005,.005,.02,.2,2,.02,.1]


def features(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["day"],r["plan_id"]].append(r)
    rows = []
    for (day, plan), group in sorted(groups.items()):
        valid = [r for r in group if r["expected"] is not None]
        total = sum(r["expected"] for r in valid)
        billed = sum(r["billed"] for r in valid)
        count = len(valid)
        rows.append(dict(day=day,plan_id=plan,events=len(group),
                         reject_rate=sum(r["rejected"] for r in group)/len(group),
                         duplicate_rate=sum(r["bills"]>1 for r in valid)/max(1,count),
                         completeness=sum(r["bills"]>0 for r in valid)/max(1,count),
                         revenue_gap_ratio=(billed-total)/max(1,total),
                         usage_blocks_per_event=sum(r["units"]/r["block"] for r in valid)/max(1,count),
                         mean_bill_cents=billed/max(1,sum(r["bills"] for r in valid)),
                         mean_lag_days=sum(r["lag"] for r in valid)/max(1,count)))
    frame = pd.DataFrame(rows)
    prior = frame.groupby("plan_id")["events"].transform(lambda col:col.shift().rolling(7,min_periods=1).median())
    frame["volume_change"] = ((frame["events"]-prior)/prior).fillna(0)
    return frame


def score_values(frame, meta, method, forest=None):
    x = frame[list(FEATURES)].to_numpy(dtype=float)
    z = np.abs(x-np.asarray(meta["center"]))/np.asarray(meta["scale"])
    values = z.max(axis=1) if method == "mad" else -forest.score_samples(x)
    return values,z


def train(frame, cfg, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fit_cutoff = cfg.train_days-cfg.grace_days
    cal_cutoff = cfg.test_start-cfg.grace_days
    fit = frame.loc[frame.day < fit_cutoff,list(FEATURES)].to_numpy(dtype=float)
    cal_mask = (frame.day >= cfg.train_days) & (frame.day < cal_cutoff)
    cal = frame.loc[cal_mask]
    if len(fit) < 30 or len(cal) < 20:
        raise ValueError("Need at least 30 training rows and 20 calibration rows")
    center = np.median(fit,axis=0)
    estimator = IsolationForest(n_estimators=96,max_samples=min(256,len(fit)),random_state=cfg.seed,n_jobs=1)
    estimator.fit(fit)
    meta = {"features":list(FEATURES),"center":center.tolist(),
            "scale":np.maximum(FLOORS,1.4826*np.median(np.abs(fit-center),axis=0)).tolist(),
            "parameters":estimator.get_params(),"sklearn":sklearn_version,"quantile":.98,
            "partitions":{"train":[0,fit_cutoff],"calibration":[cfg.train_days,cal_cutoff],
                          "test":[cfg.test_start,cfg.days]},
            "matrix_rows":{"train":len(fit),"calibration":len(cal),"test":int((frame.day>=cfg.test_start).sum())}}
    meta["thresholds"] = {method:float(np.quantile(score_values(cal,meta,method,estimator)[0],.98,method="higher"))
                          for method in ("mad","iforest")}
    skops.dump(estimator,folder/"isolation.skops")
    meta["model_sha256"] = hashlib.sha256((folder/"isolation.skops").read_bytes()).hexdigest()
    (folder/"model.json").write_text(json.dumps(meta,indent=2)+"\n")


def score_test(frame, folder, grace, method):
    folder = Path(folder)
    meta = json.loads((folder/"model.json").read_text())
    if tuple(meta["features"]) != FEATURES or meta["sklearn"] != sklearn_version:
        raise ValueError("Model feature schema or scikit-learn version mismatch")
    if method not in ("mad","iforest"):
        raise ValueError("Unknown aggregate detector")
    forest = None
    if method == "iforest":
        artifact = (folder/"isolation.skops").read_bytes()
        if hashlib.sha256(artifact).hexdigest() != meta["model_sha256"]:
            raise ValueError("Model checksum mismatch")
        forest = skops.loads(artifact,trusted=["sklearn.tree._tree.Tree"])
    start,end = meta["partitions"]["test"]
    test = frame.loc[frame.day.between(start,end-1)]
    values,z = score_values(test,meta,method,forest)
    threshold = meta["thresholds"][method]
    alerts, results = [], []
    for row,score,indicators in zip(test.itertuples(index=False),values,z):
        day,plan = int(row.day),int(row.plan_id)
        results.append({"day":day,"plan_id":plan,"score":float(score),"threshold":threshold})
        if score > threshold:
            top = np.argsort(-indicators,kind="stable")[:3]
            details = {FEATURES[i]:{"value":float(getattr(row,FEATURES[i])),
                                   "deviation":float(indicators[i])} for i in top}
            alerts.append(Alert(method,"daily_plan","pipeline",day,day+grace,plan,None,2,None,
                                {"score":float(score),"threshold":threshold,"indicators":details}))
    return alerts,results
