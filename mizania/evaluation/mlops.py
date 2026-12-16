"""Local versioned Isolation Forest registry and drift checks."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as skops
from scipy.stats import ks_2samp

from gate0.tracking import configure, mlflow
from mizania.cli import benchmark, generate, load_config
from mizania.data import Config
from mizania.detect import observations
from mizania.models import FEATURES, features, score_test, score_values, train
from .fixtures import digest
from .worker import save

MODEL_NAME="mizania-isolation-forest"
FEATURE_VERSION="daily-plan-v1"
KS_THRESHOLD=.20


def distribution(values):
    return {"n":len(values),"p05":float(np.quantile(values,.05)),"median":float(np.median(values)),
            "p95":float(np.quantile(values,.95))}


def score_partition(frame, model, partition):
    meta=json.loads((model/"model.json").read_text())
    artifact=(model/"isolation.skops").read_bytes()
    if digest(model/"isolation.skops")!=meta["model_sha256"]:
        raise ValueError("Model checksum mismatch")
    est=skops.loads(artifact,trusted=["sklearn.tree._tree.Tree"])
    start,end=meta["partitions"][partition]
    cohort=frame[(frame.day>=start)&(frame.day<end)]
    if cohort.empty:
        raise ValueError(f"No feature rows for {partition}")
    scores=score_values(cohort,meta,"iforest",est)[0]
    return cohort,scores,meta["thresholds"]["iforest"]


def drift(frame, model):
    holdout,test_scores,threshold=score_partition(frame,model,"test")
    reference=json.loads((model/"monitor-reference.json").read_text())
    baseline=reference["features"]
    base_scores=np.array(reference["scores"])
    columns={name:ks_2samp(baseline[name],holdout[name]).statistic for name in FEATURES}
    distance=float(ks_2samp(base_scores,test_scores).statistic)
    return {
        "schema_version":FEATURE_VERSION,"method":"Two-sample empirical KS distance",
        "flag_at":KS_THRESHOLD,
        "features":{k:{"distance":float(v),"flag":bool(v>=KS_THRESHOLD)} for k,v in columns.items()},
        "scores":{"distance":distance,"flag":distance>=KS_THRESHOLD,"calibration":distribution(base_scores),
                  "test":distribution(test_scores),"threshold":threshold,
                  "calibration_alert_rate":float(np.mean(base_scores>threshold)),
                  "test_alert_rate":float(np.mean(test_scores>threshold))}
    }


def reload_version(version,destination):
    client=mlflow.MlflowClient()
    detail=client.get_model_version(MODEL_NAME,str(version))
    path=Path(mlflow.artifacts.download_artifacts(artifact_uri=detail.source,dst_path=str(destination)))
    meta=json.loads((path/"model.json").read_text())
    schema=json.loads((path/"features.json").read_text())
    if (schema["version"]!=FEATURE_VERSION or tuple(schema["ordered_features"])!=FEATURES
        or digest(path/"isolation.skops")!=meta["model_sha256"]):
        raise ValueError("Registry bundle does not match its schema and checksum")
    return path


def retrain(root,tracking):
    db=root/"operations.sqlite"
    cfg=load_config(db)
    configure(tracking,"phase3-detectors")
    model=root/"model"
    if model.exists():
        raise FileExistsError("Use a new frozen detector run directory for retraining")
    rows=list(observations(db,cfg,cfg.days))
    frame=features(rows)
    cut=cfg.test_start
    prefix=features(r for r in rows if r["day"]<cut)
    pd.testing.assert_frame_equal(prefix.reset_index(drop=True),frame[frame.day<cut].reset_index(drop=True))
    train(frame,cfg,model)
    meta=json.loads((model/"model.json").read_text())
    parts=meta["partitions"]
    assert parts["train"][1]-1+cfg.grace_days<parts["calibration"][0]
    assert parts["calibration"][1]-1+cfg.grace_days<parts["test"][0]
    schema={"version":FEATURE_VERSION,"ordered_features":list(FEATURES),"dtype":"float64",
            "grain":"day × plan","implementation_sha256":digest(Path("mizania/models.py"))}
    save(model/"features.json",schema)
    calibration,scores,_=score_partition(frame,model,"calibration")
    save(model/"monitor-reference.json",{"features":calibration[list(FEATURES)].to_dict(orient="list"),
                                          "scores":scores.tolist()})
    with mlflow.start_run(run_name="Frozen temporal detector evaluation") as run:
        mlflow.log_params(asdict(cfg) | {"feature_schema":FEATURE_VERSION,
                                       "calibration_quantile":meta["quantile"],
                                       "ks_monitor_cutoff":KS_THRESHOLD})
        mlflow.log_artifacts(str(model),"bundle")
        client=mlflow.MlflowClient()
        if not client.search_registered_models(filter_string=f"name = '{MODEL_NAME}'"):
            client.create_registered_model(MODEL_NAME)
        version=client.create_model_version(MODEL_NAME,f"runs:/{run.info.run_id}/bundle",run.info.run_id,
                                            tags={"schema":FEATURE_VERSION,"deployment":"shadow",
                                                  "sha256":meta["model_sha256"]})
        download=root/"registry-reload"
        download.mkdir()
        restored=reload_version(version.version,download)
        original_scores=score_test(frame,model,cfg.grace_days,"iforest")[1]
        restored_scores=score_test(frame,restored,cfg.grace_days,"iforest")[1]
        if original_scores!=restored_scores:
            raise RuntimeError("Reloaded model produced different scores")
        monitor=drift(frame,restored)
        comparisons=benchmark(root,model=restored)
        mlflow.log_metrics({f"{k}_incident_f1":v["incidents"]["f1"]
                           for k,v in comparisons["comparisons"].items()} |
                          {"score_ks":monitor["scores"]["distance"],
                           "test_shadow_alert_rate":monitor["scores"]["test_alert_rate"]})
        save(root/"monitoring.json",monitor)
        mlflow.log_artifact(str(root/"monitoring.json"))
        mlflow.log_artifact(str(root/"benchmark.json"))
        mlflow.log_artifact(str(root/"scores.json"))
        return {"run_id":run.info.run_id,"registry_name":MODEL_NAME,"registry_version":version.version,
                "identical_reloaded_scores":len(restored_scores),"partitions":parts,
                "matrix_rows":meta["matrix_rows"],"comparisons":comparisons["comparisons"],
                "added_value":comparisons["added_value"],"monitoring":monitor}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("tracking",type=Path)
    parser.add_argument("--config",type=Path,default=Path("configs/phase3.json"))
    parser.add_argument("--report",type=Path)
    parser.add_argument("--version",help="Monitor an operational database using this existing registry version")
    args=parser.parse_args()
    if args.version:
        configure(args.tracking,"phase3-monitoring")
        root=args.root.resolve()
        db=root/"operations.sqlite"
        cfg=load_config(db)
        with mlflow.start_run(run_name=f"Monitor registry version {args.version}"):
            mlflow.log_param("model_version",args.version)
            output=root/("monitoring-"+mlflow.active_run().info.run_id)
            output.mkdir()
            restored=reload_version(args.version,output)
            report=drift(features(observations(db,cfg,cfg.days)),restored)
            path=args.report or output/"monitoring.json"
            save(path,report)
            mlflow.log_metrics({"score_ks":report["scores"]["distance"],
                                "test_shadow_alert_rate":report["scores"]["test_alert_rate"]})
            mlflow.log_artifact(str(path))
            print(path)
        return
    config=json.loads(args.config.read_text())
    if not (args.root/"operations.sqlite").exists():
        generate(args.root,Config(**(config["simulation"] | {"seed":config["detector_seed"]})))
    manifest=args.root/"detector-frozen.json"
    frozen={"config":config,"operational_database_sha256":digest(args.root/"operations.sqlite"),
            "truth_sha256":digest(args.root/"evaluation"/"truth.json")}
    if manifest.exists():
        if json.loads(manifest.read_text())!=frozen:
            raise SystemExit("Detector freeze mismatch")
    else:
        save(manifest,frozen)
    report=retrain(args.root,args.tracking)
    save(args.report or args.root/"report.json",report)
    print(json.dumps({"run_id":report["run_id"],"version":report["registry_version"],
                      "scores":report["identical_reloaded_scores"]}))


if __name__=="__main__":
    main()
