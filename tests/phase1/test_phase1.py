import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from mizania.cli import benchmark, detect, generate
from mizania.data import Config, charge, connect, normalize, reference, seed_database
from mizania.detect import Alert, observations, rule_alerts
from mizania.incidents import consolidate, persist
from mizania.inject import FAMILIES
from mizania.models import FEATURES, features, score_test, train


@pytest.fixture(scope="module")
def cfg():
    return Config(**json.loads(Path("configs/phase1-small.json").read_text()))


@pytest.fixture(scope="module")
def dataset(tmp_path_factory,cfg):
    root = tmp_path_factory.mktemp("phase1")
    generate(root,cfg)
    train(features(observations(root/"operations.sqlite",cfg,cfg.days)),cfg,root/"model")
    return root


def test_financial_units_rounding_and_entitlements():
    assert normalize("voice",3,"min") == 180
    assert normalize("data",2,"MiB") == 2048
    assert normalize("sms",4,"message") == 4
    with pytest.raises(KeyError):
        normalize("sms",1,"min")
    assert charge(70,60,60,9) == (60,9)
    assert charge(121,60,60,9) == (60,18)
    assert charge(40,60,60,9) == (40,0)


def test_clean_pipeline_integrity_reference_and_legitimate_delays(tmp_path,cfg):
    db = tmp_path/"clean.sqlite"
    seed_database(db,cfg)
    rows = list(observations(db,cfg,cfg.days))
    assert any(r["expected"] is None for r in rows)
    assert any(r["lag"] == cfg.grace_days and r["bills"]==1 for r in rows)
    assert not rule_alerts(rows,cfg,cfg.days+cfg.loss_days)
    for r in rows:
        if r["expected"] is None:
            assert r["rejected"] and r["bills"]==0
        else:
            assert (r["mediated"],r["quota_used"],r["rated_cents"],r["billed"],r["bills"]) == (
                r["units"],r["quota"],r["expected"],r["expected"],1)
    with connect(db,True) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute("INSERT INTO billing(event_id,billed_day,cents) VALUES (0,0,1)")
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
        first = next(r for r in rows if r["expected"] is not None)
        assert {r[0] for r in conn.execute("SELECT stage FROM pipeline_logs WHERE event_id=?",(first["id"],))} == {
            "network","mediation","rating","billing"}


def test_ground_truth_and_time_windows(dataset,cfg):
    db = dataset/"operations.sqlite"
    truth_path = dataset/"evaluation"/"truth.json"
    truth = json.loads(truth_path.read_text())
    assert {t["family"] for t in truth} == set(FAMILIES)
    assert len(truth)==24
    assert any(len(t["days"])==3 for t in truth)
    assert all(day>=cfg.test_start for t in truth for day in t["days"])
    records = {r["id"]:r for r in observations(db,cfg,cfg.days)}
    for t in truth:
        assert t["delta_cents"] == sum(a["delta_cents"] for a in t["affected"])
        for a in t["affected"]:
            row = records[a["event"]]
            assert row["billed"]-row["expected"] == a["delta_cents"]
        a = t["affected"][0]
        rec = [records[a["event"]]]
        assert not rule_alerts(rec,cfg,a["day"]+cfg.grace_days-1)
        measured = rule_alerts(rec,cfg,a["day"]+cfg.loss_days)
        assert t["family"] in {a.rule for a in measured}
        if t["family"] == "missing":
            assert not rule_alerts(rec,cfg,a["day"]+cfg.loss_days-1)
    hidden = truth_path.with_suffix(".hidden")
    truth_path.rename(hidden)
    try:
        alerts,incidents,_,_,_ = detect(db,dataset/"model")
        assert alerts["rules"] and incidents["hybrid"]
        with connect(db) as conn:
            with pytest.raises(sqlite3.OperationalError,match="readonly"):
                conn.execute("DELETE FROM billing")
    finally:
        hidden.rename(truth_path)


def test_train_reload_and_no_future_overlap(dataset,tmp_path,cfg):
    db = dataset/"operations.sqlite"
    all_rows = list(observations(db,cfg,cfg.days))
    frame = features(all_rows)
    cut = cfg.test_start
    pd.testing.assert_frame_equal(features(observations(db,cfg,cut)),frame[frame.day<cut].reset_index(drop=True))
    test = frame.day >= cut
    altered = frame.copy()
    altered.loc[test | frame.day.between(cut-cfg.grace_days,cut-1)
                | frame.day.between(cfg.train_days-cfg.grace_days,cfg.train_days-1),list(FEATURES)] = 1e6
    train(altered,cfg,tmp_path)
    meta = json.loads((dataset/"model"/"model.json").read_text())
    changed = json.loads((tmp_path/"model.json").read_text())
    assert meta["thresholds"] == changed["thresholds"]
    assert meta["partitions"] == {"train":[0,cfg.train_days-cfg.grace_days],"calibration":[cfg.train_days,cut-cfg.grace_days],"test":[cut,cfg.days]}
    assert score_test(frame,dataset/"model",cfg.grace_days,"iforest") == score_test(frame,tmp_path,cfg.grace_days,"iforest")


def test_consolidation_replay_links_and_money(dataset,cfg):
    db = dataset/"operations.sqlite"
    row = next(r for r in observations(db,cfg,cfg.days) if r["expected"] is not None)
    def alert(detector,rule,event,impact):
        return Alert(detector,rule,"billing",row["day"],row["day"]+2,row["plan_id"],event,2,impact,{})
    first = alert("rules","quota",row["id"],120)
    second = alert("rules","duplicate",row["id"],120)
    aggregate = alert("iforest","daily_plan",None,None)
    alerts = [first,first,second,aggregate]
    result = consolidate(alerts,"test_replay")
    assert result == consolidate(list(reversed(alerts)),"test_replay")
    assert len(result) == 2
    assert sum(i["associated_cents"] or 0 for i in result) == 120
    assert all(aggregate.id in i["alert_ids"] for i in result)
    for _ in range(2):
        persist(db,alerts,result)
    with connect(db) as conn:
        assert conn.execute("SELECT count(*) FROM incidents WHERE method='test_replay'").fetchone()[0] == 2
        assert conn.execute("SELECT count(*) FROM audit_records WHERE incident_id IN (?,?)",
                            tuple(i["id"] for i in result)).fetchone()[0] == 2


def test_reproducibility_of_generation_and_benchmark(dataset,tmp_path,cfg):
    generate(tmp_path,cfg)
    for root in (dataset,tmp_path):
        with connect(root/"operations.sqlite") as conn:
            assert len(list(reference(conn,cfg.days))) == cfg.events
    assert (dataset/"evaluation"/"truth.json").read_bytes() == (tmp_path/"evaluation"/"truth.json").read_bytes()
    db = tmp_path/"operations.sqlite"
    train(features(observations(db,cfg,cfg.days)),cfg,tmp_path/"model")
    original,other = benchmark(dataset),benchmark(tmp_path)
    for key in ("volumes","families","affected_events","comparisons","added_value"):
        assert original[key] == other[key]
    assert original["comparisons"]["rules"]["individual"]["fn"] == 0
