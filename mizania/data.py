"""Deterministic, day-indexed synthetic billing pipeline."""
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

KINDS = ("voice", "sms", "data")
FACTORS = {"voice": {"s": 1, "min": 60}, "sms": {"message": 1},
           "data": {"KiB": 1, "MiB": 1024}}
ORIGIN = "2026-01-01"


@dataclass(frozen=True)
class Config:
    seed: int
    subscribers: int
    plans: int
    days: int
    events: int
    train_days: int
    calibration_days: int
    grace_days: int
    loss_days: int

    def __post_init__(self):
        if not (1 <= self.plans <= self.subscribers and self.events >= 1 and self.train_days >= 14
                and self.calibration_days >= 7 and self.test_start + 12 <= self.days
                and 1 <= self.grace_days < self.loss_days):
            raise ValueError("Invalid population, partitions or age policy")

    @property
    def test_start(self):
        return self.train_days + self.calibration_days


@contextmanager
def connect(path, write=False):
    uri = Path(path).resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        yield db


def normalize(kind, quantity, unit):
    return quantity * FACTORS[kind][unit]


def charge(units, remaining, block, cents):
    used = min(units, remaining)
    return used, (units - used + block - 1) // block * cents


def seed_database(path, config):
    rng = np.random.default_rng(config.seed)
    with connect(path, True) as db:
        db.executescript(Path(__file__).with_name("schema.sql").read_text())
        db.execute("INSERT INTO configuration VALUES ('simulation',?)", (json.dumps(asdict(config)),))
        db.executemany("INSERT INTO plans VALUES (?,?,?)", [
            (p, f"Atlas {p:02}", ("consumer","business","youth")[(p-1)%3])
            for p in range(1, config.plans+1)])
        db.executemany("INSERT INTO subscribers VALUES (?,?)", [
            (s, ("Casablanca","Rabat","Marrakech","Fès")[s%4]) for s in range(1, config.subscribers+1)])
        db.executemany("INSERT INTO subscriptions VALUES (?,?,?,?,?)", [
            (s, s, (s-1)%config.plans+1, 0, config.days) for s in range(1, config.subscribers+1)])
        tariffs = []
        for plan in range(1, config.plans+1):
            for k, kind in enumerate(KINDS):
                block = (60,1,1024)[k]
                tariffs.append(((plan-1)*3+k+1,plan,kind,block,(9,15,3)[k]+plan%5,block*(2+plan%4)))
        db.executemany("INSERT INTO tariffs VALUES (?,?,?,?,?,?)", tariffs)
        profile = rng.lognormal(0,.7,config.subscribers) * (1+np.arange(config.subscribers)%config.plans/15)
        weights = np.array([(.78 if (d+3)%7>=5 else 1.07) * rng.uniform(.85,1.15)
                            for d in range(config.days)])
        rows = []
        hour_weights = np.array([1]*7+[4]*11+[7]*5+[2], dtype=float)
        hour_weights /= hour_weights.sum()
        for event, (day, sub) in enumerate(zip(
                rng.choice(config.days, config.events, p=weights/weights.sum()),
                rng.choice(config.subscribers, config.events, p=profile/profile.sum())), 1):
            k = int(rng.choice(3, p=((.44,.29,.27),(.53,.21,.26),(.25,.23,.52))[int(sub)%3]))
            regional_scale = 1 + int(sub) % 4 / 10
            quantity = max(1, int(rng.lognormal((4.8, .35, 2.0)[k], .8)*regional_scale))
            unit = ("s","message","MiB")[k]
            if k == 0 and rng.random() < .12:
                unit, quantity = "min", max(1, quantity//60)
            if k == 2 and rng.random() < .18:
                unit, quantity = "KiB", quantity * 1024
            if rng.random() < .004:
                unit = "invalid"
            hour = int(rng.choice(24, p=hour_weights))
            rows.append((event,int(sub)+1,int(day),int(day)*86400+hour*3600+int(rng.integers(3600)),
                         KINDS[k], quantity, unit))
        db.executemany("INSERT INTO raw_usage VALUES (?,?,?,?,?,?,?)", rows)
        run_pipeline(db, config, rng)


def reference(db, end):
    """Rate source usage in chronological quota order, independent of downstream tables."""
    rows = db.execute("""SELECT u.*,s.plan_id,t.id AS tariff_id,t.block,t.cents AS rate,t.daily_quota FROM raw_usage u
        JOIN subscriptions s ON u.subscription_id=s.id AND u.day>=s.valid_from AND u.day<s.valid_to
        JOIN tariffs t ON t.plan_id=s.plan_id AND t.kind=u.kind WHERE u.day<?
        ORDER BY u.day,u.occurred_at,u.id""", (end,))
    consumed = {}
    for row in rows:
        expected = dict(row)
        try:
            units = normalize(row["kind"], row["quantity"], row["unit"])
        except KeyError:
            yield expected | {"units": None, "quota": None, "expected": None}
            continue
        key = (row["subscription_id"], row["kind"], row["day"])
        remaining = row["daily_quota"] - consumed.get(key, 0)
        used, cents = charge(units, remaining, row["block"], row["rate"])
        consumed[key] = row["daily_quota"] - remaining + used
        yield expected | {"units": units, "quota": used, "expected": cents}


def run_pipeline(db, config, rng):
    usage = db.execute("SELECT * FROM raw_usage ORDER BY day,occurred_at,id")
    for row in usage:
        event, day = row["id"], row["day"]
        log(db, event, day, "network", "received")
        try:
            units = normalize(row["kind"],row["quantity"],row["unit"])
        except KeyError:
            log(db, event, day, "mediation", "rejected")
            continue
        db.execute("INSERT INTO mediated VALUES (?,?)", (event,units))
        log(db, event, day, "mediation", "accepted")

    remaining = {}
    mediated = db.execute("""SELECT m.*,u.subscription_id,u.day,u.kind,t.id AS tariff_id,t.daily_quota,t.block,t.cents
        FROM mediated m JOIN raw_usage u ON u.id=m.event_id
        JOIN subscriptions s ON s.id=u.subscription_id AND u.day>=s.valid_from AND u.day<s.valid_to
        JOIN tariffs t ON t.plan_id=s.plan_id AND t.kind=u.kind
        ORDER BY u.day,u.occurred_at,u.id""")
    for row in mediated:
        event,day = row["event_id"],row["day"]
        key = (row["subscription_id"],row["kind"],day)
        available = remaining.get(key,row["daily_quota"])
        used,billed = charge(row["quantity"],available,row["block"],row["cents"])
        remaining[key] = available-used
        db.execute("INSERT INTO rated VALUES (?,?,?,?)", (event,row["tariff_id"],used,billed))
        log(db, event, day, "rating", "rated")
    rated = db.execute("""SELECT r.*,u.day FROM rated r JOIN raw_usage u ON u.id=r.event_id
                       ORDER BY u.day,u.occurred_at,u.id""")
    for row in rated:
        event,day = row["event_id"],row["day"]
        lag = int(rng.choice([0,1,config.grace_days], p=[.94,.05,.01]))
        db.execute("INSERT INTO billing(event_id,billed_day,cents) VALUES (?,?,?)",
                   (event,day+lag,row["cents"]))
        if lag:
            log(db, event, day, "billing", "queued")
        log(db, event, day+lag, "billing", "posted")


def log(db, event, day, stage, status):
    db.execute("INSERT INTO pipeline_logs(event_id,day,stage,status) VALUES (?,?,?,?)",
               (event,day,stage,status))
