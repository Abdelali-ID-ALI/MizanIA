CREATE TABLE plans(id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, segment TEXT NOT NULL) STRICT;
CREATE TABLE subscribers(id INTEGER PRIMARY KEY, region TEXT NOT NULL) STRICT;
CREATE TABLE subscriptions(
    id INTEGER PRIMARY KEY, subscriber_id INTEGER NOT NULL REFERENCES subscribers(id),
    plan_id INTEGER NOT NULL REFERENCES plans(id), valid_from INTEGER NOT NULL,
    valid_to INTEGER NOT NULL CHECK(valid_to > valid_from), UNIQUE(subscriber_id, valid_from)
) STRICT;
CREATE TABLE tariffs(
    id INTEGER PRIMARY KEY, plan_id INTEGER NOT NULL REFERENCES plans(id), kind TEXT NOT NULL CHECK(kind IN ('voice','sms','data')),
    block INTEGER NOT NULL CHECK(block > 0), cents INTEGER NOT NULL CHECK(cents > 0),
    daily_quota INTEGER NOT NULL CHECK(daily_quota >= 0), UNIQUE(plan_id,kind)
) STRICT;
CREATE TABLE raw_usage(
    id INTEGER PRIMARY KEY, subscription_id INTEGER NOT NULL REFERENCES subscriptions(id),
    day INTEGER NOT NULL, occurred_at INTEGER NOT NULL, kind TEXT NOT NULL,
    quantity INTEGER NOT NULL CHECK(quantity > 0), unit TEXT NOT NULL
) STRICT;
CREATE INDEX raw_day ON raw_usage(day, subscription_id, occurred_at, id);
CREATE TABLE mediated(
    event_id INTEGER PRIMARY KEY REFERENCES raw_usage(id), quantity INTEGER NOT NULL CHECK(quantity > 0)
) STRICT;
CREATE TABLE rated(
    event_id INTEGER PRIMARY KEY REFERENCES mediated(event_id), tariff_id INTEGER NOT NULL REFERENCES tariffs(id),
    quota_used INTEGER NOT NULL CHECK(quota_used >= 0), cents INTEGER NOT NULL CHECK(cents >= 0)
) STRICT;
CREATE TABLE billing(
    id INTEGER PRIMARY KEY AUTOINCREMENT, event_id INTEGER NOT NULL REFERENCES rated(event_id),
    billed_day INTEGER NOT NULL, cents INTEGER NOT NULL CHECK(cents >= 0)
) STRICT;
CREATE INDEX billing_event ON billing(event_id,billed_day);
CREATE TABLE pipeline_logs(
    id INTEGER PRIMARY KEY, event_id INTEGER NOT NULL REFERENCES raw_usage(id),
    day INTEGER NOT NULL, stage TEXT NOT NULL, status TEXT NOT NULL
) STRICT;
CREATE INDEX logs_event ON pipeline_logs(event_id,day);
CREATE TABLE configuration(key TEXT PRIMARY KEY, value TEXT NOT NULL) STRICT;
CREATE TABLE alerts(
    id TEXT PRIMARY KEY, detector TEXT NOT NULL, rule TEXT NOT NULL,
    day INTEGER NOT NULL, detected_day INTEGER NOT NULL, plan_id INTEGER NOT NULL REFERENCES plans(id),
    stage TEXT NOT NULL, event_id INTEGER REFERENCES raw_usage(id), severity INTEGER NOT NULL,
    suspect_cents INTEGER, evidence TEXT NOT NULL
) STRICT;
CREATE TABLE incidents(id TEXT PRIMARY KEY, method TEXT NOT NULL, priority INTEGER NOT NULL, contract TEXT NOT NULL) STRICT;
CREATE TABLE incident_alerts(
    incident_id TEXT REFERENCES incidents(id), alert_id TEXT REFERENCES alerts(id),
    PRIMARY KEY(incident_id,alert_id)
) STRICT;
CREATE TABLE audit_records(id TEXT PRIMARY KEY, incident_id TEXT NOT NULL REFERENCES incidents(id), action TEXT NOT NULL) STRICT;
