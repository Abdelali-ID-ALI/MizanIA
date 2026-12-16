"""Rule-owned dispatch and read-only aggregate shadow scores."""
from mizania.cli import load_config
from mizania.detect import observations, rule_alerts
from mizania.incidents import consolidate, persist
from mizania.models import features, score_test


def refresh(root):
    path=root/"operations.sqlite"
    cfg=load_config(path)
    rows=list(observations(path,cfg,cfg.days))
    rules=rule_alerts(rows,cfg,cfg.days-1+cfg.loss_days)
    shadow,scores=score_test(features(rows),root/"model",cfg.grace_days,"iforest")
    # ML scopes never create a rule incident; evidence links can corroborate an existing one.
    fused=consolidate(rules+shadow,"rules")
    dispatched=[i for i in fused if i["events"]]
    covered={scope for rule in dispatched for scope in rule["scopes"]}
    shadow_only=[i for i in consolidate(shadow,"shadow") if i["scopes"][0] not in covered]
    persist(path,rules+shadow,dispatched+shadow_only)
    return {"rules":dispatched,"shadow_only":shadow_only,"scores":scores}


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(refresh(parser.parse_args().root)))
