"""Install copies of operational and controlled inputs without evaluator labels."""
import argparse
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mizania.data import connect

from .store import initialize, root_dir


def backup(source, target):
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with connect(source) as origin, closing(sqlite3.connect(tmp)) as copy:
        origin.backup(copy)
    tmp.replace(target)


def install(root, operations, demo, registry=None):
    initialize(root)
    backup(operations/"operations.sqlite",root/"operations"/"operations.sqlite")
    backup(demo/"operations.sqlite",root/"demo-fixture"/"operations.sqlite")
    for source,target in [(demo/"request.json",root/"demo-fixture"/"request.json"),
                          (operations/"scores.json",root/"operations"/"scores.json")]:
        if source.is_file() and not target.exists():
            shutil.copyfile(source,target)
    if registry:
        backup(registry/"mlflow.sqlite",root/"registry"/"mlflow.sqlite")


def bootstrap(root, registry=None):
    """Recreate the published demo inputs without retaining evaluator labels."""
    from mizania.agents.shadow import refresh
    from mizania.cli import generate
    from mizania.data import Config
    from mizania.detect import observations
    from mizania.evaluation.fixtures import prepare
    from mizania.models import features, train

    if all((root/name).is_file() for name in ("operations/operations.sqlite","operations/scores.json",
                                              "demo-fixture/operations.sqlite","demo-fixture/request.json")):
        initialize(root)
        if registry:
            backup(registry/"mlflow.sqlite",root/"registry"/"mlflow.sqlite")
        return
    with TemporaryDirectory(prefix="mizania-bootstrap-") as directory:
        temporary=Path(directory)
        operations=temporary/"operations"
        config=Config(**json.loads(Path("configs/phase2-validation.json").read_text()))
        generate(operations,config)
        train(features(observations(operations/"operations.sqlite",config,config.days)),config,operations/"model")
        (operations/"scores.json").write_text(json.dumps(refresh(operations)["scores"]))
        frozen=json.loads(Path("configs/phase3.json").read_text())
        frozen["scenarios"]=frozen["scenarios"][:7]
        frozen["common_count"]=7
        path=temporary/"config.json"
        path.write_text(json.dumps(frozen))
        prepare(temporary/"fixtures",path)
        install(root,operations,temporary/"fixtures/inputs/case-07",registry)
        if not (root/"operations"/"model").exists():
            shutil.copytree(operations/"model",root/"operations"/"model")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=root_dir())
    p.add_argument("--operations",type=Path,default=Path(".runtime/phase2-validation"))
    p.add_argument("--demo",type=Path,default=Path(".runtime/phase3-frozen/inputs/case-07"))
    p.add_argument("--registry",type=Path)
    p.add_argument("--bootstrap",action="store_true",help="Recreate the synthetic application inputs locally")
    a = p.parse_args()
    if a.bootstrap:
        bootstrap(a.root,a.registry)
    else:
        install(a.root,a.operations,a.demo,a.registry)


if __name__=="__main__":
    main()
