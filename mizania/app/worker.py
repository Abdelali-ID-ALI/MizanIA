"""Own the local investigation queue. Real inference is a guarded subprocess."""
import argparse
import runpy
import signal
import sys
import time
from pathlib import Path

from mizania.agents.provider import ProviderSettings
from mizania.agents.run import run
from mizania.evaluation.worker import save

from . import store
from .controlled import DemonstrationProvider, setup


def investigate(root, record):
    target = store.folder(root, record)
    data = store.data_root(root, record)
    prior = store.checkpoint(root, record)
    if prior and (prior.interrupts or not prior.next):
        save(target/"start.json", prior.values | {"recovered_from_checkpoint":True})
        return
    if record["mode"]=="controlled":
        intake = setup(root, data)
        provider = DemonstrationProvider(intake.scope.events, prior.values["llm_calls"] if prior else 0)
        options = {"provider":provider, "resume":True} if prior else {"provider":provider,"intake":intake}
    else:
        options = {"resume":True} if prior else {"llm_settings":ProviderSettings(model=record["model"])}
    incidents = [record["incident"]] if record["mode"]=="operational" and not prior else []
    result = run(data, record["id"], incidents, **options)
    save(target/"start.json", result)


def process(root, record):
    target = store.folder(root, record)
    target.mkdir(parents=True, exist_ok=True)
    store.update(root, record["id"], "running")
    try:
        if not (target/"start.json").exists():
            if record["mode"]=="operational":
                manifest = Path(".runtime/models/manifests/registry.ollama.ai/library")/record["model"].replace(":", "/")
                if not manifest.is_file():
                    raise ValueError("Selected model is absent from the local store")
                guard = runpy.run_path("scripts/phase2-guard.py")
                attempt = target/f"watchdog-{time.time_ns()}"
                attempt.mkdir()
                stopping = False

                def stop(sig, frame):
                    nonlocal stopping
                    stopping = True
                    guard["handle_signal"](sig, frame)

                previous = {sig:signal.signal(sig, stop) for sig in (signal.SIGTERM,signal.SIGINT)}
                try:
                    code = guard["run_case"]("real",attempt,
                        [sys.executable,"-m","mizania.app.worker","--root",str(root),"--job",record["id"]],
                        allow_web=True)
                finally:
                    for sig,handler in previous.items():
                        signal.signal(sig, handler)
                if stopping:
                    store.update(root,record["id"],"failed","Operator stopped the guarded investigation")
                    raise SystemExit(0)
                if code:
                    raise RuntimeError(f"Watchdog or investigation exited with code {code}")
            else:
                investigate(root, record)
        store.update(root, record["id"], "completed")
    except (ValueError, OSError, RuntimeError) as exc:
        store.update(root, record["id"], "failed", f"{type(exc).__name__}: {str(exc)[:350]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=store.root_dir())
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--job", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    store.initialize(root)
    if args.job:
        invest = store.job(root, args.job)
        if invest["mode"]!="operational" or invest["status"]!="running":
            raise ValueError("Expected a running operational job")
        investigate(root, invest)
        return
    with store.lock(root/"worker.lock"):
        while True:
            if record := store.active(root):
                process(root, record)
            if args.once:
                break
            time.sleep(.5)


if __name__=="__main__":
    main()
