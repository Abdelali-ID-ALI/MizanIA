"""Run one Phase 2 case at a time with an independent host-memory watchdog."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

GIB = 1024**3
URL = "http://127.0.0.1:11434/api/version"
HTTP = build_opener(ProxyHandler({}))
CASES = ("tariff", "unit", "combined", "missing", "duplicate", "quota", "late",
         "insufficient", "budget", "single", "rollback")


def telemetry():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in {"MemAvailable", "SwapTotal", "SwapFree"}:
            memory[key] = int(value.split()[0])*1024
    pressure = {words[0]: float(words[1].partition("=")[2]) for line in
                Path("/proc/pressure/memory").read_text().splitlines() if (words := line.split())}
    return {"available_bytes":memory["MemAvailable"],
            "swap_bytes":memory["SwapTotal"]-memory["SwapFree"], "psi_avg10":pressure}


def check(log, phase):
    data = telemetry()
    log.write(json.dumps({"time":time.time(), "phase":phase, **data})+"\n")
    if data["available_bytes"]<3*GIB or data["swap_bytes"]>4*GIB:
        raise RuntimeError("Host-memory threshold reached")


def listener():
    try:
        with HTTP.open(URL,timeout=.4):
            return True
    except OSError:
        return False


def processes(allow_web=False):
    names = {"ollama","llama-server"}
    if not allow_web:
        names.update(("uvicorn","streamlit"))
    result = []
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if (proc/"comm").read_text().strip() in names:
                result.append(proc.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return result


def stop(process):
    if process is None:
        return
    for sig in (signal.SIGTERM,signal.SIGKILL):
        try:
            os.killpg(process.pid,sig)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            continue
        if sig==signal.SIGTERM:
            time.sleep(.25)
    process.wait()


def handle_signal(sig,_frame):
    raise KeyboardInterrupt(f"Signal {sig}")


def run_case(case,output,command=None,*,allow_web=False):
    evidence=output/"results"
    evidence.mkdir(exist_ok=True)
    if (evidence/f"{case}.json").exists() or (output/f"{case}.memory.jsonl").exists():
        raise RuntimeError("Select a new output directory for an additional attempt")
    env=os.environ | {"MIZAN_PHASE2_EVIDENCE":str(evidence.resolve())}
    server=test=None
    code=2
    with (output/f"{case}.memory.jsonl").open("x",buffering=1) as samples, \
         (output/f"{case}.ollama.log").open("x") as ollama_log, \
         (output/f"{case}.pytest.txt").open("x") as pytest_log:
        try:
            check(samples,"preflight")
            if processes(allow_web) or listener():
                raise RuntimeError("An Ollama, runner or application process is already present")
            server=subprocess.Popen(["bash","scripts/ollama-local.sh"],start_new_session=True,
                                    stdout=ollama_log,stderr=subprocess.STDOUT)
            until=time.monotonic()+30
            while not listener():
                check(samples,"startup")
                if server.poll() is not None or time.monotonic()>until:
                    raise RuntimeError("The owned Ollama instance did not start")
                time.sleep(.25)
            test_command=command or [sys.executable,"-m","pytest","-v","--basetemp",
                                     str((output/f"{case}-pytest").resolve()),
                                     f"tests/phase2/test_live.py::test_live_cases[{case}]"]
            test=subprocess.Popen(test_command,env=env,start_new_session=True,
                                  stdout=pytest_log,stderr=subprocess.STDOUT)
            while test.poll() is None:
                check(samples,"test")
                time.sleep(.25)
            code=test.returncode
        except (KeyboardInterrupt,RuntimeError) as exc:
            print(f"{case}: {exc}",flush=True)
        finally:
            stop(server)
            stop(test)
            until=time.monotonic()+8
            while (processes(allow_web) or listener()) and time.monotonic()<until:
                time.sleep(.25)
            residual=processes(allow_web)
            port_open=listener()
            samples.write(json.dumps({"phase":"shutdown","case":case,"result":code,
                                      "residual_pids":residual,"loopback_open":port_open})+"\n")
    return code if not residual and not port_open else 2


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("case",nargs="+",choices=CASES)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    signal.signal(signal.SIGTERM,handle_signal)
    result=0
    for case in args.case:
        status=run_case(case,args.output)
        print(f"{case}: exit {status}",flush=True)
        if status not in (0,1):
            raise SystemExit(status)
        result=max(result,status)
    raise SystemExit(result)
