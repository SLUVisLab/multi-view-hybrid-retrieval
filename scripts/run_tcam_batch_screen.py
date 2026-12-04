"""Prepare a fixed five-trial screen, run one durable worker per GPU, and summarize it."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
TRIALS = ((48, 4), (48, 8), (96, 4), (24, 4), (48, 2))
EPISODES_PER_EPOCH = 48000
STAGE_EPOCHS = 3
SELECTION = "hotel/max/hybrid/recall@1"


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    # Two workers may refresh the summary concurrently; their temporary files
    # must be distinct. A separate lock serializes summary snapshots below.
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def configurations(base, root, workers=16):
    result = {}
    for hotels, gallery in TRIALS:
        name = f"p{hotels:02d}_k{gallery}"
        config = dict(base, hotels_per_batch=hotels, positive_gallery_size=gallery,
                      steps_per_epoch=EPISODES_PER_EPOCH // hotels, epochs=20,
                      stop_after_epoch=STAGE_EPOCHS, freeze_epochs=1,
                      warmup_steps=24000 // hotels, queue_warmup=4800 // hotels,
                      queue_size=16384, queue_max_age=128, seed=0, eval_seed=0,
                      workers=workers, threads=2, log_interval=960 // hotels,
                      eval_every=1, bootstrap=1000, max_eval_queries=0, nested=True,
                      distractor_hotels=10000, distractor_images_per_hotel=4,
                      tensorboard=True, output=str(Path(root) / "trials" / name))
        result[name] = config
    return result


def prepare(root, workers=16):
    if workers < 0:
        raise ValueError("workers must be nonnegative")
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO, text=True)
    if dirty.strip():
        raise RuntimeError("Prepare from a clean, committed checkout; use a detached worktree for running trials")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root / "configs").mkdir()
    (root / "trials").mkdir()
    configs = configurations(read_json(REPO / "configs/tcam/05_dinov3_set_robust.json"), root, workers)
    for name, config in configs.items():
        write_json(root / "configs" / f"{name}.json", config)
        (root / "trials" / name).mkdir()
    manifest = {"created_at": now(), "code_root": str(REPO), "git_commit": commit,
                "stage_epochs": STAGE_EPOCHS, "episodes_per_epoch": EPISODES_PER_EPOCH,
                "episodes_per_trial": STAGE_EPOCHS * EPISODES_PER_EPOCH,
                "full_schedule_episodes": 20 * EPISODES_PER_EPOCH,
                "selection_metric": SELECTION, "trials": list(configs),
                "protocol": "All validation hotels, fixed 10K training distractor hotels; no test evaluation",
                "queue_age_unit": "optimizer updates; log occupancy and age across batch sizes",
                "promotion": "Stop after screening; compare matched exposure before choosing promotions"}
    write_json(root / "manifest.json", manifest)
    summarize(root)
    return manifest


def command_for(root, manifest, name, python):
    config_path = root / "configs" / f"{name}.json"
    output = root / "trials" / name
    command = [python, "-u", str(Path(manifest["code_root"]) / "tcam_main.py"),
               "--config", str(config_path)]
    if (output / "last.pth").exists():
        command += ["--resume", str(output / "last.pth")]
    elif (output / "config.json").exists():
        raise RuntimeError(f"{name} has an interrupted run without a checkpoint; retain it and use a fresh screen")
    return command


def summarize(root):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    with (root / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for name in manifest["trials"]:
            config = read_json(root / "configs" / f"{name}.json")
            output = root / "trials" / name
            status = read_json(output / "status.json") if (output / "status.json").exists() else {"state": "pending"}
            row = dict(status, name=name, hotels_per_batch=config["hotels_per_batch"],
                       gallery_cap=config["positive_gallery_size"], output=str(output))
            reports = sorted(output.glob("validation-epoch-*.json"))
            if reports:
                report = read_json(reports[-1])
                epoch = int(reports[-1].stem.rsplit("-", 1)[1])
                row.update(validation_epoch=epoch, evaluated_episodes=epoch * manifest["episodes_per_epoch"],
                           hotel_recall_at_1=report["multi"]["hotel_bootstrap"]["metrics"][SELECTION],
                           gallery_ids_sha256=report["protocol"]["gallery_ids_sha256"],
                           query_paths_sha256=report["multi"]["query_paths_sha256"],
                           report=str(reports[-1]))
            rows.append(row)
        completed = [r for r in rows if r["state"] == "completed" and
                     r.get("evaluated_episodes") == manifest["episodes_per_trial"]]
        fingerprints = {(r["gallery_ids_sha256"], r["query_paths_sha256"]) for r in completed}
        comparable = len(fingerprints) <= 1
        ranking = ([r["name"] for r in sorted(completed, key=lambda r: r["hotel_recall_at_1"]["estimate"], reverse=True)]
                   if comparable else [])
        summary = {"updated_at": now(), "matched_protocol": comparable,
                   "completed_stage_ranking": ranking, "trials": rows}
        write_json(root / "summary.json", summary)
        return summary


def worker(root, gpu, python=sys.executable):
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    # The parent lock and its inherited child descriptor prevent duplicate jobs,
    # even if a worker dies while its training subprocess survives.
    for name in manifest["trials"]:
        output = root / "trials" / name
        with (output / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            state_path = output / "status.json"
            previous = read_json(state_path) if state_path.exists() else {}
            if previous.get("state") in {"completed", "failed"}:
                continue
            started = time.monotonic()
            state = {"state": "running", "gpu": gpu, "worker_pid": os.getpid(),
                     "started_at": now(), "attempt": previous.get("attempt", 0) + 1}
            write_json(state_path, state)
            child = None
            try:
                command = command_for(root, manifest, name, python)
                state["command"] = command
                write_json(state_path, state)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", MKL_THREADING_LAYER="GNU")
                print(f"{now()} starting {name} on GPU {gpu}", flush=True)
                with (output / "process.log").open("a", buffering=1) as log:
                    child = subprocess.Popen(command, cwd=manifest["code_root"], env=env,
                                             stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
                    state["child_pid"] = child.pid
                    write_json(state_path, state)
                    code = child.wait()
                report = output / f"validation-epoch-{manifest['stage_epochs']:03d}.json"
                if code or not report.exists() or not (output / "last.pth").exists():
                    raise RuntimeError(f"Training exit={code}; final validation/checkpoint present={report.exists()}/{(output / 'last.pth').exists()}")
                state.update(state="completed", returncode=code)
            except BaseException as error:
                if child is not None and child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                state.update(state="failed", error=str(error))
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    write_json(state_path, dict(state, ended_at=now(), wall_seconds=time.monotonic() - started))
                    raise
            state.update(ended_at=now(), wall_seconds=time.monotonic() - started)
            write_json(state_path, state)
            summarize(root)
            print(f"{now()} {name}: {state['state']}", flush=True)
    print(f"{now()} worker GPU {gpu}: no unclaimed trials remain", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "worker", "status"))
    parser.add_argument("--root", required=True)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.action == "prepare":
        print(json.dumps(prepare(args.root, args.workers), indent=2))
    elif args.action == "status":
        print(json.dumps(summarize(args.root), indent=2))
    else:
        if args.gpu is None or args.gpu < 0:
            parser.error("worker needs a nonnegative --gpu")
        worker(args.root, args.gpu)


if __name__ == "__main__":
    main()
