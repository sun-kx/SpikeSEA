import argparse
import configparser
import csv
import os
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path


ACTIVE_PROCS = []


def shutdown_active(signum=None, frame=None):
    if signum is not None:
        print(f"received signal {signum}; terminating active training jobs...", flush=True)
    for proc, log_f, row, gpu, slot_id, log_path, cfg in list(ACTIVE_PROCS):
        if proc.poll() is None:
            print(f"terminate gpu={gpu} slot={slot_id}: {row['experiment_id']}", flush=True)
            proc.terminate()
    deadline = time.time() + 20
    for proc, log_f, row, gpu, slot_id, log_path, cfg in list(ACTIVE_PROCS):
        while proc.poll() is None and time.time() < deadline:
            time.sleep(0.5)
        if proc.poll() is None:
            print(f"kill gpu={gpu} slot={slot_id}: {row['experiment_id']}", flush=True)
            proc.kill()
        try:
            log_f.close()
        except Exception:
            pass
    if signum is not None:
        raise SystemExit(128 + int(signum))


def read_manifest(path, priority):
    priorities = {x.strip() for x in str(priority).split(",") if x.strip()}
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if "all" not in priorities and row.get("priority") not in priorities:
                continue
            rows.append(row)
    return rows


def resolve_path(path, root):
    path = Path(path)
    return path if path.is_absolute() else root / path


def read_config_location(config_path):
    parser = configparser.ConfigParser()
    parser.read(config_path, encoding="utf-8")
    sections = parser.sections()
    if not sections:
        return None, None
    section = sections[0]
    return parser[section].get("results_dir"), section


def fold_completion_status(config_path, folds, root):
    results_dir, section = read_config_location(config_path)
    if not results_dir or not section:
        return set(), list(folds), None
    results_dir = Path(results_dir)
    if not results_dir.is_absolute():
        results_dir = root / results_dir
    task_dir = results_dir / section
    if not task_dir.is_dir():
        return set(), list(folds), task_dir
    done = {
        str(fold)
        for fold in folds
        if (task_dir / f"fold{fold}" / f"fold{fold}_test_metrics.csv").exists()
    }
    missing = [str(fold) for fold in folds if str(fold) not in done]
    return done, missing, task_dir


def completed_folds(config_path, folds, root):
    done, missing, _ = fold_completion_status(config_path, folds, root)
    return bool(done) and not missing


def now_text():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def tail_text(path, lines=80):
    path = Path(path)
    if not path.exists():
        return f"<log file not found: {path}>"
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=max(1, int(lines))))
    except Exception as exc:
        return f"<failed to read log tail: {path}: {exc}>"


def event_row(event, row, gpu, slot_id, cfg, log_path, returncode=None, status=""):
    return {
        "time": now_text(),
        "event": event,
        "status": status,
        "returncode": "" if returncode is None else returncode,
        "experiment_id": row.get("experiment_id", ""),
        "priority": row.get("priority", ""),
        "experiment_group": row.get("experiment_group", ""),
        "biomarker": row.get("biomarker", row.get("task_group", "")),
        "dataset": row.get("dataset", ""),
        "sample_type": row.get("sample_type", ""),
        "variant": row.get("variant", ""),
        "gpu": gpu,
        "slot": slot_id,
        "config_path": str(cfg),
        "log_path": str(log_path),
    }


def short_row(row):
    return (
        f"{row.get('priority', '')} | {row.get('biomarker', row.get('task_group', ''))} | "
        f"{row.get('dataset', '')} | {row.get('sample_type', '')} | "
        f"{row.get('backbone', '')} | {row.get('variant', '')}"
    )


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def report_failure(row, gpu, slot_id, cfg, log_path, returncode, failure_report, tail_lines):
    tail = tail_text(log_path, tail_lines)
    print("\n" + "=" * 100, flush=True)
    print("TRAINING JOB FAILED", flush=True)
    print(f"time          : {now_text()}", flush=True)
    print(f"experiment    : {row.get('experiment_id', '')}", flush=True)
    print(f"return code   : {returncode}", flush=True)
    print(f"gpu / slot    : {gpu} / {slot_id}", flush=True)
    print(f"config        : {cfg}", flush=True)
    print(f"log           : {log_path}", flush=True)
    print("-" * 100, flush=True)
    print(f"Last {tail_lines} log lines:", flush=True)
    print(tail.rstrip(), flush=True)
    print("=" * 100 + "\n", flush=True)
    failure = event_row("failed", row, gpu, slot_id, cfg, log_path, returncode=returncode, status="failed")
    failure["log_tail"] = tail[-6000:]
    append_csv(failure_report, failure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="configs_bibm_12settings/manifest.csv")
    parser.add_argument("--priority", default="all", help="Manifest priority to run, or 'all'.")
    parser.add_argument("--gpus", default="1,2,3,4,5,6")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--jobs-per-gpu", type=int, default=4)
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--train-script", default="train.py")
    parser.add_argument("--rerun-completed", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--error-tail-lines", type=int, default=120)
    parser.add_argument("--fail-fast", action="store_true", help="Terminate remaining jobs after the first failed child process.")
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, shutdown_active)
    signal.signal(signal.SIGINT, shutdown_active)

    root = Path(__file__).resolve().parent
    manifest = resolve_path(args.manifest, root)
    train_script = resolve_path(args.train_script, root).resolve()
    train_root = train_script.parent
    folds = [x.strip() for x in args.folds.split(",") if x.strip()]

    rows = read_manifest(manifest, args.priority)
    if not args.rerun_completed:
        kept = []
        skipped = 0
        partial = 0
        for row in rows:
            cfg = resolve_path(row["config_path"], root)
            done, missing, task_dir = fold_completion_status(cfg, folds, root)
            if done and not missing:
                skipped += 1
                print(f"skip completed: {row['experiment_id']}")
            else:
                row["_missing_folds"] = ",".join(missing)
                row["_completed_folds"] = ",".join(sorted(done, key=lambda x: int(x)))
                row["_task_dir"] = "" if task_dir is None else str(task_dir)
                if done:
                    partial += 1
                    print(
                        f"resume partial: {row['experiment_id']} "
                        f"completed_folds={row['_completed_folds']} missing_folds={row['_missing_folds']}",
                        flush=True,
                    )
                kept.append(row)
        rows = kept
        if skipped:
            print(f"Skipped {skipped} completed experiments. Use --rerun-completed to force rerun.")
        if partial:
            print(f"Resuming {partial} partially completed experiments with only missing folds.")
    else:
        for row in rows:
            row["_missing_folds"] = args.folds
            row["_completed_folds"] = ""
            row["_task_dir"] = ""
    if args.max_runs > 0:
        rows = rows[: args.max_runs]

    if args.dry_run:
        print(f"Dry run: {len(rows)} experiments would launch.")
        print(f"Train script: {train_script}")
        for row in rows:
            print(row["experiment_id"])
        return

    gpus = [x.strip() for x in args.gpus.split(",") if x.strip()]
    slots = [(gpu, slot_id) for gpu in gpus for slot_id in range(max(1, args.jobs_per_gpu))]
    run_dir = root / "logs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    event_log = run_dir / "run_events.csv"
    failure_report = run_dir / "failed_jobs.csv"

    active = []
    failure_count = 0
    finished_count = 0
    idx = 0
    total_rows = len(rows)
    while idx < len(rows) or active:
        alive = []
        busy_slots = set()
        stop_after_failure = False
        for proc, log_f, row, gpu, slot_id, log_path, cfg in active:
            if proc.poll() is None:
                alive.append((proc, log_f, row, gpu, slot_id, log_path, cfg))
                busy_slots.add((gpu, slot_id))
            else:
                log_f.close()
                finished_count += 1
                status = "ok" if proc.returncode == 0 else f"failed({proc.returncode})"
                print(f"[{finished_count}/{total_rows}] {status}: {short_row(row)}", flush=True)
                append_csv(
                    event_log,
                    event_row("finished", row, gpu, slot_id, cfg, log_path, returncode=proc.returncode, status=status),
                )
                if proc.returncode != 0:
                    failure_count += 1
                    report_failure(row, gpu, slot_id, cfg, log_path, proc.returncode, failure_report, args.error_tail_lines)
                    stop_after_failure = args.fail_fast
        active = alive
        if stop_after_failure:
            print("fail-fast is enabled; terminating remaining active jobs.", flush=True)
            ACTIVE_PROCS[:] = active
            shutdown_active()
            raise SystemExit(1)

        while idx < len(rows) and len(active) < len(slots):
            row = rows[idx]
            free = [slot for slot in slots if slot not in busy_slots]
            if not free:
                break
            gpu, slot_id = free[0]
            cfg = resolve_path(row["config_path"], root).resolve()
            folds_for_job = row.get("_missing_folds") or args.folds
            log_name = f"{idx:04d}_gpu{gpu}_slot{slot_id}_{row['experiment_id']}.log"
            log_path = run_dir / log_name.replace("/", "_")
            log_f = open(log_path, "w")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            cmd = [sys.executable, str(train_script), str(cfg), "--folds", folds_for_job, "--device", "cuda"]
            if args.rerun_completed:
                cmd.append("--rerun-completed-folds")
            fold_note = f" folds={folds_for_job}"
            if row.get("_completed_folds"):
                fold_note += f" already_done={row['_completed_folds']}"
            print(f"[{idx + 1}/{total_rows}] launch gpu={gpu} slot={slot_id}:{fold_note}: {short_row(row)}", flush=True)
            append_csv(event_log, event_row("launched", row, gpu, slot_id, cfg, log_path, status="running"))
            try:
                proc = subprocess.Popen(cmd, cwd=train_root, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            except Exception as exc:
                log_f.write(f"LAUNCH FAILED: {exc}\n")
                log_f.close()
                failure_count += 1
                print(f"launch failed: {row['experiment_id']}: {exc}", flush=True)
                report_failure(row, gpu, slot_id, cfg, log_path, "launch_failed", failure_report, args.error_tail_lines)
                append_csv(event_log, event_row("launch_failed", row, gpu, slot_id, cfg, log_path, status=str(exc)))
                if args.fail_fast:
                    raise SystemExit(1)
                idx += 1
                continue
            active.append((proc, log_f, row, gpu, slot_id, log_path, cfg))
            ACTIVE_PROCS.append((proc, log_f, row, gpu, slot_id, log_path, cfg))
            busy_slots.add((gpu, slot_id))
            idx += 1
        ACTIVE_PROCS[:] = active
        time.sleep(10)
    if failure_count:
        print(f"Completed with {failure_count} failed jobs.", flush=True)
        print(f"Failure report: {failure_report}", flush=True)
        print(f"Run events: {event_log}", flush=True)
        raise SystemExit(1)
    print(f"All jobs completed successfully. Run events: {event_log}", flush=True)


if __name__ == "__main__":
    main()
