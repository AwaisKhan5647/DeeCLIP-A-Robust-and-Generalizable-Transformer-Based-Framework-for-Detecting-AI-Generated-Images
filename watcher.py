"""
Watcher / auto-restart system for DeeCLIP evaluation.
Monitors the evaluation process and restarts on crash/timeout.
"""

import subprocess
import time
import os
import sys
import datetime
import signal

SCRIPT = "evaluate_cross_dataset.py"
PROGRESS_LOG = "progress_log.txt"
MAX_RESTARTS = 5
TIMEOUT_SECONDS = 7200  # 2 hours
CHECK_INTERVAL = 30

os.environ["CUDA_VISIBLE_DEVICES"] = "2"


def log(msg):
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[WATCHER {ts}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_LOG, "a") as f:
        f.write(line + "\n")


def update_progress_bar(percent):
    filled = int(percent / 10)
    bar = "#" * filled + "-" * (10 - filled)
    return f"[{bar}] {percent}%"


def run_with_restart():
    attempt = 0
    while attempt < MAX_RESTARTS:
        attempt += 1
        log(f"Starting evaluation attempt {attempt}/{MAX_RESTARTS}")
        log(f"Progress: {update_progress_bar(20 + attempt * 10)}")

        proc = subprocess.Popen(
            [sys.executable, SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )

        start_time = time.time()
        last_output_time = time.time()

        try:
            while True:
                line = proc.stdout.readline()
                if line:
                    print(line, end="", flush=True)
                    last_output_time = time.time()
                    with open(PROGRESS_LOG, "a") as f:
                        f.write(line)
                elif proc.poll() is not None:
                    break

                elapsed = time.time() - start_time
                idle = time.time() - last_output_time

                if elapsed > TIMEOUT_SECONDS:
                    log(f"TIMEOUT: Process exceeded {TIMEOUT_SECONDS}s, killing...")
                    proc.kill()
                    break

                time.sleep(0.1)

        except KeyboardInterrupt:
            log("Interrupted by user.")
            proc.kill()
            sys.exit(0)

        retcode = proc.wait()

        if retcode == 0:
            log("SUCCESS: Evaluation completed successfully!")
            log(f"Progress: {update_progress_bar(100)}")
            return True
        else:
            log(f"FAILED: Process exited with code {retcode} on attempt {attempt}")
            if attempt < MAX_RESTARTS:
                wait = 30 * attempt
                log(f"Waiting {wait}s before restart...")
                time.sleep(wait)

    log(f"FAILED: All {MAX_RESTARTS} attempts exhausted.")
    return False


if __name__ == "__main__":
    log("=" * 60)
    log("DeeCLIP Watcher/Auto-Restart System started")
    log(f"Script: {SCRIPT}, Max restarts: {MAX_RESTARTS}, Timeout: {TIMEOUT_SECONDS}s")
    log("=" * 60)
    success = run_with_restart()
    sys.exit(0 if success else 1)
