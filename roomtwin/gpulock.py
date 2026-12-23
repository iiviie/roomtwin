"""Run one heavy job at a time on a small machine.

    python3 roomtwin/gpulock.py [--min-disk-gb 12] [--max-wait-min 90] -- <cmd ...>

"Heavy" = model inference/training, large downloads, Blender renders. The lock file is shared by every worktree (and by
other projects on this machine that choose to take it). Waiters are served first come, first served: each holds a
time-stamped ticket in <lock>.queue/ and only the oldest live ticket may take the lock. Before starting, the job also
waits while macOS reports critical memory pressure, and refuses to start when the disk is nearly full.
"""
import argparse, fcntl, os, shutil, subprocess, sys, time

LOCK = os.environ.get("ROOMTWIN_GPU_LOCK") or os.path.expanduser("~/.cache/roomtwin.gpu.lock")
QUEUE = LOCK + ".queue"


def log(msg):
    print(f"[gpulock] {msg}", file=sys.stderr, flush=True)


def memory_pressure_level():
    """1 normal, 2 warning, 4 critical (macOS); 1 where it can't be read."""
    try:
        return int(subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True))
    except Exception:
        return 1


def try_flock(fh):
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def take_ticket():
    """A file whose name sorts by arrival time; it stays flocked while its owner lives, so a dead owner is detectable."""
    os.makedirs(QUEUE, exist_ok=True)
    path = os.path.join(QUEUE, f"{time.time_ns():020d}-{os.getpid()}")
    fh = open(path, "w")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return path, fh


def is_first(ticket):
    """True when no live ticket is older. Tickets left behind by killed waiters are removed on the way."""
    mine = os.path.basename(ticket)
    for name in sorted(os.listdir(QUEUE)):
        if name >= mine:
            break
        path = os.path.join(QUEUE, name)
        try:
            with open(path) as fh:
                if not try_flock(fh) or time.time() - os.fstat(fh.fileno()).st_mtime < 5:  # < 5 s: maybe not flocked yet
                    return False
                os.unlink(path)
        except FileNotFoundError:
            pass
    return True


def main():
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-disk-gb", type=float, default=12)
    ap.add_argument("--max-wait-min", type=float, default=90)
    a = ap.parse_args(argv[:cut])
    cmd = argv[cut + 1:] if "--" in argv else argv
    if not cmd:
        ap.error("no command given")
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    deadline = time.time() + a.max_wait_min * 60
    with open(LOCK, "a+") as fh:
        ticket, ticket_fh = take_ticket()
        try:
            waiting = False
            while not (is_first(ticket) and try_flock(fh)):
                if not waiting:
                    fh.seek(0)
                    log(f"waiting for: {fh.read().strip()[:200] or 'another job'}")
                    waiting = True
                if time.time() > deadline:
                    log("gave up waiting for the lock")
                    sys.exit(75)
                time.sleep(0.2)
        finally:
            os.unlink(ticket)
            ticket_fh.close()
        fh.seek(0); fh.truncate(); fh.write(f"pid {os.getpid()} {' '.join(cmd)}"); fh.flush()
        free = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
        if free < a.min_disk_gb:
            log(f"only {free:.1f} GB free on disk (< {a.min_disk_gb}); not starting")
            sys.exit(74)
        while memory_pressure_level() >= 4 and time.time() < deadline:
            log("memory pressure is critical; waiting 10 s")
            time.sleep(10)
        t = time.time()
        log(f"acquired ({free:.0f} GB disk free)")
        rc = subprocess.call(cmd)
        fh.seek(0); fh.truncate()
        log(f"done in {time.time() - t:.0f} s, exit {rc}")
        sys.exit(rc)


if __name__ == "__main__":
    main()
