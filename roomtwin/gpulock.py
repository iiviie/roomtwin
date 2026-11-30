"""Serialise heavy model runs on a 16 GB machine: python -m roomtwin.gpulock -- <cmd ...>"""
import fcntl, subprocess, sys, os
LOCK = os.path.expanduser("~/.cache/roomtwin.gpu.lock")

def main():
    args = sys.argv[1:]
    if args and args[0] == "--":
        args = args[1:]
    os.makedirs(os.path.dirname(LOCK), exist_ok=True)
    with open(LOCK, "w") as fh:
        print(f"[gpulock] waiting for {LOCK}", file=sys.stderr, flush=True)
        fcntl.flock(fh, fcntl.LOCK_EX)
        print("[gpulock] acquired", file=sys.stderr, flush=True)
        sys.exit(subprocess.call(args))

if __name__ == "__main__":
    main()
