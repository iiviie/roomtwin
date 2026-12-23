"""jit: numba's compiler when it is installed, else nothing. The small formulas marked @jit are therefore ONE piece of code
that runs compiled in the search and as plain Python inside Blender (which has numpy but no numba).

Compiled code is kept in ~/.cache/roomtwin/compose/<hash of the sources>. Numba's own cache only notices a change in the file a
function lives in, not in the files it calls: after an edit of terms.py the search would go on ranking by the old score while
score_view explains by the new one."""
import hashlib, os, pathlib, shutil

try:
    if os.environ.get("ROOMTWIN_NO_NUMBA"):
        raise ImportError
    import numba
    HAVE_NUMBA = True
except ImportError:
    HAVE_NUMBA = False


FRESH = False                                      # True: this version has never run here, everything has to be compiled first


def _cache_dir():
    src = sorted(p for p in pathlib.Path(__file__).parent.glob("*.py") if p.name not in ("words.py", "sheet.py", "backdrop.py", "__init__.py"));        # those hold nothing compiled
    key = hashlib.sha1(numba.__version__.encode() + b"".join(p.read_bytes() for p in src)).hexdigest()[:12]
    root = pathlib.Path(os.environ.get("ROOMTWIN_CACHE", pathlib.Path.home() / ".cache/roomtwin")) / "compose"; new = root / key
    if not new.exists():
        global FRESH; FRESH = True
        new.mkdir(parents=True, exist_ok=True)
        for old in sorted(root.iterdir(), key=lambda p: -p.stat().st_mtime)[8:]: shutil.rmtree(old, ignore_errors=True)
    return str(new)


def compiled(**options):
    """Decorator: numba.njit with our cache folder."""
    def wrap(f):
        was, numba.config.CACHE_DIR = numba.config.CACHE_DIR, _DIR
        try: return numba.njit(cache=True, **options)(f)
        finally: numba.config.CACHE_DIR = was
    return wrap


if HAVE_NUMBA:
    _DIR = _cache_dir()
    jit = compiled()
else:
    def jit(f):
        return f
