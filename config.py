from typing import Optional, List, Any, Dict
import yaml, os, re, torch, datetime as dt
from pathlib import Path
import re, math
import datetime as dt

def _interpolate_env(obj: Any) -> Any:
    # very small ${section.key} -> value expander (no recursion across lists)
    if isinstance(obj, dict):
        return {k: _interpolate_env(v) for k, v in obj.items()}
    if isinstance(obj, str):
        pat = re.compile(r"\$\{([^\}]+)\}")
        def repl(m):
            path = m.group(1).split(".")
            cur = _interpolate_env._root  # type: ignore
            for p in path:
                cur = cur[p]
            return str(cur)
        try:
            return pat.sub(repl, obj)
        except Exception:
            return obj
    if isinstance(obj, list):
        return [_interpolate_env(x) for x in obj]
    return obj

def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    # store root then do string interpolation
    _interpolate_env._root = cfg  # type: ignore
    return _interpolate_env(cfg)

def select_device(req: str) -> torch.device:
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)

def select_dtype(name: str):
    return {"float32": torch.float32, "float64": torch.float64}[name]

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def date_tag():
    # e.g. 20250930
    return dt.datetime.now().strftime("%Y%m%d")

def time_tag_hms():
    # e.g. 114233
    return dt.datetime.now().strftime("%H%M%S")



# --- util (put near your config helpers) ---


def _cfg_get(cfg, path):
    cur = cfg
    for p in path.split("."):
        cur = cur[p]
    return cur

def _clean_num(x):
    # Stable, filename-friendly formatting for floats/ints
    if isinstance(x, int) or (isinstance(x, float) and float(x).is_integer()):
        return str(int(x))
    s = f"{x:.6g}"          # compact, up to 6 sig figs
    s = s.replace("-", "m") # avoid leading '-' in filenames
    s = s.replace(".", "p") # 0.125 -> 0p125
    return s

def render_filename_from_cfg(template: str, cfg: dict) -> str:
    def repl(m):
        val = _cfg_get(cfg, m.group(1))
        return _clean_num(val) if isinstance(val, (int, float)) else str(val)
    return re.sub(r"\{([^}]+)\}", repl, template)

def get_unique_filename(base_name: str, extension: str = ".pt") -> str:
    base = Path(base_name).with_suffix("")
    ext = extension if extension.startswith(".") else f".{extension}"
    cand = base.with_suffix(ext)
    i = 1
    while cand.exists():
        cand = base.with_name(f"{base.name}_{i}").with_suffix(ext)
        i += 1
    cand.parent.mkdir(parents=True, exist_ok=True)
    return str(cand)
