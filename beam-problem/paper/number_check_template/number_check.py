"""Reusable number check for a LaTeX manuscript (standard library only).

Compares every number printed in the manuscript with the value stored in a result file, and optionally checks table rows, text that
exists only in a log, file hashes and forbidden terms. A check passes only when the stored value agrees with the printed number AND
the printed text occurs in the manuscript, so a changed sentence or a changed result both fail.

Usage (from the folder that holds your checks file):

    python number_check.py my_checks.py                 run all checks; exit code 1 if any problem
    python number_check.py my_checks.py --selftest      also perturb every number check and confirm that it then fails
    python number_check.py my_checks.py --coverage      also list decimal numbers in the text that no check covers
    python number_check.py my_checks.py --quiet         print only problems and the summary

The checks file is a Python file that defines MANUSCRIPT (path) and CHECKS (a list built with the helpers below). See
demo/demo_checks.py for a complete example.

Helpers for building CHECKS
    num(label, value, printed, decimals)       the last number in `printed` must equal `value` rounded to `decimals`
    num(label, value, printed, decimals, scale=100)   compare scale*value (for example a fraction printed as a percent)
    exact(label, value, expected, printed)     value == expected (booleans, integers, lists); `printed` must occur in the text
    row(label, cells, sep=" & ", end=" \\\\")   a table row built from cells must occur in the text
    log(label, printed, path)                  `printed` must occur in a log file (numbers that have no result file)
    sha256(label, path, listing)               the file's SHA-256 must equal the entry for it in a listing file ("hash  name" lines)
    forbidden(label, pattern, allow_in_tables=True)   a regular expression that must not occur in the prose (term register)
"""
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

# ------------------------------------------------------------------ helpers used by the checks file


class Check:
    def __init__(self, kind, label, **kw):
        self.kind, self.label, self.kw = kind, label, kw


def num(label, value, printed, decimals, scale=1.0, number=None):
    """`number`: give the printed number explicitly when the last number in `printed` is not the one to compare."""
    return Check("num", label, value=value, printed=printed, decimals=decimals, scale=scale, number=number)


def exact(label, value, expected, printed):
    return Check("exact", label, value=value, expected=expected, printed=printed)


def row(label, cells, sep=" & ", end=" \\\\"):
    return Check("row", label, printed=sep.join(str(c) for c in cells) + end)


def log(label, printed, path):
    return Check("log", label, printed=printed, path=path)


def sha256(label, path, listing):
    return Check("hash", label, path=path, listing=listing)


def forbidden(label, pattern, allow_in_tables=True):
    return Check("forbidden", label, pattern=pattern, allow_in_tables=allow_in_tables)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def jget(obj, path):
    """jget(d, "a.b.0.c") follows dictionary keys and list indices."""
    for part in path.split("."):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


# ------------------------------------------------------------------ text handling


def normalize(s):
    """Collapse whitespace and treat ~ as a space, so line breaks and non-breaking spaces do not matter."""
    return re.sub(r"\s+", " ", s.replace("~", " ")).strip()


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.split("\n"))


NUMBER = re.compile(r"[-\u2212]?\d+(?:\.\d+)?")


def last_number(printed):
    s = printed.replace("--", " ").replace("\\%", " ")
    found = NUMBER.findall(s)
    return float(found[-1].replace("\u2212", "-")) if found else None


def prose_lines(tex):
    """Lines of the manuscript that are not inside a tabular or table environment, with their line numbers."""
    out, depth = [], 0
    for i, line in enumerate(strip_comments(tex).split("\n"), 1):
        depth += len(re.findall(r"\\begin\{(?:tabular|table)\*?\}", line))
        if depth == 0:
            out.append((i, line))
        depth -= len(re.findall(r"\\end\{(?:tabular|table)\*?\}", line))
        depth = max(depth, 0)
    return out


# ------------------------------------------------------------------ running the checks


def evaluate(c, text, tex_raw):
    """Return (status, shown value, printed text) for one check; status is 'ok', 'MISMATCH' or 'NOT IN TEXT'."""
    kw = c.kw
    if c.kind == "num":
        printed = kw["printed"]
        in_text = normalize(printed) in text
        target = kw["number"] if kw["number"] is not None else last_number(printed)
        if target is None:
            return "NO NUMBER", "", printed
        value = kw["value"] * kw["scale"]
        agree = round(value, kw["decimals"]) == round(float(target), kw["decimals"])
        shown = f"{value:.{kw['decimals'] + 2}f}"
        return ("ok" if agree and in_text else "NOT IN TEXT" if agree else "MISMATCH"), shown, printed
    if c.kind == "exact":
        in_text = normalize(kw["printed"]) in text
        agree = kw["value"] == kw["expected"]
        return ("ok" if agree and in_text else "NOT IN TEXT" if agree else "MISMATCH"), str(kw["value"])[:30], kw["printed"]
    if c.kind == "row":
        return ("ok" if normalize(kw["printed"]) in text else "NOT IN TEXT"), "", kw["printed"]
    if c.kind == "log":
        in_log = normalize(kw["printed"]) in normalize(Path(kw["path"]).read_text(encoding="utf-8"))
        in_text = normalize(kw["printed"]) in text
        return ("ok" if in_log and in_text else "MISMATCH" if not in_log else "NOT IN TEXT"), "", kw["printed"]
    if c.kind == "hash":
        digest = hashlib.sha256(Path(kw["path"]).read_bytes()).hexdigest()
        listed = {Path(p).name: h for h, p in (ln.split()[:2] for ln in Path(kw["listing"]).read_text().splitlines() if ln.strip())}
        return ("ok" if listed.get(Path(kw["path"]).name) == digest else "MISMATCH"), digest[:12], Path(kw["path"]).name
    if c.kind == "forbidden":
        pat = re.compile(kw["pattern"])
        lines = prose_lines(tex_raw) if kw["allow_in_tables"] else list(enumerate(strip_comments(tex_raw).split("\n"), 1))
        hits = [f"line {i}" for i, line in lines if pat.search(line)]
        return ("ok" if not hits else "MISMATCH"), ", ".join(hits[:5]), kw["pattern"]
    raise ValueError(c.kind)


def run(checks_path, selftest=False, coverage=False, quiet=False):
    spec = importlib.util.spec_from_file_location("checks_module", checks_path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(checks_path).resolve().parent))
    spec.loader.exec_module(mod)
    tex_raw = Path(mod.MANUSCRIPT).read_text(encoding="utf-8")
    text = normalize(strip_comments(tex_raw))
    problems = 0
    print(f"{'check':58s} {'stored value':>14s}  printed text")
    for c in mod.CHECKS:
        status, shown, printed = evaluate(c, text, tex_raw)
        problems += status != "ok"
        if not quiet or status != "ok":
            print(f"{c.label[:58]:58s} {shown[:14]:>14s}  {printed[:44]}  [{status}]")
    if selftest:
        print("\nSelf-test: each number check must fail when its stored value is perturbed")
        for c in mod.CHECKS:
            if c.kind != "num":
                continue
            kw = dict(c.kw, value=c.kw["value"] * 1.5 + 1.0)
            status, _, _ = evaluate(Check("num", c.label, **kw), text, tex_raw)
            if status == "ok":
                problems += 1
                print(f"  NOT SENSITIVE: {c.label} still passes after perturbation (decimals too few?)")
        print("  done")
    if coverage:
        printed_all = normalize(" ".join(str(c.kw.get("printed", "")) for c in mod.CHECKS))
        print("\nDecimal numbers in the prose that no check covers (informational):")
        n = 0
        for i, line in prose_lines(tex_raw):
            for m in re.finditer(r"(?<![\w.])\d+\.\d+", line):
                if m.group(0) not in printed_all:
                    n += 1
                    print(f"  line {i}: {m.group(0)}   {normalize(line)[max(0, m.start() - 25):m.end() + 15]}")
        print(f"  {n} uncovered")
    print(f"\n{len(mod.CHECKS)} checks; {problems} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        raise SystemExit(__doc__)
    sys.exit(run(args[0], "--selftest" in sys.argv, "--coverage" in sys.argv, "--quiet" in sys.argv))
