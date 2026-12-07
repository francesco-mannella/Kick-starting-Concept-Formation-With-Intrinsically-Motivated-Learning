#!/usr/bin/env python
"""Write the specification of a yoked-control sweep: settings, every run parameter and option, run status and outputs."""
import platform
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np

import episode_record as er
from size_effect import parse_seeds

REPO = Path(__file__).resolve().parent.parent
STAGES = {"parasite": "active + yoked", "former": "former-yoked"}


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=REPO).stdout.strip()


def last_checkpoint(root, name):
    found = sorted(Path(root).resolve().glob(f"{name}/simulations/{name}/storage/*/main.dump.npy"))
    return found[-1] if found else None


def parameters(path):
    import __main__

    import box2dsim  # noqa: F401

    from SMMain import Main

    __main__.Main = Main
    params = np.load(path, allow_pickle=True)[0].params
    return {k: repr(v.tolist() if isinstance(v, np.ndarray) else v) for k, v in sorted(vars(params).items())}


def table(header, rows):
    cells = lambda row: "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in row) + " |"
    return [cells(header), "|" + "---|" * len(header)] + [cells(r) for r in rows] + [""]


def main():
    p = er.common_parser(__doc__)
    p.add_argument("--option", action="append", default=[], metavar="KEY=VALUE", help="Condition option passed to the runs")
    p.add_argument("--command", action="append", default=[], help="Launch command as executed")
    p.add_argument("--note", action="append", default=[], help="Failed seed, skipped step or deviation")
    a = p.parse_args()
    seeds = parse_seeds(a.seeds)
    runs, params = [], {}
    for stage in STAGES:
        for s in seeds:
            name = f"{stage}_{s:03d}"
            dump = last_checkpoint(a.root, name)
            status = Path(a.root, name, "status")
            runs.append((name, STAGES[stage], status.read_text().strip() if status.is_file() else "not run",
                         int(dump.parent.name) if dump else "-"))
            if dump:
                params[name] = parameters(dump)
    if not params:
        p.error(f"no trained runs under {a.root}")

    L = [f"# Yoked-control sweep: {a.name} (`{a.id}`)", "", a.desc, "", "## Sweep", ""]
    L += table(("item", "value"), [
        ("report written", datetime.now().isoformat(" ", "minutes")), ("machine", platform.node()),
        ("python", platform.python_version()), ("code at report time", f"{git('rev-parse', 'HEAD')} ({git('branch', '--show-current')})"),
        ("uncommitted changes in src/ and tools/", git("status", "--short", "--", "src", "tools") or "none"),
        ("root", Path(a.root).resolve()), ("analysis outputs", Path(a.out).resolve()), ("seeds", a.seeds),
        ("analysed epoch", a.epoch)])
    L += ["## Condition options", ""] + ([f"- `{o}`" for o in a.option] or ["none (params.py defaults)"]) + [""]
    L += ["## Launch commands", ""] + (["```", *a.command, "```"] if a.command else ["not recorded"]) + [""]
    L += ["## Runs", ""] + table(("run", "stage", "status", "last checkpoint"), runs)
    for stage, label in STAGES.items():
        group = {n: v for n, v in params.items() if n.startswith(stage)}
        if not group:
            continue
        keys = sorted(set().union(*group.values()))
        shared = [k for k in keys if len({v.get(k) for v in group.values()}) == 1]
        L += [f"## Parameters: {label} ({len(group)} runs)", ""]
        L += table(("parameter", "value"), [(k, f"`{next(iter(group.values()))[k]}`") for k in shared])
        varying = [k for k in keys if k not in shared]
        if varying:
            L += ["Parameters that differ between runs:", ""]
            L += table(("run", *varying), [(n, *[f"`{v.get(k)}`" for k in varying]) for n, v in group.items()])
    L += ["## Notes", ""] + ([f"- {n}" for n in a.note] or ["none"]) + [""]
    out = REPO / "reports" / "yoked_control" / f"{a.id}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L))
    print(out)


if __name__ == "__main__":
    main()
