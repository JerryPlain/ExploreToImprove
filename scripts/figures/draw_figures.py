"""Set the paper figures of the README with LaTeX, as PDF and PNG in docs/assets.

    python scripts/figures/draw_figures.py [pipeline rescue ideas practice]

All numbers come from study/results.json, docs/data/small_task.json and docs/demo/data/study.json. The photos show scene 3
of the demo page and one failure of the RoboMimic study. Needs ``pdflatex`` with TikZ, and PyMuPDF for the PNG.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / "docs" / "assets"
SMALL = json.loads((ROOT / "docs/data/small_task.json").read_text())
STUDY = json.loads((ROOT / "study/results.json").read_text())
IDEAS = json.loads((ROOT / "docs/demo/data/study.json").read_text())["ideas"]


def macros(values: dict[str, object]) -> str:
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items())


def pipeline() -> str:
    rounds = SMALL["practice"]
    old, first = rounds["own_failed"][:2]
    demonstrations, episodes = (round(row["episodes"]["value"]) for row in (old, first))
    values = {
        "theFailures": f"{first['failed']['value']:.0f}",
        "theDemonstrations": demonstrations,
        "theEpisodes": episodes,
        "theNew": episodes - demonstrations,
    }
    for name, solved in (
        ("Before", old["solved"]),
        ("Own", first["solved"]),
        ("Shown", rounds["shown_failed"][1]["solved"]),
    ):
        values |= {f"success{name}": solved["value"], f"low{name}": solved["low"], f"high{name}": solved["high"]}
        values[f"say{name}"] = f"{solved['value']:.0f}"
    return macros(values)


def places(number: dict) -> str:
    return "".join(f"{{{number[key]:.2f}}}" for key in ("value", "low", "high"))


def rescue() -> str:
    """How many failures can be saved, and how often a rescue works a second time."""
    luck, again = STUDY["skill_or_luck"], SMALL["look_back"]["again"]
    saved = {task: STUDY["saved_from_the_middle"][task.lower()]["saved_share"] for task in ("Square", "Transport")}
    saved["small task"] = SMALL["look_back"]["saved_after_the_start"]
    tries = {
        name: (luck[name.lower()]["fresh_perturbation"], luck[name.lower()]["replay"])
        for name in ("Square", "Transport")
    }
    tries["small task"] = (again["fresh"], again["same"])
    shares = [
        f"\\share{{{4.42 - 0.42 * i:.2f}}}{{{task}}}{places(number)}{{{number['value']:.0f}}}"
        for i, (task, number) in enumerate(saved.items())
    ]
    pairs = [
        f"\\again{{{1.68 - 0.42 * i:.2f}}}{{{task}}}{places(new)}{places(same)}"
        for i, (task, (new, same)) in enumerate(tries.items())
    ]
    return macros({"sharesSaved": "\n".join(shares), "sharesAgain": "\n".join(pairs)})


def ideas() -> str:
    """The rows of the demo page's list, group by group from the top down."""
    lines, y = [], 0.0
    for group in IDEAS:
        lines.append(f"\\node[title] at (0,{y:.2f}) {{{group['title']}}};")
        y -= 0.42
        for row in group["rows"]:
            low, high = row["ends"]
            colour = "works" if low > 0 else "fails" if high < 0 else "soft"
            says = f"{row['value']:+.1f}".replace("-", "$-$")
            name = row["name"].replace("SOE's", "SOE's").replace("%", "\\%")
            lines.append(
                f"\\result{{{y:.2f}}}{{{name}}}{{{row['task']}}}{{{row['value']}}}{{{low}}}{{{high}}}{{{colour}}}{{{says}}}"
            )
            y -= 0.355
        y -= 0.24
    return macros({"theRows": "\n".join(lines), "theTop": 0.3, "theBottom": f"{y + 0.4:.2f}"})


def whole(number: float) -> str:
    """Rounded as people do it: 10.5 becomes 11."""
    return str(math.floor(number + 0.5))


def curve(look: str, colour: str, points: list[tuple[float, dict]]) -> list[str]:
    """A line through all points, and a dot with its interval at each of them but the first, where all lines begin."""
    path = " -- ".join(f"({x:.1f},{number['value']:.2f})" for x, number in points)
    dots = (
        f"\\interval{{{colour}}}" + "".join(f"{{{x:.1f},{number[key]:.2f}}}" for key in ("value", "low", "high"))
        for x, number in points[1:]
    )
    return [f"\\draw[rounds, {colour}, {look}] {path};", *dots]


def practice() -> str:
    """Success over the number of episodes, and the scenes that a policy solves never, sometimes and always."""
    small, square, surer = SMALL["practice"], STUDY["practice"], STUDY["surer"]
    curves = []
    for way, look, colour in (
        ("shown_solved", "their successes", "shown"),
        ("shown_failed", "their failures", "shown"),
        ("own_solved", "their successes", "works"),
        ("own_failed", "their failures", "works"),
    ):
        curves += curve(look, colour, [(row["episodes"]["value"], row["solved"]) for row in small[way]])
    curves += curve("", "ink", [(40, small["own_failed"][0]["solved"])] * 2)[1:]

    learned = [60]
    for number in range(3):
        learned.append(learned[-1] + square["rounds"][str(number)]["rescued"]["value"])
    own = [(x, square["rounds"][str(number)]["success"]) for number, x in enumerate(learned)]
    people = [(int(count), square["base"][count]) for count in ("60", "144", "300")]
    both = curve("", "shown", people) + curve("", "works", own) + curve("", "ink", own[:1] * 2)[1:]

    rows, y = [], 4.1
    for task, policies in (
        ("Small task", (("before", small["own_failed"][0]), ("3 rounds, its own", small["own_failed"][3]), ("3 rounds, shown", small["shown_failed"][3]))),
        ("Square", (("before", surer["square"]["base"]), ("3 rounds, its own", surer["square"]["round_3"]), ("300 demonstrations", surer["square"]["people_300"]))),
        ("Transport", (("before", surer["transport"]["base"]), ("1 round, its own", surer["transport"]["own_retries"]))),
    ):  # fmt: skip
        rows.append(f"\\node[small, anchor=base west] at (-108,{y + 0.055:.2f}) {{\\textbf{{{task}}}}};")
        for name, policy in policies:
            never, always = policy["never"]["value"], policy["always"]["value"]
            says = whole(never) if never >= 7 else ""
            rows.append(
                f"\\scenes{{{y:.2f}}}{{{name}}}{{{never:.2f}}}{{{100 - never - always:.2f}}}{{{always:.2f}}}{{{says}}}{{{whole(always)}}}"
            )
            y -= 0.38
        y -= 0.2
    return macros({"curvesSmall": "\n".join(curves), "curvesSquare": "\n".join(both), "sceneRows": "\n".join(rows)})


def draw(name: str, dpi: int = 330) -> None:
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "results.tex").write_text(globals()[name]())
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        paths = os.environ | {"TEXINPUTS": f"{folder}:{os.environ.get('TEXINPUTS', '')}:"}
        done = subprocess.run(
            [*command, f"{name}.tex"], cwd=HERE, env=paths, capture_output=True, text=True, errors="replace"
        )
        if done.returncode:
            raise SystemExit(done.stdout[-3000:])
        shutil.copy(Path(folder) / f"{name}.pdf", ASSETS / f"{name}.pdf")
    with pymupdf.open(ASSETS / f"{name}.pdf") as document:
        document[0].get_pixmap(dpi=dpi).save(ASSETS / f"{name}.png")
    print(ASSETS / f"{name}.png")


if __name__ == "__main__":
    for figure in sys.argv[1:] or ("pipeline", "rescue", "ideas", "practice"):
        draw(figure)
