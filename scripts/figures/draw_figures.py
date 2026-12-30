"""Set the paper figures of the README with LaTeX, as PDF and PNG in docs/assets, and the drawings of the page as SVG.

    python scripts/figures/draw_figures.py [sources soe explore learn rescue practice ideas page]

All numbers come from study/results.json and docs/demo/data/study.json. The photos show one failure of the study on
RoboMimic's Square. Needs ``pdflatex`` with TikZ, and PyMuPDF for PNG and SVG.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ASSETS = ROOT / "docs" / "assets"
STUDY = json.loads((ROOT / "study/results.json").read_text())
SHOWN = json.loads((ROOT / "docs/demo/data/study.json").read_text())  # what the page shows


def macros(values: dict[str, object]) -> str:
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items())


def sources() -> str:
    """What each of the three places gives, and how much variety there is."""
    first = [STUDY["practice"]["plain"]["gain"]["value"], STUDY["first_loop"]["own_retries"]["gain"]["value"]]
    own, shown = (STUDY["yardstick"][f"{whose}_minus_before"]["value"] for whose in ("own", "shown"))
    values = {
        "thePlainLow": whole(min(first)),
        "thePlainHigh": whole(max(first)),
        "theExplore": whole(STUDY["reproduction"]["square"]["SOE_minus_DP"]["value"]),
        "gainOwn": f"{own:.2f}",
        "gainShown": f"{shown:.2f}",
        "sayGainOwn": whole(own),
        "sayGainShown": whole(shown),
        "theShare": in_words(own / shown),
    }
    rounds, few = STUDY["practice"]["rounds"], STUDY["picking"]["spread_20"]
    for name, distance in (
        ("Before", rounds["0"]["spread"]),
        ("After", rounds["3"]["spread"]),
        ("Few", few["own"]),
        ("FewExplored", few["perturbed"]),
    ):
        values |= {f"apart{name}": f"{distance['value']:.3f}", f"sayApart{name}": f"{distance['value']:.1f}"}
    return macros(values)


def in_words(share: float) -> str:
    """The nearest simple share."""
    names = {
        1 / 4: "a quarter",
        1 / 3: "a third",
        2 / 5: "two fifths",
        1 / 2: "half",
        3 / 5: "three fifths",
        2 / 3: "two thirds",
    }
    return names[min(names, key=lambda value: abs(value - share))]


def soe() -> str:
    """How many scenes the first policy solves, and how far apart its plans are with and without SOE."""
    distance = STUDY["picking"]["spread_20"]
    solved = STUDY["reproduction"]["square"]["SOE"]["before"]["value"]
    return macros(
        {
            "theSolvedDots": round(20 * solved / 100),
            "theApartOwn": f"{distance['own']['value']:.1f}",
            "theApartSoe": f"{distance['perturbed']['value']:.1f}",
        }
    )


def explore() -> str:
    """How many tries work when the policy tries again and when it explores, from the hardest failures to the easiest."""
    values = {}
    for name, task in zip(("transportLines", "squareLines"), SHOWN["exploring"], strict=True):
        ways = (("every", "fails"), ("itself", "ink"), ("every_second", "works"))  # the last one lies on top
        lines = []
        for way, colour in ways:  # the bands first
            over = [f"({x},{high})" for x, (_, _, high) in enumerate(task[way])]
            under = [f"({x},{low})" for x, (_, low, _) in reversed(list(enumerate(task[way])))]
            lines.append(f"\\fill[{colour}, opacity=0.11] {' -- '.join(over + under)} -- cycle;")
        for way, colour in ways:
            points = " -- ".join(f"({x},{value})" for x, (value, _, _) in enumerate(task[way]))
            lines.append(f"\\draw[shares, {colour}] {points};")
            lines += [
                f"\\fill[{colour}, draw=paper, line width=0.4pt] ({x},{value}) circle[radius=0.8mm];"
                for x, (value, _, _) in enumerate(task[way])
            ]
        values[name] = "\n".join(lines)
    retries, second = STUDY["first_loop"]["retries"], STUDY["exploring"]
    for name, number in (
        ("Itself", retries["policy"]),
        ("Every", retries["perturbed"]),
        ("Blurred", second["path_only"]["success"]),
        ("Second", second["every_other"]["success"]),
    ):
        values |= {f"the{name}": f"{number['value']:.2f}", f"say{name}": whole(number["value"])}
    return macros(values)


def learn() -> str:
    """What a policy learns from its own retries, and what it learns when it explores in them."""
    result, before = STUDY["practised_exploring"], STUDY["yardstick"]["before"]
    ways, lines = (("own", "ink"), ("explored", "works")), []
    curves = {way: [result["rescued_within"][str(tries)][way] for tries in range(1, 11)] for way, _ in ways}
    for way, colour in ways:  # the bands first
        over = [f"({x},{number['high']:.2f})" for x, number in enumerate(curves[way], 1)]
        under = [f"({x},{number['low']:.2f})" for x, number in reversed(list(enumerate(curves[way], 1)))]
        lines.append(f"\\fill[{colour}, opacity=0.11] {' -- '.join(over + under)} -- cycle;")
    for way, colour in ways:
        points = [f"({x},{number['value']:.2f})" for x, number in enumerate(curves[way], 1)]
        lines.append(f"\\draw[shares, {colour}] {' -- '.join(points)};")
        lines += [f"\\fill[{colour}, draw=paper, line width=0.4pt] {point} circle[radius=0.6mm];" for point in points]
        above = 6 if way == "explored" else -9.5
        lines.append(
            f"\\node[small, text={colour}, anchor=base east] at (10.3,{curves[way][-1]['value'] + above:.2f}) {{\\textbf{{{whole(curves[way][-1]['value'])}}}}};"
        )
    success = [(before["success"], before["each"], "ink!60!paper")]
    success += [(result["success"][way], result["success"][way]["each"], colour) for way, colour in ways]
    never = [(result["never"][way], result["never"][way]["each"], colour) for way, colour in ways]
    return macros({"rescued": "\n".join(lines), "learned": slopes(success), "unsolved": slopes(never)})


def slopes(columns: list[tuple[dict, list[float], str]]) -> str:
    """Every repetition as a thin line from policy to policy, and the averages with their intervals."""
    lines = [
        f"\\draw[line] {' -- '.join(f'({x},{value:.2f})' for x, value in enumerate(each))};"
        for each in zip(*(values for _, values, _ in columns), strict=True)
    ]
    for x, (number, values, colour) in enumerate(columns):
        lines += [f"\\fill[{colour}!45] ({x},{value:.2f}) circle[radius=0.045cm];" for value in values]
        lines.append(f"\\interval{{{colour}}}{places_at(x, number)}")
        lines.append(
            f"\\node[small, anchor=west, text={colour}, fill=paper, fill opacity=0.8, text opacity=1, inner sep=0.6pt] at ({x + 0.1},{number['value']:.2f}) {{\\textbf{{{whole(number['value'])}}}}};"
        )
    return "\n".join(lines)


def places(number: dict) -> str:
    return "".join(f"{{{number[key]:.2f}}}" for key in ("value", "low", "high"))


def rescue() -> str:
    """How many failures are saved from their middle, and how often a rescue works a second time."""
    middle, luck, saved, again = STUDY["saved_from_the_middle"], STUDY["skill_or_luck"], [], []
    for row, task in enumerate(("Square", "Transport")):
        for lines, top, numbers, ways in (
            (saved, 4.0, middle[task.lower()]["saved_by"], ("fresh_noise_again", "one_chunk")),
            (again, 1.62, luck[task.lower()], ("fresh_perturbation", "replay")),
        ):
            first, second = (places(numbers[way]) for way in ways)
            lines.append(f"\\pair{{{top - 0.5 * row:.2f}}}{{{task}}}{first}{second}")
    return macros({"sharesSaved": "\n".join(saved), "sharesAgain": "\n".join(again)})


def ideas() -> str:
    """The rows of the page's list, group by group from the top down."""
    lines, y = [], 0.0
    for group in SHOWN["ideas"]:
        lines.append(f"\\node[title] at (0,{y:.2f}) {{{group['title']}}};")
        y -= 0.42
        for row in group["rows"]:
            low, high = row["ends"]
            colour = "works" if low > 0 else "fails" if high < 0 else "soft"
            says = f"{row['value']:+.1f}".replace("-", "$-$")
            if row["name"]:
                lines.append(f"\\idea{{{y:.2f}}}{{{row['name']}}}{{{row['against']}}}")
            lines.append(
                f"\\result{{{y:.2f}}}{{{row['task']}}}{{{row['value']}}}{{{low}}}{{{high}}}{{{colour}}}{{{says}}}"
            )
            y -= 0.355
        y -= 0.24
    return macros({"theRows": "\n".join(lines), "theTop": 0.3, "theBottom": f"{y + 0.4:.2f}"})


def whole(number: float) -> str:
    """Rounded as people do it: 10.5 becomes 11."""
    return str(math.floor(number + 0.5))


def practice() -> str:
    """The scenes that a policy solves never, sometimes and always, how alike its plans become, and the yardstick."""
    surer, rounds, same = STUDY["surer"], STUDY["practice"]["rounds"], STUDY["yardstick"]
    rows, y = [], 4.02
    for task, policies in (
        ("Square", (("before", "base"), ("round 1", "round_1"), ("round 2", "round_2"), ("round 3", "round_3"))),
        ("Transport", (("before", "base"), ("round 1", "own_retries"))),
    ):
        rows.append(f"\\node[small, anchor=base west] at (0,{y + 0.055:.2f}) {{\\textbf{{{task}}}}};")
        for name, policy in policies:
            y -= 0.4
            never, always = (surer[task.lower()][policy][end]["value"] for end in ("never", "always"))
            says = whole(never) if never >= 7 else ""
            rows.append(
                f"\\scenes{{{y:.2f}}}{{{name}}}{{{never:.2f}}}{{{100 - never - always:.2f}}}{{{always:.2f}}}{{{says}}}{{{whole(always)}}}"
            )
        y -= 0.56

    solved = [rounds[str(number)]["success"] for number in range(4)]
    success = ["\\draw[rounds, works] " + " -- ".join(f"({x},{n['value']:.2f})" for x, n in enumerate(solved)) + ";"]
    for x, number in enumerate(solved):
        success.append(f"\\interval{{{'works' if x else 'ink'}}}{places_at(x, number)}")
        success.append(
            f"\\node[small, anchor=west] at ({x + 0.07},{number['value'] - 3.4:.2f}) {{\\textbf{{{whole(number['value'])}}}}};"
        )
    apart = []
    for x in range(4):
        distance, colour = rounds[str(x)]["spread"]["value"], "works!75" if x else "ink!45!paper"
        apart.append(f"\\fill[{colour}] ({x - 0.17},0) rectangle ({x + 0.17},{distance:.3f});")
        apart.append(f"\\node[small, anchor=south] at ({x},{distance:.3f}) {{\\textbf{{{distance:.1f}}}}};")

    each = [same[policy]["each"] for policy in ("before", "own", "shown")]
    lines = [f"\\draw[line] (0,{a:.2f}) -- (1,{b:.2f}) -- (2,{c:.2f});" for a, b, c in zip(*each)]
    for place, (policy, colour) in enumerate((("before", "ink"), ("own", "works"), ("shown", "shown"))):
        number = same[policy]["success"]
        lines += [
            f"\\fill[{colour}!45] ({place},{value:.2f}) circle[radius=0.045cm];" for value in same[policy]["each"]
        ]
        lines.append(f"\\interval{{{colour}}}{places_at(place, number)}")
        lines.append(
            f"\\node[small, anchor=west, text={colour}] at ({place + 0.1},{number['value']:.2f}) {{\\textbf{{{whole(number['value'])}}}}};"
        )
    parts = {"sceneRows": rows, "successByRound": success, "apartByRound": apart, "sameScenes": lines}
    return macros({name: "\n".join(part) for name, part in parts.items()})


def places_at(x: float, number: dict) -> str:
    return "".join(f"{{{x},{number[key]:.2f}}}" for key in ("value", "low", "high"))


# the drawings of the page: file, and what is drawn. Those that stand side by side have the same size.
SIDE_BY_SIDE = "\\useasboundingbox (0,-0.02) rectangle (5.35,{});"
PAGE = {
    "own": SIDE_BY_SIDE.format(1.98) + "\\drawOwn",
    "close": SIDE_BY_SIDE.format(1.98) + "\\drawClose",
    "else": SIDE_BY_SIDE.format(1.98) + "\\drawElse",
    "alike": SIDE_BY_SIDE.format(1.66) + "\\bench\\alike\\hand",
    "varied": SIDE_BY_SIDE.format(1.66) + "\\bench\\varied\\hand",
    "loop": "\\drawLoop",
    "path": "\\drawPath",
}


def typeset(document: Path, results: str) -> pymupdf.Document:
    """The PDF that LaTeX makes of a document."""
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "results.tex").write_text(results)
        command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={folder}"]
        paths = os.environ | {"TEXINPUTS": f"{folder}:{HERE}:{os.environ.get('TEXINPUTS', '')}:"}
        done = subprocess.run(
            [*command, str(document)], cwd=HERE, env=paths, capture_output=True, text=True, errors="replace"
        )
        if done.returncode:
            raise SystemExit(done.stdout[-3000:])
        return pymupdf.open("pdf", (Path(folder) / f"{document.stem}.pdf").read_bytes())


def draw(name: str, dpi: int = 330) -> None:
    if name == "page":
        return draw_for_the_page()
    with typeset(HERE / f"{name}.tex", globals()[name]()) as document:
        document.save(ASSETS / f"{name}.pdf")
        document[0].get_pixmap(dpi=dpi).save(ASSETS / f"{name}.png")
    print(ASSETS / f"{name}.png")


def draw_for_the_page() -> None:
    """The same drawings in light colours for the dark page, without words around them."""
    for name, what in PAGE.items():
        with tempfile.TemporaryDirectory() as folder:
            document = Path(folder) / f"{name}.tex"
            document.write_text(
                "\\def\\dark{1}\\input{style}\\input{results}\\input{drawings}"
                f"\\begin{{document}}\\begin{{paperfigure}}{what}\\end{{paperfigure}}\\end{{document}}"
            )
            with typeset(document, soe()) as drawing:
                (ASSETS / f"draw-{name}.svg").write_text(drawing[0].get_svg_image(text_as_path=True))
    print(", ".join(f"draw-{name}.svg" for name in PAGE))


if __name__ == "__main__":
    for figure in sys.argv[1:] or ("sources", "soe", "explore", "learn", "rescue", "practice", "ideas", "page"):
        draw(figure)
