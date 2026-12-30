"""Set the paper figures of the README with LaTeX, as PDF and PNG in docs/assets, and the drawings of the page as SVG.

    python scripts/figures/draw_figures.py [overview rounds soe moment explore learn sources ideas page]

All numbers come from study/results.json and docs/demo/data. The pictures of the robot show attempts of the small policy
on RoboMimic's Square. Needs ``pdflatex`` with TikZ, and PyMuPDF for PNG and SVG.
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
DEMONSTRATIONS = 60  # of the first policy on Square
SHOWN = json.loads((ROOT / "docs/demo/data/study.json").read_text())  # what the page shows
REPAIRED = json.loads((ROOT / "docs/demo/data/repairs.json").read_text())["failures"][0]  # one failure second by second
PICTURES = (1, 4, 7, 12)  # its seconds in photos/moment-0.png to moment-3.png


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
        ways = (
            ("every", "explores!40!paper"),
            ("itself", "ink"),
            ("every_second", "explores"),
        )  # the last one lies on top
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
    ways, lines = (("own", "ink"), ("explored", "explores")), []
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


def moment() -> str:
    """One failure second by second, the failures that one changed second rescues, and what a stored rescue is worth."""
    failure, middle, stored = REPAIRED, STUDY["saved_from_the_middle"], STUDY["skill_or_luck"]
    saved, again = [], []
    for row, task in enumerate(("square", "transport")):
        numbers, many = middle[task]["lost_midway_saved_beyond"], round(middle[task]["lost_midway"]["value"])
        alone, changed = (round(numbers[way]["value"]) for way in ("fresh_noise_again", "one_chunk"))
        width = [f"{BAR * number / many:.2f}" for number in (alone, changed)]
        saved.append(
            pair(5.3 - 0.76 * row, task.capitalize(), width, [f"{number} of {many}" for number in (alone, changed)])
        )
    transfer = STUDY["transfer"]
    for row, (name, new, same) in enumerate(
        (
            ("Square,\\\\same state", stored["square"]["fresh_perturbation"], stored["square"]["same_latent_noise"]),
            (
                "Transport,\\\\same state",
                stored["transport"]["fresh_perturbation"],
                stored["transport"]["same_latent_noise"],
            ),
            ("Transport,\\\\similar state", transfer["fresh_there"], transfer["borrowed"]),
        )
    ):
        width = [f"{BAR * number['value'] / 100:.2f}" for number in (new, same)]
        again.append(pair(2.12 - 0.78 * row, name, width, [whole(number["value"]) for number in (new, same)]))
    tries = {
        way: "\n".join(f"\\tries{{{s}}}{{{y}}}{{{n}}}" for s, n in enumerate(failure[way]))
        for way, y in (("alone", 2.52), ("changed", 0.92))
    }
    return macros(
        {
            "theSecond": failure["second"],
            "thePictures": "\n".join(
                f"\\moment{{{place}}}{{{second}}}{{{place}}}" for place, second in enumerate(PICTURES)
            ),
            "aloneTries": tries["alone"],
            "changedTries": tries["changed"],
            "savedBars": "\n".join(saved),
            "storedBars": "\n".join(again),
        }
    )


BAR = 2.75  # cm for all failures, or for 100 %


def pair(y: float, name: str, widths: list[str], says: list[str]) -> str:
    return f"\\pair{{{y:.2f}}}{{{name}}}{{{widths[0]}}}{{{widths[1]}}}{{{says[0]}}}{{{says[1]}}}"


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


def rounds() -> str:
    """The success after each round, and the test scenes that are solved in none, some and all of five attempts."""
    surer, after = STUDY["surer"], STUDY["practice"]["rounds"]
    bars, y = [], 4.02
    for task, policies in (
        ("Square", (("start", "base"), ("round 1", "round_1"), ("round 2", "round_2"), ("round 3", "round_3"))),
        ("Transport", (("start", "base"), ("round 1", "own_retries"))),
    ):
        bars.append(f"\\node[small, anchor=base west] at (0,{y + 0.055:.2f}) {{\\textbf{{{task}}}}};")
        for name, policy in policies:
            y -= 0.4
            never, always = (surer[task.lower()][policy][end]["value"] for end in ("never", "always"))
            says = whole(never) if never >= 7 else ""
            bars.append(
                f"\\scenes{{{y:.2f}}}{{{name}}}{{{never:.2f}}}{{{100 - never - always:.2f}}}{{{always:.2f}}}{{{says}}}{{{whole(always)}}}"
            )
        y -= 0.56

    def line(numbers: list[dict], colour: str, above: bool) -> str:
        points = " -- ".join(f"({x},{number['value']:.2f})" for x, number in enumerate(numbers))
        drawn = [f"\\draw[rounds, {colour}] {points};"]
        side, shift = ("south east", 0.6) if above else ("north west", -0.6)
        for x, number in enumerate(numbers):
            drawn.append(f"\\interval{{{colour}}}{places_at(x, number)}")
            text = f"\\textbf{{{whole(number['value'])}}}"
            drawn.append(
                f"\\node[small, anchor={side}, text={colour}] at ({x},{number['value'] + shift:.2f}) {{{text}}};"
            )
        return "\n".join(drawn)

    motions = []
    for number in range(4):
        y, far = 3.62 - 0.42 * number, after[str(number)]["spread"]["value"]
        motions.append(
            f"\\node[small, anchor=base west] at (0,{y + 0.055:.2f}) {{{'start' if number == 0 else f'round {number}'}}};"
        )
        motions.append(f"\\fill[ink!45!paper] (1.1,{y:.2f}) rectangle ++({1.25 * far:.2f},0.27);")
        motions.append(f"\\node[small, anchor=base west] at ({1.17 + 1.25 * far:.2f},{y + 0.055:.2f}) {{{far:.1f}}};")
    loop = STUDY["first_loop"]
    return macros(
        {
            "motionRows": "\n".join(motions),
            "sceneRows": "\n".join(bars),
            "successByRound": line([after[str(number)]["success"] for number in range(4)], "works", above=True),
            "transportByRound": line([loop["base"], loop["own_retries"]["success"]], "ink!62!paper", above=False),
        }
    )


def overview() -> str:
    """The numbers of the first round, the training data and the success round by round, and one failure from second to second."""
    after, episodes = STUDY["practice"]["rounds"], [DEMONSTRATIONS]
    for number in range(3):
        episodes.append(episodes[-1] + int(after[str(number)]["rescued"]["value"]))
    first = [STUDY["practice"]["plain"]["gain"]["value"], STUDY["first_loop"]["own_retries"]["gain"]["value"]]
    data, success = [], []
    for number, count in enumerate(episodes):
        y = 1.6 - 0.44 * number
        data.append(
            f"\\node[tiny text, anchor=base east] at (0.86,{y + 0.06:.2f}) {{{'start' if number == 0 else f'round {number}'}}};"
        )
        data.append(f"\\fill[person!85!paper] (0.94,{y:.2f}) rectangle ++({0.0055 * DEMONSTRATIONS:.3f},0.26);")
        if number:
            data.append(
                f"\\fill[works!85!paper] ({0.94 + 0.0055 * DEMONSTRATIONS:.3f},{y:.2f}) rectangle ++({0.0055 * (count - DEMONSTRATIONS):.3f},0.26);"
            )
        data.append(f"\\node[tiny text, anchor=base west] at ({0.98 + 0.0055 * count:.3f},{y + 0.06:.2f}) {{{count}}};")
    values = [after[str(number)]["success"]["value"] for number in range(4)]
    at = [(0.5 + 0.7 * number, 0.55 + 0.075 * (value - 55)) for number, value in enumerate(values)]
    success.append(
        f"\\draw[works, line width=1.2pt, line join=round] {' -- '.join(f'({x:.2f},{y:.2f})' for x, y in at)};"
    )
    for number, ((x, y), value) in enumerate(zip(at, values, strict=True)):
        success.append(f"\\fill[works, draw=paper, line width=0.4pt] ({x:.2f},{y:.2f}) circle[radius=0.85mm];")
        beside = y + 0.15 if number else y - 0.32  # the line goes up from the first point
        success.append(
            f"\\node[small, anchor=base, text=works] at ({x:.2f},{beside:.2f}) {{\\textbf{{{whole(value)}\\,\\%}}}};"
        )
        success.append(f"\\node[tiny text, anchor=base] at ({x:.2f},0.16) {{{'start' if number == 0 else number}}};")
    return macros(
        {
            "theDemonstrations": DEMONSTRATIONS,
            "theFailures": round(after["0"]["failures"]["value"]),
            "theRescued": round(after["0"]["rescued"]["value"]),
            "theFirst": whole(values[0]),
            "theLast": whole(values[-1]),
            "thePlainLow": whole(min(first)),
            "thePlainHigh": whole(max(first)),
            "trainingData": "\n".join(data),
            "successOverRounds": "\n".join(success),
            "oneSecond": one_second(),
        }
    )


def one_second() -> str:
    """How many of ten tries work from each second of a failure, and what changing the decisive second brings."""
    alone, second = REPAIRED["alone"], REPAIRED["second"]
    drawn = []
    for s, good in enumerate(alone):
        x, height = 9.1 + 0.2 * s, 0.17 * good
        if good:
            drawn.append(f"\\fill[works!88!paper] ({x + 0.012:.3f},2.3) rectangle ++(0.176,{height:.3f});")
        if good < 10:
            drawn.append(
                f"\\fill[fails!42!paper] ({x + 0.012:.3f},{2.3 + height:.3f}) rectangle ++(0.176,{1.7 - height:.3f});"
            )
    at = 9.1 + 0.2 * second
    drawn.append(f"\\draw[explores, line width=1.1pt] ({at:.2f},1.72) -- ({at:.2f},4.08);")
    drawn.append("\\node[tiny text, anchor=base west] at (9.08,4.2) {ten tries from each second};")
    drawn.append(
        f"\\timebar{{9.1}}{{1.78}}{{4.0}}{{\\fill[ink!10!paper] (0,0) rectangle ({second / 20},0.24);"
        f"\\fill[explores!90!paper] ({second / 20},0) rectangle ++(0.05,0.24);}}"
    )
    middle = STUDY["saved_from_the_middle"]
    numbers = [middle[task]["lost_midway_saved_beyond"] for task in ("square", "transport")]
    itself, changed = (
        round(sum(number[way]["value"] for number in numbers)) for way in ("fresh_noise_again", "one_chunk")
    )
    many = round(sum(middle[task]["lost_midway"]["value"] for task in ("square", "transport")))
    drawn.append("\\shot{13.4}{2.3}{4.0}{changed}")
    drawn.append(
        "\\node[small, anchor=north west, align=left, text width=4.05cm, inner sep=0pt] at (9.1,1.62)"
        f"{{We go back to every second of a failed attempt, and the policy tries again. Here it always fails from second {second} on.}};"
    )
    drawn.append(
        "\\node[small, anchor=north west, align=left, text width=4.05cm, inner sep=0pt] at (13.4,2.1)"
        "{Now it explores in this one second. The policy does the rest by itself.\\\\[1.5pt]"
        f"\\textcolor{{works}}{{\\textbf{{Rescues {changed} of {many} failures}}}} that were decided on the way. The policy alone rescues {itself}.}};"
    )
    return "\n".join(drawn)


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
            raise SystemExit(
                "\n".join(line for line in done.stdout.splitlines() if line.startswith(("!", "l.")))[-1500:]
            )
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
    for figure in sys.argv[1:] or (
        "overview",
        "rounds",
        "soe",
        "moment",
        "explore",
        "learn",
        "sources",
        "ideas",
        "page",
    ):
        draw(figure)
