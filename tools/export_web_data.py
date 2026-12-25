"""Turns the saved studies into the project page's data and README.md.

python3 -m tools.export_web_data <page folder> <projects.json>

Run the studies, `python3 -m pytest -q tests > results/tests.txt` and
`sh tools/same_bits.sh > results/same_bits.txt` first. It stops if a result no longer supports what
the page says.
"""

import re
import shutil
import sys
from pathlib import Path

import numpy as np

import rve

from .detect import NAMES
from .page_export import require, study, write

SLUG = "robot-vision-engine"
TITLES = {"small": "Small network", "large": "Large network"}
SIDE = 416
EXAMPLES = 64
RANDOM_NETWORKS = 120


def points(accuracy, label):
    """The score from 0 to 100."""
    return 100 * accuracy["cases"][label]["precision"]


def table(columns, rows):
    return {"type": "table", "columns": columns, "rows": rows}


def one(value):
    return f"{value:.1f}"


def same_bits():
    lines = re.findall(r"^([0-9a-f]{16}) +(.+)$", Path("results/same_bits.txt").read_text(), re.M)
    require(len(lines) == 5 and len({bits for bits, _ in lines}) == 1, "the processors disagree")
    return lines


def size_row(accuracy, networks, side):
    row = [f"{side} px"]
    for name in TITLES:
        row.append(one(points(accuracy, f"{name}, engine fitted {side}")))
        row.append(f"{networks[name]['fitted'][side]:.1f} ms")
    return row


def charts(accuracy, speed):
    networks = speed["networks"]
    kinds = {
        "Original": "original",
        "My engine, 8-bit": "engine",
        "ONNX Runtime, 8-bit": "ONNX Runtime 8-bit",
    }
    timed = {
        "ONNX Runtime, original": "ONNX Runtime",
        "ONNX Runtime, 8-bit": "ONNX Runtime 8-bit",
        "My engine, 8-bit": "engine",
    }
    bits = same_bits()
    where = {
        "AVX-512 VNNI": "Intel and AMD servers",
        "AVX2": "Most laptops",
        "portable C++": "Any computer",
        "ARM NEON": "Robot computers, phones",
        "WebAssembly SIMD": "This browser",
    }
    return {
        "accuracy": table(
            ["Score", *TITLES.values()],
            [
                [title, *(one(points(accuracy, f"{name}, {case}")) for name in TITLES)]
                for title, case in kinds.items()
            ],
        ),
        "speed": table(
            ["Time for one photo", "Small, 1 core", "2 cores", "Large, 1 core", "2 cores"],
            [
                [
                    title,
                    *(
                        f"{networks[name][f'{cores} cores'][case]:.1f} ms"
                        for name in TITLES
                        for cores in (1, 2)
                    ),
                ]
                for title, case in timed.items()
            ],
        ),
        "memory": table(
            ["", *TITLES.values()],
            [
                [title, *(f"{one(networks[name][group][key])} MB" for name in TITLES)]
                for title, group, key in (
                    ("Layers, without sharing", "working memory", "not shared"),
                    ("Layers, with the plan", "working memory", "shared"),
                    ("File of the original", "megabytes", "original"),
                    ("File of my engine", "megabytes", "model"),
                )
            ],
        ),
        "sizes": table(
            ["Longer side", "Small, score", "Time", "Large, score", "Time"],
            [size_row(accuracy, networks, side) for side in networks["small"]["fitted"]],
        ),
        "bits": table(
            ["Instructions", "Found in", "Fingerprint of the answer"],
            [[name, where[name], number] for number, name in bits],
        ),
    }


def numbers_for_text(accuracy, speed):
    small, large = (speed["networks"][name] for name in TITLES)
    lost = [
        points(accuracy, f"{name}, original") - points(accuracy, f"{name}, engine")
        for name in TITLES
    ]
    rounded = [
        network["1 cores"]["ONNX Runtime 8-bit"] / network["1 cores"]["engine"]
        for network in (small, large)
    ]
    return {
        "photos": f"{accuracy['photos']:,}",
        "largeSpeedup": one(large["1 cores"]["ONNX Runtime"] / large["1 cores"]["engine"]),
        "smallScore": one(points(accuracy, "small, engine")),
        "smallOriginal": one(points(accuracy, "small, original")),
        "largeScore": one(points(accuracy, "large, engine")),
        "largeOriginal": one(points(accuracy, "large, original")),
        "onnxSmallScore": one(points(accuracy, "small, ONNX Runtime 8-bit")),
        "mostLost": one(np.ceil(10 * max(lost)) / 10),
        "memoryLess": one(
            small["working memory"]["not shared"] / small["working memory"]["shared"]
        ),
        "sharedSmall": one(small["working memory"]["shared"]),
        "unsharedSmall": one(small["working memory"]["not shared"]),
        "speedVerdict": speed_verdict(rounded),
        "side": str(SIDE),
        "examples": str(EXAMPLES),
        "randomNetworks": str(RANDOM_NETWORKS),
        "steps": str(count_steps()),
    }


def speed_verdict(rounded):
    """How the engine does against ONNX Runtime when both use 8 bits."""
    small, large = rounded
    require(0.95 < small < 1.15 < large, "the comparison of the 8-bit modes changed")
    return (
        "With 8 bits, ONNX Runtime is as fast as my engine for the small network "
        f"and takes {one(large)} times as long for the large one."
    )


def model(name):
    return Path(f"models/{name}.rve").read_bytes()


def count_steps():
    return int(rve.Engine(model("small")).memory_plan()[:, 3].max()) + 1


def layers(name):
    """The steps whose reaction can be shown. The answers themselves can not."""
    engine = rve.Engine(model(name), share=False)
    engine.run(np.zeros(engine.shape, np.uint8))
    shown = []
    for step in range(engine.step_count()):
        try:
            engine.activity(step)
        except RuntimeError:
            continue
        shown.append({"step": step})
    return shown


def for_page(accuracy, speed):
    engine = rve.Engine(model("small"))
    scores = [
        {
            "network": name,
            "side": int(side),
            "score": points(accuracy, f"{name}, engine fitted {side}"),
        }
        for name in TITLES
        for side in speed["networks"][name]["fitted"]
    ]
    plan = {
        "blocks": engine.memory_plan().tolist(),
        "steps": count_steps(),
        "shared": one(engine.memory() / 1e6),
        "unshared": one(engine.memory(shared=False) / 1e6),
    }
    return {
        "names": NAMES,
        "layers": {name: layers(name) for name in TITLES},
        "scores": scores,
        "plan": plan,
    }


def check_claims(accuracy, speed):
    for name in TITLES:
        original, ours = (points(accuracy, f"{name}, {case}") for case in ("original", "engine"))
        require(original - ours < 1.5, f"the {name} network loses too much")
    for name in TITLES:
        gain = points(accuracy, f"{name}, engine fitted 640") - points(
            accuracy, f"{name}, engine fitted 512"
        )
        require(gain < 0.5, "photos above 512 pixels help after all")
    large = speed["networks"]["large"]["1 cores"]
    require(large["engine"] < large["ONNX Runtime"], "the engine is not faster any more")


def main(page_folder, registry_path):
    accuracy, speed = study("accuracy"), study("speed")
    check_claims(accuracy, speed)
    for name in TITLES:
        shutil.copy(f"models/{name}.rve", Path(page_folder) / "data")
    extra = for_page(accuracy, speed)
    write(
        SLUG,
        page_folder,
        registry_path,
        numbers_for_text(accuracy, speed),
        charts(accuracy, speed),
        extra,
    )


if __name__ == "__main__":
    require(len(sys.argv) == 3, __doc__)
    main(*sys.argv[1:])
