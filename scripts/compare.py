"""Runs the benchmarks of several builds in turns, one row at a time, and compares them.

    python scripts/compare.py --rounds 7 cpp=target/cpp_reference/Release/joblet_cpp_bench.exe \
        "rust=target/release/joblet_bench.exe bench"

Every row runs in every build before the next row, and the order of the builds turns every round, so that a change of
clock or of load of the machine falls on all of them. The table shows the median time of a row in nanoseconds, the
half-width of the middle half of its rounds, and the ratio of the last build to each of the others.
"""

import argparse
import json
import math
import pathlib
import statistics
import subprocess


def run(command, name, seconds):
    program, *program_arguments = command.split()
    # Windows does not start a relative path with forward slashes.
    path = pathlib.Path(program)
    program = str(path.resolve()) if path.exists() else program
    output = subprocess.run([program, *program_arguments, name, str(seconds)],
                            capture_output=True, text=True, check=True)
    return {row: float(value) for row, value in (line.split() for line in output.stdout.splitlines())}


def spread(values):
    if len(values) < 4:
        return (max(values) - min(values)) / 2
    quartiles = statistics.quantiles(values, n=4)
    return (quartiles[2] - quartiles[0]) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("builds", nargs="+", help="name=command, the build to judge last")
    parser.add_argument("--filter", default="bm_")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=0.03)
    parser.add_argument("--json", help="also write all the values to this file")
    arguments = parser.parse_args()

    builds = [build.split("=", 1) for build in arguments.builds]
    # A first quick run gives the names of the rows, and brings the programs into memory.
    names = [list(run(command, arguments.filter, 0.0001)) for _, command in builds]
    rows = [row for row in names[0] if all(row in other for other in names)]
    values = {row: {build: [] for build, _ in builds} for row in rows}

    for round_index in range(arguments.rounds):
        turn = round_index % len(builds)
        for row in rows:
            for build, command in builds[turn:] + builds[:turn]:
                values[row][build].append(run(command, "=" + row, arguments.seconds)[row])

    if arguments.json:
        with open(arguments.json, "w", encoding="utf-8") as file:
            json.dump(values, file, indent=1)

    judged = builds[-1][0]
    others = [build for build, _ in builds[:-1]]
    print("| Row | " + " | ".join(f"{build} ns" for build, _ in builds) + " | "
          + " | ".join(f"{judged} / {other}" for other in others) + " |")
    print("| --- |" + " ---: |" * (len(builds) + len(others)))
    logs = {other: [] for other in others}
    for row in rows:
        medians = {build: statistics.median(values[row][build]) for build, _ in builds}
        cells = [f"{medians[build]:.2f} ± {spread(values[row][build]):.2f}" for build, _ in builds]
        for other in others:
            ratio = medians[judged] / medians[other]
            logs[other].append(math.log(ratio))
            cells.append(f"{ratio:.2f}")
        print(f"| {row.removeprefix('bm_')} | " + " | ".join(cells) + " |")
    means = [f"{math.exp(statistics.fmean(logs[other])):.3f}" for other in others]
    print("| **geometric mean** |" + " |" * len(builds) + " " + " | ".join(means) + " |")


if __name__ == "__main__":
    main()
