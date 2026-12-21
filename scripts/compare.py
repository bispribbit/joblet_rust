"""Runs the benchmarks of several builds in turns, one row at a time, and compares them.

    python scripts/compare.py --rounds 7 cpp=target/cpp_reference/Release/joblet_cpp_bench.exe \
        "rust=target/release/joblet_bench.exe bench"

Every row runs in every build before the next row, and the order of the builds turns every round, so that a change of
clock or of load of the machine falls on all of them. The table shows the median time of a row in nanoseconds, the
half-width of the middle half of its rounds, and the ratio of the last build to each of the others.
"""

import argparse
import ctypes
import json
import math
import pathlib
import statistics
import subprocess
import sys
import time


def processor_times():
    """Returns the idle time and the total time of all the processors since the start, in some unit."""
    if sys.platform == "win32":
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
        return idle.value, kernel.value + user.value  # The kernel time includes the idle time.
    with open("/proc/stat", encoding="ascii") as file:
        times = [int(value) for value in file.readline().split()[1:]]
    return times[3] + times[4], sum(times)


def load(seconds):
    """Returns the part of the processors that is busy now, from 0 to 1."""
    idle_before, total_before = processor_times()
    time.sleep(seconds)
    idle, total = processor_times()
    return 1 - (idle - idle_before) / max(total - total_before, 1)


def wait_until_quiet(max_load):
    while load(0.1) > max_load:
        time.sleep(0.5)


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
    parser.add_argument("--max-load", type=float, help="measure a row only while the machine is less busy than this, "
                        "from 0 to 1, right before and right after (Windows and Linux)")
    parser.add_argument("--json", help="also write all the values to this file, after every round")
    arguments = parser.parse_args()

    builds = [build.split("=", 1) for build in arguments.builds]
    # A first quick run gives the names of the rows, and brings the programs into memory.
    names = [list(run(command, arguments.filter, 0.0001)) for _, command in builds]
    rows = [row for row in names[0] if all(row in other for other in names)]
    values = {row: {build: [] for build, _ in builds} for row in rows}

    for round_index in range(arguments.rounds):
        turn = round_index % len(builds)
        for row in rows:
            while True:
                if arguments.max_load is not None:
                    wait_until_quiet(arguments.max_load)
                times = [(build, run(command, "=" + row, arguments.seconds)[row])
                         for build, command in builds[turn:] + builds[:turn]]
                if arguments.max_load is None or load(0.1) <= arguments.max_load:
                    break
            for build, value in times:
                values[row][build].append(value)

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
