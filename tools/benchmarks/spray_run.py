"""How long 2D Prediction takes: the simulated example run analysed through the real worker processes.

    python tools/benchmarks/spray_run.py                      the finished example run
    python tools/benchmarks/spray_run.py --live --json x.json the same frames written into a folder as a beamline
                                                              does (EDF, then its .txt; the spray log grows) and
                                                              followed while they come, in real time (about 70 s)
    python tools/benchmarks/spray_run.py --folder DIR         a folder that another program writes into, for example
                --substrate cnf                               ``tools/beamline_sim.py replay`` (Pilatus 2M frames, 10
                                                              a second after a pulse), until no frame came for 20 s

``--network`` times the estimate with the released architecture and random weights (its values mean nothing: it is
for timing only); ``--network FILE`` takes a real one. Nothing is fitted from a random estimate in a way that says
anything about the fit: give a real network, or none, to look at fits.

Printed as JSON: seconds per step (median and largest) and, live, the time from a frame's last file being written to
its estimate (with a network) or its state (without). Everything is written to a temporary folder.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class Beamline(threading.Thread):
    """Writes the frames of the example into a folder at the times of its schedule."""

    def __init__(self, source: Path, folder: Path):
        super().__init__(daemon=True)
        self.source, self.folder = source, folder

    def run(self) -> None:
        from src.gimap.features.prediction.infrastructure import example_run

        began, log = time.time(), self.folder / "spray_log.csv"
        events = [(end, number) for number, (end, *_rest) in enumerate(example_run.schedule(), start=1)]
        events += [(at, 0) for at in example_run.pulse_times()]
        lines = ["pulse,time"]
        for at, number in sorted(events):
            time.sleep(max(0.0, began + at - time.time()))
            now = datetime.now()
            if not number:
                lines.append(f"{len(lines)},{now.isoformat(timespec='milliseconds')}")
                log.write_text("\n".join(lines) + "\n", encoding="utf-8")
                continue
            name = f"example_{number:04d}"
            data = (self.source / f"{name}.edf").read_bytes()
            first = data.index(b"Date = ") + len(b"Date = ")
            stamp = f"{now:%a %b} {now.day:2d} {now:%H:%M:%S %Y}".encode("ascii")
            part = self.folder / f".{name}.part"
            part.write_bytes(data[:first] + stamp + data[first + len(stamp):])
            os.replace(part, self.folder / f"{name}.edf")
            shutil.copyfile(self.source / f"{name}.txt", self.folder / f"{name}.txt")


def written(frame: str) -> float:
    """When the last file of a frame was there."""
    return max(path.stat().st_mtime for path in (Path(frame), Path(frame).with_suffix(".txt")) if path.exists())


def analyse(service, folder: Path, settings, running: Callable[[], bool] | None) -> tuple[list[dict], dict]:
    """(every step with its time; of every frame of a run in progress (its state's number, its latency)). ``running`` says whether frames
    still come (``None``: a finished run)."""
    from src.gimap.features.prediction.application.analysis import LANES
    from src.gimap.features.prediction.application.frame_watch import FrameWatch

    overview = service.overview(str(folder))
    while not overview.ready:
        print("waiting:", overview.problem or "no frame yet", file=sys.stderr)
        time.sleep(1.0)
        overview = service.overview(str(folder))
    analysis, watch = service.analyse(overview, settings), FrameWatch(overview.frames)
    steps, outcomes, latency, lock = [], [], {}, threading.Lock()

    def work(step) -> None:
        began = time.perf_counter()
        try:
            outcome = (step.done, step.work(lambda *_args: None))
        except Exception as error:  # noqa: BLE001 - whatever a worker raises is the result of the step
            outcome = (step.failed, str(error))
        with lock:
            outcomes.append((step, outcome, time.perf_counter() - began))

    looked = logged = 0.0
    while True:
        now = time.monotonic()
        if running is not None and now - looked >= 0.2:  # as the page does
            looked = now
            analysis.run.add_files(watch.take(service.look(str(folder), watch.known)))
            if now - logged >= 2.0:
                logged = now
                newer = service.pulses(analysis.run.overview)
                if newer is not analysis.run.overview:
                    analysis.take_pulses(newer)
        started = [step for step in (analysis.next_step(lane) for lane in LANES) if step is not None]
        for step in started:
            threading.Thread(target=work, args=(step,), daemon=True).start()
        with lock:
            ready, outcomes[:] = list(outcomes), []
        for step, (take, value), seconds in ready:
            before = len(analysis.run.results)
            take(value)
            steps.append({"what": step.what, "seconds": seconds, "number": step.number})
            if len(analysis.run.results) > before:
                if running is not None:
                    path = analysis.run.results[-1].facts.path
                    latency[path] = (analysis.run.results[-1].number, time.time() - written(path))
        for message in analysis.take_messages():
            print("message:", message, file=sys.stderr)
        if analysis.problem:
            raise SystemExit(analysis.problem)
        over = analysis.finished if running is None else analysis.run.idle and not analysis.busy and not running()
        if over and not started and not ready:
            progress = analysis.run.progress
            print(f"{progress.frames} frames, {progress.analysed} analysed, {progress.skipped} passed over, "
                  f"{progress.failed} not readable", file=sys.stderr)
            analysis.stop()
            return steps, latency
        time.sleep(0.005)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--live", action="store_true", help="write the frames as a beamline does and follow them")
    parser.add_argument("--folder", type=Path, help="follow this folder instead of the example")
    parser.add_argument("--substrate", choices=("si", "cnf"), default="si", help="of --folder")
    parser.add_argument("--network", nargs="?", const="random", help="time the network (a file, or random weights)")
    parser.add_argument("--no-fit", action="store_true", help="only states, estimates and rankings")
    parser.add_argument("--json", type=Path, help="also write the result to this JSON file")
    args = parser.parse_args(argv)
    from src.gimap.features.prediction.application.live_run import LIVE_HISTORY
    from src.gimap.features.prediction.application.models import RunSettings
    from src.gimap.features.prediction.application.use_cases import SprayService
    from src.gimap.features.prediction.infrastructure.example_run import detector, write_example
    from src.gimap.features.prediction.infrastructure.networks import NetworkLibrary
    from src.gimap.features.prediction.infrastructure.processes import ProcessWorkers
    from src.gimap.features.prediction.infrastructure.run_files import LocalRecords, LocalRunFolder
    from src.gimap.integrations.jobs import KeptProcessJobRunner
    from tools.benchmarks.spray_network import RELEASED, write_network

    with tempfile.TemporaryDirectory(prefix="gimap_spray_run_") as temp:
        work = Path(temp)
        began = time.perf_counter()
        source = args.folder or Path(write_example(work))
        made = time.perf_counter() - began
        networks = NetworkLibrary(work / "networks", work / "none")
        if args.network:
            path = Path(args.network) if args.network != "random" else write_network(
                work / "random", name=f"spray_{args.substrate}.npz", substrate=args.substrate, architecture=RELEASED)
            networks.install(path)
        workers = ProcessWorkers(*(KeptProcessJobRunner() for _ in range(3)))
        service = SprayService(LocalRunFolder(None), networks, workers, LocalRecords(), lambda report: "")
        folder, running = source, None
        if args.folder:
            running = lambda: time.time() - max(map(written, map(str, folder.glob("*.edf"))), default=time.time()) < 20.0  # noqa: E731
        elif args.live:
            folder = work / "live"
            folder.mkdir()
            shutil.copy2(source / "geometry.poni", folder)
            beamline = Beamline(source, folder)
            beamline.start()
            running = beamline.is_alive
        began = time.perf_counter()
        try:
            steps, latency = analyse(service, folder, RunSettings(substrate=args.substrate, fit=not args.no_fit),
                                     running)
        finally:
            workers.shutdown()
        report = {"frames": len(list(folder.glob("*.edf"))), "pixels": "" if args.folder else list(detector()[0]),
                  "live": running is not None, "network": args.network or "",
                  "making_the_example_s": 0.0 if args.folder else round(made, 1),
                  "analysis_s": round(time.perf_counter() - began, 1), "steps_s": {}}
        for what in ("warm", "prepare", "frame", "estimate", "rank", "fit"):
            seconds = [one["seconds"] for one in steps if one["what"] == what]
            if seconds:
                report["steps_s"][what] = {"count": len(seconds), "median": round(statistics.median(seconds), 3),
                                           "largest": round(max(seconds), 3)}
        for label, first in (("all_frames", 0), ("after_those_of_the_start", LIVE_HISTORY)):
            values = sorted(seconds for number, seconds in latency.values() if number >= first)
            if values:
                report.setdefault("from_written_to_state_s", {})[label] = {
                    "count": len(values), "median": round(statistics.median(values), 3),
                    "largest": round(values[-1], 3),
                    "share_within_1_s": round(sum(value <= 1.0 for value in values) / len(values), 3)}
    text = json.dumps(report, indent=1)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
