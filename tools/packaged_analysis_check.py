"""Analyse one public GISAXS and one public GIWAXS frame with an unpacked release, end to end.

Run with the release's own Python from the package's application folder (the folder that holds ``main.py``)::

    <runtime python> tools/packaged_analysis_check.py --data <checkout>/tests/data/external --out <empty folder>

Each frame goes through ``tools/gimap_agent.py auto`` as a user's first run would: reading, geometry from the
calibration file, reduction, the automatic analysis and the export. The check fails unless both runs finish and
each frame's folder holds its report (``report.json`` with the analysis record, naming the source file and the
software version, and ``report.md``), its q map and its curves, each curve file headed by the software version and
the input files. A failure prints the run's output. Before the runs it checks that the package carries what a user
reads beside the program: the theme, the Chinese texts, both manuals in both languages with their pictures, the
licence and the notices of the bundled software, and the version it says it is.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
CASES = (
    ("gisaxs", "gisaxs_galaxi", "galaxi_data.tif", "galaxi_bornagain.poni", ["--incidence-deg", "0.463"], ()),
    ("giwaxs", "giwaxs_p08_mapi", "S121_MAI_A2_00841.tif", "LaB6_2021_12_DESY_P08.poni", [],
     ("MAPbI3_reference.cif", "PbI2_reference.cif")),
)


def run_case(name, dataset, frame, calibration, extra, phases, data: Path, out: Path) -> str:
    folder = data / dataset
    command = [sys.executable, str(APP / "tools" / "gimap_agent.py"), "auto", str(folder / frame), "--quiet",
               "--no-saved-profiles", "--calibration", str(folder / calibration), "--out", str(out / name), *extra]
    for phase in phases:
        command += ["--phase", str(folder / phase)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    started = time.monotonic()
    result = subprocess.run(command, cwd=APP, env=env, capture_output=True, encoding="utf-8", errors="replace")
    seconds = time.monotonic() - started
    if result.returncode not in (0, 2):  # 2: finished, with points that need a person's attention
        raise SystemExit(f"{name}: gimap_agent ended with {result.returncode}\n{result.stdout}\n{result.stderr}")
    exported = out / name / Path(frame).stem
    report = json.loads((exported / "report.json").read_text(encoding="utf-8"))
    if not report.get("ok"):
        raise SystemExit(f"{name}: the analysis did not finish: {report.get('error') or report}")
    curves = sorted(exported.glob("*.csv"))
    missing = [what for what, found in (("report.md", (exported / "report.md").is_file()),
                                        ("qmap.png", (exported / "qmap.png").is_file()),
                                        ("the analysis record", bool(report.get("analysis_record"))),
                                        ("curves", bool(curves))) if not found]
    if missing:
        listing = "\n".join(sorted(str(path.relative_to(exported)) for path in exported.rglob("*")))
        raise SystemExit(f"{name}: the export lacks {', '.join(missing)}:\n{listing}")
    if frame not in json.dumps(report) or not str(report.get("software_version") or "").startswith("GIMaP"):
        raise SystemExit(f"{name}: report.json does not name its source file and software version")
    for curve in curves:
        head = curve.read_text(encoding="utf-8").splitlines()[:3]
        if not (head and head[0].startswith("# GIMaP") and any(frame in line for line in head)):
            raise SystemExit(f"{name}: {curve.name} is not headed by the software version and its input:\n{head}")
    return f"{name}: {frame} analysed and exported in {seconds:.0f} s ({len(curves)} curve files, exit {result.returncode})"


ASSETS = ("LICENSE", "THIRD_PARTY_NOTICES.md", "src/gimap/app/presentation/theme/base.qss",
          "docs/User_Manual.md", "docs/User_Manual_zh.md", "docs/Physics_Manual.md", "docs/Physics_Manual_zh.md",
          "docs/manual_images/en", "docs/manual_images/zh")


def check_assets() -> str:
    missing = [name for name in ASSETS if not (APP / name).exists()]
    if missing:
        raise SystemExit(f"The package lacks {', '.join(missing)}")
    sys.path.insert(0, str(APP))
    from src.gimap.app.presentation.i18n import ZH
    from src.gimap.shared.version import SOFTWARE

    if len(ZH) < 1000:
        raise SystemExit(f"The Chinese texts hold {len(ZH)} entries only")
    pictures = {path.name for path in (APP / "docs/manual_images/en").glob("*.png")}
    if not pictures or pictures != {path.name for path in (APP / "docs/manual_images/zh").glob("*.png")}:
        raise SystemExit("The manuals' pictures are missing, or differ between English and Chinese")
    return f"{SOFTWARE}: theme, {len(ZH)} Chinese texts, manuals with {len(pictures)} pictures, licence and notices"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True, help="the public frames (tests/data/external)")
    parser.add_argument("--out", type=Path, required=True, help="an empty folder for the exports")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(check_assets(), flush=True)
    for case in CASES:
        print(run_case(*case, data=args.data, out=args.out), flush=True)


if __name__ == "__main__":
    main()
