"""GIMaP for command-line agents (Codex, Claude Code, scripts): GIWAXS, GISAXS and SAXS analysis without the window.

Read docs/agents/giwaxs-playbook.md (GIWAXS) or docs/agents/gisaxs-playbook.md (GISAXS) first.
The usual call is one command:

    python tools/gimap_agent.py auto FRAME [FRAME ...] [--incidence-deg 0.4] [--notes "..."]

It runs the procedure of the technique GIMaP's Auto detection gives each frame once its
geometry is applied (GIWAXS: peaks, orientation, sizes; GISAXS: Yoneda cut, halves,
the length scale 2π/q*, fit; SAXS in transmission: the beam stop masked, R_g, the Porod
exponent and the characteristic length without a model); --technique giwaxs|gisaxs|saxs forces one.  Each FRAME file is analysed on
its own, except that the module files of one detector (..._m01.nxs ... ..._m11.nxs) are
one stitched series, analysed once however many of them are given (a glob is fine),
and that --series takes the files given as one series stored as one frame per file.
A FRAME may be a pattern (*.tif; expanded here in natural order when the shell did not,
as in PowerShell) or a folder (every detector image in it, subfolders not searched);
the summary says how many files each gave, and one that gives none is an error.
A source with a part missing (a module file, a data file) is an open item of its
report.  The notes are the person's own
words: αi, the energy (keV) and the pixel size (µm) are read when the notes give exactly
one value, a calibration file they name (.poni, GIMaP .json, an image of a standard) is
tried before the search, and the calibrant (AgBH, LaB6, CeO2, LaB6+CeO2) is used when
they name exactly one.  Options beat the notes and the image header.  A calibration
nobody named, found by the search around the frame, is said so with its full path and
where it lies (report.md: Geometry and Decisions; a line under the summary table).  One
taken from another folder than the frame's (or one below it) is an open item as well
(exit code 2): check that it belongs to the measurement and give it as --calibration.
A .poni that states, or names a detector of, another shape than the frame's is not
used ("the calibration does not match this frame").  --known-peak D sets the distance of
a GIWAXS frame from one reflection of known spacing D (Å), as Analyze ▸ Geometry ▸ Distance
from a known peak does, once the geometry is applied; with several peaks within ±15 % or
none, or a change above 3 % of a calibrated distance (10 % of another), the distance is
kept and the report says so (exit code 2; --known-peak-max-change raises the limit once the
peak is checked).  With several frames each
sets its own distance from its own peak: use a reflection that does not change during the
series (a substrate, a calibrant), never the film's own peak whose spacing is measured.

Other commands:

    status FRAME              what GIMaP sees: detector, frames, header, geometry or not
    find-calibration FRAME    calibration files, standard images and logs around the frame, ranked
    tools                     the tool definitions (for `call`)
    call FRAME STEPS          run a JSON list of {"tool": ..., "args": {...}} on one frame
    mcp                       the same tools as an MCP server on stdio (for Codex / Claude Code)

Nothing is written next to the data: results go to --out (default: the GIMaP data
folder, assistant_runs/cli/<time>), and export_results writes to gimap_analysis/ there.
Each frame has its own folder there (frames of one name in different folders get
<name>_<folder>), linked from summary.md. An --out folder that already holds the
summary of an earlier run is refused; --overwrite replaces that run (its frame folders
listed in summary.json are removed first, nothing else). report.json and summary.json
name the release, the time (UTC), the options as given and every input file by path,
size and SHA-256; every CSV starts with # lines that name the release, the inputs and
the geometry. --mask FILE applies a mask as Analyze's Load Masks does; every report
says which mask was applied, or that none was. --flat-field FILE divides every frame by
a flat field (detector response) as Analyze's Corrections do: a detector image of the
frame's size or a .npy, normalised to mean 1, pixels at or below 0.05 of it left out;
report.md names it among the Decisions with the pixels it left out. --curve-format
nxcansas writes the
curves against q as one NXcanSAS file (curves_nxcansas.h5: HDF5 for SasView and other
NeXus programs, one SASentry per curve with the frame's record) instead of their CSVs;
both writes both (default csv).

Exit codes (auto):
  0  every frame was analysed and nothing is open (Status OK).
  2  at least one frame has an open item in needs_attention (report.md "Needs attention"):
     a missing value with the flag that supplies it (e.g. --incidence-deg, --energy-kev,
     --technique), a judgement no flag settles (e.g. the GISAXS model choice), or nothing
     analysed because no geometry was found (--calibration).  Answer what you can and run
     again.
  1  at least one frame failed (a missing file, a file GIMaP cannot read, a mask or flat
     field that does not fit it, an error); the other frames still have their reports.  1 wins
     over 2.  Also: a pattern or folder that gives no file, a --mask, --flat-field or
     --calibration file that does not exist, an --incidence-deg outside (0, 90), an --out folder with an earlier run and
     no --overwrite (nothing is analysed then).
  Other commands: 1 when the frame file does not exist; status and call also when GIMaP
  cannot read it, find-calibration when the search fails, call when a step returned an
  error; else 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

EXIT_DONE, EXIT_FAILED, EXIT_QUESTIONS = 0, 1, 2


TECHNIQUE_OPTIONS = {"giwaxs": "giwaxs", "gisaxs": "gisaxs", "saxs": "transmission"}
"""``--technique``: the procedure each name forces (SAXS in transmission is Analyze's "transmission" mode)."""


def _utf8_console() -> None:
    # A Chinese Windows console is GBK: Å⁻¹, χ and αi would crash print().
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _notes_and_source(arguments):
    parts = [arguments.notes or ""]
    source = None
    if arguments.notes_file:
        path = Path(arguments.notes_file).resolve()
        raw = path.read_bytes()
        source = {"file": path.name, "path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        parts.append(raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n"))
    return "\n".join(part for part in parts if part), source


def _notes(arguments) -> str:
    return _notes_and_source(arguments)[0]


def _print_json(data) -> None:
    print(json.dumps(data, indent=1, ensure_ascii=False, default=str))


def _outcome_data(outcome) -> dict:
    try:
        return json.loads(outcome.content) if isinstance(outcome.content, str) else {"content": outcome.content}
    except ValueError:
        return {"text": outcome.content}


SHAPE_ARGUMENTS = {"sphere": "sphere", "upright-cylinder": "vertical_cylinder"}
"""``--shape`` → the fit's particle shape."""


def options_given(arguments, notes: str) -> dict:
    """The options of a command as they were given, for the record (report.json, summary.json): every argument
    by its name, and ``notes_text``: the notes the analysis read (``--notes`` and the text of ``--notes-file``)."""
    given = {key: value for key, value in vars(arguments).items() if key != "run"}
    return {**given, "notes_text": notes}


def command_auto(arguments) -> int:
    from src.gimap.app.headless_assistant import analyse_frames, default_output_folder
    from src.gimap.app.headless_inputs import expand_frames
    from src.gimap.app.headless_sources import batch_summary
    from src.gimap.features.assistant.application import PipelineOptions

    check_arguments(arguments)
    frames, found = expand_frames(arguments.frames, exclude=(arguments.calibration, arguments.mask, arguments.flat_field))
    notes, notes_source = _notes_and_source(arguments)
    options = PipelineOptions(
        calibration=arguments.calibration, standard=arguments.standard, energy_kev=arguments.energy_kev,
        incidence_deg=arguments.incidence_deg, critical_angle_deg=arguments.critical_angle_deg,
        known_peak_d=arguments.known_peak, known_peak_max_change=arguments.known_peak_max_change,
        sample_roll_deg=arguments.sample_roll_deg, keep_incidence=arguments.keep_incidence,
        yoneda_critical_deg=arguments.yoneda_critical_deg,
        yoneda_material=arguments.yoneda_material,
        assume_fibre_normal=arguments.assume_fibre_normal,
        orientation_min_exit_deg=arguments.orientation_min_exit_deg,
        pixel_size_um=arguments.pixel_size_um, frame=arguments.frame,
        sum_frames=arguments.sum,
        rings=arguments.rings, max_peaks=arguments.max_peaks, recalibrate=arguments.recalibrate, notes=notes,
        technique=TECHNIQUE_OPTIONS.get(arguments.technique), follow_detection=arguments.technique is None, fit=not arguments.no_fit,
        phases=tuple(arguments.phase or ()), substrate=getattr(arguments, "substrate", None), notes_source=notes_source,
        particle_shape=SHAPE_ARGUMENTS.get(getattr(arguments, "shape", None)),
    )
    out = Path(arguments.out) if arguments.out else default_output_folder()
    progress = (lambda _text: None) if arguments.quiet else (lambda text: print(text, file=sys.stderr, flush=True))
    reports = analyse_frames(
        frames, options, out, progress=progress, saved_profiles=not arguments.no_saved_profiles,
        series=arguments.series, mask=arguments.mask, flat_field=arguments.flat_field, overwrite=arguments.overwrite,
        record=options_given(arguments, notes), found=tuple(found), language=arguments.language,
        curve_format=arguments.curve_format,
    )
    print(batch_summary(reports, notes=found, language=arguments.language))
    for report in reports:
        folder = Path(report["outputs"][0]).parent if report.get("outputs") else None
        if folder is not None:
            print(f"- {Path(report.get('frame') or '').name}: {folder / 'report.md'}")
    print(f"\nAll outputs: {out}")
    return exit_code(reports)


class ArgumentProblem(ValueError):
    """A value given on the command line that no analysis can use: said as an error, exit code 1."""


def check_arguments(arguments) -> None:
    """Refuse, before anything is read, what would otherwise be analysed with nonsense or silently replaced: a mask,
    flat-field or calibration file that does not exist (the search would take another calibration) and an αi outside
    (0°, 90°)."""
    if arguments.mask and not Path(arguments.mask).is_file():
        raise FileNotFoundError(f"No such mask file: {arguments.mask}")
    if arguments.flat_field and not Path(arguments.flat_field).is_file():
        raise FileNotFoundError(f"No such flat-field file: {arguments.flat_field}")
    if arguments.calibration and not Path(arguments.calibration).is_file():
        raise FileNotFoundError(f"No such calibration file: {arguments.calibration}")
    for phase in getattr(arguments, "phase", None) or ():
        if not Path(phase).is_file():
            raise FileNotFoundError(f"No such phase file (CIF): {phase}")
    incidence = arguments.incidence_deg
    if incidence is not None and not 0.0 < incidence < 90.0:  # nan fails the comparison too
        raise ArgumentProblem(
            f"--incidence-deg {incidence:g}: the incidence angle must be above 0° and below 90° "
            "(grazing incidence is typically 0.1–0.5°). Leave the option out when αi is not known.")
    minimum_exit = arguments.orientation_min_exit_deg
    band_critical = arguments.yoneda_critical_deg
    if band_critical is not None and not 0 < band_critical < 90:
        raise ArgumentProblem("--yoneda-critical-deg must be above 0° and below 90°.")
    roll = getattr(arguments, "sample_roll_deg", None)
    if roll is not None and not -180 <= roll <= 180:
        raise ArgumentProblem("--sample-roll-deg must be between −180° and 180°.")
    if minimum_exit is not None and not 0 <= minimum_exit <= 90:
        raise ArgumentProblem("--orientation-min-exit-deg must be between 0° and 90°.")
    known = getattr(arguments, "known_peak", None)
    if known is not None and not 0.0 < known < 1e4:  # nan fails the comparison too
        raise ArgumentProblem(f"--known-peak {known:g}: give the known d-spacing in Å, above 0 (q = 2π/d).")
    most = getattr(arguments, "known_peak_max_change", None)
    if most is not None and not 0.0 < most <= 15.0:
        raise ArgumentProblem(f"--known-peak-max-change {most:g}: give a percentage above 0 and at most 15 (the window "
                              "the peak is looked for in).")
    critical = arguments.critical_angle_deg
    if critical is not None and not 0.0 <= critical < 90.0:
        raise ArgumentProblem(f"--critical-angle-deg {critical:g}: the critical angle must be within [0°, 90°).")


def exit_code(reports: list[dict]) -> int:
    """1 when a frame failed (an error, a file GIMaP could not read), else 2 when anything is open, else 0."""
    if any(_failed(report) for report in reports):
        return EXIT_FAILED
    return EXIT_QUESTIONS if any(report.get("needs_attention") for report in reports) else EXIT_DONE


def _failed(report: dict) -> bool:
    return bool(report.get("error") or report.get("failed") or (not report.get("ok") and not report.get("needs_attention")))


def _session(arguments):
    from src.gimap.app.headless_assistant import open_headless_session

    return open_headless_session(
        arguments.frame, notes=_notes(arguments), saved_profiles=not arguments.no_saved_profiles,
        out_dir=getattr(arguments, "out", None),
    )


def command_status(arguments) -> int:
    session = _session(arguments)
    try:
        _print_json(_outcome_data(session.call("get_status")))
        unreadable = session.unreadable()
    finally:
        session.close()
    return EXIT_FAILED if unreadable else EXIT_DONE


def command_find_calibration(arguments) -> int:
    session = _session(arguments)
    try:
        outcome = session.call("find_calibration_files", {"max_results": arguments.max_results})
        _print_json(_outcome_data(outcome))
    finally:
        session.close()
    return EXIT_FAILED if outcome.is_error else EXIT_DONE


def command_tools(_arguments) -> int:
    from src.gimap.app.headless_assistant import mcp_tools

    _print_json(mcp_tools())
    return EXIT_DONE


def command_call(arguments) -> int:
    text = sys.stdin.read() if arguments.steps == "-" else Path(arguments.steps).read_text(encoding="utf-8")
    steps = json.loads(text)
    session = _session(arguments)
    failed = False
    try:
        for number, step in enumerate(steps, 1):
            outcome = session.call(step["tool"], step.get("args") or step.get("arguments") or {})
            failed = failed or outcome.is_error
            print(json.dumps({
                "step": number, "tool": step["tool"], "summary": outcome.summary, "error": outcome.is_error,
                "result": _outcome_data(outcome),
            }, ensure_ascii=False, default=str), flush=True)
        if arguments.out:
            from src.gimap.app.headless_assistant import write_outputs
            from src.gimap.features.assistant.application import results_payload

            report = {"ok": not failed, "frame": arguments.frame, "steps": steps, "tables": results_payload(session.results)}
            write_outputs(session, report, Path(arguments.out), curve_format=arguments.curve_format)
        failed = failed or bool(session.unreadable())
    finally:
        session.close()
    return EXIT_FAILED if failed else EXIT_DONE


def command_mcp(arguments) -> int:
    from src.gimap.app.headless_assistant import serve_mcp_stdio

    serve_mcp_stdio(saved_profiles=not arguments.no_saved_profiles)
    return EXIT_DONE


def parser() -> argparse.ArgumentParser:
    from src.gimap.shared.material_optics import MATERIALS, SUBSTRATES

    main = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    notes_help = (
        "the person's notes, verbatim: αi, energy (keV) and pixel size (µm) when they give exactly one value; "
        "a calibration file named there (.poni, GIMaP .json, standard image) is tried first; the calibrant "
        "(AgBH, LaB6, CeO2, LaB6+CeO2) when exactly one is named; every path named becomes readable"
    )
    curve_format = dict(
        choices=("csv", "nxcansas", "both"), default="csv",
        help="how the curves are written: csv (one CSV per curve), nxcansas (the curves against q in one NXcanSAS "
             "HDF5 file, curves_nxcansas.h5, for SasView and other NeXus programs: Q in 1/angstrom, I, Idev = sigma, "
             "the wavelength, distance and alpha_i, and the frame's record; an I(chi) stays CSV) or both (default csv)",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--no-saved-profiles", action="store_true", help="ignore instrument profiles saved in GIMaP")
    commands = main.add_subparsers(dest="command", required=True)

    auto = commands.add_parser(
        "auto", parents=[common], help="the standard analysis (GIWAXS or GISAXS, as Auto detects) of one or more frames",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    auto.add_argument(
        "frames", nargs="+",
        help="detector images, each analysed on its own. The module files of one detector (*_m01.nxs … *_m11.nxs) "
             "are one stitched series: give any or all of them (a glob), it is analysed once. A pattern the shell "
             "did not expand (PowerShell) is expanded here; a folder stands for every detector image in it "
             "(subfolders not searched)",
    )
    auto.add_argument(
        "--mask",
        help="a mask applied to every frame, as Load Masks in Analyze reads it: a GIMaP masks .json (drawn shapes) "
             "or a mask image of the frame's size whose non-zero pixels are left out. Every report says which mask "
             "was applied, or that none was",
    )
    auto.add_argument(
        "--flat-field", metavar="PATH",
        help="a flat field (detector response) every frame is divided by, as Analyze's Corrections do: a detector "
             "image of the frame's size (its first frame) or a .npy array, normalised to mean 1 over the pixels it "
             "keeps; pixels where it is at or below 0.05 or not finite are left out. report.md names it among the "
             "Decisions with the pixels it left out; report.json has its SHA-256",
    )
    auto.add_argument(
        "--calibration",
        help="a .poni, GIMaP calibration .json or image of a standard: tried first, then files the notes name, "
             "the instrument profile and the search (a calibration given but not used is flagged)",
    )
    auto.add_argument(
        "--standard", choices=("agbh", "lab6", "ceo2", "lab6_ceo2", "si", "au", "al2o3", "cr2o3"),
        help="the standard in calibration images (default: the one calibrant the notes name, else the file name, "
             "else compared)",
    )
    auto.add_argument("--energy-kev", type=float, help="X-ray energy in keV (beats the header and the notes)")
    auto.add_argument("--incidence-deg", type=float, help="incidence angle αi in degrees, above 0 and below 90 (beats the notes and the profile)")
    auto.add_argument("--substrate", choices=SUBSTRATES,
                      help="known GISAXS substrate for the four-term DWBA fit at the Yoneda band")
    auto.add_argument("--shape", choices=tuple(SHAPE_ARGUMENTS),
                      help="GISAXS: the particle shape, when you know it: the cut is fitted with one population of "
                           "that shape, with or without a paracrystal")
    auto.add_argument("--keep-incidence", action="store_true",
                      help="keep the nominal αi even if the frame measurement differs by more than 3σ")
    yoneda = auto.add_mutually_exclusive_group()
    yoneda.add_argument("--yoneda-critical-deg", type=float,
                      help="known critical angle of the material giving the GISAXS Yoneda band (degrees)")
    yoneda.add_argument("--yoneda-material", choices=tuple(MATERIALS),
                        help="material assigned to the GISAXS Yoneda band; calculate αc at the calibrated wavelength")
    auto.add_argument("--sample-roll-deg", type=float, help="sample normal roll ψ about the beam in degrees (overrides frame measurement)")
    auto.add_argument("--assume-fibre-normal", action="store_true",
                      help="allow ring symmetry to supply sample roll when the fibre axis is known to be the surface normal")
    auto.add_argument("--orientation-min-exit-deg", type=float,
                      help="Minimum pixel exit angle for GIWAXS ring orientation (default: twice αc or twice αi).")
    auto.add_argument("--critical-angle-deg", type=float,
                      help="critical angle αc of the film in degrees: q_z is corrected for refraction (default: kinematic)")
    auto.add_argument(
        "--known-peak", type=float, metavar="D_ANGSTROM",
        help="d-spacing in Å of one GIWAXS reflection whose value is known (substrate, a calibrant on the sample): "
             "the distance is set so that the one peak of I(q) within ±15 %% of q = 2π/d lies there, the beam centre, "
             "tilt and wavelength kept (as Analyze ▸ Geometry ▸ Distance from a known peak). That peak is then the "
             "calibration reference, not a measurement. Several peaks or none in the window, or a change above "
             "--known-peak-max-change: the distance is kept and the report says so",
    )
    auto.add_argument(
        "--known-peak-max-change", type=float, metavar="PERCENT",
        help="largest change of the distance --known-peak may make, in %% (default: 3 for a distance from a "
             "calibration, where the sample stands a few mm off the calibrant at most, else 10); give it only after "
             "checking that the peak is the reflection meant",
    )
    auto.add_argument(
        "--phase", action="append", metavar="CIF",
        help="a CIF of a phase the GIWAXS rings are assigned to (nearest reflection within max(3 σ, FWHM/2)), or "
             "library:<key> for a common phase (si, au, ag, in2o3, sno2, tio2_anatase, zno, pbi2, mapbi3, "
             "fapbi3_alpha, fapbi3_delta, cspbbr3); repeat for several phases",
    )
    auto.add_argument(
        "--pixel-size-um", type=float,
        help="detector pixel size in µm: used even when the image header gives another (Decisions names both)",
    )
    auto.add_argument("--frame", type=int, help="frame of a series (1-based, -1 = last; default: the last frames)")
    auto.add_argument(
        "--sum", type=int,
        help="frames summed (default for a series: the last fifth of its frames, at most 10; 1 below ten frames)",
    )
    auto.add_argument(
        "--series", action="store_true",
        help="the files are ONE series stored as one frame per file (taken in the order of their numbers): "
             "one report on its final state, like a multi-frame file -- --frame and --sum choose files by position",
    )
    auto.add_argument("--rings", type=int, default=3, help="strongest reliable peaks analysed for orientation and size")
    auto.add_argument(
        "--max-peaks", type=int, default=12,
        help="candidate peaks fitted at most, the most prominent first (default 12, for speed); when more qualify, "
             "Decisions says how many and the peak table and series hints are the ones fitted",
    )
    auto.add_argument("--recalibrate", action="store_true", help="calibrate even when a saved profile exists")
    auto.add_argument(
        "--technique", choices=tuple(TECHNIQUE_OPTIONS),
        help="force a procedure (default: what GIMaP's Auto detection gives once the geometry is applied; "
             "GIWAXS, flagged, when it cannot tell)",
    )
    auto.add_argument("--no-fit", action="store_true", help="GISAXS: prepare the cut but do not fit it")
    auto.add_argument("--notes", help=notes_help)
    auto.add_argument("--notes-file", help="a text file with the notes (added to --notes)")
    auto.add_argument("--out", help="output folder (default: <GIMaP data folder>/assistant_runs/cli/<time>)")
    auto.add_argument(
        "--overwrite", action="store_true",
        help="write into an --out folder that holds the summary of an earlier run: the frame folders its "
             "summary.json lists are removed first, nothing else (without this such a folder is refused)",
    )
    auto.add_argument(
        "--language", choices=("en", "zh"), default="en",
        help="zh writes the section headings (the ## lines: Geometry, Decisions, Needs attention, Open questions …) "
             "of report.md and summary.md in Chinese; nothing else is translated: the titles, the tables and their "
             "column names, the decisions, the questions and every other sentence stay English, as do report.json "
             "and the CSVs (default en)",
    )
    auto.add_argument("--curve-format", **curve_format)
    auto.add_argument("--quiet", action="store_true", help="no progress on stderr")
    auto.set_defaults(run=command_auto)

    for name, function, text in (
        ("status", command_status, "what GIMaP sees for a frame"),
        ("find-calibration", command_find_calibration, "calibration material around a frame, ranked"),
    ):
        sub = commands.add_parser(name, parents=[common], help=text)
        sub.add_argument("frame")
        sub.add_argument("--notes", help=notes_help)
        sub.add_argument("--notes-file", help="a text file with the notes (added to --notes)")
        if name == "find-calibration":
            sub.add_argument("--max-results", type=int, default=12)
        sub.set_defaults(run=function)

    tools = commands.add_parser("tools", parents=[common], help="tool definitions (JSON)")
    tools.set_defaults(run=command_tools)

    call = commands.add_parser("call", parents=[common], help="run a JSON list of tool calls on one frame")
    call.add_argument("frame")
    call.add_argument("steps", help='file with [{"tool": ..., "args": {...}}, ...] or - for stdin')
    call.add_argument("--notes", help=notes_help)
    call.add_argument("--notes-file", help="a text file with the notes (added to --notes)")
    call.add_argument(
        "--out",
        help="also write the curves, q-map and tables here; export_results writes to gimap_analysis/ in it "
             "(default for exports: <GIMaP data folder>/assistant_runs/cli/<time>/<frame>)",
    )
    call.add_argument("--curve-format", **curve_format)
    call.set_defaults(run=command_call)

    mcp = commands.add_parser(
        "mcp", parents=[common],
        help="serve the tools over MCP stdio (files under out_dir or <GIMaP data folder>/assistant_runs/mcp)",
    )
    mcp.set_defaults(run=command_mcp)
    return main


def main(argv=None) -> int:
    _utf8_console()
    arguments = parser().parse_args(argv)
    try:
        return arguments.run(arguments)
    except (FileNotFoundError, FileExistsError, ArgumentProblem) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
