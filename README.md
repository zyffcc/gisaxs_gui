# GIMaP — Grazing-Incidence Mapping Package

GIMaP is a desktop program for grazing-incidence small- and wide-angle X-ray scattering (GISAXS and
GIWAXS). It turns detector frames into curves in the kinematic scattering vector q of a flat detector, analyses
them without AI
(peaks, orientation and crystallite size for GIWAXS; the Yoneda cut, the length scale 2π/q\* and particle
models for GISAXS), fits 1D curves and whole in-situ series, and compares runs and samples. Every curve
it exports carries a record of the frames, geometry and settings it came from. GIMaP is written for
scientists who measure GISAXS or GIWAXS at a beamline or with a laboratory source and need numbers they
can trace. It is written in Python with PyQt5, has an English and a Chinese interface, and runs on
Windows without installing Python.

The current version is 0.2.0, a pre-release: see [CHANGELOG.md](CHANGELOG.md) for what changed in each
version and for the known limitations. Treat it as beta scientific software and check the results that
matter to you.

![The Analyze workspace](docs/manual_images/en/02_analyze_overview.png)

*Analyze: the steps on the left, the detector frame in the middle, the curves of the cut regions on the
right.*

## What GIMaP does

- **Analyze** (GISAXS and GIWAXS): CBF, TIFF, EDF and NeXus/HDF5 frames, one by one or as a series, to
  curves in q (Å⁻¹, kinematic; a flat detector, tilted when the `.poni` gives rotations): GISAXS cuts, I(q), sectors, q boxes and I(χ). Geometry from a calibrant or a
  `.poni` file, kept as the instrument profile of the detector; masks, hot and dead pixels left out per
  frame, background subtraction and optional GIWAXS intensity corrections with propagated errors.
  Near the sample horizon, film absorption and crystal orientation can use the incident and exit waves
  refracted in the film. [Measured P08 ring profiles and fit residuals](tools/benchmarks/README.md#p08-crystal-orientation-at-the-measured-incidence-and-roll)
- **Run Automatic Analysis** (no AI): for GIWAXS a peak table with fitted positions, widths and
  uncertainties, ring orientation (Hermans f) and Scherrer sizes (lower bounds); for GISAXS the Yoneda cut,
  the length scale 2π/q\* (not necessarily the particle spacing) and screening fits of sphere and cylinder models. A value it cannot know, such as the
  incidence angle, becomes a question in the Results step.
- **Series and Batch Export**: heat maps and peak tables of in-situ series at the true q; Batch Export
  takes a folder of raw frames to curves, fit input, q maps, images or converted frames, several frames at
  once in low-priority processes, with Pause and Stop.
- **Fitting and In-situ series**: sphere, random-cylinder and vertical-cylinder models with size spread and
  distance, fitted to one curve or to every curve of a folder; every value with ± 1σ and warnings.
- **Compare and stages** (no AI): where an in-situ series changes course (stages), which frames do not
  belong (odd frames), and several series or samples side by side.
- **Sputter**: an in-situ sputter deposition (PILATUS CBF frames), time window by time window. Its main
  screen shows the result of **Analyze**, which runs a separate analysis package: the measured image beside
  the model image of each solution, and the grain radius, height, distance, gap, size distribution width and
  coverage with their evolution. **Details** holds the geometry and the options, and the windows, the report
  and the logs of the result shown.
- **Tools**: Geometry Calibration (beam centre and distance from AgBh, LaB₆, CeO₂ …), Format Converter,
  XRR Series Extractor, SEM Particle Analysis (particle sizes from SEM images, with a scale you give) and 1D
  Predict for many curves.
- **AI assistant** (optional): **Tools ▸ Process with AI…** lets an AI (Claude, DeepSeek, Qwen, OpenAI or a
  local model) run the Analyze tools on the frame shown while you watch; each change comes back as a card
  you can preview, apply or undo. Before the first request to a service, GIMaP names it and asks
  permission to send frame information and results. The saved report identifies the provider and model.
  Automatic analysis runs locally without an AI account.
- **Command line and MCP**: `tools/gimap_agent.py` runs the automatic analysis without the window and
  serves the analysis tools to agents over MCP (see [Command Line and MCP](#command-line-and-mcp)).
- **Labs** (experimental): 2D Prediction analyses a spray run while it is measured: what the gold on the surface
  looks like, how sure that is, and which incidence angle to use next.
- **Records**: every curve shows its sources on the plot. Curve exports write `<stem>_analysis.json`
  (source frames, geometry, corrections, settings) beside them, and the CSV and `_fit_input.dat` files
  name their sources in `#` header lines.

What GIMaP does not model: q is the kinematic (vacuum) value, without refraction or the DWBA; the detector
is flat (the rotations of a `.poni` file are part of the geometry, as pyFAI applies them; Geometry
Calibration itself fits no tilt); intensities are counts per pixel, not absolute. The
[Physics and Methods reference](docs/Physics_Manual.md) states every formula GIMaP uses and lists all of
these limits in its last chapter.

## Install

### Windows: the portable version

No Python is needed; the package brings its own.

1. Open https://github.com/zyffcc/gisaxs_gui/releases and choose the latest release.
2. The release offers the package in one of two forms: one file, `GIMaP-<version>-windows-x64-portable.zip`,
   or, when that would be larger than GitHub allows (1900 MiB), its parts `….zip.part01`, `.part02` … with
   the installer `00_Download_and_Install_GIMaP-<version>.bat`. Choose a folder with a short path that you
   may write to and that uses English letters only (for example `C:\GIMaP`).
3. - **One ZIP:** download it, extract the whole ZIP into that folder, and double-click `Start_GIMaP.bat` in
     `GIMaP-<version>-windows-x64-portable`.
   - **Parts:** download only `00_Download_and_Install_GIMaP-<version>.bat` into that folder (an empty one)
     and double-click it. It downloads the parts, verifies each one (SHA-256), joins and extracts them into
     the folder `GIMaP-<version>-windows-x64-portable` beside the installer, and starts GIMaP once.

Later, start GIMaP with `Start_GIMaP.bat` in that folder; the first start prepares the bundled Python
environment, which takes a few minutes. The launcher (and the installer, when there is one) are unsigned
batch files: Windows may ask before it runs them. Take them only from the GitHub Releases page of GIMaP.

To update, install the new version in the same way (its ZIP or its installer) into a new folder. Settings,
instrument profiles, recent files and the fitting model are kept in `%APPDATA%\GIMaP`, outside the program
folder, so an update keeps them. (Version 0.0.2 kept its settings in its own program folder: they are not
carried over.)

### Windows: a source folder with one double-click

For a clone of the repository (`git clone https://github.com/zyffcc/gisaxs_gui.git`) or a ZIP of it
(**Code ▸ Download ZIP**, extracted to a short path that you may write to): double-click
`Start_GIMaP.bat` in the folder. The first start sets up a private environment in `.gimap\` inside the
folder: it downloads uv (a small Python installer, pinned version, checked against its SHA-256),
Python 3.10 and the packages of `requirements-full.txt` (the core and every optional part, about 2 GB) — 3-20 minutes depending on the connection. Then GIMaP
opens; later starts are immediate. Nothing outside the folder is changed; delete `.gimap\` to remove the
environment.
To update a clone, double-click `Update_GIMaP.bat` (see
[Updating a source checkout](#updating-a-source-checkout)).

### From source with pip

GIMaP requires Python >=3.10 and is tested on 3.10 and 3.11. From the source folder, run

```powershell
cd gisaxs_gui

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python main.py
```

On Linux or macOS:

```bash
cd gisaxs_gui
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

`python main.py` also opens what it is given (`python main.py frame_0001.cbf scan_folder sample.gimap`) and
`python main.py --version` prints the version. Run `python -m pip install .` from the tagged source checkout
to install a wheel with the `gimap` command, the English and Chinese illustrated manuals, the calibration
detector catalogue, the icons, the Predict network and the Sputter analysis package. You can then run `gimap FILE_OR_FOLDER …` or
`gimap reproduce RECORD.json` from any directory. For **Help ▸ Example Data** and the worked examples below,
run `python -m pip install -e .` in the tagged checkout and keep that folder. The public example frames and
their calibrations stay in `tests/data/external/` to keep the wheel small.

To check an installation quickly, run `python tools/offscreen_smoke.py`: it starts the whole program without a
window in a temporary user data folder, checks that its six pages are there and prints
`Offscreen startup OK: pages=6 …` (some seconds).

`requirements.txt` is the core: Analyze, Geometry Calibration, Fitting with Predict parameters, Series, Batch Export, the
automatic analysis, XRR, Sputter and SEM. Add the optional parts you need, or all of them with
`python -m pip install -r requirements-full.txt`:

- `requirements-tensorflow.txt`: TensorFlow, for research training only (no page of GIMaP needs it);
- `requirements-bornagain.txt`: BornAgain simulations (Trainset);
- `requirements-ai.txt`: Process with AI.

If PowerShell blocks activation in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Conda can also be used:

```powershell
conda create -n GUI python=3.11 -y
conda activate GUI
python -m pip install -r requirements.txt
python main.py
```

The analysis package of Sputter's **Analyze** and **Static Frames** comes with the source checkout and the wheel (`utils/sputter_client`, about 102 MiB) and needs only
`requirements.txt`; another folder chosen in the workspace or `GIMAP_SPUTTER_CLIENT` use another package.

**macOS and BornAgain.** The released analysis workspaces do not require BornAgain. It is optional for
research simulations and their tests; install it from the Homebrew formula `mlz/homebrew/bornagain@24.1` as a wheel built for the same
Python version as GIMaP's environment, then install the rest with pip. The
[development guide](docs/development.md) gives the commands and how to check the wheel.

### macOS: portable package

Use the `macos-arm64` package on Apple Silicon or `macos-x86_64` on Intel (target: macOS 15+).
Extract it and double-click `Start_GIMaP.command`; preparation and any errors appear in Terminal.
The first launch verifies and installs its bundled runtime under
`~/Library/Application Support/GIMaP/runtimes/`. No separate Python installation is needed.
Keep `app/`, `runtime.tar.gz` and the launcher together. Packages are unsigned: for a trusted download, allow the
first start under System Settings ▸ Privacy & Security ▸ Open Anyway (macOS 15). Do not disable system protection. Only download an asset matching the documented
GIMaP version: older releases have different pages and features. Until that version has a package,
use the source installation above.

## Quick start

1. Start GIMaP: `Start_GIMaP.bat`, or `python main.py` from source. The **Start** page opens.
2. **Help ▸ Example Data ▸ GIWAXS — MAPbI₃ Film (DESY P08)…** copies a public GIWAXS frame and its
   calibration (`.poni`) to a folder you choose and opens it in **Analyze**. Your own frames: drop them or
   their folder on the window, or use **File ▸ Open Data…** (`Ctrl+O`).
3. Give the frame a geometry: **Find Calibration Automatically** in the banner finds the `.poni` beside the
   frame. For your own detector, calibrate from an image of a standard (**Tools ▸ Geometry Calibration…**,
   `Ctrl+Shift+G`) or enter the geometry; it is kept as the instrument profile of that detector.
4. Press **Run Automatic Analysis**. When it asks for a value it cannot know, such as the incidence angle
   (0.075° for this example), type it in the Results step and press **Run Again with These Answers**.
5. Read the peak table and the ring orientation in **Results**. Then **Send to Fitting**, **Export**, or
   **Batch Export…** for a whole folder; **File ▸ Save Project** (`Ctrl+S`) keeps the sample as you left it.

Chapter 1 of the [User Manual](docs/User_Manual.md) walks through this example and a GISAXS one (silver
nanoparticles, GALAXI), about ten minutes each.

## Documentation

- [User Manual](docs/User_Manual.md), in Chinese [User_Manual_zh.md](docs/User_Manual_zh.md): how to use
  GIMaP, from installation to every output file. **Help ▸ User Manual** (`F1`) opens the
  manual in your browser, in the interface language.
  The offline reading page has an expandable chapter outline and a search of headings and text.
- [Physics and Methods](docs/Physics_Manual.md), in Chinese [Physics_Manual_zh.md](docs/Physics_Manual_zh.md):
  what GIMaP computes — geometry, q, calibration, corrections, cuts, uncertainties, models — with the
  assumptions, the limits and the references (**Help ▸ Physics and Methods**).
- [CHANGELOG.md](CHANGELOG.md): what changed in each version, and the known limitations.
- [GIWAXS playbook](docs/agents/giwaxs-playbook.md) and [GISAXS playbook](docs/agents/gisaxs-playbook.md)
  (in Chinese): the default decisions of the command line, for scripts and agents.
- [docs/development.md](docs/development.md), [docs/architecture/](docs/architecture/) and
  [docs/ui/workspaces/](docs/ui/workspaces/): for developers; [docs/releasing.md](docs/releasing.md): how a
  release is made.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md): what is not GIMaP's own work, and its licences
  (**Help ▸ Third-party Notices**). The sources of the example data are in
  [tests/data/external/README.md](tests/data/external/README.md).

## Analyze → Fitting Workflow

1. In **Analyze**, **Send to Fitting** opens the horizontal cut (GISAXS) or I(q) (GIWAXS) in **Fitting**;
   its menu chooses the halves of a cut (both on |qy|, their mean, or one side). **Send Series to
   Fitting…** exports every frame into a folder `<name>_fitting/` and opens **Fitting ▸ In-situ series**,
   which fits every frame on the mean of both halves or on one half (**Halves of the cut**).
2. Fitting has four steps: **Curve → Model → Fit → Results**. In **Fit**, choose a method — **Predict
   parameters** (GIMaP's network and posterior, below; chosen for a GISAXS cut not fitted yet), **Refine the
   values in Model** or **Search the ranges, then refine** — and press **Fit** (`Ctrl+Return`); **Stop** keeps
   the best values so far of *Refine* and *Search* (a stopped Predict gives no new result). Predict parameters is
   Fitting's one network method: the fit1d kit and the quick physical fit (*Find the particle shape*) were
   removed in 0.2.0, so the choice is simple.
3. **Results** gives χ²ᵣ, every value ± 1σ and warnings (a value at a bound, strongly correlated values).
   The **Fitting** menu saves the data and fit (CSV with a JSON record), the plot and the model.

Fitting shows q in nm⁻¹ (Analyze uses Å⁻¹; the Curve step shows both). Fitting opens `.dat`, `.txt` and `.csv`
curves (a CSV by the names of its header: q, I, σ) and NXcanSAS `.h5` files.

## Predict parameters and 1D Predict

**Predict parameters** finds the particles of a 1D GISAXS cut and their values from the curve. GIMaP's
network, trained on simulated cuts of Fitting's own model, proposes compositions and values; the model
weighs them against the measured points (a posterior), and every solution is refined by least squares. Each
solution comes with its probability and the 68 % interval of every value. The network (about 13 MB) is in the
Git repository and in the portable version and runs with numpy: neither TensorFlow nor PyTorch is needed.
Physics and Methods, section 9.13, describes the method and its benchmarks.

- **One curve**: Fitting ▸ Fit ▸ **Predict parameters**, then **Fit**; **Particles** chooses what it tries
  (*The particles in Model*, *Spheres and upright cylinders (1–2)* or *Any particles (1–3)*). The solutions go to
  Results with their probability, the most probable one into Model; **Refine These Values** refines it. It takes
  from some seconds (the particles of Model) to a few minutes: the time grows with the number of points and of
  compositions tried, and depends on the computer.
- **Many curves**: **Tools ▸ 1D Predict — Fit Many Curves…** (also in the **Fitting** menu): **Add
  curves…** or **Use current cut**, set the composition, the q unit and sides, the cut's q_z and the σ of files
  without one in **Parameters…**, then **Fit curve**. The window has this one method.
- **Without the window**: Run Automatic Analysis, Batch Export's particle model, Process with AI and the command
  line fit a GISAXS cut with Predict parameters too.
- **Output**: every run of the window writes a new folder `AI_Fitting_Output/v5_<date>_<time>_<µs>/` in the GIMaP user data folder: `request.json`, `batch_summary.json`,
  `top20_candidates.json`, `fitting_run_summary.json` and, for every curve and half, `solutions.json`,
  `display.npz` and `fitting_curves.csv`. The folders are not removed automatically.
- **The network file**: Predict checks the weights against the SHA-256 in their record
  (`src/gimap/features/fitting/domain/posterior/data/flow_v1.json`) before it uses them; with a changed or
  missing file it does not start, and the message names the file.
- The earlier networks of 1D Predict (*General V5* and *Single RC specialist*) were removed in 0.2.0: on fit1d's
  held-out curves V5's median error of R was 32 %, that of Predict parameters is 0.6 % (Physics and Methods,
  section 10). fit1d and the quick physical fit were removed in 0.2.0 too; Physics and Methods, sections 9.12 and
  9.13, keep fit1d's benchmark for comparison.

## Command Line and MCP

`tools/gimap_agent.py` runs GIMaP's analysis without the window, for scripts and for agents (Codex,
Claude Code):

```bash
python tools/gimap_agent.py auto <frame> [<frame> ...] --notes "<your notes>" --out <folder>
```

- `auto` detects GIWAXS or GISAXS for each frame once its geometry is applied (`--technique giwaxs|gisaxs`
  forces one) and writes, for every frame, a `report.md` with each decision and its reason, the curves as
  CSV and the q map, plus a `summary.md` for the batch. Nothing is written next to the data: results go
  to `--out` (without it, to `assistant_runs/cli/` in the user data folder).
- A frame argument may be a file, a pattern such as `*.tif` (expanded by GIMaP when the shell does not, as
  in PowerShell) or a folder (every detector image in it, subfolders not searched). Each frame gets its own
  folder under `--out`; frames of the same name in different folders get `<name>_<folder>`. An `--out`
  folder that already holds the summary of an earlier run is refused unless `--overwrite` is given.
- `--mask FILE` applies a mask as **Load Masks** in Analyze reads it (a GIMaP masks `.json` or a mask image
  whose non-zero pixels are left out). Every report says which mask was applied, or that none was.
- `--flat-field PATH` divides every frame by a flat field (detector response: a detector image of the frame's
  size or a `.npy`, normalised to mean 1, pixels at or below 0.05 left out), as the flat field of Analyze's
  Corrections does; the report names it among its Decisions with the pixels it left out.
- `report.json` and `summary.json` name the release, the UTC time, the options as given (the notes too) and
  every input file (frame, calibration, mask, flat field) by path, size and SHA-256; a model fit also names its network,
  the SHA-256 of the network's weights and the seed. Every CSV starts with `#` lines that name the release,
  the inputs and the geometry. A run repeated on the same input gives the same files except for the time
  and the durations.
- A GISAXS model fit takes from some seconds to a few minutes per frame (`--no-fit` leaves it out).
- A series is analysed in its final state: the last fifth of its frames summed, at most 10 (below ten
  frames the last frame alone); `--frame` and `--sum` choose other frames.
- Exit codes: `0` everything analysed and nothing open; `2` at least one frame has a question under *Needs
  attention* (a missing value, a judgement such as the GISAXS model, or no geometry); `1` at least one frame
  failed (`1` wins over `2`).
- `status`, `find-calibration`, `tools` and `call` give finer control; `mcp` serves the same tools as an
  MCP server on stdio.

Read the playbooks ([GIWAXS](docs/agents/giwaxs-playbook.md), [GISAXS](docs/agents/gisaxs-playbook.md))
before relying on the numbers: they say which default decisions may not fit your question.
`python tools/gimap_agent.py auto --help` lists every option.

### Worked example · GALAXI GISAXS

Run this command from the source folder to repeat the Fig. 4 analysis with covariance-aware fit weights.
It uses the public GALAXI frame, its calibration and the reported incidence angle of 0.463°.

```sh
python -m tools.gimap_agent auto tests/data/external/gisaxs_galaxi/galaxi_data.tif --calibration tests/data/external/gisaxs_galaxi/galaxi_bornagain.poni --incidence-deg 0.463 --out fig4
```

Open `fig4/galaxi_data/report.md` to see the fit level and the cut's vacuum q_z under *Decisions*.
At q_z = 0.5226 nm⁻¹ the 5.98 nm upright cylinder has q_z·R = 3.13. The report flags it as a possible
sphere (`cyl_sphere:R_2`). BornAgain's reference model uses spheres of radius 5.75 nm.
The fit uses 596 points. At the measured intensity maximum their spacing is 0.00466 nm⁻¹,
or 0.93 times the validation spacing. The sphere with a paracrystal and the upright cylinder together
have composition probability 0.9995. Their two reported solutions have probabilities 0.5126 and 0.4869.
`horizontal.csv` contains the signed Yoneda cut and `vertical.csv` the vertical cut. `fit_curve.csv`
gives the most probable fit versus |qᵧ|, averaging the two sides where they overlap. `fit_solutions.csv` lists
the candidate solutions and their probabilities. Exit code 2 means that an item needs attention in the report.
The same folder contains `qmap.png` and `report.json`. The run summaries are
`fig4/summary.md` and `fig4/summary.json`.

## How to cite

If you publish results obtained with GIMaP, please cite it and name the version you used. The metadata
are in [CITATION.cff](CITATION.cff) (GitHub's **Cite this repository**); **Help ▸ How to Cite GIMaP…** in
the program shows the reference for the version you run, with **Copy** and **Copy BibTeX**. GIMaP has no
DOI yet, so cite the repository and the version:

> Zhai, Y. GIMaP: Grazing-Incidence Mapping Package (version 0.2.0) [Computer software].
> https://github.com/zyffcc/gisaxs_gui

Where you rely on a method or a data set that GIMaP builds on, cite it as well: the
[Physics and Methods reference](docs/Physics_Manual.md) names the published methods it uses, and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) the sources of the example data.

## System Requirements

- **Release targets**: Windows x64 and macOS 15+ (separate Apple Silicon and Intel packages). Portable
  packages include Python. Each release must pass the platform checks and clean-machine package
  acceptance in [the release guide](docs/releasing.md); see the release notes for completed acceptance.
  BornAgain is optional on macOS. **Linux**: from source; the test suite runs on Ubuntu 24.04 in CI.
- **Python** >=3.10 to run from source, tested on 3.10 and 3.11.
- **Screen**: 1280 × 720 or larger (the smallest window is 1024 × 640). GIMaP follows the display scaling of
  the operating system; **View ▸ Font Size** changes the text size.
- **Disk**: the wheel with the Sputter package measured 139 MiB on Apple silicon with Python 3.10.
  Its fresh virtual environment occupied 677 MiB, counting installed file sizes and excluding
  the base interpreter and pip cache. The environment with all optional packages needs about 2 GB.
- **Memory and speed**: reducing one frame in Analyze takes 0.06 s for a Pilatus 1M GISAXS frame and 0.7 s for a
  2048 × 2048 GIWAXS frame (the first frame of a detector 0.13 s and 1.0 s), and the process then holds about
  0.2 GB and 0.6 GB (`tools/benchmarks/analyze_speed.py`, a 32-thread desktop CPU). The window, Batch Export of
  long series and Sputter's analysis need more.
  In the fresh core installation, replaying the public GALAXI horizontal cut from the command line
  reached 169 MiB of process-tree resident memory (sampled every 20 ms). Run
  `python tools/check_wheel.py` to repeat the install, disk measurement and headless replay.
- **CPU**: everything runs on the CPU.

## Dependencies

The core, `requirements.txt`:

- numpy>=1.24,<2.0
- scipy>=1.10
- matplotlib>=3.7
- pyqtgraph>=0.13.7,<0.15
- PyQt5>=5.15
- opencv-python>=4.8
- h5py>=3.9
- hdf5plugin>=4 (reads NeXus/HDF5 frames compressed with bitshuffle or LZ4, as Eiger detectors write them)
- fabio>=2023.4.0
- PyYAML>=6.0
- psutil>=5.9 (optional: Batch Export reads the physical cores and the free memory with it to choose how
  many frames to reduce at once; without it GIMaP asks the operating system)
- threadpoolctl>=3.1 (optional: Predict parameters sets numpy's BLAS to one thread with it and then runs on several
  threads, with the numbers of one; without it Predict runs on one thread)

Optional parts, each needed only for the function named; GIMaP starts without them and says which file to install:

- `requirements-tensorflow.txt`: tensorflow>=2.15,<=2.16 on Linux and macOS, tensorflow-intel>=2.15,<=2.16 on
  Windows, for research training only;
- `requirements-bornagain.txt`: BornAgain==24.1 on Windows and Linux (installed separately on macOS);
- `requirements-ai.txt`: anthropic>=1.8 and openai>=1.40, for Process with AI;
- `requirements-full.txt`: all of them.
- StarDist, to separate touching particles in SEM Particle Analysis, runs in a separate Python environment
  made from `requirements-sem-stardist.txt`, with a model folder of your own.

## Development

Install the development dependencies and run the unified verification command:

```bash
python -m pip install -r requirements-dev.txt
python tools/check.py
```

This runs the test suite (about 14 minutes), an offscreen start-and-close check of the real main window
with its six pages, and the deliberately narrow Ruff baseline, without formatting unrelated code. The
tests use only data that are in the repository: the public data in `tests/data/external/` (sources and
licences in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)) and the example frames and curves in
`TestSAXSdata/`, the authors' own measurements, released with GIMaP under its MIT License. Configuration is in
`pyproject.toml`; details are in [docs/development.md](docs/development.md), and the rules for
contributors and coding agents (in Chinese) are in [AGENTS.md](AGENTS.md).

## Updating a source checkout

From inside GIMaP: **Help ▸ Check for Updates…** in a source folder (a clone, or a folder from **Code ▸ Download
ZIP**) lists what is new on GitHub and offers **Update and Restart**. A clone is moved forward to its branch
(`git merge --ff-only`) and left alone when that is not a plain step forward or would overwrite one of your
edits; a ZIP folder gets only the files that differ from GitHub, checked against their Git hash, and the files
it replaces are kept in `updates/` of the user data folder. Then GIMaP starts again (User Manual, section 2.4).

Outside GIMaP, double-click `Update_GIMaP.bat` in the folder (it needs Git), or run in the folder of the checkout:

```powershell
powershell -ExecutionPolicy Bypass -File tools\update_source.ps1
```

`tools/update_source.ps1` updates the branch that is checked out from GitHub (`origin`) and says what it
found and what it did:

- Nothing new: nothing is changed. New commits only: the branch moves forward to them.
- After the history was rewritten (see below): the state you have is first kept as a branch
  `backup/<date>-<time>-<commit>`, then the branch is moved to the new history.
- Your edits of tracked files are put aside (`git stash`) and put back on top of the new version; a copy
  stays in the stash. When they do not fit the new version, the new version is left complete and the
  script says how to get them back.
- Files Git does not track or ignores — your data, results, `AI_Fitting_Output/` — are not touched, and
  the settings and instrument profiles are outside the checkout anyway (`%APPDATA%\GIMaP`). When the new
  version brings a file to a place where you have a different file of your own, the script stops before it
  changes anything.
- Files that GIMaP checks byte for byte (the analysis package of Sputter) and that an older
  checkout holds with converted line endings are written again as the repository has them, also when there is
  nothing new to download. Git does not notice the difference on its own.
- When Git cannot replace a file because another program has it open (GIMaP itself, an editor), the
  version you had is put back whole, with your edits where they were: close the program and run the script
  again.
- When the list of Python packages changed (`requirements.txt`), it says so. If you start GIMaP with `Start_GIMaP.bat`, there is nothing to do: its next start
  adds the new packages itself. In an environment you set up yourself (conda, venv), run the command the
  script prints for each changed list, such as `python -m pip install -r requirements.txt`.

Add `-DryRun` to see what an update would do without changing anything. At the end the script prints how
to go back to what you had, and how to delete the backup once things look right. The script needs Git 2.16
or newer and says so when it finds an older one.

A folder without `.git` is not a checkout, and the script changes nothing in it. A portable version is
updated by installing the new version (its ZIP or its installer) into a new folder. A folder from **Code ▸
Download ZIP** is updated from inside GIMaP (above), downloaded again,
or replaced by a clone (`git clone https://github.com/zyffcc/gisaxs_gui.git`), which the script updates
from then on.

### A checkout last updated before 2026-10-13

The history of `main` was rewritten on 2026-10-13 (and once more on 2026-10-21, after the removed commits
had been merged back from an old clone; `tests/test_release_history.py` now fails on a branch that holds
them). A clone last updated before that day can hold commits that are no longer on GitHub: `git pull` then
stops with an error, or tries to merge the old history with the new one. Do not merge, and do not push from
such a clone; move it to the new `main` as described here (or clone again).

Such a checkout does not have the script yet. It is first moved to the new `main` with two plain commands,
with `main` checked out:

```powershell
git fetch origin
git reset --hard origin/main
```

Then run the script once, with the command at the top of this section. On Windows the two commands can leave
files that GIMaP checks byte for byte (the analysis package of Sputter) with the line endings the
older checkout had given them, and those parts do not start until the script has written them again. From then
on, update with the script. (On Linux or macOS, where Windows PowerShell is missing, nothing was converted, and `git pull`
works again after the two commands.)

`git reset --hard` discards your edits of tracked files, and commits you made yourself are no longer on the
branch. To keep them, run `git stash` (edits) or `git branch my-work` (commits) first; afterwards
`git stash pop` puts the edits back, and `git cherry-pick <commit>` brings a commit over. Do not merge or
push `my-work` itself: it carries the old history. Files Git does not track stay, with one exception: where
the new version has a file at the same place — for example a file you had copied by hand into a folder the new
version brings, such as `utils/sputter_client/` — the file of the new version replaces yours without asking.

To keep all of that instead, let the script do the first update: `git fetch origin`, then
`git checkout origin/main -- tools/update_source.ps1`, then the script. It keeps the state you have as a
backup branch, puts your edits back, stops before it would replace a file of yours, and writes the model
files again in the same run.

### A checkout of 0.0.2 that was used for fitting

Such a checkout has one edit you did not make yourself: `config/model_parameters.json`, where 0.0.2 kept
the model of Fitting. Its values are not carried over: 0.1.0 and later keep the model in the user data
folder and start with a neutral one. The script reports the file as an edit that does not fit the new
version and ends with exit code 2: the new version is complete, and what you had changed waits in the
stash. When this file was your only edit, delete that copy with `git stash drop`. Do not run
`git stash pop` for it, although the script names that command for edits you want back: it would write
conflict markers into the file, which is the model a new user of Fitting starts with. (With other edits in
the same stash: `git stash pop`, then `git checkout HEAD -- config/model_parameters.json` to put the file of
the new version back, then `git stash drop`.)

## License

GIMaP's own code and documentation are released under the MIT License: see [LICENSE](LICENSE). What is not
GIMaP's own work keeps its own licence; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) (also **Help ▸
Third-party Notices**) lists it all:

- The Windows portable package bundles components under the GPL-3.0 (PyQt5, BornAgain) and the LGPL (Qt,
  among others), so the package is distributed under the terms of the GPL-3.0 for those parts. Its
  `licenses\` folder holds the licence files of every bundled component (see `licenses\README.txt`).
- The example data in `tests/data/external/` keep their own licences (GPL-3.0, CC BY 4.0 and others).
- Section 5 of the notices covers the trained networks and research code bundled for Predict parameters
  and the Sputter workspace.

## Feedback and Contact

- Bugs and questions: [GitHub Issues](https://github.com/zyffcc/gisaxs_gui/issues). **Help ▸ Report a
  Problem…** copies the versions of GIMaP and of your system (no paths, no data) and opens a new issue in
  your browser. Unexpected errors are written to `errors.log` (**Help ▸ Open Error Log Folder**).
- Feedback, bug reports or collaboration questions by e-mail:
  [yufeng.zhai@desy.de](mailto:yufeng.zhai@desy.de).
