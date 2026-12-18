# Development setup

- **Last verified**: 2026-10-06 (Windows 11, Python 3.10.18, pytest 9.1, ruff 0.16); the macOS section
  2026-10-14 (macOS 14.6, Python 3.10.20, PyQt 5.15.11)

GIMaP requires Python >=3.10. Desktop CI tests Python 3.10 and 3.11 on Windows, macOS
(Apple Silicon and Intel), and Linux. CI installs the SasView data loader from
`requirements-ci.txt` to check NXcanSAS interoperability and prints the reason for each skipped test.

## Install the development dependencies

Create and activate an environment first, then install the development dependency
set. It includes the runtime requirements plus pytest and Ruff.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

On macOS, install a compatible BornAgain wheel separately as described below.
`requirements.txt` intentionally does not request BornAgain from PyPI on macOS
because the project does not publish a macOS wheel there.

## BornAgain 24.1

### Windows and Linux

BornAgain publishes Python wheels for Windows and Linux. With Python 3.10 or 3.11,
the pinned entry in `requirements.txt` installs it normally:

```bash
python -m pip install -r requirements-dev.txt
python -c "import bornagain; print(bornagain.__file__)"
```

### macOS

BornAgain recommends its Homebrew tap because it does not publish prebuilt macOS
packages. Install version 24.1 and inspect the generated wheel:

```bash
brew tap mlz/homebrew https://jugit.fz-juelich.de/mlz/homebrew/
brew install mlz/homebrew/bornagain@24.1
bornagain_info
```

The wheel is CPython-ABI-specific. For example, a filename containing `cp314`
cannot be installed into GIMaP's Python 3.10 environment. Install the Homebrew
wheel only when its `cp3xx` tag matches `python --version`:

```bash
python -m pip install /path/from/bornagain_info/bornagain-24.1-cp310-*.whl
python -c "import bornagain; print(bornagain.__file__)"
```

If the tags do not match, do not force the installation. Build BornAgain 24.1
against the same interpreter used by GIMaP, or use a matching wheel produced by
the project team. The upstream build documentation is at
<https://bornagainproject.org/24/deploy/build>.

## Checks

Run every check with one command (any platform):

```bash
python tools/check.py
```

It runs these steps in order. Each step runs even when an earlier one failed, and
a summary with one line per step (result, time, pytest's counts) comes at the end.

| Step | Command | Role |
| --- | --- | --- |
| Main test suite | `python -m pytest tests` | gate |
| Offscreen smoke | `python tools/offscreen_smoke.py` | gate |
| Ruff | `python -m ruff check .` | gate |

- The **offscreen smoke** starts and closes the real main window with in-memory
  settings, session and preferences. It requires 6 pages (Start, Analyze, Fitting,
  Compare, Sputter, 2D Prediction), builds the three that are made on first use (Compare,
  Sputter and 2D Prediction), and prints `Offscreen startup OK: pages=6, …`.
- **Ruff** selects only `E9`, `F63`, `F7` and `F82`: syntax errors, invalid
  comparisons and control flow, and undefined names. A pass says nothing about style.
  Do not run a broad formatter; it would rewrite many files.
- The research tests of the earlier 1D fitting code went with that code in 0.2; `--research` is still accepted
  and does nothing.
- Exit code: `0` when every gate step that ran passed, `1` when one failed or the
  run was interrupted (`2` for a wrong command line).
- Qt runs offscreen (`QT_QPA_PLATFORM=offscreen` unless set), and `GIMAP_HOME`
  points to a temporary folder unless set, so the check never touches the real
  user data folder.

Options:

```bash
python tools/check.py --skip tests              # smoke and ruff only (seconds)
python tools/check.py -- -x -k analyze          # arguments after -- go to the main suite's pytest
python tools/check.py -- tests/test_ui_source_of_truth.py   # test paths replace tests/
python tools/check.py --processes auto          # the main suite in one pytest process per processor
```

An option's value (`-k tests`, `--deselect tests/test_x.py::t`) is not a test path,
so `tests/` still runs.

`--processes N` splits the test files by size into 4·N parts and runs each as its own pytest, with its own
temporary `GIMAP_HOME`, N at a time; each output is printed when its part ends, a line every five minutes names the
parts running, and the summary adds up the counts. A part still running after an hour (`GIMAP_CHECK_PART_LIMIT_S`
sets another limit) has stalled: what it wrote is printed and it is stopped and counted as failed. A test running
longer than 15 minutes writes the stack of every thread into that output (`faulthandler_timeout` in
`pyproject.toml`), which shows where it waits. A pytest process keeps what the tests leave behind, which is why
the parts are small: four processes with a quarter of the suite each outgrew a 16 GB runner. The desktop CI uses
`--processes auto`: in one process the suite takes about four hours on GitHub's runners. Timing tests can fail when
the computer is busier than its processors allow; then use fewer processes.

Times on the development machine (2026-12-17): main suite about 26 minutes in six processes (about 5,700 tests),
smoke about 3 s, ruff under 1 s.

When the output goes to a file or a pipe (a log, an agent), `check.py` writes UTF-8
so that units such as `Å⁻¹` survive; set `PYTHONIOENCODING` to choose another encoding.

### Windows

A bare `python -m pytest` runs only `tests/` (`testpaths` in `pyproject.toml`); the research
tests run only as the separate `check.py` step, which Windows skips (one of them imports the
POSIX-only `resource` module and would stop collection). To run the main suite by hand:

```powershell
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest tests -q
python -m pytest tests/test_architecture_dependencies.py tests/test_ui_source_of_truth.py tests/test_ui_design_system.py
```

`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen` unless already set, gives every run its
own `GIMAP_HOME`, and applies the light theme at 9 pt. On Windows it registers any missing
Arial, Segoe UI and Microsoft YaHei fonts from the system font folder and selects Segoe UI.

### macOS

- A thread other than the main one gets a 512 KB stack on macOS; `numpy.linalg.inv` / `solve` or a
  Matplotlib figure save on it ends the whole process (bus error), not a test. `TaskRunner` asks for
  `WORKER_STACK_BYTES` (`src/gimap/app/presentation/task_runner.py`: 16 MB on macOS, the system's own size
  elsewhere). Any other `QThread` or `QThreadPool` that computes calls `setStackSize(WORKER_STACK_BYTES)`
  before it starts; `tests/test_task_runner_stack.py` and `tests/test_tool_threads_stack.py` check this.
- PyQt5's exit hook deletes every QObject that Python owns and that has no parent while it walks its table of
  wrappers; one whose deletion takes wrapped children with it crashed the exit (`sip_api_get_address` in
  `cleanup_qobject`, about one run in ten). `run_window` (`src/gimap/app/window.py`) calls `release_qt_objects()`
  (`src/gimap/app/presentation/qt_exit.py`) after the event loop; a script that builds the window and exits
  without `app.exec_()` calls it too.
- Do not set `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS` to make a run pass: single-threaded BLAS hides
  that crash. Under heavy parallel load the timing tests can fail; run fewer test processes at once.

### Screenshots

Tests are already themed and have fonts. A standalone screenshot script has to do
what `main()` and `conftest.py` do: load fonts including a CJK one
(`QT_QPA_FONTDIR` set to the system font folder — `C:/Windows/Fonts` on Windows, `/System/Library/Fonts` on
macOS — and `QFontDatabase.addApplicationFont` on a Chinese font there, such as `msyh.ttc` or
`Hiragino Sans GB.ttc`; without it Chinese shows as empty boxes),
`app.setFont(QFont("Segoe UI", 9))`, and `apply_theme(mode, 9.0)`. Use public data (`tests/data/external/`) or
synthetic images only, and save the English and Chinese picture under the same name. Check both the
light and the dark theme, and both languages. Set `GIMAP_HOME` to a temporary
folder: a script that calls `create_app_context()` reads and writes the real user
data folder, and even with in-memory repositories (as in `tools/offscreen_smoke.py`)
opening Fitting writes `model_parameters.json` there when it is missing.

## Python Views

GIMaP does not use Qt Designer forms or pyuic output. Static layouts are
hand-maintained `presentation/views/*_view.py` files: widgets, layouts, object
names, tab order and visual defaults only, importing no application, domain or
infrastructure module. Behaviour lives in the page, its bindings or mixins. See `docs/architecture/dependency-rules.md` for
every rule the tests enforce (1500 lines per module, imports, test names); `tools/check.py` lists the
modules over 800 lines after its summary.

Never call `resizeSections()` on a header Qt created (a protected slot: PyQt 5.15.11 raises); use
`QMetaObject.invokeMethod(header, "resizeSections", Qt.DirectConnection)`, as
`compare/presentation/views/compare_page_view.py` does.

## pyqtgraph

`requirements.txt` pins `pyqtgraph>=0.13.7,<0.15`. It draws the detector images
and curves of Analyze, Fitting, Compare and the automatic analysis
(`DetectorView`, `CurvePlot`), so it is required; modules import it lazily, inside
the functions that use it.

Focused display verification:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest tests/test_display_artist_reuse.py tests/test_scientific_image_viewer.py tests/test_fitting_curve_rendering.py
```

## Version and release

The maintainer's checklist for a release, from choosing the version to the published GitHub release,
Zenodo DOI and paper submission, is [docs/releasing.md](releasing.md).

- The version is written once, in `src/gimap/shared/version.py` (`__version__`). The About box and the
  export records that name the software read it from there.
- Every version gets an entry in `CHANGELOG.md`: what a user gets, and the known limitations. The first
  paragraph of `README.md` and the preface and section 14.12 of `docs/User_Manual.md` (and `docs/User_Manual_zh.md`) name the version too.
- The portable Windows version is built with `tools/build_portable_release.ps1`: it packs a Conda
  environment with `conda-pack` together with the application files. The environment is
  `gimap-release` (the default of `-EnvironmentName`), kept apart from the one you develop in, with
  Python 3.10 from conda-forge and only `requirements.txt` from pip. Create it once:

  ```powershell
  conda create -n gimap-release -c conda-forge --override-channels python=3.10 -y
  conda run -n gimap-release python -m pip install -r requirements.txt
  ```

  Do not upgrade conda's pip or setuptools in it and do not add torch (Sputter installs it on the first
  Predict): conda-pack refuses an environment where pip replaced files of conda packages, and every
  extra package would reach the users. After `requirements.txt` changes, run the pip line again; when
  conda-pack reports files "deleted/overwritten", remove the environment
  (`conda env remove -n gimap-release`) and create it again. pip's leftover `~name` folders are left
  out of the package. When the ZIP is larger than one
  GitHub asset may be, the script also writes the part files and
  `00_Download_and_Install_GIMaP-<version>.bat`, the file users download from the GitHub Release tagged
  `v<version>`.
- `-ListOnly` prints the application files the package would hold, without packing anything: check
  the list before a release.
- Before it packs, the build runs `tools/collect_licenses.py` (standard library only). It writes
  `licenses/` into the package: the licence files of every Python distribution and conda package of the
  environment, the GPL-3.0 text for PyQt5 (its wheel has none), `THIRD_PARTY_NOTICES.md` and `LICENSE`.
  A GPL-3.0 or LGPL-3.0 package without its text stops the build, and so does a conda package that is not
  from conda-forge; a package under another GPL or LGPL version is listed with a warning, for a check by
  hand against `THIRD_PARTY_NOTICES.md`. The conda licences are read from the package cache, so do not run
  `conda clean --all` before a build. Next to the files to upload (the ZIP, or its parts and the two
  installers) the build writes `SHA256SUMS.txt` (`sha256sum -c SHA256SUMS.txt`; `--ignore-missing` for a
  part of them).
- The weights of Predict parameters' network (`src/gimap/features/fitting/domain/posterior/data/flow_v1.npz`,
  about 13 MB) are tracked by Git, so a clone runs Predict and its tests. `.gitignore` still ignores `*.npz`
  elsewhere: a new network is added with `git add -f`, and its record `flow_v1.json` (from
  `tools/ml1d/export_checkpoint.py`) names its SHA-256, which the loader and the release builder check;
  `tools/ml1d/model_card.py` writes `MODEL_CARD.md`. `.gitattributes` marks the weights binary. The networks of
  1D Predict V5 (`modules/Fitting_1D_Model/Workflow_v5/`, about 56 MB) were removed in 0.2.0. A checkout made on
  Windows before 2026-10-13 may hold files of the folders marked `-text` (the analysis package of Sputter) with
  converted line endings, and Git does not notice it: `tools/update_source.ps1` writes them again. The fit1d kit
  (`utils/gisaxs1d_gui_kit/`, about 62 MB), its release check `tools/list_fit1d_release_files.py` and the dependency
  `threadpoolctl` were removed in 0.2.0: Fitting has one network method, Predict parameters.
- 0.2.0 is a release (`PRE_RELEASE = False` in `src/gimap/shared/version.py`, the About box). For a later
  pre-release, `PRE_RELEASE`, `README.md`, the manual (introduction, Known limitations, FAQ, Version and Contact)
  and `CHANGELOG.md` say so together (see [releasing.md](releasing.md)).

- Research and personal folders (`research/`, `_handoff/`, `validation/`) stay forbidden in the package without
  exception; the builder does not install dependencies or modify the environment.
- New GUI source files, and new documents that Help or the manuals use (`docs/`, `CITATION.cff`,
  screenshots), still need to be tracked before a normal release. `-AllowUntracked` leaves them out; it
  does not make an incomplete application releasable. Modified tracked files are
  included as they are on disk: review the warnings and intended changes before building. During
  an integration in a dirty user checkout, deliver the isolated update patch rather than publish
  that entire checkout.

## Updating a source checkout

`tools/update_source.ps1` updates the checked-out branch of a checkout from `origin`
(`powershell -ExecutionPolicy Bypass -File tools\update_source.ps1`, `-DryRun` to report only): a
fast-forward when origin only added commits; when the histories diverged, a branch
`backup/<date>-<time>-<commit>` of the state before, then `git reset --hard origin/<branch>`. Modifications
of tracked files go through `git stash` and back; untracked and ignored files are never changed (the script
stops when the new version would overwrite one). Tracked files that `.gitattributes` marks `-text` (the analysis
package of Sputter) and that the checkout holds with converted line endings are written again, also
when there is nothing to update. Exit code 0: updated or nothing to do; 1: not updated, or not completely;
2: updated, but the modifications wait in the stash. `README.md` describes it for users, with the two plain
commands for a checkout that does not have the script yet.

- The script needs Git 2.16 or newer and stops with that sentence when it finds an older one.
- When Git cannot replace a file because another program holds it open, the script writes the files Git had
  already replaced again as they were and puts the modifications back where they were (exit code 1,
  "Nothing is left half way"); the next run, with the program closed, finishes the update
  (`tests/test_release2_updater_recovery.py`).
- A checkout that ran 0.0.2 ends with exit code 2 because of one file: `config/model_parameters.json`, which
  0.0.2 wrote its fits into and which is now the tracked template of a new user's model. That modification
  is meant to be dropped (`git stash drop` when the stash holds nothing else). `git stash pop`, which the
  script prints for modifications somebody wants back, writes conflict markers into the template; with other
  modifications in the stash, `git checkout HEAD -- config/model_parameters.json` after the pop puts the
  template back.

The history of `main` was rewritten on 2026-10-13. A clone last updated before that day can hold commits
that are gone from GitHub: do not update it with `git pull`, and merge or push nothing from it, since that
would bring the old history back to GitHub.
Move such a clone to the new `main` first: with the script (a clone that does not have it yet gets it with
`git fetch origin` and `git checkout origin/main -- tools/update_source.ps1`), or with `git fetch origin`
and then `git reset --hard origin/main` (edits of tracked files and local commits are lost unless they were
stashed or kept on a branch, and an untracked or ignored file at a place where the new version has a file
is overwritten). After the two plain commands, run the script once: `git reset --hard` does not write
again the files whose content did not change, so on Windows they keep their converted line endings and the
parts that check them byte for byte refuse them. Carry own commits over with `git cherry-pick` onto the new `main`, not
by merging the old branch, and delete the `backup/…` branch once things look right: until then it keeps
the old history on that computer.

What still holds the old history in such a clone afterwards, when it must be gone from that computer too:

- the `backup/…` branch and the stash the script left (`git branch -D backup/…`, `git stash drop`), and any
  branch of your own that was made before the rewrite;
- a tag that was moved or deleted on GitHub: `git fetch` leaves an existing local tag as it is
  (`git fetch origin --tags --force` takes the moved ones over, `git tag -d <name>` deletes one);
- Git's own record of where the branches were (the reflog) and the objects nothing points at any more:
  they stay readable by their commit id until Git prunes them, after weeks.
  `git reflog expire --expire=now --all` and then `git gc --prune=now` remove them at once.

A fresh clone has none of this.

## Evaluation cases

`tools/eval_giwaxs_agent.py` reads its cases from `docs/agents/eval/local/`, which Git ignores: a case names
real files and what was measured on them, so a case built on private or unpublished data stays on the
computer that holds the data. A fresh clone has no case; the tool then says so and ends with exit code 2,
and the tests that need a real case are skipped. `docs/agents/eval/README.md` describes the format.
