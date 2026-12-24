# GIMaP User Manual

GIMaP is a desktop program for grazing-incidence X-ray scattering: GISAXS and GIWAXS. It turns
detector frames into calibrated curves (I(q), I(qy), I(χ)), finds peaks, orientation and sizes,
fits particle models to 1D curves, follows in-situ series and compares runs. Every curve keeps a
record of where it came from and with which settings.

This manual describes version 0.2.0. The workspaces (Analyze, Fitting, Compare, Sputter) are for daily work; Sputter
runs an analysis package that comes with GIMaP (chapter 8). The Labs pages and 1D Predict are
experimental. **Help ▸ About GIMaP** shows the version you are running. `CHANGELOG.md` in the program
folder lists the changes since 0.0.2 and the known limitations; chapter 13 collects the limitations.

This manual says what to do and what you get. How GIMaP computes what it shows (formulas, thresholds,
error models) is in a separate reference, Physics and Methods
([`docs/Physics_Manual.md`](Physics_Manual.md), **Help ▸ Physics and Methods**). Where a method matters
for a decision, this manual links to its section there. Its section 14.13 lists the checks of GIMaP's numbers
against independent programs (pyFAI, pygid, BornAgain) and tabulated values.

New to GIMaP? Start with chapter 1: two walk-throughs of about ten minutes each, on public data.

**Help ▸ User Manual** (`F1`) opens this manual as an offline page in your browser; `F1` opens it at the
chapter of the page shown. On the left are an expandable chapter outline and **Search this document**,
which searches headings and text. Click a chapter or a search result to jump to it; the outline marks
the current section. Press `/` to focus search, `Enter` to open the first result and `Esc` to clear it.
In a narrow window, **Contents** opens the outline. The page follows the light or dark appearance of
your browser or system, and prints in light colours. Formulas and commands are shown in fixed-width
blocks with their line breaks; long lines scroll within the block.

## Contents

1. Quick start
2. Installation and updating
3. The window
4. Geometry and calibration
5. Analyze
6. Fitting
7. Compare and stages
8. Sputter
9. Tool windows
10. AI assistant
11. Labs
12. Output files
13. Known limitations
14. Troubleshooting, FAQ, version and contact

## 1. Quick start

Two walk-throughs, each about ten minutes: one GIWAXS frame and one GISAXS frame, both public data.
Each goes the same way: open the frame, give it a geometry, run the automatic analysis, read the
results, send the curve to Fitting. No AI is used.

### 1.1 Before you start

The two data sets come with GIMaP, in the portable version and in a source checkout. They are in the
folder `tests/data/external/` of the program folder:

| Folder | Files | What it is |
|---|---|---|
| `giwaxs_p08_mapi/` | `S121_MAI_A2_00841.tif`, `LaB6_2021_12_DESY_P08.poni` | GIWAXS of a MAPbI₃ perovskite film, DESY P08, PerkinElmer 2048 × 2048 detector, notebook αi = 0.075° |
| `gisaxs_galaxi/` | `galaxi_data.tif`, `galaxi_bornagain.poni` | GISAXS of Ag nanoparticles, GALAXI (Jülich), Pilatus 1M, λ = 1.34 Å, αi = 0.463° |

`tests/data/external/README.md` gives their sources, licences and documented geometry.

1. Start GIMaP (chapter 2). The **Start** page opens.
2. Choose **Help ▸ Example Data ▸ GIWAXS — MAPbI₃ Film (DESY P08)…**. It copies the GIWAXS example
   (the frame, its `.poni`, example CIFs, the notebook's metadata and `SOURCE_AND_LICENCE.md`) to a folder you choose, by default
   `Documents\GIMaP examples\giwaxs_p08_mapi`, and opens the frame in Analyze. Step 1 of section 1.2 is
   then done. GIMaP writes its results next to the data, in a folder `gimap_analysis/`, so working on a
   copy keeps the program folder clean. You can also copy the folder yourself and open the frame from
   the Start page (section 1.2).
3. For section 1.3, choose **Help ▸ Example Data ▸ GISAXS — Ag Nanoparticles (GALAXI)…** the same way.
   Keep each example in a folder of its own, as the default folders do. **Find Calibration
   Automatically** looks in the frame's own folder first (section 4.2). If several files appear,
   select the `.poni` supplied with that example.

**Help ▸ Example Data** also has a silver behenate calibrant (**SAXS — AgBh Calibrant (pyFAI)…**) and a GIWAXS
frame taken with a tilted detector (**GIWAXS — PbTe, Tilted Detector (Xeuss)…**). The tooltip of each entry names its source and licence, and the copy comes
with `SOURCE_AND_LICENCE.md`.

![The Start page](manual_images/en/01_start.png)
*On Start, click Nanostructure to analyze detector images. For existing curves, use Import 1D cuts… on the same card.*

### 1.2 GIWAXS: a perovskite film

**1. Open the frame.** On the Start page press **Open Files…** and choose `S121_MAI_A2_00841.tif`
(or drag the file onto the window). **Analyze** opens. Check:

- the command bar names the file, and the step **Data** the detector and its size, `Perkin · 2048×2048 px`;
- the step **Data** is ✓ and **Mask & corrections** says how many pixels are left out
  (`0.0058 % of the pixels left out`: isolated hot and dead pixels);
- **Geometry** shows the distance and wavelength, marked **!** with *αi missing · 0° used*: until you enter αi
  (step 2), an orange bar over the image says that the curves are a preview at 0°. **Cuts** shows *Ring and bands*.

**2. Check the geometry.** Open **Geometry** and check that its source is
`LaB6_2021_12_DESY_P08.poni`, with a distance of 811.8 mm and a wavelength of 0.6888 Å.
Analyze reads the matching `.poni` beside the frame when it opens the frame. If the file is elsewhere,
choose **Load .poni…** and select it. Enter `0.075`, the value of the public example notebook, in the
**αi** field of the command bar and press Enter.
The curves appear before the peak search. Automatic analysis compares the reference angle with the angle
measured on the frame and replaces it only when two features of the frame each exclude it. If the
experiment log confirms your value, select **Keep entered αi** below the command bar before running. The
same choice appears in **Geometry**. **Review αi** opens the comparison under the bar: the reference value
and where it came from, the frame estimate and each feature, the angle in use, **Use frame αi** when the frame's value is not the one in
use, **Keep nominal αi**, which keeps the reference angle and settles the point on the frame's αi (it ticks
**Keep entered αi**, and is shown also while the reference angle is in use), and **Edit αi…**, which takes you to
the angle field.

![The reference angle and the option to keep it before analysis](manual_images/en/02b_incidence_choice.png)

**3. Run the automatic analysis.** Press **Run Automatic Analysis** in the command bar (*Run Analysis* when the window is narrow) or in Results. The **Results** tab
shows the peaks and ring orientations. The run compares the entered 0.075° with the angle measured on
the frame, 0.501 ± 0.012°. Only the specular spot gives that value; the shadow edge does not resolve the
angle. The run therefore keeps 0.075° and lists *frame estimate of αi* under **To check**, beside *Refraction*
(q_z is not corrected for the film's refraction, section 5.2); the **Results** step reads *Done · Review αi*: the run
is complete and asks you to check the angle. The run counts only the
specular spot, the shadow edge and the Yoneda band, so it reports that no second feature excludes 0.075°. The rings,
which it does not count, are a check of your own, and they favour the frame value: the ring near 1.00 Å⁻¹ loses its
intensity at |χ| ≈ 84–86°, where the
sample horizon lies for αi ≈ 0.50° (for 0.075° it would lie near 89°), and the orientation fit of the rings
is closer to the data at 0.501° than at 0.075°. If the experiment log gives 0.5°, choose **Review αi ▸ Use frame αi**:
it enters 0.501° in the αi field, and the αi line above **Run** then gives its source as *Frame estimate, entered*.
**Review αi** reads *Entered αi 0.501° · from the frame estimate (Use frame αi)* and *It replaces αi 0.075°
(Entered)*; the report's
*Decisions*, the Results summary and the Methods text name the frame estimate, its ± and the 0.075° it replaced. If
the log is not certain either, look for the angle in the instrument's own log: one feature does not settle αi.
With **Keep entered αi** selected, the run uses 0.075° without asking, and the bar above the image says
that the entered αi was kept and what the frame suggests. Ticked after the run (or with **Review αi ▸ Keep nominal αi**), the
point on the frame's αi leaves **To check**, the **Results** step no longer asks to review αi, and the line under
**Run** says that the results stand; the next run records the choice in the report. The typed value
stays in the set-up for the next frames. A value typed after a run that measured αi on the frame replaces that
measurement and ticks **Keep entered αi**, as a message says; untick it to let the next run compare the value
with the frame again.

**4. Read the results.** The Results tab begins with a line such as
*GIWAXS — 12 peaks (6 with a warning) · 3 rings analysed*. Each peak with a warning counts once; the **To check**
list below it counts points to look at, not peaks.
Below it, one row per answer: **Peaks**, **Phases**, each analysed ring (its f and its pole fit: the width of the
orientation distribution (*orientation FWHM*) and the share of the ring's poles in the oriented part with the direction of these planes: *parallel to the substrate*,
*perpendicular* or *tilted … ° from the substrate*; a ring whose f agrees with a
random ring,
whose I(χ) is flat within its errors and whose pole fit finds no oriented part reads *no preferred orientation*; one
whose f is close to a random ring's but whose fit finds a narrow oriented part is said to hold *a minor part with
these planes parallel to the substrate* (from 20 % of the ring: *an oriented part*), with its share; one that two
directions and a random part describe gives their shares, *two directions: … with these planes parallel to the
substrate, … perpendicular, … random*) and the incidence angle. A phase that
indexes a single peak is named in the **Phases** row (*PbI2 on one peak only*, ≈): no second reflection confirms it,
and **Phases ▸ Rank Phases** says how likely a chance match is. A ✓ marks a determined value, a ≈ a range or an answer with a part missing, a ! a value to check,
a — a value not available; hover over a row for the details. **To check (n)** lists each point to look at, with what to do next under it (*Next: …*).
In the peak table, hover over a d value for its 2θ with Cu Kα (λ = 1.5406 Å), to compare with a laboratory
diffractogram. The **trust** column follows FWHM. A ✓ means there are no peak warnings. Hover over ⚠ for the reasons, or select the peak and
open **Fit details**. A clear peak can still have a poor Gaussian fit. Check its shape before
using the width or the size derived from it.

- **Peaks**: q and FWHM in Å⁻¹, d in Å, L (Scherrer size, a lower bound) in nm, and whether the peak
  is out-of-plane (OOP) or in-plane (IP) by the intensity per pixel of the two sectors; a peak whose ring the pole
  fit describes by two directions reads *two directions*, with their shares in its tooltip. Here you find peaks near
  q = 0.90, 1.00, 1.41, 1.99 and
  2.22 Å⁻¹. The data's README names 0.899 Å⁻¹ as PbI₂ (001) and 0.999 Å⁻¹ as MAPbI₃ (110).
  To compare candidate reflections, give the phases in **Phases** (section 5.9).
- Under **Details** (closed until you open it), the orientation summary marks the analysed ring with the largest fitted peak area. For each analysed ring,
  compare the measured Hermans f with f_iso, the value of an isotropic ring over the same angles. Each
  ring also gives the statistical error, the systematic range, the pole fit and the position of the
  intensity maximum. A pole fit that fails its quality criteria shows its numbers as *Diagnostic only, not a
  result*, and the ring's row reads *width not determined*: f stands, because it comes from the measured bins. When
  too little of the χ range was measured for one value, the row gives the range f lies in, with the share measured
  (*f between 0.05 and 0.33 (77 % of the χ range measured)*), as **Pole Figure** does. A
  measured f outside −0.5 to 1 (the background subtracted exceeds the ring at some χ) is marked as no orientation. Rings that no given phase
  explains are summarised in one line, grouped by answer; a ring whose pole fit resolves an oriented part gives it
  beside its range of f. For this frame it reads *Rings without a phase — 0.9972 Å⁻¹ ·
  f between 0.07 and 0.15 (systematic range) / 1.9902 Å⁻¹ · f between 0.03 and 0.08 (systematic range) / 2.2255 Å⁻¹ ·
  f between 0.02 and 0.07 (systematic range)*: the unmeasured part of the χ range leaves f this open. Compare each
  with f_iso, in the ring's tooltip (0.056 for the first ring, 0.032 for the other two), not with 0: f − f_iso is
  0.08, 0.04 and 0.03, below the margin of 0.1 that the run needs before it names an orientation, so each ring reads
  *no clear preferred orientation* (*Physics and Methods* 7.7).
- The line on αi gives the reason for the angle used, here *Only one feature of the frame contradicts the
  nominal αi, so it was kept.*
- **Checks** (in **Details**) lists shadows and angular gaps, including the missing wedge next to qz.
- **Geometry** (in **Details**): where the geometry came from (here the `.poni`), the distance, beam centre,
  wavelength and αi used.

Select a peak and open **Fit details** to see the points it was fitted to, the Gaussian, its
background and the errors. The warnings row lists the flags of the peak: a poor Gaussian fit (also
for a peak used in the ring analysis), overlap, the data edge or the bin width. **Save Report…** saves
a web page, Markdown or, after a completed analysis, a JSON record that can be replayed (one file, in the format
chosen). Switch the
image to **q map** or **Cake** to see the rings in q; **Sources** shows which pixels each curve uses.

![GIWAXS results](manual_images/en/07_giwaxs_results.png)
*The Results tab answers first: the peaks, the phases, each analysed ring and the angle used, each with its mark, then the points to check.*

**5. Send to Fitting.** Press **Send to Fitting** in the command bar (*To Fitting* when the window is narrow). For a
GIWAXS frame it first asks whether to find diffraction peaks or to send I(q) to a particle model: choose
**Send I(q)**. GIMaP writes `gimap_analysis/S121_MAI_A2_00841_fit_input.dat` next to the frame (columns q, I, σ,
pixels; q in Å⁻¹; the `#` header lines say where the points come from), with its record
`S121_MAI_A2_00841_fit_input.json` beside it, and opens **Fitting ▸ Single analysis** with it. The step **Curve**
says `2054 points in range` (the file's name is in the command bar).

For GIWAXS, the curve sent is I(q). Fitting's models are particle form factors (chapter 6), and a note
at the top of the Fitting page says so. For crystalline peaks, the peak table above is usually the
result you want; for peak fits of many frames, use **Batch Export ▸ Peaks of the ring regions**
(section 5.7). The `_fit_input.dat` file is also the curve with its record, ready for other programs.

### 1.3 GISAXS: silver nanoparticles

The source of these data describes the sample as Ag spheres with a radial paracrystal of peak
distance 53.6 nm (BornAgain's example *experiment_at_galaxi*).

**1. Open the frame.** First clear what section 1.2 left in Analyze. Press **Clear** in the step Data
(this also forgets the answers given there, the αi typed for the previous sample and the intensity corrections).
Open the GISAXS example
(**Help ▸ Example Data ▸ GISAXS — Ag Nanoparticles (GALAXI)…**, section 1.1), or choose
`galaxi_data.tif` with **File ▸ Open Data…** (`Ctrl+O`). Analyze shows `981×1043 px` (width × height).
**Mask & corrections** leaves out `1.4 %` of the pixels: the gaps between the Pilatus modules and bad
pixels.

**2. Check the geometry and the cut.** Open **Geometry**. With the example files in one folder,
Analyze uses `galaxi_bornagain.poni` when it opens the frame. Check 1730.0 mm and λ = 1.34 Å.
If you copied the frame alone, choose its calibration with **Load .poni…**. Enter the documented
`0.463` in **αi** in the command bar and press Enter. **Cuts** shows *Yoneda cut*: check the
horizontal band on the image. With αi entered, the exit angle of this band is 0.176°; before αi is
entered the window shows 0.639°, the band's angle above the direct beam.

**3. Run the automatic analysis.** Press **Run Automatic Analysis**. The specular spot gives
αi = 0.4615 ± 0.0042°, which agrees with the entered 0.463°, so the run keeps 0.463°. The model fit takes a
few minutes; the progress panel in Results says what it is doing and shows the leading model so far, with **Stop**.
When the run sets the beam centre to the symmetry axis of the cut, the Geometry step gives both positions
(here *Centre x 597.1 → 597.3 px (this session)*). To fit the horizontal cut yourself, go straight to **Send to Fitting**
(step 5).

**4. Read the results.** The Results tab begins with the numbers of the cuts without a model (section 5.4), then
the answer of the model fit: one row each for the length scale, the model, R and D of each population, the fit
quality and αi, with a ✓ (determined), ! (to check) or — (not available), and
**To check (n)** under it. The cut, the halves and the length scale in full are under **Details**.

| Part | What you see here | What to check |
|---|---|---|
| **Horizontal cut** (in **Details**) | At the Yoneda band, rows 605–609 | The orange band on the image lies on the Yoneda band |
| Beam centre | x moved to the symmetry axis, x = 597.26 px | The documented direct beam is x = 597.1 px |
| Halves | *Halves: Mean of both halves*, the reason in its tooltip | Both halves agree; otherwise the usable one is taken |
| **Length scale 2π/q\*** | *No side maximum or change of slope away from qy = 0* (—) at the top; under **Details**, *No side maximum or change of slope away from qy = 0 in the measured range: the model fit gives the distance between particles.* | The cut falls from qy = 0 without a side peak, and its slope only steepens. The documented 53.6 nm does not show in this cut by itself: BornAgain's model of the frame gives a cut of the same shape with and without interference. The distance comes from a model fit |
| **Fit of I(qy)** | A table of solutions, most probable first: model, p (the solution's probability; *BIC weight* when the sampling of the posterior did not converge, as on this frame), R and D (nm) of each population in order of radius (a dash for D: no paracrystal) and χ²ᵣ. A ⚠ marks a value at a bound; the warning under the table names these values, and the tooltip names the bound | Which models compete, which values differ between solutions, and which values are at a bound |

The fit is **Predict parameters** (section 6.4). GIMaP's network proposes one or two populations of
spheres and upright cylinders, with or without a paracrystal. Each solution is refined by least squares
and weighted by its probability; the most probable one comes first. The probabilities compare only the
compositions that were tried. In the run shown, the sampling of the posterior did not converge, so the solutions
are weighted by BIC, which counts a model error of 5 % of the intensity on every point; the χ²ᵣ column does not, so
a solution with a higher χ²ᵣ can come first (the line under the table says so). The leading model is spheres with
a paracrystal plus a second population of spheres, *sphere (S, with a distance D between neighbours) + sphere*,
marked tentative: R of the first population is 2.94 nm, R of the second reads *not determined* (this fit 5.2 nm)
and asks you to choose the particle shape if you know it, and D reads *not determined* (this fit 55.7 nm). Upright cylinders plus spheres with a paracrystal follow, with BIC
weights near 0.01. One cut of particles with a broad size distribution fits several such descriptions. Two points
are left to check, each with its next step under it: values that ended at a bound of their range, and R (2), which
this cut alone does not determine; give the particle shape. Which solutions the fit finds, which comes first and whether it weighs them by
evidence or by BIC can differ between computers (chapter 13; Physics and Methods 8.5).

![GISAXS results](manual_images/en/08_gisaxs_results.png)
*The GALAXI result. At the top the numbers without a model: no fringes along the vertical cut, no in-plane length 2π/q\* (no side maximum or change of slope), and the Yoneda band read as αc and the electron density (αi agrees with the frame). Below, the automatic analysis: the length scale, the model, R and D of each population, the fit quality and αi, each with its mark, then the points to check, each with its next step. The table of solutions follows.*

**Give the particle shape.** You know that these particles are spheres. Under **Particle shape (GISAXS)** on the
left, choose **Spheres** and press **Run Again with These Answers**. This run fits one population of spheres,
with and without a paracrystal, and takes about a minute. The model row reads *sphere* ✓, and R reads *5.6 nm ·
within about 23 % (9 in 10 fits of simulated cuts like this)*, marked **!** because the sampling of this fit did not
converge (the documented value is 5.75 nm). One point is left to check: σR/R ended at its upper bound, 0.50: the cut asks for a wider spread of sizes than the Gaussian gives; BornAgain's model of this frame describes the cut far
better with log-normal sizes (σ of ln R = 0.4) than with one size (*Physics and Methods* 9.10). Its next step is **Refine with Log-normal Sizes** under the fit, which refines it in Fitting with log-normal sizes (step 5).

![GISAXS results with the particle shape given](manual_images/en/08c_gisaxs_shape.png)
*The same frame with Particle shape: Spheres. One model, its radius with its error, and one point to check with its next step.*

**5. Send to Fitting.** Press **Send to Fitting**. GIMaP writes
`gimap_analysis/galaxi_data_fit_input.dat` with signed qy in Å⁻¹. Fitting uses the choice from
the Cuts step (here the mean of the two halves). The curve opens in **Fitting ▸ Single analysis**: **Curve** ✓ `598 points in range`, **Model**
*Starting model · Sphere*, **Fit** *Ready to fit*. Fitting shows q in nm⁻¹. The cut brings its angles: under the method,
*Cut from Analyze: αi 0.463°, αf 0.1755°, λ 0.134 nm · spheres: two paths, reflection fitted*.

For this unfitted cut the Fit step recommends **Predict parameters**. Check that **Model** contains a
sphere and that **Particles** shows **The particles in Model**, then press **Predict parameters**. With
both halves selected, Predict uses their mean; to fit one side only, select it in **Curve** first. The
status line gives the number of points fitted; check the intervals and warnings. Press
**Refine These Values** and check the residuals. Predict fits only the q window of its network, so its
point count can differ from Refine's. A spacing D at its bound, or marked unconstrained, is not a
measured particle distance.

In **Results**, rest the pointer on a parameter name to see what it means. When
**Review fit warnings…** appears, open it. **Save Curve and Parameters…** writes the curve to a CSV
file, the fit parameters, in full precision, to a JSON file beside it, and a methods text (`…_fit_methods.txt`); `#` lines at the top of the CSV name the
curve, the model's state with its χ²ᵣ, the JSON file and the GIMaP version. **Save Plot…** saves PDF, SVG
or PNG.

Sizes depend on the model and its size distribution. BornAgain's model uses a log-normal distribution
of radii; Fitting's default and the automatic analysis use a Gaussian by number. To compare radii with
BornAgain's, choose *Log-normal, by number (median)* under **Sizes** (after Predict parameters it is *Gaussian, by number
(as Predict computes it)*, the same distribution); the Fit step then reads *Changed after the fit: Fit again*: press **Refine**.

![Fitting with the curve sent from Analyze](manual_images/en/11_fitting_single.png)
*After Predict parameters, Results shows the least-squares values and posterior medians. The model and residuals appear on the right.*

### 1.4 Where to go next

| You want to … | See |
|---|---|
| Set up the geometry of your own detector | Chapter 4 |
| Draw masks, choose cut regions, follow a series, export many frames | Chapter 5 |
| Fit a model properly, or a whole in-situ series | Chapter 6 |
| Compare runs or samples | Chapter 7 |
| Follow the islands of an in-situ sputter series | Chapter 8 |
| Let an AI do the analysis while you watch | Chapter 10 |
| Know what each exported file contains | Chapter 12 |

| About your sample, you want to know … | See |
|---|---|
| which crystalline phases a GIWAXS frame shows | section 5.9 |
| whether the crystallites are oriented, and along which axis | sections 5.5 and 5.9 |
| the crystallite size and the crystallinity from a peak | section 5.4 (peaks in a window) |
| a lattice spacing, its change during a run, or the strain | sections 5.6 and 5.9 |
| the size, spacing and shape of particles in GISAXS | sections 5.4 and 6.2 |
| how a film changes while it anneals, dries or degrades | sections 5.6, 5.7, 6.5 and 7.2 |
| what lies at the surface and what deeper (frames at several αi) | section 5.6 (penetration depth) |
| intensities that compare between samples | section 5.2 (normalisation and absolute scale) |
| how to show several samples in one figure, on one colour scale | section 5.6 |
| how to write the Methods paragraph of a paper | section 5.8 |

## 2. Installation and updating

### 2.1 Windows: the portable version

No Python is needed; the package brings its own.

1. Open the [GitHub Releases](https://github.com/zyffcc/gisaxs_gui/releases) page and choose the
   latest release. The package comes in one of two forms: one file,
   `GIMaP-<version>-windows-x64-portable.zip`, or, when that file is larger than GitHub allows
   (1900 MiB), its parts `GIMaP-<version>-windows-x64-portable.zip.part01`, `.part02` … with the
   installer `00_Download_and_Install_GIMaP-<version>.bat`.
2. Choose a folder with a short path that uses English letters only and that you may write to (for
   example `C:\GIMaP`).
   - **One ZIP:** download it, extract the whole ZIP into that folder, and double-click
     `Start_GIMaP.bat` in the folder `GIMaP-<version>-windows-x64-portable`.
   - **Parts:** download only `00_Download_and_Install_GIMaP-<version>.bat` into that folder (an empty
     one) and double-click it. It downloads the parts, verifies each one (SHA-256), joins and extracts
     them into the folder `GIMaP-<version>-windows-x64-portable` beside the installer, and starts
     GIMaP once. (`Install_GIMaP_parts.bat` joins and extracts parts you downloaded yourself, without
     checking them.)
3. To check a download yourself, compare its SHA-256 with the line for it in `SHA256SUMS.txt` on the
   release page. PowerShell prints it with `Get-FileHash -Algorithm SHA256` followed by the file name.

**What is in the folder.** `runtime\` (the bundled Python with all the packages GIMaP needs), the
program, `Start_GIMaP.bat`, the example data of section 1.1 (`tests\data\external\`), and `licenses\`:
the licence texts of everything in `runtime\`, with GIMaP's own `LICENSE` and `THIRD_PARTY_NOTICES.md`
(also **Help ▸ Third-party Notices**). `Update_GIMaP.bat` is also there; it updates only git clones
(section 2.4).

**Starting GIMaP later.** Double-click `Start_GIMaP.bat` in the folder
`GIMaP-<version>-windows-x64-portable`; a desktop shortcut to that file is convenient. The first
start prepares the bundled Python environment for the folder, which takes a few minutes.

**Path and memory.** The folder path must use English letters only, for example `D:\GIMaP`. Qt cannot
load its plugins from a path with other characters, such as a folder with a Chinese name (a localised
"Downloads"); `Start_GIMaP.bat` then says so and stops. Move the whole folder to a path with English
letters only and start it again. If the preparation at the first start (`tools\portable_unpack.py`)
fails, GIMaP does not start and the window gives the reason. If the reason is memory ("Not enough
memory resources are available to process this command"): restart the computer, close other programs,
check that virtual memory is on (System ▸ About ▸ Advanced system settings ▸ Performance Settings ▸
Advanced ▸ Virtual memory: automatic), keep a few GB free on that drive, and double-click
`Start_GIMaP.bat` again. If it still fails, extract the release ZIP again into an empty folder.

The installer and the launcher are batch files and are not signed. Windows may ask for confirmation
before it runs one, and an institution's antivirus may block it. Run only files from the GitHub
Releases page of GIMaP, or run GIMaP from source (section 2.2).

### 2.2 Running from source

**The simple way on Windows (no Python needed).** Double-click `Start_GIMaP.bat` in the folder that
holds `main.py`: a clone of the repository, or a ZIP of it (**Code ▸ Download ZIP** on GitHub). Windows
may extract the ZIP into a folder `gisaxs_gui-main` inside another `gisaxs_gui-main`; use the inner
one, which holds `main.py`. As for the portable version, the folder path must be short, writable and
use English letters only (section 2.1).

The first start sets up a private environment in the folder `.gimap`. It downloads uv (a small Python
installer, pinned version, checked against its SHA-256), Python 3.10 and the packages of
`requirements-full.txt` (the core and every optional part, about 2 GB). This takes 3-20 minutes,
depending on the connection; then GIMaP opens. Later starts are immediate. If the package installation
fails (for example for lack of free memory), it tries again one package at a time, which needs much
less memory and takes longer. When an update changes `requirements.txt`, the next start adds the
missing packages first. Nothing outside the folder is changed; deleting `.gimap` removes the
environment.

**Moving the folder.** The environment in `.gimap` belongs to the place where it was set up. After
you move or rename the folder, delete its `.gimap` folder and double-click `Start_GIMaP.bat`: the
environment is set up again for the new place. To build it again in place (for example when it was
damaged), run `powershell -NoProfile -ExecutionPolicy Bypass -File tools\setup_source_env.ps1 -Reinstall`.

**By hand.** GIMaP requires Python >=3.10 and is tested on 3.10 and 3.11. In the source folder, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

If PowerShell refuses to activate the environment, run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first. With Conda:

```powershell
conda create -n GUI python=3.11 -y
conda activate GUI
python -m pip install -r requirements.txt
python main.py
```


`requirements.txt` is the core: Analyze, Geometry Calibration, Fitting with Predict parameters, Series, Batch Export, the
automatic analysis, XRR, Sputter and SEM. The optional parts have their own files: `requirements-tensorflow.txt`
(TensorFlow, for research training only: no page of GIMaP needs it), `requirements-bornagain.txt` (BornAgain simulations) and
`requirements-ai.txt` (Process with AI); `requirements-full.txt` installs everything. A function whose package is
missing says which file to install.

Start GIMaP from such an environment with `python main.py`. `Start_GIMaP.bat` always uses its own
`.gimap` environment and sets one up beside yours.

**As a package, with a `gimap` command.** In the folder of the checkout, `python -m pip install -e .`
installs GIMaP with the packages of `requirements.txt` and adds the command `gimap`. `gimap` starts GIMaP;
`gimap frame_0001.cbf scan_folder sample.gimap` also opens what it names (frames and folders in Analyze, a
project as a project); `gimap --version` prints the version and `gimap --help` the options. `python main.py`
takes the same arguments. A wheel installation (`python -m pip install .` from a tagged checkout)
includes the English and Chinese manuals with their images, the detector catalogue and the Predict
weights, plus the Sputter analysis package. For the public frames under **Help ▸ Example Data**, install
with `python -m pip install -e .` and keep the checkout, where the examples stay in `tests/data/external/`.

The trained network of **Predict parameters** and 1D Predict is in the Git repository (about 13 MB,
section 6.4), so a checkout runs everything. On macOS, BornAgain is installed separately: `README.md`
says how.

### 2.3 Optional parts

GIMaP runs without these. Each is needed only for the function named.

| Part | Needed for | How |
|---|---|---|
| An AI account or a local model | **Ask AI…**, **Tools ▸ Process with AI…** | The Python packages come with `requirements-ai.txt` (in `requirements-full.txt` and `Start_GIMaP.bat`); set up the AI in **Tools ▸ Settings… ▸ Assistant** (chapter 10) |
| StarDist | Separating touching particles in **Tools ▸ SEM Particle Analysis…** | A separate Python environment with `requirements-sem-stardist.txt`, and a local model folder (chapter 9) |
| The analysis package | **Analyze** and **Static Frames** of the Sputter workspace | Comes with GIMaP (`utils/sputter_client`); it needs no further Python package. **Choose Folder…** or `GIMAP_SPUTTER_CLIENT` use another one (section 8.1) |

### 2.4 Updating

**Windows portable version.** Get the new version as in section 2.1 (installer or ZIP). It goes into a
folder of its own. Start the new `Start_GIMaP.bat`, and delete the old folder when you no longer need
it. `Update_GIMaP.bat` does not update a portable folder: the folder has no `.git`, so the script says
so and changes nothing.

**macOS portable version.** Extract the new package into a new folder and open its `Start_GIMaP.command`.
Its first launch prepares the runtime for that package. Settings remain in the user data folder.

**From inside GIMaP (a source folder).** In a source folder, a Git clone or a folder from **Code ▸ Download
ZIP**, **Help ▸ Check for Updates…** asks GitHub for the newest version of the branch, lists what is new and
offers **Update and Restart**. It updates the folder and starts GIMaP again; closing asks first, as on any
close, while a job runs or a project has unsaved changes.

- A Git clone moves forward to its branch on GitHub (`git merge --ff-only`; Git must be installed). It
  stops before it changes anything when you edited a file the new version also changes, when the branch has
  commits of its own or the history on GitHub was rewritten, or when the branch follows no branch on
  GitHub. Then use `Update_GIMaP.bat` (below) or the steps in `README.md`.
- A folder from Download ZIP gets only the files that differ from GitHub. Files are compared by their Git
  hash, and each download is checked against it; the launchers keep their CRLF line endings. The files it
  replaces are kept in `updates/` of the user data folder. When a file cannot be replaced, the folder is put
  back as it was. Files GitHub does not have (your data, results, `.gimap`) are never touched; a file deleted
  on GitHub stays in the folder. The commit the folder now holds is written to `.gimap_source.json`.
- When the list of Python packages changed (`requirements.txt`), the dialog shows the `pip install` command
  and waits. In an environment of your own run it first; `Start_GIMaP.bat` adds the packages at its next
  start. Then press **Restart**.

In the portable version and in a copy installed with pip, the entry opens the releases page instead.

**Source checkout (a git clone).** Double-click `Update_GIMaP.bat` in the folder (it needs Git 2.16 or
newer), or run:

```powershell
powershell -ExecutionPolicy Bypass -File tools\update_source.ps1
```

The script updates the branch from GitHub and reports what it found and what it did:

- Your uncommitted edits are put aside and then applied again on top of the new version. An edit that
  does not fit the new version stays aside, and the script says so.
- Your data and results are left alone. The script stops before it would overwrite a file of yours.
- If the branch has to move to a rewritten history, your own commits that are not on GitHub are kept on
  a backup branch. `README.md` explains how to get them back.

Add `-DryRun` to see what the script would do without changing anything.

When the script says that a list of Python packages changed (`requirements.txt`) and you start GIMaP
with `Start_GIMaP.bat`, there is nothing to do: its next start adds the new packages. In an environment
you set up yourself (conda, venv), run the command the script prints for each changed list, such as
`python -m pip install -r requirements.txt`.

A folder from **Code ▸ Download ZIP** has no `.git` and is not a checkout: the script says so and
changes nothing. Update it from inside GIMaP (above), download the ZIP again, or clone the repository with Git
(`git clone https://github.com/zyffcc/gisaxs_gui.git`); the script updates a clone from then on.
Extract a new ZIP into a new folder; its first `Start_GIMaP.bat` sets up the environment again (moving
`.gimap` over does not work, section 2.2). Your settings stay in the user data folder.

A checkout last updated before 2026-10-13 does not have the script yet. The history of `main` was
rewritten on that day, so do not run `git pull`, merge or push from such a checkout. Move it first with
the steps in `README.md`, section *Updating a source checkout*; from then on use the script.

**What an update keeps.** Settings, instrument profiles, recent files and the fitting model are kept
in the user data folder, outside the program (section 3.11), so an update keeps them. Version 0.0.2
kept its settings in its own program folder. A new portable folder does not take them over; it starts
with the defaults. A source checkout updated in place imports them once, at the first start, while the
user data folder holds no settings yet.

### 2.5 System and screen

GIMaP is released for Windows x64 and for macOS 15 or later, with separate Apple Silicon and Intel
packages. The release page lists the systems verified for each package. A 1280 × 720 screen is enough (the
smallest window is 1024 × 640); a 1080p or larger screen is more comfortable for the detector image
beside the curves. GIMaP follows the display scaling of the operating system (for example 125 % or
150 %). Numbers are typed and shown with a decimal point and without thousands separators (`0.5`,
`1234.5`) under every system region, as in the exported files: also where the system writes `0,5`. A field that
shows a word such as *Required*, *Optional* or *auto* is empty: click it and type the number, which replaces the word.

### 2.6 macOS portable package

Choose the package for **Apple Silicon (arm64)** or **Intel (x86_64)**; no Python installation is
needed. Extract the ZIP, then double-click `Start_GIMaP.command`. The first launch verifies and unpacks
its Python runtime into `~/Library/Application Support/GIMaP/runtimes/`, which takes a few minutes; the Terminal
window shows the preparation and any launch errors. Later launches reuse that runtime. Keep the launcher, `app/` and
`runtime.tar.gz` together. The package is not signed, so macOS refuses the first double-click. For a
download you trust, close that message, open System Settings ▸ Privacy & Security, press **Open Anyway** beside
`Start_GIMaP.command` near the bottom, and confirm with your password; later starts open directly. Do not turn
off system protection.

For source installations on a Mac with Python 3.10 or 3.11, run `python -m pip install -r requirements-release.txt` to select the official SciPy wheel for that interpreter and architecture.

## 3. The window

### 3.1 The parts of the window

![The Analyze workspace](manual_images/en/02_analyze_overview.png)
*Analyze: the sidebar, the command bar, the steps on the left with the frame list of the Data step (Choose
Frames… below it), the image in the middle, the curves on the right.*

- **The sidebar** (left) holds the pages. *Workspaces*: **Start**, **Analyze**, **Fitting**,
  **Compare**, **Sputter**. *Labs*: **2D Prediction**, the experimental analysis of
  spray runs. **« Collapse** at its foot (or `Ctrl+B`) reduces it to icons. `Ctrl+1` … `Ctrl+6` switch pages
  in this order: Start, Analyze, Fitting, Compare, Sputter, 2D Prediction (so Sputter
  is `Ctrl+5`).
- **The menu bar**: **File, Edit, View, Analyze, Fitting, Tools, Help** (section 3.6). The tool windows
  open from **Tools**; **Analyze** and **Fitting** hold the commands of those two pages.
- **The page.** Analyze and Fitting share one layout: a command bar at the top, the steps of the work
  on the left, the plots on the right.
- **Messages** appear as short notes at the bottom right. A note about written files names them (the
  first four, then how many more) and has an **Open Folder** button. Each page also has a status line at
  its foot.

The window title names the frame shown, and the project when one is open. A `*` after the title marks
unsaved changes (section 3.8).

**Starting.** While GIMaP starts, a small window shows its version and what it is loading; the main window
follows a few seconds later. Compare and Sputter are built when you first open them. Starting GIMaP a
second time while it runs asks first. **Switch to It** brings the running window to the front and opens
there what the second start was given. **Start Anyway (Read-only Settings)** opens a second window that
saves neither settings nor session, so the two windows never overwrite each other's files.

**Small screens.** When the window is smaller than a page needs (below about 1200 × 690 for Analyze), the page
keeps its size and scroll bars appear, so plots and tables are not cut off.

**Dropping files.** Detector frames, folders and `.gimap` projects can be dropped anywhere on the
window. A `.poni` dropped together with frames is their calibration (section 4.2). A curve file (`.dat`, `.txt`)
dropped while Fitting is shown opens there.
A single PNG, JPEG or BMP dropped on the Start page opens in **SEM Particle Analysis** (section 9.3), and
the status line says so; a TIFF opens as a detector frame.

**Closing.** When the work has unsaved changes, closing asks first: **Save** (the project, or a new one),
**Don't Save** or **Cancel**. Closing GIMaP while something still runs — Batch Export, a Series map, the automatic
analysis, an AI analysis, a fit, an In-situ series, a 2D prediction, an SEM Particle Analysis, a
Sputter analysis — asks first and lists what runs. **Yes** stops them and quits; **Cancel** keeps working. An SEM analysis
that is still finishing may ask you to close the window again once it has stopped.

### 3.2 The Start page

- **Drop box**: drag detector images or a folder onto it, or press **Open Files…**, **Open Folder…**,
  or **Open Project…**. **Convert Files…** opens the Format Converter for individual files or folders
  (section 9.1). **Batch Export Folder…** processes a folder with the last batch settings (section 5.7).
  When opening frames, Analyze shows the file, its detector and frames while the
  image loads.
- **1D curves**: **Import 1D cuts…** on the GISAXS card (also for `.txt` and NXcanSAS `.h5`), **Open
  Files…**, or dropping `.dat` or `.csv` curve tables on Start opens a preview of the columns and q units;
  check them and confirm (section 6.1). Open curves and detector frames separately. One file with one
  independent curve can go straight to an empty Single analysis with **Open in Single analysis**; groups
  of curves open in the batch workspace. Cancelling leaves the current work in place.
- **Recent**: the five files, folders and projects opened last, with their folder (the full list is
  in **File ▸ Open Recent**).
- **What do you want to know?**: *Crystals and orientation* (GIWAXS), *Nanostructure* (GISAXS · SAXS),
  *In-situ or batch series*, *Calibrate the detector*. Each opens the right place, with the mode
  chosen. The series card has two links of its own: **Open Folder…** (a folder of frames: one file per
  frame, or the module files of one scan) and **Open Files…** (chosen frames, or one NeXus/HDF5 file that
  holds the whole series); both end on Analyze's Series tab. The nanostructure card's **SAXS…** opens frames
  measured through the sample in Analyze's SAXS mode (section 5).
- **Or ask the AI**: describe your data and question, then **Ask the AI…** (chapter 10).

### 3.3 Steps and command bars

In Analyze and Fitting each step on the left says where it stands, with one line of what it found:

| Mark | Meaning |
|---|---|
| ✓ | Done, nothing to check |
| ! | Done, but look at it (a question, a warning) |
| × | Failed: the line says why |
| … | Running |
| a number | Not done yet |

A line too long for the step list ends in “…”; rest the pointer on the step to read all of it.

Click a step to see its controls. The controls used most are shown; rare options are folded under a
heading you can open.

The screen shows what you need each time you look: states, results, failures, missing or guessed
values, and where a value comes from. How to use a control, and what a section is for, are in
tooltips. Rest the pointer on the control or on the section title (the pointer shows a question mark
where a title has a tooltip).

When Analyze's command bar is narrow, the long button texts are shortened (*Run Analysis*, *AI…*, *Export*,
*Batch…*, *To Fitting*) and the file details are left out; ‹ › and the frame position stay while more than one
frame is listed. When you narrow the window further, the actions move to a second row, with ‹ › and the frame
position at its start. Hover over a button for details.

**Entering numbers.** Clicking a number field selects the whole value, so typing replaces it; click
again to place the cursor, or double-click to select the whole value again. A decimal point and a decimal
comma both work (`0.463`, `0,463`); thousands separators are not accepted. **Enter** or **Tab** applies
the value and **Esc** discards an edit not yet applied. An incomplete or invalid value is marked, and
running, fitting or exporting waits until you correct it. Scrolling over a panel moves the panel, also
when the pointer passes over a number or a list; to change a focused number or list with the wheel, hold
Alt (Option on macOS). In a narrow window or pane,
controls wrap onto further lines; rest the pointer on a control for its full text.

### 3.4 Plots and images

**Curve plots.**

- The right mouse button opens a menu: **Reset View**, the log axes, **Copy Image**, **Copy Data**,
  and on plots with a **Save** button also **Plot as Figure…** and **Curves as Data…**.
- Dragging with the right button zooms; the mouse wheel zooms too. Over a plot or a map in a panel that
  scrolls (the Results tab, a long step, the Series tab), the wheel scrolls the panel; hold Ctrl (⌘ on macOS),
  or click the plot first, to zoom with the wheel.
- **Zoom** (the magnifier): drag a rectangle. Shift + drag works on every plot and image without the
  button. **Reset** shows everything again.
- **Log I** and **Log q** switch the axes. The eye button shows or hides each kind of mark.
- When a plot is narrow, its title wraps above it and its options move into a **⋯** menu.

**Detector images** (also the q map, the cake and the Series map) have **Zoom**, **Fit view**,
**Marks**, **Log** and **Levels ▾**, which also holds the colour map (the button shows it as a small strip).
Next to each image is a histogram with two handles for the colour limits. Section 5.4 describes the colour
limits and marks. In a narrow panel Zoom, Fit view, Marks and Levels show only their icons, and the **Save ▾**
and **Panels ▾** of the Analyze image move into its **⋯** menu.

Saved figures always use light colours, also in the dark theme. A curve plot saved from the Results of the automatic
GISAXS analysis (**Save Plot…**), from Compare (**Change Plot…**, **Paths Plot…**, **End States Plot…**), from
2D Prediction (the course and the pattern) or from a Fitting series (**Trend Plot…**, **Selected Frame's Plot…**) is a
figure for one journal column, whatever the size of the window: 8.5 cm wide and 6.4 cm high, tick labels and legend
at 7 pt, axis titles and the title at 8 pt, in Arial (another common sans-serif font where Arial is not installed).
Each pixel of a line or marker on screen becomes half a point (a curve 1.6 pixels wide is 0.8 pt). The suffix of the
file name chooses the format: PNG or TIFF at 600 dpi (2008 pixels wide, placed at 8.5 cm by Word, LaTeX and
Illustrator), or SVG or PDF as vectors with the text kept as text. A figure that records what it shows (Compare's end
states, the 2D Prediction pattern) keeps that record in the file: the description of the PNG or TIFF, the `<desc>` of
the SVG, the metadata of the PDF. Saving does not change the plot on screen.

### 3.5 Tables

The result tables — the peaks and solutions of the automatic analysis, the tables of Fitting and of
Compare — can be copied. Select rows and press `Ctrl+C`, or use **Copy Rows** / **Copy Table** on
the right mouse button. The rows are copied with their column names, ready to paste into a
spreadsheet.

### 3.6 Menus

| Menu | Entries |
|---|---|
| File | Open Data… (`Ctrl+O`), Open Folder… (`Ctrl+Shift+O`), Open Recent, Reproduce from Record…, Open Project… (`Ctrl+Shift+P`), Save Project (`Ctrl+S`), Save Project As… (`Ctrl+Shift+S`), Close Project, Fitting Parameters ▸ Load… / Save As…, Exit |
| Edit | Undo (`Ctrl+Z`), Redo (`Ctrl+Y`; `Ctrl+Shift+Z` also works): the set-up in Analyze, the model in Fitting's Single analysis |
| View | *Workspaces* and *Labs*: the pages (`Ctrl+1`…`Ctrl+6`), Collapse Sidebar (`Ctrl+B`), Full Screen (`F11`), Theme ▸ Light / Dark, Font Size ▸ Larger (`Ctrl++`) / Smaller (`Ctrl+-`) / Reset (`Ctrl+0`), Language ▸ English / 中文 |
| Analyze | Run Automatic Analysis, Stop Automatic Analysis, Repeat Analysis (`F5`), Absolute Scale from a Standard…, Combine Detector Positions…, Fit Peaks in a Window…, Export Curves (`Ctrl+E`), Batch Export… (`Ctrl+Shift+E`), Batch Export a Folder…, Send to Fitting, Send Both Cuts to Fitting, Send Series to Fitting…, Send Series to Compare, Set-up Files ▸ Save Settings… / Load Settings… / Save Cuts… / Load Cuts… / Save Masks… / Load Masks…, Figures ▸ Save Image… / Save q-Map Data… / Save View Data… / Save Image and Plots…, Tools ▸ Reproduce from Record…, Clear Frame List |
| Fitting | Open Curve…, Import Curves…, Fit a Folder of Curves…, Fit (`Ctrl+Return`), Stop Fit, Fit Several Curves Together…, Rank Incidence Angles…, Load Model…, Save Model…, Save Curve and Parameters…, Save Plot…, Batch / In-situ Series ▸ Start / Stop, 1D Predict — Fit Many Curves… |
| Tools | Geometry Calibration… (`Ctrl+Shift+G`), Format Converter… (`Ctrl+Shift+C`), Convert Current File…, XRR Series Extractor… (`Ctrl+Shift+R`), SEM Particle Analysis…, 1D Predict — Fit Many Curves…, Process with AI… (`Ctrl+Shift+L`), Settings… (`Ctrl+,`) |
| Help | User Manual (`F1`), Physics and Methods, Keyboard Shortcuts…, Example Data ▸ GISAXS — Ag Nanoparticles (GALAXI)… / SAXS — AgBh Calibrant (pyFAI)… / GIWAXS — MAPbI₃ Film (DESY P08)… / GIWAXS — PbTe, Tilted Detector (Xeuss)…, Report a Problem…, Open Log Folder, Open User Data Folder, GitHub Repository, Check for Updates…, How to Cite GIMaP…, Third-party Notices, About GIMaP |

![The Analyze menu open over the Analyze workspace](manual_images/en/23_analyze_menu.png)
*The Analyze menu with one frame open in Analyze. Entries that cannot run now are greyed out; their tooltip says
why.*

![The Help menu](manual_images/en/24_help_menu.png)
*The Help menu: the two manuals, the keyboard shortcuts, the example data (a submenu), where to report a problem,
the folders GIMaP keeps, and the links to GitHub, the citation, the notices and the version.*

- On Start, **File ▸ Open Data…** also previews `.dat` or `.csv` curves (section 3.2).
- While Fitting's Single analysis is shown, **File ▸ Open Data…** opens a curve and says so
  (*Open Curve…*).
- **Edit ▸ Undo** and **Redo** act on the page shown: Analyze, or Fitting's Single analysis. The
  entry names what it would change (for example *Undo: cut regions*, *Undo: the fit (Refine)*). On the other pages
  they are greyed out.
- Every entry of **Analyze** and **Fitting** first shows its page (in Fitting the Single analysis, or
  the In-situ series for Fit a Folder of Curves… and Batch / In-situ Series ▸ Start / Stop), then does what
  the page's own button does. An entry that cannot run now is greyed out, and its tooltip says why
  (for example *Open a frame first.*).
- The keys shown next to Undo, Redo, Repeat Analysis, Export Curves, Batch Export… and Fit belong to
  the page: they act while that page has the keyboard focus (section 3.7). The menu entries work from
  any page.
- *Fitting Parameters* are Fitting's options and its model (the particles and global parameters of the
  Single analysis) as a file. **Load…** replaces Fitting's model with the
  one in the file, without asking, and keeps it as the stored model; save a project first if you need
  the current model. Analyze keeps its own set-up in settings files
  (**Analyze ▸ Set-up Files ▸ Save Settings… / Load Settings…**, also in the page's **Export** menu and
  used by Batch Export). A project keeps everything of one sample (section 3.8).
- **Tools ▸ 1D Predict — Fit Many Curves…** fits a list of curve files with the experimental neural
  model (chapter 6). The other tool windows are described in chapters 4 and 9.
- **Help ▸ User Manual** opens this manual in your web browser, offline; in the Chinese interface it
  opens the Chinese edition. **Physics and Methods** (how GIMaP computes what it shows) and
  **Third-party Notices** open the same way; a link from one of these documents to another opens the
  other one at that section. **Keyboard Shortcuts…** lists every key of the menus and of the pages in a
  table you can copy (`Ctrl+C`).
- **Help ▸ Example Data** copies one of the public examples that come with GIMaP to a folder you
  choose (by default `Documents\GIMaP examples\<example>`) and opens its frame in Analyze (section 1.1).
- **Help ▸ Report a Problem…** copies the versions of GIMaP, the operating system, Python, Qt, PyQt
  and numpy (no paths, no data) to the clipboard and opens a new issue on GitHub in your browser:
  paste them there. **Check for Updates…** updates a source folder (a Git clone or a folder from
  Download ZIP) from GitHub and starts GIMaP again (section 2.4). In the portable version and in a copy
  installed with pip it opens the releases page on GitHub in your browser (newest first, pre-releases
  included). GIMaP asks GitHub only when you choose this entry.

![The offline help reader](manual_images/en/25_help_reader.png)
*The help reader: expandable chapters and text search stay beside the document while you read.*

### 3.7 Keyboard shortcuts

The keys of the File, View and Tools menus work on every page. The keys below belong to a page or a
window: they act while it has the keyboard focus. After switching pages with `Ctrl+1` … `Ctrl+6` or the
sidebar, click into the page first. The page keys marked *menu* are also shown in the Edit, Analyze and
Fitting menus (section 3.6); those entries work from any page. **Help ▸ Keyboard Shortcuts…** shows
the keys of the menus and this table in the program.

| Where | Keys | What it does |
|---|---|---|
| Analyze | `Page Up` / `Page Down` | Previous / next imported frame (through the frames of a source, then on to the next source) |
| Analyze | `Ctrl+Z`, `Ctrl+Shift+Z` or `Ctrl+Y` | Undo / redo a change of the set-up (*menu*: Edit ▸ Undo / Redo) |
| Analyze | `Ctrl+E` | Export the curves of this frame (*menu*: Analyze ▸ Export Curves) |
| Analyze | `Ctrl+Shift+E` | Batch Export… (*menu*: Analyze ▸ Batch Export…) |
| Analyze | `F5` | Analyse the frame again (*menu*: Analyze ▸ Repeat Analysis) |
| Analyze | `Delete` or `Backspace` | Remove the selected source (all its frames), mask or cut region from its list (the files themselves are not touched) |
| Analyze | `Esc` | Stop picking the beam centre on the image; cancel drawing a mask |
| Analyze, drawing a polygon mask | `Return` (or `Enter`) / `Backspace` | Close the polygon (from three points on) / take back the last point |
| Fitting | `Ctrl+Return` | Fit (*menu*: Fitting ▸ Fit) |
| Fitting | `Ctrl+Z`, `Ctrl+Shift+Z` or `Ctrl+Y` | Undo / redo a change of the model (*menu*: Edit ▸ Undo / Redo) |
| Compare | `Delete` | Remove the selected series from the table |
| Tables | `Ctrl+C` | Copy the selected rows with their column names |
| Geometry Calibration | `Esc` | Close the window (it asks first while a calibration runs) |
| XRR Series Extractor | `Esc` | Stop picking the direct-beam centre on the preview; when not picking, close the window |

### 3.8 Projects

A project (`.gimap`, a JSON file) reopens a sample as it was left:

- the frames and the whole set-up of Analyze (mode, profile, masks and drawn regions, corrections,
  cuts), the frames chosen for import (section 5.1) and whether one cut is held for a series. The profile is
  saved with its geometry, so the project opens the same on a computer without that profile. The results of
  **Run Automatic Analysis** are not saved: run it again after opening, and the same settings give the same numbers;
- the phases of **Phases** (section 5.9) with their orientation, cell and whether each is shown, and the overlay
  settings. A CIF is kept by its path, a common phase by its name, a typed cell by its values. If a CIF has moved,
  the phase is left out; if it has changed (another SHA-256), its cell is read from the file again. The project's
  notes say which;
- the curve, halves, fitting range, left-out points, model and selected method of Fitting, and its results: the
  last fit (values, errors, χ²ᵣ, values at a bound, correlations), every solution of Predict parameters (probability,
  intervals, flags) and where a fit started from. They are shown again as they were. If the curve's file has
  changed since the project was saved (checked by its SHA-256), the curve is read as usual, but its saved fitting
  range and left-out points are not applied; the Curve card names the changed file once, the results are marked
  stale (*Changed after the fit: Fit again*) and the project's notes say so: check the columns, q unit and range,
  then fit again;
- the folder and choices of the In-situ series with its fitted frames (each frame's values, errors, χ²ᵣ and points,
  shown again once the curves are listed; a frame whose file is no longer listed is left out, and the status line
  says how many), and the series of Compare;
- the Sputter form (the input bar with the rate's unit, the geometry, the options of Analyze and of Static
  Frames), scan/mask/output paths and the reference to the result folder shown (the result is not copied). A project
  of an older version keeps its geometry; a result of its Predict method is not opened.


**File ▸ Fitting Parameters ▸ Save As…** saves Fitting's options and model in a file of their own. 2D Prediction
keeps its options by itself, and each analysis writes its own record (section 11.1). An older project without Sputter resets that workspace to its empty form.

**File ▸ Save Project** (`Ctrl+S`) writes it; the first time it asks where (next to the first frame
by default). **Open Project…**, the Start page's **Open Project…**, **Open Recent** (projects first)
or dropping a `.gimap` file on the window opens it. **Close Project** empties every page (Analyze without frames,
Fitting without a curve or a series, Compare and Sputter empty) and shows the Start page; unsaved work is asked about
first.

- Data are referenced by path, not copied. Compare's embedded arrays are kept in a second file,
  `<name>.<generation>.compare.npz`, next to the project. Move or copy the `.gimap` and the file named by its
  `compare.arrays_file` together. Older `<name>.compare.npz` projects still open.
- Saving writes the new arrays and a temporary project file first, then replaces the `.gimap` in one step.
  If saving fails, the previous project and its arrays stay usable. An old array file stays behind if
  another program holds it open; the project names the array file it uses.
- While Compare is importing or restoring series, **Save Project** asks you to wait for the import or
  cancel it, so that no incomplete list is saved. Compare reads restored data in the background, in their
  saved order; read errors appear in Compare's status line and notes.
- When a file has moved, the project still opens; a note says how many files are missing and names the
  first ones, and **Details…** lists them all. The project keeps the paths as they were saved: if the data moved,
  open them from their new place and save the project. Saving now can leave out what is missing (Compare keeps the
  paths of series it could not load); **Save Project As…** keeps the original project.
- Analyze restores the order of the sources, the source shown and its frame number. The source order also
  sets which neighbouring single-frame files go into **Sum**, and their order in a series. If the source
  shown is missing, Analyze shows the first imported frame of another source, and a note says so. If a
  NeXus chunk file is now represented by its master file, the frame number and the import selection are
  mapped into the master.
- A project saved with a method removed in 0.2.0 (*Predict parameters (fit1d)*, *Find the particle shape*) opens
  with the method the page chooses for its curve (section 6.2); the options of those methods are not read.
- Opening a project replaces what the window holds: the frames of Analyze, the curve and the In-situ
  series of Fitting and the series of Compare of the sample before are closed. Save them first if you need them.
- After **Clear** in Analyze, what you open next is no longer that project: **Save Project** asks
  where to save instead of overwriting it.
- Work that differs from what was last saved or opened puts a `*` after the window title. Opening another
  project or closing the window then asks first: **Save**, **Don't Save** or **Cancel**. Changing back what you
  changed removes the `*` again; looking at another frame of the list is no change.
- When a project includes an instrument profile, Analyze uses the geometry saved with it. If a local
  profile has the same name but different settings, the project copy gets a separate name. Profiles
  added this way are available for explicit selection and are excluded from automatic matching.
- A project that cannot be opened is taken off **Open Recent**, and the message says so.
- A project cannot be opened while a job runs (an In-situ series, Batch Export …): stop it first.
- Opening a project replaces the fits of the In-situ series. When frames fitted there are not saved yet, opening a
  project asks first: **Save** (the table of every frame), **Discard** or **Cancel** (nothing changes).

### 3.9 Memory between sessions

- **Recent data**: every file or folder opened (dialog, drag and drop, Start page, Batch Export) is
  listed in **File ▸ Open Recent** and on the Start page, newest first. At most 8 are kept; files
  that no longer exist are left out; a file that could not be opened is taken off the list (a note says
  so). **Clear the List** empties it. Recent projects are kept apart (the last 6), listed first, and stay
  after **Clear the List**.
- **Last set-up**: when GIMaP closes after a frame was analysed, the Analyze set-up (mode, profile,
  masks, corrections, cut regions …) is kept in `last_analyze_setup.json` in the user data folder.
  With the first frame of the next session a note offers **Use It**. It is applied only when you accept,
  since a new beamtime may need other settings. It is not offered when you open a project, whose own
  set-up is used.
- **Autosave and recovery**: changed work is saved every 2 minutes and after each long job (Batch Export, the
  automatic analysis, a fit, an In-situ series …) to `autosave/session.gimap` in the user data folder, never
  while a job runs. When GIMaP was not closed properly (a crash, a power cut, a window ended in the Task
  Manager), the next start asks **GIMaP was not closed properly. Restore the work autosaved at …?**.
  **Restore** opens the work as a copy marked `*`: **File ▸ Save Project** then asks for a name, so the
  project it came from is not overwritten. Esc or closing the question restores the work as well; only **Discard**
  deletes the autosave. A normal close deletes the autosave.
- **Series map**: the autosave and a project keep the Series map (also one built live while watching) up to
  4 million values (x and intensity of every row). A larger map is not kept, and a note says to build it
  again. The project also keeps the reduction recipe of each row when recipes and values together fit in
  32 MB (UTF-8 recipe bytes plus 8 bytes per value). Above that, the map still reopens without the recipes:
  choose **Build Map** before you export it for replay.
- **Sputter**: the values of each scan folder's last Analyze (geometry, metal, mask, the substrate, the rate with
  its unit and whether it is a QCM reading, the mode, the start and duration of the deposition and the film
  thickness), the values used last (another folder does not take over the mask, the sample roll or a rate), the
  geometry presets, the folder of the analysis package and the result shown last (opened again at the next start).
  What an older version remembered for its Predict method is not read.
- The window size and position, the positions of the dividers between panels (splitters), the theme, the
  font size and the language are restored at the next start.

### 3.10 When something goes wrong

An unexpected error does not close GIMaP. A window says what happened: **Show Details** shows the
technical report, **Copy Details** copies it for a bug report, and the work goes on. Every error is
written to `logs/errors.log` in the user data folder. The same folder holds:

- `gimap.log`: what each session did (its version, warnings, failed saves), also when GIMaP runs
  without a console; files of at most 1 MB, and the three before are kept;
- `crash.log`: the Python stack, when a crash of the system libraries ends GIMaP.

When GIMaP ends without closing its window (a crash, or ended from the Task Manager or Activity Monitor), the
calculations it had started in the background (fits, series, Batch Export, the Sputter analysis) end with it and
do not keep the computer busy.

**Open Log Folder** in that window, or **Help ▸ Open Log Folder** at any time, opens the folder; when
nothing has been logged yet, the menu entry says so. To report a problem, **Help ▸ Report a Problem…**
(section 3.6) copies the versions to paste into the report.

Files that cannot be read say why in words: empty (still being written?), not a detector image, a
damaged or incomplete NeXus file, a NeXus/HDF5 file another program is still writing, no permission.
Chapter 14 has more.

### 3.11 Settings and the user data folder

**Tools ▸ Settings…** (`Ctrl+,`) has four pages. Changes apply immediately (the font size a moment after the
last arrow click, or at once with Enter); only the keys of the AI are stored with their own **Save** button.

| Page | What it sets |
|---|---|
| **Appearance** | Light or dark theme, the font size, the interface language (English by default, or 中文). Values, units and file names are never translated. |
| **Analyze** | **Use the beam centre written in the file header** (CBF `Beam_xy`, EDF `Center_1/2`, NeXus `beam_center_x/y`): off by default, so the calibrated profile centre is used; many beamlines never update the header centre. EDF writers differ in where `Center_2` counts from: with this on, check the beam-centre mark on the image. **Send horizontal cut to Fitting**: which half of the GISAXS horizontal cut Send to Fitting passes on (by default both halves on \|qy\| in two colours). |
| **Data** | Where the user data folder is (**Open**), and **Reset All Settings…** (instrument profiles are kept; restart GIMaP afterwards) |
| **Assistant** | The AI: which one, its standing instructions, models, keys and permissions (chapter 10) |

![Settings](manual_images/en/19_settings.png)
*Tools ▸ Settings…: the Appearance page.*

All settings, preferences, instrument profiles, the session and the fitting model are kept in one
user data folder outside the program, together with the error log (section 3.10), the result folders
of the Sputter workspace (chapter 8) and the records of the AI assistant's runs (chapter 10):

- Windows: `%APPDATA%\GIMaP`;
- elsewhere: `~/.config/gimap` (`$XDG_CONFIG_HOME/gimap` when that variable is set);
- or the folder named in the environment variable `GIMAP_HOME`.

**Help ▸ Open User Data Folder** opens it. Updating the program never overwrites it, and deleting the
program folder does not remove it.

- **One GIMaP per folder.** A running GIMaP holds `gimap.lock` there; a second start asks first (section 3.1).
  A lock left by a GIMaP that crashed is taken over without a question.
- **Damaged settings.** If `settings.json` cannot be read, GIMaP starts with the defaults, says so and, at the
  first save, keeps the original as `settings.json.damaged-…` in the same folder. If it cannot make that copy, or
  cannot read or write `settings.json` at all, it leaves the file as it is and a notice says that the settings were
  not saved and why (once for each reason). GIMaP keeps working with the settings of this session.
- **Other damaged files.** If `instrument_profiles.json` or `session.json` is damaged, GIMaP keeps it as
  `<name>.damaged-…` in the same folder, starts without saved profiles or with a new session, and a notice names the
  copy. Without saved profiles, check the geometry before analysis (chapter 4). A damaged `model_parameters.json`
  of Fitting is kept the same way at its first save; until then Fitting starts from its default values. A file
  GIMaP may not open (no permission, held by another program) is not damaged: it stays as it is, GIMaP starts
  without it, and profiles made in that run are not saved.
- **Files of a newer version.** `settings.json` or `instrument_profiles.json` saved by a newer GIMaP are neither read
  nor changed: GIMaP starts with its defaults, says so, and does not save settings or profiles changed in that run;
  the newer version still finds its own files.
- **A folder GIMaP cannot write** (no permission, a full disk): GIMaP starts and says that changes to settings,
  profiles and the session are not saved. The log is then written to the folder `gimap-<user name>` in the system's
  temporary folder; **Help ▸ Open Log Folder** opens it.
- **Settings of older versions.** The first time the default folder is opened, GIMaP imports once the settings
  an older version kept in the program folder (`config/user_parameters.json`, `config/user_settings.json`,
  `config/instrument_profiles.json`): settings only, never a session (the last Fitting curve, the recent and
  last folders stay behind). A folder named by `GIMAP_HOME` imports nothing.

## 4. Geometry and calibration

Without a geometry GIMaP shows the detector in pixels and nothing in q. This chapter explains where
the geometry comes from, the three ways to get one, the Geometry Calibration window, the pixel
coordinates of the beam centre, and how to adjust the centre in Analyze.

### 4.1 Instrument profiles

An *instrument profile* is a saved geometry for one detector: sample–detector distance, pixel size,
wavelength, beam centre and incidence angle αi. Profiles are kept in the user data folder
(`instrument_profiles.json`, section 3.11).

When a frame is opened, Analyze picks the profile that matches it:

- **Frame size.** A profile for another frame size is never used.
- **Detector name**, when the file states one (CBF and NeXus usually do, TIFF does not). A matching
  name counts more than the size.
- When several profiles match equally, the newest is used.

For a manually entered geometry, the same frame size can suffice even with another detector name.
Check the distance and energy each time you change the setup: the Geometry step of Analyze gives the geometry in use
in one line (distance D, pixel size, wavelength λ with its energy, αi, ψ and where the profile comes from).

A profile loaded from a `.poni` is used without asking only for frames in the folder of that file and
in folders where you have confirmed it; the profile keeps these folders. Loading the file with **Load .poni…**
or choosing its profile in **Instrument profile** confirms it for the folder of the frame shown. For frames of
any other folder it is held back: the banner above the image names the calibration and the folder it comes
from, and **Use “…” for This Folder** confirms it in one click, after which the later frames of that folder
use it. A profile you select yourself takes precedence over the automatic match, but a PONI profile you
selected is set aside for frames of a folder where it is not confirmed. After a restart a PONI profile is no
longer selected; it is still matched for the frames of its folders. For a common calibration stored
elsewhere, confirm it once for each data folder.

**A `.poni` beside the frames comes first.** The frame's own folder may hold a pyFAI `.poni` named
like the frame, or a single `.poni`. If the file fits the frame (frame size and pixel size, when it
states them, and a wavelength), its geometry is used ahead of a profile matched by name and size,
since such a profile may come from another experiment with the same detector. **Geometry** then says
*galaxi_bornagain.poni beside the frame*. A beam centre or geometry you save while that file is in use
names it, and from then on your saved profile is used. A `.poni` put into the folder later is used from the next
frame read (in a folder of thousands of frames, within a few seconds). A profile you pick yourself in **Instrument
profile** comes before the file; **Geometry** then says *beamline.poni beside the frame not used (a profile is picked
in Instrument profile)*, so that a calibration lying beside the data is not overlooked.

**A profile picked for another detector is not used.** A profile chosen in **Instrument profile** (or
kept from a project) is set aside for frames of another frame size. Those frames take the `.poni`
beside them or the profile that matches them, and the banner says which profile was not used and why.
**Use “…” Anyway** in the banner uses it for frames of that size all the same.

The step **Geometry** shows the geometry in use (`811.8 mm · λ 0.6888 Å · αi 0°`); a distance fitted by a
GIMaP calibration carries its 1σ while the frame's geometry is still the calibrated one. Its field
**Instrument profile** is set to **Automatic (match detector)**; for a frame it then names what it picked
(*Automatic: the .poni beside the frame*, or *Automatic:* and the matched profile; a profile saved from a .poni in the
frame's folder is named as that file). Choose a profile there to use it instead.

**αi** in the command bar shows the angle used for the current frame. An incidence angle with a unit
in a mini-CBF or NeXus sample header, or the `Sample Alpha Stage` of a 7.3.3 side file (section 5.1), comes before
the profile value, frame by frame; for a sum, the headers of all summed frames must agree. When the header has such an angle, right-click the field ▸
**Use frame-header αi** to go back to it.

Type αi from 0 to 10° (section 3.3 for entering numbers). While you type, the line below the command bar
says that the new αi has not been applied; press Enter and wait for the curves to update before exporting
or sending them to Fitting. Starting automatic analysis also accepts a valid angle still being edited.
An entered angle appears in orange and stays in use for the next files. When the next file lies in
another folder, the angle is kept, but **From another folder · Keep** stands beside the field and the
Geometry step says so until you press Enter in the field or click **Keep** (or enter this folder's angle);
an export meanwhile records the folder the angle was entered for. **Clear** in the step Data forgets the typed
angle and **Keep entered αi**, since the next data set is often another sample: its frames take αi from their
header or the instrument profile, or show the preview at 0° until you enter it. When the header of a frame in
the new folder gives another αi, a note says so once for that folder. If the grazing angle is unknown, the curves
are a **preview at 0°**: **αi missing · 0° used** stands beside the field and in the Geometry step until you
enter the logged angle and press Enter. An export records `incidence_preview`, each curve file's header
says *PREVIEW: incidence unknown, 0 deg assumed*, and a warning stays on screen until you close it. Read
q_z only after that. Typing 0 or deleting the value means no angle is given: the field returns to the frame's or
the profile's αi, as **Back to Profile αi** does. A zero read from the image header is shown as such, and the Methods
text then says that q_z is not to be used. A project or settings file can supply its own angle. For other remembered profiles, a note on the first frame of the
next session tells you when an entered angle has been restored. Right-click the field ▸
**Back to Profile αi** to drop it. The remembered value belongs to
the instrument profile it was set with. If the first frame of the next session has another profile,
or its detector has none yet, the value is not used. The field then shows the profile's αi, and a note
offers the old value in one step (**Use 0.075°**). If the frame cannot supply αi, Run Automatic
Analysis asks for it and suggests the old value. A value from the command bar is never written into an
instrument profile, so **Back to Profile αi** always returns to the profile's own value.

**αi from the file names.** Frames without a header angle (TIFF, CBF) often carry it in their names:
`film_ai0.12_00031.tif`, `PS_alpha0p20_0001.tif`, `S3_0.4deg_0005.cbf`. While the frame on screen is a 0° preview and
its name gives an angle — or the names of at least half of the listed files do — the note beside the field reads
**αi missing · 0° used · The file name says 0.12°: use the file names**. Click the link: every frame whose header
gives no αi takes the one of its own name, so a run at several angles needs no typing. The note then reads **αi from
the file names · Don't use them**; its tooltip gives the range of angles, how many files have one and an example, and the
field's tooltip names the word of the name. An angle typed in the field still takes the place of all. Only a number
with a tag of its own counts — `ai`, `alpha`, `alpha_i`, `aoi`, `inc` or `incidence` before it, or `deg` after it —
from above 0 to 5°; a name with two different angles gives none ([Physics and Methods, section 4.1](Physics_Manual.md#41-stored-values-and-valid-pixels)).
Frames whose header and name give none stay a 0° preview. **Don't use them** goes back. A project keeps the choice; applying a
settings file turns it off and says so. Each record gives the source as `file name <name>: <word>`.

- An αi answered in the Results step (**Run Again with These Answers**) is set the same way, in orange,
  when the run keeps the detector's profile.
- When the run applies a calibration instead (one named in the beamtime notes, or one it found for a
  detector without a profile), the answered αi is saved with it in the instrument profile.

How a profile is chosen and what each override replaces is in
[Physics and Methods, section 1.4](Physics_Manual.md#14-where-the-geometry-of-a-frame-comes-from).

**Sample roll ψ.** Open the **Geometry** step. Its field **Sample roll ψ (αi: in the bar above)** holds ψ
alone; αi is the field of the command bar. A roll in use is named in the Geometry step's line (*… · ψ 1.24°*)
and in the status line. Enter the roll in degrees, or click **Measure from
frame** under the field. A positive angle
tilts the sample normal toward lab right. The panel shows two estimates with their uncertainties: one
from the horizon and one from the symmetry of the rings (from the specular rod for GISAXS). A shadow
edge, the Yoneda band or the specular rod gives the direction of the surface. A tilt seen only in the
rings is kept as a fibre measurement; a significant ring tilt is taken as ψ only when an edge shows the
same surface tilt independently. **Measure from frame** applies the measured ψ only when |ψ| reaches
three standard errors, as Run Automatic Analysis does; otherwise it shows the estimate with *Within 3σ of
0°: not applied. Enter ψ to use it.* and keeps the current ψ. When it applies ψ, the line under the button and the
status bar say so (*Applied: every frame is now cut and converted with this ψ …*): every cut of every frame moves with
it. The αi it measures at the same time uses the ψ that is applied. When the estimates disagree, the current setting stays. Right-click
the angle ▸ **Use profile roll** to go back to the profile value. Check the detector calibration, rot3
in particular, before you read ψ as a misalignment of the sample.

The angle you enter or accept is saved with the Analyze set-up. **Run Automatic Analysis** uses a roll
entered in Analyze or on the command line, zero included, or a nonzero roll from the instrument
profile or `.poni` in use. Otherwise it measures ψ on the selected frame or frame sum and applies it
when |ψ| reaches three standard errors, to that frame only: another sample may sit otherwise on its holder. The line
under **Measure from frame** says *Applied to this frame, where Run Automatic Analysis measured it; the other frames
keep the profile's ψ …*, another frame says on which frame ψ was measured, and **Batch Export** names that frame
(*ψ -0.42° on film_A.cbf only*). To use it for every frame, type ψ or press **Measure from frame**. The analysis JSON
records ψ and the estimates. **Export .poni…**
writes them as GIMaP comments beside the standard pyFAI detector geometry. On the command line,
`--sample-roll-deg 0` reduces with zero roll. If you know independently that the fibre axis is the
surface normal, `--assume-fibre-normal` lets the ring symmetry give ψ; the report records this
assumption. When the rings lean but the horizon does not, the line under **Measure from frame** says so and applies no
roll: if the fibre axis is the surface normal, type the **Ring symmetry** angle as **Sample roll ψ**.

**Incidence angle from the frame.** The same **Measure from frame** button measures αi on the selected
exposure or frame sum. Check the calibrated direct-beam position first. The panel lists the features
found, the angle from each and its uncertainty. A narrow specular spot gives αi as half its angle from
the direct beam. A maximum confined to one pixel row (a hot pixel, a read-out spike, a one-row streak) is
not taken as the specular spot. When one feature carries at least 90 % of the weight (inverse variance), the panel
and the report name it. The report also gives the feature positions and the shadow intercept near the
direct beam. On the Detector view an orange circle marks the specular-like spot found and a cross where the specular
beam falls for the αi in use (**Marks ▸ Specular spot (found and expected)**; hover for both positions): where they coincide, the frame
agrees with that angle; check that the circle sits on a reflected beam, not on a hot pixel or the edge of the beam
stop. In GISAXS, set **Yoneda critical angle** to the film or substrate that makes the band: a substrate
(Si, SiO₂, plate glass, Au, Kapton) or a polymer film (polystyrene, PMMA, cellulose, at bulk density; αc is calculated
at the frame's wavelength), **Enter angle** for a known
αc, or **From film** for the film critical angle set for refraction. This choice does not change the
refraction setting for q. Because the layer decides the angle, the review lists the αi the band gives for every
substrate of the table (*The Yoneda band gives αi by the layer that makes it: Si …, Au …*); a film that covers the substrate
makes its own band. Particles on the surface pull the band's brightest row below the critical angle, more as they grow,
so on a late frame of a growth these values come out low; the reflected beam and the shadow edge do not depend on the band. A bright spot on the band's own row is not taken as the specular beam once an αc is chosen
(*A bright spot on the Yoneda band's row: not taken as the specular beam*); without one it is kept and marked, since
it is the reflected beam only when αi equals the band's αc.

**Run Automatic Analysis** compares the measured αi with the nominal one. Without a positive nominal
angle it uses the measurement; when a single feature supports it, *Needs attention* asks you to check it
against the logbook (**frame estimate of αi**). If the two differ by more than three standard errors of the
measurement and at least two features each exclude the nominal angle on their own (for example the specular
spot and the Yoneda band of a named material), it reports both and uses the measured one. With fewer such
features it keeps the nominal value, and *Needs attention* names the feature, the value and how to adopt it
(**Review αi ▸ Use frame αi**, or `--incidence-deg`); the Geometry step says the same. Within three
standard errors it keeps the nominal value. **Keep entered αi** keeps the nominal value even when the two
disagree; the bar above the image then reads, for example, *Entered αi 0.2° kept · frame suggests 0.4615 ± 0.0042°
(specular-like spot only)*, and the record keeps the comparison. Typing αi after a measurement selects **Keep
entered αi**: the typed angle is kept over the frame's. On the command line,
`--keep-incidence` keeps the nominal angle, `--yoneda-material Si` sets the band material and
`--yoneda-critical-deg` its critical angle. The analysis record and the saved set-up keep the single
estimates, the calibration, the frame or sum, the reference and the choice made. A measurement holds
only for the frame and calibration it was made with.

![Incidence and roll measured on the public P08 frame](manual_images/en/04a_sample_roll.png)

**The beam centre in file headers** is not used by default: the calibrated profile centre is kept,
because many beamlines never update the header. **Tools ▸ Settings… ▸ Analyze ▸ Use the beam centre
written in the file header** changes that (section 3.11). **Beam centre ▸ Use File Header Centre**
takes the header centre as the centre of this session (section 4.5).

### 4.2 Three ways to a geometry

When no profile matches, a banner over the image says so and offers **Find Calibration Automatically**,
**Load .poni…**, **Enter Geometry…** and **Calibrate…**. The step **Geometry** has **Find Calibration
Automatically**, **Calibrate…**, **Load .poni…** and **Export .poni…** too, and **Geometry…** in place of
**Enter Geometry…**.

A `.poni` dropped together with the frames, or selected together with them in **File ▸ Open Data…**
(**Open Files…** on the Start page), is their calibration: once the first of those frames is shown, GIMaP
applies it as **Load .poni…** does, without questions, and saves it as the instrument profile used for
them; the Geometry step's summary says *opened with the frames*. A file for another frame size or pixel
size, or one without a wavelength, is not used, and the status line says why; several `.poni` files opened
at once select none.

The comment lines a calibration program writes in a `.poni` (pyFAI: *Calibration done on …*, *Calibrant: …*,
*Image: …*) are shown as the file has them, up to three, when the file is loaded, and the automatic analysis's
**Decisions** give them beside the geometry. Nothing is read from them: compare them with what you know (a
calibrant named, but an image of the sample, for example).

Analyze's record (`geometry_resolution.calibration_origin`) and the automatic analysis's report
(`geometry.calibration_origin`) say who picked the calibration: `opened_with_frames`; `chosen` (**Load
.poni…**, a profile you chose, a settings file, a calibration named in the notes or with **Choose
calibration…**, a geometry you entered or calibrated); or `automatic_search` (the `.poni` beside the frame,
or a calibration the automatic analysis found). Above the image, Results names the calibration the same
way (*Opened with frames · …*, *Chosen · …*, *Found automatically · …*; a `.poni` beside the frame reads
*Beside frame · …*; a saved profile picked for the frame's detector reads *Saved profile · …* with *Picked from the
saved profiles by detector: check it is this experiment's*, except for a profile you saved in this session). A
profile that Geometry Calibration saved reads
*Saved profile · Pilatus 1M 981×1043 · calibrated in GIMaP with silver behenate (AgBH) on 2026-12-21*, with the standard and the day of the
calibration. Only a calibration of the automatic search is reported as found by the search;
a calibration opened with the frames is used without a search.

**Load .poni…** reads a pyFAI `.poni` you choose. If the file states another frame size, or a pixel size
more than 1 % from the frame header's, GIMaP gives the reason and asks before using it. A file with a
wavelength becomes an instrument profile of this detector (with its tilt), named after the detector, the frame size
and the file (*Pilatus 1M 981×1043 · beamline.poni*), so that it does not replace a profile from another
calibration; it is selected in **Instrument profile**, and the frame is analysed again. A file without a wavelength opens
**Detector geometry** filled with its values, the wavelength marked *Required*. **Export .poni…** writes
the geometry in use (or, in the dialog, its fields) as a pyFAI `.poni` (version 2.1: pixel sizes, frame
size, distance, PONI, rot1–rot3, wavelength) for pyFAI, GIXSGUI and other programs. A `.poni` holds no αi.
For a tilted detector its distance is pyFAI's, D cos rot1 cos rot2, and a comment line gives the distance D
along the direct beam that GIMaP shows. An existing file is not overwritten: the suggested name then ends in `_copy`.

**A frame of a calibration standard.** When the file name of the frame names a standard (*agbh_0001.edf*,
*LaB6_…*), the step **Geometry** checks the geometry in use against the standard's rings, wherever the geometry came
from: a `.poni`, a profile or a calibration. A geometry made on this image puts the rings within about 0.1 % of the
standard's lines, and a line under the step says so (*Silver behenate (AgBH) (named in the file name): 5 rings within
0.06 % of its lines with this geometry.*). A geometry of another set-up, most often of another distance, moves every
ring by nearly one factor, and every q and d with it. The step is then marked *Geometry off the standard's rings*,
and the line gives the offset and the distance these rings ask for, with **Calibrate on this image…**. The public
silver behenate frame with the `.poni` beside it (a test geometry, not a calibration of this frame) gives *its 6 rings
lie +3.18 % from its lines … Its distance 1583.3 mm would be about 1633.7 mm*; the calibration of the frame gives
1633.4 mm. The check goes by the file name only, so the line says *if this is an image of it*: a sample of the same
material named like the standard (*CeO2_nanoparticles_…*, a LaB₆ film) can lie off the standard's lines through its
own lattice, strain or the grazing geometry, and then keeps its geometry.

**Find Calibration Automatically.** GIMaP checks these sources in order, asking for confirmation as described below:

1. a calibration you named in the beamtime notes of the **Results** step: by path, or by file name
   alone when the file lies in the frame's folder or in a folder the notes name;
2. the instrument profile this detector already has;
3. ready calibration files (`.poni`, an exported `.json`) in the frame's folder and the folders around
   it (beside it, and up to three levels up). They are ranked by folder first: the frame's own
   folder, then its subfolders, the parent folder, the folders beside the frame's, and further up.
   Within one of these, the file written closest in time to the frame comes first, and a file written
   before the frame is preferred. Files outside the frame's folder and its subfolders are only
   candidates (below);
4. images of a standard there (AgBh, LaB₆, CeO₂; Si, Au, Al₂O₃ or Cr₂O₃ named beside a word such as
   `powder`, `std` or `calib`), fitted and accepted when the standard's lines land within 0.5 % of
   their q.

The search ignores JSON files that are not calibrations. A profile saved from a calibration file takes the detector
name from the frame's header, else from the file's `Detector:` line, else *Detector*; then the frame size and the file
name (*Eiger2 1M 1030×1065 · run_geometry.poni*), so that profiles of different files do not replace one another.
Without a header name, a Pilatus frame of a known module layout takes the data-sheet name (*Pilatus 1M*), as Geometry
Calibration names it. After **Run Automatic Analysis**, a search that leaves the geometry and the other inputs as that run had them
shows its results again; a search that changes them shows only the geometry, and the run is made again for the
peaks and phases.

**Check the experiment before fitting.** In the desktop window, **Choose calibration…** selects a file
for the current input. If automatic search finds several different calibration files in the frame's
folder or its subfolders, **Find Calibration Automatically** and **Run Automatic Analysis** pause
before applying one, fitting or saving a profile. This also applies when a profile from automatic
analysis matches by detector alone. A `.json` and a `.poni` of the same calibration (the same centre,
distance, wavelength and tilt) count as one, and the `.json` is used; when their contents differ, GIMaP
reports the conflict. Compare the file paths, distances, wavelengths and beam centres with the
measurement log, and leave the choice open if the record does not identify a file. Once you have
confirmed a calibration for a folder, new files from that folder use it without asking. A geometry you then set in
Analyze yourself (a calibration applied there, **Load .poni…**, or another profile in **Instrument profile**) replaces
that choice: the Results step says so, and the next run uses the geometry of Analyze; **Choose calibration…** uses the
file again. **Find Calibration Automatically** says in the status line which geometry it kept or set (with the
distance before). An αi answered in
the Results step stays when you move to a frame of another folder, but the summary above the steps marks it
as carried over from the folder it was answered for, and the report lists it under *Decisions*, until you
click **Confirm αi** or enter another value; an αi you change in the command bar replaces the answer.

A calibration file or standard image found by the search outside the frame's
folder and its subfolders appears only as a candidate. If there is no usable local calibration, the run
stops before fitting or saving an instrument profile. Compare the full paths in **Results** with the
measurement log. Choose the matching file at the top of the **Results** step or browse for
another one, then click **Apply and Run Analysis**. In another folder of the same experiment, the
calibration you confirmed last is preselected, so one confirmation is enough.
A profile saved by automatic analysis and matched by detector alone is skipped when its recorded
source lies outside this folder. The notes can specify one calibration. If they mention several,
choose one explicitly. A file selected in the window takes priority. If it cannot be used, correct the
selection and try again.

**Run to apply** means that the selected calibration has not yet been applied. Curves still visible
can belong to the previous geometry. Run the analysis to update them before exporting the current
curves or sending them to Fitting.

If a GIMaP calibration JSON or a GIMaP PONI comment reports insufficient ring support,
automatic analysis stops and asks for a verified calibration. Analyze skips that PONI beside
the frame. After checking the geometry independently, you can load it with **Load .poni…** in
**Geometry**. It is used without a question; the Geometry step says **Unverified calibration** and the
geometry summary repeats the warning until you load another calibration, and exports record
`geometry_status: unverified`.

Several experiments can share a detector and frame size; a TIFF may omit the pixel size and a `.poni`
the frame size. For the GALAXI example choose `galaxi_bornagain.poni`, even if the P08 file also
appears. An accepted `.poni` or `.json` is used without fitting a standard: check the detector,
distance and energy before accepting it and, for a tilted detector, all three rotations under
**Geometry** against the calibration. The command-line search has its own rules (section 10.7).

**If only the beam energy changed**, give the acquisition energy in keV in the measurement
notes and identify the calibration file. A frame header with an energy takes precedence over
notes. When the acquisition energy differs from the file energy by more than 0.2 % of the
acquisition energy, automatic analysis applies the new wavelength with the original distance,
beam centre and x and y pixel sizes. Check both axes if your pixels are rectangular. Results
show the original wavelength alongside the applied wavelength when they differ,
and the report records both the file values and the applied values. A saved profile can contain the
changed wavelength.

**Before comparing peak positions**, check the wavelength above the image. When the file
header wavelength differs by more than 0.2 % of the wavelength used for q, Analyze shows both.
The Data step and the automatic results flag the same conflict, and the report records both
values. A CBF or EDF header may describe an earlier setup: check the measurement log before
interpreting a peak shift, even when both frames used the same saved profile. A header that gives about
1.0 Å together with about 1.0 m (the values a detector writes when the beamline has set none), or a zero
or missing value, counts as unset and is not compared.

![Checking the current wavelength against an example header](manual_images/en/04d_wavelength_check.png)

When the frame's own header states a detector distance that differs from the calibration in use by
more than 5 %, the strip above the image compares the distance used for the current curves with
the header value (*⚠ Check distance · Current curves 147.6 mm · File header 370 mm* and *Keep or change the
calibration in the Geometry step.*). The Data step also shows the warning (*⚠ The file header gives a detector
distance of 370 mm, the calibration in use 147.6 mm (151 % apart); q is computed with the calibration's.*) and the
automatic analysis lists it under
*Needs attention* as **detector distance**. A header often holds only a nominal distance, and then the
calibration is right. The same warning also appears when the calibration comes from another
experiment, so check which case applies.

The Geometry step names both distances and says what to do: the calibration was fitted on a standard and
normally holds, while a header distance is often the nominal motor setting; keep the calibration unless it
comes from another set-up, otherwise choose the right one (**Instrument profile**, **Load .poni…** or
**Calibrate…**). **Keep Calibration** settles it for this session, for the frames of the same data folder
that use the same calibration file and have the same header distance: the Geometry step no longer warns
for them (*Calibration kept: 147.6 mm is used; the file header's 370 mm is taken as nominal.*), the strip
above the image reads *Calibration kept · Current curves 147.6 mm · File header 370 mm (nominal)*, and the
automatic analysis records the decision under *Decisions* instead of asking. The export record keeps both
distances and the decision (`header_distance_review`: `calibration kept`, or `not reviewed` without the
click). Another folder, another calibration file (or one with other contents) or another header distance
asks again. The distance used does not change.

**A tilted detector.** A `.poni` with a tilt (pyFAI's `Rot1`, `Rot2`, `Rot3`) gives a tilted geometry:
every pixel is placed where pyFAI places it, so q, χ, the solid angle and the polarisation factor are those of the
tilted detector ([Physics and Methods, section 3.7](Physics_Manual.md#37-the-detector-tilt-of-a-poni)). The step
**Geometry** and the summary say *detector tilt 6.06°*, and the automatic analysis lists it under *Decisions*. A
beam centre moved later (the GISAXS symmetry axis, or by hand) keeps the tilt. The Xeuss example of
**Help ▸ Example Data** is such a case: without its 6.06° tilt, |q| is off by up to 6.3 % (GIMaP 0.1
does not apply the tilt). Geometry Calibration fits the tilt (rot1, rot2; section 4.3), and the **Geometry**
dialog has fields for rot1, rot2 and rot3.

**Check rot3 on a GISAXS frame.** Powder rings fix rot1 and rot2. To check rot3, the rotation about the
beam, open **Geometry ▸ Check rot3 ▸ Measure Specular Rod** and click two points far apart on the rod.
Both qy values should be zero within the precision of your clicks. To use the angle shown, enter it in
**Geometry… ▸ Rotation about the beam rot3**, choose **Save Profile** and check again. If the direction
agrees but both qy values are offset, check the direct-beam centre. With
**Measure Horizon or Yoneda Band**, click two points on the same feature: their exit angles should
agree, and on the horizon both should be zero.

A `.poni` can state a detector orientation 1–4. GIMaP builds the geometry with the row and column
directions as stored. Load the frame in the same storage order as the calibration.

Even a single nearby file may belong to a different experiment. Modification times can change when
a folder is copied. Check the file name and the distance shown in **Geometry**. If they are
wrong, name the right file in the notes (a calibration named there is tried before the profile and the
search), or use one of the two other ways. **Geometry…** ▸ **Delete profile** removes a wrong profile.

**Enter Geometry…** opens the dialog **Detector geometry**: **Profile name**,
**Sample–detector distance**, **Pixel size x** / **y**, **Wavelength** and **Energy** (one value in two
units: typing one sets the other), **Detector tilt rot1**, **Detector tilt rot2**, **Rotation about the beam
rot3** (pyFAI's rotations in degrees; 0 is a detector perpendicular to the beam), **Beam centre x** / **y**
(section 4.4), **Centre step**, **Profile αi**, and **Load .poni…** / **Export .poni…**. The note under the
fields says the convention of the beam centre: pixels of the image as shown, x from its left edge and y from its top
edge. A beamline that gives y from the bottom edge needs it turned over: y = (image height in pixels) − y. The note
gives the frame's size as width × height and the subtraction with this frame's height (*… is 1043 − y here*).

- **Profile αi** is the angle stored with the instrument. **This frame αi** shows the angle used
  for the current curves. Enter an angle for this measurement in the command bar. Editing a
  profile field alone does not recalculate the current frame.
- The line under **Energy** says where the wavelength comes from: *Wavelength from the file header.*,
  *Wavelength from LaB6.poni.*, *Wavelength of profile “…”.* or *Wavelength entered by you.* When the file
  states no wavelength or energy, both fields read *Required* in red and the line says so in orange: no value is
  assumed, and **Save Profile** and **Export .poni…** wait until you type one. Values you leave unchanged
  keep their full precision. **Apply Centre** changes only the beam centre. **Export .poni…** writes a
  copy without applying the new values to the current frame.
- With no geometry in use, the dialog starts from the distance and the beam centre the file header states
  (EDF `SampleDistance`, `Center_1/2`; CBF `Detector_distance`, `Beam_xy`; NeXus), and the line under
  **Centre step** says *Distance and beam centre from the file header: check them*. A value the file does not
  state is a placeholder — 1000 mm, or the middle of the frame — and the line says so in orange until you type a
  value, find the distance from a known peak, or calibrate on a standard. With a saved profile in use, the line
  says how that profile was made: *calibrated in GIMaP on silver behenate (AgBH) (5 rings, date)*, or the source it
  was saved with. That source names the distance and the beam centre that came from the file header or were left as
  placeholders (*distance: file header · beam centre: entered by hand · wavelength: file header*); the record of a
  batch repeats it. While a frame has such a value, the Geometry card says so (*Distance from the file header: not
  checked against a calibration standard*), and a placeholder is also a point to check on the Geometry step
  (*Distance is a placeholder*): its q values are wrong until you replace it. The Methods paragraph says the same.

- **Save Profile** saves every value as an instrument profile for this detector and frame size. The
  saved geometry is used at once: a centre set earlier in this session for this detector is dropped,
  and **Instrument profile** goes back to **Automatic (match detector)**. A profile that was matched to
  the frame by its detector also serves other experiments with this detector: before it is replaced, the line
  under the fields says what would change (for example *distance 262.0 → 250.0 mm*). Click **Save Profile**
  again to replace it, or enter a new name to keep both.
- **Apply Centre** uses the beam centre for this session only (section 4.5); the other values take
  effect only with **Save Profile**. With no profile in use, save one first.
- In the step Geometry the same dialog opens with **Geometry…**, filled with the geometry in use. Save
  it under the same name to change the profile, under a new name to keep both. **Delete profile**
  removes it.

**Distance from a known peak** (GIWAXS and transmission frames; folded under the fields) sets the sample–detector
distance from one reflection whose spacing you know: a reflection of the film or the substrate, or a calibrant on the
sample. The beam centre, the detector tilt and the wavelength are kept as they are, so they should be right first.

1. Enter **Known spacing d** in Å. The q = 2π/d beside it lets you check the unit.
2. Press **Find Distance**. GIMaP looks for peaks of I(q) within ±15 % of that q. When several lie there, **Peak to
   use** lists them, each with the distance it would give and the change in %; a change above 10 % is marked
   *unlikely*. When only one changes the distance by 10 % or less, it is chosen already. Check the choice and press
   **Find Distance** again; nothing is changed before that.
3. The distance that puts the peak's pixels at the known q fills **Sample–detector distance**. The line below gives the
   old and new distance, the change in %, and a ± that comes from the fitted peak position alone (errors of the beam
   centre, tilt, wavelength and of the beam footprint on the sample are not in it). It also says when the
   distance changes by more than 10 % (check that the peak is the reflection you mean and that d is in Å), and when the
   peak lies mostly out of the sample plane while no critical angle is set (refraction shifts q_z there; an in-plane
   peak gives a distance free of that shift).
4. **Save Profile** uses the distance. The profile's source records the spacing, the peak and both distances. After the
   save the line says where the peak now lies and how far from the known q: this checks the solution, not the beam
   centre, tilt or wavelength. The peak is now the calibration reference, not a measurement; the automatic analysis
   marks it so in its peak table (section 5.5).

Without the window, `tools/gimap_agent.py auto … --known-peak D` does the same once the geometry is applied (section
10.7).

**Calibrate…** opens the Geometry Calibration window (section 4.3) with the frame shown (in a
multi-frame file the same frame, and the same sum of the frames that follow it); Analyze waits until you close it. Use it when the frame is an image of a standard, or open the standard's
image there. **Apply** in that window (also when opened from the **Tools** menu) saves the
profile, and Analyze analyses the frame again with it. The calibrated beam centre replaces a centre set
earlier in this session.

A fourth button, **Use Previous Geometry…**, appears only after an update from 0.0.2: it saves the
geometry of the Cut & Fitting page of 0.0.2 as a profile.

![The Detector geometry dialog](manual_images/en/04_geometry_dialog.png)
*Geometry…: the geometry in use (here from the LaB₆ `.poni` beside the P08 frame), with the energy, the line saying
where the wavelength comes from, the detector tilt rot1–rot3, Distance from a known peak (folded), Load .poni… /
Export .poni…, Live Preview, Apply Centre and Save Profile.*

### 4.3 The Geometry Calibration window

**Tools ▸ Geometry Calibration…** (`Ctrl+Shift+G`) calibrates a SAXS, GISAXS or GIWAXS detector
geometry without leaving the current page. It also opens from **Calibrate…** in Analyze and from the
Start page (*Calibrate the detector*).

1. Open an image of a calibration standard (NeXus/HDF5 such as `.nxs` or `.h5`, `.cbf`, `.tif` /
   `.tiff` or `.edf`) with **Open…**, or paste its path into the image field and press Enter. An image
   can also be dropped on the window. NeXus/HDF5 files are read as Analyze reads them (module files
   stitched, the same orientation; section 5.1). For a file of several frames, a row **Frames:** chooses
   **A single frame** (its number, counted from 1) or **Sum of all frames** (summed while you wait, with
   progress; it can be cancelled). A file with several equally likely image datasets asks which one.
2. Check the beam energy. Enter **Energy** (keV) or **Wavelength** (Å), whichever your experiment
   records; the other field follows (Physics and Methods, equation (1.1)). For the public AgBh example,
   enter `1.0` Å. The source line says where the value comes from: the file header, a companion scan
   NXS file, or you. **Auto Calibration** needs a value; enter it when neither the file nor a companion
   scan file gives one. A value carried over from the previous image may belong to another experiment:
   check it. Opened from Analyze's **Calibrate…**, a frame that states no energy starts from the wavelength of the
   geometry in use in Analyze; the source line says so in the warning colour, and the calibration records it as
   `geometry in Analyze`. The **Standard** tooltip points to **Distance from a known peak** (section 4.2) for a
   sample without a measured standard.
3. Check the pixel size. For a CBF or EDF whose dimensions match a known detector, it can read
   *from frame size; check*, and the detector line names the model that size belongs to (*Pilatus 1M by its frame
   size*). If the size is right, leave **Detector model** on **Auto detected**;
   otherwise select the correct model or enter **Pixel X (µm)** and **Pixel Y (µm)** in **Experiment**.
   Use the effective pitch after binning or resizing. For square pixels enter the same value twice.
   For example, combining pairs of rows on a 75 µm detector gives X = 75 µm and Y = 150 µm.
   Cropping alone changes the origin without changing the pitch. Use a standard with the same crop,
   orientation and binning as the sample. In pixel coordinates a ring may look elliptical. Check that the
   overlay follows both the long and short axes. The detected radius is in units of the mean pitch.
   Without a known pitch, leave the fields empty and check the detector record: the distance in
   millimetres follows from the pitch. Loading another image clears manually entered pixel sizes.

   **Not calibrated** means no fit is available yet. **Auto Calibration** needs both pixel sizes and a
   valid energy or wavelength. Changing either pixel size, the detector model, energy or wavelength clears
   a previous fit. Run again before applying or exporting.
4. Choose the standard: silver behenate (AgBH), LaB₆, CeO₂, a LaB₆ + CeO₂ mixture, silicon (Si), gold
   (Au), corundum (Al₂O₃) or chromium oxide (Cr₂O₃). When the path of the image — its file name or a
   folder above it — names one standard (for example `AgBh`, `LaB6` or `CeO2`), it is selected for you;
   when it names more than one, the field is set to **Auto Detect**; when it names none, the field is left
   as it was (**Auto Detect** when the window opens). Si, Au, Al₂O₃ and Cr₂O₃ are also samples and
   substrates, so their names count only beside a word such as `powder`, `std`, `standard` or `calib`
   (`Si_powder_001.tif`), or as a certificate number (`SRM640d` is silicon, `SRM676a` corundum).
   Auto Detect compares AgBH, LaB₆, CeO₂ and the mixture. Choose Si, Au, Al₂O₃ or Cr₂O₃
   yourself: the first line of Si lies 0.36 % from that of CeO₂, close enough for the wrong standard to
   fit as well and give a distance 0.36 % off. Hover over an entry of the list to see the cell its lines are
   calculated from and, where there is one, its certificate (Physics and Methods 3.1).
5. **Estimated distance** is optional and steers the search. Leave it on *Optional* when you do not
   know the distance; otherwise type the approximate distance. Opening an image fills the field only
   with a distance stated in the image file (a NeXus file can; the distance in a CBF or EDF header is
   not used) or, failing that, with the distance of the calibration applied before. Check that such a
   number is the distance of this set-up. A solution more than 25 % from the estimate says so under **Warning**:
   check the overlay, or set the range around the estimate. **Distance range** limits the search
   (*Auto · 30–10000 mm*, *SAXS · 500–10000 mm*, *WAXS · 30–1500 mm*, or *Custom*: choosing it opens
   **Advanced configuration** at its bounds). No solution outside the range is shown, also after the fit of centre
   and distance. When none lies in it, the calibration stops with
   *No solution lies within the distance range*: widen the range, or check the energy and the pixel
   size.
   An image of the standard taken at grazing incidence (AgBH on a wafer: arcs above the sample horizon,
   the specular rod through the beam, the Yoneda band) is recognised. The rod is left out of the ring
   search and the fit, and a horizontal band above the beam is not taken for a ring. For AgBH every
   order between the matched ones must be present, so the Yoneda band is not taken for the first ring
   of a solution at half the distance. The warnings of the solution say when this applied.
6. Under **Advanced configuration**, enter a measured rotation about the beam in **Fixed rot3**
   (degrees, default 0); the ring fit keeps that value. **Detector tilt: Refine rot1, rot2** (on by
   default) fits the tilt of the detector together with the centre and the distance when three or more
   rings give usable points
   ([Physics and Methods, section 3.8](Physics_Manual.md#38-detector-tilt-from-the-rings-of-the-standard)).
   With the option cleared, the centre and distance are still refined on the ring points when at least
   two rings are matched.
   Click **Auto Calibration**. After a first fit, GIMaP predicts where the other rings of the standard
   cross the detector, checks them in several azimuthal sectors and fits again with the rings the image
   supports. This finds weak outer rings needed for the tilt. A solution ranks lower when it misses
   strong rings, predicts rings that the image does not show, or fits the ring positions poorly. The
   calculation runs in the background; **Cancel** stops it after the current step.
7. Check the result. **Run** shows the number of matched rings, the confidence and the first warning.
   **Selected solution** shows the beam centre, the distance, **Detector tilt** (rot1 and rot2, for
   example *-0.30 ± 0.15°, 0.67 ± 0.18° · Δq/q ≤ 0.15 %* on the public silver behenate frame, in a row across
   the section, or *not refined*;
   with their 1σ; the tooltip says how many σ each lies from zero, and an angle within 2σ is consistent with zero;
   Δq/q is the most the tilt changes q
   on this image), the matched rings, **Ring-point RMS**, the confidence and the warnings (marked ⚠;
   the tooltip says why each matters). **Matched rings** also gives how far the standard's lines lie from their q on
   the image integrated with this geometry, as the largest |Δq/q| (*5 · |Δq/q| ≤ 0.077 %*); its tooltip lists every
   line. One line far off points to a misidentified ring; all of them off together, to a wrong energy or standard.
   The tooltip of **Ring-point RMS** also gives the RMS on the same points before refinement and, for a
   fitted tilt, the RMS with centre and distance refitted at zero tilt. Without a point fit,
   **Ring-radius RMS** is shown. A line under these values gives the 1σ of the beam centre and the distance and how
   it was found (*± 1σ (ring jackknife): beam centre 0.076, 0.15 px · distance 0.35 mm*); a manual geometry has
   none. **Candidate solutions** below lists the other solutions; select a row
   to draw its rings and to show its centre, ring count, residual and confidence in
   **Selected solution**. A narrow window names the standard by its formula (*AgBH*) and leaves out the centre and
   residual columns first, then the ring count and confidence. An alternative that the rings on the image support much less than the best solution has
   Low confidence. A silver behenate solution that leaves orders between its matched rings unseen is not High: one
   at half the distance matches every other ring, is Low, and warns *Orders this solution predicts between the
   matched rings are missing in the image*.
   **Clean image** hides all overlays for a moment, to compare the rings with the frame. **Reset view**
   shows the whole detector mosaic again after zooming or panning, and **Focus image** hides the result
   panels to give tall WAXS mosaics more room. The horizontal divider can be dragged. The save button of the
   preview's toolbar writes the preview as shown, in light colours (PNG, TIFF, SVG or PDF), named
   `<image>_calibration_rings.png`, in the folder of the last file saved from this window; a note says so.
   Check several parts of each outer ring against the image. With a tilted detector, even a plausible
   distance and six matched rings can hide a reversed tilt. When **Ring-point RMS** reaches 1 px with tilt
   fitted, GIMaP refits from the reversed tilt; if the RMS stays at 1 px or more, the confidence is at most
   Medium. Then check the pixel pitches, wavelength and overlay before applying. If the lines miss the outer arcs, try changing
   background subtraction and compare the two overlays.
   With **Refine rot1, rot2** enabled, a bright, nearly closed AgBh ellipse can supply extra
   candidate geometries when the leading result has low or medium confidence. If only two rings are
   matched despite several bright rings, check the distance range against the instrument record.
   **Check rings** means the candidate has Medium or Low confidence. For AgBh without a detected
   specular rod, GIMaP also checks how much of the observable arcs supports the proposed rings.
   If fewer than two rings are confirmed out of at least two tested, the status reads **Unverified**:
   the preview hides the proposed centre and rings, and the ring count and RMS show —. The proposed
   values are shown under **Unverified estimate**, with the manual, apply and export controls. Check the
   standard and try a clearer frame. **Apply** or an export asks once whether to use this candidate
   (default **No**), and the profile source and a PONI comment record the warning.
   Each 1σ is one estimated standard error. With three or more rings, GIMaP also refits with each ring left
   out. With exactly three rings and a fitted tilt, if a pair of rings gives an unstable fit, the tilt 1σ comes from the covariance of the full
   fit, and the errors of beam centre and distance are the larger of the covariance error and the
   ring-to-ring error with the tilt fixed. Physics and Methods §3.3 gives the measured coverage of these
   errors.
8. To adjust the result by hand, press **Manual refine**: drag the centre marker, edit the
   centre/distance values, or pair a detected ring with a theoretical peak (**Fit selected ring**).
   The selected solution and overlay follow your edits. Changing the centre or distance sets the
   geometry to **Unverified**. The previous ring count, RMS and uncertainties no longer apply.
   A field you leave alone keeps its full precision. Press **Enter** to confirm a field; to run a new
   fit, click **Auto Calibration**. Check the geometry against a new standard when the instrument has
   moved.

   **Apply** or export while manual mode is on to use your changes. **Reset edits** restores the
   selected values from before this edit. For an imported manual record, those values are still
   unverified. **Finish manual** restores them and closes the panel. The exported record keeps the
   original fit beside your edits. A JSON export of edits is read back; when it does not hold the selected
   geometry, the file is removed and a message asks you to export again.

   ![Checking a manual geometry before export](manual_images/en/calibration_manual.png)
9. Click **Apply** to save the geometry as the instrument profile of the detector, named after the detector the
   file names (or else the one chosen in **Detector model**, or else the detector of that frame size) and the frame size, width × height, as Analyze
   shows it (*Pilatus 1M 981×1043*). A Pilatus frame of a known module layout takes the data-sheet
   name (*Pilatus 1M*) also when the file spells it otherwise (*Pilatus1M*). One note says what
   was applied and which profile Analyze will use. When the result moves the beam centre of a saved
   profile by more than 10 px or its distance by more than 5 %, the window asks before it overwrites
   that profile. Until the result shown is applied, the Close button reads **Close Without Applying**: Analyze
   does not use a result that was not applied.

**Export .poni…** proposes `<image>.gimap-calibration.poni`. To use it, open the target frame in
Analyze and select this file with **Geometry ▸ Load .poni…**. For a transmission calibrant, check that
the mode is **SAXS** and look at I(q) and I(χ) in **Curves**; I(χ) names its q interval.

**Export Calibration…** writes the result as a `.json` file, or as a pyFAI `.poni` (choose *pyFAI geometry
(*.poni)* in the file dialog; the tilt is written as Rot1, Rot2, Rot3). The `.poni` distance is pyFAI's, to the
point of normal incidence: D cos rot1 cos rot2, a little shorter than the distance D along the direct beam that
GIMaP shows; a comment line in the file gives D. It proposes
`<image name>.gimap-calibration.json` next to the calibration image; choose another folder when the
data folder should stay untouched. The record names the frame used, or that frames were summed. The
note shown afterwards opens the folder. **Import Calibration…** reads such a file back and selects its standard;
for a calibration made on summed frames it shows the first frame at once, then reads the same sum. An
exported `.json` can also be dropped on the window. **Open…** and **Import
Calibration…** start in the folder of the image shown, else in the folder used last.

**The overlays.** Solid yellow lines are matched theoretical rings, dashed orange lines unused
theoretical rings, dotted cyan lines peaks of the independent radial scan, and pink lines cross at the
beam centre. A weak ring found by the guided search is drawn solid yellow even when the radial scan
missed it. The legend above the image names each style. Partial WAXS arcs and centres outside the
active detector area are supported. Check a result with low confidence, or with one ring only, by hand.
How the rings are fitted, and what the RMS residual and the confidence measure, is in
[Physics and Methods, chapter 3](Physics_Manual.md#3-calibration).

![The Geometry Calibration window](manual_images/en/03_calibration.png)
*Geometry Calibration: the fitted rings over the standard, the selected solution and the candidates.*

**The beam centre in this window** is shown and entered in the same pixel coordinates as in Analyze
(section 4.4), so a centre can be compared or copied between the two as it is. An exported
calibration file counts pixel centres from 0, half a pixel lower than the window shows, and says so
(`metadata.center_convention`). Importing the file shows the same centre again.

**Checking a transmission standard.** On the public silver behenate frame, **Auto Detect** matches
five rings at a distance of about 1634 mm, with *Optional* as with an estimate of 2000 mm. Choosing
silver behenate gives the same result.

An estimate changes how candidates are ranked. On a new installation the field starts at *Optional*.
When you open another image, a distance from its file or from the calibration applied last replaces
a typed value, 0 included; if neither gives a distance, your value stays. If the distance is unknown,
set the field to 0 to show *Optional*. Before pressing **Apply**, check the proposed distance against
your set-up and the ring overlay against the image.

### 4.4 Pixel coordinates

Analyze, Geometry Calibration and the XRR Series Extractor show and accept the beam centre in the
same pixel coordinates:

- pixel corners lie on whole numbers, so the centre of the first pixel is (0.5, 0.5);
- x counts from the left edge and y from the top edge of the image as shown (row 0 at the top);
- the beam centre is the position of the direct beam.

The same profile therefore shows the same numbers in all three windows, and a centre can be copied
from one to another as it is.

Other programs may count differently. The GALAXI frame of section 1.3, for example, documents its
direct beam at (597.1, 323.4) px counted from the bottom-left corner; in GIMaP that is
(597.1, 719.6) px.

**Exported files count from 0.** The calibration `.json` of Geometry Calibration and the CSV and JSON
records of the XRR Series Extractor count pixel centres from 0, half a pixel lower than the windows
show. Each file says so (`metadata.center_convention` in the calibration
file, `center_convention` in the XRR record). Importing such a file shows the window's numbers again.

The Trainset research code, which is not a GIMaP workspace, uses its own legacy coordinate convention. The
conventions and the conversion between them are defined in
[Physics and Methods, sections 1.2 and 1.3](Physics_Manual.md#12-canonical-pixel-coordinates).

### 4.5 The beam centre in Analyze

The profile's beam centre is used unless you change it. The step **Geometry** shows it on the button
**Beam centre**, to four decimal places, with where it comes from: `Beam x, y px · profile`,
`· this session` or `· file header`. Its menu has:

| Entry | What it does |
|---|---|
| **Pick on Image** | Click the direct beam on the detector image (view **Detector**, not the q map; `Esc` cancels) |
| **Enter Coordinates…** | Type the centre in a small window (below) |
| **Use File Header Centre** | Take the centre written in the file, when it has one (the entry shows it) |
| **Refine x by Symmetry** | GISAXS: the same search as **Make Left and Right Symmetric** (section 4.6) |
| **Back to Profile Centre** | Forget the centre set in this session |
| **Save to Profile** | Write the session centre into the instrument profile |

You can also drag the cyan cross on the image. A centre set in any of these ways holds for this
session and for every frame of the same detector size (rows × columns); frames of another size go
back to their profile's centre (or the header centre, when the setting above is on), and a note says
so. Settings files and projects keep it too. **Save to Profile** keeps it for good. While the centre in use is not
the profile's, the Geometry step in the step list gives both positions (*Centre x 798.0 → 793.0 px (this
session)*; both axes when both moved), so that curves exported before and after the change are not mixed up; when **Run Automatic
Analysis** moved it by more than a pixel (to the symmetry axis of a GISAXS cut, for example), the step also shows
**!**.

**Geometry…** and **Enter Coordinates…** open small windows that stay open while you work, so you
can adjust the centre and watch the curves:

- the coordinates show four decimal places;
- **Centre step** sets how far the arrow buttons, the arrow keys and the mouse wheel move the centre
  (down to 0.0001 px); both windows share it and it is remembered;
- **Apply Centre** uses the centre for this session and redraws the curves; adjust and apply as often
  as you like;
- with **Live Preview** on, every change redraws the curves by itself. Quick changes are combined,
  and a zoom you set on the curves is kept;
- **Save Profile** (in Geometry…) saves all geometry values and leaves the window open;
- **Close** keeps the centre applied last and drops values not applied.

The windows close when you change the file or frame, or clear the list, so that a centre typed for
one detector is never applied to another.

### 4.6 Make Left and Right Symmetric

In GISAXS the horizontal cut is symmetric about qy = 0. When the beam centre column is a little off,
the two halves of I(qy) do not match. **Make Left and Right Symmetric** (step **Cuts**, GISAXS) moves
the centre column onto the symmetry axis of the cut:

1. a coarse search over the whole horizontal cut finds the axis;
2. a fine search, a few pixels around it, compares the column means of the valid pixels left and
   right of the trial axis. Only columns measured on both sides count (gaps and masked columns stay
   out, nothing is bridged across a gap). Each pair is weighted by 1 / distance from the axis, so
   the many far columns do not outweigh the low-q structure.

The scores, weights and acceptance rules are in
[Physics and Methods, section 8.2](Physics_Manual.md#82-beam-centre-column-from-mirror-symmetry).
Only x changes; y is kept. The result is shown in a note (*coarse … → refined … px*). 0.0001 px is
the numerical stopping tolerance, not a measured uncertainty. When the data do not cover enough, or
several axes fit equally well, the centre stays as it was and the note says why.

The search runs in the background; press the button again (*Cancel Centre Search*) to stop it. The
new centre holds for this session (section 4.5); **Beam centre ▸ Save to Profile** keeps it. The
automatic analysis of a GISAXS frame does the same step by itself.

## 5. Analyze

Analyze is the workspace for detector frames, GISAXS and GIWAXS alike. It turns a frame into
curves in q (Å⁻¹), shows where every point of a curve comes from, and writes the curves with a
record of how they were made. Everything that touches the detector image happens here; Fitting
fits the curves.

The page has five parts (the picture in section 3.1 shows them with a GIWAXS frame):

| Part | What it holds |
|---|---|
| Command bar | **Open…** (its arrow: **Open Folder…**), ↶ ↷ (Undo / Redo), ‹ › (previous / next frame, when more than one frame is listed), the mode **Auto / GISAXS / GIWAXS / SAXS**, αi, **Run Automatic Analysis** (with **Stop** while it runs), **Ask AI…**, **Export Curves** ▾ (its arrow: **Export Folder: …**, **Batch Export…**, **Export New Frames While Watching**, settings and figures), **Batch Export…** (when more than one frame is listed), **Send to Fitting** ▾ (**To Fitting** in a narrow window) |
| Steps (left) | **Data**, **Geometry**, **Mask & corrections**, **Cuts**, **Results**, **Export**. Each shows its state (✓, !, × or …, as in 3.3) and one line of what it found; click a step for its controls. Rarely used options are folded away. |
| Image (middle) | **Detector**, **q map** or **Cake** (GIWAXS), **Log**, **Levels** ▾ (with the colour map), **Marks**, Zoom, **Fit view**, **Sources**, **Phases** (not on a GISAXS frame), **Save** ▾, **Panels** ▾ (these two in **⋯** when the panel is narrow). Below the image, two lines give the values under the cursor: the pixel and its value, q with q_y or q_∥ and q_z, then 2θ, χ, αf (grazing incidence) and d = 2π/q (on the q map and the cake the point is given in q); on a GIWAXS frame also the 2θ of that d on a laboratory diffractometer, *lab XRD (Cu Kα): 2θ = …°*, to compare with a powder pattern. The image is the widest panel; **Panels ▾** hides the steps or the curves and results to give it the whole room, and shows them again |
| Tabs (right) | **Curves** (an upper and a lower plot), **Results** (what the automatic analysis or the AI found, with its evidence), **Series** (every frame as intensity against frame and q) |
| Status line | What is happening, a progress bar and **Cancel**. A note at the bottom right says when a file was written, with **Open Folder**. |

On a narrow window the command bar shortens its long buttons (section 3.3) and, if needed, moves the
actions to a second row, with ‹ › and the frame position at its start: ‹ › stay in view while more than one
frame is listed.

The mode: **Auto** reduces a frame as GIWAXS when the detector reaches beyond a scattering angle
2θ = 20° or beyond q = 1.5 Å⁻¹ (spacings below 4.2 Å), otherwise as GISAXS. Auto decides again for every frame. Choose **GISAXS** or **GIWAXS**
to force it; the status line warns when a forced mode does not look right for the frame, and the first such frame also brings a notice with **Use Auto**.

**SAXS** (SAXS/WAXS in transmission) reduces a frame taken in transmission: I(q) over the whole ring, I(χ) from
−180° to 180° (χ 0° to the right of the beam, 90° up), the cut regions, the q map in q_y–q_z and the cake. There is
no horizon, no Yoneda cut and no missing wedge. Auto chooses SAXS when no αi is known and either the file name names
a standard (AgBh, LaB₆, CeO₂) or the frame is small-angle and either shows at least three sharp rings about the beam
centre, each through at least 80 % of the directions the detector covers, or scatters below the beam about as
strongly as above it (at grazing incidence the sample shadows the lower half); the status line says so. An αi above 0
always means grazing incidence in Auto. When the detector hardly covers what lies below the beam, the frame does not
tell and Auto takes GISAXS: choose **SAXS** for a transmission frame of that kind (no notice then calls the mode
wrong). When you select **SAXS**, or Auto takes the frame for SAXS, **Run Automatic Analysis** runs the SAXS
procedure (section 5.5): it asks for no αi and never switches to a grazing-incidence procedure. Save the curves and
analysis record with **Export Curves**. If the frame is a grazing-incidence one after all, choose GISAXS or GIWAXS and
check αi. On a SAXS frame the controls of grazing incidence are greyed out, each tooltip saying why: the αi field,
**Keep entered αi**, the sample roll ψ, **Refraction in the film, αc** with **From composition…**, the footprint of
**Fit Peaks in a Window** and the halves of **Send to Fitting** (which sends I(q), as for GIWAXS). If Auto took a
grazing-incidence frame as SAXS, choose **GISAXS** or **GIWAXS** in the command bar, then enter αi.

The αi field shows the profile's αi until you type a value; a typed value is shown in orange and
kept until you right-click it ▸ **Back to Profile αi** (section 4.1).

Geometry — instrument profiles, finding a calibration, the beam centre and its dialogs — is
described in chapter 4. This chapter starts from a frame that has a geometry.

### 5.1 Opening data and the frame list

GIMaP reads CBF, TIFF and EDF frames, and NeXus/HDF5 files (`.nxs`, `.nx`, `.nx5`, `.h5`, `.hdf5`,
`.hdf`). Files that belong together are one *source*: the module files of one detector are stitched,
a master is read with its data files, and every frame of a multi-frame file is a frame of the series
(*NeXus and HDF5 files* below).

If a new frame cannot be read, the image and curves are cleared, and a warning beside the frame count
(which includes unreadable frames) names the failed selection. Often the file was still being written
or copied: select it again later, or another frame. Batch Export names skipped frames in its record.

**Side files (ALS 7.3.3).** Beside every EDF, beamline 7.3.3 writes a text file of the same name
(`<frame>.txt`) with the motors and counters of that exposure; the EDF header itself has no incidence angle and
no monitor. GIMaP reads from it the incidence angle αi (`Sample Alpha Stage`) and the counters `Izero`, `I1`,
`GiSAXS Beamstop Counter` and `Beam Current`, which the normalisation offers as monitors. The side file is one of
the frame's files: the JSON record lists it with its SHA-256, and a watched folder waits until it is complete too. A
`.txt` of the same name without the list of motors (`Motors: …`) is not read.

1. Open frames in one of these ways:
   - **Open…** in the command bar or **File ▸ Open Data…** (`Ctrl+O`), or the arrow of **Open…** ▸
     **Open Folder…** or **File ▸ Open Folder…** (`Ctrl+Shift+O`);
   - drop files or a folder anywhere on the window;
   - the Start page or **File ▸ Open Recent**.
2. Analyze opens at once and looks at the sources in the background (**Cancel Import** stops a slow
   import). A folder that holds no frames itself but has them one level down (one subfolder per
   detector) is opened one level down, and the status line says which subfolders.
3. For a source of several frames, the window **Import Frames** asks which frames to list, for each
   source on its own: **All Frames**, **Frame Range** (first **to** last, **every** n-th) or **Specific
   Frames** (frame numbers separated by commas, counted from 1, for example `1, 5, 20`). Only references
   are listed: a frame is read when you show it, so a stack of thousands of frames opens quickly.
4. The **Data** step names the source while the image loads, then its detector, frame size and
   frames. The curves appear without further clicks once the frame has a geometry. Without one, a
   banner above the image offers **Find Calibration Automatically**, **Load .poni…**, **Enter Geometry…**
   and **Calibrate…** (section 4.2).

**Frames listed already.** When you open or drop files or a folder while frames are listed, GIMaP asks
whether to **Replace** them or **Add to List**. Frames added must come from the same detector: when the
first new frame has another size than the frame shown, nothing is added and the status line says why
(*These frames are 981×1043 …; the frames listed are 2048×2048 …*). A list can still hold frames of the
same size taken with different set-ups: keep different calibrations or manually entered angles in
separate batches.

When replacing a sample, check the selected calibration, phases, hidden cuts and typed αi.
**Replace** keeps a manually selected profile and the angles typed for the sample (αi, ψ and the critical angle
of the Yoneda band). **Replace and reset** clears the listed `.poni` choice
without deleting the saved profile and checks for a calibration beside the new frame.
**Replace and reset** uses the new frame's incidence setting, hides the previous sample's phases,
forgets the window and halo of **Fit Peaks in a Window** and a Series **Time Step**, and shows all cuts and marks. The phases stay defined in
**Phases**; **Replace** keeps the window, named in the question. The question also names the masks, flat field
and dark frame in use: they belong to the detector and stay with either choice. When the frames opened are of
another size (another detector), they cannot fit and are taken out; a note names them, and **Mask & corrections**
loads the ones of the new detector.

**The frame list** (Data step) has one row per imported frame, whether it comes from a file of its own
or from a NeXus stack:

- Click a row to read and show that frame. `Page Up` / `Page Down`, or ‹ › in the command bar, step
  through the imported frames only.
- For a source of several frames a bar above the steps, **Frame [4] of 12**, chooses the frame
  (counted from 1). A frame that was not imported must first be added with **Choose Frames…**.
- **Choose Frames…** (under the list) changes the import selection later (**Keep Current Selection**
  leaves a source as it is). Build Map, Batch Export and Send Series to Fitting take the imported frames,
  then apply their own range, interval and sum. A sum never spans frames that were left out. Frame
  numbers, times and the files named in the records refer to the original source. Changing the selection
  clears the Series map and its batch-fit preview. A project keeps the selection.
- With several sources listed, select a single-frame source and click **Remove frame** above the list
  (the file stays on disk). A summed Series map is cleared, because its groups can change; build it
  again. For a multi-frame source, use **Choose Frames…** to select a subset.
- To take a source off the list, right-click one of its rows — **Remove Source from List**, **Show in
  Folder**, **Copy Path** — or select it and press `Delete` or `Backspace`. All its frames go; the files
  themselves are not touched. The remaining list is used for subsequent analyses and batch exports.
- **Clear** (or **Analyze ▸ Clear Frame List**) empties the list, and the Series map with it. It starts a new data
  set, often another sample: it forgets the αi typed for the frames and **Keep entered αi**, the sample roll, the
  critical angle entered for the Yoneda band, the background frame (a bare substrate or an empty cell belongs to one
  sample, αi and distance) and the sample's transmission T and thickness (**Normalisation**; a thickness that a
  standard calibration needs stays, and a notice says so), and turns the intensity corrections off. The geometry, the
  mask, the dark frame, the flat field, the exposure and monitor settings and the absolute-scale factor stay. A
  notice names what stayed and the αi that was cleared.
- **Data ▸ Sum 12 frames into one** (the number is the size of your selection of consecutive frames
  from one multi-frame source, up to 10,000) sums the selection from its first frame. **Data ▸ Sum last
  files…** sums the last few single-frame files of the list (consecutive, in one folder, with the same
  extension); repeat it when more files arrive. The group size then also applies to Series, Batch Export
  and watching; **Show individual frames** sets it back to one. When fewer frames are available than
  requested, the actual count is shown next to the file name.
- For a sum, **Raw sum** gives the largest pixel value before bad-pixel removal, masks and corrections,
  and its mean count rate over the total exposure (empty when a duration or its unit is missing).
  **Save raw sum as TIFF…** (in Data, or **Save ▾** above the image) writes the sum with a JSON record of
  its inputs and exposures; reopened, it shows as **Saved sum** with its frame count. For several groups
  use Batch Export (section 5.7).
- **Frames ▸ Sum** (folded under the list) adds consecutive frames for better statistics: the
  frame shown plus the next ones (the following files, or the following frames of a NeXus file).
  Batch Export and watching use the same group size. A change of folder ends a sum, even
  if the files have the same format. With three files per folder and Sum 4, two folders give
  two groups of three. A sum with fewer frames than asked for says why (*Showing 1 of 2 frames: the next
  listed file is in another folder …*). When a sum cannot be made (it would count a frame twice), the
  list says *Current frame not analysed*, the step says why, and **Show individual frames** shows the frame
  on its own.
- Above the list the Data step says what the source shown consists of (for example *11 module files ·
  240 frames · stitched*), how its frames are oriented, and — in the warning colour — what is missing
  from it. **File header** gives the energy, distance and exposure (in s) the file states.
- **F5** (**Analyze ▸ Repeat Analysis**), showing the frame again and watching read a frame again when
  its files have changed (name, time or size).


![Raw sum of 12 frames with different exposure times](manual_images/en/05_sum_detector.png)
*The maximum in the raw sum is 4,270. Over 15 s that pixel averages about 284.67 counts/s.*

**Watch** (next to **Clear**) watches a folder during a measurement: choose the folder, and it is
looked at as soon as the system reports a change in it, and at least every 2 s (on a network share that reports
nothing, every 2 s). New frames are listed and the newest is shown as soon as it is completely
written. While frames arrive faster than the frame on screen is analysed, the analysis of the next one waits for the
one under way, and the newest frame that arrived meanwhile is shown next: a new frame on screen after every analysis,
one at a time (the frames between are listed, and added to the map, but not shown). Press **Watch** again to stop.

- A file, or a set of module files, that grows frame by frame while the detector writes is followed,
  even when its size and timestamp stay the same. Files written recently or still held by their writer
  are checked at every look. Each look takes the frames that were there at the look before, so the
  newest frame, which may still be written, waits for the next look. A frame the writer has added to an HDF5
  stack but whose pixels are not in the file yet is not counted at all (reading it would give empty pixels). The Data step says *Still growing:
  frame N is the newest complete one*. A Series map or Batch Export started meanwhile takes only these
  frames. A program on the same Windows PC that writes the file with HDF5 file locking blocks reading:
  the file is listed as being written and read once it is closed.
- With **Export ▾ ▸ Export New Frames While Watching** ticked, each complete new frame is exported
  once (next to the data, in `gimap_analysis/`; with **Sum**, only complete groups). A set of module
  files is exported once it is whole: at once when it has as many module files as another set of the
  folder, otherwise after its files have stayed unchanged for about 10 s. A set with fewer module files
  than another set waits about 30 s and is then exported as it is (a detector may have had a module
  switched off). A module file that is missing or cannot be read is named in the status line, and the
  set waits until it is there.
- A Series map that is built already grows with the new frames, without a new **Build Map** (when
  export is on and there is no map yet, one is built with the chosen curve). Picking a row stops the map
  from following the newest frame; **Show the newest frame** under the Series options turns it back on.
- A file another program holds open is tried again at every look and said once in the status line; a
  source taken off the list comes back when it grows.

**Online mode** — the arrow of **Watch**:

- **Pause Watching** appears while watching a folder. It suspends checks for new files. When you untick it, everything written meanwhile is listed and reduced.
  Stopping the watch also ends a pause.
- **Settle Time**: **Two Looks (2 s)** (the default: a new file is read once it is the same at two looks), **5 s**,
  **10 s** or **30 s** — for a detector that pauses while it writes a file, so that a frame is never read
  half-written. With the default, an EDF file as long as its header announces (and, in a folder whose frames come
  with side files, with its own side file) is read at the first look: an ALS 7.3.3 frame is listed within a fraction
  of a second.
- **Add New Frames to the Series Map** (on by default): every complete new frame is reduced with the set-up on
  screen and its curve appended to the Series map (section 5.6), its traces and its timeline, also when no map was
  built and nothing is exported. A map started by the watch begins with the frame on screen when watching began.
  Only the curves are kept, never the frames: 1000 frames of 200 points take about 3 MB. A few new frames are
  reduced at a time — 2 to 4, by the number of processor cores, fewer when free memory is short — and the others
  wait in line in the order they were written; the frame on screen is not in this line. When frames arrive faster than
  they are reduced, the map falls behind and catches up when the detector pauses; the line above the map then says
  how many new frames are still to be added. Frames of a million pixels and more are reduced in worker processes at
  below-normal priority, as Batch Export does, so that the window, the looks at the folder and the map are not slowed
  by them; smaller frames are reduced in GIMaP itself. A Pilatus 2M frame takes about 0.13 s of one core.
- **Record Every Frame in the Results Database**: the curve of every frame appended to the map also goes into
  `gimap_analysis/gimap_series.sqlite` next to the data (about once a second), with its frame, file, time and the
  settings of the map, and so does every skipped file. Compare reads it (section 7.2), so a run can be compared
  again later without its frames.
- **Skipped Files…** opens the log of the files the watch could not take, with the time and the reason: held by
  the program writing it, a failed reduction, a frame without the curve of the map.
- **Fit New Frames in Fitting…** exports the frame on screen, switches **Export New Frames While Watching** on
  and opens `gimap_analysis/` in **Fitting ▸ In-situ series** with **Watch for new curves** ticked, and starts
  there once the curves are listed: every curve written so far and every new one is fitted from the result of the
  one before (section 6.5). It does not start while the model in Single analysis is still the starting guess; the
  status line then asks you to set the model up on a frame and press **Start**.

These choices are remembered between sessions. On a desktop computer, listing, reducing, appending and recording
a frame of 20,000 pixels takes about 60 ms (`tools/benchmarks/insitu_online.py`). With 50 000 frames in the folder,
a look at it takes the window about 0.02 s, the first after the watch starts about 0.15 s (the listing itself,
on the watch's own thread, about 2 s on a busy computer); while frames keep arriving, the folder is looked at again only after as long as the look before took,
so the watch takes at most half of the time.

**Rehearsing a run without beamtime** (source checkout). `tools/beamline_sim.py` writes a synthetic spray run as
ALS 7.3.3 writes it — Pilatus EDF frames with module gaps stored as 0 and `.txt` side files, 0.1 s frames during and
after each spray pulse, 1 s frames later, short looks at other incidence angles between pulses — and replays it into a
folder at the beamline's pace, with its geometry (`geometry.poni`) and with `spray_log.csv` growing as the pulses
happen:

```text
python tools/beamline_sim.py render --out D:/rehearsal/staged --pulses 3
python tools/beamline_sim.py replay --src D:/rehearsal/staged --dst D:/rehearsal/live
```

In Analyze, watch the `live` folder (with an instrument profile made from `geometry.poni`) and load
`spray_log.csv` as **Events File…** in the Series options. Or choose the `live` folder in **Labs ▸ 2D Prediction**
(section 11.1), with **Cellulose film** as the substrate (**Silicon** after `render --sample au10_si`): it finds the
geometry and the log itself. The run plays as at the beamline. The frames are a test
signal from a simple model, not a sample; a Pilatus 2M run of three pulses takes about 1.7 GB.

#### NeXus and HDF5 files

GIMaP decides what a source is from what the files hold; the file name is only a hint:

- **one frame per file** — each file is a frame; a folder of them is a series;
- **a series in one file** — a stack of frames (a grid of scan points × frames is read in storage
  order, and the Data step says so);
- **one file per detector module** (P03 Lambda 9M: `…_m01.nxs` … `…_m11.nxs`, each holding every
  frame) — one stitched frame per frame, named by the scan without `_m01`. Files form a set when they
  hold the same dataset and module size at different module positions. Files that are only named alike
  stay separate, and the Data step says why;
- **a master with its data files** (Eiger: `…_master.h5` with `…_data_000001.h5` …) — one source whose
  frames run through the data files.

HDF5 files without a detector image (model weights, result tables) are not listed from a folder.

**The image** is the dataset the file marks as its default plot, else the `data` of the detector, else
the best image-shaped dataset; masks, flat fields and dark frames are never taken for the image. A file
with several images shows one and names the others (the Format Converter and Geometry Calibration let
you choose).

**Orientation.** Files written by the Lambda server (P03) are stitched by module position, then transposed
and flipped (rotated by 90°); the Data step says *P03 Lambda: transposed and flipped*. Every other NeXus/HDF5
image is read as stored, row 0 on top, like a CBF or TIFF of the same detector (*Image as stored in the file*).

**Values.** Header values are read in their units — an exposure written in ms is shown in s, the energy
in eV or keV, the distance in mm or m. A value in a unit GIMaP does not know is left out.
The exposure comes from `count_time` or `exposure_time`; a frame period (`frame_time`) includes readout
and is not used as the exposure. A single time applies to all frames; a varying exposure needs one value
per frame, with its unit. **Data** and **Normalisation** flag an exposure count that does not fit the
sequence, and warn when a missing unit is taken as seconds.
The detector's `pixel_mask` is applied, and in unsigned integer data the largest value of the type means
“no data”.

**Missing parts are reported, never filled in**: a module file that is missing (that part of the detector
stays empty), module files with different numbers of frames (the frames every module has are used), a
data file that is missing (the frames after it cannot be read), a frame beyond the end (an error). A file
still being written is read as far as it is and read again when it changes; a file another program holds
cannot be read until it is closed; a file left open by a program that ended says so (`h5clear -s` on a copy
of it makes it readable). Files compressed with bitshuffle or LZ4 need the Python package `hdf5plugin` (in
`requirements.txt`).

### 5.2 Mask and corrections

The **Mask & corrections** step starts with what is left out. Its first card says how many pixels are left
out, and why: detector gaps and marked pixels, hot and dead pixels found in this frame, your masks, the
gap guard, the intensity range, the background, and how many pixels were filled from the mirror side.
**Leave out hot and dead pixels**, **Fill gaps from the mirror side (GIWAXS)**, **User mask** and **Show
Masked Pixels on the Image** follow. Below them are the folded sections that scale the intensities:
**Normalisation**, **Corrections** (dark frame, background, gap guard, intensity range), **Intensity
corrections (GIWAXS)** (with the Lorentz factor) and **Detector and curve errors**. When the intensities are
scaled, the step's line in the step list says so first (*intensity × 1.25*, *Lorentz factor*).
For your masks (loaded and drawn together) the step gives the pixels they add beyond those the detector
and the bad-pixel checks already leave out; the analysis record keeps both counts. A mask that covers only
pixels already left out (detector gaps or flagged pixels) is said to change nothing, in the card and in the
step list (*Mask changes nothing*).

![The Mask & corrections step](manual_images/en/05_mask_step.png)

*On the public Xeuss frame with its mask file, the mask covers only the detector's gaps: the card says that it changes nothing.*

**Show Masked Pixels on the Image** marks them on the detector image: red = left out, amber
circles = hot or dead pixels, cyan = filled from the mirror side (used in the curves).

**Which pixels count as data.** On an integer counting detector, negative values are gap codes
and are left out. Some files (ALS 7.3.3 EDF frames) store the module gaps of a Pilatus as 0: on an integer frame of
a Pilatus 300K, 300K-W, 1M, 2M or 6M size, a gap band of the module layout that holds nothing above 0 is left out
too, and the JSON record says how many pixels (`module_gaps_left_out`). A zero inside a module is a measured zero
and is kept. On a floating-point frame (dark- or background-subtracted) negative values are
data and are kept.

**Bad pixels** — **Leave out hot and dead pixels** (on by default, remembered). In every frame
GIMaP leaves out isolated hot pixels, dead pixels (counting detectors only) and scattered bright
pixels along a defective detector row or column; the criteria are in
[Physics and Methods, section 4.4](Physics_Manual.md#44-bad-pixels-found-in-the-frame). Anything wider
than one pixel — a Bragg spot, a streak, the beam-stop edge, a Yoneda band — is kept, and whole rows
or columns are never removed. The numbers go into the export record (`bad_pixels_left_out`). Turn the
option off to put these pixels back into the curves.

**User mask**

Choose a tool under **User mask**. **Exclude pixels** adds the selected area to the mask.
**Include pixels** restores that area wherever the detector and other corrections allow it.

| To select | What to do |
|---|---|
| The beam stop and its holder | Choose **Find beam stop** (the first tool) and press **Preview mask**. GIMaP traces the dark area at the beam centre with a 2 px margin and shows it in red (in GISAXS and GIWAXS only above the sample horizon, and only an area about as dark as the sample's shadow below it: weak scattering is not taken for a stop); **Darker than** shows the threshold it used, in the frame's units. Check the red area and press **Apply mask edit**: the stop becomes one polygon in the list, the same pixels in every frame. If the area is too large (the status line says so above 15 % of the detector) or too small, change **Darker than** and preview again; empty the field (it then reads **Suggested**) to find the threshold anew. In transmission a holder of thin wires is traced too, from the stop towards the detector edge, and the status line says how many thin dark lines it added; the lit area between two wires stays unmasked. A holder that crosses a module gap or fades into a weak far field ends there: add the rest with **Polygon**. Run Automatic Analysis of a SAXS frame does this step by itself when the mask is empty (section 5.5). While no user mask is set, GIMaP looks for this dark area by itself, once per folder and detector set-up (in GISAXS and GIWAXS once αi is known, since αi places the horizon): when it finds one, the Mask step reads *Beam stop not masked?* instead of ✓, and a line in the step offers **Preview beam stop**, which does the same as Find beam stop; nothing is masked until you press **Apply mask edit**. The record and the Methods paragraph name the polygon as the beam stop's traced shadow, not as a mask you drew. |
| A shadow at the edge of the detector | In transmission GIMaP also looks for a large dark region at the edge of the detector, away from the beam, in rings that are lit elsewhere: the shadow of a flight tube, a window frame or a slit. When it finds one that is not masked, the Mask step reads *Shadow at the edge?* instead of ✓, and a line in the step says how much of the detector it covers and from which q on it pulls I(q) down. **Preview shadow** shows its outline in red, a few pixels larger than the dark region; press **Apply mask edit** to mask it, or **Cancel** when the region belongs to the sample's pattern. Of two shaded regions the larger comes first; once it is masked, the line names the other. The check runs again after each mask edit and masks nothing by itself. The record and the Methods paragraph name the polygon as the traced shadow at the edge of the detector. |
| Rectangle or ellipse | Press **Draw** and click opposite corners of its bounding box. |
| Polygon | Press **Draw** and click the vertices. Double-click or press `Enter` to close, `Backspace` to remove a vertex, or `Esc` to cancel. |
| Circle or annulus | Press **Draw** and click the centre. For a circle, click the rim. For an annulus, click the inner rim, then the outer rim. |
| Freehand stroke | Choose **Brush** or **Eraser**, set **Radius** in pixels, press **Draw** and drag. The eraser restores pixels from earlier edits. |
| Ring about the direct beam | Choose **Beam-centred q annulus** and enter **Inner q** and **Outer q** in Å⁻¹. This uses the current detector geometry. |

Drawing previews the total number of pixels in the user mask. Press **Apply mask edit** to use it
in all curves. Excluding a rectangle or polygon applies it as soon as you finish drawing.

For a q annulus or a value rule, press **Preview mask**, check the total and press **Apply mask edit**.
**Above threshold** and **Below threshold** act on raw values. For a relative threshold, tick
**Multiple of the median** and enter the multiplier. The median uses the remaining valid pixels.
**Saturated pixels** includes the threshold itself: enter the saturation level for the exposure.
**Negative pixels** selects values below zero. With frame summing on, these rules compare the sum.

**Grow mask** and **Shrink mask** expand and erode the current user mask by a circular radius in pixels.
**Invert mask** swaps masked and unmasked pixels. Edits run in list order. **Remove Selected** or
`Delete` removes one edit. **Clear Masks** leaves zero pixels in the user mask. Edit ▸ **Undo** and
**Redo** work for drawing, rules, loading, removal and clearing.

**Save…** writes a GIMaP `.json` recipe that repeats the edits on each frame; keep any mask images the
recipe references. To save the resulting user mask of this frame instead, choose EDF, TIFF, NumPy
(`.npy`) or Fit2D (`.msk`). The image stores 0 for unmasked and 1 for masked. Detector gaps and
automatic bad-pixel exclusions are tracked separately. A record beside it (for example
`masks.edf.json`) gives the frame, geometry, settings and mask sources. **Load…** accepts these
recipes, older rectangle/polygon JSON files and mask images of the same shape as the frame.
As in pyFAI, any non-zero image pixel is masked. See Physics and Methods, section 4.5.
When the frame's folder holds a mask file that is not loaded (a name containing “mask”, in one of these
formats), the step names it under **User mask** with a **Load** link; it is loaded only from that link
or from **Load…**. While no user mask is loaded, the Mask entry of the step list shows **!** and the
file's name first (*Mask not loaded: mask.edf beside the frame*).

**Fill gaps from the mirror side (GIWAXS)** is off by default. Use it for a sample whose scattering
is symmetric in ±q∥. Each gap pixel takes its intensity from the opposite in-plane angle at the same
exit angle; on a tilted detector this partner can lie in another row. All pixels used in the
interpolation must be measured. The missing wedge stays empty. The export records the
number of filled pixels. Curves using mirror filling use pixel scatter for their error bars. The orientation
curve uses measured pixels and their own uncertainties (sections 5.4–5.5).

Measured data can fill the gaps instead: frames of the same sample taken with the detector moved by a few
millimetres. **Analyze ▸ Combine Detector Positions…** puts them on the pixel grid of the frame shown (the Mask step
points to it when the gaps leave out more than 1 % of the detector). **Add
Frames…** reads them. The list gives each frame's exposure time (*t = 2 s*; *t = ?* when its header has none) and a
mark: ✓ the overlap agrees, ! a point to read, ✗ not combined, … still being checked. The box under the list is about
the selected frame and names it. The shift of each (**Δrow**, **Δcol**, in pixels) is found from its overlap with the
frame shown; a shift can also be typed, and one the overlap
puts elsewhere is said. A regular pattern (a lattice of spots, fringes) matches at every period: the smallest move is
taken, and the line names the other shift at which the pattern repeats. The line under the shift says whether the
overlap agrees: the same intensity at the same dose and the same pattern (*Overlap: 1.01× the intensity of the frame
on screen, the same pattern (…)*). A frame much brighter or fainter, or with another pattern (a moved sample, beam
damage, another αi or a wrong shift), is marked ✗ and not combined until that is resolved; a smaller difference is
marked !. For a frame of the wrong intensity the line names the usual causes (a wrong exposure or monitor in a
header, an attenuator, a change of the beam) and says whether the pattern is the same; when the other frames fill
the gaps, leave it out with **Remove**. A frame taken out is named in the JSON record with what its check said.
**Scale this frame to the overlap** matches a frame without a usable exposure time or monitor; it needs
bright pixels in common. **Gap guard of the frames** leaves out the pixels next to each frame's module gaps and bad
pixels on its own grid, before the shift (it starts at the **Gap guard** of Corrections; changed here, it is used for
this combination only, and the overlaps are checked again with it). The line beside it counts the pixels no frame covers once combined. A shift smaller than a gap
widened by the guard on both sides leaves the middle of that gap empty; the line then names the largest guard that
fills it (*… with a guard of 1 px: 1650 px (0.17 %)*). A smaller guard keeps pixels nearer the module edges: look
for spikes at the gaps in the cuts. **Combine and Open…** writes `<frame>_positions<N>.tif` (N: the detector
positions; frames taken at one position count once), its counting error `_sigma.tif` and a JSON record into a folder
you choose, and opens the combined frame; the message says how many pixels no frame covers. The combined frame keeps
the calibration of the frame shown and the αi typed for it. A calibration chosen for the data (**Load .poni…**,
**Choose calibration…**) is used for a folder inside the data folder (such as `gimap_analysis`) too; in any other
folder, and for a `.poni` beside the frame wherever the combined frame goes, the calibration is placed beside the
combined frame as `<frame>_positions<N>.poni`. A message that stays until closed says what was kept. With
**Error model** Automatic its curves take their error bars from `_sigma.tif`, except when a dark or background frame
is subtracted or the frame is mirror-filled. The Data step says so (*Combined frame · 2 detector positions · record
…*, with the gap guard and the pixels no frame covers), and gives the exposure of the frame shown, the dose its
counts are at, with the time measured in all (*exposure 1 s (the counts are at this dose; 3 s measured in all)*).
Where a cut of the combined frame still has no points, the Cuts step names the range (*No points in I(qy) at qy
(Å⁻¹) …: the mask, or pixels no frame of the combination covers*): a smaller gap guard may fill it. The CSV header and `_analysis.json` name the frames with their
shifts, a frame scaled to the overlap with its factor, the gap guard and the pixels no frame covers; **Copy Methods
Text** gives the frames, positions, shifts, guard and scaling, and error bars from the counting statistics. The
combined frame is not guarded again when it is analysed (the Mask step says so). A sum of a combined frame and a
frame it holds, or of two combined frames that hold the same frame, is refused, and so is combining them: it would
count that frame twice. Shifts are applied in whole pixels; a fraction above
0.25 px is shown with the q offset it causes. Each frame's own bad pixels are removed on its own grid before the
shift; masks apply to the combined frame. The dark frame and the flat field must be off,
as they move with the detector. A frame at another detector position, analysed on its own, needs its own beam centre:
the calibration of the frame shown does not fit it. Opened with that beam centre (in the session of the combination,
or after the combined frame was opened), its Geometry step says so and gives its own beam centre (x − Δcol,
y − Δrow); **Use This Frame's Beam Centre** sets it. The other way round, a beam centre set by hand for a moved
frame is named on the frame shown and on the combined frame (*Beam centre of … in use (detector moved)*), with the
same button for theirs. Method and thresholds: *Physics and Methods* 4.13.

Under **Corrections**, choose a beam-off **Dark frame** `K` and a background frame `B` from the same detector.
Set **Dark scale** for the sample and **Scale** for the background. **Auto** beside **Scale** scales the background
by each frame's dose: the ratio of the exposure times, or of the monitor chosen under **Normalisation** (times the
exposure ratio when the exposure is divided out too). Each frame of a Series or Batch Export gets its own ratio.
Scale then shows, greyed out, the ratio used for the frame shown, and the line under it where the ratio came from;
or which header value is missing, and the entered Scale is used (untick Auto to change it). For a frame in
transmission (**SAXS** mode), Auto also multiplies by T / T_B: **Transmission T** under **Normalisation** is the
sample's (in its cell), **Background transmission T_B** below Scale is the background measurement's (1 for air or the
empty beam, else the empty cell's or the cell with the buffer), both against the empty beam. Without one of them, with
Auto or the untouched Scale 1, the Mask step asks for it; without a dose ratio in the headers it asks for Scale =
dose ratio × T / T_B. In grazing incidence T and T_B are not used: no constant scale is exact under a film. When a
curve along q lies below zero after the background (5 points in a row below −3σ), the Mask step names the q range
and what to check: the scale, and whether the background was measured like the frame; particles in a solvent can
leave a small negative constant at high q, which is real.
While Scale is the untouched 1 and the headers give another ratio (by more than 2 %), the Mask step
asks to look at it, for example "The background frame was measured with 10 s, this frame with 30 s: Scale 1
subtracts 33 % of the background this frame holds"; **Use the exposure ratio** in that line ticks Auto. An entered
scale other than 1 is kept, with the ratio shown beside it. A Series map over frames of different exposure times
says so as well. [Physics and Methods 4.6](Physics_Manual.md#46-background-subtraction) For a raw background,
**Dark scale for background** uses the background-to-dark exposure ratio, or the sample dark scale if either header
lacks an exposure; clear **Auto** to enter another ratio. Select **Background is already dark-subtracted** for a processed
background. For NeXus, choose the frame number. You can also set a valid raw intensity range (**Min** / **Max**)
and the **Gap guard** (default 3 px; 0–20 px, remembered), which also leaves out pixels this close to gaps and bad
pixels. The Mask step says when it is off or not 3 px, since it is kept between sessions. **Refraction in the film, αc** computes q_z inside a film of that critical angle (q∥ does not change;
pixels below αc are left out of the q maps and of the cuts in q_z). It is off by default; Physics and Methods 2.6.
**From composition…** beside it computes αc from the film's chemical formula and mass density at the wavelength of the
frame and ticks the option (Physics and Methods 9.17). Formulas with S, F, Cl or P (thiophene polymers, fluorinated
or chlorinated molecules) are accepted; heavier elements outside GIMaP's table (Br, Cs, Sn, …) are named, and αc is
then typed. **Material** fills the formula and bulk density of a common
film material (polystyrene, PMMA, cellulose, Kapton, SiO₂, Si, Au); lower the density for a porous or spin-coated
film. For a blend or a block copolymer, tick **Mix with a second material**, choose the **Second material** and give
the **Volume fraction of the first material** (0.7 for 70 vol%): δ and β of the two are weighted by volume, and αc follows from
the mixture's δ. With a phase from a CIF shown in **Phases**, **From** offers it too: its
CIF gives the composition and the density of the crystal, so a porous or mixed film has a smaller αc than it gives.
The export record says where αc came from (`corrections.critical_angle_source`: entered here, computed from a
composition or a CIF, given to the automatic analysis, or read from a settings file), and the Methods paragraph names
it without file names. The field starts at 0.15°, a value of no particular film: ticked without a value typed or
computed, a warning says so, the record reads *the field's default, not entered*, and Run Automatic Analysis lists it
under **To check**.

For a **Flat field**, choose a uniform exposure `D_ff` of the sample detector's shape (the first image of a detector file, or a NumPy `.npy` array). The flat field is off by default. With a dark loaded, the flat uses the flat-to-dark exposure ratio, or the sample dark scale if an exposure is missing. Select **Flat is already dark-subtracted** for a processed flat. The response `F_ff` has mean one over kept pixels. **Flat-field threshold** excludes pixels at or below the chosen response (default 0.05). The status line gives the mean and the number excluded. For propagated uncertainties, supply the flat in raw counts or ADU. Batch Export, series and the folder watch use these settings. The JSON record includes dark scales, threshold, file digests and the error model used. A combined batch record gives the model of each frame in `frame_error_models`. [Physics and Methods 4.10](Physics_Manual.md#410-flat-field-detector-response)

Open **Detector and curve errors**. Clear **Use instrument profile settings** to edit **Counts per ADU (gain)**, **Offset (ADU)** and **Error model**. Raw intensity becomes `gain × (ADU − offset)`. **Automatic** chooses from the storage type and corrections. For integer CCD data and counts corrected inside the detector, choose the model yourself: **Poisson**, **Scatter of the pixels**, or **Given σ frame**. A σ frame gives each sample pixel's standard deviation in its input units. Use **Save detector settings to profile** to reuse these choices with that instrument. If a neighbouring `.poni` file supplies the geometry, select the saved instrument profile to use its detector settings.

By default, scatter errors for bins with fewer than ten pixels use a variance fitted across the curve. Where this fit predicts zero or negative variance, the measured pixel scatter there sets a lower limit, so those bins stay usable for orientation analysis when they have measurable scatter. For low-count Poisson data, switch **Poisson variance** from **Observed intensity** to **Smoothed intensity** to estimate counting noise from neighbouring points. Curve intensities keep their measured values. Exports carry the chosen σ, and Fitting has its own weighting options. [Physics and Methods 6.4](Physics_Manual.md#64-curve-error-models)

![Detector and curve errors](manual_images/en/detector_errors.png)

The order is fixed: invalid detector pixels → hot and dead pixels → masks → dark frame → background → pixels the
flat field leaves out → gap guard → intensity range (on the values as measured) → division by the flat field →
mirror fill → intensity corrections → normalisation. On a rotated detector the angle-dependent corrections are applied to the measured mirror partners before interpolation. Curves, q map, cake and exports all use the corrected frame.

**Normalisation** (folded, every term off by default; GISAXS and GIWAXS). Its first line says which header
values the frame shown offers (*In the file header: exposure 20 s; Monitor = 5000*). After every other correction
each frame is multiplied by **A_abs / (t_exp · M · T · d)**:

| Term | Enter |
|---|---|
| **Exposure t_exp** | *From the file header* (the exposure time the file states; of a sum of frames, their sum) or *Typed* (s, per frame: a sum of N frames is divided by N times it) |
| **Monitor M** | a monitor of the header (*Header: I0 = …*: EDF keywords, the `Flux` of a Pilatus CBF, a NeXus `NXmonitor`, the counters of a 7.3.3 side file such as `Izero`; of a sum of frames, their sum, or with **Exposure t_exp** on as well their mean weighted by the exposures, since the monitor is then a rate), *Typed*, or *Log: …* — a column of the run's log chosen in the Series tab (**Divide frames by**, section 5.6), which the last item *From the run's log (Series)…* opens; *Off* here turns it off |
| **Transmission T** | 0 < T ≤ 1 |
| **Thickness d** | mm |
| **Absolute scale A_abs** | a factor from a glassy-carbon or water measurement in the same set-up |

The line under the fields says by what the frame was multiplied, each term with its source, and the unit of the
intensity, which the plots, the CSV column and the fit input then carry (*counts/(pixel·s·monitor)*). The error
bars are multiplied by the same factor; photon counts keep their Poisson errors. A frame whose header lacks the
value chosen is not analysed, and the status line says why. The JSON record (`normalisation`) and every curve file
(`# intensity: …` line) state the factor and each term with its source; the settings file keeps the choice
([Physics and Methods 4.12](Physics_Manual.md#412-normalisation-exposure-monitor-transmission-thickness-absolute-scale)).

**Calibrating with a secondary standard**

1. Measure the standard in transmission with the same instrument set-up as the sample. Choose the instrument profile
   in Analyze or open a frame with geometry. Open **Analyze ▸ Absolute Scale from a Standard…**.
2. Choose the standard's detector file and frame number, or a reduced radial curve containing q, I and optionally σ.
   For a frame, check the current mask, dark, flat field and background first. Use the appropriate empty-cell or
   empty-beam subtraction. For a curve, supply corrected intensity before frame normalisation. Enter the standard's
   exposure, monitor, transmission and thickness in mm. Use 1 for an unused exposure, monitor or transmission term.
3. Choose **Water** and its measured temperature, or **Reference curve file** and your reference table (for example,
   your SRM 3600 certificate). Supply q, differential scattering cross section in cm⁻¹ and pointwise standard
   uncertainty in cm⁻¹. Select the q unit for each file independently. Enter any shared **one-standard-deviation**
   scale uncertainty once as a percentage. Use zero for a component with no supplied uncertainty.
4. Leave both q limits blank for the overlap, or enter a range in Å⁻¹. For water, select its flat SAXS plateau.
   Click **Fit Scale**. Inspect the overlay and the residual (scaled measurement minus reference). A trend in the
   residual points to a background mismatch or an unsuitable q range.
5. Enter the **sample** thickness in mm and click **Apply Scale**. GIMaP converts both thicknesses to cm and saves
   A_abs, its standard uncertainty, source and UTC date in the instrument profile. Set the sample's own exposure,
   monitor and transmission under **Mask & Corrections ▸ Normalisation**, using the same monitor convention as for
   the standard. For a later sample, **Use Saved Scale** reuses the profile calibration with its new thickness.
   After a change in detector distance, pixel size, tilt or wavelength, calibrate again for the new set-up.

The curve CSV labels intensity in `cm^-1`. In the frame JSON, `normalisation.standard_calibration` identifies the
standard measurement, the reference, the fitted q range and A_abs ± σ_A_abs. σ_A_abs is common to the whole curve. The
pointwise σ column gives the statistical uncertainty of each reduced point. For a combined batch table,
each entry in `frame_normalisations` links its sample terms to the standard in the batch JSON.
A later series normalisation to a target peak height gives relative intensities.

![Fit and residuals for a synthetic standard](manual_images/en/absolute_scale.png)

**Intensity corrections (GIWAXS)**. The frame corrections are off by default. Their factors change intensities
at fixed q. Ring orientation has its own polarisation and exit-angle settings.

Peak positions, widths and the orientation f do not need these corrections; comparing peak areas far apart in q, or
in-plane with out-of-plane, does. When solid angle or polarisation is off and would change the curves by 10 % or more,
the Mask step says by how much (for example *not corrected (up to 71 %)* in its header), and the link
**turn them on** ticks only the ones that are off. Polarisation takes the factor the wavelength suggests (0.99, or 0
at a laboratory Kα line); a notice names it. Series ▸ **Ratio of two peak areas (A / B)** says the same under its
sentence: the ratio itself would change, its change from frame to frame would not. A frame of another source follows:
a proposed 0.99 becomes 0 for a frame at a laboratory Kα line and back, with a notice; a factor you typed stays.
**Clear** in the step Data turns all of these corrections off again, with the film's refraction.
[Physics and Methods 5.1](Physics_Manual.md#51-definition)

| Correction | Enter |
|---|---|
| **Solid angle of each pixel (cos³2θ)** | — |
| **Polarisation, factor** | f (proposed 0.99, or 0 at a laboratory Kα wavelength): 0.95–0.99 at a synchrotron (horizontal), 0 for an unpolarised laboratory source, −1 vertical |
| **Absorption in the film** | Select a **Film model**. For refracted waves use **Enter δ and β** or **Film CIF**; with **Enter δ and β**, **From composition…** fills δ and β from the film's formula and density (only δ when an element has no absorption factor in GIMaP's table, such as S: then type β). Clear **Thick film limit** to enter a measured **Thickness** in nm. **Thickness** and **Attenuation length** start as *required*: the correction applies once they are entered, and the line under the fields says what it still waits for. |
| **Lorentz factor for peak areas** | **Incidence-plane half-width** in horizontal detector pixels (default 2) |

Near the horizon, use **Choose CIF…** to supply the film composition, or enter δ and β at the frame wavelength in units of 10⁻⁶. Both choices account for the shallow
penetration of an evanescent wave below the critical angle. If only an attenuation length is known, use
**Attenuation length** with the film thickness and the tabulated length 1/µ in µm. This geometrical
approximation holds when both incident and exit angles are well above the critical angle.
All three choices exclude pixels at or below the horizon. The correction changes intensities at fixed q
and propagates to their errors. The frame JSON records the formula and parameters in `intensity_corrections`.
[Physics and Methods, chapter 5](Physics_Manual.md#5-intensity-corrections-for-giwaxs)

![Film intensity correction with a measured thickness and optical constants](manual_images/en/film_absorption.png)

Select **Lorentz factor for peak areas** to compare integrated crystalline intensities of a fibre texture. The map
uses the GIXSGUI weight cos αi |q_y|/k. The radial curve sums these weighted pixels in each q bin, and the peak
table uses that curve. To compare fitted areas from different uniform q grids as total weighted counts, divide each area by its q-bin width. The exclusion band follows the whole plane of incidence. A half-width of two excludes
pixels with |q_y|/k below twice the horizontal pixel size divided by the detector distance. [Physics and Methods 5.6](Physics_Manual.md#56-lorentz-factor-of-a-fibre-texture)

The ring profile I(χ) always uses pixel means before Lorentz weighting. **When off, still correct ring profiles I(χ)**,
under **Polarisation, factor**, applies, when the frame polarisation is off, the parameter of the source the wavelength indicates: 0 (unpolarised)
for a laboratory Kα line such as Cu Kα 1.54 Å, else 0.99 (a horizontally polarised synchrotron beam). The report
names the parameter and the source it assumed; while the frame polarisation is off, its field shows this parameter.
For a crystal monochromator or a synchrotron tuned to a Kα energy,
set the frame parameter to match your source; clear the ring option to leave polarisation off when it is off for
the frame. On a tilted detector (a `.poni` with rot1 or rot2) the ring profile also divides out how the pixel
solid angle changes around the ring, unless **Solid angle of each pixel (cos³2θ)** is ticked; the report says so.
**Orientation minimum αf** excludes pixels by their exit angle. **Automatic** uses twice the film critical
angle when supplied, otherwise twice the incidence angle, but not less than twice the critical angle of the least dense
common films (0.10° per Å of wavelength; 0.21° at 12 keV), where the Yoneda band can raise the in-plane part of a ring.
Enter a threshold in degrees to override it.
**Correct I(χ) for how each bin samples the ring** (on by default) divides each χ bin of a narrow ring by how its
pixels sample the ring across q, so that bins at a detector edge or gap compare with the others (Physics and
Methods 7.7); off, each bin is the plain mean of its pixels.

The command-line equivalent is `--orientation-min-exit-deg` in degrees.

### 5.3 Cuts

The **Cuts** step holds the cut positions. **Auto Cuts** returns to the automatic positions.

#### GISAXS: horizontal and vertical cut

GIMaP finds the Yoneda band (the brightest row between the sample horizon and an exit angle of
1.5°, measured beside the specular rod) and takes:

- the **horizontal cut** I(qy) in a band 5 px high at the Yoneda row (orange on the image);
- the **vertical cut** I(qz) in a band nominally 10 px wide. Its inner edge clears the projected specular rod by 15 columns when possible: Analyze tries the right side first, then the left. If neither side fits, it uses the side with more room and warns. For a broad rod, move the cut further out.

If no Yoneda band is found, the horizontal cut sits just above the horizon and the step says so —
check αi. To move a cut, drag the orange band on the image (its edges change its height), or
double-click a column to move the vertical cut. The step says whether the cut is at the Yoneda
band, set by hand, or above the horizon. Without αi (0° used) the band is named without its exit angle
(*at the Yoneda band (αf needs αi)*): the band lies αi + αc above the direct beam, and its exit angle
αf (= αc, from the sample horizon) needs αi to place the horizon.

**The specular reflection in the cut.** With αi close to the film's critical angle the reflected beam (αf = αi,
qy = 0) lies in the Yoneda band, and the horizontal cut holds it at qy = 0 unless a beam stop covers it. The Cuts step
and the status line then say *The horizontal cut crosses the specular reflection (αf = αi = 0.2°): the peak at qy = 0
includes the reflected beam, not lateral structure.* **Mask it** adds an ellipse of the spot's size to the user mask
(listed in the Mask step, where you can remove it) and analyses the frame again. A mask holds for every frame: for a
run at several αi, mask the beam-stop region or move the cut away from the spot instead. The criteria are in
[Physics and Methods, section 8.7](Physics_Manual.md#87-the-specular-reflection-in-the-horizontal-cut).

**Two Yoneda bands.** A film on a substrate can show two bands, one at the critical angle of each. The automatic
cut takes the brighter; when a second band stands out clearly, a line under the cut positions names both exit angles
and which one is cut, with a link such as **Cut at 0.121°** that moves the horizontal cut onto the other band (its
height unchanged). Structures inside a film scatter most at the film's band. The lower band belongs to the layer of
lower electron density: a polymer or hybrid film on silicon, or the substrate under a dense film (a perovskite, a
metal) on glass. Particles some 15 nm tall or more on a substrate can also give a maximum below the substrate's
band (an interference of the scattering paths), and the line names that reading too: without a film, keep the cut on
the brighter band. **Auto Cuts** goes back to the brighter band. Thickness fringes give no such line (*Physics and
Methods* 6.7).

**Halves of the horizontal cut.** qy is signed: the two sides of the beam are two measurements of
the same structure. Choose which the curve for Fitting uses:

| Choice | Curve for Fitting |
|---|---|
| **Both halves on \|qy\| (two colours)** | both halves, folded onto \|qy\| |
| **Mean of both halves** | the average of the two |
| **qy < 0 half** / **qy > 0 half** | one side only |

The same choice is in **Send to Fitting ▾** (under *Curve sent: halves of the horizontal cut*; the status line
then says what is sent) and in **Tools ▸ Settings… ▸ Analyze**. **Make Left and Right
Symmetric** moves the beam-centre column onto the symmetry axis of the cut (only x changes;
section 4.6 describes how).

#### GISAXS: cuts of your own

Under the halves is the **List of cuts**. The first row is the **Horizontal cut** sent to Fitting.
It is called **Yoneda cut** when placed automatically at the Yoneda band. The second row is the **Vertical cut**.
After moving a band, look for **Manual I(qy)** or **Manual I(qz)** and check the inclusive row or column
numbers above the plot.

**Set horizontal cut rows…** (at zero sample roll) takes the first and last detector rows, counted from
zero: rows 602 to 611 are 10 rows, y = 607 ± 5 in **Pixels (px)**. The plotted curve, its CSV and the fit
input use the same rows. **To fit a fixed qz interval**, select the first row, choose **q (Å⁻¹)** and type
the centre and half width (0.050 ± 0.001 Å⁻¹ for 0.049–0.051 Å⁻¹), or edit αf: the cut then takes the
valid pixel centres inside the interval above the sample horizon, and the step shows the qz limits, the
pixel count and the rows they span (the band can curve across the image). Editing **Pixels (px)** or
using **Set horizontal cut rows…** switches back to detector rows.

![Choose the detector rows for the horizontal cut](manual_images/en/06c_fitting_rows.png)

You can add as many named cuts as you need.

- **Add ▾** — a horizontal band (I(qy)), a vertical band (I(qz)), a box (I(qy) or I(qz)), a sector (I(qyz) in one
  direction from the direct beam) or a line in any direction (I(s) along it). A new cut starts where it is easy to
  see and is selected, so you can type its position at once.
- **Draw on the image or the q map** — Horizontal, Vertical and Sector take one click, Box two opposite corners, Line
  its two ends. Esc cancels.
- The editor under the table sets the position: centre ± half width of a band, from–to of a box (and whether it is
  cut along qy or qz), χ ± half width and the q range of a sector, the start and end points and the half width of a
  line. The list beside **Add** chooses the unit: **q (Å⁻¹)**, **Angles (°)** (the exit angles: αf of qz, 2θf of
  qy on the sample horizon) or **Pixels (px)** (rows on the beam-centre column, columns along the calculated horizon). The line
  under the editor gives the position in the other two units.
- Tick a row to show or hide its curve and outline. Double-click a name to rename it. **Duplicate** copies the
  selected cut (of an automatic cut: a band of your own at the same q, to move elsewhere). **Remove** deletes it;
  Ctrl+Z brings it back. Dragging the orange detector band sets its rows. **Auto Cuts**
  returns the automatic cuts to their places and keeps yours.

![GISAXS cuts on the q map](manual_images/en/06b_gisaxs_cuts.png)

*The Yoneda cut, a band at the specular reflection, a vertical band at a Bragg rod, a sector and a line, each in its
own colour in the table, on the q map and in the plots; the band selected is typed in exit angles.*

A cut has one colour everywhere: its row, its curve, its outline on the detector and on the q map, and its pixels
under **Sources**. Horizontal bands and boxes along qy are in the upper plot with the Yoneda cut, vertical bands and
boxes along qz in the lower plot; when there are sectors or lines, the list above the lower plot shows them. On the
q map you can drag and resize bands and boxes. A pixel belongs to a cut when the q of its centre lies inside (whole
pixels; only those above the horizon), so on the detector a band of constant qz curves slightly.

Cuts are kept in q: they hold for every frame of the same set-up, also in Batch Export and series maps, and **Save
Settings…** saves them. When a frame of another detector or geometry comes (detector, frame size, pixel size,
distance, wavelength, beam centre or tilt), the Cuts step asks: **Keep Cuts** or **Remove Cuts**; until you choose,
the cuts are applied at the same q. Each exported cut states its definition in q — and in αf or 2θf — in the
`# region:` line of its CSV and in `_analysis.json`; the automatic cuts add the qz and αf (qy and 2θf) of their band
edges. The region's `rows` and `columns` are the edges of its pixels (*[787, 792]*); the `# pixels:` line under it
counts them as the window does, both ends included (*rows 787-791*).

#### SAXS in transmission

**Full ring** takes all valid azimuths. To compare horizontal scattering, enter a half angle
in **Horizontal ±** (0.5° to 89.9°) and select **Add left + right**: two regions that reach that far
above and below the beam on each side (at ±12°, **Left** covers 168° ≤ |χ| ≤ 180° and **Right**
|χ| ≤ 12°), each with a radial curve and a folded azimuthal curve. **Export Curves** saves both sides,
hidden regions included. Check how far the detector reaches on each side before comparing the curves.

![Separate left and right horizontal cuts](manual_images/en/06d_transmission.png)

For a signed sector, draw on the Cake view. **Both sides (±χ)** folds above and below the horizontal.
The angle is measured from the right, with positive angles upwards. Transmission regions saved with
their angle convention are inactive in GIWAXS.

#### GIWAXS: regions, Ring / Sector / Spot

A GIWAXS frame gives I(q) in the upper plot and I(χ) in the lower plot. χ = 0° is the surface
normal and ±90° the sample plane.

![GIWAXS cuts on the Cake view](manual_images/en/06_cuts_cake.png)

*Each region has its own colour, the same in the list, on the q map, on the Cake view and in the plots.*

Three views above the image:

- **Detector** — the frame as measured, in pixels;
- **q map** — the intensity regridded onto q∥ (qr) and qz. The grid is never finer than the detector
  samples q (at most 800 × 800 cells for GIWAXS, 600 × 600 for GISAXS), so the cells of the measured
  region hold a pixel; what stays blank was not measured (gaps, the mask, the missing wedge). The view
  opens on the measured cells;
- **Cake** — unwrapped onto χ against q: a ring is a vertical line, a region a rectangle.

Open **Save ▾** above the image. **View as Figure…** saves the view with its colour bar.
On a single detector frame, choose **Convert original frame…** to save the source pixels (§9.1).
On a q map or cake, **View Data as CSV…** saves the table with its axes. To publish an indexed q map, set the
zoom, tick the phases and regions to include, then choose **View as Figure…** or **Save Image…**.
After choosing the file, set width and height in cm, font, point size and image resolution in dpi.
PDF and SVG keep the arcs, spot markers, labels and region boundaries as vectors over the intensity
image. PNG uses the chosen resolution. The legend identifies the visible phases and regions.

**Regions.** A region is a q range × a χ range, optionally on both sides (±χ, folded onto |χ|).
Each region gives two curves in its own colour: I(q) (upper plot) and I(χ) (lower plot). The list
starts with the standard cuts — the full ring, the in-plane band, the out-of-plane band and the
ring of I(χ) — which the automatic analysis and the AI also use. Tick a region to show it.

**Add a cut with one click.** Press **Ring**, **Sector** or **Spot** under *Click on the image to
add a cut*, then click on the detector image, the q map or the Cake view:

| Button | Click | You get |
|---|---|---|
| **Ring** | a peak (also on the upper I(q) plot) | the peak's q window × every χ: I(χ) for orientation |
| **Sector** | a direction | every q within a few degrees of that χ (±5°, or the spot's width): I(q) along it |
| **Spot** | a spot | the spot's q window × its χ window: both profiles of the spot |

The region snaps to the peak: centre and FWHM are fitted from the pixels, and the window is
centre ± FWHM, without reaching into a neighbouring peak. A note gives q, d and the FWHM, with
Undo. If there is no clear peak near the click, a fixed width is used and the note says so. New
regions are named by position, for example `Ring q 0.998` or `Sector |χ| 85°`.

**Change a region exactly.** Select it and type its centre ± **Half width** (q to four decimals,
χ to 0.1°), or tick **All q**, **All χ**, **Both sides (±χ)**. The line below shows the range and
d = 2π/q. **Snap to Peak** re-centres the window on the nearest peak. **Remove Region** deletes it.
Regions can also be moved and resized on the Cake view.

**Add ▾** also has **Draw on the Cake View** (two corners), **Ring at the Strongest Peak**,
**In-plane Band (|χ| 70–90°)**, **Out-of-plane Band (|χ| 0–20°)**, **Whole Pattern**, and
**Save Cuts…** / **Load Cuts…** (a set of regions as JSON for the next data set; loading replaces
your regions, the standard cuts stay). **Strongest Ring** puts the I(χ) window back on the most
prominent ring. A q typed for the ring takes effect as it is typed; a ring not found yet starts at ± 0.02 Å⁻¹.

**More cut settings** (folded): **Radial bins** (auto by default), the **I(q) axis** (q or 2θ),
and a **q box** (a q∥ × qz rectangle, values in Å⁻¹, draggable on the q map), which gives I(qz)
and I(q∥). The line under its edges gives the centre's |q| and χ (from the surface normal) and how far Box I(qz)
and Box I(q∥) run from |q|: beyond 15° the width of a ring's arc along the cut is no crystallite size (section 5.4).
The lower plot's drop-down chooses **I(χ) of the regions**, **q box: I(qz)** or
**q box: I(q∥)**.

### 5.4 Curves and results

**Where the points come from.** Each point is normally the mean intensity of the valid pixels in one bin.
The default radial bin width follows the change in q across a detector pixel. With **Lorentz factor for peak areas**
selected, radial I(q) gives the weighted sum per q bin. For radial means, bins with very few pixels near the beam
or a region edge are merged with their neighbours along q. I(χ) and Lorentz-weighted radial sums keep their bins.
Detector gaps, masked χ ranges and the missing wedge can leave bins empty. The curve breaks across missing ranges.

In **SAXS** transmission mode, **Cuts ▸ Full ring** covers every valid azimuth from −180° to 180° (the
detector may cover only part of it). Set **Radial bins**, in q or 2θ, under **More cut settings**; sparse
bins may merge, so the exported curve can have fewer points. The CSV header records the q window and the
azimuth range. With only the whole-ring I(q) shown in the upper plot, the readout under the pointer gives
the nearest bin: its q with d = 2π/q, mean intensity and pixel count. A bin position is a grid position, not a
fitted peak centre. Over any plot with q on its axis the readout adds the spacing: d = 2π/q on q, 2π/qz or 2π/qy
along one direction, in Å below 100 Å and in nm above.

**Numbers without a model (SAXS).** In **SAXS** transmission mode the right-hand **Results** tab opens with
**Without a model: full-ring I(q)**: four numbers of the full-ring curve that need no particle model, recomputed
whenever the frame or a setting changes. The line under the title names the file, the unit of I and the q range.

| Row | What it is | When it is not determined |
|---|---|---|
| **Radius of gyration R_g** | Guinier fit of ln I against q² at low q, in nm; the tooltip gives the window and R = 1.29 R_g for homogeneous spheres | I rises with q at low q (particles interfere, or the beam-stop edge is not masked); the particles are too large for the lowest q; ln I against q² is curved (a broad size distribution) |
| **Porod exponent p** | The slope of the high-q points, with what it usually means (4 smooth sharp interfaces, 3–4 rough, 2–3 a mass fractal …); a range when the slope still changes | Peaks inside the high-q range, the background dominating, or a slope that does not settle |
| **Characteristic length 2π/q*** | The length of the most prominent peak of I, ± half a bin. When the Lorentz-corrected I·q² peaks elsewhere, its peak gives the long period of layers too. Three or more peaks at the ratios of an ordered structure are its reflections: 1:2:3 … the orders of lamellae (d from all of them), 1:√3:2:√7 hexagonally packed cylinders (d₁₀ and the centre-to-centre distance), 1:√2:√3:2 BCC spheres, √3:√4:√8:√11 FCC and √6:√8:√14:√16 the double gyroid (d₁ and the cubic lattice parameter; four peaks at least). The value says *consistent with*, lists the reflections not seen, and is marked ! with the other structure when another fits as well. R_g and p *do not apply* | No peak; a peak that belongs to the shape of the particles is said to be one, not a spacing |
| **Invariant Q** | ∫ I q² dq over the measured q only, not extrapolated, ± from counting statistics: compare it only between frames of the same set-up, thickness and corrections, with the beam-stop edge and shadows masked | Too few points |

On a frame with three or more complete sharp rings (a powder, calibrant or ordered mesophase) a line above the rows
says that R_g and the Porod exponent describe particles, not Bragg rings, and that **Run Automatic Analysis** fits
every ring's peak (section 5.5). When the step **Geometry** finds the rings of the standard the file name names off its
lines (section 4.2), R_g, the spacing and the invariant are marked ! with a link to calibrate on this image: each moves
with the distance (on a GISAXS frame the in-plane length, the thickness and the Yoneda band too). The Porod exponent,
a slope in log–log, does not.

A number that is not determined says why, and the muted line under it says what to do next (mask the beam stop, a
longer or shorter distance, **Send to Fitting** to fit the particles; oscillations or peaks in the high-q range leave
no Porod exponent, and the particle fit gives the size instead). **Plots** shows the curve as a Guinier plot, on
log–log axes, as I·q² or as I·q⁴ (Porod: flat where I falls as q⁻⁴, as from sharp interfaces; a flat background
makes it rise at high q), with the fitted line of a determined R_g or p. **Save…** writes the rows as `<stem>_model_free.csv` with the
analysis record (`.json`) beside it. The methods and thresholds are in
[Physics and Methods 6.12](Physics_Manual.md#612-numbers-of-an-isotropic-curve-without-a-model).

![The numbers without a model of the public silver behenate frame: five orders of a stack of layers](manual_images/en/06e_saxs_numbers.png)

**Numbers without a model (GISAXS).** On a GISAXS frame the **Results** tab opens with **Without a model: the cuts
of the GISAXS frame**: three rows (four with the row Rod or ring) recomputed whenever
the frame or a setting changes. The line under the title names
the file, αi and the columns and rows of the two cuts.

| Row | What it is | When it is not determined |
|---|---|---|
| **Thickness or height d⊥** | From evenly spaced fringes along the vertical cut, as a film with correlated interfaces or a layer of objects of one height gives them. One value with the film's critical angle (**Mask & corrections ▸ Corrections ▸ Refraction in the film, αc**), with the αc it was read at and how much it falls for an αc 0.01° higher (the ± leaves out the error of αc); without it a range between αc = 0 and the exit angle of the Yoneda band (or the largest critical angle of common films at the wavelength), whose **Next:** line opens the αc setting; one value *for any film αc up to …°* when the two ends agree within their error. Where gaps between detector modules split the cut, the stretch with the most fringes is read | No fringes: the row reads *none*, a result (the cut shows no layer of one thickness), not a missing value; fewer than three, or unevenly spaced (objects of several heights: fit the vertical cut with **Analyze ▸ Send Both Cuts to Fitting**); too few points above twice the critical angle (move or widen the vertical cut); maxima where the vertical cut crosses the rings that the row Rod or ring indexes (not fringes of one thickness). With rings and no rod but fringes not shown to be such crossings, the thickness is given and marked to check: compare the maxima with the rings drawn by **Lattice** |
| **In-plane length 2π/q*** | The side maximum of the horizontal cut, read as Run Automatic Analysis reads it: a length scale, not necessarily the distance between particles. A resolved peak has the ± of its position; a broad peak (the correlation peak of particles usually is one) and a shoulder (the slope of the falling cut flattens, no peak) are marked ≈, without ±; an ordered film names its structure. When the row Rod or ring indexes rings in \|q\| (with q′z fitted to four maxima or more, or with the film's critical angle set), the row gives their lattice instead, *rings of hexagonally packed cylinders (1:√3:2:√7 in \|q\|): d₁₀ = … nm* (with *film αc 0.1°* in the brackets when read at the αc set), and says that 2π/qy of the cut's maximum is not the ring spacing. When the row finds no rod and the maxima index no lattice, the length is marked to check, since it is then likely no spacing of the plane of the film. For particles the length is often larger than their centre distance: a form factor that falls under a broad peak pulls its maximum inward (by 12 % on an invented cut; Physics and Methods 8.4). Of several broad maxima the innermost gives the length (the correlation peak of particles lies inside the first maximum of their form factor); a more significant one farther out is named after it, with its own 2π/q. When no other maximum stands where hexagonal order (√3, 2, √7 × q*) or lamellae (2, 3 × q*) have their next reflections, the row says that the cut does not tell the arrangement, and which of those positions fall in a gap of the cut or beyond its end (not when the maximum continues as a ring); **Lattice** in the image toolbar draws the candidates on the image. When the frame's Yoneda band lies outside the horizontal cut (a cut held for every frame, or set by hand), the length says so: it is read at another exit angle and can differ from the band's | No side maximum or change of slope away from qy = 0 (the bend of a central peak is none). **Next:** Send to Fitting fits particles and the distance between them. When the cut rises to the end of the measured range, a peak the detector cuts off: a bound, *2π/q\* is at most … nm* (scattering near the edge of the detector rises too: the image shows which). **Next:** a shorter sample–detector distance, or the frames in which the peak has moved inside |
| **Rod or ring** | Shown when the horizontal cut names an ordered structure or has a narrow side maximum (a resolved peak no wider than a quarter of its qy; not the broad hump of particles), and the geometry is not in doubt: whether it continues up the frame as a rod at constant qy, above the top of every ring through it (including the ring's branch from the beam reflected at the substrate). *A rod at qz = …–… Å⁻¹: ordered in the plane (standing domains or one layer), length from qy*: the structure lies in the plane of the film — domains standing on the substrate with every rotation about the normal (standing cylinders or lamellae), or a layer of particles — and 2π/qy is its length scale. *No rod above qz = … Å⁻¹; for rings 2π/\|q\| = … nm: compare with the image* (to check; a range without the film's critical angle: set it for one value): a ring or arcs through the maximum there mean a structure of every orientation, whose length scale is 2π/\|q\|; a rod that fades there is the form factor of the film or the particles. When the cut's maxima stand at the ratios of one lattice's reflections in \|q\|, the rings are indexed. With four maxima or more one q′z is fitted to them, so that neither αi nor the film's αc enters d₁₀ (the tooltip gives q′z): the row reads *rings (every orientation)* and **In-plane length** gives the lattice, whatever αi and αc are set; a cubic lattice needs six. With three, with the film's critical angle set the row reads *rings (every orientation)* and **In-plane length** gives the lattice; without it the row suggests the lattice at the αc of the middle of the cut's band, *rings of … if the film's αc is about …°: set it to confirm*, with a **Next:** line to the αc setting, and **In-plane length** then reads *not determined until the film's αc is set: rings with d₁₀ = … nm if it is about …°*, the d₁₀ Run Automatic Analysis gives. When the maxima index no lattice at the αc set, the row suggests the lattice as without it and says so, *rings of … if the film's αc is about …°, not …°: check αc*, and **In-plane length** reads *not determined at the film's αc of …°: rings with d₁₀ = … nm if it is about …°*. Read at the film's αc, the rings' q′z depends on αi as much as on αc: an αi entered 0.01° off can keep three maxima from indexing at all | The maximum lies too close to qy = 0, the frame does not reach above the ring's top, too few rows cover the maximum and both its sides (gaps, mask), the rod is weak (two to four standard errors above the background), the frame there is too faint to show a rod a quarter as strong against its background as the maximum on the cut, the maximum cannot be measured in the cut's own rows, or the peak lies in part of the range or on one side of the specular rod only (a spot or a streak) |
| **Yoneda band** | Its exit angle. With αi measured on the frame from the specular reflection or the sample horizon (**Geometry ▸ Measure from frame**), or set and agreeing with that measurement (the tooltip gives both), the critical angle αc (apparent; its ± adds the error of the measured αi to that of the band's position, so it is larger than that of the exit angle alone) and the electron density of the layer that makes the band, with those of Si, SiO₂ and glass at the beam's energy beside it and which it matches within 2σ: below all three, a less dense layer on the substrate (or a polymer substrate such as Kapton) makes it, and the row gives the layer's δ for **Top layer ▸ Typed δ, β** in Fitting; between them, the substrate, unless 2σ exceeds 10 % of the density (then too uncertain to tell); above all three, a denser substrate, or check αi and the beam centre. With **Refraction in the film, αc** set more than 0.03° (and three standard errors) above every band, the row asks to check the film's material and density, or the energy; an αc at or above αi is questioned in any case, since no incident beam would enter such a film | No band between the horizon and αf = 1.5° (also when the brightest row lies at the end of that range or at the top of the frame: the intensity still rises there), or the brightest row at or below the horizon or above the critical angle of any material (0.44° per Å of wavelength; check the beam centre, whose y counts from the top edge of the image, and αi); no αi |

**Plots** shows the vertical cut against αf with its maxima and minima, the fringes' k′z against their order with the
straight line through them, and the horizontal cut with q*. **Save…** writes the rows as `<stem>_model_free.csv` with
the analysis record (`.json`) beside it. The rules and their tests are in
[Physics and Methods 8.8](Physics_Manual.md#88-numbers-of-the-cuts-without-a-model).

![The numbers without a model of an invented film frame: 60 nm from 14 fringes, the in-plane length at a broad peak and the Yoneda band, with the fringes of the vertical cut](manual_images/en/06f_gisaxs_numbers.png)

The error bar σ follows **Detector and curve errors**. Automatic mode uses counting errors for raw integer counts
and pixel scatter for floating-point, dark-subtracted, background-subtracted or mirror-filled frames. You can also
supply a σ frame. With observed Poisson errors a bin of zero counts receives the error of one count.
**Smoothed intensity** changes the Poisson error estimate only. To average more measured pixels per radial point,
widen the region's χ range or lower **Radial bins**. [Physics and Methods, sections 6.4 and 6.5](Physics_Manual.md#64-curve-error-models)

**Sources.** Press **Sources** to see on the detector image which pixels each curve comes from, in
the colours of the plots. Click a curve to see only its region.

**The plots.** Each curve plot has:

- **Log I** and **Log q** (log axes; for an I(χ) or 2θ plot the second reads **Log χ** / **Log 2θ**).
  With a log x axis, points at x ≤ 0 are not drawn: to see both halves of a GISAXS cut on a log q
  axis, choose |qy| (below). A window band you placed keeps its data range when you switch the axis.
- For a signed x (qy of the horizontal cut, χ of a ring): **±** (both halves), **+**, **−**, or
  **|qy|** / **|χ|** (both halves on |x|, the negative one dashed in a second shade). This changes
  only the display and **Plot as Figure…**; the exported data and the curve for Fitting stay as they are.
- Zoom (drag a rectangle; `Shift` + drag works in every view), Reset, and the Marks (eye) button.
- **Error bars (1σ)** in the Marks (eye) menu: ±σ on every point of the curves, σ as described above. They are off
  at first, and once switched on they stay on for other frames and the next session. Shown, they are also drawn in
  **Plot as Figure…**. On a log axis a bar whose lower end would be zero or below runs to a tenth of the lowest
  positive point of the plot's curves: such a point is consistent with zero.
- **Save ▾**: **Plot as Figure…** (a publication figure) or **Curves as Data…** (one CSV per curve
  plus a JSON record).
- The right-button menu (**Copy Image**, **Copy Data** …), zooming with the right button and the
  **⋯** menu of a narrow plot work as in every plot (section 3.4).

**Peaks in a window.** **Fit Peaks…** above the upper curve plot (also **Analyze ▸ Fit Peaks in a Window…**)
fits several overlapping peaks, and an amorphous halo under them, in one q window of an I(q) curve of the frame: a
semicrystalline polymer, a perovskite or another film with a broad amorphous hump under its rings.

1. Choose the **Curve** and the window (**Window from** … **to**, in Å⁻¹, or drag the shaded band on the plot); a
   window typed fills the plot, with a tenth of it either side.
   **Find Peaks** puts a starting peak on every maximum that stands clearly above the curve's lower envelope; click
   the plot to add a peak, or type its position in **At** and press **Add Peak** (or Enter); drag its line to move it. A peak within one point of the curve of one already there is not added (two peaks there cannot be told apart), and the dialog says so. A maximum as broad as an amorphous halo is the top of one: with
   **Amorphous halo** set to **None** the dialog says so (choose **Broad Gaussian** and Find Peaks again); with a halo
   it gets no starting peak, the halo fits it. **Remove Peak** removes the peak selected in the table (none
   selected: the one added last), as does a right-click on its line. Find Peaks again (in another
   window, say) keeps the peaks you added; **Clear** removes them too. Closed and opened again, the dialog comes back
   with its curve, window and peaks. Another **Curve** keeps the window when at least half of it lies on that curve;
   otherwise the window spans the whole new curve, its peaks are found again, and the dialog says so. Another frame
   (while the dialog is open, or opened again on another frame) keeps the window and the settings, so that the frames
   are fitted alike, and finds the starting peaks again on that frame: a peak that moved gets its starting peak where it now is, and a frame without
   a peak in the window gets none. Without a halo, a maximum broader than the window's envelope — the correlation peak
   of particles on a cut along qy often fills its window — gets a starting peak when nothing else is found, if it
   stands 5σ above the straight line through the window's ends. On a cut along qy a broad peak's note speaks of the
   spread of the particles' distances, not of crystallites.
2. Choose the **Peak shape** (Pseudo-Voigt with one η for all peaks, Gaussian or Lorentzian) and the **Halo**:
   **None**; **Broad Gaussian**, no narrower than **At least** (0.25 Å⁻¹ by default) and 3 × the widest peak; or
   **Measured amorphous curve**, scaled but not shifted: **From a File…** (an I(q) table of the amorphous state) or
   **The Curve of This Frame** (open the melt, or the first frame of a crystallisation, first).
3. **Fit**. The plot shows the data, the fit, each peak, the halo and the straight background, and below it the
   residual (data − fit)/σ. A pattern in the residual means a peak is missing or the window is too wide.

![Two overlapping peaks on a broad amorphous halo of a synthetic film, fitted in one window](manual_images/en/07f_peak_window.png)

The table gives every peak's q, d = 2π/q, FWHM and area with their errors (on a GISAXS frame 2π/q in nm, as every
length there, headed **2π/q (nm)** and saved as `2pi/q (nm)`; elsewhere d in Å; the area also in % of the largest in
the window; the strongest peak is in bold, and the saved table has the column `area (% of largest)`; intensities
are as reduced, so the corrections of Mask & corrections change them; when the peaks lie on reflections of two or
more phases, a line under the plot says that their areas are not the phases' amounts), and its Scherrer size L
(**Crystallite size (Scherrer)**: K = 0.9 by default, and the **Instrument FWHM** from a standard such as LaB₆).
Without the instrument's FWHM every L is a lower bound, shown as "≥" and without ± (its tooltip says so). After **Use as
Instrument Resolution** on a calibrant (section 5.5), **Instrument FWHM** fills itself from the calibrant's rings at
the window's centre and follows the window; the line under it names the calibrant and the rings used, or says why it
is not used (another distance, wavelength or pixel size). A value you type is kept; **Clear** forgets the calibrant.
In a later session, while **Instrument FWHM** is *not known*, the line offers the newest calibrant given for the
frame's distance, wavelength and pixel size, with the date it was given; **Use Them** takes it. It is never taken by
itself: the beam size and the slits change the widths too, so use it only for the same beam. The ± are statistical
only: the calibration moves q and d too, its distance and λ every peak alike, its beam centre and tilt each ring
differently (on the standard as much as the line check of **Matched rings** in Geometry Calibration finds, section
4.3; on a partial arc possibly more). When the geometry is a calibration made in GIMaP and not changed since, a
line under the plot gives that check (*calibration: this geometry places the 5 lines of its standard (q =
0.108–0.538 Å⁻¹) within 0.077 % of their q, so no q or d here is known better than that, and another peak
shape, fit window or sample position adds to it; a shift between frames with this geometry is not limited by it* on
the public silver behenate frame), and says so when a peak lies beyond the standard's lines or the curve is not a
full ring. The next line gives how much a sample that does not sit where the standard did moves every q and d: up
to 100/D % per millimetre for a distance D in mm (*a sample 1 mm nearer to or farther from the detector than the
standard was moves every q and d by up to 0.5 % (distance 200 mm)*). At a short distance this is often larger than
the line check, so make sure the sample sits where the standard did, or report it. The ± of q and d also hold how
far each peak moves with the window: every fit is repeated with each edge of the window moved 5 % of its width in or
out, and the largest shift is combined with the fit's error (√(σ_fit² + shift²); the saved table gives the shift as
`q window spread`). When the shift is larger than the fit's error, the peak's note gives both (*the ± combines the
fit's ±6.1e-05 Å⁻¹ with ±0.00022 Å⁻¹ …* on the third order of the public silver behenate frame with its .poni
geometry); when it exceeds 15 % of q, the note says that the window decides the position:
take a window that holds the peak and its flanks. A curved background or a broad correlation peak of a cut along qy
moves with the window most. Neither part includes a bias from the peak's shape or the calibration. When χ²ᵣ
is above 10 the line under the plot says so: the points scatter about the fit far more than their σ (for a strong
peak the σ of its counts are small), and the ± are scaled by √χ²ᵣ. If the window also reaches more than 4 FWHM
beyond the outer peaks (and there is no halo), the peaks are fitted again within ± 2.5 FWHM of them. When that fit
is better and a peak's FWHM changes there by more than 15 %, the window, not the peak, decides its width: its FWHM reads *not determined
(depends on the window)*, L is left empty, the note gives both widths (on a GIWAXS curve also that a halo under the
peak can be fitted instead), and **Narrow Window** at the bottom of the dialog fits again in the narrower window.
Quote FWHM and L from that fit. Below 0.2 it says the opposite: the
points scatter much less than their σ (neighbouring bins share pixels, or a summed or smoothed curve has too large
σ), and the ± are larger than the scatter alone would give. In GIWAXS the lit length of the sample
broadens every peak too (a 10 mm footprint 300 mm from the detector broadens a peak about as much as 30 nm
crystallites do): give **Beam height** (FWHM at the sample) and/or **Sample length** along the beam, and each peak is
fitted convolved with that footprint at the frame's αi, so that its FWHM and L are the crystallites' own. The line
below the boxes says how many millimetres are lit (a beam height typed in µm instead of mm shows there); delete a
value to leave it out (*not given*, as **Instrument FWHM** shows *not known*). On a curve of a transmission frame
the two boxes are greyed out: the beam crosses the sample and lights no length of it. When L
moves by more than 5 % for the footprint 10 % shorter and longer, both are shown beside it, as in
"≥ 30.0 ± 0.1 (27–34)": quote the range, not only the ±. The note says when the footprint hides the peak's width
(then L is only a lower bound) and when the peaks are narrower than the footprint allows (it is then not removed:
check the two values and αi). For a curve that can hold peaks along the surface normal (the full ring, the
out-of-plane sector, a region not confined near the sample plane) a line says what q_z is: *q_z corrected for
refraction in the film (αc = …)* with **Refraction in the film, αc** set (section 5.2), or, at an αi below twice the
critical angle of common films at the wavelength (0.5° at 1 Å), how far refraction can make q_z too large at the
lowest peak, and d too small: at αi = 0.15° and λ = 1 Å up to 4.1 % at q = 0.43 Å⁻¹ (the bound for αc up to 0.25°). The saved table, its record and
Batch Export say the same. Two peaks closer than half their FWHM are
*not resolved*: their sum holds, their single areas do not, and they get no size. A peak that is not significant, or
whose width ended at its limit (half the window), gets no size either, since the fit does not determine its width
(its FWHM reads *not determined (limit …)*). A peak that is not significant has no position either: q reads *not
determined (no significant peak; the fit ended at …)*, d and FWHM —. A peak whose centre stopped at an edge of the
window has no position:
qy or q reads *not determined (window edge …)*, d, FWHM and size —, its area is not compared with the others, and the
line under the table asks you to move or widen the window or remove that starting peak. For both, the saved table and the
Batch Export tables leave these cells empty and say in the Note where the fit stopped; the peak is not indexed and
does not enter the peak positions. A
gap of the curve under a peak (bins without pixels, as between detector modules) is named in its Note: its width and
area rest on fewer points. Three or more significant,
resolved peaks at low q (below 0.3 Å⁻¹) are checked for an ordered structure as in the numbers without a model: the
line **Peak positions** under the table says which one they are consistent with, with d₁ and the lattice length
(saved with the table and in the Batch Export note of every frame).

On a GISAXS frame the **Curve** can also be the horizontal cut I(qy), for the in-plane order of a film (block
copolymer domains, nanoparticle superlattices). The window opens on the side qy > 0, past the central peak (the specular reflection and the beam tail at qy = 0);
there is no halo and no Xc,
the footprint is not applied, and **L∥ (nm)** is the lateral coherence length 2πK/FWHM along qy (a lower bound
without the instrument's width along qy). A cut along qy holds the in-plane spacings only: standing cylinders give
1:√3:2; standing lamellae and lying cylinders both give 1:2:3 (lying cylinders also have peaks off the Yoneda band);
lamellae parallel to the substrate give none along qy (their peaks lie along qz).

On a GIWAXS frame with a **q box** (section 5.3, GIWAXS: regions) the **Curve** can also be one of the box's curves.
**q box I(q)** is fitted like any I(q), with d = 2π/q. On **Box I(qz)** and **Box I(q∥)** the x is one component of q,
so the table's columns read **qz (Å⁻¹)** (or **q∥ (Å⁻¹)**, signed), **2π/|qz| (Å)**, the spacing of the planes measured
along qz and not their d (fit q box I(q) for d), and **L along qz (nm)**; a peak within 3σ of 0 gets no spacing. No
curve of a box offers a halo (a box holds only part of the rings), and on Box I(qz) and Box I(q∥) the phases' rings are
neither drawn nor assigned. The footprint broadens peaks along |q|, and **Instrument FWHM** is measured along |q|: on
Box I(qz) and Box I(q∥) they are removed only when the cut runs within 15° of |q| in the whole window (up the specular
rod, for example). Otherwise the line under the table gives the angle and the **L** column shows —: across |q| the
width of the arc of a ring is not a crystallite size (the tooltip keeps 2πK/FWHM, a coherence length only if the peak
is a spot), and 2π/|qz| of an arc at χ from the surface normal is d/cos χ (d/sin χ on Box I(q∥)), not a lattice
spacing; fit **q box I(q)** for d and L. Such widths are not analysed as orders. Within 15°, a ring that slopes across
a wide box still widens its peak along the cut: when it spreads the peak over 20 % of its FWHM or more, L is shown as
a lower bound and its tooltip says by how much; narrow the box across the cut (in q∥ for Box I(qz)). Refraction is said on Box I(qz), on
q box I(q) unless the box lies near the sample plane, and never on Box I(q∥). On Box I(qz) at a small αi the line also
says how much of the beam the substrate reflects: each reflection can then give a second peak up to 2 k_z,i higher in
qz, which the fit does not tell from another reflection. With the film's **αc** set (Mask & corrections ▸
Corrections) and αi below it, the line says that the beam reaches only the top nanometres of the film: the peaks come
from its top.

While the **Phases** window shows phases (section 5.9), their rings inside the window are dotted lines in each
phase's colour, the strongest labelled with their (hkl) (fewer where labels would crowd; after **Fit** the reflections
the peaks lie on are labelled first; **hkl labels** off leaves them out); hover a line for its hkl, q and d. After **Fit** the table has a **Reflection** column: the nearest
reflection within δ = max(3σ(q), FWHM/2), the rule of Run Automatic Analysis, such as *PbI₂ (001)*; other reflections
of the same phase within δ are joined to it in order of q, such as *MAPbI₃ (002/110)*, the name the automatic table
and the plot labels give, so it does not change with the noise in q or after setting αc. **?** marks a phase
known only by its reflection positions, **(+n)** that n reflections of other phases lie within δ (the tooltip lists them with
q − q_hkl and the difference in d), and — that none does; a peak that is not significant gets none, and a peak wider
than 15 % of its q, or whose width ended at its limit, is not assigned (its Note says so): δ would reach reflections
far from it. When others lie
within FWHM/2 of the peak, under it, its Note and the tooltip of L say so: the width may hold them, so L may be too
small. It is the nearest
reflection, not a proof: check the other peaks of the phase. The match uses |q| only, so on a χ sector check on the
q map that the reflection lies in that direction. The saved table lists the assignments in its `#` lines and its
record. A cut along qy (GISAXS) gets none.

With a halo, the window gives the **apparent crystallinity** Xc = C/(C + H), C and H the areas of the peaks and of
the halo inside the window, with its error. It is one-dimensional, from this curve, and not corrected for
orientation: compare it only between curves measured and cut alike, such as the frames of one crystallisation.
At grazing incidence the halo also holds the scattering of an amorphous substrate (glass, SiO₂): without a frame of the
bare substrate subtracted (**Mask & corrections ▸ Background**), a line under Xc says so, and the saved record and
table header carry it. Xc is *not determined*, with the reason, when the halo trades off with the background or with the peaks, when its
width ends at a limit, or when more than 20 % of it lies outside the window: widen the window, or give a measured
amorphous curve. When no peak stands above 3 × its error, Xc is close to 0 and the line adds *no crystalline peak
detected (Xc < … at 95 %)*. Under a Gaussian halo a peak is at most 0.6 × **At least** wide; for broader peaks
(a π-stacking peak of a poorly ordered polymer), raise **At least**.

On the full ring I(q) of a GIWAXS frame, the out-of-plane and in-plane sectors are also fitted with the shapes of this
fit, the halo serving as the internal standard (Physics and Methods 7.14). A second line gives both, for example
*Xc is 0.31 ± 0.01 out of plane and 0.05 ± 0.01 in plane*, or says why a sector gave none. When they differ by 0.05
or more, or the peaks against the halo by a factor 2, beyond their errors, the line says the peaks are textured: the
Xc of the full ring then changes with the texture as well as with the crystalline fraction, so compare it only
between frames of like texture, or compare a ring's rDoC, its relative crystallinity from the intensity over every
orientation (**Batch Export ▸ Orientation**). Try on This Frame in Batch Export says the same. The full-ring Xc can
be lower than both sector values: the full ring takes in the directions between the sectors, where the halo is present
and the textured peaks are weak.

**What to report.** Xc of the full ring is an apparent crystallinity: give it with the window, the halo's shape and
the two sector values. Its ± is statistical; the window and the halo's shape move Xc too, so fit every frame of a
comparison alike (**Use in Batch Export**). When the fit leaves χ²ᵣ above 10, the line says so beside Xc: compare the
curve and the fit first, since a peak or a halo shape the fit misses changes Xc and its ± (scaled by √χ²ᵣ) does not
include that. To compare samples or frames of different texture, compare a ring's rDoC.

When three or more of the fitted peaks are the orders of one spacing (1:2:3 …, such as the lamellar stacking of a
polymer or the (00l) series of a layered perovskite; each within 2 % of the spacing of its place, or three of its
errors, and never two orders missing in a row), a line under the table says what their widths give: widths
that grow with q point to strain (*Williamson–Hall*, ε), widths that grow with the square of the order to a spread
of the spacing (*paracrystal*, g = σ_d/d), and equal widths to the size alone, each with the coherent thickness L₀.
With only three orders, or when both lines fit about as well, both are given; when the widths scatter about both
lines, check the fit of each peak. Give the **Instrument FWHM**: without it L₀ is a lower bound. On GIWAXS rings give
**Beam height** and **Sample length** too: the footprint also widens the higher orders, and until it is removed ε
and g are upper bounds (and L₀ a lower bound when the widths do not grow). Saved fits keep the orders, the breadths and both lines.

When saturated pixels lie under a peak (pixels at the counter's full scale, or at the upper limit of **Valid raw
intensity** when one is set), its note says how many: its height and area are then too small and its FWHM too wide,
so L is too small, and with a halo Xc is too small. Measure that peak again with a shorter exposure or an attenuator:
excluding the pixels removes the clipped points but does not restore the peak. A frame without a known full scale
(a sum, a floating-point frame) is not checked.

**d along the ring (strain of a film).** On the full ring I(q) of a GIWAXS frame, with the incidence angle entered,
after **Fit**, select a peak in the table (else the strongest is taken) and click **d Along the Ring…**; the **Peak**
list in the window switches to another peak of the fit. The peak is fitted again in sectors of 10° of χ, and a
straight line of d against sin²ψ gives the answer on top: d⊥ at ψ = 0 (q along the surface normal: planes parallel to
the substrate) and d∥ at ψ = 90° (q in the plane) in Å, and how many % larger or smaller d∥ is, with statistical
errors. Here ψ = |χ| is the angle of q from the surface normal, not the **Sample roll ψ** of Geometry. Without
**Mask & corrections ▸ Corrections ▸ Refraction in the film, αc** (section 5.2), refraction makes d⊥ too small; when
that could move the difference by more than half of it, the answer is a range, between the values for αc = 0 and
for the largest αc of common films at the wavelength, until αc is set (from XRR, or from the film's composition and
density; then **Fit** again). The plot shows d of every sector against sin²ψ (filled +χ, open −χ, grey when measured
on one side only) and the line; the line under the plot says what the marks are. When something must be set or
checked first, an orange line **Before quoting:** under the answer says what (set αc; make sure of Beam centre y to a
fraction of a pixel; correct Beam centre x). Under it, in percentage points: how far the difference moves for the
beam centre 1 pixel lower (Beam centre y + 1; the line above names the beam centre in use), and, with αc set, for αc
and αi 0.01° higher. The distance and the wavelength cancel in the difference. When the two sides of the beam
disagree (Beam centre x or Sample roll ψ off in Geometry), a note says so (with the sign d(+χ)/d(−χ) − 1), the
**Before quoting:** line gives the change of Beam centre x that would bring them together, and only directions measured on both sides are used: their mean cancels that error, and
the plot adds the means as diamonds. The same error widens the full ring's peak: correct the geometry before quoting
its FWHM or L. **How it was determined** lists the directions used, the sectors left out (texture, the missing
wedge, the mask, a poor fit) or that none was, the errors and how to read the difference. Not determined, with the
reason, when the peak shows in fewer than 4 directions, when the directions span less than 0.4 in sin²ψ, when d is
not linear in sin²ψ, or when the two sides differ by more than 2 %. **Save Table…** writes every sector (χ, sin²ψ,
q, d, why one was left out) with the line, the geometry and the effects above in `#` lines, and a JSON record.
**Copy Methods Text** copies three paragraphs for the Methods section: how the frame was reduced, how the window was
fitted, and how d was measured along the ring (the sectors, the line through the means of the two sides, the
refraction correction and the errors); it is available once d⊥ and d∥ are determined.

*What to report:* (d∥ − d⊥)/d⊥ of the reflection (hkl) from a sin²ψ fit over the directions used, with its
statistical error, the beam-centre uncertainty times its effect per pixel, and the αc used for refraction. It is not
the in-plane strain ε∥ = (d∥ − d₀)/d₀, which needs the unstrained d₀ (from a bulk reference); with the film's E and
ν the in-plane stress is σ ≈ E/(1+ν) × (d∥ − d⊥)/d⊥ (positive: tensile). It is a strain when the peak is one family
of planes. The absolute d⊥ and d∥ carry the error of the distance and the wavelength; the difference does not. The
method is in [Physics and Methods 7.15](Physics_Manual.md#715-d-of-one-peak-along-its-ring-sin²ψ).

**Save Table…** writes the peaks as CSV, `<stem>_<curve>_peaks.csv` by default, with a JSON record beside it: the
source, where the curve was cut (the χ and q range, folded onto |χ| or one side of the surface normal), the input
files with their SHA-256, the geometry and corrections, the window and the model. The table's `#` lines carry the
same, so the table says which calibration and αi its q, d and L rest on without the JSON.
**Copy Methods Text** copies two paragraphs for a paper's Methods in the program's language: how the curve was made
(as Analyze's **Copy Methods Text**, section 5.8) and how its peaks were fitted, with the halo, Xc and how the sizes
were made (and whether they are lower bounds); the toast's **Show** opens them. The button's arrow copies them in
English or in Chinese, whatever the program's language.
**Use in Batch Export** keeps the set-up for **Batch Export ▸ Fitting ▸ Peaks in a window** (section 5.7), which
fits it in every frame. The model and the formulas are in
[Physics and Methods 7.14](Physics_Manual.md#714-peaks-and-an-amorphous-halo-in-one-window-apparent-crystallinity).

**Colour limits.** Next to every image is a histogram of the displayed values with two handles.
Drag a handle, or the band between them, for a quick change; the mouse wheel over the bar zooms it
for finer moves. **Levels ▾** has:

- **Colour map** (the button shows it as a small strip);
- **Auto for every frame** and its **Rule**: 1–99.7 %, 0.1–99.9 %, 5–95 %, Min–max, Mean ± 3σ;
- **Min** / **Max** typed in intensity units;
- **Auto Once** (a click on **Levels** itself does the same).

For a negative minimum, turn off **Log** first. **Min–max** checks every valid pixel of the current
frame (only the positive ones in log display).

**Data ▸ Pixel maxima and rates…** (it reads **Summed maxima and rates…** when frames are summed), or
**Levels ▾ ▸ Find min and max across frames…**, scans the selected frames or sums in list order. For
each it gives **Input max** (the largest valid value before automatic rejection, masks and corrections),
**Analysis max** (the value used for the scale), the hot pixels and, when every exposure is known and no
normalisation is on, **Highest per second**; otherwise the rate column gives the reason. **Show highest
rate** opens that frame. **Apply scale** fixes both limits in linear display; **Apply and show maximum**
also opens the image with the maximum. **Save pixel table…** writes `pixel_maxima.csv`, file paths
included. While a folder is watched, choose **Scan again** after the last frame arrives.

![Common detector range and the first frame containing each extreme](manual_images/en/detector_range.png)

**Levels (fixed)** keeps the current limits when you change frames or reanalyse the same list. Clearing
or replacing the file list restores automatic scaling for the detector, q map and cake, keeping your rule.
Adding frames to the list preserves the fixed limits. The live Series map keeps separate limits for each curve.

In **Log** display, pixels at or below 0 (the noise of a dark- or background-subtracted frame) are drawn in the
lowest colour of the map (at the 0.1 % percentile of the positive values), and the automatic limits come from the
positive values only; masked pixels stay without colour. In linear display the limits are percentiles of all
values and the bar is drawn around them, so a frame whose brightest pixels are a thousand times its typical ones
keeps a readable bar. This changes only the display.

**Marks.** Every image has **Marks ▾**, every curve plot an eye button: one switch per kind of
mark — beam centre, sample horizon, cut bands, masks and cut regions, the pixel overlay, marked hot
and dead pixels, the q box, the colour bar, the window band, the error bars of a plot (off at first) — and
**Show All Marks** / **Hide All Marks**. Hidden marks stay hidden for other frames and the next session. The same menu removes
what you made: **Remove the Drawn Masks**, **Remove All Cut Regions**, **Remove the q Box** (Undo
brings them back). On the q map the beam centre is the direct beam (q∥ = 0, qz = 0), just below
the map; the sample horizon is drawn dashed at qz = k sin αi.

**Undo / Redo** (↶ ↷, `Ctrl+Z`, `Ctrl+Shift+Z` or `Ctrl+Y`). Every change of the set-up is one
step: a mask, a region added or moved, a band dragged, the profile, αi, the beam centre, the mode,
the corrections, the frames summed, a settings file loaded, an AI card applied. A drag, or a quick series of the same edit, is one
step. The tooltip says what the next Undo changes (for example *Undo: cut regions*). Saved
instrument profiles are not undone this way.

### 5.5 Run Automatic Analysis

**Run Automatic Analysis** runs GIMaP's standard procedure on the frame shown, for GIWAXS, GISAXS and SAXS in
transmission. It needs no AI.

**SAXS.** In **SAXS** mode, or when Auto takes the frame for SAXS, the run asks for no αi. It checks the geometry: a
calibration selected in the bar above the image is applied, and an energy or calibration choice still pending is asked
in **Results** (**Apply and Run Analysis** keeps the SAXS mode). When the mask is empty, it traces the beam stop and its
holder as **Find beam stop** does (section 5.2) and masks them; a dark area larger than 15 % of the detector is not
masked but listed to check. A dark region at the edge of the detector (a shadow, section 5.2) is never masked by the
run: it is listed to check, with the q above which it pulls I(q) and the invariant down. It then gives the numbers without a model of section 5.4: R_g, the Porod exponent, the
characteristic length 2π/q\* and the invariant. **Results** shows them in the panel of section 5.4, with the outcome line
(*SAXS — R_g = 4.690 ± 0.003 nm*) and **Save Report…** under it; the report lists a row marked ! among its checks. No
particle model is fitted: **Send to Fitting** takes the I(q) curve to fit one. **Export Curves** saves the
curves and the analysis record.

**Powder rings.** A transmission frame with three or more complete rings that are sharp (narrow for their radius
and for the gap to the next ring) is a powder, a calibrant or an ordered mesophase. The run then fits its peaks
instead of giving R_g and the Porod exponent. The outcome line reads *Powder rings — 6 peaks (0 with a warning) ·
FWHM 0.011–0.013 Å⁻¹*. **Results** shows these rows and the peak table, with no in-/out-of-plane column, since a
powder in transmission has no surface normal:

- **Peaks**: how many were fitted, and how many carry a warning. On a standard's frame whose rings lie on its lines,
  shape misfits alone read *with a shape misfit, usual on the strong rings of a calibrant*, not as a point to check;
- **Peak widths**: the range of the FWHM. The widths include the instrument's broadening: on a calibrant they are
  the instrument's resolution. **Use as Instrument Resolution** under the peak table gives them to Fit Peaks in a
  Window (Analyze menu), which then fills **Instrument FWHM** from them, interpolated at its window, on frames
  with the same distance, wavelength and pixel size, and removes it from the sample's widths and sizes. Use a
  calibrant of large crystallites (LaB₆, Si, CeO₂). The button is greyed out, with the reason under it, for silver
  behenate (named in the file name) and for an ordered mesophase, whose rings are wider than the instrument's, and
  when every ring is a *shape misfit*;
- **Ordered structure**: when the rings stand at the ratios of lamellae, hexagonally packed cylinders or cubic
  spheres, the spacing from all of them, as in section 5.4 (*d = 5.661 ± 0.004 nm from 3 orders at 1:2:3 (a lamellar stack)*).
  Weak orders count. Weaker rings that are not its reflections (a second phase) are listed after it, as a second
  lamellar series with its own d when three or more of them stand at 1:2:3… (in a calibrant, an impurity). The row
  **Characteristic length 2π/q*** of the numbers without a model then gives this spacing for the frame, marked
  *from the fitted ring peaks of Run Automatic Analysis (the maxima of the curve gave d = …)*, so the frame has one
  spacing and the number it replaces stays in sight;
- **Calibration standard**: when the file name names a standard, how far its rings lie from the standard's lines
  with the geometry in use, as the step **Geometry** checks it (section 4.2). Off by more than 0.5 %, this row and
  **Ordered structure** are marked to check, and the Results step asks for a calibration made on this image, with the
  offset and the distance the rings ask for written under the field. The spacing of a standard measured with the geometry of another set-up carries that geometry's error;
- **Phases**: the rings indexed to the phases given in **Phases** (section 5.9).

The size L of each peak is a Scherrer lower bound. A ring narrower than three bins and far above the background,
which looks like hot pixels to the peak search, is kept as a ring when it stands out in at least 80 % of the
directions measured; the report says how many were kept. At small angles Auto takes such a frame for transmission by
itself. At wide angles, choose **SAXS** in the top bar: a polycrystalline film at grazing incidence also shows complete
rings, so Auto keeps GIWAXS there.

Opening a frame updates the curves. To find GIWAXS peaks or estimate GISAXS particle sizes,
open **Results**, review the calibration and angle shown there and select **Run Automatic Analysis**.
If you chose **Send to Fitting** on a GIWAXS frame, **Go to Peaks** takes you to the same results
without writing any files or starting a new analysis.
You can also start the same analysis from the command bar.

For GIWAXS, a visible radial curve means that integration has run; **Results** gives the state of the
peak search. **Peak search skipped** gives the number of usable points: at least 12 are needed, so check
the mask, radial sampling and image resolution. **Peak search failed** names the step that failed; try
again. The curves and report can still be exported. On the command line (section 10.7) a failed peak search fails
that frame (exit code 1); a skipped one is a note in the report (exit code 0). **No peaks detected** means that no peak passed the
thresholds in the searched q range.

Above the image, Results shows the calibration and who picked it (section 4.2), the reference αi and where
it came from (an αi typed into a question of Results reads *Your answer*), and after a run the angle
actually used (section 1.2). **Review αi** opens the comparison under the bar: the reference αi, the frame
estimate with the features it rests on and the value of each, the angle in use and why, and **Use frame
αi** (enters the frame estimate, rounded to 0.001°, as if you had typed it into the αi field), **Keep
nominal αi** (selects **Keep entered αi**) and **Edit αi…** (the αi field). A detector distance of the file header that
disagrees with the calibration is said on its own line (section 4.2). A warning about several GISAXS
models means that their radii are candidates.

Changing analysis inputs expires previous results; the display, and the q window of I(χ) that a pole figure of one
ring sets, do not. Starting a new run removes the old numbers
and the previous report, even if the new run fails. Answers to questions stay for the next frames of the
same folder. For a frame of another folder, that folder's own calibration answer applies (otherwise the last
one is preselected) and an αi answer is marked as carried over (section 4.2). Clearing the frame list or
opening a project clears all answers.

**Beamtime notes** supply analysis inputs. Editing them invalidates the previous result.

Before running, open **Beamtime notes (optional)** in the **Results** step (notes already typed keep it open) and type what you know: αi, the energy, the
pixel size, where the calibration is. An angle in the notes or in your answer takes precedence over the
αi of the command bar. *Decisions* records the reference αi, the comparison with the frame and the angle used.
**Keep entered αi** below the command bar or in **Geometry** uses the entered value after this comparison.

Long calibration names are shortened in the summary. When two calibrations have the same file name,
Results show the parent folder and the first ten characters of the SHA-256; the bar above the image shows the
name alone. Hover over the calibration for the full path and digest.

In the notes, `Einfallswinkel 0,463°` and `αi 0.463°` mean the same angle. Use keV for energy
and µm for pixel size. Both `12,75 keV` and `12.75 keV` mean 12.75 keV. Write one value per
quantity without thousands separators.

**GIWAXS.** The run:

1. finds the geometry (the instrument profile, a calibration file near the data, or an image of a
   standard);
2. sums the last frames of a series in one file: the last fifth of its frames, at most 10 (of fewer than ten
   frames, the last one alone). Of a list of files with one frame each it analyses the frame shown, and
   *Decisions* says so: **Sum last files…** in the Data step first makes the final state of such a series one
   frame;
3. finds the peaks and fits them;
4. compares in-plane and out-of-plane;
5. reports the orientation of the selected rings and Scherrer sizes.

The Results tab shows **Peaks**, **Checks** (shadows, artefacts, unmeasured ranges), **Geometry**
(where it came from: distance, beam centre, wavelength, αi), **Series** (with **Compare with the
Start of the Series**) and **Report**. Sizes are Scherrer lower bounds: the instrument and the beam
footprint widen every peak, as the line under the table says. **Fit Peaks in a Window** (section 5.4) removes both
when you give the instrument's FWHM, the beam height and the sample length. Peaks are assigned only to
the phases you give (**Phases**, section 5.9).

When three or more peaks are the orders q₁, 2q₁, 3q₁ … of one spacing (the lamellar stacking of a polymer, the (00l)
series of a layered perovskite, a stack of nanoplatelets), Results has a **Layer period** row: the repeat distance
D = 2π/q₁ of the stack (a layer and its spacer, not one layer), the orders, and whether they lie out of plane or in
plane. When the orders lie at one spacing only to within a few percent, more than their errors allow, the row gives
the range of the spacings of the single orders and is marked for checking (*2.84–2.97 nm · orders 1–4 · out of plane ·
not one strict spacing (up to 3.8 % off)*): an asymmetric or overlapping peak, a peak of another origin among them or
the geometry can cause it. The errors of the wavelength and the distance are not in the ±. *Decisions* names the peaks
and how D was found, and the peaks near an order that were left out; peaks that the phases given index are left out,
since a crystal with a large cell has such orders too.

Out of plane, refraction in the film moves the low orders most, so D depends on the film's critical angle αc. When D
with q_z in vacuum and D with q_z inside the film differ, the row gives both. Without αc the second is for a film of the
largest αc common at the wavelength (*… · 3.066 ± 0.013 nm with αc 0.385°*), and a film with a smaller αc lies between
the two; with αc given, the second is without refraction (*… · 2.84–2.97 nm without refraction*). The row is marked as
fine only when you gave αc, not computed from a crystal's density and not left at the field's starting value, since a
film with pores or ligands has a smaller αc than its crystal. Give the film's αc under **Mask & corrections ▸ Corrections ▸ Refraction in the film, αc**
(**From composition…** beside it computes it) before you report D. A common scale of d under **To check** is named on the
row too: an error of the geometry moves D by the same share. The *Methods* section of the report describes how D
was found. **Fit Peaks in a Window** on the orders gives the coherence length from their widths
([Physics and Methods 7.4](Physics_Manual.md#74-peak-profile-fit-and-its-uncertainties)).

The *Decisions* section of the report (**Show the Full Text**) states which q axis was used. For kinematic q
it gives the size of the refraction shift of q_z: about k·sin αi near or below the film's critical angle αc, and
up to k·sin αc more next to the horizon. The statistical peak uncertainties come from the recorded reduction model (Poisson, pixel scatter
or a supplied σ frame) and exclude geometry uncertainty.

GIMaP fits up to 12 of the most prominent candidate peaks. When more qualify, *Decisions* and the line under the
peak table say how many candidates there were and how many of the 12 gave a peak (a fit can merge two candidates or
reject one); the peak table, the rings and the series hints come from these 12. **Fit the 24 Most Prominent** under
the line runs the analysis again on the frame with twice the cap (at most 60), which the next runs keep; the command
line's `--max-peaks N` does the same. In GIWAXS the in-plane and out-of-plane sector curves are searched too: a clear
peak there (at least 5σ, without a warning) that the full ring does not show is added to the peak table. It is a
reflection that lies in one direction of a textured film, such as the π–π stacking of an edge-on polymer on its
amorphous halo, which the average over the ring dilutes or hides under the halo. Its q, FWHM and size come from that
sector, its note says *seen only on the in-plane sector curve* (or on both), and *Decisions* lists it under *peaks
seen only in a sector*. Its in-/out-of-plane column comes from the sector comparison, and it is analysed as a ring
(its orientation and shares in the report's *Ring orientation*), with the halo's shape as the background under it ([Physics and Methods
7.3](Physics_Manual.md#73-peak-finding)).
The saved report gives q, d and the FWHM of each peak with their ±; its size column has the Scherrer
size only for the rings analysed (the peaks with the largest areas, without spikes, halos, weak peaks, failed fits or peaks at the edge; a poor fit can be one) and the peaks seen only in a sector, and *—* for the others, as a note under
the table says (**Fit Peaks in a Window** gives L for any peak). When a fit's reduced χ² is
above 1, its ± are multiplied by √χ²_r. A peak with tails that a Gaussian misses (χ²_r above 10) is fitted again
as a pseudo-Voigt, which is kept when it fits clearly better; Fit details names the shape. A peak that still has χ²_r
above 10 is marked *shape misfit* in the trust column and in the report's notes column: it is asymmetric or has an
unresolved shoulder, so its position and width are approximate. With many counts a slight asymmetry is enough (χ²_r
grows with the counts for the same relative mismatch), so the strong rings of a calibrant are often marked so. Neighbouring peaks whose fit
windows overlap are fitted together, their Gaussians on one line background; a note under the table names them
([Physics and Methods 7.4](Physics_Manual.md#74-peak-profile-fit-and-its-uncertainties)). Orders 1 : 2 : 3 … of
one spacing are judged only by the **Layer period** rule above, with their errors; peak ratios are checked only for a
*hexagonal* series (1 : √3 : 2 …, a mesophase), from a peak below 0.5 Å⁻¹, listing the ratios matched.
Peak ratios alone cannot establish the phase. A peak within 1.5 widths of the end of the data (*at the end of the data: check*) is not used for the
rings, the sizes or the series hints, because its shape may be cut off.

For each analysed ring the report gives the exit-angle exclusion and the polarisation. Ring I(χ) and its
uncertainties use only measured pixels, so a radial curve with mirror filling can use another error model.
The measured Hermans f appears as f ± statistical error [systematic range], beside the isotropic reference f_iso
of the same bins. After the exit-angle cut, GIMaP leaves out contiguous horizon bins at or below 5% of the ring's
median net intensity and reports their |χ| interval. The systematic range repeats the calculation with this cut
off, at 5% and at 10%, the exit-angle threshold at half, one and twice its nominal value, the background shifted
by one fitted standard error (by 20% when that error is unavailable), and the horizon gap, a weak tail and the
wedge near 0° left empty or filled from neighbouring bands or a determined pole fit
([Physics and Methods 7.7](Physics_Manual.md#77-ring-orientation-and-the-hermans-orientation-factor)). The report
names the scenario at each limit. When the limits differ by more than 0.05, the ring gives f as this range, to two
decimals (*f lies between 0.07 and 0.16*), with a ≈ in its row; a range that includes 0 adds that a random orientation
is not excluded, unless the pole fit resolves an oriented part: the report then gives that part and its χ0 instead
(and, for planes tilted 50–60° from the substrate, that such crystallites give f ≈ 0 however many are oriented). A ring that two directions describe — crystallites with these planes parallel to the substrate and
others with them perpendicular to it, as edge-on and face-on crystallites of a conjugated polymer (on its lamellar
(h00) ring parallel is edge-on, on its π–π (010) ring parallel is face-on) — gives instead the
three shares, parallel, perpendicular and random, each with its ±, or as its range (*63–78 %*) when halving or
doubling the exit-angle cut or moving the background by 1σ changes it by more than its ±: f averages the two
directions and can be near 0 though no crystallite is random. The same pattern can be two reflections of one texture in one ring, such as (002) and
(110) of perovskite; **Crystal orientation (from phase)** tells them apart. **Decisions** records each such range and each pole fit that is not determined, with where to fit
the width (**Phases ▸ Pole Figure** with another model, or **Crystal orientation (from phase)**). The command-line `azimuthal_last_ring.csv`
header records the factors and limits of the analysed ring of that curve.

![Results of the automatic analysis of a GIWAXS frame](manual_images/en/07_giwaxs_results.png)

*One row per answer, each with its mark, and the points to check; the peak table follows. The result summary, every ring in words and the full report are under Details.*

**GISAXS.** The run:

1. finds the geometry and, as for GIWAXS, sums the last frames of a series;
2. takes the horizontal cut at the Yoneda band (if none is found, it asks you to check αi);
3. moves the beam-centre column to the symmetry axis;
4. chooses the halves: their average when both are usable and agree — within 16 %, or within the counting noise of
   their points, which far out at a few counts per bin is larger — otherwise the usable one, with the reason (a half
   shadowed, cut by a gap, too short, or the halves different beyond their noise);
5. gives the length scale 2π/q\* of a side maximum (a resolved or a broad peak), or else of a shoulder, of the cut: *a length
   scale, not necessarily the particle spacing; check it with a model fit*. A form factor or the tail
   of the direct beam also makes a shoulder, so 2π/q\* is never reported as the spacing. The report
   section is **Length scale 2π/q\***; the decision **length scale** says where it is, and once what it is.
   When the cut falls from qy = 0 and rises to the end of the measured range, the peak lies beyond the end of the
   detector: the run gives a bound, *2π/q\* ≤ … nm (peak beyond the end of the cut)*, as the numbers without a
   model do.
   When the sharp maxima of the cut stand at the ratios of an ordered structure (lamellae, hexagonally packed
   cylinders, BCC, FCC, gyroid; section 5.4), Results shows **Ordered structure** (marked "!" when another structure
   fits as well, with what decides between them in its tooltip) with the spacing of its first reflection and its
   lattice length, for example *hexagonally packed cylinders: maxima at 1:√3:√7, d₁₀ = 25.023 ± 0.052 nm,
   centre-to-centre distance 28.894 ± 0.060 nm*, and no particle model is fitted (**Model**: *Not fitted: Bragg
   reflections*). These are the values to quote: the **Length scale 2π/q\*** row above is the strongest maximum
   alone. **Rod or ring** says whether the first reflection continues up the frame as a rod (domains standing on
   the substrate, d from qy); when it does not, compare with the image: a ring through it means d = 2π/|q|.
   When the cut's maxima stand at one lattice's ratios in |q| and no rod continues, they are rings of domains of
   every orientation: **Ordered structure** reads, for example, *rings of hexagonally packed cylinders (1:√3:2:√7 in
   |q|): d₁₀ = 22.009 ± 0.050 nm*, and no particle model is fitted (**Model**: *Not fitted: rings of an ordered
   structure*). With four maxima or more one q′z is fitted to them, so that neither αi nor the film's αc enters d₁₀.
   With three, the rings are read at the film's αc; without it at the αc of the middle of the cut's band: the row is
   then marked "!" and **To check** asks for the film's αc (set it in Analyze under **Mask & corrections ▸
   Corrections ▸ Refraction in the film, αc**; Results then read the rings at it). The tooltip names the reflections not seen by index, *20 (2 q₁₀) not seen*, and any weak maximum the
   test left out, such as a side lobe of the particles' form factor between the reflections. **Fit Peaks in a Window** in the Analyze
   menu fits the reflections, with the lateral coherence length L∥. If the maxima are from particles after all,
   choose **Particle shape** in Results and run again;
6. fits I(qy) with **Predict parameters**, Fitting's network method (section 6.4). GIMaP's network
   proposes one or two populations of spheres and upright cylinders, with or without a paracrystal
   distance D, and their values; with the particle shape given, one population of that shape. Each solution is
   refined by least squares and weighted by its posterior probability. The length scale 2π/q\* is independent
   of the fit; when the fit describes its peak without a paracrystal and no paracrystal model competes, **length
   scale** and the report section add that the peak is *a maximum of the particles' own form factor, not a spacing*.
   For upright cylinders, the decision **height** says that the horizontal cut does not measure their height and
   that **Analyze ▸ Send Both Cuts to Fitting** does (Fit Several Curves Together, section 6.6). Confirm the model in
   Fitting.

**Fit level.** The fit uses what is known about the sample and the cut; the report states the level and the
reason under *Decisions*:

- known substrate, wavelength, incidence angle αi and the exit angle αf of the Yoneda band the cut is on: four-term DWBA (level 4);
- unknown substrate, both angles known: the Born term at the cut's vacuum q_z = (2π/λ)(sin αi + sin αf), and for
  spheres also the path reflected by the surface on the way out, with a free reflection coefficient (level 3);
- either angle unknown: the effective interface at q_z = 0 (level 1).

**Substrate.** When the fit ran at the third level (both angles known, no substrate), the Results step offers the
optional field **Substrate (GISAXS)** (*Si*, *SiO₂*, *Glass (plate)*, *Au*, *Kapton (polyimide)*): choose the substrate and press **Run
Again with These Answers** to fit at the fourth level; the row **Fit quality χ²ᵣ** then gives the χ²ᵣ of the run
before on this frame beside the new one (*the run before on this frame: 1.195 (substrate not given, shape not given)*), to compare the two
fits. The field keeps your answer for the next runs of the session;
**Not known (no substrate in the model)** fits without a substrate again. After any GISAXS fit that was not given a shape, the optional field
**Particle shape (GISAXS)** is offered as well, so that a substrate and a shape you know can be given together. You can also enter `substrate = Si` on a separate line in the session
notes, or use `--substrate Si` on the command line; *Decisions* say where the substrate came from (*as given*, *from
the notes*, *from the file's header*). `--substrate` sets the reflecting substrate of the fit. If you also use the Yoneda band to measure
αi, give the material that makes the band with `--yoneda-material` (section 4.1); the two materials can differ for
a coated wafer. The command-line substrate keys are `Si`, `SiO2`, `glass`, `Au` and `kapton`; `--yoneda-material`
also takes the film materials `PS`, `PMMA` and `cellulose`. File headers and notes also accept `SiO₂`, silicon,
silicon dioxide, fused silica, fused quartz, quartz glass, plate glass, gold, Kapton and polyimide, in any letter case.
A polymer film given as the substrate (polystyrene, PMMA, cellulose) is not fitted as one: the model fit waits, and
*Needs attention* asks for the wafer or slide under the film, with the film as its top layer. In the current
NeXus entry, `sample/substrate` holds the material name, or is a group with `material` or the dimensionless
datasets `delta` and `beta`. A film on this substrate goes in its `top_layer` subgroup with `delta`, `beta`, and
either `thickness_nm` or `thickness` with length units. All optical constants are at the measured wavelength.
If the file gives incomplete or unsupported optics, the fit leaves them out and the report says why. Correct an
invalid substrate given in the session before fitting.

**Particle shape.** One cut of a broad size distribution often fits several descriptions: one population of large
particles or two of smaller ones, spheres or upright cylinders. When the model or the values of the reported model
are open (**model**, **values** — also a radius that reads *not determined* — or an upright cylinder that may stand
for spheres), the Results step offers the
field **Particle shape** (*Spheres*, *Upright cylinders*), and the point to check says so. Choose the shape you know
from the sample (SEM, TEM, the preparation) and press **Run Again with These Answers**: the cut is fitted with one
population of that shape, with or without a paracrystal, and *Decisions* record *particle shape: spheres, as given*.
The field keeps your answer for the next runs of the session; **Not known (the network chooses)** lets the fit choose the composition again.
On the command line use `--shape sphere` or `--shape upright-cylinder`. With the shape given, the run still asks when
the fits with and without a paracrystal fit comparably well, or when two solutions of the shape place a value
differently: a broad distribution of small particles and a narrower one of larger particles can describe the same
cut. Given upright cylinders, the doubt that they may stand for spheres is settled: it moves to *Decisions*.

**The table of solutions.** The solutions are ranked by probability **p**, or by **BIC weight** if the sampling of
the posterior did not converge. The BIC weight counts a model error of 5 % of the intensity on every point and χ²ᵣ
does not, so a solution with a higher χ²ᵣ can rank first. Probabilities are relative to the compositions that were
tried; the single solution of a composition you gave has none (*only this composition was tried*). R and D show every
population, in the order of the radii (`3.06 / 6.02`, `49.4 / –`: – for a population without a paracrystal); an h
column appears only when a solution has a cylinder height, since the horizontal cut does not fit heights. The table's χ²ᵣ is
Σ((I − model)²/σ²)/(N − number of free values) over the fitted points, with the curve's σ: the number Fitting shows
for the same solution. Predict parameters leaves out the points below the network's q window (q < q_max/300); the
report says how many (*fitted: 596 of 598 points; 2 below the network's q window*). The run reports the most
probable solution, and the table selects it.

A non-linear value that ends on a bound of its range is not determined by the curve. The table marks it ⚠, and a
warning under the table names it by rank (*⚠ Not determined by the curve (at a search bound) — 1: D, …*); its
tooltip gives the bound (*D at its upper bound*). Such values of the background, the beam tail or the resolution
are named in a plain line under it instead (*Background, beam tail or resolution at a search bound — 4: Tail ν*):
they describe the background and the beam, not the particles. **Fit details** and the report's note column say the same, and
when a population of the reported solution has such a value, a point to check (**Fit**) says so; such values of
the background, the beam tail, the resolution or the diffuse term are a *fit caveat* under *Decisions*. The amplitudes, the background
and the beam-tail amplitude are fitted non-negative and do not count as values at a bound; one that ends at 0 is
named among the report's *Decisions* (*fit caveat: Background at 0, the non-negativity limit*).

When σR/R of the reported solution ended at its upper bound, the cut asks for a wider spread of sizes than the
Gaussian by number of the search gives: the sizes spread widely or not as a Gaussian (log-normal, two sizes), or the
shape is not the model's. **Refine with Log-normal Sizes** under the fit opens that solution in
Fitting with its sizes as a log-normal by number of the same mean and spread by number (**Sizes** *Log-normal, by
number (median)*) and runs Refine at once. Fitting then gives R as the median by number, with the means by number and
by intensity beside it; compare its χ²ᵣ with the solution's in **Results**, and **Undo** brings the solution back.

The reported solution is judged as Fitting's **Results** judges a fit (section 6.5), on the points it fitted with
their σ. With χ²ᵣ above 10 it misses the curve by far more than its noise; with residuals that stay on one side along
stretches of the curve it misses it systematically. A point to check (**Fit**) then says so: with χ²ᵣ above 10 its R
and D are not measurements; with a systematic misfit, check the residuals before quoting them. The R and D rows of
the card carry **!** with the same words, as does a fit that did not converge; for χ²ᵣ above 10 and an unconverged
fit they begin with *not determined (this fit 4.7 nm)*. A run whose only points are such
checks of its fit lists them under **Checks of the results** and is *completed with checks*: there is nothing to
answer, and running it again gives the same fit; a point that asks for the particle shape asks for input. The saved
figure's
title reads *Poor fit · check residuals*. The Bragg rings of a powder or a
calibrant give such a misfit, and so do particles of a shape other than the spheres and upright cylinders that
Predict parameters tries: the point names dome-shaped islands, which Fitting fits as **Hemispheroid**. With a substrate given, the point names first a layer under the particles that the
model leaves out (a film, an oxide, a porous layer) or another substrate: set **Substrate (GISAXS)** to *Not known*
(or take the substrate out of the notes, when it came from them), run again and compare χ²ᵣ; the Yoneda band row of the numbers without a model says whether a less dense layer makes
the band. With χ²ᵣ above 10, or a fit that did not converge, the Results step carries **!** and its line reads
*poor fit with sphere (S) (χ²ᵣ 10.5): its values are not measurements*; the Methods paragraph gives the values without intervals and says why, the report's
posterior table begins with the same words, *fit intervals* reads *none*, and the table of **Save Fit Table…** has
the columns `fit_quality` (*poor*, *unconverged*, *systematic*, *precise* or empty) and `not_determined` (the values the card calls not
determined). When the deviations the noise does not explain are 1 % of the intensity or less, they
are the precision of the data, not a poor fit: the Decisions say so (fit caveat), R and D are usable, and their ± may
be too small.

At level 3, Predict parameters flags a sphere or random cylinder with q_z·R > 1.7 as `qzR_cov` (its interval may
underestimate the uncertainty). When the network chose the composition, the radius then reads *not determined*:
other fits of such a cut often place it elsewhere. With the particle shape given, its row gives the radius to two
digits with *within about 23 % (9 in 10 fits of simulated cuts like this)*: on cuts simulated on Si and fitted the same way (the
right composition given, no substrate), 9 of 10 such radii lay within 23 % of the truth, while their 68 % intervals held it about half the time
(*Physics and Methods* 8.5). When the fit's own 68 % interval is wider than that, the row gives the interval instead
(*5.6 nm · 68 % interval 3.0–10.4 nm*). **Fit details** and the report say such a radius the same way: the Methods
paragraph, the posterior table and *fit intervals* give *5.6 nm (within about 23 %: 9 in 10 fits of simulated cuts like
this)*, without its interval or median. The flag is a *fit caveat* under *Decisions*; a radius that reads *not
determined* is also a point to check, whose next step is to give the particle shape and run again. At levels 3 and 4, an upright cylinder with q_z·R above 2 is flagged `cyl_sphere`, a
possible sphere of similar radius, also when its height is unknown. A radius R or distance D that the curve
determines gives its 68 % interval beside it (*18 nm · 68 % interval 17–19 nm*); without one, its row carries **!**
with *68 % interval unavailable*, unless the range over the probable models follows it. The value of a fit that does
not describe the curve reads *not determined (this fit …)*, without that fit's interval.

The Results tab asks you to choose a model only when another composition has a probability (or BIC weight) of at
least 0.2. It names the competing models with the total probability or weight of each, and marks models whose most
probable solution has D within 15 % of the cut's length scale 2π/q\*. When the reported model has several
solutions, the fit decision also gives the reported solution's own probability or weight. Another solution of
the same model is compared with the reported one, R, h and D of each population, when the curve does not
strongly reject it: its BIC at its own optimum (with the 5 % model error of Predict parameters) is at most 6
above the reported solution's, or its weight is at least e^−3 ≈ 0.05 of the reported solution's weight and its
BIC at most 10 above. A BIC difference of up to 6 is not strong evidence; and with few effective posterior
samples, a solution that fits as well can receive only a small share of the probability, so a share alone does
not decide. If the 68 % intervals of every value of the two solutions overlap, the two starts ended in one mode,
and the decision records the overlap. If the intervals of a value do not overlap, or an interval is missing,
*Needs attention* names the value and the solutions' estimates (**values**); a population with less than 1 % of
the intensity in both solutions is left out. On the public GALAXI frame, for
example, one run found two solutions of the leading model that put the sphere radius at 25.0 and 33.2 nm: the run
reports the first and names the other. Refine from each starting solution in **Fitting** and
compare the fits.

When the reported solution has two or more populations, Predict parameters searches its model a second time from
other proposals of the network (Physics and Methods 9.13). A radius or distance that a solution of this second search
places more than 25 % away and outside the reported 95 % interval, with a BIC at most 9.2 above the reported
solution's or lower, is not determined. *Needs attention* gives both values and the BIC difference (**values**: *R (2)
is … in the reported solution and … in a second search of the same model that fits about as well (BIC … higher)*),
*fit intervals* leaves that value out, and the decisions record the search. The table lists the solutions of the
first search only.

The report gives the refined R, h and D of the reported solution with their 68 % intervals (*fit intervals: R (1)
3.17 [3.04, 3.26] nm …*: the refined value, then its interval). When the posterior's sampling did not converge,
the intervals come from the least-squares errors. A value the Results card calls not determined is not determined in
the report either: *fit intervals* and the posterior table leave out its interval (the table reads *not determined
(this fit … nm)*), the solutions table and the summaries of the solutions write it *not determined (…)* with the
fitted value to three digits, and the D of a population whose R is not determined reads *not determined (this fit … nm; R (2) not
determined)* there and *the radius of these particles is not determined* in the Methods paragraph. The table, the notes, Fit details and the report use the names
of Fitting's Model table: Tail A, Tail w and Tail ν for the beam tail, Diffuse A, w and H for the diffuse term, σ_q,
Scale, and with several populations the
population's number in brackets (R (2), σR/R (1)). The report lists the keys of its CSV and JSON files with these
names. The notes about the background, the beam tail and the resolution follow those about the particles.

R is a radius. The amplitude share of a population describes the fitted signal, not a particle count or a
volume fraction. Brackets show 68 % intervals when available. When the model fails at the cut's q_z·R,
the notes below the table mark that radius: it then does not give a particle size, even with a narrow
interval. Only the fitted points enter χ²ᵣ, and the fitted-curve CSV marks which points they are.

The line of the Results step (*GISAXS — …*) begins with the ordered structure when the run indexed one, with the spacing
of its first reflection (*rings of hexagonally packed cylinders: d₁₀ = 22.008 ± 0.050 nm*); 2π/q* is then left out of
the line, since the strongest maximum of the cut is no spacing of the structure. The line names every radius of the
reported solution with its population
and, with several populations, the population's share of the intensity over the fitted points (the part of the
curve it accounts for), in the order of the radii: *R 5.5 nm (upright cylinder, 10 % of the intensity) / not
determined (this fit 9.1 nm; sphere (S), 90 % of the intensity, other fits of this model give 6.51, 29.7 nm)*; a
record without the share gives the population's weight, its normalised amplitude. A population with less than 1 % of
the intensity, or one the solution does not use, is left out of the line (the Results card shows it as *negligible*
or *not used*). A population with a small share can still have a well-determined radius. A radius begins with
*not determined*, the value of the fit after it, when its 68 % interval spans most of its range, whose interval is not calibrated at this q_z·R (with the shape given, the radius
reads *within about 23 %*, or its wider 68 % interval, instead), that the model does not
describe at this q_z·R, that ended at a bound of its search range, or that the second search of the same model
places elsewhere; *other fits of this model give …* lists the radii that other solutions of the same model, and
of its second search, put there (each value once, see above); *may be biased at q_z = 0* marks a radius fitted at q_z = 0 where that treatment biases it. Other
values of a population at a bound are named in its brackets with their numbers (values of the whole curve at a bound
are in the table and **Fit details**). When another
model has a probability (or BIC weight) of at least 0.2, the line adds *Two models fit comparably well: treat
R as tentative* (with more such models, their number).

**Save Fitted Curve…** (q in Å⁻¹, I, σ and the fit the run reports), **Save Fit Table…** (every solution with its
probability, parameters in nm, the 68 % intervals of R, h and D, χ²ᵣ and the number of fitted points, the values a
second search places elsewhere with their other values in `second_search`, the values at a bound in `at_bounds` and
the reported one in `chosen`) and **Save Plot…** save the results; **Save Plot…** draws
the solution selected in the table as Fitting's **Save Plot…** does: the fitted points with their σ, the points not
fitted in grey, the fit, the residuals (I − fit)/σ under it and, in the title, the state of the fit (*Most probable
of 2 models*, *Poor fit · check residuals*), with the intensity in the cut's unit (*counts/pixel* unless the frame
was normalised), as PNG, TIFF, SVG or PDF. **Refine in Fitting**
opens the prepared curve (the halves chosen) in Fitting. When the maxima are an ordered structure or rings, no
particle model is fitted and the section says why, without the button: give the particle shape and run again if they
come from particles after all.

As for GIWAXS, the report's *Decisions* (**Show the Full Text**) say what the numbers are. q is kinematic. Near
the critical angle, refraction mostly shifts q_z, most at the Yoneda band: by about k·sin αc there, plus up to
k·sin αi when αi is near or below αc; the line gives k·sin αi for your frame (q_y and 2π/q\* barely change). The σ of the cuts, which normalise χ²ᵣ, come from the
recorded Poisson, pixel-scatter or supplied σ model and exclude geometry uncertainty. The intervals of R, h and D
come from the posterior given those σ, so they include neither the geometry nor the choice of model. Without a fitted
model, the ± of the maxima's positions and of the lattice follow from those σ, without the film's αc.

![Results of the automatic analysis of a GISAXS frame](manual_images/en/08_gisaxs_results.png)

*The numbers without a model come first (section 5.4). Then one row per answer, each with its mark, and the points to check; the fits and the table of solutions follow. The calibration, the cut and the full report are under Details.*

**Fit details** (closed under the peak table or the fit table until you open it; it then stays
open for later reports) follows the selected row.

- a peak: the points it was fitted to, with the Gaussian and its local linear background; q, d and
  FWHM with errors; height, area, background and slope; S/N, χ²ᵣ, the fit window, the Scherrer
  size, and where the ring is measured, shadowed or missing on the q map. **Net sector means (OOP/IP)**
  divides the out-of-plane mean intensity per pixel by the in-plane mean at this q after subtracting
  each sector’s background. A ratio above one indicates stronger out-of-plane scattering.
  To assess orientation, check the angular coverage and the uncertainty in the ring analysis.
  The **Fit details** tooltip explains how peaks were found and fitted, including the thresholds used.
- a model solution: every parameter (R, σR/R, h, D, σD/D, the share of the intensity as the Results card gives it
  — the weight, the normalised Scale, in a record without the share —, Scale, Background, Tail A, Tail w, Tail ν,
  Diffuse A, Diffuse w, Diffuse H, σ_q),
  with the 68 % interval of R, h and D, its probability, χ²ᵣ with the points it is of, log RMSE, convergence and time, the points and q range, whether
  you gave the composition or the network chose it, its warnings and values at a bound, and **Show in Fitting**,
  which opens the curve in Fitting with that solution drawn.

**Questions only you can answer** (αi, the energy, the pixel size, the calibration file and its
standard, the GISAXS model) become fields in the Results step, each with the reason under it. If a calibration
list appears, check the measurement log, select the matching file and click **Apply and Run Analysis**.
If the notes mention several different energies in keV and there is no header or explicit energy,
the desktop run pauses: enter the acquisition energy in **X-ray energy (keV)**. Editing notes that
mention an energy clears this answer. On success the line below the notes shows the wavelength in use.
For this and other questions, fill in the fields and press **Run Again with These Answers**
(or `Enter` in a field).

**While it runs** the right side switches to Results. A panel shows the step in progress and the
time, and ticks off the phases. During the model fit of a GISAXS cut, which takes a minute or more, the line also
says what the fit is doing — the network suggesting particle models, fitting them, the 68 % intervals of the
solutions — with the composition or solution under way, and the leading model so far. **Stop** (in the panel and the command bar) ends the run before
its next step. The geometry fit and the model fit of a GISAXS cut end at their next round, within
seconds; other steps are short and finish first. The panel says which, and afterwards whether the run stopped
before a step or during one (*during: Fitting the geometry to the rings of the standard*). What was found is kept:
**Save Report…** or **Discard**. **Discard** removes the stopped run's results; the results from before it come back
while Analyze's inputs are still theirs. A particle shape or substrate you gave keeps its field after a stop before
the fit, and running again uses it.

**The Results tab, from the top:** the outcome line and **Save Report…**; one row per answer, with its mark —
✓ determined, ! to check, — not available — and its value (GISAXS: the length scale 2π/q\*, the model, R and D of
each population, the fit's χ²ᵣ and αi; GIWAXS: the peaks, the phases, f and the pole fit of each analysed ring,
and αi), the details on hover. A value the curve does not determine begins with *not determined* and gives the
value of the fit shown after it (*not determined (this fit 9.1 nm; others of this model 6.51, 29.7 nm)*); **Fit
details** and the solutions' tooltips give it the same way (*not determined (this fit 9.1 nm)*), without an interval
or a median. The D of a population whose R is not
determined is not determined either: its row gives no number (the fitted one, which holds only for the radius the fit
assumed, is in the tooltip) and points to the length scale 2π/q\* above, which is not necessarily the spacing. A D whose σnn/D
is at its upper bound is not determined either (the curve shows no neighbour order). A D that the second search of
the same model places elsewhere gives that value after its own (*a second search of the same model gives … nm*).
A radius from a fit whose
sampling did not converge, or drew few effective samples, is marked ! with that reason. *(S)* after a shape means a
structure factor: the distance D between neighbours is fitted with the particles; the model row is then marked ! (*tentative: the size of a population is not
determined*): the composition describes the curve, and the model to refine in Fitting is yours to choose. A
population with less than 1 % of the intensity is shown as *negligible*, without R or D. When the probable models
place the radius of the population that accounts for most of the curve differently, by more than its 68 % interval
and 2 %, its R row adds the range (*7.2 nm · 68 % interval 7.0–7.4 nm · sphere · 6.8–8.4 nm over the probable models*; its D
row likewise for D) and the
point to check on the model gives the range of R with the number of models and their weight: the size then depends on the particle shape
assumed, and giving the shape (**Particle shape**) settles it. An
upright cylinder with q_z·R above 2 may stand for spheres of a similar radius: its R row says so and keeps the value,
and the model row is marked ! (*tentative: spheres of a similar radius may describe this cut as well*). When
several models or values fit, the χ²ᵣ row says so; an αi kept against a frame estimate more than 3σ away is marked
!; **To check (n)**, one line per point of *Needs attention*, with what to do next
under it; the peak table or the fit of I(qy) with its solutions; the series hints. **Details**, closed until you open
it, holds where the inputs came from, the result summary, every analysed ring in words, the cut, the points
fitted, the checks with the q map, the geometry and **Report** with **Show the Full Text**.

The GIWAXS **Result summary** (in **Details**) gives the number of indexed and ambiguous peaks and the measured
ring orientations by candidate phase. Read the flags before assigning a phase or quoting an orientation.
When a phase matched some peaks and a clear peak (no warning) matches none of the phases given, **To check** has a
point *Peaks without a phase* with its q and d; the next step is **Phases ▸ Rank Phases…** on a folder of CIF files.
One sentence answers whether the film shows preferred orientation: it counts the peaks that are mainly out of plane,
mainly in plane or in both sectors (a sector at least twice as strong as the other counts as *mainly*; a peak whose
sectors could not be compared is left out). It says *a sign of preferred orientation (texture)* when at least as
many peaks prefer a sector as not, *a weak sign* when fewer do, and *no sign* when none does; an orientation between
the two sectors (around 45°) is not seen by this comparison. The comparison is qualitative: refraction and absorption
also change the intensity between the sectors, and a narrow oriented part of a mostly random film also makes one
sector stronger. When pole figures were measured, the sentence points to them instead of giving its own verdict (when
the two sectors are alike too: tilted planes or a small oriented part do not show in them), and
each phase's line gives the degree: with a determined crystal orientation, the planes parallel to the substrate and
the oriented and random parts of the phase in percent; otherwise why it is not determined, then the orientation factor
f of each of its rings (0 random, +1 along the surface normal, −0.5 in the plane of the film). Rings seen only in the
in-plane sector because the out-of-plane sector does not reach their q on the detector are named in a sentence of
their own: their orientation and their size along the surface normal (a platelet's thickness) are not in this frame,
and any size the peak table gives for them comes from directions tilted away from the normal and is not a thickness. A frame that reaches a higher q_z (the detector higher or
closer to the sample) or a specular scan measures them.

**Save Peak Table…** beside **Peaks** writes one CSV row per fitted peak, with uncertainties (q, d, FWHM and the area),
indexing alternatives and flags. An empty phase and hkl identify an unassigned peak. The comment lines record the source,
geometry, corrections and phase information. **Renaming this file leaves the input paths inside it.**

**Preview peak CSV without paths…** (next to the table) saves `peaks_share.csv`, a
copy with q, d, FWHM, the area and their uncertainties, S/N and the warning flags, but without paths, file
names, notes, phase assignments, crystallite sizes or header values. It goes to the folder Export writes to
(`gimap_analysis` beside the data unless you chose another); **Change folder…** picks another.

In both peak CSVs the comment lines compare the file header (wavelength, distance, αi) with the geometry
used for q: each reads *conflict*, *within tolerance* or *unverified* (no comparison possible). A conflict
calls for a logbook check before comparing q or d.

**When someone sends you a peak table**, drop the single CSV onto **Start** (or select it in Fitting or
Compare): a read-only window lists the peaks with their flags and the checks above them, and your
current data stay in place. `sigma_q` is the uncertainty of a peak position, not an intensity.

![Reviewing a GIWAXS peak table with conflicting incidence angles](manual_images/en/07_peak_review.png)

For the ring marked **Ring with largest fitted peak area**, read the measured orientation factor together with its isotropic reference and
systematic range. A completed run whose only point is the film absorption of a ring lists it under **Orientation
checks**; with other points that qualify computed results (refraction, saturation, a peak edge, a crystal orientation
that is not determined), under **Checks of the results**. These runs are *completed with checks*: the results stand, and the points say what they rest on. When
αi is missing from both the setup and the frame measurement, the report asks for it.

Some GIWAXS defaults can make a number wrong without showing it in the number. The run then lists a point under
**To check**:

- **Refraction**: no critical angle was given and αi is below twice the largest critical angle common at the
  wavelength (about 0.1–0.25° per Å of wavelength, from organic films to lead-halide perovskites). q_z is then the
  kinematic one. The line gives how much too large q_z can be at the lowest peak for a film whose critical angle is at
  that upper end, if the peak lies along the surface normal; in-plane peaks barely move. The size shrinks as αi rises
  above αc. Type the film's critical angle in the field the run offers (from the film's density, e.g. CXRO tables, or
  from the Yoneda band) and run again, or tick **Refraction in the film, αc** under **Corrections**. On the command
  line: `--critical-angle-deg`. When αi was kept as entered (**Keep entered αi**) although the frame gives another
  angle, the line also gives the shift at the frame's angle and asks to settle αi first: correcting q_z at an angle
  the frame contradicts can make the indexing worse.
- **Incidence below αc**: a critical angle was given and αi lies below it. The beam then enters the film only as an
  evanescent wave, and q_z inside the film keeps only the exit term; the line gives the depth within which its
  intensity falls to 1/e (a few nanometres well below αc, tens of nanometres just below it). When the frame's
  estimate of αi lies above αc, the line gives it. Check αi against the logbook and **Review αi**; if αi is right, the
  rings come from the surface layer, otherwise set the right αi and run again before quoting the out-of-plane d.
- **Film absorption**: no film absorption was entered, so f uses the intensities as measured (the thin-film limit).
  The run also computes f with the absorption of a film much thicker than its attenuation length × sin αi divided
  out (the thick-film limit), from the pixels with αf ≥ αi; the two are compared over the same |χ| bins. When they
  differ by more than 2σ_f and by more than 0.05, the line gives both. A ring whose f lies outside −0.5 to 1 is not
  compared (the χ range has its own point). Thin organic films lie near the
  thin-film limit; thick films and films of heavy elements approach the thick-film limit. Enter the film thickness and
  attenuation length (or δ and β) under **Intensity corrections (GIWAXS) ▸ Absorption in the film** and run again, or
  report f as this range.
- **Saturation**: saturated pixels that are not isolated (two side by side, or one next to a pixel above half the
  level) lie within q ± FWHM of a peak. Its height and area are then too small and its orientation looks more isotropic
  than it is. The level is the maximum of **Valid raw intensity** when one is set, else the full scale 2ⁿ − 1 of the
  detector's counter when a single frame reaches it. A frame without a known full scale (floating-point or processed
  frames, sums) is not checked; **Decisions** says so.
- **Peak edge**: a detector gap, the beamstop or a mask edge crosses a peak (the share of valid pixels changes by more
  than 20 % across q ± FWHM, or by less where it changes I(q): on a textured ring a gap tangent to the rings along the
  surface normal masks their bright part and makes a step in I(q)). Its position, width and area in I(q) are then
  partly those of the edge.

**Checks** and the report's peak table also note a peak on less than 25 % of its ring (the detector covers less than
a quarter of |χ| 0–90° there): its area, width and orientation rest on a small part of the ring; and the peak whose
spacing set the detector distance (**Distance from a known peak**, section 4.2): it is the *calibration reference*,
so its q and d are not measurements.

**Whose results.** The results belong to the frame they were run on. While a run lasts, the file
list is locked. When you show another frame, the Results step says which frame the results are
from; they come back with that frame. **Save Report…** writes one file, in the format chosen under the file type of
its save dialog: **Web page with pictures** (`.html`, the default) or **Markdown text** (`.md`) to read the results,
or **Replayable report** (`.json`) to repeat the analysis later. Save it once for each format you need.
Both readable formats carry a section **Mask** and a section **Record**: the GIMaP version, the input file with its
SHA-256, the calibration file with its path and SHA-256 when the run took the geometry from one, the
instrument profile with its source (a profile made from a file names that file's path), and the
corrections (background, gap guard, bad pixels, intensity corrections).
Their section **Methods** holds the frame's paragraph (as **Copy Methods Text** in Export gives it) and, after a fit
of a GISAXS cut, the Methods and Results paragraphs of the solution the run reports, as Fitting's **Copy Methods
Text** gives them for a solution of **Predict parameters**.
If the instrument profile has a single recorded calibration file, the input list also includes
the path and SHA-256 captured with the frame.

The sum the automatic analysis sets is for the frame it analyses. A Series map, Batch Export and Send
Series to Fitting do not use it (their dialog and the Series tab say so); to sum there, set **Data ▸
Frames ▸ Sum** or **Sum** in the **Series** tab yourself.

**Ask AI…** lets an AI do the same with the same tools while you watch (chapter 10).

### 5.6 Series map and stages

With several frames listed — files, a folder, or a multi-frame NeXus/HDF5 file — the **Series** tab
shows one curve of every frame as an intensity map against frame and q.

For data from several folders, build a map of one experiment at a time when local
calibrations differ or a single frame supplies an angle override. Select the corresponding
frame and range, or use Batch Export to enter the angles separately (5.7).

A warning above the map lists the frames whose file records a different wavelength or detector distance:
their rows can look like their neighbours while their q scale differs. After changing the geometry,
build the map again.

![Wavelength warning above the Series map](manual_images/en/09_series_header.png)

![The Series map of an in-situ run](manual_images/en/09_series_map.png)

*Six frames in one NeXus file: the public GALAXI frame with a synthetic pair of side peaks on the Yoneda band. The peaks move outwards and are brightest in frame 5. The map and the
curve below it show the selection. The detector still shows frame 1. The trace at the bottom peaks
in frame 2 because it averages a fixed q window that the moving peak passes through.*

1. Choose the **Curve** (GISAXS: the horizontal cut by default; GIWAXS: I(q); every region's I(q)
   and I(χ) are in the list).
   Set **Sum** to add consecutive frames (this also sets the group size in Data and Batch Export);
   **Keep 1 in 2** and so on keep every n-th group, **Keep all** every group. With five exposures,
   summing pairs gives two full sums and a last row of one exposure.
2. Press **Build Map**. Each retained frame or sum is reduced with the current
   settings; the map grows as frames are done. A long run — more than 300 rows while **Keep all** is chosen — is
   first built as a preview of about 200 of them, evenly spread: the note under **Keep all** says so beforehand,
   and the line above the map reads *Preview of a long run: 1 in 10 frames (200 of 2000)* with
   **Build with every frame** beside it. The stages and odd frames of a preview say that they were found on 1 in n
   frames — a short transition can lie between the frames kept, so build the range of interest with every frame
   (Options ▸ Frames) before citing its boundaries — and the exports name the preview. A Keep 1 in n you choose is
   kept as it is, and a watched run is never previewed. A monitor of the log chosen on a preview is matched again to
   every frame once they are built (the map is then built twice: first without the monitor, then divided by it;
   stopped before, it stays undivided until the monitor is chosen again).
   Zoomed in on some rows (the mouse wheel over the map, with Ctrl or after a click on it), the line above it offers them:
   *Frames 1180–1420 in view:* **build them with every frame** sets Options ▸ Frames to them, Keep all, and builds them all;
   **Batch Export them…** opens Batch Export for those frames only, its first line saying *Frames 1180–1420 of the
   list*. A map of a part of the list says so, with **All frames** to build the whole run again. **Batch Export…** of
   the Series tab takes the frames of Options ▸ Frames as well. The frame numbers stay those of the list. On an I(q)
   or I(χ) map of GIWAXS frames, **Orientation…** next to it opens Batch Export with **Fitting ▸ Orientation of the
   I(χ) ring** chosen: Hermans f and rDoC of the ring in the purple band over I(q), in every frame, with their
   errors, in a table and a plot against the frame axis (section 5.7); without a ring in that band, it says to drag
   the band onto one first. Long series use several low-priority processes;
   progress, time left, **Pause** and **Stop** are shown, and rows already done stay. A growing map (also one a
   folder watch adds to) is drawn again at most once a second. A map of more than 1 000 rows is put together in the
   background and then shown, less often the longer that takes, so the window stays free to use. It grows from the
   map drawn before: only the rows that arrived are added, the same map as one put together whole. On a busy
   computer a map of 50 000 rows of 1 000 points is put together in about 0.25 s (put together whole: 2 s), drawn about once a
   second, the window busy for 0.1–0.25 s each time; it takes about 1.3 GB of memory, also at its peak (put together
   whole each time: up to 2.3 GB). Zoomed in on the last 1 000 rows of such a map, a redraw or a zoom step draws only
   the part in view and around it: about 15 ms (drawing the whole map: 0.45 s), the picture the same. A map of a curve, halves or
   Sum chosen is put together whole.
3. Click a row in the map or drag the horizontal band. The curve appears below.
   The two frame numbers above the map say what is shown: **Map frame 5 · Image frame 1** means
   the detector still shows frame 1. The number after **Map frame** is a box: type a frame number and press Enter,
   or step with its arrows or Up/Down — on a long map a row is only a few pixels high. **Show frame 5** (for a sum, **Open selection**) loads its image
   with the series cut. Frame 5 of a multi-frame file has index 4 in exported names (`_frame0004`).
   **Pin** beside the curve keeps the frame's curve on the plot while you pick others, to compare up to 8 frames —
   the start, middle and end of a run, or a few films listed together. Each curve is named by its frame and its value
   on the frame axis (*frame 4 · 85 °C*); the map marks a pinned row with a dotted line in its curve's colour. Its
   arrow: **Pin Every Frame** (a map of up to 8 rows), **Unpin All** and **Offset Curves**, which shifts each curve
   above the one before (× 10 on a log intensity axis, by the largest span of a curve on a linear one) and says so in
   its name. With frames pinned, Export ▾ has **Shown Curves as Figure… / as Table…**: the plot as shown, and one
   table with a column of intensity for each frame, as measured (no offset). **Shown Frames as q Maps…** draws the q
   maps of those frames side by side in one figure (up to 4 in a row, at most 3 × 3): each frame analysed again
   with the settings of the map, every panel on the same q limits with equal q units on both axes, and one colour
   scale — the q-map limits on screen when Levels is not on Auto, else 1–99.7 % of the intensities of all panels
   together (above zero on a log scale). Pixels without data, such as the missing wedge, are left blank. Each panel is
   titled like its curve; a `.json` beside the figure names the frames, the colour scale and the settings. When the
   frames have different exposure times and the intensity is not divided by them, a line says so: their colours
   differ by that too. Clicking the entry again while it draws stops it.
4. Drag the vertical band to pick a q window: further below, against frame, the **Mean intensity** or
   the peak in the window — **Peak position**, **Peak spacing d (Å)** (on a GISAXS frame **Peak length 2π/q (nm)**),
   **Spacing change Δd/d₀ (%)**, **Peak width
   (2.355 σ)**, **Peak area**, **Peak height** (centroid, d = 2π/q of the centroid and its change from the first frame
   with a peak in the window, 2.355 σ, area and height after a straight background; they carry no uncertainty — a
   fitted position, d, Δd/d₀ and FWHM with their errors come from **Fit Peak…** beside the trace, which opens Batch
   Export with **Peaks in a window** set to this window). The window's area is smaller than a fitted one: the window
   cuts the peak's tails and the background line goes through them (for a Gaussian peak, a window twice its FWHM wide
   keeps about 80 % of its area, three times about 97 %); its changes from frame to frame and a ratio of two windows
   hold while the peak keeps its width. d and Δd/d₀ need a map along q; for frames at grazing
   incidence a line under the plot says that a change of the sample's height moves every peak too (*Physics and
   Methods* 11.20), or, for a map whose batch aligned the distance to a reference peak, that this is corrected and
   that the reference's own thermal expansion enters Δd/d₀ with the opposite sign. A new map starts with a window of 11 points
   where the series changes most, centred on the highest point of the last frames there; a **Peak position**, **Peak
   spacing d (Å)**, **Spacing change Δd/d₀ (%)** or **Peak width (2.355 σ)** trace starts instead on the strongest peak of the first
   frames (its title says *the strongest of the first frames*), the peak Δd/d₀ refers to, since a phase that appears
   later is where the series changes most; when the first frames have no peak (an amorphous start), it starts where
   the series changes most too. A peak wider than 11 points, such as a small-angle correlation peak, gets a window of
   its own width over its whole path through the frames, so that it stays inside while it moves. A peak that moved
   from elsewhere is not in the window of the largest change in the early frames: while it is shown, a peak trace's title says *where
   the last frames change most*, and a line above the plots says what to do for a peak that moves: set a window over
   its whole path (**Window…**, or drag on the map), with one peak and background on both sides. When the window
   holds a peak in some frames but not in others — its largest value at an edge of the window, or nothing above the
   noise — that line names those frames: there the peak may lie outside the window, or not be there yet. A position,
   d, Δd/d₀ or width trace leaves those frames out (the centroid of noise is no position). A window you
   chose is kept when the map is built again (after Batch Export, for example). A window in a detector gap, or outside
   the data, has no value, and the plot says so.
   **Window…** takes both edges in the units shown, for the mean intensity too (Return in the lower edge moves on to
   the upper edge; **OK** waits until the upper edge is above the lower one). For a peak, include one peak and
   some background on either side throughout the series. A row needs at least five finite points and some intensity above the
   straight background; the title counts the rows with a result. When frames have saturated pixels inside the
   window, a line above the plots names them: their height, area and mean intensity are too small there, their width
   too large (for **Ratio of two peak areas**, in either window: the ratio of those frames is not to be trusted).
5. **Export ▾** (once a map is built): **Map as CSV Table…**, **Map as Figure…**, **Stages as
   Table…**, **Selected Frame's Curve as Figure… / as Table…** (with frames pinned: **Shown Curves**, and **Shown Frames as q
   Maps…**), **Trace as Figure… / Trace as
   Table…** (the value of the lower plot for every frame), **Map and Trace as Figure…** (one figure: the run along
   x — frame, time or a logged quantity that only rises or falls —, the map's axis up and the trace below on the same
   x; events as dashed lines, a pause of the run blank), **Peak in the Window as Table…**, **Save Results
   Database…** (every frame's curve into `gimap_series.sqlite`, which Compare reads, with the fits of *Results: batch
   fitting* when a Batch Export fitted the frames; added to a database that is there, a frame recorded before
   replaced) and **Timeline as Table…**.

The record beside the peak table or a peak trace gives the window, the usable points per row and how
many points at each end were averaged for the straight background.

![The timeline under the Series map](manual_images/en/09b_series_timeline.png)

*The same six frames. The lower plot compares each curve with the preceding one. The largest
change is from frame 5 to frame 6, when the peaks move back towards the centre.*

The neighbour-frame comparison follows the Timeline in Xi-cam. [Xi-cam, section 3.4](https://journals.iucr.org/s/issues/2018/04/00/xe5032/)

**The timeline.** The drop-down of the plot under the map also has **χ² to the frame before (timeline)** and
**χ² to the reference frame (timeline)**: for every frame, how far its curve is from the one before it, or from
the reference frame (**Options ▸ Reference frame**, the first by default), in units of the noise of each x
column, which is taken from the series itself (in blocks of consecutive frames for a run of 100 frames or more, so
that a run whose intensity grows keeps its level). Two frames that differ by noise alone give about 1; a transition
stands out as a peak. Frames that show no noise from one to the next (synthetic, interpolated or smoothed data) give
values far above 1 that mean nothing; the title then says *compare the shape, not the values*. Dashed lines mark the stage boundaries, ▲ the jumps (the frames where the series changes at
once) and × the odd frames. **Click a point** of the plot under the map — of the timeline or of any other trace —
to pick that frame and show it in Analyze. **Timeline as Table…** writes per frame both χ², whether it is a jump,
its stage and whether it is odd. How it is computed: [Physics and Methods, section 11.12](Physics_Manual.md#1112-the-timeline-how-far-each-frame-is-from-its-neighbour-and-from-a-reference-frame).

**Which peak lies nearer the surface (frames at several incidence angles).** When the rows of a map hold three or
more incidence angles — a scan of αi, or **All angles** in the **αi** list — a line above the map says so, with the
link **Plot against αi**; **Frame axis** also offers **Incidence angle αi (°)** and **Penetration depth Λ (nm)**, and
the options show **Film**. Choose **Ratio of two peak areas
(A / B)** in the drop-down of the plot under the map: the cyan band is window A (**Window A…**), the pink band window B
(drag it, or **Window B…**). Unless you have set window A, it starts on the most prominent peak of the mean curve, and
window B on the next one; each is three widths of its peak wide, so that the straight background under it runs beside
the peak. A window that holds no peak in any frame is said under the plot instead of a conclusion: move it over one
peak. Each point is the peak area in
A divided by the one in B, with its error from the noise of the frame; against αi a dashed line marks αc once the
film is set. The beam, the footprint and the transmission at the surface cancel in the ratio, so it changes with αi
only when the two reflections come from different depths. The sentence under the plot says, for example, *A / B
falls from 1.3293 ± 0.0041 at αi 0.08° to 0.3531 ± 0.0026 at 0.3° (Λ 3.23 → 175 nm): the peak in window A comes
more from near the surface than the peak in window B*, or that A / B does not change with αi beyond its errors —
then also whether the angles cross αc, lie all above it (add angles below αc) or all below it (add angles above
αc). It names a depth only when the shallowest and the deepest angle differ by more than three errors and by at
least 15 %, and the ratio rises or falls throughout. A frame whose peak B is not above twice its error has no
ratio; the sentence names its angle. The sentence also says that A / B is not the ratio of the amounts of two
phases: each area carries its reflection's structure factor, multiplicity, texture and absorption. Against Λ spanning more than a decade the axis is logarithmic; a ratio
spanning a factor of 10 or more is drawn on a logarithmic y axis (**Log y**), its error bars too. Choose two
peaks that leave the film at similar exit angles, or at exit angles well above αc; otherwise their exit sides
differ too. No layer thickness is fitted: a surface layer of another density than the film carries a field of its
own (standing waves between the interfaces), which the film's Λ does not describe, and above αc the ratio fixes
only the product of thickness and scattering power; a thickness needs a model of both layers' optics. **Trace as
Table…** writes every
frame's αi, Λ, both areas, the ratio and their errors; its record names the windows, the film and the rule. How it
is computed: [Physics and Methods, section 11.16](Physics_Manual.md#1116-frames-at-several-incidence-angles-depth).

![The ratio of two peak areas against the incidence angle](manual_images/en/series_depth.png)

*Five synthetic frames at αi 0.08–0.3°, the ring at 1.1 Å⁻¹ from a surface layer. The cyan window A holds it, the
pink window B the ring at 1.6 Å⁻¹ of the whole film. A / B falls as the wave goes deeper; the dashed line is αc of the
film set under Film… (open below the plots).*

**One cut for the series.** While the cut is automatic, every frame of the map — and of a Batch
Export, a Send Series to Fitting and a watched folder's export — is cut where the frame on screen is:
for GISAXS the selected horizontal rows and vertical columns, for GIWAXS the ring of I(χ). The rows
of the map then differ only by the sample. The line under the buttons names the cut and where it lies (*Cut of
the series — horizontal cut: rows 202–206, at the brightest diffuse row (Yoneda band) of this frame, for every frame*; without a Yoneda band,
*just above the sample horizon*). A batch started from the map (**Fit Peak…**, **Orientation…**, **Batch Export…**
of the Series tab) is cut as the map was, also after another frame is shown. A cut you set yourself is the same for
every frame anyway. Fitting's In-situ series fits every frame at the exit angle of its own cut (section 6.5).

In GISAXS the Yoneda band can move during a run: the film's critical angle changes as it forms, or αi changes as a
heated stage tilts. After **Build Map** the status line warns when the band of some frames lies outside the held
horizontal cut, or the band of one frame lies far from it (*The Yoneda band lies outside the horizontal cut held at
rows 202–206 in 3 frames (6–8) …*): tick
**Find the cut again in every frame** to follow the band, or keep the cut to compare one exit angle in every frame.
It also tells, as information, when the band moved two detector rows and 0.01° or more from where it lay in the
first frames, which way on the detector (down, towards the horizon, or up), and at which frames most. A change of the
film's critical angle, particles that grow (their form factor pulls the band's brightest row below αc) and a tilt
all move it; **Measure from frame** (section 4.1) on a first and a late frame tells a tilt from the other two by the
reflected beam or the shadow edge (an αi read from the band moves with the band and comes out low late in a growth). A project opened again says the same, and the exports of the map record the move
([Physics and Methods, section 11.17](Physics_Manual.md#1117-a-yoneda-band-that-moves-during-the-run)).

When αi was entered or comes from the instrument profile (not from each file's header or name), the map also measures
αi in every frame of a GISAXS or GIWAXS series, from the specular spot and the shadow edge, and never applies it. A
frame taken at another angle — an alignment frame left in the folder, a stage that slipped — is named in the status
line (*Frame 4 gives αi = 0.5004 ± 0.0065° (from the specular spot), not the 0.4° set in Geometry …*). If the logbook agrees,
leave it out of the map (**Remove frame**, or **Choose Frames…** for a file of several frames) and analyse it on its
own at that αi. When all frames give another angle, the line says their median once: enter it under Geometry and
build the map again. Differences below 0.03° or within five of their errors are not said for a frame alone; three or
more frames in a row that all lie on the same side of the angle entered are named together when their mean differs
(*Frames 9–12 give αi = 0.3795 ± 0.0031° together …*): a stage that slipped and stayed. A Batch Export with its live
map says the same at the end, and the exports of the map record each frame's estimate.
In a map of the horizontal cut the status line also names the frames whose cut holds the specular reflection
(*The specular reflection lies in the horizontal cut in 3 frames (12–14, αi 0.18–0.2°) …*): in an αi scan the
reflected beam passes through a held cut where αi equals the cut's exit angle, so a stage or odd frame there may be
the beam, not the sample. Odd frames among them say so, a project opened again names them, and the exports
record them (section 5.3).

**What the map shows.**

- Every point is drawn at the x where it was measured: a line sits at its q, and a detector gap stays a
  gap (the exports keep the measured x).
- The frame axis counts the frames from 1, in whole numbers — for one multi-frame file the frame in the
  file, for several files the place in the list. Zoomed in to 300 rows or fewer, every row has a tick.
- For the GISAXS horizontal cut, the box beside the map chooses the halves: **±** both as measured,
  **+** or **−** one half, **|x|** both on |x|, or **mean**. The stages, the traces and the exports
  follow the choice.
- The line above the map says what it holds: the curve, its halves, the frames, the cut and any sum.
  When the settings change after the map was built it says which, e.g. *Built with other settings (incidence angle
  αi) — Build Map again.*; a geometry from another profile names both (after Run Automatic Analysis has saved the
  calibration it found as a profile, for instance).
- **Wide** gives the Series tab more room; the frame's curve and the trace below the map grow with it.
- **Frames at several incidence angles** (a reference angle and short looks at other angles between spray
  pulses): the cut lies at the same detector rows in every frame, which is another exit angle at another αi, so a
  map holds one angle — by default the angle of most frames. The **αi** list beside the line above the map shows
  another angle's map, or **All angles**; the line says *αi 0.4° only (12 frames at other angles …)* and the
  exports say which angle the map holds. Frames written while watching join the map of their angle. A scan in which
  every frame has its own angle stays one map. The angle of a frame is its nominal αi: typed, from the header or
  side file, or from the profile.
- **Frames of different exposure times** (0.1 s during spraying, 1 s afterwards) while **Normalisation ▸
  Exposure t_exp** is off: a note under the line says so; its link **Divide by the exposure time of the file header**
  turns the exposure on and builds the map again.
- **A beam monitor that changes** by more than 10 % over the frames (a ring current that decays or is refilled, an
  ion chamber) while the frames are divided by no monitor: the note names the header value and its range, since a
  change of the beam would look like a change of the sample; its link **Divide by … of the file header** sets
  **Normalisation ▸ Monitor** to it and builds the map again. A monitor that counts over each exposure (an ion
  chamber counter, with exposures that differ) is judged by its rate per second, and its link **Divide by … in place
  of the exposure time** also turns the exposure off, so that the frames are not divided by the exposure twice.

**Options: frames, cut, axes** (folded under the plots):

- **Frames** first **to** last (*the last*: the last frame listed): the frames a map takes; the line under
  the buttons says so when they are not all. To take every frame again, set the first frame to 1 and the
  last to *the last*.
- **Find the cut again in every frame**: each frame is cut anew instead of where the frame on screen is.
- **Frame axis**: **Frame number**, or **Time (s)** when the frames carry a time (their time stamps, frame × the
  frame period the file states, such as an EIGER's `frame_time`, or else frame × exposure). In a saved picture every row has the same height, so the picture of skipped or
  unevenly timed frames does not show real time intervals; the CSV keeps every row's frame and time.
  EDF headers often give whole seconds; when some time stamps repeat, GIMaP can take the intervals from
  the files' modification times (Physics and Methods 11.1). The note below **Frame axis** names the
  time source, or why seconds are unavailable: **Time (s)** chosen for frames without a time gives frame numbers
  and says so there; frames taken at a constant interval then get their time from **Time Step…** (under **Logged
  quantity**; offered with the step, as *time (min) · Δt = 150 s*), or a log of the run with a time column (**Log File…**) can be the axis. With a log loaded (**Logged quantity**, below), its quantities are
  choices here too. When the file names give a quantity with its unit — `film_T120C_0003.tif`, `anneal_t30min`,
  `cell_-0.2V`, `x12.5mm` — in at least half of the rows and it changes, it is offered as well, as
  **Temperature (°C) · file names**, as soon as the frames are listed; its tooltip shows one name with its value, and
  the note under **Frame axis** says how many frames have one, or, while the axis is the frame number or the time,
  that the names give it. Rows whose name gives none have no value. It is used like a logged quantity (a ramp
  is the axis of the map), and the exports record it. Which names count: [Physics and Methods, section 11.18](Physics_Manual.md#1118-quantities-of-the-file-names-as-the-frame-axis). For frames at three or more incidence angles it also offers **Incidence angle αi (°)** and
  **Penetration depth Λ (nm)**; frames measured in any order of αi keep the map in the order measured, and the plot
  under it is drawn against αi or Λ as points.
- **Film** (frames at three or more incidence angles): **Film…** takes the film's δ and β for the penetration depth
  Λ, at the wavelength of the frame on screen: from a CIF; from its **Composition and density** (a formula such as
  `CH3NH3PbI3` or `FA0.85MA0.15PbI3`, and g/cm³); typed (× 10⁻⁶); or from its critical angle αc, with β = δ / 100
  assumed. With αc alone, Λ is right below αc; above it absorption sets Λ, and a film of heavy elements (Pb, I)
  absorbs far more than β = δ / 100 says, so Λ there comes out several times too large: give the composition when
  the angles reach above αc. A CIF with an element whose absorption GIMaP does not hold also gives β = δ / 100, and
  the dialog says so beside δ and β. The film CIF, δ and β or the refraction αc of Mask & corrections are offered first.
  Until a film is set, **Penetration depth Λ (nm)** under **Frame axis** stays grey.
- **Logged quantity**: **Log File…** reads a quantity logged during the run — a stage temperature, a potential, a
  humidity — and offers each of its columns of numbers under **Frame axis**. The first column that changes along the
  run (by at least 5 % of its typical size) is chosen, passing over columns named like a monitor (ring or beam
  current, ion chamber, `i0`, diode, flux) and clocks; with only a clock left, the clock; with none, the axis stays
  and the note under it asks to choose. Check the choice under **Frame axis**. The file is a CSV
  table with a clock column — ISO times (`utc`, `time`, `timestamp`, `datetime` or `date`), seconds from the map's
  first row (`time_s` or `elapsed_s`), or frame numbers (`frame`) — and columns of numbers, the unit in brackets in
  the column name (`temperature (°C)`) or after its last underscore (`temperature_C`). A scan file of the beamline
  is read too: a DESY `.fio` file, or a SPEC file, where a list asks which scan (`#S`) the run is, the one with as many
  points as frames listed chosen beforehand. A scan file opened or dropped with the frames is taken as the run's log,
  not as a frame; several at once are not taken, and a note says to choose one with **Log File…**. Without a log, the
  line beside **Log File…** offers the scan file beside the frames when it is the only one there, or the only one
  named like them. Its clock is a column of seconds since 1970 (`timestamp`, or SPEC's `Epoch`), else a
  column of seconds from the start of the scan, else a column of point numbers; a scan without either is matched by order, point n to frame n, only when it has as many
  points as the series lists frames, and the line beside the button says so otherwise. Its counters (ion chambers,
  the ring current) are offered like any other quantity. Each frame takes the linear
  interpolation of the two samples around its time; a frame before or after the log, or in a pause of the logger
  longer than three usual steps and 60 s, gets no value and no point. The line beside the button says how many
  frames got a value and why the others did not; when none did, check **Log clock − detector clock** (the log's
  clock minus the detector's, for ISO times and seconds). A quantity that only rises or only falls (a ramp) becomes
  the axis of the map and of the plot under it. One that goes up and down (heating, then cooling) leaves the map in
  the order measured; the plot under it is drawn against the quantity, with arrows in the direction of the run, and a
  click on it picks the frame of the branch clicked. A log that grows during the run is read again whenever the map
  is drawn. The trace and peak tables add the value of every frame as a column, and their records name the file,
  the column, the offset and the frames matched. How it is matched: [Physics and Methods, section 11.15](Physics_Manual.md#1115-a-logged-quantity-as-the-frame-axis-and-the-map-along-the-run).
  **Time Step…** is for frames taken at a constant interval without a clock of their own: the seconds from one frame
  to the next (no value is offered before you enter one; when the frames state an exposure time, the dialog names it
  as the least step, since read-out and pauses are not in the files) give frame n of the list the time (n − 1) × step
  (a row of summed frames: its first frame's), offered as
  **time (s)** and **time (min)** under **Frame axis**, minutes chosen when the run lasts 10 min or more. It is used
  like a logged quantity: in the exports, in **Parameter trend** and in a Batch Export started afterwards, whose
  Fitting inputs record each frame's time, so that a series sent to Fitting has its trend against time. **Clear**
  removes it, as it removes a log.
  **Divide frames by** (under the log, once a map is built): a monitor of the log — an ion chamber before the
  sample (`ion1`, `i0`), the ring current — that every frame is divided by, over its median, so that a beam that
  decays or is topped up during the run no longer shows in the map. Columns named like a monitor come first; a clock
  (a rising `time`, `elapsed`) and a point counter (`pt_no`, `frame`) are not offered. The map is built again; the frame shown and a Batch Export are divided alike, and **Mask & corrections ▸
  Normalisation ▸ Monitor M** shows *Log: …* (choose *Off* there, or **Not divided** here, to stop). The line under it
  says the median and how many frames have a value. A column with a negative value, zero at most frames, or with
  values for fewer than half of the frames (check **Log clock − detector clock**), is refused with the reason. A
  frame without a value, or below 5 % of the median (probably no beam; a counter reads 0 while the shutter is
  closed), is left out of the map with the reason. In a map built with sums, a sum takes its row's value times the
  number of frames. When the monitor
  counts over each exposure (its value follows the exposure time) and **Exposure t_exp** is on as well, the line says the
  frames are divided by the exposure twice. A diode behind the sample also measures the sample's absorption: use a
  monitor before the sample. Frames listed after the column was chosen get no value: choose **Not divided**, then
  the column again. Another log, or **Clear**, turns the monitor off; a settings file or project does not keep it
  ([Physics and Methods 4.12](Physics_Manual.md#412-normalisation-exposure-monitor-transmission-thickness-absolute-scale)).
- **Events**: **Events File…** marks the events of the run — spray pulses, shutter openings — on the map, as a
  dashed line above the first frame measured after each, named by its label. The file is a CSV table with a time
  column (`utc`, `time`, `timestamp`, `datetime` or `date`; ISO times, with or without a time zone) and optionally
  a `label`, `event`, `pulse` or `name` column. A file that grows during the run (the log of the spray controller)
  is read again whenever the map is drawn. The line beside the button says how many events lie on the map; when none
  lies within the frames' times, it says to check the clocks (the files' times come from the computer that wrote
  them). The exports list the events with their frames (`events`).
- **Stages compare**: **The whole x axis**, or **The x range shown in the map** (zoom the map and the
  stages follow). When a new map of the same frames gives other stages, for example after a Batch Export built the
  map again with the cut it followed, a message names the stages before and now.
- **Show the picked frame's image**: picking a row also shows that frame in Analyze.

The map is an image like the detector: Log, colour map and Levels work there too. The readout shows
frame, file, x and intensity. Over the trace under the map, the readout gives the measured value of the nearest
frame and its file, or *No measured point here* for a frame without a value. The map belongs to the list it was built from: list more files and it
stays, marked as the map of the earlier list; **Clear** under the frame list removes it.

**Names of the exports.** Every file is named after the series, its curve and halves —
`<series>_<curve>[_<halves>]_map.csv`, `…_map.png`, `…_trace_<value>.csv`, `…_peaks.csv`, `…_stages.csv`
— and the frame picked after that frame, as Batch Export names it (`<frame>_<curve>[_<halves>].csv`).
Every table says in `#` lines which curve, halves, frames and cut it holds, the sampling step (`sampling
step: N`, every N-th frame or sum; 1 for every one) and the background frame subtracted with its scale (or
`none subtracted`), with a JSON record of the settings next to it. The stages and peak tables also have the frame's
time (`time (s)`) when the frames carry one and the logged quantity of the frame axis when a log is chosen. The peak
table leaves the position and width blank in the frames the trace leaves out (no peak in the window while other
frames have one, or no beam); their area and height stay.

**Results: batch fitting.** When a Batch Export fits every frame (section 5.7), a panel *Results: batch
fitting* appears below the map. Each frame done adds a row with its parameters, state and any reason it
failed. Select a row to see the points actually fitted with the model over them (for the orientation of a ring,
N(χ) with the pole model), or open **Parameter
trend** to follow one parameter against the frame axis of the map: the frame number, or the time or the logged
quantity when **Frame axis** shows one (Xc against temperature, for example). A value with an error has a 1σ bar.
A peak of a window fit is named by where it is, the median of its fitted centres (*peak 2 (q ≈ 1.000 Å⁻¹) area*), or,
when its centres move by more than a tenth, by their span (*peak 1 (q 0.022–0.058 Å⁻¹) d (Å)*); its area is in the
units of I(q) times Å⁻¹.
Each peak's d is also offered as **Δd/d₀ (%)**, its change from the first fitted frame in which the peak stands out
(area at least 3 × its error) with the error of both. Frames in which it does not stand out are drawn hollow, without
a bar; the **State** of a frame in which no peak stands out is *Not significant*. The
line under the plot gives d₀ and its frame, and for frames at grazing incidence says that a change of the sample's
height moves every peak too, with how far 10 µm can move d at the frames' αi and distance (up to about 1 % at
αi = 0.2° and 300 mm), unless the batch aligned the distance to a reference peak (**In-situ corrections (reference peak)**). Its **Save** menu writes it as a figure (**Plot as Figure…**) or its values as a table (**Curves as Data…**), named
after the batch and in its folder. It works also when the fitted curves are not
exported; q is in Å⁻¹ and lengths in nm.

**Fit trend** (folded under the Parameter trend) fits a model to the parameter shown between **Fit from** and
**Fit to**: a **Straight line**, an **Exponential approach**, **Avrami (JMAK)** for a transformation against time
(t₀, its start, is set beside it), or a **Power law** (x₀ beside it). Hollow points (a peak that does not stand out)
are left out. The fitted curve is drawn dashed over the points, and the line under it gives the answer first, with its range, points and χ²ᵥ, e.g. *Avrami (20–300 s,
t₀ = 20 s, 45 points): n = 2.15 ± 0.09, t½ = 64 ± 2 s after t₀ (half transformed at 84 ± 2 s) …*; t½ counts from
t₀. A straight line through Δd/d₀ against a temperature in K
or °C gives the apparent thermal expansion α along that spacing in 10⁻⁶ K⁻¹. When the points cannot settle the
model, the line starts with *Not determined* or *Not fitted* and says what to change (extend Fit to, set t₀ to the start of growth,
try another model); what may mislead (a χ²ᵥ far from 1, frame numbers used as time, a peak area taken as the fraction
transformed) is said below it. n depends strongly on t₀: when the points put the start of growth elsewhere, the line
below gives that t₀ with the n and t½ it yields, and **Use t₀ = …** beside it sets t₀ if the transformation began
then. When they agree, a second line gives the fit with t₀ fitted as well: its errors include the uncertainty of t₀,
which those of a t₀ you typed do not, so quote it unless t₀ is known from the experiment. Avrami needs time on the
axis (**Frame axis**: Time, or a logged time); against a temperature it says so instead of fitting. The saved table then has a `fit` column and the
fit's parameters, α and the notes in `#` lines. Physics and Methods 11.21 gives the models and limits.

The results stay after Pause, Stop or the end, until **Clear**,
a new batch fit or another import selection.

**Stages.** Stages follow the shape of the curve, so the overall intensity may rise and fall within one
stage; the intensity trace locates a maximum at a given q. A stage has at least five usable frames, so a
series needs ten frames for a second stage.

As soon as the map is built, GIMaP cuts the series into stages and marks odd frames
(coloured stage bar, dashed boundaries, red arrows; the **Stages** row; folded *What changes, and
the odd frames*; **Change along the series** in the drop-down of the plot under the map). **Leave the odd frames out of
Batch Export** skips them in the next Batch Export of this list. **Send to Compare** (or **Analyze ▸
Send Series to Compare**) puts the series beside others. How stages and odd frames are found, and how to
read them, is in chapter 7. The stages of a growing map (a batch, a watched folder) are looked for one map at a time:
when one search ends, the map shown then is searched next. A search of a few thousand frames can take 10–30 s, and
a map that has grown meanwhile shows its stages only once a search of it ends — when frames come more slowly or
stop.

### 5.7 Batch Export

Batch Export reduces every imported frame with the current settings and writes what you choose.
Set up one frame (geometry, mask, cuts), then export all of them the same way.

A GISAXS or GIWAXS frame needs αi: while the frame on screen is a 0° preview (no αi in the file header, the
instrument profile or the field), Batch Export and Send Series to Fitting do not open. They say so and put the
cursor in the αi field above the image; enter the angle from your notes and press Enter, and the dialog opens.

**Two experiments in one export.** When an αi you entered would be used for the frames of several
folders, the dialog shows **Incidence αi (°) for each folder**, with that angle filled in for every folder.
Match the folder and the first ten characters of the calibration’s SHA-256 to your records, and correct each
angle in degrees. The angle at the top of the main window belongs to the current frame; the batch does not
change it. When the angles come from the file headers or the profiles, each folder uses its own calibration
without this question, and the record says which.

**Several PONI files beside the images.** Files that hold the same calibration count as one. When a folder
holds calibrations that differ, choose the file for the whole folder in **Calibration and αi (°) for each
folder** using the name, distance and fingerprint. If the set-up changed within one folder, load just the
files that share one calibration and repeat for the other groups.

![Checking the calibration and incidence angles of two folders](manual_images/en/10_batch_angles.png)

If each frame has a reliable header or profile, choose **Use frame headers or profiles instead (0° if
missing)**. The entries are for this run only; a general set-up is loaded or saved outside this dialog.
For detector pictures or converted frames alone the angles can stay blank.

With different calibrations or angles, the dialog preselects per-frame curves instead of one table for all
frames, and no combined live Series map is built. After the export, the panel groups the frames by folder
and the settings used (count, αi, calibration, distance and fingerprint), and lists failed frames.
When the geometry conflicts with a file header, the panel, `README.txt` and the comment lines of the
combined table name the affected frames.

The dialog says where each folder of frames gets its geometry: *geometry from LaB6.poni beside them*, *profile
“…”, as the frame on screen*, or *the profile picked or the one that fits their detector and size, read frame by
frame; a frame without one gives no q curves*. The first two are in grey (nothing to check); the last, which may
leave frames without q curves, stands with the other warnings. For a single folder without a calibration choice the summary line names the geometry of the frame on screen. When
no frame has a geometry available, you can still select **Each frame: picture of the detector image**
or convert detector frames. Turn off reference-peak corrections first. Curves, q maps and fitting need geometry.

To compare the pictures of frames taken with the same exposure and corrections, set limits that include the
peak of the brightest frame and choose **The limits on screen, the same for every frame** under **Pictures ▸
Colour scale** (preselected when you fixed the limits on this file list); per-frame limits can give unequal
intensities the same colour. With fixed limits the batch record counts, for each frame, the pixels below
and above the limits. The colour scale does not change the values in converted frames.

![The Batch Export dialog](manual_images/en/10_batch_export.png)

*Every option shows the file it writes. The Cuts row names the cut every frame gets; the Summary says how many
frames, which curves and about how big and how long the export is.*

**Where to start it:** **Batch Export…** in the command bar or **Analyze ▸ Batch Export…**
(`Ctrl+Shift+E`), **Batch Export N Frames…** under the file list, **Batch Export…** in the Series tab, the
Export step or **Export ▾**. For a folder of raw frames, **Analyze ▸ Batch Export a Folder…** or the Start
page opens the folder and then the dialog, once its first frame is analysed.

**Matching files to frames.** Sources whose files would get the same name (the same file name in two
folders, `scan.tif` beside `scan.cbf`, or a frame name that a multi-frame source also generates) get a
suffix after the name: the shortest part of their folder path that tells them apart (`scan_2_left`), and a
number (`_1`, `_2`) when the folders do not. Tables and titles write it in brackets (`scan_2.tif (left)`);
`source_suffixes` in the batch record lists which source each suffix stands for. Every other source keeps
its name. Frame numbers keep their original positions even when
a frame fails. Stopping keeps the frames completed.

**The dialog:**

- Top: **Frames** (**Every** n-th listed frame), **Settings** (a summary, with **Load Settings…** /
  **Save Settings…**; it names the geometry, with the calibration file an instrument profile was read from, as
  *profile “Detector 981×1043” · from lab_geometry.poni*; for GISAXS and GIWAXS it gives αi and, when nobody typed
  it, where it came from: the instrument profile, the file, or measured on the frame), **Cuts** (the cut every frame gets, with the box **Find the cut again in every
  frame**, section 5.6), **Speed**.
- Middle, four groups:

| Group | Options | Files |
|---|---|---|
| **Data (numbers)** — CSV (comma), TXT (tab) or DAT (space) | **All frames in one table per curve** (x first, one column per frame); **Each frame: its curves, with error bars and pixel counts**; **Each frame: its q curves as NXcanSAS (.h5)** (section 5.8; always HDF5, whatever the format); **Each frame: the curve for Fitting**; **Each frame: the q map as numbers**; **Each frame: the unwrapped χ–q map as numbers** | `<name>_<curve>_frames.csv`, `curves/<frame>_<curve>.csv` (+ `_analysis.json`), `nxcansas/<frame>_nxcansas.h5`, `fit_input/<frame>_fit_input.dat`, `maps/<frame>_qmap.csv`, `maps/<frame>_cake.csv` |
| **Pictures** — PNG, TIFF, SVG or PDF | **Each frame: picture of the detector image**; **Each frame: picture of the q map**; **Colour scale**: each frame its own limits (1–99.7 %), or the limits on screen for every frame (comparable pictures) | `images/<frame>_detector.png`, `images/<frame>_qmap.png` |
| **Converted detector frames** — TIFF, EDF, NumPy or HDF5 | **Each frame: the detector data in another format** (values as read: modules stitched, frames summed; in the type the file stores, with the gap codes and the pixels without data marked as the Format Converter writes them, section 9.1; pixels left out only by the hot-pixel test or a drawn mask keep their values) | `frames/<frame>.tif` |
| **Curve for Fitting** (GISAXS) | **Halves of the cut**: **Mean of both halves**, **q > 0 half** or **q < 0 half** — what the model fit takes in every frame | (named in the curves for Fitting) |
| **Fitting (optional)** | see below | `<name>_peak_fits.csv`, `<name>_gisaxs_numbers.csv`, `<name>_model_fits.csv`, `<name>_window_fits.csv` or `<name>_orientation_fits.csv`, with a `.png` |

- Bottom: **Save to** (**Browse…**; the first time the folder Export writes to, `gimap_analysis/` next to the data
  unless you chose another with **Export Folder: …**, then the last folder used; **Next to the Data** goes back to the folder beside the files, and a folder used last for
  other data is marked so) and **In a subfolder named “`<name>`”** (on by default). The line below says
  where the files go; **Export N Frames** starts the batch.

**Before it starts**, the **Summary** says how many frames, which curves and halves, and about
how big and how long the export will be (the cut is said by the Cuts row; what each file is, by `README.txt` in the
folder). With **Particle model of the horizontal cut**, the fits take most of the time, one frame after the other: the
estimate counts about 3 min per frame when the network chooses the composition and about 1 min for one model, or
what the last fit of that model took in a batch of this session, and says which. While a frame is fitted, the
panel reads *Fitting frame 2 of 3: … (1:05) …*. While the frame on screen is read again without the sum of the
automatic analysis, the Cuts row says so and Export waits. A folder that cannot be written is said at
once, with Export off. When the folder holds an earlier export of the same data (or curves for Fitting),
Export asks **Replace**, **Keep Both in a New Subfolder** or **Cancel**. The question names what Replace
would remove. `Enter` answers Replace when this export writes every such kind of file again, otherwise
Keep Both.

For tables, per-frame curves and NXcanSAS files, tick the curves you want (**All** / **None**). In a table of all
frames, frames with the same points are put side by side. Frames whose points differ only slightly
(rounding, a few missing columns) are matched row by row. Frames on grids that really differ are interpolated
onto the first frame's x, without crossing a gap or extrapolating. The table header says which. The
folder always gets `README.txt` (what each file is, the curve names, the units, the geometry of the first frame
with its calibration file and αi and where it came from, the cut, the sum, the frames that failed, for **Numbers
without a model** whether the Yoneda band moved along the frames by more than 3 times its error, with a live Series
map what it finds after the batch — frames whose αi, measured in the frame, differs from the angle entered, a Yoneda
band outside the cut held, frames odd for their shape or intensity — under **CHECK** (the tables name them in `#`
lines), and the Methods paragraph of the first frame, section 5.8) and `<name>_batch.json` (the choices, the frames, every failed frame with its reason,
every file written, the cut of every frame, and the first frame's full settings). Where the frames differ in sample
roll, αi, beam centre, distance or wavelength (a ψ that **Run Automatic Analysis** measured is used only on its
frame), the README says so under the Methods paragraph, *Not the same in every frame: Sample roll: -0.417° in
film_A; 0° in film_B, film_C.*, and the batch record lists each frame's values under `frame_geometry`.
For converted frames the batch record gives each file's stored and written data type (a floating-point TIFF
keeps negative and fractional values, an integer TIFF the negative gap codes) and, for a sum, its inputs and
total exposure.

**Names.** File names keep the frame index counted from 0 (`scan_00007_frame0003_sum3_…`; a file of one
frame has no `_frame`); headers, labels and picture titles count from 1 (*frame 4 of 12*), and every curve
file says in `#` lines which frame, sum and files it comes from. A set of module files is named by its
scan, without `_m01`.

**Fitting (optional)** — **No fitting** by default:

- **Peaks of the ring regions** (GIWAXS): every region with a q window (Ring or Spot) is one peak.
  It is fitted in the region's I(q), over the window plus one window width on each side, with a
  **Peak shape** (Pseudo-Voigt, Gaussian, Lorentzian) on a straight background. One row per frame
  and peak: q, d, FWHM and area with errors, height, η, χ²ᵣ, and a note when a fit is not
  significant, too wide or has too few points.
- **Numbers without a model** (GISAXS): the three numbers that the **Results** tab gives for the frame on screen
  (section 5.4), for every frame on its own cuts, with no model and in well under a second per frame. One row per
  frame, the same columns in every batch: `alpha_i (deg)`; with the film's critical angle set (**Mask & corrections ▸
  Corrections ▸ Refraction in the film, αc**) `film ac (deg)` and the thickness or height `d_perp (nm)` with
  `d_perp err` and `d_perp drop per +0.01 deg ac (nm)`; without it the range `d_perp low (nm)` to `d_perp high (nm)`,
  each with its `err`, and `ac for d_perp low (deg)`; `fringes` (0: the cut shows none, a result); the in-plane length
  `2pi/q* (nm)` with `2pi/q* err`, `q* (1/A)` and `2pi/q* kind` (a `maximum` has an error, a `broad_maximum` or
  `shoulder` has none, an ordered film names its structure; `beyond_end`: the cut rises to the end of the range,
  the length blank and its bound in the note); the Yoneda band's `Yoneda alpha_f (deg)` with its error,
  and with αi measured on the frame `Yoneda ac (deg)` and `electron density (e/A^3)` with theirs; and a note. A number
  that was not determined is left empty (`nan` in a space-separated table) and the note says why; an `err` column is
  1σ in the unit of the column before it. The header says how to read each number and gives αi with where it came
  from and the film's αc. A brightest diffuse row at or below the sample horizon gives no Yoneda values: αi or the
  beam centre is likely off, so the exit angles and d⊥ of that frame are in doubt; the header, the README and the end
  of the batch say in how many frames (**CHECK**), and the Series tab marks them *Check geometry*. The trend plot shows d⊥
  (without αc the two ends of the range, each with its bars), 2π/q* (without an error marked ≈ and drawn on an axis at
  least ±5 % wide, so that the scatter of a broad peak does not look like a trend) and the Yoneda band against frame;
  *Results: batch fitting* in the Series tab lists the frames (*Done*, *Check geometry*, or *No numbers* when none of the
  three was found), gives the three rows of the frame picked and draws its vertical cut with the sample horizon
  (dashed, αf = 0), the brightest diffuse row (purple, orange when it lies at or below the horizon) and the film's αc when it
  is set (dotted), so the reason for *Check geometry* can be seen; the end of the batch says
  in how many frames each number was found and in how many the cut shows no fringes. **Try on This Frame** shows the
  three rows.
- **Particle model of the horizontal cut** (GISAXS): the half or the mean chosen in **Halves of the
  cut** fitted with **Predict parameters**, as in section 5.5 (**Model**: **Automatic (the network chooses the
  composition)** — one or two populations of spheres and upright cylinders, with or without a paracrystal — or
  one sphere, random cylinder or upright cylinder with a paracrystal; a cut of more than 1000 points is merged
  first). Every frame is predicted from its own data, without start values, and fitted with the model of Fitting:
  its own αi and wavelength and the exit angle of its cut, as **Send to Fitting** gives them. A frame without αi is
  fitted at the effective interface (q_z = 0) and its note says so. The two halves are never fitted
  together. One row per frame, the most probable solution: `halves`, `points`, model, `chi2` (χ²ᵣ, as in section
  5.5), `probability`, `fit` (*ok*, *poor fit*, *systematic misfit*, *precise data* or *not converged*, as Fitting's
  Results would say it), and for each population its `weight` (normalised amplitude), `share` (its part of the fitted curve) and
  the parameters in nm, R, h and D with their 68 % interval (`low68`, `high68`). When the most probable composition
  is not the same in every frame, a line at the top of the table says how often each was chosen: compare a size only
  between frames of one composition, or choose the **Model**. Frames whose `fit` is *poor fit*, *systematic
  misfit* or *not converged* are counted in a line at the top of the table, in the README (**CHECK**) and at the
  end of the batch: their values are not measurements; leave them out of a trend, or fit the series frame by frame in Fitting
  (**Send Series to Fitting…**). The trend plot shows χ²ᵣ, then R, D and h of each population with their 68 % intervals as bars;
  the points of poor fits are hollow and not joined to the others. From some seconds to a few minutes per frame, depending on the number of points and the computer. The halves
  preselected are those of the Cuts step when it shows the mean or one half, otherwise those of the last batch.
  A frame without counts, or without points on the chosen half (*No points on the q > 0 half*), is not fitted
  and its reason is listed. The curves for Fitting still hold both halves with signed qy and name the choice.
- **Peaks in a window** (GIWAXS and GISAXS): the peaks and the halo set up in **Fit Peaks in a Window** (section
  5.4, **Use in Batch Export**), fitted in the same curve and window of every frame. The line under the choice
  says the set-up. One row per frame: with a halo `Xc` and `Xc err` (and the Gaussian halo's q and FWHM), then
  for every peak q, d (of GISAXS frames `2pi/q (nm)`), FWHM and area with errors and the Scherrer size `L (nm)`, η,
  χ²ᵣ and a note. A value that was not determined is NaN, and the note says why (*Xc not determined: …*, a frame
  without the curve); the end of the batch says in how many frames it happened. Frames with χ²ᵣ above 10, in which
  the peaks and the straight background do not follow the cut closely, are named at the end of the batch, in the
  README (**CHECK**) and in a `#` line of the table: narrow the window around the peak. On GISAXS frames the cut is
  the particles' form factor times their structure factor, not a peak on a straight line, and χ²ᵣ grows with the
  counts: the advice there is to fit the series in Fitting for R and D. A peak of a GISAXS frame
  broader than 15 % of its q is the correlation peak of the particles: a `#` line of the table and the Methods
  paragraph say that its `2pi/q` is an in-plane length scale, typically larger than their mean centre distance because
  a falling form factor moves so broad a peak to lower q, and that its width gives no `L` (Physics and Methods 8.4; a model fit in Fitting gives
  the distance). On GISAXS frames with one peak and no halo, **Move the
  window with the peak** (on by default) scales the window by the peak's q in the last frame it was fitted well in,
  so the correlation peak of growing islands, which moves inward and narrows, stays inside the window with its flanks
  (Physics and Methods 7.14). The table then gives each frame's window (`window from (1/A)`, `window to (1/A)`), and
  the end of the batch says where it went. A peak that jumps by more than 25 % keeps the window, and the note asks
  whether another peak entered it; untick the choice to fit one fixed window. The trend plot shows Xc and the peaks against frame
  (or the Frame axis of the Series map; one peak of GISAXS frames as its `2pi/q` in nm): the peaks carry the phase and hkl Fit Peaks assigned them (*PbI2 001*; the
  columns keep `peak 1`, and a `#` line of the table gives each name), the area is in the curve's intensity × Å⁻¹,
  and with several peaks the positions are drawn as the change of d (axis Δd/d₀ (%)), each peak from its own d₀ in the first
  frame it stands out in (a peak that appears later starts there); the error bars are those of each frame, and a
  frame in which a peak does not stand out is drawn hollow, without a bar. A `#`
  line of the table gives the first frame in which each peak stands out (area at least 3 × its error), and the end
  of the batch names a peak that first does in a later frame, or in none.
  A frame starts from the last frame whose fit was clean (Xc determined, no peak at a limit or below 3 × its error),
  so the amorphous frames before a crystallisation do not lead the next ones astray; when the fit from there is not
  clean, the frame is also fitted afresh and the better fit kept. On the full ring of GIWAXS frames the rows also hold
  `Xc out of plane` and `Xc in plane` with their errors (section 5.4); the note says *textured: …* where they differ,
  or why a sector gave none. When the texture changes across the frames beyond the errors, the header, the README and
  the end of the batch say so (**CHECK**): Xc then follows the texture as well as the crystalline fraction.
- **Orientation of the I(χ) ring** (GIWAXS): the ring of the I(χ) window on screen (the purple band over I(q)),
  fitted in every frame with the **Model** and **Direction** of **Phases and Indexing ▸ Pole Figure**; the line under
  the choice names them, and without a ring in I(χ) the choice is greyed out. The q window is the same in every frame.
  **Run Automatic Analysis** centres the window on the ring of the frame it analysed, so after a run it is that
  frame's; the line and the region list give it to four decimals.
  One row per frame: the measured Hermans `f measured` with its error and systematic range (`f sys low`, `f sys high`),
  `f_iso` of an isotropic ring over the same χ, `rDoC` with its error (and `rDoC filled` with the fitted wedge), the
  pole model's f, oriented fraction, FWHM and direction, the shares of a ring with two directions (`fraction parallel`,
  `fraction perpendicular`, `fraction random`, each with its error, and its systematic range `sys low`/`sys high`
  where other settings move it by more than that error; empty unless the ring has two directions), the
  background and its source (with the range of its levels where it changed around the ring and was subtracted at
  each χ), αi, the exposure and the saturated pixels in the ring. A frame whose ring does not stand above the background (an amorphous or molten film)
  keeps its rDoC, near 0, and has no f; neither has an f outside [−0.5, 1]. The note says why, and also when the
  ring's centre lies near the edge of the window (move or widen the band) or pixels are saturated. The trend plot
  shows f in its systematic range with f_iso, the three shares where a frame has two directions (f averages them and
  can fall toward f_iso while the crystallites turn from one direction to the other), and rDoC. A line under the table's header says when rDoC is not
  directly comparable between the frames: exposure times that differ while the frames are not divided by them
  (**Normalisation**, section 5.2), or different incidence angles. With the Series map drawn, a frame the map finds
  odd for its intensity alone (a shorter exposure, an attenuator, a drop of the beam) says in its note, in the file
  and in the table of Series ▸ Results, that its rDoC does not compare; its f does. The trend figure draws that rDoC
  hollow, without a bar. The README's Methods has a paragraph on how the ring was measured in every frame
  (the q window, the exit-angle cut, the polarisation factor, the background, f with its range, the pole model and
  rDoC). **Try on This Frame** shows f, rDoC and the pole
  model of the frame on screen (*Physics and Methods* 11.19). To follow another ring (a second phase, or another
  reflection of the same one), move the purple band onto it and export again into the same folder: **Keep Both in a
  New Subfolder** keeps the first ring's table beside the new one.
- **Start values** (peaks and peaks in a window): **The previous frame's result** (a slowly changing series), **The first frame's
  result, for every frame** (frames independent), or **Found anew in each frame**.
- **Try on This Frame** fits the frame on screen with these choices before the batch. With **Peaks in a window**, a
  frame that a batch with the same window and start choice fitted starts from the values the batch started it with
  (so the trial gives the batch's answer); another frame starts from the window's own values, which the batch uses only for its first frame, so on a
  frame far from where the window was set up its peaks can differ from the batch's. The result says which. When the
  batch moved the window with the peak, a trial of one of its frames fits the window the batch moved to for it; a
  trial of another GISAXS frame fits the window as set up, and says so.
  **Also save the fitted curve of each frame** writes `fits/<frame>_<curve>_fit.csv` (peaks) or
  `fits/<frame>_model_fit.csv` (the particle model: the points fitted, in nm⁻¹, with the fit) or
  `fits/<frame>_orientation_fit.csv` (the orientation: χ, the measured N(χ) and the pole model).
- A Gaussian or Lorentzian peak keeps η at exactly 0 or 1; only the Pseudo-Voigt fits it.
- The fits of every frame are shown as they come in the Series tab, under *Results: batch fitting*
  (section 5.6).
- While **Frame axis** of the Series map shows the time or a quantity (a temperature in the file names, a logged
  quantity), the fit table has that column after `frame number` and its plot is drawn against it. Otherwise, when
  the frames are a depth scan (at least three incidence angles, running one way along the frames), the table has an
  `alpha_i (deg)` column and the plot is drawn against αi; else against the frame's place in the list.

**In-situ corrections (reference peak)** (folded, GIWAXS): a peak that does not change during the
run (substrate, internal standard) corrects drifts. Give **Reference peak q** and **Search ±**
(Å⁻¹); a Gaussian fitted in that window gives the peak's centre and its height above the background. A line
under the fields says whether the frame on screen has the peak there; when it has none, the frame's own peaks are
listed, and clicking one puts it in **Reference peak q** (a frame without the peak stops the batch with that
reason). **Align the detector distance so the peak sits at this q** sets each frame's distance so that the fitted
centre lies at **Reference peak q**; **Normalise the intensity to the peak height**
scales the intensities so that the reference peak has the height in **Peak height after** (1 by
default), with **One factor for the whole series (from the first frame)** (the default) or **Every
frame to its own peak**. Both are off by default; `<name>_batch.json` keeps these settings
(`series_correction`), and the `series` entry of each frame's `<stem>_analysis.json` gives the aligned distance
and the reference peak's q before and after the alignment, with its error, FWHM and height. The reference is taken
not to move: its own thermal expansion enters Δd/d₀ with the opposite sign (silicon: about 0.026 % per 100 K).
A Series map built from these frames says so under its title (*detector distance aligned in every frame to the
reference peak at … Å⁻¹*); a single frame opened in Analyze has the calibration's distance.
The formulas are in
[Physics and Methods, section 6.10](Physics_Manual.md#610-reference-peak-corrections-of-a-series).

**Speed:**

| Speed | What it does |
|---|---|
| **Gentle** | one frame at a time; the computer stays free |
| **Balanced** (recommended) | several frames at once in low-priority processes (about a quarter of the cores, at most 4) |
| **Fast** | more at once (all cores but two, at most 8); other programs get slower |

The number of frames at once never exceeds what half of the free memory allows (a Lambda 9M frame, 14.9
megapixels, needs about 1.4 GB while reduced). A short batch runs one frame at a time, and the
**Speed** box then says so. For example, Lambda 9M frames with peak fitting take about 2.5 s each
one at a time, and less than 1 s each with *Balanced* (4 at once).

**After it ends** the status line says how many frames were exported, into which folder and in how
long, how many model fits succeeded and why the others did not; failed frames are listed with their
reasons (in the panel, in `README.txt` and in `<name>_batch.json`). A batch with failed frames or failed
fits does not end as a success.

**While it runs** a panel above the right tabs shows the frames being reduced, how many are done,
the time per frame and the time left, and the latest fit. **Pause** starts no new frames;
**Stop** ends the batch after the frames in progress — everything written stays, and the tables
are written for the frames done. The number of frames at once can be lowered while running. The
Series tab shows the map of the frames done so far, growing as they come; **Show the newest frame**
makes the curve below follow the newest frame (click a row to look at another one).

The choices and the folder are remembered for next time. **Save Settings…** / **Load Settings…** (in the
dialog, in **Export ▾** and in **Analyze ▸ Set-up Files**) keep the whole set-up (mode, instrument profile with its geometry, αi, centre, sum, masks,
corrections, cut regions, export choices) as a file: the next raw data need only **Batch Export…**
→ folder → **Export N Frames**. A mask or background file named in it that cannot be found is
listed and ignored.

You can also drop one Analyze settings JSON onto **Start** or **Analyze**, alone or with detector frames
(a settings file and a `.poni` are dropped separately). A geometry in the file appears in the **Geometry**
step with its file name and distance. If a local profile of the same name differs, GIMaP uses a copy of
the saved geometry and leaves the local profile as it is; such a copy is not matched automatically and is
selected again after a restart. A file that names only a profile uses the local profile of that name.

### 5.8 Export and Send to Fitting

For curves alone, check the calibration and αi, then use **Export Curves**. You can skip automatic
analysis. Keep the curve files with `<stem>_analysis.json`. It records the reduction settings, applied
angle and input fingerprints, including a linked PONI file when available. You do not need to save
settings separately. If the grazing angle is unknown, the saved tables say `PREVIEW` in the geometry
line. Enter the angle and export again before using the curves.

![Preview of a GISAXS frame with calibration but no incidence angle](manual_images/en/10e_curve_preview.png)

When a settings file supplied the instrument profile, the analysis record names that file with its
SHA-256, beside the geometry actually used.

**Export Curves** (`Ctrl+E`; the command bar's **Export**, **Analyze ▸ Export Curves** or the first button of
the **Export** step) writes the curves of the frame shown into `gimap_analysis/` next to the data, without
asking. The line under the button in the Export step names the folder (*Export writes to gimap_analysis*), and
so does the Export step of the step list (*Writes to gimap_analysis*; after an export of the frame shown, *Saved to
gimap_analysis* with a tick, until the frame is analysed again or another is shown);
**Change…** there, or **Export Folder: …** under the command bar arrow, picks another one; a folder elsewhere is
shown by its last two names (*…/run_3/out*), and its full path is in the tooltip. A folder you choose
is used for frames from the same data folder; for frames from another folder the export goes back to that
folder's `gimap_analysis/`, and the status line says so once. Only when the folder cannot be written does
GIMaP ask for another one. If any file name is already in use or the folder contains `report.json`,
`report.html` or `peaks.csv`, the whole new set goes into a numbered subfolder (`curves_2`, `curves_3`, …).
The same rule applies when saving the curves of a plot. The completion message shows the destination.
**Batch Export…** processes multiple frames; **Save Settings…** saves the set-up only. The results of
automatic analysis are saved in the Results step with **Save Report…**, **Save Peak Table…**, **Save Fitted
Curve…** and **Save Fit Table…** (section 5.5); their dialogs start in the folder chosen last for this data, else in
the folder **Export Curves** writes to. After **Run Automatic Analysis**, the Export step also offers
**Include the automatic analysis report** (on by default): **Export Curves** then writes the report as a web
page, the same as **Save Report…** writes, into the same folder (`<stem>_report.html`), with analysed rings also
their orientation table (`<stem>_ring_orientation.csv`: per ring the measured f with its statistical error and
systematic range, f_iso, the pole fit — oriented fraction, χ0 and whether it was set, FWHM, χ²_red — or why it is not
determined, the three shares of a ring with two directions with their errors and, where other settings move them by
more, their systematic ranges, rDoC, the background and the
polarisation factor), and
the completion message counts and names them. When the results shown belong to another frame, the box cannot be ticked and the
line under it says why; without results it is hidden. A full export includes the following files.

- one CSV per curve (`x, I, sigma, pixels`), named `<stem>_<curve>.csv`; a cut region's curves carry the region's
  name (`<stem>_ring_q1_0.csv` and `<stem>_ring_q1_0_chi.csv` for a region *ring q1.0*), with its key added when
  two regions share a name or a name is that of another curve (`<stem>_ring_q1_0_region3.csv`); Batch Export
  keeps the keys (`region1`), as its tables do; the I(χ) CSV adds a line *I(chi) corrections* saying in words
  what its intensities were divided by (the polarisation factor and its source, the radial-sampling factors) and
  which pixels were left out;
  for GISAXS, the horizontal CSV and the fit input always hold both halves with signed qy in Å⁻¹, never
  averaged, and say so in their headers and in the analysis record; the fit input also records the
  choice of halves, which Fitting uses when it opens the file;
- `<stem>_analysis.json`: the source, geometry, where the beam centre came from, corrections, the
  number of bad pixels left out, the cuts; for GISAXS also the numbers of Results without a model
  (`numbers_without_model`: the thickness from fringes with its fits, the in-plane length and structure with q₁, d₁,
  the lattice length and the reflections not seen, the Yoneda band);
- `<stem>_fit_input.dat`, the curve for Fitting (**Analyze ▸ Send Both Cuts to Fitting** also writes the vertical
  cut beside it as `<stem>_fit_input_qz.dat`, section 6.6);
- `<stem>_methods.txt`, the Methods paragraph of the record (below): in English, and in the Chinese window followed
  by the Chinese;
- with **Also as NXcanSAS (.h5)** ticked (below **Export Curves** in the Export step; remembered between sessions),
  also `<stem>_nxcansas.h5`: the curves against q as **NXcanSAS** (HDF5, NeXus definition NXcanSAS 1.1), which
  SasView, SASfit, other NeXus programs and Fitting (section 6.1) open. Each curve is a SASentry of its own,
  titled with the frame, the curve and which q its Q is. A horizontal cut keeps its signed qy (both halves; a
  program that fits |Q| sees each |q| twice, so fit one half there); a vertical cut has qz. Each entry holds Q in
  1/angstrom as Analyze computed it, I (1/cm after standard calibration, arbitrary units otherwise), Idev = σ, a mask of the points
  without a finite value, the wavelength, the distance, the pixel size and αi (as the sample's pitch), and the same
  record as `_analysis.json` (as JSON in a note of SASprocess). I(χ) and curves shown against 2θ are only in their
  CSVs, because NXcanSAS has no angle axis. The box applies to **Save the Curves of the Plot** and **Export
  New Frames While Watching** too.

`<stem>` is the file name; a frame of a multi-frame file adds `_frame` and its number, a sum adds
`_sum` and the number of frames summed.

**Methods paragraph.** **Copy Methods Text** in the Export step copies a paragraph for the Methods section of a
paper, made from the record of the frame shown. It gives the technique, the detector with its size and pixel size,
the wavelength and energy, the distance and αi; the frames summed and the exposure; the dark and background frames
subtracted (with the background's scale and, under **Auto**, the dose it came from) and the flat field; the pixels
left out (for the user mask, each q annulus with its limits, each threshold with its level and the number of regions
drawn, with the share of the detector it covered); the intensity corrections applied and, for GIWAXS, those left off with how much they would change the
relative intensities (a factor from a change of 100 % on); whether q_z is the one inside the film (with αc and where it
came from) or the one in vacuum at an αi near the film's critical angle; the bins and q range of I(q) (and how many bins hold measured pixels, when some do not), the sectors, or the GISAXS cuts; the normalisation and the unit; what
the uncertainties are; and the release of GIMaP with its address. An unknown incidence angle is said as such; an αi
measured on the frame is said with the features it rests on and its ±, beside the nominal value when that was used, or
as the frame estimate that replaced the nominal value after **Review αi ▸ Use frame αi**. Only
what the record holds is written: no file names, folders or instrument-profile names. A geometry calibrated in GIMaP
is said with its standard, its distance and beam centre with their 1σ, how far the standard's lines lie from their q,
the fitted tilt angles with their 1σ (in place of the total tilt) and where the energy came from (the energy is not fitted), unless its beam centre or tilt was changed
afterwards. Without such a calibration, a distance or beam centre from the file header is said as *not checked against a
calibration standard*, a placeholder as *not measured: the q values are not to be used*, and a value typed in
**Enter Geometry…** as *entered by hand, not refined on a calibration standard in GIMaP*; the wavelength of such a
geometry reads *The wavelength was entered by hand.* or *… taken from the file header.* Add what it cannot know, such as the beamline, the sample, and the calibrant when the
geometry came from elsewhere. The button copies the paragraph in the program's language; its arrow
offers **Copy in English** and **Copy in Chinese**. **Show** on the message that confirms the copy opens the paragraph
in a window, to read before pasting it; its **Save As…** writes it as a text file, starting in the folder **Export
Curves** writes to (as for every **Copy Methods Text** of a fit or a panel, whose paragraphs are not written by any
export). **Export Curves** writes it as `<stem>_methods.txt`, the
`README.txt` of **Batch Export** carries that of the first frame (and, for **Fitting ▸ Peaks in a window**, a
paragraph on the window fitted in every frame: from where each frame started, how many failed, and a time step
entered under **Time Step…**), and the report of **Run Automatic Analysis** has it
under *Methods* (in English). The rules are in *Physics and Methods* 14.12.

A note at the bottom right names what was written, with **Open Folder**.

Figures, map data and settings files:

| Entry | Where | Writes |
|---|---|---|
| **Save Image…** | Export step, **Export ▾**, **Analyze ▸ Figures** | the detector image or q map as shown, the area on screen (**Fit view** first for all of it), with a colour bar (PNG, TIFF, SVG, PDF) |
| **Save q-Map Data…** | Export step, **Export ▾**, **Analyze ▸ Figures** | the intensity on a regular q grid (qy–qz or q∥–qz) as a CSV table with its axes |
| **Save Plots…** | Export step | the upper and lower plots as figures, one column wide, or with the image as one figure |
| **Save Upper Plot…** / **Save Lower Plot…** | **Export ▾** | one of the two plots; the menu names each by its title (*Save Upper Plot: I(q)…*) |
| **Save Image and Plots as One Figure…** | **Save Plots…**, **Export ▾**, **Analyze ▸ Figures ▸ Save Image and Plots…** | one figure two columns wide (17.4 cm): (a) the image as shown, with the cut regions and marks of the q map, (b) and (c) the upper and lower plots; a plot without a curve is left out |
| **Save Settings…** / **Load Settings…** | **Export ▾**, **Analyze ▸ Set-up Files**, the Batch Export dialog | the set-up as a file (section 5.7) |

A plot that shows the reflections of known phases (**Phases**) keeps them in the saved figure: the dashed
lines inside the curve's q range, the labels the plot shows, and the phase names in the legend.

Detector pictures use the same length for one pixel on both axes; the edges of the top left pixel
run from 0 to 1 along each axis.

The image's own **Save ▾** (section 5.3) and **Analyze ▸ Figures ▸ Save View Data…** save the q map or
the cake as a table with its axes.

Saved figures always use the light colours, whatever the theme on screen.

For GISAXS, the first horizontal cut supplies the Fitting input. When you have hidden it or selected
another I(qy) cut, the status line after **Send to Fitting** or **Export Curves** names the cut that went and
its pixel count; with an extra horizontal band on screen it also says how to send that band instead. To fit
an extra horizontal band, select it and choose **Use band for Fitting**: its qz interval goes to the first
cut, which is shown, and the band itself is hidden. The fit input records the band (in Å⁻¹) and its pixel
count. **Export Curves** includes hidden cuts; to save only the curves shown in a plot, save its data from
that plot.

On a GIWAXS frame, **Send to Fitting** asks first: **Go to Peaks** (section 5.5) or **Send I(q)**. After you
have chosen **Send I(q)** once, it sends I(q) without asking for the rest of the session.

**Send to Fitting** writes `<stem>_fit_input.dat` in the folder Export writes to (`gimap_analysis/` beside the data
unless you chose another with **Change…**) and opens it in Fitting.
The file has columns `q I sigma pixels`, q in Å⁻¹, and `#` header lines with the source, the gap
guard, the frame (*frame 4 of 12*) and the frames summed. For a GISAXS cut the `# observation:`
record includes the wavelength in nm and the positive incidence angle in degrees when available. GISAXS sends the whole horizontal cut
(signed qy, both halves), and Fitting uses the halves chosen (its arrow ▾ chooses them, as in the Cuts
step; the file records the choice); GIWAXS sends I(q), and Fitting opens it with a note that its models
are particle form factors, not peaks. Fitting shows q in nm⁻¹ and says so. When the folder next to the
data cannot be written, GIMaP asks for another one, used for data from the same folder.

**Send Series to Fitting…** (in the arrow ▾, the Export step and the **Analyze** menu) opens the Batch Export dialog with
only the curve for Fitting of each frame: choose **Every** n-th frame, the folder and, for GISAXS, the
**Halves of the cut**, then **Export and Open in Fitting** writes `fit_input/<frame>_fit_input.dat` for
every imported frame (or sum of frames) into a folder of its own, `<name>_fitting/` (next to any Batch
Export of the same data, which it leaves alone), and opens its `fit_input/` in **Fitting ▸ In-situ
series** (chapter 6).

### 5.9 Phases: indexing and pole figures

**Phases** in the image toolbar opens the **Phases and Indexing** window (GIWAXS frames; on a GISAXS frame the
button shows only while phases are given). It has four tabs.

For the public P08 example, use **Add from CIF…** to load `MAPbI3_reference.cif` and
`PbI2_reference.cif` from the frame's folder. These are the comparison structures used in the
indexing example. The MAPbI₃ model includes only the Pb and I sites. For Xeuss, load
`PbTe_bulk_reference.cif` from its folder. With the supplied geometry the peaks near 1.57,
1.82 and 2.58 Å⁻¹ lie below the bulk PbTe (111), (200) and (220) reflections. Leave a peak unassigned when
its separation from a reference exceeds the reported tolerance.

**Phases.** **Add from CIF…** opens in the current frame’s folder; select one or more CIFs in the same dialog.
Each file supplies the cell, the symmetry operations and the atom sites (intensities |F|² from the atoms). A CIF
copied from a paper often names its space group (`_symmetry_space_group_name_H-M`, the Hall symbol or the number)
without listing the operations. GIMaP then generates them from the symbol — every space group in the setting of
*International Tables*, and the common alternative settings (`P 21/n`, `Pbnm`, `R-3m` on rhombohedral axes, both
origin choices) — and the **Symmetry** column says *operations from the space group (none in the CIF)*. When it
cannot (a symbol it cannot read or does not know, a cell of another shape than the symbol needs, no space group
named), the phase gives **positions only**: every hkl of the cell, without intensities or extinctions. The
**Symmetry** column then starts with ⚠ while the phase is listed, its tooltip and **Selected Phase** say why,
and peaks assigned to this phase are *tentative* (marked **?** in the peak table, said so in the report). The phase
is named after `_chemical_name_common`, `_chemical_name_mineral` or the data block, else after its formula (a data
block named by a database number, such as `data_9009114`, does not name it); the sum formula is the tooltip of the
name. **Add Cell** adds a cell you type in, with its lattice **Centring** (P, A, B, C, I, F, R): its
allowed reflections all get intensity 1. Its **System** (cubic to triclinic, read from the cell of a selected phase)
ties the lengths and angles: for a cubic cell, typing a sets b and c, and the values the system ties or fixes are
greyed. **Add Common Phase** lists twelve phases often met in thin films — under
*Substrates and electrodes* Si, Au, Ag, In₂O₃ (ITO), SnO₂ (FTO), TiO₂ (anatase) and ZnO (wurtzite), under
*Perovskites and precursors* PbI₂, MAPbI₃ (tetragonal), α-FAPbI₃ (cubic), δ-FAPbI₃ (hexagonal) and CsPbBr₃
(orthorhombic). Each is a published bulk structure at room temperature from the Crystallography Open Database, read
like a CIF; the tooltip in the menu and **Selected Phase** give the publication and the entry (*Physics and Methods*
7.10 lists them). A film can differ from the bulk cell by strain, composition or temperature: fit its cell in
**Unit Cell** and read the change. **Rank Phases…** answers which phase explains the peaks: choose a folder of CIF
files (its subfolders are read too); with **Include the common phases** the twelve phases above are ranked with them
against the peaks of the frame's I(q): those fitted among its 20 most prominent maxima, more than the peak table of
Results fits by default (12), so the two counts can differ. **Rank** fills a table, best first: **Explains** (how many peaks lie at a ring
of the phase, and their share of the peak area: it ranks the phases and is not an amount of the phase), **Its strong rings** (the share of the phase's powder intensity that
lies at a measured peak, then strong rings with no peak), **By chance** (how many peaks rings as dense as the
phase's explain at random, the probability *p* of explaining as many, and the probability that one of all the
phases ranked does; when that is above 0.05 a note says the match could be chance), **Δd/d** (the median spacing difference: strain or a distance error) and **Note** (a file not read, a cell
too large, a phase known only by positions). Under the table, the selected phases are listed with the q of the
peaks each explains, then the peaks none of them explains: the peak a candidate leaves is the one to look for in
the next. **Add Selected** adds the selected phases (a phase already listed is
not added twice); **Save…** writes the table as CSV with a JSON record of the frame, the peaks and what was ranked
(each phase with the q of the peaks it explains, `explained_q`).
The **Note** of every phase after the first also says how many of the peaks the first phase leaves it explains,
with their *p* and the probability that one of the phases ranked after the first explains as many of them at
random (the second number to quote: with a dozen phases a *p* of 0.015 is about 0.2 among them): a minor phase can look like chance among all the peaks (most of what its rings match are the main
phase's) and stand out among those left, and the note then says to add the first phase and rank again.
Once phases are listed, **Only the peaks the listed phases leave unexplained** ranks against the rest: add the main
phase, then rank again to find a second one. At most 2000 CIFs of a folder are read; the status line says when there
are more. The ranking points to the phases to check with **Unit Cell** and the pole figures; texture, strain or a
wrong geometry change which rings are seen, and among many candidates a few match by chance (*Physics and
Methods* 7.10). For a phase from a CIF, **Centring** shows the lattice letter of its space
group, greyed: its symmetry operations set the extinctions. Under **Selected Phase** you change the name, the cell and the
**Orientation**. A cell changed from the CIF's renames the phase in every table, plot and report
(*PbTe (bulk rock salt), cell edited: a = 6.9 Å*), and the assignment also gives each peak's Δd/d against the CIF's
own cell (in the report and the tooltip of Δq), so a match to a trial cell is not read as a match to the published
structure; the CIF's cell again gives back the name. When such a phase indexes peaks, the automatic analysis lists it
under **To check** with the change (*a = b = c 6.462 → 6.91 Å (+6.9 %)*), and its **Phases** row points there: an
error of the distance or the wavelength moves every q the same way, so check the geometry before reading the change
as the lattice's. The orientation is one of **Powder (random orientation)**, **Plane (hkl) parallel to the substrate** or **Axis [uvw] along the
surface normal**, with the three indices. Click the **Show** cell to hide or show a phase. When switching samples, check the visible phases before running the analysis. Each phase has its colour; the names are
written in the corner of the image. **Overlay** sets **q max** (3 Å⁻¹), the **hkl labels**, and **Shift the fibre spots
for refraction in the film**, with **αc of the film** (0: the αc of the refraction correction, section 5.2) and
**Also the reflected channel (DWBA)**. I(q) saved with **Save Plot…** or **Save Image and Plots as One Figure…** draws the
reflections as sticks in a strip under the curve, one row per phase, each as high as its intensity relative to the
phase's strongest (all of one height for a phase without atom sites, which has no intensities); over the curve only
the reflections a peak of I(q) lies at (within max(3σ(q₀), FWHM/2)) keep a dashed line and, with **hkl labels**,
their label; reflections of one phase at the same peak share one line and one label (*002, 110*). A label stands on
its own line; one with no room there goes in a row below. The reflections of the Lattice window have no intensities:
they are dashed lines with labels only, without a strip. The legend of a plot with reflections stands under it, clear
of the labels.

**Selected Phase** and the assignment report list the occupied atoms per unit cell after symmetry expansion, the CIF sum formula and Z. A difference is flagged, also when the diffraction model lists only part of the bulk composition; hydrogen missing from the sites, as in most X-ray structures, is noted instead. The optical calculation uses the complete sum formula and Z when both are usable.

What is drawn:

- a fibre phase: a dot at (±q∥, qz) of every reflection on the **q map**, at its pixel on the **Detector** and at
  (q, χ) on the **Cake**; the dot grows with m·|F|², hollow dots are in the missing wedge (not seen by the detector)
  or in the reflected channel; hover a dot for its hkl, d, q∥, qz and χ;
- a powder phase: arcs of its rings on the q map and the detector, lines on the cake;
- every phase: a dashed line at each ring on **I(q)**, labelled for the strongest; **Fit Peaks in a Window**
  (section 5.4) draws them in its window and names the reflection each fitted peak lies on.

![Phases on the q map and I(q): tetragonal MAPbI₃ with (110) parallel to the substrate, and PbI₂ (public P08 frame)](manual_images/en/07a_phases_overlay.png)

**Reflections.** The table lists, for every phase shown, the fibre spots or rings: hkl, d, q, q∥, qz, χ, the
multiplicity m, |F|² and the intensity relative to the strongest (100). Copy it with Ctrl+C. Select a row and press
**Pole Figure of This Ring**: the I(χ) ring moves onto that reflection and its pole figure is fitted with χ0 of the
reflection.

**Pole Figure.** Move the purple band over I(q) onto the ring, then choose **Fit Pole Figure**. The fit folds
the background-subtracted pixel means to |χ| and uses N(χ) ∝ [I(χ) − b] sin χ. **Automatic** obtains b from a
Gaussian or pseudo-Voigt line (whichever describes the ring's tails) on a local baseline in the radial pixel means,
straight or curved where I(q) bends under the ring, falling back to a straight line through the bins beside the
band, or a parabola where I(q) curves (on the steep small-angle tail). A ring on the flank of a broad
peak of I(q) (an amorphous halo, such as the π–π ring of a semicrystalline polymer on its halo) gets that broad
peak's shape under it, fitted on I(q) without the rings, plus a straight line; the result names the source, and b's
error includes how far the ring's tails and the halo trade against each other (Physics and Methods 7.7).
You can also type b. When the band holds no ring above the background (rDoC not above three times its error, or I(q)
in the band not above I(q) beside it in any 15° of χ), the result gives rDoC and says *f not determined* with the
reason instead of a measured f (with a b you typed: *the ring does not stand above the background you gave*), and no
range of f; Run Automatic Analysis does the same for each ring it analyses, the q you ask for
included. An rDoC far below zero (more than three errors) is not an absent ring: the background beside the ring lies
above the background under it, as near a low-q peak beside the specular rod. The result row then reads *Background
beside the ring above it*, without a number, a point to check: untick **Automatic** and type b, or narrow the band;
Batch Export's note gives the same reason for *f not determined*. The minimum exit angle from **Mask & Corrections** applies to the fit.
**Fit up to χ** restricts it further (default 90°).

Choose a **Model** for the oriented population. **Gaussian + isotropic** is a Gaussian in polar angle about a
cone at χ0. **Gaussian mosaic + isotropic** describes Gaussian angular spread about a preferred axis.
**Maier–Saupe + isotropic** describes axial order with density proportional to exp(m cos²γ), where γ is the
angle to the preferred axis. The last two average over all azimuths of the tilted axis. Under **Direction**,
fix χ0 along the normal or in the sample plane, enter its value, or fit it. On the first fit of a ring, and when the
I(χ) window has moved to another ring, the direction is chosen from the strongest measured bins, as Run Automatic
Analysis chooses it: along the normal below 20°, in the plane above 70°, fitted between; **Direction** then shows
the choice, the results say so, and **Batch Export** uses it for every frame. A direction you pick is kept. A
direction you set reads *(set)* in the results, without ±. When a fit at a set direction is not determined and the strongest measured bins lie more than 20°
from it, the results say where they lie and to choose **Fitted direction** and fit again.

Read f and its same-bin isotropic reference f_iso together. The limits below identify which assumptions about the missing angles
and attenuation give the smallest and largest f. Compare these with f from the full fitted distribution, including the missing wedge.
The plot shows the measured points and the fit. The results give the oriented fraction 1 − φ, FWHM, χ0, 2D
order and reduced χ². The reduced χ² counts a 2 % systematic error of each 1° bin besides counting statistics
(Physics and Methods 7.11); the ± values use counting statistics. Each bin is first corrected for where its pixels
fall across a narrow ring (a few tens of pixels per bin near the beam sample its radial profile unevenly; Physics and
Methods 7.7), so a model that describes a strong ring passes this test. The oriented fraction depends on the background b. A fit is marked
*not determined* if it fails to converge, reduced χ² exceeds 5, a fitted parameter reaches a bound, its
oriented fraction is uncertain by more than 1 (a ring of few counts), or FWHM exceeds 100°. The result gives the reason and leaves that fit's wedge fill out of the measured f range.
Every ring is also fitted with two directions, along the normal and in the plane, plus a random part. When that fit
describes the ring clearly better than one direction, the plot draws it (*Two directions and random*), the result
opens with the three shares, says that one direction does not describe the ring (or describes it less well) and gives
the two widths, and this model fills the unmeasured χ of rDoC filled and of the systematic range of f; Physics and
Methods 7.11 gives the criteria.
The report also shows any weak |χ| interval excluded next to the exit-angle cut.

**Background around the ring.** The background b is measured once more beside the ring, in q just below and above
the window, in sectors of χ. When it changes around the ring beyond its errors (fluorescence divided by the
polarisation factor, the weaker background next to the sample horizon), it is subtracted at each χ, and the result
says so with its lowest and highest level and the f a background constant in χ would give. A sector whose side bands
hold a spot or the arc of another reflection is left out, and when a third of them do, or the two side bands change
differently around the ring, b stays constant in χ. The pole-figure CSV then has the background of each |χ| bin as its
last column (Physics and Methods 7.7).

**Relative crystallinity (rDoC).** Under the orientation factor f the result gives ∫ (I − b) sin χ dχ of the ring
over 0–90°, integrated over the ring's q band: how much of this reflection the film diffracts, whatever the
orientation of its crystallites and the width of the peak. The fit
fills the missing wedge, and the result says how much of the value it filled. When the fill is 5 % or more (a sharp
ring along the normal), the result gives the value from the measured χ alone and the filled value; when the fit is
not determined, the measured part as a lower bound. Between frames of the same αi the measured χ range is the same:
compare the measured values then, since the filled part depends on the fit. The value is in the frame's intensity
units × Å⁻¹ × rad: divide it by the same reflection's value in a reference frame of the same film thickness, αi,
exposure and corrections, for example the film before annealing. A film that turns face-on moves intensity into the
unmeasured χ near the normal, which the measured value does not see: look at the pole figures of both frames. The
ratio of two rings' rDoC differs from the ratio of their peak areas in I(q): the area of a cut or of the full ring
weights the directions as the detector samples them, rDoC weights every direction by sin χ, as the crystallites of
the film are spread over it. Neither is the ratio of two phases' amounts: both still carry each reflection's
structure factor and multiplicity. [Physics and Methods, section
7.13](Physics_Manual.md#713-relative-degree-of-crystallinity-of-a-ring)

![The pole figure of the MAPbI₃ ring at 0.997 Å⁻¹ (public P08 frame)](manual_images/en/07b_pole_figure.png)

**Export…** writes the pole figure as CSV (`<frame>_pole_figure.csv`, in
`gimap_analysis/` next to the data by default) and `<frame>_indexing.json` beside it: the phases (with the CIF and its
SHA-256), the reflection table, the settings and the fit. The CSV header and JSON record include measured f, f_iso, the scenarios at the systematic limits and the relative
crystallinity. **Save** above the plot writes the plot as shown as a figure (**Plot as Figure…**, light colours,
`<frame>_pole_figure.png` or `<frame>_crystal_orientation.png`), or its data as **Export…** does.

**Crystal orientation (from phase).** Show the phases to be tested in **Phases**. In **Pole Figure**, select
**Crystal orientation (from phase)** under **Model**, then choose **Fit Crystal Orientation**. GIMaP searches I(q)
for peaks and jointly fits the usable rings assigned to each phase. Each ring has its own local background and
intensity scale. The rings constrain one distribution for the phase. It can contain randomly oriented crystallites
and up to two oriented populations. Each population has its own plane parallel to the substrate and its own mosaic
FWHM. A sharp and a broad population can align with the same plane. With only one independent reflection pole
direction, the fit tests a single fibre axis at one or two widths.
To set the window for one ring, move the purple band over its peak before fitting. If the band spans several
detected peaks, each keeps its own window. Automatic analysis calculates its ring windows from the radial peaks.
When the CIF composition gives the film's optical constants at the measurement wavelength, the model sorts each
measured pixel by its pole angle inside the film and averages transmission and attenuation along its external ray
(thick-film limit when the thickness is unknown). The radial window stays the one on the displayed q map. The fit
accounts for any film correction applied to the frame and uses measured bins down to the horizon; a minimum exit
angle you set and **Fit up to χ** still apply. Without optical constants the usual exit-angle limit applies. A
window containing reflections from different phases is excluded. Reflections of the same phase in one window
contribute to the same curve.

Select a phase and q value under **Show ring**. Points are the measured N(χ), the solid line is the joint fit
and the dashed lines show the individual reflection families, including their shares of the isotropic population.
The legend gives each family's share of the ring intensity. When families lie at nearly the same q (002 and 110 of
tetragonal MAPbI₃), one ring holds them and a line under the fit names them; with free reflection weights a share of
0 % means N(χ) does not need that family.
Read **Orientation determined** or **Orientation not determined** first. For each oriented population the panel
gives the fitted substrate-parallel plane (h k l), mosaic FWHM in degrees, and percentage of all crystallites of
that phase. The ± values are statistical standard errors. The component percentages sum to **Total oriented**.
A share the fit stops at 0 or 100 % is given as that bound and how far one standard error reaches from it, for
example *0 % (at its lower bound, 1σ up to 28 %)*: the frame does not tell that share more closely.
**Near-random** marks a component whose inclusion has weak support or whose weak angular modulation leaves its fraction poorly separated from random material. The panel pools these crystallites under **isotropic including near-random**. Only resolved components have a plane label. The exported JSON records the fitted width, fraction uncertainty and change in BIC when the component is replaced with random material.
Check ΔBIC and the reduced χ² for the joint fit and the displayed ring; above 5 (with the 2 % systematic error per bin) the orientation is not determined.
The phase's line in the automatic analysis's results then says where the fit misses most: at 60° or more from the
surface normal, near the horizon where refraction, absorption and the sample's edge bend the measured pole figure, it
suggests a **Fit up to χ** about 10° below that angle; elsewhere, to look at the pole figure there.
The verdict and the measured ring f depend on **Fit up to χ**: leaving out the bins near the plane raises f. Below
90° the fit is repeated with the cutoff 5° lower and higher, and the line under the verdict says whether the
orientation holds there (*Holds with Fit up to χ 65 / 75°: the same planes, determined.*). One found only at this
cutoff is reported as **Orientation not determined**, and the line names the cutoff at which it fails. **Copy Methods
Text** states the cutoff and the repeats. A fit in this window is its own: the results and report of **Run Automatic Analysis** keep the fit of the
run (with every χ), and **Export** and **Copy Methods Text** here carry this one. When the frame is analysed again
(another αi, mask or correction), a pole figure fitted before goes, and the line asks to fit again.
When the orientation is undetermined, all listed planes, widths and fractions are conditional on the preferred candidate. A broad fraction below three standard errors with absolute correlation above 0.99 with the isotropic fraction is pooled in a two-population fit.
Two populations about the same plane describe one mosaic distribution with a sharp core and broad wings. The plane and
their total share are then judged together: when one of the two shares is below three standard errors, that line says
*share not determined*, and the orientation and **Total oriented** still stand.
The line under the comparison gives the ring's q window and where it comes from: automatic, or the I(χ) band set on
I(q). The oriented share depends on that window through the background under the ring; on the public P08 frame,
PbI₂ (001) gives 32–49 % for bands 0.012–0.038 Å⁻¹ wide. Compare frames with the same window.
The crystal Hermans factor describes the fitted distribution of fibre axes (of the plane named beside it, or of
each population's own plane when they differ); the
measured ring f describes that ring's own poles over the angles fitted, without a model, so the two differ for a
ring whose poles lie at an angle to the fibre axis; it is given with the largest |χ| of those bins, since **Fit up
to χ** changes it. While the orientation is not determined the crystal f reads
*not determined*; the measured ring f stands either way. The panel gives δ and β when film optics are available.
**Export…** writes the selected ring and its component curves to `<frame>_crystal_orientation.csv`
and the phase results, settings and sources to `<frame>_crystal_orientation.json`. **Copy Methods Text** copies two
paragraphs for a paper's Methods in the program's language: how the frame was reduced (as Analyze's **Copy Methods
Text**, section 5.8) and how the crystal orientations were fitted (rings and windows, background, film optics, model,
selection rule, uncertainties), naming the phases for which no candidate met the rule; the results stay in the panel
and the export. Automatic analysis with phases also
includes a **Crystal orientation** section and a `crystal_orientation` record in the report JSON, and the same
paragraph under **Methods** in report.md.

![Phase-aware joint fit and reflection contributions to a MAPbI₃ ring in the public P08 frame](manual_images/en/07c_crystal_orientation.png)

**In the automatic analysis.** With phases shown (or `--phase FILE.cif` on the command line, `--phase library:mapbi3` for a common phase, repeated for several),
**Run Automatic Analysis** assigns each peak to the nearest reflection within max(3σ, FWHM/2): the **Peaks** table of
Results gets the columns **phase**, **hkl** and **Δq**. An hkl marked **ambiguous** has two or more candidate
reflections within the window; reflections of the same phase are joined in order of q (*002/110*, at most three,
then */…*), so the peak keeps one label from frame to frame. Hover over hkl for alternatives and over Δq for the window and the fractional
spacing difference Δd/d. **Unassigned** means no reflection matched. The **Phase assignment** report lists these
results and identifies the q axis used, including the film critical angle if refraction was applied. A phase given
that explains no peak, or one, at its own cell is tried at one common scale of every d (up to ±10 %): when its rings
then explain three or more peaks and none of its strong rings lacks a peak, **Phases** in Results says so
(*None at its own cell; PbTe (bulk rock salt) matches 3 peaks with every one of its d 7.0 % larger: check the distance
first*)
and **Needs attention** names the peaks, their hkl and the chance of such a match. A wrong distance or wavelength
gives this, and so does a lattice larger or smaller by that factor: check the geometry with **Geometry… ▸ Distance
from a known peak** on a calibrant or substrate reflection before reading it as strain
([Physics and Methods 7.10](Physics_Manual.md#710-reflection-overlay-and-phase-assignment)).
Above the film critical angle the beam reflected by the substrate gives each hkl a second ring higher in q_z; the
report gives the share of the beam the substrate reflects at the frame's αi (silicon or glass) and names the second
ring from 1 %, with how far it lies, or says that none is expected (Physics and Methods 7.11).
Each analysed ring also gets a pole-figure fit next to its Hermans f. When the joint crystal orientation of a phase
is not determined, **To check** says what to do next for its reason: with a reduced χ² above 5, look at the ring with
the largest χ² in **Crystal orientation (from phase)**; when random material describes the rings as well, the phase
may be randomly oriented; when two orientations fit about equally, a ring of the phase at another q can tell them
apart. The formulas are in [Physics and Methods 7.10 and 7.11](Physics_Manual.md#710-reflection-overlay-and-phase-assignment).

**Unit Cell.** After loading the reference phases, open **Unit Cell**. Select a phase to see its free lattice parameters in Å or degrees, volume in Å³, one-standard-error uncertainties, and relative changes against the CIF. The reference keeps the original CIF values if you edit the trial cell for indexing. For a hand-entered phase, the typed cell supplies the reference. After fitting, the program updates the expected reflection positions and checks the assignments again. It excludes overlapping families because texture can change their relative intensities. The table lists measured q, the residual for each accepted reflection and reasons for exclusions. The results give the fitted q zero shift and its standard error, the range from omitting each accepted centre (a subset too small to refit the zero shift is undetermined, not
counted), and the effect of repeating the reduction with and without film refraction. Strain errors include the reference uncertainties supplied in the CIF. The ± comes from the peak positions alone, not from the wavelength or the sample–detector distance: a wavelength 1 % off changes every length by 1 %, a distance 1 % off by up to 1 % (less at wide angles); a line under the results and the Methods text say so. A rank-deficient phase shows the reason the cell could not be determined. With film αc set in the reduction or enabled in the overlay, the refinement uses transmitted-channel q. When every cell length differs from the reference by more than 2 % in the same direction, a warning under the summary says that a distance or wavelength error gives this; check the geometry with **Geometry… ▸ Distance from a known peak** (section 4.2) on a reflection of the substrate or a calibrant before reading the change as strain ([Physics and Methods 7.12](Physics_Manual.md#712-unit-cell-refinement-from-indexed-peaks)). When the starting cell
was edited in Phases, a line there also gives the edited and the CIF cell: the relative changes stay against the CIF.

For a fibre-textured sample, fit **Crystal orientation (from phase)** in **Pole Figure**, then return to **Unit Cell**. If one fibre axis is determined and the measured sectors constrain both projections, the tab also shows in-plane and out-of-plane strain, with the CIF uncertainties propagated through both projections. **Export Cell…** writes the results for all visible phases, full covariance, residuals, settings, frame source and CIF references to `<frame>_cells.json`, with both lines under `notes`. **Copy Methods Text** copies two paragraphs for the Methods section: how the frame was reduced, and how the cell of the phase shown was refined (the peaks used and those left out, the zero shift, refraction, the reference cell and the errors). Automatic analysis with phases includes the same estimates and lines under **Refined unit cells** and `cell_refinement` in the report JSON.

![Only the 202 and 404 harmonics remain for MAPbI₃ on the public P08 frame. The separate lattice parameters are undetermined.](manual_images/en/07d_cell_refinement.png)

**Refine Series…** starts tracking the indexed peaks over the range and stride selected in Analyze’s series controls. Each point uses one detector frame. Choose the phase and **Cell parameter** to plot a, c or another free parameter together with volume and 1σ bars. The horizontal axis uses elapsed seconds from timestamps or an estimate from the recorded exposure or frame interval. Without timing it uses frame number. The program checks each tracked peak for overlap at that frame’s provisional metric. Missing or insufficient independent peaks leave gaps. **Export Table…** writes one CSV row per frame and phase plus a JSON record of sources, settings, tracks and residuals. See [Physics and Methods §7.12](Physics_Manual.md#712-unit-cell-refinement-from-indexed-peaks).

![Lattice parameter and volume across a synthetic detector series](manual_images/en/07e_cell_series.png)

### 5.10 Lattice of an ordered film (GISAXS)

**Lattice** in the image toolbar of a GISAXS frame opens the **Lattice of an Ordered Film** window. It draws where
the reflections of an ordered film appear (block-copolymer or surfactant-templated films, nanoparticle
superlattices), so you can see which structure and spacing your spots fit. When Results indexed rings on the frame
(row **Rod or ring**, section 5.4), the window opens on those rings: their structure in every orientation, d₁ and the
αc they were indexed at; rings indexed with q′z fitted need no αc and are drawn at the film's αc, else at the exit
angle of the cut's band, so that rings drawn away from those in the image point to an αi or αc that is off. When the
film's αc was not set, it asks you to compare the drawn rings with the image.
Otherwise, when the horizontal cut of the frame names hexagonal cylinders or lamellae, the window opens on standing
cylinders or standing lamellae with d₁ = 2π/q₁ of that cut. A cut with one maximum names no structure: d₁ is then
2π/q* of that maximum, and nothing is drawn until you choose the structure. It says where its start came from under **Structure**
until you change the structure, d₁ or αc; a window still on the rings takes the new ones when Results indexes them
again, for example after you set the film's αc.

1. Choose the **Structure**: lamellae parallel to or standing on the substrate, cylinders lying in the plane with
   (10) parallel to the substrate or standing on it, or spheres in a BCC lattice with (110) or an FCC lattice with
   (111) parallel to the substrate; or lamellae, hexagonally packed cylinders, BCC or FCC spheres or the double gyroid
   in domains of **every orientation (rings)**, where each reflection is a ring of radius |q| in the film.
2. Type the **First spacing d₁** in nm: the lamellar period, d₁₀ of the cylinders, d₁₁₀ (BCC) or d₁₁₁ (FCC), that is
   2π/q of the first reflection (for lying cylinders, BCC and FCC, of the lattice before it shrank normal to the film,
   step 3). The lattice length that follows is
   shown next to it. For standing lamellae and
   standing cylinders, the in-plane length 2π/q* of Results (section 5.4) is d₁.
3. **Spacing normal ÷ in plane** (lying cylinders, BCC, FCC): below 1 for a film that shrank normal to the substrate
   on drying or calcination; the spots move up. d₁ is then the spacing before it shrank; the spacing normal to the
   substrate, s·d₁, is shown next to the field.
4. **αc of the film**: the film's critical angle, which refracts the scattered waves. At 0 the window uses the one of
   **Mask & corrections ▸ Refraction in the film** when it is ticked, and otherwise says that refraction is left out.
5. **T** and **R**: each spot and Bragg sheet appears twice, T (filled) scattered from the incident wave and R
   (hollow) scattered from the wave the substrate reflected, higher in qz. Untick one to see the other alone. A rod
   (standing lamellae and cylinders) is drawn once: its T and R lie on the same vertical line. A ring is drawn solid
   in T and dashed in R, each labelled at its top: on the image T is the lower, narrower arc (the top of the ring in
   the film) and R the higher, wider one (most of the ring), and both end on the Yoneda band; a ring smaller than the
   incident wave's kz in the film shows in R only, as a closed loop.
6. **Refine from the Frame** (lying cylinders, BCC, FCC): with the drawn spots near the bright ones (d₁ and s within
   about 10 %), press it to fit d₁ and s to the positions of the spots on the frame; tick **Also fit αc** to fit the
   film's αc too, which needs T and R spots (the line says when the spots found allow it). The line below gives d₁
   and s with their errors, the spacing normal to the substrate with its error and how much smaller (or larger) it is
   than in the plane, the spots the fit rests on (T and R, off the specular rod, where the specular beam lies) and
   their RMS distance from the fit in pixels. The errors come from the scatter of the spot positions only; the line
   says how much s changes for +0.01° of αi and of a fixed αc, and d₁ grows with the sample–detector distance and
   the wavelength (1 % in either, about 1 % in d₁). The maxima used are drawn as small cyan rings. **Apply** puts
   the values in the fields and moves the drawn spots; **Undo** puts back the previous ones until a field is changed
   by hand. When the spots do not follow the structure (another structure, a start too far off, a wrong αc, an
   offset beam centre or sample roll) nothing is fitted and the line says what to check. Lying cylinders fit a part
   of the spots of a BCC (110) film; the line then says that as many spots or more lie away from the drawn ones and
   suggests BCC (110). Rods and sheets are not refined: their d₁ comes from q* in Results or from the peaks of the
   vertical cut. Rings are not refined either: their d₁ comes from Results ▸ Rod or ring.

The reflections are drawn on the detector image and on the q map with their indices: spots, Bragg rods (lines along
qz) and Bragg sheets (lines across). Each reflection is labelled once; where labels would overlap, on a row or stacked
less than a line apart as the tops of rings are, one is left out, and hovering a spot still gives its index, q∥, qz and
channel. Spots on the specular rod (such as 110 of BCC) are
drawn at qy = 0; their tooltip says how far they lie inside the missing wedge, the narrow region near qy = 0 that the
detector does not reach. Dashed marks on I(qy) show the rods and the columns of spots; on I(qz) they show the sheets
and the spots of the column the vertical cut lies on, so move the vertical cut onto a column of spots to compare its
T and R. A ring is marked on each cut where its T and R cross the middle of the cut's band, and on a horizontal cut
along the Yoneda band where they end. The table lists each
reflection with q∥ and qz in the film (for a ring its top, q∥ = 0 and qz = |q|) and the qz and αf of T and R on the
map; select
rows and press `Ctrl+C` to copy them. The line above the table gives αi and the αc used and where it came from
(*set from this frame, as said above* while the window holds the start taken from the frame; *the film's αc set in
Analyze, as said above* when rings were drawn at the film's αc). Without αi the window
asks for it, since T and R depend on it. **Save** of the image writes the figure with the reflections drawn and their
legend, which gives the structure, d₁ and αc and, for rings, T solid and R dashed, on the detector axes as on the
q map; **Save Image and Plots as One Figure** keeps the marks on the cuts.

The marks stay while **Show on the image and the cuts** is ticked, also after the window is closed; the legend on the
image names the structure, d₁ and the αc used. While they are shown, an export records the structure, d₁, the lattice length, the
channels and αc in `<stem>_analysis.json` (`lattice_overlay`), and after **Apply** the refinement with its errors
and spots (`refined_from_frame`). The window gives positions only: the intensities depend on the shape of the
domains and are not computed, so a reflection can be missing where the form factor has a minimum. The window does not
choose the structure for you. The formulas and the refinement are in
[Physics and Methods 8.9](Physics_Manual.md#89-lattice-of-an-ordered-film).

![A synthetic BCC film, (110) parallel to the substrate, d₁ = 15 nm, s = 0.90, αc = 0.16°, after Refine from the Frame and Apply: T spots filled, R hollow, the maxima used as small cyan rings, and the marks on the cuts](manual_images/en/07g_lattice.png)

## 6. Fitting

The **Fitting** page fits 1D curves with particle models. Two modes are switched at the top of the page:

- **Single analysis** — one curve, in four steps (section 6.2).
- **Batch / In-situ series** — selected text curves (also several intensity columns of one file), every curve of a
  folder, or every frame of a detector series, all fitted with the model of Single analysis (section 6.5).

Each mode keeps its curve, model and results when you switch. With no curve open, the Curve step offers
**Open Curve…** and **Fit a Folder of Curves…**. For a series or a batch of samples, fit one representative curve
here (predict its parameters, then refine), then press **Fit Every Curve in This Folder…** in Results.
Several TXT/DAT files can be selected together in **Open Curve…**. For a shared-q table, use **Import Curves…**
(in the arrow menu beside **Open Curve…**, in the Batch / In-situ series command bar or in the **Fitting** menu).
Several files, selected or dropped on Single analysis, open the same import preview.

Fitting works in nm⁻¹ and labels every axis and field with its unit. Analyze works in Å⁻¹; its curve files for
Fitting are in Å⁻¹ and are converted on opening.

Coming from version 0.0.2: the detector work of the former Cut & Fitting page is now in **Analyze**, which writes
the curve that Fitting fits.

| Former Cut & Fitting control | Now |
|---|---|
| Import image, Previous / Next | Analyze file list |
| Detector parameters | Analyze instrument profile (**Geometry…**, **Calibrate…**) |
| Find Yoneda & Set Cut, cut thickness | Analyze's automatic horizontal cut (drag the band or enter rows) |
| Optimize Center X | **Analyze ▸ Beam centre ▸ Refine x by Symmetry** |
| Mask negative pixels + guard | **Mask & corrections** step ▸ **Corrections** (folded) ▸ **Gap guard** (3 px by default) |
| Stack | **Data** step ▸ **Frames** (folded) ▸ **Sum** |
| Cut region width | Fitting's **Fitting range** |
| In-situ CBF / NXS series | Analyze ▸ **Send Series to Fitting…**, or the frames themselves in **Batch / In-situ series** (section 6.5) |

### 6.1 Curves Fitting reads

When two curves opened in Single analysis share a file name, the command bar includes the
distinguishing folder. Hover for the full path. The suggested name for **Save Curve and Parameters…**
also includes the folder. After a fit, opening a different curve keeps the model as a starting point.
The bar names its source until you change the model or fit the new curve.

Fitting reads `.dat`, `.txt` and `.csv` text curves and NXcanSAS files (`.h5`):

- Analyze's curve files, `<name>_fit_input.dat`, have four columns — q (Å⁻¹), intensity, σ and the number of
  detector pixels averaged — and a header recording where the curve came from.
- Any other `.dat` / `.txt` file with columns `q I [σ]` opens too. A header can state the unit of q: `q in <unit>`
  in a `#` line, or the name of the first column (`q (1/A)`, `q_nm^-1`, `# columns: qy (1/A) …`,
  `# q [1/nm]  I`). The file is then read in that unit; Analyze's curve files state Å⁻¹. If no unit is given,
  **Open Curve…** and dropping a single file ask you to choose one (section 6.2): GIMaP does not guess the unit
  from the q values. The default for files read via **Curve ▸ File ▸ q unit of files without one in their header**
  is Å⁻¹, also in the 1D Predict window. A file whose header states both Å⁻¹ and nm⁻¹ is not opened: *The header
  states q both in 1/A and in 1/nm; correct it to one unit.* A text file whose later data block states another q
  unit or another column order is not imported either; the message names the line. Keep each block in its own file.
  When the default is used for a file with no unit, a warning says so — *Unit of q assumed: Å⁻¹ (not stated in the file). If its q is
  in nm⁻¹, every length found (R, D) is wrong by a factor of 10 …* — with how to change it. The warning appears in
  the Curve card, in the Fit step, in the status line when the curve opens and in Results next to the values. When
  the q range in the assumed unit is also implausible for a GISAXS or SAXS cut (|q| beyond 10 nm⁻¹ = 1 Å⁻¹, or the
  whole curve below 0.02 nm⁻¹), the warning says that instead, and that R and D come out 10× too small or too large.
  A title line above the line of column names counts as part of the header. Rows that are not numbers, or hold NaN or inf, are
  left out, and the card and the status line give their number (*3 rows of the file could not be read as numbers
  and were left out.*).
- NXcanSAS files (`.h5`, HDF5 written by Analyze, SasView, Mantid and other programs; `.hdf5` and `.nxs` through
  **All files**): each SASdata group of the file is a curve — Q, I, Idev as σ, and Gaussian Qdev when present. q is
  read in the unit the file states on Q: 1/angstrom and 1/nm as they are, 1/m converted to nm⁻¹. The Curve card says
  *q read in Å⁻¹: stated in the file*. A Q whose unit Fitting does not know is read as if no unit were stated.
  Points that the file's mask leaves out are not fitted. For a file of several curves, **Open Curve…** (or a
  dropped file) asks which one to open and names it *file.h5 · curve 2*; **Import Curves…** takes every curve. A
  file of fits (Save ▸ Data and Fit, an In-situ series' **Fits as NXcanSAS…**) holds the fitted points and the model
  of each curve. Only its measured curves are offered (the first is preselected; a single one opens at once), and
  **Import Curves…** takes those, so the fits of a series open again as a series. An HDF5 file of detector frames is
  not a curve: dropped on the window, it goes to Analyze.

A `.csv` file is read by its column names: q is the column named q (`q`, `qy (A^-1)`, `q_nm^-1` …), I the one named
I or intensity, σ the one named sigma, σ, sig, sd, std, err, dI or uncertainty, and the Gaussian q width the one
named dQ or sigma_q. Other
columns (a model, residuals, terms, pixel counts) are ignored. So the cuts of the command line (`horizontal.csv`,
the names in its last `#` line), Analyze's curve tables and Fitting's own **Save ▸ Save Curve and Parameters…**
table open as they are. That table has q twice, in nm⁻¹ and then in Å⁻¹; the first is taken, in nm⁻¹. q is read in
the unit its column name states. A CSV without a header, with two or three columns, is read as `q I [σ]`, like a
`.dat` file. A line of text that is not short column names (a sentence describing the data) is not taken for a
header. When the column names are not recognised, a file of two or three columns is read by position as q, I and σ,
provided the names that are recognised stand in their places and the third column can be σ (no negative value, and
not larger than I in most of the first ten rows); the preview then says *Column names not recognized: the columns
are read by position (q, I, σ).* With more than three columns, or a third column that cannot be σ, GIMaP does not
guess: choose the columns. When the header is ambiguous (two intensities, q of two axes, or no header and more columns),
**Choose Columns** shows the header and the first ten rows, as **Import Curves…** does. It asks which column is q, I and σ
(or none), and the unit of q when the q column's name states none. The record of a fit names the columns read
(`curve.columns_read`).

A single text curve with unambiguous column names can also use `q sigma I`; the ten-row preview shows the roles.
Opening a shared-q text file (`q I1 I2`) as a single curve reads the first intensity without σ.
Single-curve text files without column names use `q I [σ]`. To supply Gaussian resolution, name the columns,
for example `# q_nm^-1 I sigma dQ`. dQ is one standard deviation, in the q column's unit by default.
Analyze's fourth column holds pixel counts and is not read as dQ. To split `q I1 I2 …` into curves, use
**Import Curves…**.

**Import selected files or several curves from one file**

![Previewing shared-q curves before importing](manual_images/en/11a_fitting_import.png)

1. Click **Import Curves…** or **Import 1D cuts…** on Start and select one or more
   `.txt`, `.dat`, `.csv` or NXcanSAS `.h5` files. A preview, which
   you can cancel, shows the first ten data rows, the column roles, the q unit and the total number of curves. The
   files are not changed. An NXcanSAS file gives every curve in it (one per SASdata group, in file order; the rows
   shown are those of the first), and the column layout does not apply to it.
2. For each file, check **Column layout**:

   | Layout | Interpretation |
   |---|---|
   | **Single curve: q, I, optional σ** | Match the named q, I and optional σ. Without names use columns 1, 2 and (if present) 3. |
   | **Shared q: q, I₁, I₂, …** | Column 1 is shared q; each remaining column is a separate intensity curve with no supplied σ. |

   A header such as `q I sigma` or `q I1 I2` suggests the matching layout; for a `q I sigma` file the note under
   the preview confirms *Columns matched by name: q, intensity and uncertainty (σ)*. Without a clear header the default is
   **Single curve**, because numbers alone cannot tell σ from I₂; select **Shared q** yourself when it applies.
   **Apply layout to all** sets the layout for files with matching columns.
   Columns labelled as errors (such as `sigma`, `sigma1`) are never imported as shared-q intensities, and columns
   labelled as intensities are never used as σ. When several curves have their own
   errors, put each curve with its error in a separate file.
   GIMaP Analyze's marked `q I sigma pixels` exports always stay one curve. Paired errors (`q I1 sigma1 I2 sigma2`)
   are not supported by this importer.
3. Choose **Use curves as**. **Independent samples (fit each curve)** is the default: each curve starts from the
   same Single analysis model, with no stage detection, odd-frame exclusion or continuity between curves.
   **Time series (file and column order)** takes the files in the displayed order, then the columns from left to
   right; check that this is the intended experimental order. It enables the usual series controls (section 6.5).
4. The q unit of each file is shown under its name. If **Choose unit** appears, set **q unit when absent from the
   header** for the unmarked curves of this import; import files separately if their unmarked curves use different
   units. A unit stated in a file always takes priority.
5. If a file fails the preview, the list names the error. For independent samples you can tick **Skip the listed
   files and import the remaining samples**. For a time series, fix the files and retry so the sequence keeps all
   its frames.
6. Click **Import N curves** to open the selection in **Batch / In-situ series** (from Start, one independent curve
   can open in Single analysis instead, section 3.2). The ten-row preview can miss an error farther down a file:
   the number of unreadable curves appears above the list, and selecting a failed row gives the reason.
   Select a representative curve and press **Open Frame in Single Analysis** to set up or refine the model, then
   return and press **Start**. The fit range and left-out points also come from Single analysis: check them before
   Start.

![Choosing the unit for an unmarked curve after excluding a text note](manual_images/en/11e_mixed_import.png)

The list and results name each curve by its file and intensity column. A project keeps the exact selection and
column mapping, including header names; on reopening it reports missing files or changed columns. The CSV and JSON
exports keep the source file and the q/I/σ columns used. A mapped curve opened in Single analysis keeps this source
in its fit record; **Import Curves from This File…** returns to the preview. The original files must stay
available. **Watch for new curves** is not available for a fixed selection: import again to change its files or
columns, or use folder mode to watch ordinary single-curve files.

Missing σ stays missing. Refine and Search then weight ln I equally; Predict parameters takes a relative σ from the
scatter of ln I about its trend (section 6.4). Each imported curve keeps q, I and its σ aligned by row; invalid
values in one intensity column do not remove valid points from another curve.

Other ways to get a single curve in:

1. **Open Curve…** in the command bar (`Ctrl+O` while Fitting is shown), or drop a curve file on the page.
2. **Analyze ▸ Send to Fitting** writes `<name>_fit_input.dat` and opens it here. The halves chosen in
   Analyze become the **Halves of the cut** in Fitting:

   | In Analyze | In Fitting |
   |---|---|
   | Both halves on \|qy\| (two colours) — default | Both halves on \|q\| |
   | Mean of both halves | Mean of both halves |
   | qy < 0 half | q < 0 half |
   | qy > 0 half | q > 0 half |

   When the folder next to the data cannot be written, Analyze asks for another folder and keeps it for the
   session. A GIWAXS I(q) opens with a note at the top of the page: Fitting's models are particle form factors for
   the horizontal cut of a GISAXS frame, so no method is recommended for it. For diffraction peaks, use
   **Analyze ▸ Batch Export ▸ Peaks of the ring regions**.
   A transmission I(q) is identified separately: no substrate or angles apply, the particle models are evaluated at
   q_z = 0, and Fit hides **Cut geometry and substrate…** and **Reflected beam present in the data**, Model hides
   **Grazing incidence and substrate** (the button and the section show while Model still holds angles or a substrate,
   to remove them). A radial curve whose file does not record the
   measurement opens as *Radial I(q) · measurement geometry unknown*. Neither starts a particle search automatically.

3. **Analyze ▸ Results ▸ Fit details ▸ Show in Fitting** (after a GISAXS automatic analysis, section 5.5) opens the
   same curve and puts the selected solution into **Model**. The automatic analysis uses Fitting's own model
   (Predict parameters, sizes *Gaussian, by number*), so the solution comes in unchanged; the status line says how
   closely Model reproduces the solution's curve. **Refine in Fitting** opens the curve without a solution.

### 6.2 Single analysis: one curve in four steps

**First curve.** Drag a file onto the page or click **Open Curve…**; several files selected there open as a batch.
If the file omits the q unit, check the original export settings and choose **Use Å⁻¹ (1/Å)** or **Use nm⁻¹ (1/nm)**.
The numbers shown are the file's original q range. Choosing the wrong unit changes lengths by a factor of ten. **Cancel** returns to the previous curve. The choice is remembered for
the file's folder: the next file of that folder without a unit opens in it at once, and the Curve card says the unit
was *chosen for this curve*; **Import Curves…** preselects it for files of that folder. Fitting displays q in nm⁻¹;
above the plot of a curve read in Å⁻¹ the title says so (*q read in Å⁻¹, shown in nm⁻¹*).

![Choosing the q unit before fitting a curve](manual_images/en/11d_curve_unit.png)

Another curve starts from the current model (section 6.1): review fixed parameters before fitting it. Changing
curves, replacing the model or undoing an edit discards a number typed but not yet confirmed.

The dashed **starting model** is a preview. Check the particle shape in **Model**, choose a method in **Fit**
and run it. Check the residuals and warnings in **Results** before saving. To correct a unit selected for this
curve, use **Curve ▸ Change q unit…**. Changing the unit reopens the curve and clears its fit and fitting range.

To continue a saved fit, open the arrow beside **Open Curve…**, choose **Open Saved Fit…** and select the JSON
written by **Save Curve and Parameters…**. GIMaP checks the source curve's SHA-256 and restores its column or frame
selection, q unit, halves, range, excluded points and saved model. You can cancel the check in its progress window
and keep the curve already open. Change a setting and run the fit. **Results ▸ Compare with Saved Fit…** shows the
saved and current values, errors, bounds and point counts side by side. The new fit JSON names the original record
by path and SHA-256. Choose a new file name to keep both records.

![Recorded and current model values after narrowing the GALAXI fitting range](manual_images/en/11c_saved_fit.png)

![Fitting, Single analysis](manual_images/en/11_fitting_single.png)

*After Predict parameters, Results shows the least-squares values and posterior medians. The model and residuals appear on the right.*

The page is laid out like Analyze: the steps on the left, each saying where it stands, and the plots on the right.

- **The curve plot**: the points (paler outside the fitting range), the model over the whole curve and the
  **orange band** of the fitting range (drag it). **Components** (off at first) shows the additive contributions to
  the intensity: particles, the constant background and any beam-tail or low-q term. The total model uses a thicker
  line, dashed for the starting model and solid after fitting, and contributions are thinner dashed or dotted lines. The arrow beside **Components** chooses which
  contributions are shown.
- **The residual plot** below shows (I − model)/σ for the selected intensity weights, or ln(I/model) for a log fit.
- **The command bar**: **Open Curve…** (its menu: **Load Model…**), **Undo / Redo** (`Ctrl+Z` / `Ctrl+Shift+Z`),
  the selected fit method (`Ctrl+Return`), **Stop** and **Save** (**Save Curve and Parameters…**, **Plot…**,
  **Model…**, **Solutions…**). Every change of the model, the fitting range or the left-out points is one undo step,
  and so is every fit, solution used and model loaded. Undo brings back the fit of the state it returns to, with its
  χ²ᵣ and errors (or none, before the first fit); Redo brings the later fit back. After Undo or Redo the status line
  names the step (*Undone: the fit (Refine).*), and the buttons' tooltips name the step they would take (*Undo:
  solution 2 in Model (Ctrl+Z)*).

Showing or hiding contributions keeps the current x/y limits, including a manual zoom. By default, automatic limits
and **Reset** use only the data and the total model, so small component tails can lie below the visible range. To
see them, select **Include components in auto range** in the component menu; the view resets at once, and later
**Reset** uses the same choice. Log axes do not draw zero or negative values. These choices affect only the
display: fits, residuals and **Save ▸ Save Curve and Parameters…** keep the complete model and all contributions.
Contributions are intensities that add up to the model, not particle fractions. For a batch result, choose
**Open Frame in Single Analysis** to inspect its contributions here.

**1. Curve**

- The card shows the points, the q range in nm⁻¹ (in Å⁻¹ in the card's tooltip), *σ from the file*, and the unit q
  was read in with its source (*q read in Å⁻¹: stated in the file*, or *… not stated in the file: the setting for
  files without one*). The fit weights each point by 1/σ. Points whose σ is zero, negative or missing are left out of
  the fit, and the card gives their number (*4 points with a zero, negative or missing σ were left out: they cannot
  be weighted …*). The card says *σ from the file* only when the fitted points are weighted by it.
  Without σ, a warning in the card says what each method does — *⚠ No σ in the file. Predict parameters: a relative
  σ of 3.4 %, estimated from the scatter of ln I about its trend. Refine and Search: ln I is fitted, every point
  weighted alike.* — and the Fit step repeats it for the method chosen. Points with a negative or zero intensity are
  counted. With σ they are fitted like any other point (*12 of the 400 fitted points have a negative or zero
  intensity (9 negative, 3 zero): they are kept and weighted by their σ …*, in the card and in the status line when
  the curve opens). Without σ they are left out, because ln I has no value there, and a warning gives their number.
- How to set the fitting range, what Add Particle offers, what each method does and how to fix values are in the
  tooltips of those controls; the steps themselves say where things stand.
- **Halves of the cut**, for a cut through the beam (q < 0 and q > 0): **Mean of both halves** (averaged where
  both halves were measured; across a gap of one half, and beyond its end, the other half alone, never
  interpolated), **Both halves on |q|**, **q > 0 half** or **q < 0 half**. *Predict parameters* fits one curve:
  on **Both halves on |q|** it switches the box to the mean and says so. *Refine* and *Search* fit both halves.
  The half fitted is shown under the fit quality and recorded with the fit.
- **Fitting range** in nm⁻¹, or drag the orange band; **Whole Curve** fits every point.
- Under *File* (folded): **q unit of files without one in their header**, Å⁻¹ by default; the In-situ series uses
  it too. A file whose header states its unit (Analyze's curves: Å⁻¹) is always read in that unit. Changing the
  setting reopens a curve that used the default. A unit selected for one curve stays with it. For a curve that states one, the status line says why
  nothing changes. A project and the last session keep this setting and the unit each curve was read in. A saved
  curve opens as it did, unless its header states another unit than the one saved: it is then read in the stated
  unit, and the status line (for a project, its notes) says so.
- **Leaving points out**: switch on **Exclude** above the plot, then click a point to leave it out of the fit
  (click again to take it back), or drag a box around several. They are drawn as red ×, the Curve step says how
  many, and **Include All** takes them back. The left-out points are kept with the curve (and in a project) and
  written in the fit's record.

**2. Model**

- **Add Particle** adds one card per particle: **Sphere**, **Random cylinder**, **Upright cylinder**, **Core–shell
  sphere** (a core of radius R in a shell of thickness **t**, the core's contrast **ρc/ρs** times the shell's),
  **Hemispheroid** (islands with their base on the substrate, such as metal islands grown by sputtering: base radius
  R, height **H/R** times R, the same ratio for every size; half an ellipsoid of revolution, not a spherical cap) or
  **Lying cylinder** (rods or wires lying flat on the substrate at a random azimuth, such as nanowires or
  block-copolymer cylinders in the film plane: radius R and number-mean length **L**, the same for every radius, with
  **σL/L**, the relative spread of the lengths, held at 0.2 unless you tick its **fit**). For every cylinder R is the
  radius, half the thickness seen in microscopy. An **Upright cylinder** stands on the substrate and a
  **Random cylinder** takes every orientation, as in a solution; the tooltip of each cylinder in the list says which.
  Rods aligned along one direction in the plane are not covered, since their cut depends on the sample's azimuth.
  Core–shell spheres, hemispheroids and lying cylinders are for Refine and Search only, since Predict parameters does
  not propose them. H/R shows in the curve only
  with the cut's angles: without them a hemispheroid scatters like a sphere of the same radius, so the fit keeps H/R
  at its value and does not count it as free; with the angles and the substrate chosen, one horizontal cut gives H/R;
  with |r| free and no substrate it trades off against the reflection, and the vertical cut fitted together with the
  horizontal one gives it. The note under the card says which applies; its link goes to **Grazing incidence and
  substrate**. Refine compares eight values of H/R, before and again after a first refinement, and also refines from
  those that compare best, keeping the lowest χ² (Fit Several Curves Together does the same), so flat islands are
  found from the default of 1; this makes a Refine of hemispheroids take a few seconds. Low, narrow islands (R about 3 nm or less with H below about 1.3 nm, at
  αi ≈ 0.4°) leave H/R open on one cut: its ± or *at a bound* says so, and the vertical cut gives it.
  A curve shows the length of lying cylinders from about q = 2π/L upward: when its lowest q, q_min, lies above that,
  the results say L is *not determined* and that the rods are longer than about 2π/q_min, and R is not affected;
  the χ² profile of L (**Uncertainty and Report…**) gives the lower limit to report, often well above 2π/q_min, for
  the σL/L held, and a curve to lower q shows longer rods. A short L that the curve leaves loose (its ± above L/3, or
  L at its lower limit) is *not determined* too; enter a length known from SEM or AFM and untick its **fit**. A
  length the curve determines rests on σL/L: another spread can change L by much more than its ±, so enter the
  spread of lengths from microscopy when you know it; when the curve reaches q_min·L ≤ 3 it can fit the spread
  itself, and the results say so. Refine also compares eight lengths between 1.5 R and 200 R in the same way and keeps
  the lowest χ² (Fit Several Curves Together does the same). Switching a cylinder card that has a height h to a lying
  cylinder starts L at h; other cards start L at 50 nm or 4 R, whichever is longer.
- Each card has **S(q)** on or off (the interference between neighbours; off in a new card). Turn it on when the
  particles are dense or the curve shows an interference peak; for a dilute sample leave it off (its tooltip says
  the same). With it on, **Interference** chooses the
  function: **1D paracrystal** (the default: D and **σnn/D**, the relative standard deviation of the distance
  between neighbours), **2D hexagonal paracrystal** (a disordered hexagonal lattice in the plane, averaged over its
  orientation: D and σnn/D) or **Hard spheres (Percus–Yevick)** (radius **R_HS** and volume fraction **φ**). The last
  two are for Refine and Search. **Coupling** is LMA (P·S, the default) or DA (sizes independent of positions)
  ([Physics and Methods, sections 9.5](Physics_Manual.md#95-structure-factor-one-dimensional-paracrystal) and
  [9.14](Physics_Manual.md#914-models-for-manual-fitting)). The values are scale, R and **σR/R**, h and **σh/h** for
  random cylinders, t and ρc/ρs for core–shell spheres, H/R for hemispheroids, L and σL/L for lying cylinders, and
  those of the interference function. Spreads are relative
  everywhere (as in Analyze's results and in 1D Predict). The scale is the intensity of the particles at q = 0,
  where every form factor is 1.
  For upright cylinders with a height distribution, DA averages the scattering amplitude over heights as well as
  radii. This changes the contrast of the structure peak in the horizontal cut. A horizontal cut does not show the
  height of upright cylinders, so an **Upright cylinder** card has R and σR/R only and says where the height comes
  from: the vertical cut, fitted together with the horizontal one (**Analyze ▸ Send Both Cuts to Fitting** or
  **Fitting ▸ Fit Several Curves Together…**, section 6.6).
- Each value is one line: its name (the tooltip gives its name in links, such as `R_1`), the value, ± its error after a
  fit, **min** and **max** (with **Ranges**), **fit** and **=** (link). Two populations fit on one screen.
- For **Refine** and **Search**, choose **Sizes** for each population. **Gaussian, by number** uses centre R and
  width σ = R·(σR/R), restricted to positive radii within four σ. **Log-normal, by number (median)** uses median
  M and s = SD(ln R); its number mean is M exp(s²/2) and its relative standard deviation √(exp(s²) − 1).
  **Schulz (Gamma), by number** uses number mean R and relative standard deviation w, with shape 1/w² and scale Rw².
  The results give the number mean and relative standard deviation after normalization, and the mean by intensity
  (weighted by V², as the curve sees the sizes). The radius to report is R of the table with its 68 % interval, the
  size law and its width: the mean by number, or the median for **Log-normal, by number (median)**; a line under
  the averages says which. A Gaussian by number wider than σR/R = 0.25 is cut at R = 0, so R is its centre and the
  mean by number above it is larger. The two means are for comparison with microscopy (by number) and other scattering
  results (by intensity); for cylinders a further line gives the thickness 2R, their diameter, with its ±. For
  hemispheroids whose H/R was fitted, a further line gives the island height H = (H/R)·R
  in nm, its ± from R and H/R with their correlation (*not determined* first when the curve leaves it open); Fit
  Several Curves Together gives the same line. For lying cylinders whose L was fitted, a line appears when the curve
  leaves L open towards long rods (*not determined*, with 2π/q_min), leaves a short L loose (*not determined*, with what
  to do when the length is known) or shows it only beyond 2π/q_min (check the χ² profile of L before reporting it); the
  table then reads *not determined (longer than ~2π/q_min)* — once a χ² profile of L has run, *not determined
  (> its lower limit, χ² profile)* —, *not determined (L ± σ)* or marks the ± with ⚠, its tooltip the line. A length
  the curve determines with σL/L held shows *(σL/L 0.2 held)* beside its ± and gets a line on the spread it assumes:
  for q_min·L ≤ 3 it suggests fitting the spread, above it entering the spread from microscopy or reporting the range
  of L from fits with σL/L 0.1 and 0.3. When σnn/D of a component ends at its upper limit, the curve shows no
  neighbour order: D reads *not determined (value nm)* with ⚠, its tooltip what to do ([Physics and Methods,
  section 9.5](Physics_Manual.md#95-structure-factor-one-dimensional-paracrystal)). After Predict parameters, report the least-squares value with its interval; a posterior
  median far from it means the curve determines the value poorly (the column tooltips say so). Saved models keep their
  original laws. Models with these laws, weights or file resolution are saved in the `gimap_fit_model_v3` JSON
  format.
- Under **Resolution**, choose **Constant σ_q** (0 gives an unsmeared curve) or **Resolution from the file**.
  The latter averages each particle term at |qᵢ + dQᵢ Z|, with Z a standard normal variable. dQ must be finite and
  nonnegative at each fitted point; a point with a width of zero is evaluated directly.
- Under **Weights**, **σ from the file** uses the residual (I − model)/σ, **Relative (σ = I)** uses (I − model)/I
  and **Poisson (σ = √I)** uses (I − model)/√I. **None (fit ln I)** uses ln I − ln model; this is also the default
  when the file has no usable σ. Relative, Poisson and log fits use positive intensities only.
  **Save Curve and Parameters** records these choices, and the fit report lists them. [Physics and Methods, chapter 9](Physics_Manual.md#93-size-distributions)

![Size law, resolution and weights for a manual fit](manual_images/en/11b_manual_fit.png)

- Values are typed as described in section 3.3; a thousands separator is not accepted (`1.234` is never read as
  1234). To turn off the beam tail for a manual fit, set **Tail A** to **0** and clear **fit** on that row.
- **fit** ticked: the fit adjusts the value. Unticked: the value stays fixed.
- **=** links the value to another (**Same as**: e.g. one σR/R for two populations) or to an expression of others
  (**Expression…**: `2*R_1`, `R_1 + t_shell_1`; numbers, + − * / **, sqrt, exp, log, min, max …). A linked value is
  greyed. It follows the others while you edit and in every fit, is not fitted itself, and takes its error from
  theirs. The card **Links and constraints** lists every link (× unlinks), **Particles do not overlap** (D ≥ 2R,
  R_HS ≥ R while both are fitted; on by default) and the inequality constraints. **Add Constraint…** takes, for
  example, `D_2 >= 2*R_2 + 3`. Links and constraints are saved with the model and in the fit's record. Removing a
  particle removes the links and constraints that read it ([Physics and Methods, section 9.15](Physics_Manual.md#915-links-and-constraints-between-parameters)).
- **Ranges** shows each value's min – max. The fit keeps the value inside it; *Search the ranges* searches
  across it. Typing a value outside its range widens the range. For linear terms such as intensity and background,
  **∞** means no upper limit; untick it to enter a finite maximum.
- **Background and beam tail**: a constant background, the beam tail A / (1 + (|q|/w)^ν) at q = 0 (**Tail A**,
  **Tail w**, **Tail ν**: the wings of the resolution function about the direct and reflected beam; Predict parameters
  fixes ν at 2), and the q resolution **σ_q** (0, off,
  by default). An overall factor k, fixed at 1 by default, multiplies the particles and the tail. The tail's ranges
  follow the curve: A up to 10× its largest intensity, w from 0.3 q_min to min(30 q_min, q_max), ν from 1 to 6.
  They are set when a curve opens with the starting model and when Refine or Search starts from the generic ranges
  (the status line says so); ranges you type are kept. A curve from which Analyze subtracted a background frame opens
  with the tail off (Tail A = 0; A, w and ν fixed; the status line says so): the background frame held the beam's
  tail. Tick **fit** on Tail A, w and ν to fit one anyway. Such a curve's Background may also go below zero (lower
  limit −10ⁿ above the curve's largest intensity): the constant left after a subtraction can be negative. The next
  curve without a subtracted background fits the tail again and keeps Background ≥ 0. With Tail A or Diffuse A fixed
  at 0, the term's width and exponent are not fitted and not counted as free values. A tail at an edge of its range, or with no finite error, is
  flagged after the fit ([Physics and Methods, section 9.6](Physics_Manual.md#96-parameters-and-defaults)). The model as a formula, and how **σnn/D** relates to the σD/D of earlier versions and of 1D Predict, are in Physics and
  Methods, [section 9.2](Physics_Manual.md#92-the-intensity-model) and
  [section 9.5](Physics_Manual.md#95-structure-factor-one-dimensional-paracrystal).
- **Diffuse term**: the diffuse scattering of a rough interface, A_d (1 + (|q|/w)²)^−(1+H) (**Diffuse A**,
  **Diffuse w** = 1/ξ with ξ the correlation length, **Diffuse H** the Hurst exponent). It is off in a new model
  (Diffuse A = 0, fixed); free Diffuse A, w and H to use it. Predict parameters uses it, and the beam tail; when
  the model you set up held either at 0, the status line and the Run Log say that the solution fits it and how to
  fit without it. With **Diffuse H** held at 1
  it has the Debye–Bueche (Debye–Anderson–Brumberger) form A_d (1 + q²ξ²)⁻² of a random two-phase structure, such as a
  polymer blend, a bulk heterojunction or a porous film: free Diffuse A and w only, and ξ = 1/w is the correlation
  length of the two phases; the Methods text then names the term by this form. The fit sets ξ only when the bend of
  the curve near q = 1/ξ lies inside its q range.
- **Grazing incidence and substrate**: αi, αf, λ and the effective reflection coefficient |r|, arg r. With αi = αf = 0
  (the default), spheres are evaluated at q_z = 0, the effective interface approximation, which needs nothing about
  the substrate. Enter αi, αf (the row of the cut) and λ to evaluate spheres as the direct plus the exit-reflected
  path, and free |r| and arg r to fit the reflection. The manual DA uses the same paths for upright cylinders with a
  height distribution, and hemispheroids and lying cylinders use them (and the four-term DWBA below) as spheres do. After a fit with the
  angles entered, the results show q₊R of every sphere.
  **Substrate** (under the values): *Unknown* (the default, the levels above), a substrate of the table (**Si**,
  **SiO₂**, **Glass (plate)**, **Au**, **Kapton (polyimide)**: δ and β at the cut's λ, 4.9–30 keV) or **Typed δ, β**. With a substrate and
  both angles, spheres use the four-term DWBA, with Fresnel reflection for a bare interface or Parratt reflection
  for a specified film (|r| and arg r are then not used). The line below says which level is in use (*Level:
  Four-term DWBA, substrate known on Si (δ = …, β = …)*). Predict parameters uses the same substrate in the
  likelihood and keeps it in each solution
  ([Physics and Methods, section 9.17](Physics_Manual.md#917-the-four-term-dwba-with-a-known-substrate)). When to use which, with examples on Si and on a polymer film:
  [Physics and Methods, section 9.10](Physics_Manual.md#910-spheres-and-cylinders-in-a-horizontal-cut-the-effective-interface-approximation);
  how to read a fit with three populations: [section 9.11](Physics_Manual.md#911-the-three-population-model).
- After a fit every value shows its ± error, or *⚠ at a bound* (orange) when it stopped at the edge of its range
  (section 6.3, *Values at the edge of their range*).

A new installation starts with a neutral model. Set the particle and its sizes for your sample, or let the Fit step
find them.

**3. Fit** — one **Method** drop-down and one button. **Method** has three entries: **Predict parameters**
(GIMaP's network, then least squares), **Refine the values in Model** and **Search the ranges, then refine**
(section 6.3).

- When a curve opens, the page chooses its method. An unfitted GISAXS horizontal cut gets **Predict parameters**,
  and the line under **Method** says why: *Recommended for this curve: a GISAXS cut not fitted yet.* Every other
  curve keeps the method chosen before; a GIWAXS I(q) never gets a recommendation. After a prediction the method
  turns to **Refine the values in Model**. If GIMaP's network is missing, the line under the method says so and
  names its file (section 14.3).
- For Predict parameters, **Particles** sets the compositions tried. **Cut geometry and substrate…**, under every
  method, sets the scattering model: the angles, the substrate and where the particles lie (section 6.4).
- Press **Fit** in the command bar (`Ctrl+Return`) or the button below, which carries the method's name (for
  example **Refine**). A progress bar and **Stop** appear while it runs. **Refine** and **Search** continue from
  their own result while χ²ᵣ falls by more than 0.1 % (at most 5 more runs; the Run Log and the report give the
  number).
- **Options** (folded): **Evaluations at most (Refine, Search)** (automatic by default).

**4. Results**

**Check the residuals before quoting a value.** The optimizer can converge even when the fitted curve misses the
data. With σ from the file, a converged fit with χ²ᵣ above 10 is marked *Poor fit*; the warning covers every value,
spacing included, and stays in the report and the JSON record. A fit whose residuals stay on one side along stretches
of the curve — about σ or more, as the residual plot shows them — is marked the same way (*the model misses the curve
systematically*) at any χ²ᵣ, and so is such a solution of **Predict parameters** in Model: its heading reads *Needs
attention*. When the deviations beyond the noise are about 1 % of the intensity or less, stretches on average and
single points each, as very precise data show them, neither mark is given, whatever χ²ᵣ: a note under the quality gives
how far the model departs from the curve there and says that the errors treat these deviations as noise and may be too
small. A fit that did not converge is marked as provisional.
Under a poor fit a line says what to try next: after **Refine** or **Search the ranges**, **Predict parameters**,
which proposes particle shapes and start values from the curve (the warning's **Predict Parameters** button runs it
on this curve), or, for a solution from Analyze (**Show in Fitting**, **Refine with Log-normal Sizes**), runs it on
this curve with the model as it is, since Analyze's search can end in another fit; once Predict parameters has run on this curve, also after a Refine of its proposal, and for particles
it does not propose (core–shell spheres, hemispheroids, lying cylinders), the model (particle shape, structure factor), the fitting
range or **Search the ranges**. When no particle has S(q) on and the curve has a peak the model misses, the line names
its position first, before Predict parameters, and **Turn On S(q) and Refine** turns S(q) on, starts the distance from the peak (D = 2π/q for the 1D
paracrystal) and refines (*Physics and Methods* 9.8). When S(q) is on but the fit washed the peak out (σnn/D 0.5 or
more, or the distance at a bound), the line names the peak and **Start Distance from the Peak and Refine** starts the
distance from it again. With the particles on the top surface of a coated substrate (a top layer, or one thicker
than the beam reaches), the line then offers **Place Them Inside the Layer and Refine**: particles inside the layer
scatter with its own field (section 6.4); the result line gives the χ²ᵣ on the surface, **Undo** returns to that
fit, and the step is not offered again for that model. With S(q) on and sizes that spread (σR/R 0.05 or more), the line
offers the other coupling, **Refine with DA** (or **Refine with LMA**): near and below the interference peak the two differ
by tens of per cent, and which one a sample follows is not known beforehand. After that refinement the result line
gives the χ²ᵣ of the first coupling, and **Undo** returns to that fit; the line does not offer the first coupling
back for the same model. After **Search the ranges** the line no longer suggests the search. The button of the next
step stays under the line in Results as long as the fit is the current one.

**Restore fit and errors** returns from a prediction to the preceding fit on the same curve without a new
calculation; **Undo** and **Redo** go one step at a time. The solutions of **Predict parameters** belong to the
substrate and angles they were searched with: when an edit or Undo changes these in Model, Results says so, and
**Predict parameters** searches again with the new ones.

![Returning from a prediction to a refinement](manual_images/en/restore_fit.png)

![A converged fit with systematic residuals](manual_images/en/fit_quality.png)

The results, from the top:

- The quality: χ²ᵣ (with σ) or the variance of ln I (without σ), the points, the free values and whether the fit
  converged. When no curve that Refine or Search tried was better than the start, it says *did not improve on the
  start values*: the start values are kept, the fit is not called converged and no errors are given. Without σ this
  happens when the start already describes ln I better than any curve whose scales the fit solves; change a value,
  or use Search. Refine and Search refuse a curve with fewer points than free values plus one (*Only 5 points in the
  fitting range for 9 free values: a fit needs at least 10 …*) and a curve with no intensity above zero.
  After Predict parameters it gives the number of solutions and says that the most probable is in Model; **Refine**
  then reports the fit quality and the uncertainties the data allow.
- What to do next: **Refine These Values** (after a prediction) and **Fit Every Curve in This Folder…** (the
  In-situ series on this curve's folder, each curve starting from this model). To fit again with the values, fixed
  values and ranges now in Model, press the command bar's button, which carries the method's name.
- **Fit details…** (labelled **Review fit warnings…** when a warning is flagged) opens a separate window, which does
  not block the page, with boundary diagnostics, correlations and assumptions. After Predict parameters it gives the
  posterior of the solution in Model (section 6.4).
- **Uncertainty and Report…** (after Refine or Search): **Errors and correlations** lists every free and linked
  value with its 1σ error, shows the correlation matrix as a heat map with its values, and names the pairs with
  |r| > 0.9. **χ² profile** fixes one value at a grid of values, fits the others again and gives the Δχ² = 1
  interval (**Run Profile**, **Stop**). When Δχ² crosses 1 on one side only, it gives a lower or an upper limit (1σ,
  84 % one-sided) with what to report (for example “> 340 nm”) and the 95 % one-sided limit (Δχ² = 2.71), and *not
  determined* when it crosses on neither side; the best-fit value is then not a result of its own. When the grid
  points either side of a one-sided limit are far apart, it suggests more points. Grid fits that did not converge
  are drawn hollow and listed, with whether one of them is next to a limit; values at a bound in the fit or in a grid
  fit near the crossings (Δχ² ≤ 4) are named; points above Δχ² = 10 lie outside the automatic view, and a note under
  the graph counts them (zoom out to see them; Copy Data has them).
  Changing the curve, the fit, the value or the grid (5–41 points) clears the profile; a stopped run is only a
  preview and gives no interval. **Save Profile…** writes a complete profile —
  graph, grid of fits and record (`profile.png`, `profile.csv`, `profile.json`) — into a new subfolder. A bound can
  limit the interval; if a better fit appears on the grid, refine again before reading the interval.

  ![Saving a radius profile](manual_images/en/11d_fitting_profile.png)

  When the beam tail amplitude sits at its zero bound, the 1σ errors depend on the starting tail shape; the
  warning also appears in the series table and its JSON record. When the tail is wider than the first fitted point
  and gives more than 10 % of the model at twice that q, a warning says so: such a tail can take up scattering of the
  particles (a spread of sizes, large clusters), and a fit can then look good with wrong values. Fix **Tail w** at the
  first point or below, Refine, and compare χ²ᵣ and the values. **Fit report** shows the report — data file and its SHA-256, q range, model
  (with the cut geometry, the substrate and the layer the particles are in, as Methods gives them),
  every value ± error with its status, χ²ᵣ, the correlated pairs, the settings — as Markdown, HTML or text, to
  **Copy** or **Save Report…** ([Physics and Methods, section 9.16](Physics_Manual.md#916-uncertainty-after-refine-and-search)).
  A value the curve does not determine (its error not finite, or above 10× the value) is marked ⚠ in the table and
  the report.
  **Posterior check (MCMC)** samples again with a second sampler. For a Predict parameters solution it samples the
  same posterior (same likelihood, model error and prior) and checks the Monte Carlo accuracy of this mode. For a
  Refine or Search result it samples the fit's likelihood. **Run Check** starts two independent ensembles at
  dispersed importance samples or, when starts are missing, at draws from the prior box. **Steps** (default 3000)
  and **Walkers** apply to each ensemble. **Seed** reproduces the run. **Stop** keeps the completed steps. The table
  compares the MCMC median and 68 % / 95 % intervals with Predict's sampled intervals when available, or else with
  the least-squares reference. Read the autocorrelation time τ and the split R̂ across ensembles together. The
  verdict needs at least 50 τ kept steps per ensemble and R̂ below 1.05 for every value. A ⚠ marks non-overlapping
  68 % intervals. **Trace of** plots one value along the run. **Save Check…** writes the run and its diagnostics as
  JSON, including the curve source, model and point selection. Changing the curve, the points, the fit or the model
  clears the check.
  [Physics and Methods, section 9.19](Physics_Manual.md#919-posterior-check-by-mcmc).

  ![Posterior check](manual_images/en/27_fitting_mcmc_check.png)

  *A short run after Predict compares the sampled intervals and reports τ and split R̂. Here the ensembles have yet to converge.*

- The parameter table lists the particles' values first. Background, beam tail, diffuse scattering and resolution
  fold under **Background and resolution (n)** below it; **Copy Table** copies every row, folded or not.
- When there are several solutions (of Predict parameters, or of Analyze), the drop-down above the parameter table
  switches the whole solution: parameters, errors, total curve, components and residuals together. The exported
  record names the selected solution. Each entry gives the solution's number and name — numbered (*Sphere #1*,
  *Sphere #2*) when two have the same composition — its χ²ᵣ, p and short flags (*⚠ at bound: Tail ν*; the full
  sentences on hover), and *incomplete* for a solution kept when Predict was stopped. After **Refine These Values**
  the first entry is that fit (*Refined from solution 1 (Refine) · χ²ᵣ 1.04*), and the quality box says that the
  values come from a new refinement of solution 1. The solution's own values and intervals stay with it below.
- Right-click the curve: **Show components** and **Components** show or hide each population, the constant
  background and the low-q term. This changes only the display.
- The values, each ± its 1σ error (the covariance at the solution, scaled by χ²ᵣ). With a Predict parameters
  solution in Model and no fit since, ± is half the width of the solution's 68 % posterior interval (the tooltip
  gives the interval; the column header reads **± 68 %**, after a fit **± 1σ**). When the least-squares value lies
  far from the middle of that interval (the interval includes it, so it can be one end), the cell gives the two sides
  instead (*+1.03 / −0.00*). After Predict parameters the notes
  also say which radius to report, as after a fit. The scales and the background then show **–**:
  Predict solves them for every sample, so they have no interval. A value the curve says little about (its 68 %
  interval spans most of its allowed range) has ⚠ beside its ±; the tooltip gives the interval and the next step: fix
  it at a value you know (TEM, SEM) or narrow its range in Model, then predict or refine again. A value that ended on
  a bound of its range has ⚠ beside its ± as well, and its tooltip says to widen the range or fix it; when a
  population's σnn/D ended at its upper limit, its D reads *not determined (… nm)*, as after a fit. Select values and
  press **Fix**, **Let It Fit** or
  **Range…** (or right-click); the next fit uses them. **Range…** shows the value's min – max in Model. A
  free value without an error from the fit shows **–**, and its tooltip says why (at a bound of its range, the Scale
  of its population or Tail A at 0, or not constrained by the curve).
- **Other solutions** (folded): the solutions of *Predict parameters*, each with its χ²ᵣ and either its probability
  **p** or its **BIC weight** (the column tooltips define both; the row tooltip gives the number of points behind
  χ²ᵣ). R and D show every population, in the order of the radii (`3.06 / 6.02`, `49.4 / –`). For two solutions of
  the same composition, the tooltip names the values in which they differ (σnn/D, σ_q …). A solution from
  **Show in Fitting** shows the χ²ᵣ of Analyze's fit (section 5.5) until you fit it.
  **Use This Solution** puts one into Model (Undo brings the previous model back). **Export Solutions…** (also
  **Save ▸ Solutions…**) writes every solution: `<curve>_solutions.csv` (a row per solution and parameter: the
  composition, probability, χ²ᵣ and its points, flags, whether it is incomplete, and the value, posterior median,
  68 % and 95 % intervals and least-squares error), `<curve>_solutions.json` (the record of Save Curve and
  Parameters with every solution under `predict`) and `<curve>_solutions_curves.csv` (the points and every
  solution's model, residual and terms).
- **Save Curve and Parameters…** writes a CSV with q (nm⁻¹ and Å⁻¹), I, the σ used in the objective, the model,
  the residuals, dQ in nm⁻¹ when file resolution was used, and each model term. A JSON record next to it holds the
  model, the fit (errors, values at a bound, correlations) and the points used; after Predict parameters also every
  solution (`predict`: composition, probability, χ²ᵣ, flags and every value with its median and intervals). Choose
  the type **NXcanSAS (*.h5)** for an HDF5 file with two SASentry groups: the points fitted (Idev = the σ used for
  fitting, Qdev = dQ when used) and the model, with Q = |q| in 1/nm. The record is then next to the file and inside
  it. **Save Plot…** writes the plot and residuals as a PNG, SVG or PDF on white, with the visible terms, the shaded
  fitting range (named in the legend) and, with file-σ weighting, the measured error bars. Its title says what the
  line is (*Fitted model*, *Trial model · no fit*, *Poor fit · check residuals* …) and the model, as *upright
  cylinder + 1D paracrystal*; under it χ²ᵣ of a current fit and the intensity column read. The model is drawn over
  the points. **Save Model…** writes the model as JSON, to
  load for another curve with **Load Model…**; it carries no fit statistics and can be saved before any curve is
  open (a plot needs a curve).
- **Copy Methods Text** (beside **Save Plot…**) copies two paragraphs for a paper from the last Refine or Search. The
  first says how the curve was fitted: the points and q range (and which halves of a cut, the points left out by
  hand), the model of each population (shape, size distribution, structure factor with LMA or DA) with the
  background and beam-tail terms, the scattering geometry (q_z = 0, the two paths, or the DWBA on the substrate with
  αi, αf and λ), the q resolution, the weighting and method, that the errors are 1σ from the covariance scaled by χ²ᵣ,
  the values held with their values and the links. The second gives what the fit found: each population's values
  with their 1σ errors, 2R of cylinders, H = (H/R)·R of islands, χ²ᵣ (log RMSE for a curve without point errors)
  with the points and free parameters, and, for a poor fit, the fact as a sentence for the paper (*With χ²ᵣ above 10
  the model does not describe the curve within its uncertainties: its values are not measurements and are given
  without uncertainties.*, the values then without their errors; or that the residuals stay on one side). What to
  check before quoting follows the two paragraphs on a line of its own, *Before quoting these values (not part of the
  paragraphs): …*. A value the curve does not determine reads *not determined*, without a number in
  front: for rods longer than the curve shows, with 2π/q_min; after a χ² profile of that value, with the profile's
  limit and its confidence. Scales, background and tail values are not said, and no file name or folder is written.
  The arrow copies the text in English or Chinese; **Show** in the notice opens what was copied. **Save Curve and
  Parameters…** writes the same text beside the table as `<name>_methods.txt`.
  Before any Refine, with a solution of **Predict parameters** in Model (unchanged), the paragraphs are that
  solution's: how the network proposed starting values, least squares refined them and the posterior compared the
  solutions, then the values as the Results table gives them, with their 68 % intervals (or ± the least-squares error
  when the sampling did not converge), and the share of the weight other models, and other solutions of the same
  model, keep. When another model keeps at least 20 % of the weight, the line after the paragraphs asks to choose the
  model before quoting; when another solution of the same model does, to compare the two.
  [Physics and Methods 14.12](Physics_Manual.md#1412-the-methods-paragraph)
- For a curve read from mapped columns, **Curve** lists the columns used and those left out. An exported plot names
  the intensity column and the state of the model: a model not fitted yet, or changed since the fit, is drawn
  dashed, and the file name ends in `_trial` or `_stale`.
- **Run Log** (folded) at the bottom.

What to check:

- A fit belongs to the curve and points it was made on. When you change the halves, the fitting range or the
  left-out points afterwards, the Fit and Results steps say *Changed after the fit: Fit again*.
- Opening another curve stops a running fit; a fit that ends after that is discarded, and the status line says so.
- A save that fails (for example on a read-only file) leaves the earlier file unchanged and says why.

The model, the method and the choices (**Particles** too) are kept for the next session, and the last curve opens
again. A different curve that arrives during startup takes precedence.

### 6.3 Fit methods

One **Fit** button runs the method chosen in **Method**. Fitting has one network method, **Predict parameters**,
and two least-squares methods that start from Model as it is:

| Method | What it does | When to use it |
|---|---|---|
| **Predict parameters** | GIMaP's network proposes compositions and values; Fitting's model weighs them against the curve (a posterior), and least squares refines each solution. Every solution has its probability and the 68 % interval of each value (section 6.4). | A GISAXS cut whose particles or sizes are unknown; it also tells how probable each solution is and how well the curve fixes every value. Chosen for an unfitted GISAXS cut. |
| **Refine the values in Model** | Bounded least squares from the values in Model, with Fitting's own model; stays near them. | The model is close: after a prediction or a solution, after Analyze, or to get errors. |
| **Search the ranges, then refine** | Differential evolution across the ranges of the free values (log scale when a range spans 10× or more), then refinement from the three best starts. | The start is poor but you know the family and sensible ranges. Slower. |

- The scales (every particle's scale, the background, the peak A) are solved within their limits by bounded
  weighted least squares at every step, so the search moves only sizes, spreads, distances and the peak's shape.
- **Stop**: *Refine* and *Search* keep the best values so far, and the result is reported as stopped, never as
  converged. Stopping *Predict parameters* keeps the solutions sampled so far, marked *incomplete* (section 6.4).

**Values at the edge of their range.** Model's fixed values and min–max ranges are hard limits for Refine and
Search, including population scales and global terms. The fit never widens a range or fixes a free value by itself.
A value that stopped at an edge of its range is named under **Fit details…** (*… stopped at a bound of its range:
widen the range or fix it.*): change its range in Model (**Range…**) or fix it, then fit again (the command bar's button, for example **Refine**). Predict
parameters searches the network's full range for each proposed value and flags values at its bounds. Level 4 keeps
supplied upright-cylinder heights and widths fixed (section 6.4).

### 6.4 Predict parameters and 1D Predict

**Predict parameters** finds the particles of a cut and their values from the curve. You choose which particles to
try and, if you know them, the cut's angles and substrate. You get one or more solutions, each with its probability,
the 68 % interval of every value and flags for what to check.

It is Fitting's one network method. GIMaP's network, trained on simulated cuts of Fitting's own model, proposes
compositions and values. The model weighs them against the measured points (a posterior), and least squares refines
every solution. The intervals and probabilities allow the model an error of 5 % of the intensity at every point,
since the model describes a measured curve only to a few per cent; the fit itself and its χ²ᵣ use the curve's own σ.
The network (about 13 MB) comes with GIMaP and runs with numpy; nothing else has to be installed.
[Physics and Methods, section 9.13](Physics_Manual.md#913-predict-parameters) describes the method and its
benchmarks. The scripts in `tools/benchmarks/` of a source checkout compare **Predict parameters** with Search on
simulated cuts ([README](../tools/benchmarks/README.md)).

- **For the curve open in Fitting**: the method **Predict parameters** of the Fit step (below).
- **For a list of curve files**: **Tools ▸ 1D Predict — Fit Many Curves…** opens the 1D Predict window (further
  below). To fit every curve of a folder with
  your model, use the In-situ series instead (section 6.5); its **Predict each frame** runs Predict parameters on
  every frame.
- Analyze's **Run Automatic Analysis** (section 5.5), Batch Export's **Particle model of the horizontal cut**
  (section 5.7), **Process with AI** (chapter 10) and the command line fit a GISAXS cut with Predict parameters too.

1D Predict reads measured I(q) curves only; a GIWAXS peak table is refused.

**What to enter in the Fit step**

1. In **Fit**, select **Predict parameters** (preselected for an unfitted GISAXS cut). Under it, **Particles**
   chooses what it tries:
   - **The particles in Model**: the 1–3 particles of Model — their families, and whether each has the paracrystal
     (**Distance D**). The populations are taken in the order of their radii. With no particle in Model, Predict
     takes **Spheres and upright cylinders (1–2)**.
   - **Spheres and upright cylinders (1–2)** or **Any particles (1–3)**: the network proposes the four
     compositions it finds most probable among these, and its most probable for every number of populations; their
     probabilities decide.
2. A cut sent from Analyze brings its incidence angle, exit angle and wavelength into Model when it opens. The line
   under **Particles** names them and the level they give (*Cut from Analyze: αi 0.463°, αf 0.1755°, λ 0.134 nm ·
   spheres: two paths, reflection fitted*), and the Run Log records them. The reflected path changes the curve of
   spheres, hemispheroids and lying cylinders. An upright cylinder's form factor separates into a q_y and a q_z
   factor, so along a horizontal cut every path changes only its scale: the substrate does not change its fitted
   curve, and the Methods say so (with **DA** and a height spread the coherent share depends on the paths). When
   Analyze's automatic analysis fitted this frame
   on a substrate (Si given as an answer, in the notes or the file's header), Model takes that substrate too and the
   line reads *four-term DWBA on Si* (with its top layer, if the run had one). A substrate taken this way goes with
   the curve: the next curve sent replaces it with its own or removes it. A substrate you set in Model stays, and the
   Run Log names both. When that run was given **Particle shape (GISAXS)**, a Model you have not edited (no edit, fit,
   loaded model or project) becomes the population the run reported, that shape with or without S(q) as its solution
   had it, and **Particles** is set to **The particles in Model**, so that Predict parameters fits the shape you gave.
   These particles go with the curve, as the substrate does: the next curve sent replaces them, and a curve without a
   given shape gives back the Model and the **Particles** choice held before. A Model you edited keeps its particles,
   and the Run Log names what the run fitted. A curve opened afterwards without such a record
   returns these values to what Model held before, unless you entered them yourself. When Model's angles or
   wavelength differ from those recorded with the open curve (an edit, a model loaded afterwards), the line says so
   in colour and gives the recorded values. To enter or change the
   geometry, open **Cut geometry and substrate…** and enter the incidence and exit angles in degrees and the
   wavelength in nm or the photon energy in keV. The beam field stays empty until a wavelength is entered or comes
   with the curve, and **OK** waits for it once an angle or a substrate is set; Return moves to the next field, and the
   dialog shows the unit chosen last time. The geometry recorded with the curve is shown above the form;
   **Copy αi, αf and λ to model fields** copies it (for a record without the exit angle, **Copy αi and λ to model
   fields**; enter αf yourself). **OK** applies the values to the model. For a known substrate, select Si, SiO₂, plate glass, Au or Kapton (4.9–30 keV), or select
   **Typed δ, β** and enter both optical constants at the cut's wavelength. For a coated substrate, tick **Top layer**
   and enter the film thickness in nm; under **Layer material** choose a material of the table — SiO₂ for a
   thermally oxidised Si wafer, **Polystyrene (PS)**, **PMMA** or **Cellulose** for a polymer film — whose δ and β at
   the beam's wavelength fill the two fields, or **Typed δ, β** and enter them. A layer of the table keeps its name
   and takes its δ and β at the cut's wavelength, also when the energy changes later; Methods says that they are the
   bulk values. The polymers are at their bulk density
   (1.05, 1.18 and 1.50 g/cm³); a porous or less dense film needs its own δ and β. The Fit panel and Fit details name the substrate.
   Particles inside the top layer (nanoparticles in a polymer film, pores in an oxide, the domains of a block
   copolymer) scatter with the layer's own field. Set **Particles** to *Spread through the top layer* (their centres
   anywhere in its depth) or *All at one depth in the top layer* and enter **Depth of their centres (nm)** below the
   layer's top; *On the top surface* is the default. For a layer thicker than the beam reaches, tick **Thicker than
   the beam reaches (the substrate under it does not count)** instead of entering its thickness, also for particles
   on its top surface (the layer then takes the substrate's place); with the particles inside, the layer needs its β
   above 0. Enter δ and β of the medium around the particles: the matrix's for dilute particles; when
   the particles change the layer's mean density noticeably (a few volume per cent of a metal in a polymer, a porous
   oxide), the volume average of particles and matrix, or the value from the layer's Yoneda band (αc = √(2δ)). Model
   and the Fit step then say that the particles are inside the layer and what it lies on. Spheres and upright
   cylinders are computed inside a layer; for upright cylinders a horizontal cut gives the same radius and spacing
   inside the layer and on it. Sizes that do not fit in the layer are left out, and Methods says so when they carry
   at least 1 % of a population's intensity; every fit keeps a sphere's radius small enough to fit. Predict
   parameters refines the network's proposals with the particles on the surface, keeps the best two solutions of
   every composition, and refines each with the particles inside the layer; those solutions are compared by BIC and
   their intervals are least-squares errors (*refined inside the layer* in the list of solutions). How it is
   computed:
   [Physics and Methods, section 9.21](Physics_Manual.md#921-particles-inside-the-top-layer).
   The geometry sets the level of the scattering model:
   - level 1, the effective interface: both angles zero;
   - level 2, the Born term at the cut's q_z: a single angle;
   - level 3, the two-path model with a fitted effective reflection coefficient: both angles, substrate **Unknown**;
   - level 4, the four-term DWBA: both angles and a known substrate, with Fresnel reflection for a bare substrate or
     Parratt reflection for the film;
   - inside the top layer: both angles, a known substrate, a **Top layer** and **Particles** set inside it (the four
     waves of the layer's field).

   With **The particles in Model**, each upright cylinder keeps its supplied height, width, size law and coupling.
   With several populations, identify them by increasing radius when you enter the heights or read the results.
   Model and the saved solutions keep the geometry. How each particle is computed at each level:
   [Physics and Methods, section 9.13](Physics_Manual.md#913-predict-parameters).

   ![Analyze record and current model settings](manual_images/en/predict_substrate.png)

   With αi alone (level 2), the Born term takes q_z = k sin αi, as if the cut lay on the sample horizon. A cut along
   the Yoneda band lies higher, at q_z = k (sin αi + sin αc), so this q_z is too small there by k sin αc (a third of
   the right value when αi = 2 αc): enter αf of the cut as well when you know it.

   Predict uses its own Gaussian size model, whichever of the three number distributions Model has, except for
   level-4 upright cylinders with supplied heights. It uses its own q resolution and the curve's measured σ.
   Models saved by earlier versions keep their Predict size-law and coupling conventions.
3. Without σ in the file, Predict takes a relative σ from the scatter of ln I about its trend (at least 1 %); the
   Curve card names its value, and the 1D Predict window uses the same estimate.
4. Press **Fit**. It runs in a separate process. The line under the bar gives the step — *Step 1 of 3 · Network
   proposals: composition 2 of 4*, *Step 2 of 3 · Refining the modes …*, *Step 3 of 3 · Sampling the posterior:
   solution 2 of 3* — the time since the start and, once an item of the step is done, about how long the step still
   takes. **Stop** ends it at once. Solutions whose posterior was sampled before Stop are kept, marked *incomplete*,
   with probabilities over those alone; with none sampled, nothing changes. For a curve of a few hundred points
   it takes some seconds with **The particles in Model**, from some tens of seconds to a few minutes with
   **Spheres and upright cylinders (1–2)** and a few minutes or more with **Any particles (1–3)**, whose random
   cylinders are slow (20–30 s per least-squares fit). The time grows with the number of points and of compositions
   tried, and depends on the computer. Sizes *Gaussian, by intensity* take several times longer than *Gaussian, by
   number*, whose averages come from tables. Predict uses half the computer's logical processors, at most 12 (the
   environment variable `GIMAP_PREDICT_THREADS` sets another number), in as many worker processes, fewer when the
   computer's memory is short; the results are the same with any number. While it runs, the plot shows the
   network's first guess, then the fit just refined (grey, dashed) and the best so far (green), each with its χ²ᵣ.
   Other programs that compute at the same time slow it down. When the computer's memory runs out, Predict stops
   with *The computer ran out of memory*: close other programs and run it again.

Predict has nothing else to set. Step 1 weights the network's samples of each composition against the curve.
Step 2 refines the most probable values by least squares; when none refines below χ²ᵣ 2, it searches the ranges of
the two best compositions. Step 3 samples the posterior around the solutions within a BIC of 20 of the best (at
most four), which gives their probabilities and intervals.

A solution keeps the geometry and any upright-cylinder height distributions supplied for level 4. Batch solutions
also store the fitted model, including its resolution and parameter bounds, so opening one in Fitting reproduces
its curve. A fixed value or a narrower range in the receiving Model can change the transferred curve.
**Refine** afterwards keeps the values you fix.

**Reading the result**

- The solutions go to **Results ▸ Other solutions**, highest weight first, each with χ²ᵣ and its probability **p**
  or **BIC weight**. The highest-ranked solution is in Model, and **Method** turns to
  **Refine the values in Model**. A composition is the particle family of each population and whether it has a
  paracrystal, in order of increasing radius. How the weights are computed, and the BIC weights used when sampling
  fails, is in [Physics and Methods, section 9.13](Physics_Manual.md#913-predict-parameters).
  The probabilities compare the compositions tried and the distinct solutions of each. A solution with p 0.6 next
  to one with 0.4 means that the curve does not decide between them. With two or three populations this is common:
  another R of one population at the same D, or the paracrystals of two populations exchanged, can describe the
  curve as well. Predict tries these too and lists them; look at the others before you report one.
  When the highest-ranked solution has two or more populations, Predict then searches its composition a second time
  from other proposals of the network, without sampling (the last line of the progress, *Searching the leading model
  a second time*). An R or D that a solution of that search fitting about as well places elsewhere is not determined:
  the **Results** table shows *not determined (this fit …; second search …)* without a posterior median, Fit
  details gives both values and no interval, and the selector marks the solution *second search: R (2)*. The D of a
  population whose R is not determined (at a bound, spread over its range or placed elsewhere by the second search)
  is not determined either: Results shows *not determined (this fit … nm)* without a posterior median, and Fit
  details and the Methods paragraph add *the radius of these particles is not determined*. Fit details also give a
  value at a bound or spread over its range as *not determined (… here; …)* with its reason, and no median for it. **Stop**
  during the second search keeps every solution, sampled and complete, without that check.
  The order can differ from that of χ²ᵣ: the probability counts a model error (5 % of the intensity on every point
  and a smooth deviation along q) and the range of values around a solution that fit the curve, χ²ᵣ only its best
  point with the counting errors. The Fit step calls
  the first *most probable* (or *highest BIC weight*), and the status line names a later solution with a lower χ²ᵣ.
  Probabilities
  are relative to the compositions tried: with **The particles in Model** only one is tried, and its single solution
  shows no probability (*Only this composition was tried*).
- χ²ᵣ = Σ((I − model)²/σ²)/(N − number of free values), with the curve's σ, over the points Predict fitted. Points
  below the network's q window are left out, and the status line, the table's tooltip and Fit details give their
  number (*χ²ᵣ 1.04 over 596 of 598 points; 2 below the network's q window*). The same number is shown wherever the
  solution appears. A later **Refine** fits every point of the fitting range and says so when its χ²ᵣ is over other
  points.
- **Results** shows the **least-squares value** used in Model beside the **posterior median** and its central 68 %
  interval (hover over the median, or open **Fit details…**). The JSON record, solutions CSV and fit report keep
  both. **BIC weight** marks a comparison that fell back to BIC. For evidence comparisons, Fit details gives, last,
  under *Sampling details*, the effective sample size, the bootstrap error of the log evidence (200 resamples) and
  the resulting 68 % Monte Carlo range of the composition probability. Below 50 effective samples the sampled quantiles use tempered weights. A
  dash means that no sampled estimate is available.
- **Fit details…** gives, under *Sampling details*, the number of fitted points and the point spacing near the
  measured intensity maximum, as a ratio to the validation grid (397 linearly spaced points over 0.02–2 nm⁻¹, Δq = 0.005 nm⁻¹). A ratio of 3 means
  that the points near the maximum are three times as far apart as on that grid. Below 80 points, check whether the
  cut resolves its features. Above 400 points, sampling can fall back to BIC: narrow the **Fitting range** (Curve
  step) to the q where the curve has its features and run Predict parameters again.
- For a measured cut with a reflected beam, select **Reflected beam present in the data**. For a level-1 fit, enter
  the measured q₊ under **Measured q_z for level-1 flags (nm⁻¹)** if you know it; this value affects only the flags.
  In Single analysis, opening another curve or a project clears both settings.
  On such cuts, levels 1 and 2 flag sphere and random-cylinder radii above q_z·R = 1.2 (`qzR_cov`): their 68 % intervals are then too narrow. Level 2 adds `qzR_fail` above 2. Use both
  angles for level 3, or fit the four-term DWBA with a known substrate. Level 3 flags interval coverage above 1.7,
  and the level-1 `qzR` radius-bias flag also starts above 1.7.
  At levels 2–4, an upright cylinder with fitted q₊R > 2 may stand for a sphere of similar radius (`cyl_sphere`).
  At any level, a cylinder with a known height also gets this flag if 0.8 ≤ h/(2R) ≤ 1.25 and q_z·R > 1.2.
  The coverage at each level is in [Physics and Methods, section 9.13](Physics_Manual.md#913-predict-parameters).
- **Fit details…** also shows the 68 % intervals, extended to include the least-squares value: the refined value
  first, then its interval, e.g. `R 4.12 [4.08, 4.16] nm`, and the probability. When a refined value lies at an end
  of its interval, a line says so (*the refined value lies at the edge of the posterior: the model describes this
  curve only within the model error; report the interval, not the value alone*). Below it come the remarks, one line per kind:
  - a value the curve says little about (its interval spans most of its allowed range);
  - a value at a bound;
  - strongly correlated values;
  - few effective samples (the intervals are then rough);
  - values from a fit with the model error added to σ;
  - solutions compared by χ² and their number of values (BIC), because the posterior's sampling did not converge —
    usually a curve the model does not describe within its errors; the intervals are then the least-squares errors;
  - values a second search of the same model places elsewhere (its result, also when it finds nothing, is a line
    under *Sampling details*).

  The remarks about the background, the beam tail and the resolution follow in one paragraph (*Background, beam
  tail and resolution: …*); an absent term (Tail A = 0) is not flagged. The values are named as in Model (Tail ν,
  σ_q, σR/R (1): the population's number in brackets).
  A population whose size the curve does not show is named too: one whose Guinier region lies at or below the
  lowest q, or one smaller than the curve resolves (a smooth background). In the first case the curve shows only its
  decay, which roughness or a rise at low q also produce: check it before you report particles of that size.
  A sphere or random cylinder fitted at q_z = 0 (no angles in Model) whose q_z·R at the cut is above 1.7 is named as
  well: its radius is then biased, usually too small; give both angles. GIMaP can say this only where it knows the
  cut's angles, as in the automatic analysis (section 5.5), or when you enter the measured q₊ yourself.
- **Refine These Values** (or **Refine the values in Model**) then gives the least-squares errors under Model's own
  limits.

The network covers cuts spanning a factor 10–300 in q (points below q_max/300 are left out, with a note), one to
three populations, and radii from 0.5/q_max to 5/q_min.

**The 1D Predict window**

![The 1D Predict window](manual_images/en/13_1d_predict.png)

*The selected curve and its candidate appear on the left. The right-hand panels show the fit and its parameters. Indicate a reflected beam in the settings when the measurement contains one.*

The window runs Predict parameters on every curve listed; it has no other method.

1. **Add curves…** lists text curve files (`q I [σ]`; `.dat`, `.txt`, also comma-separated `.csv`). **Use current
   cut** takes the curve open in Fitting instead. The line under the buttons gives the unit of q each file is read
   in: the unit its header states or, for a file whose header states none, the setting **q unit of files without
   one in their header**. A file whose header states both Å⁻¹ and nm⁻¹ is not fitted and is named there.
2. **Parameters…** sets:
   - **Complete composition**: up to three boxes for the particle families, when you know them (each population with
     the paracrystal). With every box on *Auto / unused*, the network chooses among all compositions.
   - **q unit of files without one in their header**: Å⁻¹ by default, as on the Fit page (settings saved with nm⁻¹
     keep it). A file whose header states its unit of q is read in that unit (how a header states it: section 6.1);
     Analyze's `_fit_input.dat` files state Å⁻¹ and need no setting. **Use current cut** is converted
     automatically. When a file states no unit, a warning under the status line names the file, the assumed unit
     and how to change it. The candidate's tooltip and its *Parameters and units* text repeat it, and the records
     keep it (`curve_notes`).
   - **q sides**: *Each half separately*, *q > 0 half* or *q < 0 half*.
   - **Cut geometry and substrate…** applies one measured geometry and substrate to every curve in this run.
     With a substrate selected, both cut angles set q_z, and level 4 replaces the **Cut qz** setting.
   - **Cut qz (nm⁻¹)**: the cut's q_z, at whose Born term spheres are evaluated. Unticked (the default), q_z = 0,
     the effective interface. The exit-reflected path needs both angles: fit such a curve on the Fit page with the
     angles in Model.
   - **Relative σ added to counting σ** (10 % by default) and **Absolute σ added to counting σ** apply only to **Use
     current cut** on a curve that Analyze wrote with the pixel counts of its detector columns. They are added in
     quadrature to the counting σ. A curve without σ gets the relative σ of Predict parameters, estimated from the
     scatter of ln I about its trend (the same value as on the Fit page; points with a negative or zero intensity
     are left out). Each candidate records it (`sigma_source`, `sigma_relative`, `curve_notes`).

   The files are read as on the Fit page: any header lines (also a title line above the column names), and commas,
   tabs, semicolons or spaces between columns. Negative and zero intensities are counted in each candidate's
   `curve_notes`.

   **Save Settings** keeps them. Settings saved with an earlier method (*General V5*, *Single RC specialist*,
   *Physical fit* or *fit1d*) open as Predict parameters; only fit1d's cut qz is kept, as **Cut qz**.
3. **Fit curve** (**Fit N files** when several are listed) starts, **Cancel** stops (finished files stay saved),
   **Open results** opens the run folder.
4. The table lists the candidates of every curve and half: **Curve / side** (the file and + or −; for a file also
   the unit its q was read in, with its source on hover), **#**, **Components** (S sphere, RC random cylinder, VC
   upright cylinder), **logRMSE**, **RMS/σ** and **Stage**.
   Select one to see, in the tabs on the right, its **Fit plot**, its **Parameters and units** and the **Batch log**.

The **Stage** of every candidate is *Network + posterior* (Predict parameters); hover for its probability and
flags.

**Where the results go.** Each run of the window writes a new folder `AI_Fitting_Output/v5_<date>_<time>_<µs>/` in the GIMaP user data folder (also for the portable version). **Help ▸ Open User Data Folder** opens it. It holds `request.json`, `batch_summary.json`,
`top20_candidates.json`, `fitting_run_summary.json` and, for every curve and half, `solutions.json` (parameters,
units, the stage that ran, the probabilities and intervals), `display.npz` and
`fitting_curves.csv`. `request.json` and `fitting_run_summary.json` list the unit each curve's q was read in
(`q_units`); each file's entry in `batch_summary.json` and its candidates in `top20_candidates.json` carry it as
`q_unit_read` and `q_unit_from`. The folders are not removed automatically. Fits you save yourself (**Save**) go
where you choose.

**The network file.** The weights of Predict parameters are in `src/gimap/features/fitting/domain/posterior/data/`
(`flow_v1.npz`, with its record `flow_v1.json` and model card `MODEL_CARD.md`), both in the portable version and in
the Git repository. Predict checks them against the SHA-256 in the record before it uses them; with a changed or
missing file it does not start, and the message names the file (section 14.3). Predict parameters replaces the
earlier methods *General V5*, *Single RC specialist*, *Predict parameters (fit1d)* and *Find the particle shape (no
AI)*, removed in 0.2.0 (Physics and Methods, chapter 10).

### 6.5 In-situ series

![Fitting, In-situ series](manual_images/en/12_fitting_insitu.png)

*Four synthetic detector frames fitted with a sphere model. At 7 s the model misses part of the measured curve. The table flags frame 4 and the trend shows R and D with their least-squares standard errors.*

The **Batch / In-situ series** tab fits curves with the model of Single analysis. The command bar has
**Import Curves…**, **Choose Folder…** and **Start**; **Pause** and **Stop** appear while fitting runs, and
**Save** once frames are fitted. **Import Curves…** takes selected files and shared-q tables (section 6.1).
The folder and time-series controls below apply to folder mode and ordered sequences. Imported independent samples
all start from the same model and have no stage detection, odd-frame exclusion or continuity.

For imported selections, the command bar and Curves step flag known read errors in the selected range.
When every selected curve has failed to load, **Start** is disabled. Change the range or correct and
reimport the data. A mixed batch can run. Failed reads stay in the per-frame record with their reasons.
Further errors can appear when fitting reads curves outside the preview.

Folder discovery, unit-header inspection, previews, detector-frame cuts and watching run in the background.
While the first list and preview are prepared, **Start** is unavailable and **Stop** cancels the preparation.
**Stop** while a curve or frame is being read takes effect when the read returns: that frame is skipped and not
counted as a failed fit. **Pause** lets the current frame finish first. Completed results stay.

**1. Curves**

- **Choose Folder…** (or drop a folder on the page), **Fit Every Curve in This Folder…** in Single analysis'
  Results, or, in Analyze, list the frames and choose **Send Series to Fitting…**. Analyze exports every frame
  (optionally summed N at a time) into `<name>_fitting/`, and the series opens here with its curves listed.
- The frame range and halves controls wait until listing has finished. The start strategy, method and follow choice
  can still be changed, and a project saved during preparation keeps them.
- If the folder has no matches, use **Import Curves…** to select the files individually, or enter
  the common part of their names in **Files** (for example `sample_*.dat`) and press Enter. Check the
  preview and q units before starting. Avoid a pattern that includes result tables.
- **Files** is the pattern: `*_fit_input.dat` by default; any `.dat` / `.txt` curves work. **Also in
  subfolders** looks deeper.
- **Detector frames.** **Files** can also name detector files (`*.cbf`, `*.tif`, `*.edf`, `*.nxs` …), and a folder
  that holds frames but no curves switches to its frames by itself. Every frame is cut as Analyze cuts the frame it
  has set up: instrument profile, αi, beam centre, masks and corrections, bad pixels, the cut of the series and the
  halves. A NeXus/HDF5 file gives every frame, a set of module files is one source, and Analyze's **Sum** groups
  neighbouring frames. Each frame gives the same curve as `<stem>_fit_input.dat` (q in Å⁻¹), in memory only:
  nothing is written next to the data. The step says whose set-up is used. While Analyze has no frame set up, it
  says why and Start does not begin. **Take Analyze's Set-up** takes Analyze's current set-up and cuts the frames
  again. The JSON record keeps Analyze's settings.
- Folder curves are listed in counting order of their names (`frame_2` before `frame_10`) and numbered 1, 2, 3 … in
  that order. **Frames**: first – last of these numbers, and **Every** n-th.
- **The unit of q**: every curve file is read in the unit its header states, else in Single analysis' **q unit of
  files without one in their header** (its value at Start, kept for the run). The step counts the listed curves by
  unit and source — *2 curves: q in Å⁻¹, as their header states*; *1 curves: q in nm⁻¹, no unit in their header
  (Single analysis ▸ Curve ▸ File)*. A file whose header states both units is named and not fitted, and its frame
  says why. Detector frames are cut in Å⁻¹.
  Imported selections keep the fallback unit chosen in the import preview; a unit in a file's header still wins.
- **Watch for new curves**: while the series runs, the folder is checked every 2 s, and curves written into it
  (for example by Analyze during a measurement) are fitted too. A new file is taken once its size and time are the
  same at two checks. A file changed after it was read is fitted again. A folder that cannot be read is waited for.
- **Frames of another incidence angle**: a series fits the frames measured at the αi of Single analysis' model
  (Model ▸ Geometry). Analyze names the αi of each GISAXS cut in its fit input; a frame at another angle (a run
  that switches between 0.4° and 0.1°, say) is listed with **–** and *measured at αi 0.1°, the model's αi is
  0.4°…*, is not fitted and does not break the chain or start the next frame. The summary counts them
  (*2 at another αi*), and the record lists them under `other_angle`. To fit another angle, set the model up on
  one of its frames and run a series of its own. Curves without an αi in their header, and a model with αi 0,
  are fitted without this check.
- **The exit angle of each frame**: Analyze also names the αf of each horizontal cut, and every frame is fitted at
  the αf of its own cut; the αf in Model ▸ Geometry is that of the frame Single analysis was set up on. With the cut
  held for the series (section 5.6) every frame has that αf. With **Find the cut again in every frame** the cut
  follows the Yoneda band as it moves, every frame has its own αf, and the log says so at the first frame whose αf
  differs from the model's (*Each frame is fitted at the exit angle of its own cut: frame 6 at αf 0.183° …*). The
  table then has an `alpha_f_deg` column, and the record gives each frame's αf. The substrate of the model stays as
  it is. This matters near the critical
  angle: fitted at the model's αf instead, a band that moved by 0.02° can give a radius a third too small with an
  equally good fit. A free αf (Model) is fitted instead.
- **Halves of the cut**: every frame is fitted on one curve — **Mean of both halves**, **q > 0 half** or **q < 0
  half**. Until you choose, it takes the halves Analyze sent the curves with; else those of Single analysis, unless
  they are both on |q|; else the mean. The line under it says where the value comes from. Curves with q on one side
  only have no halves: the box is switched off, and its tooltip says why. A frame without points on the chosen half
  fails with *No points on the q > 0 half* (or *q < 0*); it is not fitted on the other half.
- Once the curves are listed, they are compared in the background (section 7.1). The step says how many stages
  and odd frames there are, and the list is coloured by stage. **Leave out the odd frames** is on by default. An
  odd frame that is the first or last of the series is said but kept: it is compared on one side only, and the
  first frames of a fast change differ most from the rest.

**2. Start**

- Every frame uses the model, the fitting range and the left-out points of Single analysis (**Edit in Single
  Analysis** changes them) and the halves of the Curves step. Every method keeps Model's fixed values and limits;
  values at a bound are reported, and the limits stay as they are (section 6.3).
- **Each frame starts from**:
  - **The previous frame's result** (default) — for a slowly changing sample. A frame that did not converge
    makes the next one start from Single's model again.
  - **The model in Single analysis** — every frame independent of the others.
  - **The previous result; the Single model at each new stage** — follows the sample within a stage and starts
    afresh where the curves change course.
  - **Previous result, Predict at chain breaks** — each frame starts from the preceding fit. Predict parameters
    (section 6.4) retries the frame when the fit fails or does not converge, when a new stage begins, or when χ²ᵣ
    exceeds 2 and is more than 3 times its value at the preceding frame or at the start of the current chain.
    Predict uses the particles of Single's model. Among the solutions at least a tenth as probable as the most
    probable one, it takes the one closest to the preceding frame. The better of the two fits is kept and sets the
    reference χ²ᵣ for the new chain. If the manual size law, weights or resolution differ, Refine starts from the
    network values with the manual settings before the two fits are compared. A value at a bound (the beam tail,
    the background or any other), a value the curve does not determine and a poor fit are flagged separately. A
    model with no particle or more than three is only refined (the Run Log says so).
- **Refine again in a backward pass**: once every frame is done, each frame from the last but one to the first is
  refined from the result of the frame after it, and the better of its two fits is kept. A sample whose first frames
  are hard to fit is then followed back from where the fit is sure. Not while **Watch for new curves** waits for
  curves.
- **Method**: **Refine (fast)**, **Search the ranges, then refine (slow)** or **Predict each frame**.
- **Predict each frame** gets solutions for each curve with the particles of the starting model. **Prefer the
  solution that continues the previous frame** (on by default) takes the closest eligible solution in ln R, ln D
  and ln(σ_R/R). A solution is eligible when its probability is at least 0.2 times the maximum for that frame; a
  chained restart uses 0.1. With no previous fit, at a new stage, or with an independent start, *Predict each frame*
  takes the most probable solution. Turn off both continuity options to take the most probable solution in every
  frame. A change of the cutoff or of the pass direction can move a step in the series.
- **Smooth across frames (hidden Markov model)** uses the whole series to choose a path through the Predict
  solutions. **Log step per frame (s)** sets the expected size of change between selected frames; the default, 0.1,
  is about 10 %. A smaller value favours smoother paths and can suppress a short-lived change. While frames arrive,
  each is first chosen on its own; when the queue is empty, GIMaP computes the path. With **Watch for new curves**,
  later frames can change earlier choices.
- Then press **Start** in the command bar. **Pause** and **Stop** act after the frame being fitted; Stop during
  reading skips that frame's fit (see above). The frames done are kept. A project cannot be opened while a series
  runs (Stop first). A run started before the stages were found uses no stages and says so.

**3. Results**

- How many frames were fitted, failed or did not converge, with the halves and points per frame. A frame whose beam
  tail stopped at an edge of its range, or with a value without a finite error, is **flagged**: marked in the list,
  counted at the end of the run and listed under `flagged` in the record. Hovering over its row names the values as
  the Model step does (*Flagged: Tail A (at an edge of its range)*); when only terms of the background are flagged,
  it adds that the particle values are fitted but their ± can come out too small: compare them with the
  neighbouring frames.
- A table with a row per frame: χ²ᵣ, each free value ± 1σ, **Started from**, the **Flags**, the **Points** fitted
  and the **Halves**. Click a row to see that frame's curve and model; a failed frame shows its reason. **Started
  from** says where the frame's kept fit started: *continued from frame n* (the frame before; in the *backward
  pass*, the frame after), *restarted from Predict (why the chain broke)* — with the rule that chose Predict's
  solution on hover —, *… (the chain broke: why)* when the continued fit was still the better one, or *from the
  model in Single analysis*. **Flags** says what to know before trusting the row: failed, not converged, a poor fit
  (by the rule of a single fit's Results: χ²ᵣ above 10, or residuals on one side along stretches of the curve, unless
  the deviations are within about 1 % of the intensity), values at a bound of their range, the beam tail at an edge,
  a value the curve does not determine.
- For a Predict run or restart, **Chosen by** gives the rule and the reference frame. **Rank**, **p chosen** and
  **p max** refer to the single-frame evidence (rank 1 is the most probable). **p smoothed** is the probability of
  the path's state given the series. Discarded restarts are labelled. The line below the table gives the run's
  rules. Projects saved before these probabilities were recorded leave those cells empty.
- The trend shows posterior medians and central 68 % intervals for parameters with a Predict posterior.
  Select **Least squares** to add the selected solution's least-squares value as a small open symbol.
  The interval leaves out the uncertainty of which solution was kept. Parameters fitted only by least squares show
  their fitted values and standard errors. The table's value and error are least squares (the error scaled by √χ²ᵣ);
  where the posterior's interval and the least-squares value ± error do not overlap, the curve pins the value down
  poorly: report the interval.
  The plot is titled with the name of the series. When the curves record when their frames were measured (curves
  for Fitting that Analyze wrote from frames with a time stamp or from a file that states its frame period, or text
  curves whose header has a line such as
  `# time 80 s`, `# t = 1.5 min` or `# elapsed time: 12 s` — with its unit; exposure and counting times are not
  read), the box beside the value plots it against **Time** since the first fitted frame, in s; a run of 10 min or
  more is drawn in minutes. A red ring marks each frame whose value is not a plain result (a poor fit, not converged,
  or this value not determined; a flag on another value, such as a beam tail at an edge of its range, rings no
  point). A saved trend is titled with the model, the value and the series, as *Sphere: R (nm) · sampleA*; a
  series sent by **Send Series to Fitting** is named by its series, not by the folders it was saved in.
- Select **Radius and spacing (nm)** to plot R and D for the same particle on one axis, R in blue and D in
  orange, in every stage. The legend names the estimates and the error bars. **Save Trend…** writes the displayed trend. **Save Table…** writes all fitted
  parameters and their errors, and for every parameter with a Predict posterior its median and 68 % interval, the
  values the trend draws (`<name>_posterior_median`, `<name>_low68`, `<name>_high68`). When detector times are available on a common clock, the CSV includes
  `elapsed_time_s` relative to the earliest timed fitted frame. The JSON keeps the recorded detector times.
- **Review frame n** selects the first result marked for review in the Results table; the note above its measured
  curve gives the reason. A flagged frame can still have a converged fit.
- **Open Frame in Single Analysis** takes a frame and its fitted model back to Single analysis to look closer. That
  model is then the one the next **Start** begins from: the Start step reads *… · as fitted on <file>* while it is
  (Undo in Single analysis brings the previous model back).
- **Save ▸ Table of Every Frame…** writes a CSV (frame, file, χ²ᵣ, log RMSE, converged, points, halves used, every
  value and its error) with a JSON record next to it. The record holds the start model, the halves and where they
  came from, range, left-out points, method, every frame's state, reason and the unit its q was read in (`q_unit`,
  `q_unit_from`; `q_unit_of_files` is the setting for files without one), the poor fits (the rule above) and the
  curves or frames listed. The table includes `flags`, `start_from` (previous, next, single or predict),
  `start_frame`, `chain_break`, `predict_choice`, `fit_pass`, `chain_reference_frame` and `chain_reference_chi2`.
  The record also gives the start method and whether a backward pass was requested.
  For frames with predictions, the CSV includes the selected rank, single-frame probabilities, reference and
  smoothed probability. The JSON stores the selection policy, all HMM state probabilities in rank order and the
  outcome of each chained restart. **Save ▸ Series report…** writes these frame decisions and the chain-break
  thresholds as a Markdown table with the source file names, after a Methods and a Results paragraph for a paper.
  **Copy Methods Text** copies those two paragraphs: how many curves were fitted and on how many points, the model,
  where each fit started (the frame before, the start values, or Predict parameters) and a backward pass, the
  objective and what the errors are; then how many fits converged, the range of χ²ᵣ, and the frames whose fit misses
  the curve, that have a value not determined, did not converge, failed, were left when the run was stopped or were
  measured at another αi (by number, never by file). When a frame's fit misses its curve, a line after the paragraphs says what to
  check before quoting. **Fits as NXcanSAS…** writes, for every fitted frame,
  the fitted points and the model at their q (one `.h5`, two entries per frame, each with the frame's record and
  its role, data or model; Q in 1/nm). **Results Database…** writes every frame's fit — state, χ²ᵣ, values and
  errors, flags, where it started — into `gimap_series.sqlite`; a database in the folder of the curves or up to two
  folders above it (Analyze's, next to its curves) is offered first. **Trend Plot…** and **Selected Frame's Plot…**
  save the figures.
- Before results that are not saved are dropped — a second Start, other curves, a project opened — GIMaP asks:
  **Save**, **Discard** or **Cancel**. Results kept in a saved project, or in a saved table, count as saved.
- A series of GIWAXS I(q) curves gets the note of section 6.1 again after the run, with how many fits are poor.
- **Run Log** (folded) at the bottom.

A curve that cannot be read or fitted is marked ✗ in the list, and the series goes on. The folder or imported
selection, its units and choices are kept for the next session and in a project. Mapped sources keep their column
indices and names in the result records; JSON indices start at 0, and the preview numbers columns from 1.

### 6.6 Several curves fitted together

![Fit Several Curves Together](manual_images/en/26_fitting_joint.png)

*Two synthetic horizontal cuts share a sphere radius and spacing. The overall reduced χ² is 1.49.
The shorter cut has a reduced χ² of 16.88. Its alternating residuals are visible even though the fit converged.*

**Fitting ▸ Fit Several Curves Together…** fits a list of curves with one χ², typically the horizontal and the
vertical cut of one GISAXS frame. The vertical cut constrains the height of upright cylinders and the vertical
extent of the particles. The fit starts from the model in Single analysis.
The menu command returns to the same list of curves. (Importing several files for a batch fits them separately.)

Drop curve files into the joint window or choose **Add Files…**; select a row to see its angles and wavelength. An
Analyze horizontal cut supplies its recorded incidence angle and wavelength, and **Send Both Cuts to Fitting** also
records its exit angle. For a horizontal cut without a recorded exit angle, the joint fit uses the geometry of the
model in Single analysis, and the results and the saved record say so. Changing the list, the geometry, the
particle shape or the substrate clears the fit; fit again.

For one particle population, **Particle shape** also changes the model in Single analysis. To fit an independent
height and radius for upright cylinders, choose **Upright cylinder**. Check the measured cuts with **Show**, select
the sample's **Substrate**, then choose **Fit Together**. The plot shows the points used for the selected curve and
its fitted model. The line above the plot gives the last fit's radius and, for a model with height, its height in
nm, each with its 1σ fit error when available. Read the vertical reduced χ² and the range check before quoting a
height. When a vertical cut needs attention, the warning appears beside the dimensions. If the vertical
fit is poor or the height changes with the fitted range, try **Search the ranges, then refine** and
compare the vertical curves and residuals before quoting a height.

- **Curves**: **Add Files…** (curve files), **Add Curve of the Page** (the curve in Single analysis, with the angles
  of its Model) and **Remove**. **Analyze ▸ Send Both Cuts to Fitting** writes the frame's horizontal cut
  (`<stem>_fit_input.dat`) and its vertical cut (`<stem>_fit_input_qz.dat`, next to the data in `gimap_analysis/`, or
  where you choose when that folder cannot be written) and lists both here with their geometry. Under the list, the
  selected curve's **Kind** — *Horizontal cut* (αi, αf, λ), *Vertical cut* (αi, λ, **q∥** of its columns and, when
  Analyze refracted its q_z, **αc of q_z**) or *Other curve (q_z = 0)* — and its values.
- **Substrate** (all curves): a vertical cut is computed in the four-term DWBA and needs it (Si, SiO₂, Glass (plate),
  Au, Kapton (polyimide) or **Typed δ, β**); a horizontal cut with both angles is then in the four-term DWBA as well.
- **Lowest exit angle of the vertical cut** defaults to 2 αc, where αc is the critical angle of the selected
  substrate at that cut’s wavelength. Set it to 0 to keep all valid exit angles. The plot, the point count in the
  summary and the fit use the same range.
- **Parameters**: every free value of Model, **Shared** (fitted once; by default every particle value) or not (one
  value per curve). The scales — every population's Int, the background, Tail A — always belong to each curve, so
  every curve has its own scale and background. When a vertical cut is listed, upright cylinders get their height h
  and σh/h, shared. If the model has no starting height, Refine scans heights
  from 2 to 100 nm (*Choosing starting heights for the vertical cut …*), refines from the three best and keeps the
  fit with the lowest χ²ᵣ: the fringes of the vertical cut make a start a few nanometres off end in a wrong height.
- **Fit Together** with *Refine* (from the values in Model) or *Search the ranges, then refine*; a progress bar and
  **Stop** (the best values so far are kept). The summary gives χ²ᵣ over all points and each curve's Σr²/N; **Show**
  and the selected table row follow each other. When names repeat, **Show** includes row numbers. **Use in Model** puts the values of the first horizontal cut (shared values
  included; a height fixed at the joint value) into Model; **Save Record…** writes every curve with its model, errors,
  the shared values, χ² and the covariance (JSON).
- **Check each horizontal cut.** A densely sampled curve can hide a poor fit to a shorter one: compare the data and
  model of every row. With supplied σ, a horizontal cut whose reduced χ² over its effective degrees of freedom (shown
  in the summary) is above 10 is flagged beside the sizes and in both saved outputs, and the first flagged cut is
  selected after the fit. *Not assessed* means the check could not be made: no supplied σ, or less than one
  effective degree of freedom. The estimates above the plot include the spacing D when the model has it.
- **Save Report…** writes the fit summary and parameter values as Markdown. The record and the report give the
  exit-angle limit in substrate critical angles and in degrees. With supplied or Poisson uncertainties,
  **Needs attention** flags a vertical reduced χ² above 3. The model leaves out the particle layer’s effective refractive
  index, so the fitted height is likely too low for a dense or high-Z layer. The warning points to *Physics and
  Methods* §9.18 for the height biases measured in the BornAgain benchmark. After *Refine* with a fitted height it
  adds the next step: fit again with *Search the ranges, then refine*, since a refinement can end at a neighbouring
  fringe of the height; a height that stays is the model's answer.
  For a fitted cylinder height, the report also gives the height from a second fit over the full vertical range
  (from 2 αc if you selected the full range). A warning appears if the two heights differ by more than twice their
  combined standard error or by more than 2 % of the selected height. The report says when the two ranges contain
  the same usable points or the comparison fit fails. Both heights assume a dilute layer and uncorrelated heights
  and radii; if height and radius are correlated, both ranges can give similar, biased heights.

**Fit Several Curves Together** warns when the exported vertical band crosses qy = 0 or its centre has |qy| below 0.02 nm⁻¹. The particle model leaves out the specular reflection: if the band includes it, move the cut beside the ridge and send both curves again. The vertical-cut model and its check against BornAgain are in
[Physics and Methods, section 9.18](Physics_Manual.md#918-several-curves-fitted-together-the-vertical-cut).

### 6.7 Which incidence angle next

**Fitting ▸ Rank Incidence Angles…** answers, for the fit in Single analysis, which incidence angle to measure next
(the method: [Physics and Methods 9.20](Physics_Manual.md#920-which-incidence-angle-tells-most-fisher-information-of-a-fitted-cut)).
The fit needs a known substrate (the four-term DWBA of section 9.17 says how the intensity changes with αi) and the
αi of the curve.

1. Fit the horizontal cut (at the Yoneda row) in Single analysis.
2. Open **Fitting ▸ Rank Incidence Angles…**. Enter the **Candidate angles** (°), the **Exposure per angle**, what
   was **Measured so far** as angle:exposure pairs (empty: the curve's own angle and exposure), the **Exposure of
   the curve** its counts are per, the **Model-error floor** (5 % by default) and the **Footprint** (beam height and
   sample length along the beam).
3. For particles partly buried in a film (spray on a cellulose film), open **Particles buried in a film**: tick it
   and give the film's δ and β at the wavelength, the buried share and the depth ζ.
4. **Rank Angles**: the table gives each angle's rank, the information it adds to what was measured (**Gain**, in
   nats), its expected counts and, per parameter, the relative error a joint fit of all measurements could reach at
   best (σ/θ). The row of the largest gain is picked.
5. Pick the row of the angle you choose, write a note if you like, and press **Record Choice**: one line goes into
   `angle_decisions.jsonl` next to the curve — the time, the curve, the fit's parameters, every candidate with its
   scores, the angle chosen and the note. The lines of a run are its trail of decisions.

The points' pixels come from their errors (a Poisson count averaged over n pixels has σ² = I/n), so fit a curve whose
σ are counting errors. The score is only as good as the model: a model that misses the sample gives confident but
wrong advice. It weighs only the horizontal cut; positions, beam damage and motor time are not weighed.

## 7. Compare and stages

Stages and Compare answer three questions about a series of scattering frames, without labels and without AI:

- which frames do not belong (odd frames);
- where the series changes course (stages), and how fast;
- which runs or samples are alike.

Both use Analyze's curves, with the same geometry, masks and cuts. Stages here are segments of a series found from its curves alone; the growth stages of a sputter
series (islands, coalescence, film) are a different thing, described in chapter 8.

### 7.1 Stages and odd frames

**How they are found**

1. The curves are compared as log I, on the q points (almost) every frame has. By default each frame's mean level
   is removed, so only the shape counts.
   A frame with no finite positive intensity at any compared point is marked odd, even in a run of empty frames.
   Neighbour checks stop at such gaps. The frame keeps its place in the table with no component scores. Check the selected range and the original curve.
   Compare uses the last available non-odd frames for the end state. If none remain, it stops.
   So is a frame, or a run of frames, with nearly no intensity — below 5 % of the series' median and five times darker
   than the frames on either side — whose reason says *probably no beam (shutter closed or beam lost)*. A thicker
   attenuator put in during the run dims frames the same way while the map is not normalised. In Series,
   frames of different exposure times are compared per second when the map is not divided by them; In-situ series
   takes the curves as they are, so divide curves of different exposures by their exposure first. Compare names this
   reason only for a frame whose shape differs as well: a dimmer copy of the same curve may be a shorter exposure or
   an attenuator.
   A single frame with the shape of its neighbours but more than 1.5 times as dim or bright as both of them is odd too;
   its reason gives its share of their intensity (*20 % of the intensity of the frames beside it, with their shape*)
   and asks you to check that frame's exposure time and the beam monitor. A series that brightens or dims by small
   steps, or changes once and stays so, has no such frame.
2. Odd frames first: a frame that differs from both the 3 frames before and the 3 after it by far more than the
   change from frame to frame. The difference can span the whole curve, or only a few points (about 1 %) where the
   frame differs from both sides in the same direction, such as a few hot detector columns in one frame. A real
   change of the sample is not odd: after a sudden change a frame matches the frames that follow, and in a steady
   change it lies between the frames before and after. Two or three such frames in a row (two at the start or end
   of the series) are each found. Left in, an odd frame would become a component of its own and a false stage, and
   would enter the end state in Compare.
   For single-precision maps, rounding alone can cause small differences when the same curve is scaled.
   The odd-frame tests ignore differences within the rounding tolerance (Physics and Methods §11.5).
   Compare also accounts for the eight significant digits of Analyze batch tables identified by their header.
   If a third-party file was rounded, check small reported differences against the original data.
3. The main components of the other frames.
4. Stages: the components are cut into straight pieces in frame order (at least 5 frames per stage, at most 8
   stages). A stage is added only while it explains at least 5 % of the remaining change and more than noise
   would. A series of more than 1,500 frames (odd frames left out) is first averaged in blocks of consecutive
   frames, so a stage boundary is then known to within one block.
   A boundary is kept only where the intensity itself changes course. An intensity that grows or falls at one
   steady rate bends in log I; at such a bend the most-changing intensities still follow one straight line, so it
   makes no stage, and the series reads *One stage: a steady change, without a jump, a delayed start or a change of
   pace by 1.5 times or more*. A ring that grows at a steady rate while a broad halo fades is one stage too: relative
   to the frames' overall level its intensity bends, in absolute intensity it does not. A jump, a delayed start, a change of pace by 1.5 times or more and a second process
   that starts while the first runs on keep their boundary. Peaks that drift steadily by up to half their width stay
   one stage; a drift by about one width or more may be cut into stages, because the intensity at a fixed q bends as
   a peak passes: follow its position with a trace (**Window…**). A broad correlation peak can be cut into stages
   while it moves by less than its width, when the whole curve changes shape with it (growing islands: their
   distance and size grow together). When the strongest peak drifts steadily, by a width or more or one way through
   the frames by a sixth of its q or more, the stages say *a peak drifts steadily through them*, and the text below
   gives its path.
5. Progress: the frame by which half and 90 % of the change along the main component had happened. The 90 % frame
   is given only once the change has levelled off; before, the text says the change still goes on at the last
   frame (*not yet* in Compare's *90 % done*). Compare also gives no 90 % frame while a series' strongest peak still
   moves, because the shape along the main component can level off before the peak stops.

The criteria and the stopping rule are in [Physics and Methods, chapter 11](Physics_Manual.md#11-series).

**How to read them**

- A stage describes the series; it is not by itself a phase. A smooth change is also cut where its pace bends.
  What grows or falls between stages (relative to the rest of the curve) tells whether the structure changed.
  For the time course of one peak, fit it in every frame (**Batch Export ▸ Fit ▸ Peaks in a window**, section 5.7)
  and read its area and position against time.
- Each odd frame comes with its reason. A difference near one q in a few points is most likely the detector:
  mask it in Analyze's **Mask & corrections** step and build the map again. A real event of the sample that lasts
  only one to three frames (a crystallite that flashes in one frame) is also marked odd; its reason gives the q and
  the size of the change. A change that persists is not odd.
- At the start or end of a series there are frames on one side only, so a change in the first or last one or two
  frames cannot be told from an artefact: it is marked odd with its reason. In a watched series, a newest frame
  that shows something new is judged again as more frames arrive.

**Where they appear**

- **Analyze ▸ Series** (section 5.6): a colour strip beside the map, dashed lines where a stage begins, red arrows
  at odd frames (**Marks ▸ Stages** hides them). **Stages** is *Auto (n)* or a number you choose. The folded
  *What changes, and the odd frames* lists the frames of each stage (with its seconds, or its range of the logged
  quantity, when the frame axis shows them) and its typical frame, what grows or falls most between
  stages (on a q axis with phases listed under **Phases**, with the reflection there: *q 0.9 (PbI2 001, +76 %)*),
  the half / 90 % frames and the reason of each odd frame. **Leave the odd frames out of Batch Export**
  does what it says. The plot under the map can show *Change along the series*. **Export ▸ Stages as Table…**
  writes every frame's stage, odd or not and why, with a JSON record of the method. The reasons are given on the
  map's own axis (χ, qy or q). **Options ▸ Stages compare** chooses the whole x axis or the range the map shows.
- **Fitting ▸ Batch / In-situ series** (section 6.5): the listed curves are compared as they will be fitted (with the
  halves, range and left-out points of Single analysis). The list is coloured by stage, **Leave out the odd
  frames** is on by default, and **Each frame starts from** offers **The previous result; the Single model at
  each new stage**.

### 7.2 The Compare page

For a Sputter result folder, choose **Compare Sputter Results…** on the empty page or in
**Add**. This opens **Compare Scans** (section 8.1). Drop your result folders into that dialog. You can also drop complete
Sputter result folders together directly on Compare.

![The Compare page](manual_images/en/14_compare.png)

*Three steps on the left, here with the Results step open; on the right how far each series has changed, their paths
and their end states. Two synthetic runs of 40 frames, 3 stages each: A has one odd frame (frame 34, × on the change
plot), left out of its end state, so A's end-state curve has no spike from its hot columns near qy 0.05 Å⁻¹. A and B:
end states 8 % apart (4 % at the start).*

Typical use: open one sample in Analyze, build its map in the Series tab, press **Send to Compare**; repeat for
every sample. Two or more series are compared with each other; one alone is described. Samples measured once each
(one curve per sample) are compared the same way: **Add ▸ Samples (One Curve per File)…** (see *Samples* below).

**1. Series**

- **Add** adds **Samples (One Curve per File)…** (each file a sample, named after the file, with its folder when two
  files have the same name), **Series from Analyze** (the map of Analyze ▸ Series), a **Series from a Folder…**,
  **Series from Curve Files…** (together one series) or a **Series from a Results Database…** (`gimap_series.sqlite`,
  written by Analyze's Series tab or a watched folder: one curve of one series, without its frames; a question asks
  which when it holds several). Files with one curve each need q and I columns (`.dat`, `.txt`, `.csv`, `.xy`, `.chi`; at least two
  per series, in counting order of their names: `frame_2` before `frame_10`). q in nm⁻¹ is converted to Å⁻¹
  when the header says so. For individual curve files the first column can be named in a header row,
  a `# columns:` line or a comment such as `# q (nm^-1) I`. In a curve file q comes first; with names such as
  `q sigma I` Compare reads the named intensity, otherwise the second column. A line of text that mentions q and I
  is not taken for column names. The summary names the samples whose q was converted.
  A unit is taken only from a file's header or metadata, never guessed from the q values. When a sample's files
  state none, Compare asks once for their unit (Å⁻¹ or nm⁻¹). Until you choose one (**Later**, or afterwards with
  **Set q Units**) they are compared as Å⁻¹ and a note on the page says so. The project keeps the choice, and the tables and records say whether each
  unit was stated or chosen. Conflicting declarations of q stop the import (section 6.1).
- A folder written by Analyze (a Batch Export folder, its `curves/`, or `gimap_analysis/`) holds several kinds of
  curves. One kind is one series: when there are several, a question asks which one (the curves for Fitting are
  named *the curve for Fitting*, files that are not Analyze's *other files*), and the series is named
  *`<sample or batch>` · `<curve>`*. A Batch Export table of all frames (`<name>_<curve>_frames.csv`) can be added as
  a series too.
- A folder or curve files can also be dropped on the page; a single curve file is a sample, and so is each of several
  files of one name from folders of their own (such as `RT/radial.dat` and `80C/radial.dat`; a message names
  **Add ▸ Series from Curve Files…** for reading them as one series). The same map or folder is not added twice.
- Folder discovery and curve reading run in a background queue; folders are added in the order requested.
  The job panel shows progress and **Cancel**. Cancel removes unfinished series and queued imports; series
  already read in full stay. A directory scan or single-table read in progress finishes before its result is
  discarded; reading separate curves stops between files.
  Opening a project uses the same queue for its curves and sidecar arrays, and read errors are shown here.
- Double-click a name to rename the series. **Remove Selected** (or `Delete`) and **Remove All** (the note that
  follows offers Undo).
- Long names are shortened on the plots and in the results to the part that differs between series; tables,
  CSV and JSON keep the full names.

![Compare import progress](manual_images/en/14a_compare_import.png)

*Importing 60 synthetic curves: the window stays responsive and Cancel stops unfinished imports.*

**2. Compare**

- The **q range** compared (Å⁻¹; named after the axis of the series, for example **qy range**): the range every
  series covers. Narrow it to leave out a noisy edge or a detector artefact. **Whole Range** goes back.
  The input boxes keep the requested range; the step list shows the first and last points used.
  Compare does not interpolate across a missing intensity or a large jump in q, so mark missing intensities with
  `nan` and keep their q values (leaving out the rows can hide short gaps). A position where any series has no
  usable intensity is left out of the comparison, and Results gives the number of positions left out
  ([Physics and Methods, section 11.10](Physics_Manual.md#1110-compare)). A sample with no usable data in the range
  stops the comparison.
- **Compare the shape only** (on by default): each frame's mean level is removed, so a brighter beam, a thicker
  film or a longer exposure does not count as a new structure. Off: the overall intensity counts too.
- **Start and end** sets the most frames to average at each end (default 10; odd frames are left out first). Each
  state averages a fifth of a series' usable frames, at least one and at most this number (with 12 usable frames,
  2 and 2), so a short series is compared at its start and its end, not by its two halves. **Frames used · Start →
  End** lists the frames of each series, numbered from 1. At least two usable frames per series are needed to
  separate the two states.
- Every change starts a new comparison in the background after a moment. When a comparison fails (for example no
  common points in the range), Results says why and what to change.
- Changing the series, q range, shape-only choice or end-frame count hides the old results at once and disables
  the table and plot exports until the current settings have been compared. Going back to the settings of an
  existing result restores it at once if the series have not changed. An import that adds no series keeps the
  existing comparison; new data are compared after the queue finishes.
- The series must share their x axis (qy, q or χ). Series on different axes — say a GISAXS qy map and a GIWAXS
  q map — are not compared, and Results names the axes (*The series have different x axes: …*).

**3. Results**

- Groups (three or more series): the series are joined step by step by how alike their end states are, and the
  groups are cut at the largest jump in that joining distance. There are no groups when that jump is less than
  twice the step before it, or when no two series differ by more than 2 %
  ([Physics and Methods, section 11.10](Physics_Manual.md#1110-compare)). **No clear groups** can therefore occur
  even for large differences: read the table of pairwise differences and the frames used for each end state.
- The series that differs most at the end and at the start.
- How much each series changed itself: *How much each series changed from its start to its end state (curves about
  x % apart): A 45 %, B 12 %* — the same measure as *x % apart* between a series' own start and end states (CSV
  column `change_start_to_end_percent`).
- Whether each series changed suddenly: *A changed suddenly between frames 25 and 26: 85 % of its overall change*, or
  *B: no sudden step*. A step between two kept frames counts as sudden only when it is more than five times what noise
  alone makes, at least four times the series' usual step and at least 30 % of its overall change
  ([Physics and Methods, section 11.8](Physics_Manual.md#118-how-fast-the-half-and-90--frames)); a steady drift, fast or
  slow, has no sudden step.
- Per series: frames, odd frames, stages, the frame by which half and 90 % of its change had happened (*not yet*
  while the change, or its strongest peak, still goes on at the last frame; the cell's tooltip says which). Stages
  are straight pieces of the change, not necessarily separate phases: a steady drift can be cut into several, so
  more stages do not mean more change. The group column and the CSV's `group` are filled only for three or more
  series.
- A table of how different the series are, **At the end** or **At the start**, in percent of intensity. The
  difference is unsigned, weighs every compared position equally, does not use σ and is not a significance test.
  *x % apart* is 100 × (10^RMS − 1), RMS being the root mean square of the difference of two states in log₁₀ I: 10 %
  apart means the curves differ by about 10 % in intensity on average over q (the summary's tooltip says this).
  Below 1 % the table and summary show up to three decimals; **<0.001 %** includes zero. The CSV and JSON round to
  three decimals.
- **Odd frames and stages of every series** (folded): each series' stages and its odd frames with their reasons;
  where each stage changed most from the one before (the q that grew and fell most, in %) is its tooltip and is in
  the JSON record. Under the stages of a series whose strongest peak drifts steadily, a line gives the peak's path
  (*strongest peak: moves steadily from about … to …*): its stage boundaries may come from that move rather than a
  change of course (JSON `strongest_peak_drift`).

**Samples (one curve each)**

![Three samples compared](manual_images/en/14b_compare_samples.png)

*Three synthetic samples, one curve each (spheres of radius 8.0, 8.4 and 11.5 nm, 8 % spread), with **Offset
Curves** on. 200C and 250C are 25 % apart, mostly where their minima lie; 300C differs most and forms a group of its
own.*

- A sample is compared as a series of one frame: its curve is its state. It has no odd frames, stages, start or end,
  so its row of the results says — there, and *how much each series changed* leaves it out. Samples and series can be
  compared together: a sample is then a dashed level on the change plot (where it lies along the main change) and a ◆
  on the paths plot, which shows whether and when a run reaches it — for example a film measured after growth beside
  the in-situ series of its growth.
- When every row is a sample, the page shows what samples have: the **Curves** over the whole side, how far every two
  are apart and, from three on, the groups. **Start and end**, the change and paths plots and the stages are hidden.
  One sample alone waits for another sample or a series.
- The summary gives the q range compared (where every curve has data). It also says when less than half of a curve's
  points lie in that range (the percentage then describes only that part), when Analyze's curves say that a
  background was subtracted from some samples only, when they give different intensity units (with **Compare the
  shape only** off, their levels cannot be compared), and when GISAXS curves were measured at different incidence
  angles (the depth probed and the reflected beams change with αi).
- A noisy tail or the edge of the beam stop raises *x % apart*: narrow the q range to the part that matters.
- **Offset Curves** (above the curves) draws each curve 10 times above the one before (on a linear axis: one step);
  the legend gives the factor or the shift. Copied and saved data keep the measured values.

**The plots on the right**

- **How far each series has changed** — along the main change chosen above the plot (**Main change 1** is the
  direction in which the frames of all series differ most, the first principal component; its share of the variation
  is in brackets), against **Frame**, **Share of the series (0–1)** for runs recorded at different rates, or
  **Time (s)** since each series' first frame; × marks an odd frame. The time comes from the frames' time stamps (a map
  from Analyze ▸ Series, a results database); for a series without them GIMaP asks once for its seconds per frame,
  and the tables and the record say *entered*.
- **Paths through the two main changes** — ○ the first kept frame, ■ the last, ◆ a sample. With only one main change there is
  a note instead of empty axes.
- **End states** — the mean intensity curve of each series over its end frames, on the original intensity scale
  even when the table compares only the shape, and over the compared q range (**Whole Range** shows the whole
  shared grid). The title gives the number of frames used; the y axis gives the intensity unit when every curve file
  states the same one (curves Analyze wrote state it). The legend stands in the corner with the fewest points and
  stays where you drag it. Hovering shows the pointer coordinates.

![End states over the selected q range](manual_images/en/compare_range.png)

*The last usable frame of each series over 0.145–0.165 Å⁻¹. B is brighter than A, with the same
shape. The maximum of C is farther to the right. These maxima are sampled points. Fit the peaks to estimate their
positions.*

**Export results or save the project**

- To reopen the comparison later, choose **File ▸ Save Project As…**.
- **Export Results** appears once there is a comparison and is disabled during recalculation.
  **Export Results ▸ Table of Every Series…** or **Table of Every Frame…** writes a CSV with a JSON record: the method and
  settings, and per series its source, odd frames with their reasons, stages, half / 90 % of the change, the
  largest step (`largest_step`: its two frames, its share of the overall change, whether it was sudden, how many
  times the noise step and the median step it is, and how many main components it was measured on),
  the differences at the end and at the start and `stage_details` — for every boundary between stages the x where the
  curve grew and fell most (`grows_most`, `falls_most`: `x` on the record's `x_label`, `percent` relative to the rest
  of the curve) and the same as a sentence. The tables also give the frames used for each start and end state; the
  frame table gives each frame's time (`time_s`) and the record where it came from (`time_from`). Their `#` lines
  state the compared range (*Compared range: qy (Å⁻¹) from -0.1999 to -0.03054 (asked: -0.2 to -0.03).*), on which
  the differences depend; for samples of one curve each they leave out the lines about start and end states.
  The dialog offers the last export folder and suggests a new name when a file of that name exists.
- **Change Plot…**, **Paths Plot…**, **End States Plot…** (**Curves Plot…** for samples) save the figures (PNG,
  TIFF, SVG or PDF, one column wide, section 3.4), always in the light colours; the end plot shows the compared range.
- **Save All…** writes everything into a new folder `compare/` (`compare_2/` … when one exists) inside the folder you
  choose: both tables with their records, the change plot along main changes 1 and 2, the paths and end-state plots
  (PNG) and `README.txt`, which says what each file is, the compared range and the method. For samples only: the
  table of every sample with its record, the curves plot (`compare_curves.png`) and `README.txt`.
- The tables on the page can be copied (`Ctrl+C`, or right-click), with their column names.
- A project keeps the settings and the series: curve files by path, embedded arrays in
  `<project>.<generation>.compare.npz` (section 3.8). Finish or cancel pending imports before saving the project.
  When the project is reopened and a curve file has changed since it was saved, the series is loaded as it is now
  and Compare says once which file changed. A missing or unreadable file keeps its frame number and is left out of
  the comparison; a note on the page names it until the file is back. The rest load as usual and are not
  renumbered.

### 7.3 Before you conclude

- **A detector artefact that comes and goes makes odd frames.** A narrow spike at one q that appears in only some
  frames marks those frames odd, with the reason *probably the detector, not the sample*. Mask it in Analyze and rebuild the
  map; do not read it as a change of the sample.
- **Keep the compared range clear of artefacts and shadowed regions.** Over the full q range a series can look
  like an outlier because of a spike or a shadow. After narrowing the **q range** to the clean part, the
  difference at the end may be much smaller.
- **Look at both tables.** Check the differences **At the start** as well as **At the end**: series can already
  differ where they began.

## 8. Sputter

**Project files.** File ▸ Save Project saves this workspace's form (the input bar, the geometry and the options) and the references to the result folders shown. Opening a project restores them; an older project without Sputter clears this workspace. Keep result folders beside their inputs when moving a project; missing folders are reported.

The **Sputter** workspace (sidebar, `Ctrl+5`) follows an in-situ sputter deposition: the PILATUS CBF frames of
one scan, taken while a metal is sputtered onto a substrate. Under its input bar it has two views, chosen with
**Main Screen | Details** at the right of the bar:

- the **main screen** (shown first, section 8.1) shows the result of **Analyze**: for each time window the measured
  image beside the image of a model, and the grains that model stands for — radius R, height H, distance D, gap,
  size distribution width, coverage and, when there is one, the thickness of the continuous metal layer under the
  grains — with their evolution over the scan. Analyze runs a separate analysis package;
- **Details** (section 8.2) holds the geometry, the options of Analyze and of samples measured after their
  deposition, the room the frames Analyze imports take (**Storage**), and five tabs about the result the main screen
  shows: **Windows**, **Growth Process**, **Report**, **Logs** and **Steps**.

What the main screen shows is in [Physics and Methods, section 12.1](Physics_Manual.md#121-analyze-what-the-main-screen-shows).

### 8.1 The main screen: Analyze

**What you need.** Nothing more: the analysis package comes with GIMaP in
`utils/sputter_client` in the source checkout or `src/gimap/_resources/utils/sputter_client`
in an installed wheel. It contains `code` and `models` and runs in GIMaP's own Python with
NumPy, SciPy and Matplotlib. It needs no PyTorch. To use another package, choose its folder with **Choose Folder…** (**Details ▸ Analyze options ▸
Analysis package**) or set the environment variable `GIMAP_SPUTTER_CLIENT` to it; both take precedence over the
one that comes with GIMaP. A folder named so that is not an analysis package (moved since, or the wrong folder) is
passed over: the package that comes with GIMaP runs, and the **Analysis package** line, marked, says why in its
tooltip. Without any package the main screen says so; **Open Result…** shows a folder analysed before all the
same.

**The input bar**, from the left (with **In Situ** chosen at its left end; **After Deposition** is for samples
measured after their deposition, see *Samples measured after their deposition* below):

1. **Choose…**: the folder of one scan (its CBF frames, or a scan folder with them in one subfolder such as
   `p2m/`). A line under the bar then sums up the frames, the detector, the exposure and the time.
2. **Metal** (Ag, Au, Cu) and **Substrate** (Si, TiO₂, PS, PET, PSBMA, PNO, PEO, Polymer). **Polymer** is a
   polymer film of another or unknown kind, a block copolymer for instance: the model describes every polymer as one
   film layer, and which polymer it is changes the metal's sizes by a few percent; Ag and Cu run on every polymer. The
   package has a network for some pairs only: for another pair Analyze stops at once, and **Details** of the job
   status shows the package's sentence that names the pairs it has.
3. **Rate**: the deposition rate, which is needed, in the unit chosen beside it: **Å/s** (the default — what a
   quartz balance shows) or **nm/s** (1 nm/s = 10 Å/s). Tick **QCM reading** when the number is the reading of the
   quartz balance: the package takes 0.6 of it as the rate at the sample. Unticked, it is the rate at the sample
   itself. The unit is remembered with the rate for each scan folder. Once the header of the scan is read, the line
   under the bar adds the nominal thickness the rate reaches at the last frame (rate at the sample × the time from the
   start of the deposition to the last frame, or to its end when a duration is given). A rate at the sample above
   1 nm/s or below 0.005 nm/s is unusual for sputtering: before Analyze runs it asks whether the unit is right
   (**Analyze Anyway** or **Cancel**).
4. The line below says the geometry that will be used — energy or wavelength, distance, incidence angle, beam
   centre, sample roll — or which of them are still to enter. **Edit** opens Details at these fields (section 8.2
   says where their values come from). An empty beam centre is estimated from the frames; the sample
   roll is 0 unless you enter one, and without a **Mask** the package uses the pixel mask its network for this metal
   and substrate was trained with - the P03 mask of 2021 for Cu on PEO, of 2025 for the others (both are under
   **More options**, section 8.2). On top of that mask, or of the one you give, the package masks what the frames
   themselves show to be unusable: dead and hot pixels, the beamstop and its holder (the automatic mask; a mask of
   another detector size is not used, the automatic mask then stands alone). Hover over the name of the result to
   see the mask it was read with.
5. **Analyze**. The job status at the right says in one line what the analysis is doing now, and its bar shows the
   share that is done. **Cancel** ends it at once; frames that were read completely are kept for the next run.
   **Details** shows the package's messages. While the analysis runs, the main screen shows what it is doing and what
   it has found so far (the live view):

   - At the top, the same line across the view, with counts and, where the pace is known, the time still to go — for
     example *Reading frames: 400 of 1,200 · about 4 min left*, *Network cu_v4: drawing the candidates with the
     forward model, window 7 of 24*, *Comparing the networks: cu_p5 21.5, cu_v4 12.5 → cu_v4*, *Joint fit: iteration 2
     of 6 · median fit deviation 11.3 · 5:40 so far, about 11 min left* (seconds per iteration so far times the
     iterations left: the time if the fit takes all of them), *Drawing the main screen: window 5 of 20*. Between the
     events of the package it names the step (*Step 3 of 4: Writing the report…*). A line without a count of its own —
     a network starting, the network proposing candidates for every window, the joint fit preparing, a step — adds how
     long the run has been at it once that is 10 s: *Starting network cu_p5 (the first of 2 to compare) · 0:45 so
     far*. With a newer analysis package the
     joint fit also says how far it is inside an iteration, several times a minute: *Joint fit: iteration 3 of 6 ·
     derivatives: 12 of 20 windows · 6:12 so far, about 9 min left* (the derivatives are the long part of an
     iteration; the time left is seconds per window × the windows left in this iteration + seconds per iteration ×
     the iterations after it).
   - At the left, the four steps — **Read the frames**, **Find the solutions**, **Write the report**, **Draw the
     images** — each with its state and one line of what it found (frames read so far, time windows solved, the
     network that fits the data better, windows drawn), and the time since the start with the number of processes
     and how many of them are at work now (*Running for 03:12 · Processes: 16 · 14 at work now*; a process at work
     computes or reads from disk). While the solutions are
     found the line says what the network is doing and how far it has come: the network inputs prepared, the
     network proposing candidates, the windows solved and the model images computed, the windows refined (Refine:
     every window gets its candidates first, then each is refined), the iterations of the whole-scan refinement
     (Full). The bar of the job status moves on inside each step as well.
   - **The steps as a tree** (a newer analysis package): the four steps become a checklist of the steps and their
     sub-steps — reading the frames (beam centre, pixel mask, reading, start of the deposition), the time windows,
     each network, the comparison of the networks, the joint fit (preparing, iterations) and writing the result. ○ is
     still to come, ● at work — with the line of what happens now under it —, ✓ done, with what it found at the
     right (cut when long; hover for all of it), ✗ failed, – skipped. A step folds its sub-steps away once it is done;
     ▸ opens them again. A step that saved what it found ends in ›: click it to see it at the right — the beam centre
     and the pixel mask on the detector summed (masked pixels in red, the beam +, the sample horizon dashed), the
     frames read, the count rate with its baseline and the start of the deposition, the time windows, the fit
     deviation of each network, the joint fit's median fit deviation per iteration with its current solution (R, H, D,
     the continuous layer t_b and the coverage; it follows every iteration while it is open). **Back to the
     Analysis** closes it.
   - At the right, the step at work in one paragraph, with a picture and a plot. Reading the frames: the detector
     summed over sampled frames, with the pixels the mask leaves out in red, the direct beam (+) and the sample
     horizon (dashed), beside the frames read last on the grid of q_y and exit angle; below, the count rate of every
     frame read so far, which rises as the metal is deposited. Finding the solutions (and the two steps after it):
     the measured image of the window solved last beside the model image of its solution, its values in the line
     under them, and the radius, height, distance and coverage of every window solved so far.
   - **Reading from disk.** A newer analysis package also says how long its processes spend reading the frame files
     from disk: the line of **Read the frames** becomes, for example, *Reading 312 of 1,241 frames · disk 0.82 s per
     frame (85 % of the time)*, and keeps the disk part once the frames are read. When the disk takes at least
     0.15 s per frame and at least half of the time (or the package says so), a note above the pictures says that
     reading the frames from this disk is the slow part — a USB or network drive, or an on-access virus scan of every
     file — and that copying the scan folder to a local SSD first makes the import faster. More processes do not
     help then. With a fast disk, or an older package, nothing more is shown.
   - **When nothing happens.** When none of the analysis's processes has computed or read for a minute and the
     package has said nothing new, a note across the live view says so — the package has most likely stopped on an
     error inside one of its processes and will not go on by itself — with the last line of its log, and **Stop
     Analysis** ends it. The line at the top and the job status then say *No progress for 1:10: the analysis
     package's processes are all waiting*. GIMaP does not stop it for you: a disk that does not answer looks the same
     for a while.
   - A click on a step that has started shows what it found; a click on the step at work follows the analysis
     again. When the analysis ends, its result replaces the live view (after a failure or **Cancel**, what was shown
     before comes back). What the live view shows is not the result: the result is what the package writes at the
     end, with every candidate of every window.
   - **Preliminary result.** In mode Refine the network's result (its candidates and their time path) is ready
     within minutes while the joint fit of the whole scan goes on. The live view stays in front with its steps;
     **Show the Preliminary Result** in it opens the result on the main screen, with a note under the window selector
     that the joint fit is running. A line under the window selector says what the analysis does now (the same line as above),
     and **Steps** beside it shows the live view with its steps again. After every iteration of the joint fit, its current solution is drawn dashed over the evolution — radius, height, distance,
     gap and coverage in their colours, named *Joint fit, iteration k of n* in the legend — and the next iteration
     replaces it. The tiles keep the values of the solution shown. When the analysis ends, the final result (which
     holds the joint fit) replaces the preliminary one and the dashed lines go.

Repeating a saved request reopens its result. For the original scan, another computer gives the same numbers when both are 64-bit x86 computers with AVX2 running the same operating system and the same library versions; the number of parallel processes does not change them (*Physics and Methods* 12.1, Reproducibility). A refinement at an extra time can differ between runs (chapter 13). **Details ▸ Analyze options** has the rest:

| Field | What it is for |
|---|---|
| **Mode** | **Auto**: Quick for Si and TiO₂, Refine for polymer substrates. **Quick**: the network's candidates, each drawn by the physical model (about a second per time window). **Refine**: also refines the solution of every window (minutes per window on a polymer); for Cu and Ag on a polymer film it evaluates the model with fast sums, the same model to rounding, which makes the refinement several times faster (*Physics and Methods* 12.1, Fast sums); its start variants (below) recompute, in most steps, only the derivatives that matter, which takes about a third less time again (*Physics and Methods* 12.1, Partial Jacobian of the start variants). **Full**: a longer refinement of every window and of the whole scan together (hours). For Cu and Ag on a polymer film, Refine and Full — whichever of the package's networks fits the scan best — also start every film window from two more points — the model's film-density fluctuation switched on, and a dense film with small grains on it and the fluctuation on —, refine each on its own and let the joint fit choose; over the scan the joint fit then keeps only the metal amount and the film thickness from decreasing (not the grain size, spacing and coverage: on a closed film the grains are relief on it). On the tested polymer scans this lowers the fit deviation and lets the thickness fringes of a continuous film come out; the joint fit takes several times longer. |
| **Growth-law prior** | Whether the joint fit of the whole scan keeps the grain distance D and radius R near the growth laws D = D₁ h^p and R = R₁ h^q of the metal on this substrate before the film forms (h: the metal amount; *Physics and Methods*, section 12.1). **Auto** (the default): on for Ag on PS, where it passed a held-out test; off for the other systems. **On**: for every system with a law in the package; for a system without one it changes nothing. **Off**: never. Only the joint fit uses it (Refine and Full; Auto picks Refine for polymers). For a sample that grows differently from the package's reference scans, choose **Off**. **Details ▸ Report** says whether it was used and whose laws; the export's `METHODS.md` gives the laws. |
| **Parallel processes** | How many processes the analysis runs at once, for Analyze and Static Frames. **Automatic (N)** (the default): one per core, two cores left free and at most 16, fewer when the free memory is short; N is worked out again whenever the box is shown and when the analysis starts. Or a number from 1 to the computer's cores. Kept for the next session. The live view and **Details ▸ Report** say how many ran. |
| **Start of deposition (s)** | The time of the scan at which the deposition started. Empty: found in the data. |
| **Deposition duration (s)** | How long the deposition lasted after its start; the metal amount stays constant afterwards. Empty: to the end of the scan. If the deposition stopped before the end of the scan, enter it: otherwise every window after the stop is fitted with too much metal and its values are wrong. When the field is empty but the scan looks stopped — the lateral scale read from the counts stops growing and the windows after that fit clearly worse — a line under the window selector says *the deposition may have stopped about … s after its start (… nm)* in the warning colour, and its tooltip says why; the report begins with the same reminder. Enter your recipe's duration (the time given is an estimate, often a little late) and analyse again; if the deposition went on, ignore it. The reminder does not change the result, and with the joint fit (mode Refine, Auto on a polymer film) it may not appear although the deposition stopped: always enter the duration when you know it (*Physics and Methods*, section 12.1). |
| **Polymer film thickness (nm)** | Shown for a polymer substrate. The analysis models the polymer as a film of this thickness on Si. Empty: the networks' own setting — a 30 nm film for Ag on PS, PSBMA, PET and PEO, 40 nm for Cu, and for Ag on PNO the polymer as the substrate itself. |
| **Analysis package** | The folder in use, and **Choose Folder…**. |
| **Open Report**, **Open Folder** | The package's report of the result shown (every quantity with its range and where it comes from) in the program that opens Markdown files, and the result's folder in the file manager. The report is also in **Details ▸ Report**. After you change a solution, the button reads **Open Original Report**. |
| **Export All…** | Beside **Open Result…** and in Details. Asks for a folder and writes `<scan>_export` into it for the whole scan, whatever window the slider shows: `evolution` and `patterns` as PDF and SVG (fonts embedded) and PNG at 300 dpi, `solution.csv` (the solution shown in each window — the joint fit, or the one you chose — with its fit deviation; units in the column names), `all_solutions.csv` (every solution of every window), `METHODS.md` (geometry, frames, mask, network, the joint fit's κ and Δt, the fit deviation's definition and median, the package — all taken from this result's records) and a README. Times analysed on demand are written to `on_demand.csv` beside them. Nothing is computed again; a package older than the export says so. |

**Reading the result.** The main screen shows one time window:

- **The window.** Click the slider track to jump to a window or use the arrows to step through windows.
  You can also click the evolution plots. **Scan** counts from the start of acquisition. **Since onset** counts
  from the start of deposition when recorded. With a 3 s delay, scan time 12 s corresponds to 9 s of deposition.
  The nominal deposit is a rate-based estimate. While dragging, the mark and numbers follow immediately.
  The images update when the slider stops.
- **Scan time** follows the selected window. Enter seconds from the start of acquisition. **Show Window** visits
  a saved window without recalculation. For a new time, **Analyze This Time** writes an **Interpolated estimate**
  to the result folder, then fits the frames (**Refined**, often several minutes). The estimate can use joint fits,
  window fits or candidates. The status at the top shows the time and stage. During refinement the
  interpolated solution is provisional. Export becomes available when the calculation stops or finishes.
  Use **Cancel** at the top or **Stop** beside the time to request cancellation. Reopen to check what was saved. If only the estimate
  is present, **Refine This Time** runs the refinement. These controls need the analysis package and imported scan.
- An *on demand* time is a request: its frames can coincide with those of a nearby window, and its nominal deposit
  uses their mean time, so it can differ from the rate times the requested time since onset. The original report
  does not grade it. H includes the continuous layer where present; for a grain model with a layer t_b > 0, the
  relief above the layer, H − t_b, is computed from the saved values. In the export, `on_demand.csv` marks the
  solution shown and gives the interpolation endpoints and the fit deviation; `window_status` says `refined`, or
  `incomplete: refinement stopped, interpolation only` for a time whose refinement you stopped, and the completion
  message gives their number. Analysing the scan again discards
  the times analysed on demand.
- **Measured image** and **Model image**: the count rate over q_y and the exit angle, on the same axes and with
  one logarithmic colour scale. The scale is set by the measured image, so it does not change with the solution;
  cells without data are empty in both. Drag on either image to draw a line: it is drawn on both, and below them
  **Along the line** plots the measured (dots) and the model count rate (line) of the cells it crosses, in order —
  against q_y for a line that runs more along q_y, against the exit angle otherwise; the values are those of the
  images, not interpolated. The line stays when you choose another window or solution, and its curves follow;
  **Clear Line** removes it.
- **Solution shown**: the solutions of this window — **Candidate 1** to **3** of the network and, when the
  analysis refined, **Refined** and **Joint fit (whole scan)** (every window refined together over the scan, smooth in
  time) — each with its *fit deviation*: how far its model image is from the measured one (lower is better; it
  compares the solutions of one window). The solution shown first is the one that a smooth evolution over the whole
  scan selects — the joint fit when there is one —, which removes most of the ambiguity of a single window; it need
  not be the one with the lowest fit deviation. Choose another one when its image matches better by eye: the values, the
  model image and the evolution follow, and the choice is kept with the result. **Back to Default** takes it back.
  The hint beside the solutions identifies a manual choice, a smooth scan selection or the analysis default.
  If a different solution has the lowest recorded deviation here, the hint names it and gives its deviation.
  When the original report marks this window as a poor fit, a note above the sizes asks you to check the measured
  and model images; a solution you choose yourself has not been graded by the report.
- **The values**: **Radius R**, **Height H**, **Continuous layer t_b** (the thickness of the continuous metal layer
  under the grains; 0 while they are separate islands), **Distance D** (centre to centre), **Gap** (D − 2R), **Size
  distribution width** (σ of a log-normal distribution of the radius) and **Coverage** of the solution shown. A
  quantity that the model of this sample does not have is not shown; t_b only for a result of a newer analysis
  package, which lists it. A quantity the solution shown has no value for, while other solutions of the result have
  one, reads *not determined*. Point at a value for its uncertainty range where the package gives one; otherwise the tooltip says
  that the analysis gives none, and the candidates with their fit deviations show how unique the solution is.
- **The evolution**: R, H, t_b (dark gold), D and the gap (nm) and the coverage over the time in the scan, for the
  solution shown in each window; the dashed line marks the window shown. Windows without a solution break the
  lines. With a newer analysis package faint bands
  behind both plots mark the stages of the growth — **Separate islands**, **Coalescence** (coverage above 0.5),
  **Continuous film** (half of the metal in the continuous layer) and **After the deposition** — named where the band
  is wide enough (see **Details ▸ Growth Process**).
- **Patterns | Real Space | Components**, at the right of the window line: **Real Space** draws the solution shown in place of
  the two images, in nm. Left a cut through a row of grains: the substrate (a polymer film is drawn, its
  thickness not to scale), the continuous layer under the grains when there is one, and the grains with their
  radius and height. If a grain solution has no positive height, only the view from above is drawn. On a polymer film a line under the views says that no metal inside the polymer is drawn: the
  model has none, and for Cu the data do not resolve it (chapter 13). Right the view from above: grains with the
  radius and size distribution of the solution. The
  whole scan is drawn as one growing film: the view has the same size in nm in every window — its height is that of
  the highest metal of the scan, so the cut keeps its size as the film grows —, and the grains of a window are
  those of the window before. While the film is open, new nuclei appear in free places where the
  distance D shrinks (nucleation) and neighbouring islands merge into one round island where it grows
  (coalescence). From about half coverage on, nothing disappears or moves any more: the islands grow together into
  worm-like clusters and then a connected film, and what stays open are channels down to the substrate. The metal
  drawn covers the share of the view the solution's coverage gives and never less than before (with a continuous
  layer at least 85 %: the model's layer has no lateral structure of its own, so the channels of the picture are an
  illustration; read the model's coverage from its tile). Samples measured after deposition are drawn the same way, ordered by their nominal thickness. The
  positions are an illustration; the sizes are those of the solution. The cut on the left runs through the middle
  of the view from above. It follows the window and the solution you choose. Grains that touch are drawn as one piece; a
  piece that runs across the whole view is darker, and the line above the picture says whether the grains are
  separate, coalescing or a connected network (percolated). Once the film is joined - a continuous layer under the
  grains, or grains joined into a network across the view - it is drawn as the film itself, not as grains: the view
  from above shows the height of the metal (lighter where it is low, darker where the relief rises) with the holes of
  a network in the colour of the substrate, the cut is the film's profile along the middle of that view, and the line
  says *Continuous film … nm, grains on top: …* or that the network crosses the view. The tiles then speak of the film
  too: **Film height H**, **Relief radius R** and **Relief spacing D** (the lateral correlation length of the film's
  surface, not the distance of separate particles); **Gap** is not shown.
- **Components** splits the model image of the solution shown into its physical terms — **Grains and islands**,
  **Large clusters**, **Film fluctuation and network**, **Voids under the film**, **Substrate seen through the metal**,
  **Fluorescence**, **Beam-path background** …; on porous TiO₂ **Clusters in the pores**, **Clusters on the cap layer**
  and **Metal network in the pores**. Each term with at least 0.1 % of the model counts gets a small image (at most
  six, the largest first), on the colour scale of the measured image, so a term that contributes little looks dark;
  its title gives its share of the counts. The terms add up to the model image. At the right, **Share of the model
  counts**: every term over the scan for the solution shown in each window, the window shown marked. A result of an
  older analysis package says that it does not split its model.

When the data cannot tell two solutions apart, both are there, as candidates with similar fit deviations: compare
their images. A window the package could not use (no frames in it, for example) says why in place of its images.

**Metal in a porous TiO₂ layer.** The model has no lattice of grains there, so there is no height, distance, gap or
coverage. The values are the **Island radius (relative)** — follow how it changes, not its number — the size
distribution width, the **Island share** (of the metal in islands that can be resolved; it can exceed 1 early on),
the **Cap share** (of the metal in the cap on the TiO₂ particles), the **Vertical** and **Lateral correlation**
lengths of the metal network in the pores and the **Film share**. The evolution shows the three lengths at the left
and the three shares at the right. **Real Space** draws the layer: left a cross-section to scale, with the TiO₂
particles, the metal in the pores as a band at the depth where the model puts it, and the cap on the share of the
particle tops it covers; right the top of one particle enlarged, with the cap at its thickness and the clusters at
their size. The line below says how much metal has been deposited and how much of it is in islands, in the cap and
in the pores. With **Quick** (which **Auto** uses for TiO₂ at 12 keV) the **Cap share** and the **Film share** are
only roughly known; run **Refine** when they matter (chapter 13).

**Samples measured after their deposition.** A sample measured after its deposition — one of a thickness series
of Au films, for example — has no deposition rate and no frames from before the deposition. Choose **After
Deposition** at the left of the input bar (**In Situ** is a scan recorded during the deposition). The bar then holds
**Add Samples…** and a line that sums up the samples, and the **Sample List** stands at the left of the main screen
and of Details (the switch **Sample List** at the right of the bar hides or shows it):

1. **Add Samples… ▸ Folder…**: a folder of samples — each folder in it with CBF frames is one sample, however deep
   the frames lie (measurement folders, `run1` …; frames whose file name says GIWAXS are left out) — or one sample's
   folder; **CBF File…** takes one frame as a sample. A folder that holds nothing but one folder (an archive unpacked
   into a folder of the same name) is looked into. Zip archives are not opened: unpack them first. Samples in the
   list already are not added again.
2. GIMaP reads each folder's name. The **nominal thickness** is a number followed by `nm` or by the metal (`10Au`,
   `6.5nm`, `6p5_Au`); `H` or `HiPIMS` right before it marks a HiPIMS deposition. What stands before it is the
   substrate (`850` of `850_H10Au`): a folder beside the samples named just that (`850`) is their **bare substrate**
   — another piece of the same substrate without metal, measured the same way, which gives the substrate part of the
   images; without one the film is taken to lie directly on Si. The samples of one substrate and one deposition
   method are a **series** (`850 · DC`, `850 · HiPIMS`; DC is named only where HiPIMS samples of the same substrate
   are listed too), analysed into a folder of its own. A sample whose name gives no thickness is listed unticked
   with *Thickness?*: double-click its **nm** to enter it. Only Au films can be analysed: a folder named with another
   metal is listed unticked (*Not Au*).
3. **The list** shows each series — its bare substrate and how many of its samples are analysed — with its samples:
   a box (ticked: Analyze runs it; the box of a series ticks all of its samples), the name and the nominal thickness
   (double-click either to change it) and the state: *Waiting*, *At work…*, *Fit 2.91* once analysed (its fit
   deviation), *Failed* (the reason in the tooltip). A right-click offers **Analyze This Sample**, **Analyze This
   Series**, **Show Result**, **Bare Substrate…** or **No Bare Substrate (on Si)** for the whole series, **Open
   Folder** and **Remove**; **Edit** selects all or none and removes samples.
4. **Analyze** runs the ticked samples one after another, in the order of the list. The job status says *Sample 3 of
   12: 850_6Au* and its step, and the bar covers the whole list. While a sample runs the main screen shows three
   steps: the frames of the sample read (the detector summed, the usable frames summed, which frames are left out and
   why), the solution of each frame as it is found (measured and model image of the frame solved last; below, the
   series with every frame solved so far at the sample's nominal thickness), and the sample added to its series. A
   sample that fails is marked and the next one starts; **Cancel** stops the sample at work and the ones after it
   (those analysed stay in their series). A sample analysed before with the same frames and values is not run
   again; samples analysed before with other frames or values are replaced after one question that names them all.
   When the samples are done, the samples of each series analysed are fitted together as one growing film (*Fitting
   the samples of … together as one growing film*): ordered by nominal thickness, a thicker sample is built on the
   thinner one - radius, spacing, continuous layer, film height, metal amount and coverage (below closure) may not
   decrease from one sample to the next. About 5-10 minutes per series on a desktop; the samples keep their own
   solutions if it fails.
   A series of one sample, or an older analysis package, skips this step.
5. Afterwards the main screen shows the series of the last sample analysed: one sample in place of each time window
   — its value is the median over its frames — and the evolution along the nominal thickness. Choose a sample in the
   list to see its series at that sample; moving along the series on the main screen chooses its row.
6. **Export…** (beside **Open Result…**, and in Details) writes `samples_report` into a folder you choose:
   `report.html`, one file to send, in the interface language, with every series of the list in two parts. **Separate
   particles** — the grains stand apart or touch without joining across the picture: radius R, height H, spacing D,
   the gap D − 2R and the coverage. **Connected film** — a continuous layer under the grains, or grains joined into a
   network: there are no separate particles any more, so the film's thickness and density, its height and the relief
   of its surface (height, radius, spacing) are given. Each part has its table (with the nominal thickness, the
   stage, the metal amount h_m and the fit deviation) and its panel of the figure against the nominal thickness; the
   report says from which thickness on the film is connected, and shows each sample's measured and model images with
   two cuts. `samples.csv` lists every sample with its part. Parts and stages follow the **Real Space** picture of the
   main screen and the captions of its tiles: *separate islands*, *grains in contact* (touching, no cluster across
   the picture), *grains joined into a network*; with a continuous layer, *grains on a thin layer* while it is
   thinner than the grains stand above it, else a *continuous film*, or a *film with a density below 1* below 0.95 of
   the bulk density.

Under **Details ▸ Static Frames (after deposition)**: the **Results folder** (each series goes into a folder of its
own in it, named after the series; a series already there is added to), the **Mode** (Quick, Refine or Full), the
geometry of these frames (empty fields keep the package's own values, which **Package Values** fills in; **Masks of
the Package** lists the pixel masks it brings) and the log. One analysis runs at a time. The list is kept with the
project and for the next session.

The package supports Au films at an incidence angle near 0.40°; what it says about other cases appears in the
section's log.

![After Deposition: the sample list beside the main screen](manual_images/en/22b_sputter_samples.png)
*After Deposition with a folder of samples added — here invented folders and the test suite's made-up results
(synthetic images, invented values). Left the Sample List: three series with their bare substrate, each sample with
its nominal thickness read from the folder name and its fit deviation; a sample whose name gives no thickness is
left out (*Thickness?*) and its series listed last; one sample is not analysed yet. Right the series of the sample
chosen, at that sample.*

![The main screen of Sputter with a result](manual_images/en/22_sputter.png)
*Synthetic Ag on Si scan. The selected window is 12.4 s into the scan and 9.4 s after deposition began.
The sketch shows one refined solution; its channels are an illustration, not a measured exposure of the substrate.*

**Results with the same scan name.** The folder name and the first ten characters of the SHA-256 of the result's
record are shown near the time slider; hover for the full path and digest. In a narrow window, scroll down for the
values and the evolution plot.

**Before you conclude.** The values are those of a physical model whose image reproduces the measured one, on an
evolution that is smooth over the scan. They were not compared with an independent measurement of your sample
(SEM, AFM, XRR), and the nominal deposit and the metal amount scale with the rate you give. The package's report
(**Details ▸ Report**) says for every quantity whether it is read from the counts, a model value or an estimate.

**Open Result…** shows a result analysed before: choose its folder, or the scan's results folder to get its newest
result. A folder without a result of Analyze (for example one written by the Predict method, which GIMaP does not have)
is not opened. Chapter 12 says where the results are.

**Compare scans.** **Compare…** (on the input bar) puts several results side by side — for example the
same metal on a homopolymer and on a block copolymer. Its list holds the result shown and the results analysed in the
results folder, newest first; the result shown and the newest other one start ticked, so after analysing two scans one
click compares them. Drag one or more result folders into this dialog, or use **Add Result…**. Double-click a name to change it
(the name labels the plots and the files); **Remove** takes a result off the list and leaves its files.

If two names match, the list, legends, tables and exports include the folder name and, if needed, a number.
Only the original windows of each scan are compared, not the times analysed on demand; both comparison CSVs list the
times left out in their comments. To compare such times, export each result with **Export All…** and compare their
`on_demand.csv` files.

- **Horizontal axis**: **Nominal deposit** (rate × time of each window: scans sputtered at different rates are
  compared at the same amount of metal) or **Time** since the onset of the deposition.
  If a scan has missing or inconsistent deposition times, its curves are left out on **Time** (they remain on
  **Nominal deposit**); the growth table still describes all selected scans.
- **Curves**: one small plot per quantity, one colour per result. Dots joined by a line are the solution shown in each
  window, as chosen on the main screen (radius R, height H, distance D, gap, coverage, the continuous layer t_b);
  open squares are what the package's report reads from the data without the model — the film thickness from the
  fringes, the grain height from its fringe, the optical density of the metal (α/α_c)² and the lateral scale 2π/q.
  When a report's readings cannot be matched to its windows by time, they are left out and a warning says so.
- **Growth**: first how each result was analysed (metal, substrate, model family — the package's network that fitted the
  scan best — and mode), then the growth descriptors of each result in a column (the metal amount at coverage 0.5 and at which the
  film forms, the growth laws of D and R, the distance and the radius once the film has formed) and the metal amount
  at which each stage starts.
- **Export…** writes `compare_curves.csv` and `compare_growth.csv` (the folder, metal, substrate, model family and
  mode of each result in the curve table's `#` lines) and the plots `compare.png` (300 dpi) and `compare.pdf` into a folder you choose.
  Each export uses the selected axis. Exporting again into the same folder replaces the files.

GIMaP computes none of these values: it reads them from each result and places them side by side. Results are only as
comparable as their inputs — the same metal, the rate given the same way (QCM reading or at the sample) and the same
mode.

![Compare Scans with two made-up results](manual_images/en/22c_sputter_compare.png)
*Two copies of a synthetic scan, so their curves lie on top of each other. Open squares are readings from the
pattern.*

### 8.2 Details

**Main Screen | Details** at the right of the bar switches to Details. At the left, from the top:

- **Sample and geometry**: **X-rays** (**Energy (keV)** or **Wavelength (nm)**), **Distance (mm)**, **Incidence αi
  (°)** and **Beam centre (px)** (col, row). Check every value. Beside each, the page says where it comes from —
  this folder's last Analyze, a preset, for the energy a `Wavelength` line of the header or the scan's NeXus file,
  or the last run of any folder (*please check*) — or asks for it: a PILATUS header holds neither the distance nor
  the incidence angle. The `E<eV>` in a flat-field file name is the detector's calibration energy, not necessarily
  the beam's: it is shown beside the field and never filled in. A value to check and an energy of the files that
  differs from the one used are shown as a warning (⚠); the tooltip of the line says why. An empty **Beam centre
  (px)** is estimated from the frames; a centre you give is in Analyze's pixel coordinates (section 4.4). **Save
  Geometry as Preset…** fills in later scans of this detector and flat field within one beamtime (a week either
  side of the scan, to start with). Section 3.9 says what else is remembered.
- **Analyze options** (section 8.1).
- **Static Frames (after deposition)**, collapsed (section 8.1, *Samples measured after their deposition*).
- **More options**, collapsed:

| Field | What it is for |
|---|---|
| **Mask** | A detector mask (`.npy`, optional), remembered for this folder only. **Masks of the Package** offers the pixel masks the analysis package brings. |
| **Sample roll (°)** | 0 when neither this folder nor a preset gives one (the page says so). |
| **Save results in** | Where the result folders go (default: the folder `sputter` in the user data folder). |

**Storage** (folded, under More options): the frames Analyze imports are kept so that the same scan is not read
again — often a few gigabytes per scan. They are in GIMaP's local folder (on Windows
`%LOCALAPPDATA%\GIMaP\sputter_client`, on macOS `~/Library/Caches/GIMaP/sputter_client`), not in the user data folder,
which on Windows roams with the profile. Opened, the section lists each import (its size, when an analysis last used it,
where it is), their total and the size of the results. **Remove Selected** and **Remove Unused For** *n* **days** remove
imports after asking; the one an analysis is using stays. **Limit of the imports** (default 5 GB, 0 for no limit): when
an analysis starts and when it ends, the imports not used for the longest time are removed until the rest fit — never
the one in use, never a result. Imports an older GIMaP kept in the user data folder are still used and are listed as
*user data folder (older GIMaP)*; nothing moves them.

At the right, five tabs about the result the main screen shows (before there is one, each says *Analyze a scan or
open a result*):

- **Windows**: one row per time window (for a series of samples measured after their deposition, per sample) with
  the solution shown on the main screen — scan time, time since deposition began (if recorded for the scan), nominal thickness, its values, fit deviation and which
  solution it is. Choosing another solution on the main screen changes its row. `Ctrl+C` copies the selected rows.
- **Growth Process** (an in-situ scan analysed with a newer package): which solutions it is made from (the joint fit
  of the whole scan, or the smooth path through the windows); **Stages of the growth** with their time range and metal
  amount; **Growth laws** against the metal amount h — the amount at coverage 0.5 and at which the film forms, D = D₁ h^p
  and R = R₁ h^q before the film, D and R once the film has formed, the coarsening after the deposition stopped, the
  median fit deviation and the steps back between windows — each beside the median and range of the same metal on
  the same substrate over the scans the package was built from, and whether this scan lies within, below or above
  it; and **Physical terms of the model**: per window the share of each term for the solution shown (it follows your
  choices). Metal amounts are equivalent thicknesses: they do not depend on the X-ray wavelength.
- **Original analysis and current selections.** The report describes the original analysis. A manual selection
  changes the **Windows** table and the next export. It does not rewrite the report. To share the selected
  values, share `solution.csv`, `all_solutions.csv` and any `on_demand.csv`. Keep the full result folder to reopen it.
  When copying a result, keep `REPORT.md` and `report.csv` with it. GIMaP reads these files in the folder
  you opened, even if the original folder still exists.
  The Report tab shows how many windows you changed. When the original report lists a poor fit, the tab
  gives the count for the original windows. Treat model values there as estimates. The tab also flags a run
  log that says the forward model code has changed since training.
- **Report**: the network the analysis used and the networks it tried with their fit deviation, the mode, the pixel
  mask and the run time; then **Time per step**, a small table of every step with its time (m:ss) — the import row
  adds the frames read of how many and the disk's seconds per frame with their share of the time — the total of all
  steps and the number of processes; a note when reading the frames from disk was the slow part (as in the live
  view); and the package's report (`REPORT.md`). A result of an older package has the rows it can (no reading facts,
  no processes).
- **Logs**: the log of each step of the analysis (`analyze_*.log`), one at a time.
- **Steps**: the steps of the analysis as the live view showed them, each with what it found; click a step marked ›
  to see its picture at the right. A result of an older analysis package says that it has no record of its steps.

![Details of the Sputter workspace with a scan folder chosen](manual_images/en/22a_sputter_details.png)
*Details with a folder chosen. Here three PILATUS CBF frames from the repository's `TestSAXSdata/` folder stand in
for a scan (they are not a sputter series, so no result is shown): the line under the input bar sums up the frames,
the detector, the exposure and the time. The energy, distance and incidence angle are not in the files, so the page
asks for them (the flat-field energy is shown beside the energy, not filled in); an empty beam centre is estimated
from the frames.*

### 8.3 Output files

By default, Analyze saves results under the user data folder in `sputter/<scan>-<code>/iampred-<code>`: the package's
report (`REPORT.md`, `report.png`, `report.csv`) and figures, `windows.csv`, `analysis.json`, the logs of its steps
(`analyze_*.log`), the data of the main screen (`main/main.json` and one `w_<t>.npz` and `.png` per time window),
your choices of a solution (`main/choices.json`) and `gimap_request.json`. Extra windows are in `main/at_time.json` with their images and arrays (chapter 12).

## 9. Tool windows

This chapter describes three windows of the **Tools** menu: Format Converter, XRR Series Extractor and SEM
Particle Analysis. The other entries of that menu are described with their work: Geometry Calibration
(section 4.3), 1D Predict (section 6.4) and Process with AI (chapter 10). The windows work beside the
workspaces: they open over the page you are on and leave it as it is. Each window remembers its size and
position. What each tool computes, in which units and pixel coordinates, and what it does not correct is in
[Physics and Methods, chapter 13](Physics_Manual.md#13-tool-windows-and-labs).

### 9.1 Format Converter

Choose **Convert Files…** on the Start page or **Tools ▸ Format Converter…** (`Ctrl+Shift+C`) to write
detector frames in another format.
**Tools ▸ Convert Current File…** opens it with the file shown in the active workspace. The source files
are only read.

For the detector frame on screen, choose **Save ▾ ▸ Convert original frame…** above it: the converter opens with
that frame of the source preselected (its stored values, before display adjustments and Analyze corrections). For
the sum on screen use **Save raw sum as TIFF…** (section 5.1), for several sums Batch Export (section 5.7).

![The Format Converter at its second step](manual_images/en/15_format_converter.png)
*Step 2: the sources to convert on the left; on the right the preview with the frame's size, data type, value range and counts of invalid, negative and saturated pixels (a multi-frame source shows its first, middle and last frame).*

The window has three steps; **Next** and **Back** move between them.

1. **Input** — **Add files**, **Add folder** or **Use currently opened file**. Files and folders can also
   be dropped on the window. The converter reads NeXus/HDF5 (`.nxs`, `.nx`, `.nx5`, `.h5`, `.hdf5`, `.hdf`), CBF
   and TIFF, with the same reader and orientation as Analyze (section 5.1). Single images and multi-frame files
   are recognised; a set of module files is one input (stitched, named by its scan without `_m01`), a master
   with its data files too; for a NeXus file with several datasets you choose the dataset. The list shows what
   each input consists of and the reader's warnings (⚠ a module file missing, unequal frame counts). An HDF5 file
   without a detector image is refused, with the reason.
2. **Configure & Preview** — tick the sources to convert (**Select all**, **Select none**, a filter by
   file name (**Filter by filename…**), **Sort by filename**, **Remove selected**). For multi-frame NXS files, **Advanced frame
   selection** offers *All*, *Current frame*, *Frame range*, *Custom* (for example `1, 5, 8–20`) and
   *Every Nth frame*. The preview shows the first, middle and last frame.
3. **Run, Results & Export** — choose:

   | Setting | Choices |
   |---|---|
   | **Output format** | TIFF, CBF, **HDF5 per frame** or NumPy (`.npy`). Per-frame choices omit the format shared by all inputs. **Merge into one HDF5 file** is always available |
   | **Destination** | Defaults to `converted` next to the first input. |
   | File names | a frame of a single-frame source keeps the source's name (`<source>.tif`). For multi-frame sources the **Multi-frame template**, by default `{source}_{frame:06d}` (or `{source}_img_{frame:06d}`), for example `scan_001_000123.tif`. The frame number counts from 1, unlike Batch Export's names, where `_frame0003` counts from 0. **Add suffix automatically when names collide** (on by default) adds `_001`, `_002` … instead of stopping |
   | **Advanced output options** | the data type (the stored values and type are kept by default, see below; CBF holds integers: it keeps neither NaN nor fractional or negative floating-point values); **Write metadata sidecar JSON** (on by default): **One metadata file for the whole conversion** (`conversion_metadata.json`, the default) or **One JSON file beside each output image** (per-frame output only) |

   ![Choosing Merge into one HDF5 file under Output format](manual_images/en/15c_merge.png)

   **Merge into one HDF5 file** writes `converted_images.h5` in list and frame selection order. If the file exists, the next name is `converted_images_001.h5` and so on. The per-frame naming template is ignored. Optional metadata goes into one JSON file. By default each frame keeps its stored type, so integer and floating-point frames can coexist. Float32 can round counts above 16,777,216. Both uint16 modes can also change pixel values. For original counts, choose **Keep the stored data type**.

   In a CBF or TIFF header the metadata is written as ASCII JSON (`json.loads` reads it back exactly, paths
   outside ASCII included). GIMaP reads a converted frame (TIFF, CBF, EDF or HDF5) with the detector name, pixel
   size, energy, distance and exposure time of its source, where the converted file's own header gives none; the
   frame's metadata lists them under `restored_metadata`, and the exposure time is marked as coming from the
   metadata written with the frame. On the third step the button reads **Review & Convert**: it shows what will be
   written and its size, and **Convert** there starts the conversion.

**Pixels without data.** A converted frame reads back in GIMaP as its source does: the same pixels without data
(module gaps, bad pixels, masked or not covered by a module), the same values elsewhere, and integer counts stay
counts (counting errors, the dead-pixel test). The exception is a floating-point frame written as CBF, which
holds integers: fractional parts are cut, and a negative value (−1 or less) reads back as a gap code, a pixel
without data. Use TIFF or HDF5 for such frames. By default (**Keep the stored data type**) a frame is written
in the type its file stores (the preview's **Data type**). The preview shows integer extrema in full.

| Source | Written as |
|---|---|
| Integer counts (Pilatus CBF or TIFF, NeXus) | the stored type; gap codes as stored (Pilatus −1, −2). A pixel the reader had set aside (a NeXus `pixel_mask` pixel, a gap between stitched modules) is −1. An unsigned frame that needs −1 is written in a signed type that holds every value (for example, uint32 → int32 if the counts fit); in HDF5, and in a uint32 TIFF whose counts exceed int32, it keeps its type and the largest value of the type marks the pixel |
| Floating-point frames | as stored, NaN on every pixel without data (CBF holds integers: −1 there; values truncated, negative values read back as gap codes). TIFF: whole numbers from 0 to 4,294,967,294 as uint32 (4,294,967,295 on the pixels without data); other values as 32-bit float, 64-bit only beyond its range or for whole numbers that no 32-bit type holds (Physics and Methods 13.3) |
| **Save as 32-bit float** | 32-bit float, NaN on every pixel without data (CBF: −1) |
| **Convert to uint16 …** / **Clip to the uint16 range** | uint16 from the pixels with data (scaled onto 0–65534, or cut at 65535); 65535 on the pixels without data |

For frames of one size, HDF5 output (including a merged file) also marks every pixel without data in the NeXus
`/entry/instrument/detector/pixel_mask` (bit 0), which GIMaP and other NeXus readers honour. Each frame's
metadata says what was done under `pixel_values`: the stored and written types, how many pixels have no data and
how they are written; for a floating-point frame in CBF also how many pixels read back without data
(`pixels_read_back_without_data`), how many negative values become gap codes (`negative_data_read_as_gap_codes`)
and how many values were truncated (`values_truncated`). In a `.npy` file, which GIMaP does not open as a frame,
−1 or NaN is the mark. The uint16 modes keep the mark only in HDF5: a TIFF or CBF carries no mask, so a pixel
without data reads back from it as a valid pixel of 65535 (chapter 13). The rules are in
[Physics and Methods, section 13.3](Physics_Manual.md#133-format-converter).

**Checking the file.** For TIFF with **Keep the stored data type**, the converter reads the file back and checks
its type and every pixel against the intended output, gap codes included; a mismatch fails that frame. The report
records `written_dtype` for every TIFF and, after this check, `tiff_readback`. For a single converted frame the
completion window names the type verified, and it says how many frames became a 64-bit float TIFF, which some
programs do not open. It also says what the written frames hold of the source's values: *Pixel values unchanged* (as
stored), rounded to 32-bit floats, rescaled onto 0–65534, cut to 0–65535, or truncated to integers in CBF; the
report gives this per frame (`values`). After converting one detector file that Analyze can read, or merging into one HDF5 file,
**Open in Analyze** opens the output (its frames are numbered from 1; the completion window gives the source frame
of a single file, and the report gives each merged frame's `output_dataset`).

![Frame 2 saved to a single TIFF with pixel verification](manual_images/en/15b_conversion_verified.png)

In a merged file, frames of different sizes have no common mask.

![Four frames merged into one HDF5 file](manual_images/en/15d_merged.png)

While it runs, a window shows the progress with **Pause** and **Cancel** (the image being written is
finished first). Afterwards use **Open output folder** and **View report** (`conversion_report.json`, listing each
frame written or failed). A second conversion into the same folder keeps the earlier report and metadata: the new
`conversion_report.json` and `conversion_metadata.json` get the same unused suffix (`_001` …).

EDF frames are not an input of the converter. With an EDF frame shown, **Convert Current File…** opens
the window without it and says why under the input list. To convert EDF frames — or any frame as
Analyze reads it, with modules stitched and frames summed — use **Analyze ▸ Batch Export ▸ Converted
detector frames** (TIFF, EDF, NumPy or HDF5; section 5.7).

### 9.2 XRR Series Extractor

Open **Tools ▸ XRR Series Extractor…** (`Ctrl+Shift+R`) to obtain an XRR curve from a GIWAXS/GISAXS
detector angle series. One point of the curve comes from each detector frame.
Opened from **Analyze** with a NeXus/HDF5 or CBF file on screen, a new XRR window loads the first frame of that
file's series (the whole series, not only the frames selected in Analyze).

![The XRR Series Extractor with the first frame of a CBF series loaded](manual_images/en/16_xrr.png)
*Left: the series (**Browse…** for a file, **Folder…** for the folder of the series; below, what the series consists of and which values are not in the file), θ (the geometry is further down) and the ROI. Right: the frame with the direct-beam cross and the ROI circle on the specular beam; the **XRR points** tab holds the curve.*

1. **Choose the series.** **Browse…** selects one NeXus/HDF5 file or a CBF file, **Folder…** the folder of the
   series; a file or folder can also be dropped on the window.
   - The module files of a set are stitched for each detector frame; a file of several frames gives one point
     per frame (when modules hold different numbers of frames, only the frames every module has are used).
   - A NeXus file that holds one frame stands for the series of files numbered like it; files numbered alike
     that do not fit (another frame size, more than one frame) are named and left out. A folder of NeXus files is
     read file after file.
   - For CBF, a glob pattern (**CBF pattern**, e.g. `*.cbf`): each naturally sorted file is one point.
2. **Set the sample angle θ.** For a uniform scan, enter **Theta start (°)** and **Theta step (°)**. Linear mode ignores the motor path.
   - For unequal steps or repeated angles, click **Load first frame** (**NXS dataset** can stay blank for this),
     open **Choose sample θ from the file…** and pick the sample motor, not detector 2θ: this switches the angle
     source to **NXS motor dataset**. The list shows the motors of the first file; for another path, enter it
     yourself. While the file records angles and θ still comes from start and step, the line under the list says so in
     warning colour (*The file records angles (…), but θ comes from Theta start and step.*): the typed angles are then
     not checked against the file.
   - Each file needs one θ per frame at the same path. Each file's unit is converted on its own: degrees, rad, mrad
     and urad (µrad). An angle without a unit is read in degrees, with a warning; an unknown unit or a non-finite
     angle stops the extraction. Repeated angles stay in acquisition order, one row per frame.

   ![Selecting a sample motor recorded in mrad](manual_images/en/16_xrr_motor.png)
3. **Set the geometry.** Enter the distance, energy, pixel sizes and direct-beam centre. In **Detector rotations**, check pyFAI rot1, rot2 and rot3 in degrees and **pyFAI orientation** (1–4). Missing rotations default to zero and orientation defaults to 3. **Reflection direction** chooses the upward or downward ray in the laboratory. With detector roll the spot can move across columns.
   - The window starts from the last applied Geometry Calibration, marked *from last calibration*. When
     that calibration was of frames of another size, only its energy is taken.
   - **Load first frame** never overwrites a value you typed. A tag beside each field says whether a value
     comes from the file, the last calibration, the image centre or the built-in defaults; the summary under
     **Load first frame** warns only of the values that are not in the file and need checking
     (*⚠ Not in the file — check: …*).
   - If a file gives an unsupported orientation or tilt, the summary names the field and its value; check the
     source tag beside the value used for extraction. Full turns of rot3 are equivalent.
   - **Pick direct-beam center** lets you click the centre on the frame.
4. **Set the ROI.** An ROI radius and `Sum` or `Mean`. Radius 0 reads one pixel; a larger radius
   integrates a circle around the calculated specular beam.
5. **Run extraction.** One full frame is loaded at a time: the window shows it with the ROI, records one
   point, and releases the frame. The whole series is never held in memory.
6. **Look and export.** Switch freely between **Live frame** and **XRR points**; processing updates both
   but never changes the tab. **Export CSV…** saves θ (°), qz (Å⁻¹), intensity, ROI position and
   valid-pixel count. Export is available once the run finishes or stops with points. Changing the source,
   angles, geometry or ROI clears the curve; run the extraction again. **Log intensity** shows positive values
   only, so the line breaks at zero, negative and missing points; turn it off to see them. The table and CSV keep
   every value.

![Six simulated frames with qz in Å⁻¹ and one pixel per point](manual_images/en/16b_xrr_points.png)

The CSV goes by default to `<source folder>/<source name>_xrr.csv`; for a folder chosen with **Folder…** (CBF
or NeXus files) it goes into that folder, named after it. A `.json` record beside it keeps every value that determines qz (series, θ,
distance, energy, pixels, centre, direction, ROI) and where each came from, and under `source_layout` what the
series consists of, every file read and the reader's warnings (the status line after a run repeats them).
For a motor, the record also keeps each file's unit (and whether degrees were assumed) and the original readings.

**What is not corrected.** The extractor reports the raw ROI sum or mean, without monitor/flux normalisation,
footprint correction, background subtraction, resolution correction or θ offset. Negative gap codes of integer
frames and the pixels the reader masks are left out; negative values in floating-point frames stay data.
Analyze's drawn masks and bad-pixel search are not applied.

**Pixel coordinates.** The direct-beam centre is shown and entered in the same pixel coordinates as in
Analyze and Geometry Calibration: pixel corners lie on whole numbers, so the centre of the
first pixel is (0.5, 0.5); x counts from the left edge and y from the top edge (section 4.4). Hover over the centre
fields or the *ROI x* / *ROI y* headers to read this in the window. A centre can be copied between the
three windows as it is. XRR rounds the applied beam centre to two decimal places. Geometry Calibration
shows the fitted centre to the precision of its uncertainty, and Analyze shows four decimal places.
All three use the coordinates saved by **Apply**.

- The preview, its cross and ROI circle, and the *ROI x* / *ROI y* columns use the same pixels.
- A centre picked with the mouse is the point clicked: with radius 0, the pixel you click is the pixel
  that is read.
- The image centre the window falls back to (step 3) is the middle of the frame, (columns / 2, rows / 2).

The exported files count differently: `roi_center_x_px` / `roi_center_y_px` of the CSV and
`geometry.beam_center_x_px` / `beam_center_y_px` of the JSON record count pixel centres from 0, so they
are 0.5 px lower than the window shows, and the record says so (`center_convention`). If you noted a
centre from this window in a copy of GIMaP from before 2026-10-13, add 0.5 px to x and y: the window
counted pixel centres from 0 then.

**NeXus header centre.** XRR and Analyze now use the same displayed centre, including the P03 transpose and vertical flip. A stitched module set with no unique header centre uses calibration or an explicitly picked centre. Check the cross on the preview before extraction.

### 9.3 SEM Particle Analysis

Open **Tools ▸ SEM Particle Analysis…** to measure particle sizes in an SEM image, or to load sizes
measured elsewhere from a CSV file. The window works on its own: it needs no prediction model, no
TensorFlow and no scattering data. The sphere sizes found in **Labs ▸ 2D Prediction** can be
compared with it: **SEM Comparison…** there opens this window with a copy of them attached
(section 11.1).

![The SEM Particle Analysis window after an extraction](manual_images/en/17_sem.png)
*Check the outlines first: cyan particles are kept, orange ones were rejected (the table says why), the yellow box is the ROI.*

What is measured is the **equivalent-circle radius of the projected area** of each particle:

```text
A_nm² = A_px × nm_per_pixel²
R_nm  = sqrt(A_px / pi) × nm_per_pixel
D_nm  = 2 × R_nm
```

`A_px` is the number of pixels of the particle. A particle that is not round is also given the radius
of the circle of the same area. The distribution is drawn against R; the table gives R and D. The
segmentation, the filters and the comparison with a prediction are defined in
[Physics and Methods, section 13.2](Physics_Manual.md#132-sem-particle-analysis).

#### Measuring an image

1. **Open the image.** Under **SEM source**, press **Open image…** and choose a TIFF, PNG, JPEG or BMP.
   You can also drop one of these images into the SEM window. A PNG, JPEG or BMP opened or dropped on the Start
   page opens here directly (the status line says so), with a banner at the top that you can close: the image was
   opened as an ordinary picture, and scattering data are opened from the original detector file. Another image
   replaces the one in the window and clears its scale; the same file again keeps it.
2. **Enter the calibration.** Under **Image calibration**, choose the **Calibration method**:
   - **nm per pixel** — type a positive value; the status bar shows the scale. Changing or clearing it clears
     the previous measurements until you extract again.
   - **Scale-bar length / pixels** — type the length of a scale bar in nm and its length in pixels;
     `nm_per_pixel = length_nm / length_px`.

   For a horizontal bar, **Measure horizontal scale bar…** takes its known length in nm and its two outer
   ends, clicked on the image (the wheel zooms; **Start x (px)** and **End x (px)** move them by one pixel);
   **Use this scale** applies the result. A one-pixel error on a 160-pixel bar changes diameters by about
   0.6 %. For an inclined or vertical bar, enter the pixel length directly.

   ![Checking both ends of a horizontal SEM scale bar](manual_images/en/17_sem_scale.png)

   Numbers are typed without units or thousands separators (section 3.3); an invalid entry clears the previous
   measurements.

   The calibration is **never guessed**: GIMaP does not read the scale-bar text, the magnification or
   the DPI of the file. Opening another image, or the same file with new content, clears the calibration.
   The record and the CSV headers say how the scale was given: typed, from a bar length, or measured on the
   image (with its endpoints).
3. **Exclude the annotations.** A scale bar measured with **Measure horizontal scale bar…** is excluded
   with its label: **Exclude objects at the measured scale bar and its label** (in **Segmentation and image ROI**,
   ticked) excludes the objects within 30 % of the bar's length above or below it and 5 % beyond its ends, with
   the reason *at_scale_bar*. A round object the size of the particles elsewhere that does not touch the bar itself
   is kept as a particle; the characters of the label are not round and stay excluded. Untick it when particles lie
   on the bar. For the rest of an information band or a frame,
   tick **Use image ROI (pixel edges)** in the same section and type **ROI left x**, **ROI top y**, **ROI right
   x**, **ROI bottom y** so they are outside. The ROI uses the pixel edges of the original image: row 0 is
   at the top, the centre of pixel (row i, column j) is at (j + 0.5, i + 0.5).
4. **Choose the detection** under **Particle detection** (see below), and its settings.
5. **Run.** The button under the source reads **Extract particles**, **Detect particles (local AI)** or
   **Measure labeled particles**, after the method.
6. **Review.** Look at **SEM image / outlines** and **Particle measurements**: which regions were kept,
   which were rejected and why. The table gives **Radius (nm)** and **Diameter (nm)** and marks each object
   **Kept** or **Excluded**; the distribution uses the radius. The line above the table counts them and gives
   *R = mean ± standard deviation* and the median of the kept particles: the standard deviation is the spread of
   the sizes, not the uncertainty of the mean (that is the standard deviation divided by √N).

When no particle passes the filters, the candidates, their reasons and the outlines are still shown and
can be exported for review; there is then no distribution.

#### Detection methods

Changing the method makes the previous measurement invalid. GIMaP never switches to another method by
itself when one fails.

| Method | When to use it | What it needs |
|---|---|---|
| **Threshold / watershed** (default) | well-separated particles with clear contrast | nothing more |
| **StarDist (local AI)** | touching particles that a threshold cannot separate | a local Python with StarDist, and a local model folder |
| **Existing instance labels** | labels made elsewhere (StarDist outside GIMaP, corrected by hand …) | an integer TIFF/PNG label image |

**Threshold / watershed.** Settings in **Segmentation and image ROI**:

| Setting | What it does — and what to check |
|---|---|
| **Particle contrast**: Bright / Dark particles | bright: pixels above the threshold; dark: pixels at or below it |
| **Threshold**: Otsu / Manual | Otsu is computed from the finite values inside the ROI; Manual uses the value in **Stored intensity** (the stored intensity units of the image). Check that background and particles are separated. |
| **Split touching particles (watershed)**, **Watershed peak distance (px)** | separates touching particles; the distance decides into how many pieces a cluster is cut — look for over- and under-splitting |
| **Minimum area (px²)**, **Maximum area (px²)** | removes noise or large background regions — and possibly real particles; the maximum defaults to *No upper limit* |
| **Minimum circularity** | `4 pi A / perimeter²`; the value is kept in the table |
| **Exclude particles touching the ROI boundary** | on by default; particles cut by the ROI are rejected, with the reason |

Grey images are segmented on their stored intensities. Colour images are turned into grey with the
recorded luminance formula (0.2126 R + 0.7152 G + 0.0722 B). The contrast stretch on screen only helps
you see; it does not change the threshold, the areas or any measured value.

**StarDist (local AI)** — optional. It separates touching particles with a trained instance-segmentation
model, run on your computer.

- Set **Local Python executable** (a Python environment with StarDist and TensorFlow) and **Local
  instance model** (a folder with `config.json` and `weights_best.h5` or `weights_last.h5`); **Browse…**
  chooses them, **Check local resources** checks that the files are there.
- By default GIMaP looks in `~/.cache/gimap/sem/stardist/` (or the folder in `GIMAP_SEM_STARDIST_HOME`):
  the Python in `runtime/Scripts/python.exe` (Windows) or `runtime/bin/python`, the model in
  `models/2D_versatile_fluo/`.
- To set up that environment, use its own Python:
  `python -m pip install -r requirements-sem-stardist.txt` (StarDist 0.9.2, CSBDeep 0.8.2, TensorFlow
  2.15.1). The list installs the packages only, not the model weights; GIMaP's own environment does not
  need them.
- The model runs in a separate process on the CPU. The image is not uploaded, and no weights are
  downloaded. **Cancel** ends the process. A run is stopped after 15 minutes.
- **Instance AI options** (folded): **AI image scale**, **Probability threshold**, **NMS overlap
  threshold** (*Model default* uses the thresholds saved with the model), **Normalize low / high
  percentile** (computed inside the ROI; dark particles are inverted first).
- The outlines are put back on the original pixel grid before anything is measured: the AI image scale
  never changes the areas. The calibration, ROI and the area, circularity and boundary filters are the
  same for all three methods.

The official `2D_versatile_fluo` weights were trained on fluorescence images of cell nuclei: **they are
not validated for SEM**. Judge them on the outlines of your own images; more particles found does not
mean more accurate. A model trained on SEM images can be loaded from a local folder.

**Existing instance labels.** Open the SEM image first, then choose the label file. 0 is background and
every particle has its own positive integer. RGB colour maps, floating-point labels and multi-page files
are refused. The label image has the size of the SEM image, or exactly the size of the ROI you set. GIMaP
does not check that the labels were made from this image.

#### Sizes from a CSV file

Press **Open CSV…**, then in **CSV measurement settings** choose:

- **Value column**, and whether it holds a **Radius** or a **Diameter** (**Stored size quantity**);
- **Stored unit**: `nm`, `µm` or `pixels` (pixels need the **Image calibration** of that source);
- **Delimiter** (`\t` for a TSV) and **Rows before header**; **Read CSV columns** reads the column names
  again.

No column is chosen for you. Press **Import particle sizes**: diameters are halved, µm converted to nm.
Rows that are empty, not numbers, not finite or not positive are rejected, with the reason in the table.

#### Distribution and comparison

| Setting | Meaning |
|---|---|
| **Histogram bins**, **Minimum radius (nm)**, **Maximum radius (nm)** | the bins; the maximum defaults to *From data and prediction* |
| **Display** ▸ **Probability (same bins)** (default) | SEM and prediction rebinned to the same edges, each normalised to a sum of 1 within the range; what falls outside is reported |
| **Display** ▸ **Paper display (independent peak scaling)** | 60 SEM bins; the prediction on its own radius axis, minimum subtracted, scaled to the SEM peak — the heights are then no comparable probabilities |
| **SEM radius scale** | 1 by default; scales the SEM radii for the comparison only — the measured radii stay in the particle table. Any other value is shown as a warning under the tabs (*⚠ SEM radius scale: …*) |

After a change, press **Update distribution**; an export needs an up-to-date distribution. **Remove
prediction** keeps the SEM measurement and shows it alone. Opening the window again from the **Tools**
menu also removes a prediction attached before.

#### Export

**Export SEM results…** asks for a folder and writes a new subfolder `SEM_analysis_<date>_<time>/` in it.
It refuses to overwrite result files that are already there.

| File | Content |
|---|---|
| `sem_particles.csv` | every object: kept or not, R, D; for an image also area, centre, circularity and the reason of a rejection |
| `sem_distribution.csv` | the bin edges, the SEM probability and, if attached, the prediction |
| `sem_distribution.png` / `.pdf` / `.svg` | the distribution figure (light colours), with the prediction if attached |
| `sem_display_arrays.npz` | the arrays drawn, and the measured radii |
| `sem_overlay.png` / `.pdf` / `.svg` | outlines, kept and rejected objects and the ROI, for review (image only) |
| `sem_segmentation.npz` | the grey image at full resolution (no display stretch), the labels, the outline overlay (image only) |
| `sem_instance_labels.tif` | the labels as int32 at full resolution, original IDs — reusable with **Existing instance labels** (image only) |
| `sem_analysis.json` | sources with SHA-256, reader, calibration, ROI, method and its settings, filters, counts, comparison settings, the prediction's source, and the list of files |

The CSV files carry the source and settings in a `#` header line too. A StarDist run also records the
model's configuration, thresholds and the SHA-256 of its weights; the weights themselves are not copied.

Reading, extracting, updating the distribution and exporting run in the background. **Cancel** discards
the pending result; a file being written is finished, and files already written stay.

## 10. AI assistant

**Ask AI…** in Analyze's command bar, or **Tools ▸ Process with AI…** (`Ctrl+Shift+L`), lets an AI
analyse the frame shown in Analyze — GIWAXS or GISAXS — with the same tools you use. It switches the
mode, adjusts sectors and cuts, sets the I(χ) window, fits peaks or the horizontal cut and exports
files, and the page follows every step on screen. The AI is optional: **Run Automatic Analysis** gives
the standard results without it (section 5.5).

During a run a panel shows a summary of the AI's reasoning, each tool call (hover for its arguments and
result), the change cards and, at the end, the report.

### 10.1 The three brains and their set-up

Choose the brain in **Tools ▸ Settings… ▸ Assistant**, or under *Brain* in the start dialog (**Set Up
AI…** opens the settings).

| Brain | Billing | Set-up |
|---|---|---|
| **Claude Code — your Claude plan** (default) | counts against your Claude Pro or Max plan; no API key | Claude Code must be installed (the Claude desktop app includes it: `claude.exe` under `%LOCALAPPDATA%\Packages\Claude_…\LocalCache\Roaming\Claude\claude-code`, found by itself or chosen with **Browse…** beside **Program**) and signed in once: **Sign In…** opens a window running `claude auth login`; choose your account, then press **Check**. Model and effort are set in Settings (empty model = Claude Code's default). |
| **Claude API — API key** | per token | `pip install anthropic` once; type the key under **API key** in Settings and press **Save** (or set `ANTHROPIC_API_KEY`); **Test Connection** checks key and model. Default model `claude-opus-5`, effort *high*. |
| **Other AI providers — OpenAI-compatible API** | as the provider bills | `pip install openai` once. Under **Other AI providers** pick the provider (the address is filled in; change it for a local server or Azure), save its key or set its environment variable (e.g. `DEEPSEEK_API_KEY`, `DASHSCOPE_API_KEY`), choose a model (typed, suggested, or **Get List**) and press **Test Connection**. |

The other providers include DeepSeek, Qwen (Alibaba Cloud Model Studio), OpenAI, Kimi, Zhipu GLM, Google
Gemini, OpenRouter, SiliconFlow, Azure OpenAI and a model on your own computer or lab server (Ollama, LM
Studio, vLLM …). The model must support tool calling: **Test Connection** sends one tiny request with a
tool.

**Where the keys are kept.** **Save** puts the key in the operating system's credential store (for example
Windows Credential Manager) when an installed adapter gives GIMaP access to it. Otherwise GIMaP saves keys in
plain text in the user data folder (section 3.11): the Claude API key in `claude_api_key.txt`, other providers'
keys in `assistant_provider_keys.json`. Anyone who can read these files can read the keys. Saving such a key
again once a credential store is available moves it into the store. **Remove** deletes the saved key. A saved
key takes precedence over the provider's environment variable.

Claude Code gets only the GIMaP tools — no shell, files or web — and no API key is passed to it.

**Standing instructions for the AI** (**Tools ▸ Settings… ▸ Assistant**) are added to every run, for example where
your calibrations are kept or the energy of your beamline.

### 10.2 Starting a run

![The start dialog of Process with AI](manual_images/en/18_ask_ai.png)
*The start dialog: results to report, notes, brain, permissions, report language. The line above the buttons says whether the brain is ready and what is sent. Here Claude Code is not installed on this computer, so the line says where to get it (or to choose `claude.exe` in Settings ▸ Assistant) and **Start** stays greyed out; with Claude Code signed in, the line names the plan and the model instead.*

1. Open a frame in Analyze and press **Ask AI…**.
2. Tick the results you want:
   - GIWAXS: *Peak table (q, d, FWHM, intensity)*, *Orientation: in-plane vs out-of-plane*,
     *Orientation distribution of one ring* (I(χ), maxima, Hermans orientation factor; pick the ring
     or let the AI choose), *Crystallite size (Scherrer)*;
   - GISAXS: *Horizontal cut at Yoneda, centred, halves chosen*, *Length scale 2π/q\* of the cut*, *Fit of
     I(qy): shape, radius, distance*.
3. Optionally write notes in **Sample and instructions (optional)**: the sample, what you want to know,
   where the calibration is.
4. Choose the **Permissions**:

   | Permission | What happens |
   |---|---|
   | **Preview first** (recommended for new users) | every settings change the AI makes is undone when it finishes and comes back as a card to apply |
   | **Ask before writing files or changing corrections** | a dialog asks for each such action; a refusal is respected |
   | **Fully automatic** | everything is done, logged and can be undone |

5. Choose whether to **Send a small q-map image (qualitative; Claude only)** — the AI then judges the map by
   eye, every number still comes from the tools — and the **Report language**, then press **Start**. What a
   run does is the tooltip of **Start**.

**Stop** ends a run at any time. The report lists each requested result as *done*, *partial* or *not
available* with the reason (for example “no peak above 3σ between 0.2 and 2.0 Å⁻¹”). The tables below it
come from the tool results, not from the AI's text. **Review needed** marks a requested result that has no
calculation behind it: a crystallite size, for example, needs the size calculation, not only a peak table. A
passage of the AI's text that cannot be matched to a result computed in this run is shown in grey with the note
*† Not checked against this run's results*; when the run computed nothing, the AI's text is not shown. Clicking an
analysis step shows its current peak, sector, ring or size table; the report step returns to the top.

![AI report with a missing size calculation](manual_images/en/18_ai_review.png)
*Simulated film. The AI text gives a crystallite size of 18.7 nm, but no size was calculated in this run: the review marks the size not available and the summary as not checked against the results.*

**Save Report…** writes an HTML report and a JSON
record (`<frame>_ai_report.html` / `.json`; proposed in `gimap_analysis/` next to the data when that
folder exists, otherwise next to the frame).

**Baseline first, then questions.** The AI can start with GIMaP's standard procedure in one step (the
same as Run Automatic Analysis, with each decision and its reason). Its choices are starting points: the AI
then follows what your question needs — the start of an in-situ series, lines every sample shares,
peak ratios, a peak the baseline skipped — and marks interpretations as hypotheses, with the numbers
behind them.

### 10.3 Change cards: preview, apply, undo

Every change the AI makes to Analyze (sector widths, a custom sector, a q box, the frame, the mode, αi,
the radial bins, the valid intensity range) is recorded; the AI can also suggest changes without making
them. They appear as cards under **Changes**: a picture of the q map with the change, the setting in
words, why the AI suggests it, and **Apply**, **Dismiss** or **Undo**. **Undo All** takes back every
applied change.

In *Preview first* the AI's own exploration is restored at the end. A setting the AI proposed a value
for shows only that proposal; otherwise the net change of each setting remains as a card. Changes that
ended where they started, or changed nothing visible, are left out.

### 10.4 Follow-up questions

When a run has finished, type a question in the field under the report (e.g. “Why is there almost no
signal in the in-plane sector?”) and press **Ask**. A new run on the same frame and settings answers it,
knowing the previous report, and can bring new cards. The file, frame number and sum of the report are shown
above it. In the side panel a peak table is split into three tables; a peak has the same **#** in all three. The
HTML report keeps each peak on one row.

Changing the frame, sum or analysis settings in Analyze retires the previous report. Its tables
disappear and you cannot ask about them, copy them or save them. If a run is in progress, it is
asked to stop. **Report out of date** shows the old source at the top and the new selection in
the middle. Choose **Analyze current frame…** to review the request and start a fresh run.
Save the report before switching if you need both. When a preview restores a different frame,
the report is also out of date. You can still apply the proposed changes using their cards.

![A report for frame 1 after switching to frame 2](manual_images/en/18_ai_frame.png)

### 10.5 A frame without geometry

When no instrument profile matches the frame, the AI does not stop; it looks for the geometry.

1. **What you named.** Files or folders named in the notes or in the standing instructions are read
   first — e.g. *“the calibration is D:\beamtime\calib\img_0005.cbf, 12.4 keV”*. A calibration named by
   its file name alone (*“calibration LaB6_take2.poni”*) is used too: the file of that name in the folder
   of the frame, or in a folder the notes name.
2. **A search.** The frame's folder and subfolders, the parent and its other subfolders, two folders up
   with their subfolders, and calibration / log folders three up; further folders up or down can be
   searched read-only. It looks for:
   - calibration results — pyFAI `.poni` files and calibrations exported by Geometry Calibration
     (`.json`);
   - images of a calibration standard, the standard taken from the file or folder name (AgBH / silver
     behenate, LaB6, CeO2, a LaB6 + CeO2 mixture; Si, Au, Al2O3 and Cr2O3 when a word such as powder,
     std or calib stands beside the name); a multi-module NeXus series (`*_m01.nxs` … `*_m11.nxs`)
     counts as one image;
   - logs and parameter files (`.log`, `.fio`, `.txt` …) that state the energy, distance, beam centre or
     incidence angle.
3. **The choice.** Ready calibration files are listed by folder first (the frame's own folder, then
   its subfolders, the parent folder, the folders beside it, further up), then by file time. Of the
   standard images it prefers one of the same kind of detector file taken before the frame, with
   *giwaxs*/*waxs* and *final*/*redone* in its name. Standard images are fitted with GIMaP's
   calibration and judged by where the standard's lines land in q: within 0.2 % on average is good,
   within 0.5 % usable ([Physics and Methods, section 3.4](Physics_Manual.md#34-quality-measures)). When the name does not say which standard an image shows, AgBH, LaB₆, CeO₂ and
   the mixture are fitted and compared the same way (as Auto Detect of Geometry Calibration does); a note
   such as "Si powder" or "SRM 640d" names the standard.
4. **Asking you.** Only when the numbers cannot decide, or the energy is nowhere to be found, a dialog
   **The AI asks** lists the options with their file times and folders, or asks you to type the value.

Files within two folders above the frame and files you named are read without asking; other files are
read after you agree (*Ask before…*) or with a note in the panel (the other two permissions). Hidden and system
folders (`.ssh`, `AppData`, `Windows` …) are never read. The chosen geometry is saved as the instrument
profile of the detector — with *Ask before…* only after you approve it — and the report states which file,
standard and values it came from. **Check it**: a calibration found by the search can belong to another
experiment (chapter 13).

### 10.6 What is sent, and what is kept

- GIMaP asks separately for **Get List** and **Test Connection** as a group, analysis without images,
  and analysis with small q-map previews. Declining cancels the request. Each approval in `settings.json`
  applies to that service and configured address. A different address needs its own approval.
- In **Tools ▸ Settings… ▸ Assistant**, **Clear AI service approvals** makes GIMaP ask again on the next
  request; it does not stop a running analysis or recall data already sent. When the settings cannot be saved, an
  approval applies to the current request only.
- **Data sent during analysis.** The selected service receives your notes and standing instructions, file
  names and full paths, frame header information, geometry, settings and tool results such as reduced
  curves and fitted parameters. Paths may reveal account and sample names. The detector file stays local.
  With separate image approval, the service can also request a small q-map image. **Preview first** decides how
  changes are applied, not what is sent. For a locally hosted model, the destination is the computer or lab server
  you selected.
- **Shown**: the tokens of each run; with Claude Code also the plan's usage-limit warnings and the cost
  at API prices (for comparison only — a plan is not billed per token); with an API the estimated cost.
- **Records on your computer.** Each run in `assistant_runs/` names the provider and the model the service
  reported (or the model requested, when the service names none), as do the exported AI tables, the curve's
  analysis JSON and the saved AI report. Suggestions for missing analyses go in `assistant_feature_requests.jsonl`.
  Section 10.1 describes how API keys are stored.

**How to read the numbers.** The rules behind them are in Physics and Methods:
[section 7.7](Physics_Manual.md#77-ring-orientation-and-the-hermans-orientation-factor) (Hermans),
[section 7.8](Physics_Manual.md#78-crystallite-size-scherrer) (Scherrer) and
[chapter 8](Physics_Manual.md#8-gisaxs-automatic-analysis) (GISAXS).

- Scherrer sizes are lower bounds of the coherence length unless the instrumental width is known; broad
  halos (FWHM above 15 % of q) get none.
- The Hermans factor assumes a film that is isotropic in its plane and weighs each |χ| by sin χ. It is
  given when at least 80 % of that weight is measured. Read its statistical error together with the range from
  varying the exit angle, horizon intensity threshold, background and assumed densities in the attenuated and
  unmeasured edge bins. A pole fit extrapolates into unmeasured angles: check its reported quality before
  interpreting the oriented fraction (section 5.9).
- Regions far below the diffuse background at the same q (under 20 %: a shadow, an absorber, an
  insensitive detector area) count as unmeasured, and a sector lying in one is not compared. Intensity
  next to the qz axis may be unmeasured (missing wedge).
- Peaks one or two bins wide far above the background are marked as spikes (hot pixels, module edges),
  not diffraction.
- Crystallographic labels such as (100) or edge-on are used only when the sample notes or the data make
  the assignment clear.

### 10.7 Without the window

`tools/gimap_agent.py` runs the same standard procedure without the window, for scripts and other
agents: `python tools/gimap_agent.py auto <frames> --notes "…" --out <folder>` writes a `report.md` per
frame with every decision and what needs your answer (*Needs attention*, which says *None* when nothing does). A series is analysed in its final state: the last
fifth of its frames summed, at most 10 (below ten frames the last frame alone); `--frame N` and `--sum K`
choose other frames; `--max-peaks N` fits more than the 12 most prominent candidate peaks. The module files of
one detector are analysed once, however many of them are given, in a folder named by the scan (a missing part is
an open item of its report). Files that hold one frame each are analysed one by one, which gives the trend of a
series in time (growth, annealing); `--series` takes them as one series in its final state instead.

- **Technique.** Each frame is run as Auto takes it once its geometry is applied: GIWAXS, GISAXS or SAXS in
  transmission; `--technique giwaxs|gisaxs|saxs` forces one. A SAXS frame without `--mask` gets its beam stop masked
  as in the window (section 5.5), a shadow at the detector's edge is listed under **Needs attention** and not masked, and `summary.md` gives R_g, the Porod exponent and 2π/q\* of each frame; frames of
  powder rings get the table of their peaks (section 5.5).
- **Frames.** An argument may be a file, a pattern such as `*.tif` or a folder. A pattern the shell did not
  expand (PowerShell does not) is expanded by GIMaP, in natural order (`f2` before `f10`); a folder stands for
  every detector image in it (`.cbf`, `.tif`, `.tiff`, `.edf`, NeXus/HDF5; subfolders are not searched; the
  files given as `--calibration`, `--mask` or `--flat-field` are left out). `summary.md` says how many files each pattern or
  folder gave; one that gives none is an error (exit code 1).
- **Values that cannot be used.** `--incidence-deg` must be above 0° and below 90°, and a `--calibration`,
  `--mask` or `--flat-field` file must exist. Otherwise the command ends with the reason and exit code 1 before
  anything is read; it never replaces a calibration you named with one it found.
- **A calibration that is not the frame's.** A calibration nobody named, which the search took from another folder
  than the frame's (or one below it), is an open item of the report with its full path (*calibration found by the
  search*; exit code 2): give it as `--calibration` when it is the right one. A `.poni` that states another
  detector shape than the frame's — in `max_shape`, or by the detector it names (a Pilatus 300K file on a Pilatus
  1M frame) — is not used: *the calibration does not match this frame*. In a GISAXS run, a symmetry axis more than
  100 px from the calibrated beam centre is not applied (the report says *not applied* and asks for the
  calibration of this measurement), and a symmetry axis that could not be found is an open item too.
- **Folders.** Each frame has its own folder under `--out`, named by the frame, and `summary.md` links every
  row to its `report.md`. Frames of the same name in different folders get the nearest folder name that tells
  them apart (`<name>_<folder>`), else a number. An `--out` folder that already holds the summary of an earlier
  run is refused (exit code 1); `--overwrite` replaces that run: the frame folders its `summary.json` lists
  are removed first, nothing else.
- **Mask.** `--mask FILE` applies one mask to every frame, read as **Load Masks** in Analyze reads it: a GIMaP
  masks `.json` recipe (ordered shapes, rules and image sources) or a mask image of the frame's size whose non-zero pixels are left out. A frame
  the mask does not fit fails with the reason. `report.md` (section **Mask**) and `report.json` (`mask`) always
  say which mask was applied, or that none was; detector gaps and the bad pixels found automatically are
  named apart from it.
- **Flat field.** `--flat-field PATH` divides every frame by a flat field (detector response) as the **Flat
  field** of Analyze's Corrections does: a detector image of the frame's size or a `.npy` array, normalised to
  mean 1, pixels at or below 0.05 of it left out. A frame it does not fit fails with the reason. `report.md`
  names it among the **Decisions** (*flat field: divided by flat.npy (120 pixels left out)*) and in **Record**
  (the file with its SHA-256); `report.json` has it in `inputs` and in `analysis_record.corrections.flat_field`.
- **Distance from a known peak.** `--known-peak D` sets the distance of a GIWAXS frame from one reflection of known
  spacing D in Å, as **Distance from a known peak** does in Analyze (section 4.2), after the geometry is applied and
  before the incidence angle and roll are measured from the frame. Of the peaks of I(q) within ±15 % of q = 2π/D it
  counts those that change the distance by at most 3 % when the distance came from a calibration (a sample a few mm
  off the calibrant's position moves it by about 1–2 %), or 10 % otherwise. Exactly one such peak sets the distance.
  When other peaks within ±15 % were set aside, *Decisions* names them and a point to check says so (*distance from
  known peak*): if the detector moved further since the calibration, one of them may be the reflection. With two or
  more such peaks, none, or a frame analysed as GISAXS, the distance is kept and the report says why, each peak with
  the distance it would give (*known peak*, exit code 2); after checking that the peak is the reflection you mean,
  `--known-peak-max-change P` allows up to P % (at most 15). *Decisions* gives the old and new distance and the ± from
  the peak position; the peak is marked as the calibration reference in the peak table. A peak mostly out of the
  sample plane without `--critical-angle-deg` is a point to check (*distance from known peak*). With several frames each sets its distance from its own peak: give the spacing
  of a reflection that does not change during the series (substrate, calibrant), never of the film whose spacing you
  measure.
- **Record.** `report.json` names the release, the UTC time, the options as given (the notes too), and every
  input file (the frame's files, the calibration, a mask, a flat field) by path, size and SHA-256; for a model fit also the
  network, the SHA-256 of its weights and the seed. `summary.json` is one object with the release, the time, the
  options and the frame reports (`frames`). Every CSV starts with `#` lines that name the release, the inputs
  with their SHA-256 and the geometry. Skip all initial `#` lines when importing. A linked PONI or mask
  can add more input lines. Column names are plain ASCII with one spelling of the units
  (`qy (A^-1), I, sigma`; `chi (deg)`), so a program that reads in the system's code page reads them. The curve,
  q-map, cake and fit-input files Analyze exports in the window carry the same lines. `report.md` has the section
  **Record** of the window's saved report (section 5.5); it also gives the pixel size and the energy, defines the
  *asymmetry* it prints for the symmetry axis and names the distance disorder σnn/D, as Fitting's Model table
  does. In `report.json`, `geometry` holds the values q was computed with (for GISAXS its beam-centre x is the
  refined symmetry axis), and `calibration` holds the calibration as it was read. A run repeated on the same input
  gives the same files except for the time and the durations. All keys are listed in
  [Physics and Methods, section 14.10](Physics_Manual.md#1410-the-record-of-a-run-without-the-window).
- **Curves as NXcanSAS.** `--curve-format nxcansas` writes the curves against q of each frame as one NXcanSAS file,
  `curves_nxcansas.h5`, instead of their CSVs (as Analyze's **Also as NXcanSAS (.h5)** writes it, section 5.8; the
  I(χ) of the last ring stays `azimuthal_last_ring.csv`, the fit stays `fit_curve.csv`); `--curve-format both`
  writes both; `csv`, the default, writes the CSVs only. `call … --out` takes the option too.
- **Language and time.** `report.md` and `summary.md` are in English. `--language zh` writes only their section
  headings (the `##` lines) in Chinese; the titles, the tables and their column names, the decisions, the
  questions and every other sentence stay English, as do `report.json` and the CSVs. In the window the headings
  follow the program's language. The GISAXS model fit takes from some seconds to a few minutes per frame,
  depending on the number of points, the angles known and the computer, and prints a line as each of its stages
  begins; `--no-fit` leaves it out.

**Worked example (GALAXI GISAXS).** From the source folder, this command analyses the public GALAXI frame with
its calibration and the reported incidence angle of 0.463°:

```sh
python -m tools.gimap_agent auto tests/data/external/gisaxs_galaxi/galaxi_data.tif --calibration tests/data/external/gisaxs_galaxi/galaxi_bornagain.poni --incidence-deg 0.463 --out fig4
```

Open `fig4/galaxi_data/report.md`. *Decisions* gives the fit level (the third: both angles are known) with the
cut's q_z and k_i − k_f. *Needs attention* names what one cut leaves open, the model (**model**) or values that two
solutions of one model place differently or that the cut does not determine (**values**), with the option that settles
it: `--shape sphere|upright-cylinder`. Here it names R (2), *not determined by this cut alone*, and the command exits
with code 2. The BornAgain reference of this frame uses spheres of radius 5.75 nm. Add
`--shape sphere` and run the command again: *Decisions* record *particle shape: spheres, as given*, the fit
reports one population of spheres, R 5.0 nm (in the window *within about 23 %*: its 68 % interval is not calibrated
at this q_z·R), and *Needs attention* names σR/R
at its upper bound (**fit**). The same folder holds:

- `horizontal.csv`, the signed Yoneda cut, and `vertical.csv`, the vertical cut;
- `fit_curve.csv`, the most probable fit against |qᵧ|, the two sides averaged where they overlap; `sigma` is the
  pointwise standard error, and `fit_sigma` includes the correlation between points that share interpolated
  measurements;
- `fit_solutions.csv`, the candidate solutions and their weights. In a run on a Mac with Apple silicon without
  `--shape`, the three most probable solutions are upright cylinders plus spheres with a paracrystal (model
  probability 0.86): the cylinders carry a negligible share of the intensity, the spheres have R = 25.0–26.1 nm and
  D = 380–720 nm (the reference has R = 5.75 nm and D = 53.6 nm). The fourth, spheres with a paracrystal plus spheres
  (0.14), puts the populations at R = 2.7 and 5.3 nm. The window gives the same solutions on the same computer (step 4
  of section 1.3); another computer can find other solutions or put another first (chapter 13, *Physics and Methods*
  8.5);
- `qmap.png` and `report.json`.

Read `fig4/summary.md` or `fig4/summary.json` for the status of each frame. **Exit codes:** 2 when a question
needs your answer — a value is missing (the report names the option that supplies it), a judgment is needed (for
example which GISAXS model), the αi measured on the frame rests on a single feature (*frame estimate of αi*: it
supplied a missing angle, or your angle was kept against it; section 4.1), a calibration was taken from another
folder, or no geometry was found (also when the
only calibration has too little ring support: *Unverified calibration*); 1 when a frame failed (unreadable or damaged
data, an error, a peak search whose calculation broke), even if other frames are open; 0 otherwise. Notes that need
no answer — a calibration that could not be checked against a standard, a peak search left out, a header wavelength
that differs from the calibration's — are in the report and keep exit code 0. A GIWAXS curve with fewer than 12
usable points is still written; its peak search is left out and the report says so (section 5.5). A header that
gives about 1.0 Å together with about 1.0 m (the values of a detector whose beamline has set none) is not compared
with the calibration.

`docs/agents/giwaxs-playbook.md` and `docs/agents/gisaxs-playbook.md` describe its options and exit codes, where
its defaults may not fit your question, and how to check it on a GIWAXS measurement you know
(`tools/eval_giwaxs_agent.py`; put a case built on your own data in `docs/agents/eval/local/`, which Git ignores).

## 11. Labs

The **Labs** pages (sidebar ▸ Labs) are experimental.

### 11.1 2D Prediction

**2D Prediction** analyses a spray run while it is measured, or afterwards: gold spheres sprayed onto a silicon wafer
or onto a film of cellulose nanofibrils, seen in grazing-incidence frames at one or several incidence angles. For
every new frame it says what the gold on the surface looks like and how sure that is, and it ranks the incidence
angles by how much a frame there would tell. The model, its fit and the ranking are in
[Physics and Methods, section 13.4](Physics_Manual.md#134-2d-prediction-spray-runs-labs).

![2D Prediction with the example run analysed](manual_images/en/20_prediction.png)
*The example run after its analysis. Top left: the pattern, measured on the left half and the fitted model on the right one. Top right: the values with their intervals. Bottom: how the chosen value changed over the run (grey lines: pulses), and the incidence angles ranked for the next frame.*

**To start:**

1. Choose the **Substrate**: **Silicon** or **Cellulose film**.
2. Press **Choose Run Folder…**, or drop the folder on the page. It can be the folder the frames are being written
   into, also while it is still empty, or a run that is finished.

Everything else GIMaP finds by itself, and the analysis starts when it has what it needs. Without data of your own,
press **Try the Example Run**: GIMaP makes a simulated run on your computer (36 frames, 44 MB, in its local folder,
section 12) and analyses it.

**What GIMaP looks for** stands in the row under the buttons (✓ found, ! less good, ✕ missing, … looking); point at
an entry for details:

| | What it uses | Without it |
|---|---|---|
| Frames | the CBF, EDF or TIFF frames in the folder itself, in the order of their numbers; with several formats, the one most frames have | it waits for frames |
| Geometry | the only `.poni` file in the folder, otherwise the saved instrument profile that matches the detector and the image size. Each frame's incidence angle comes from its header or its side file (the `.txt` of ALS 7.3.3), otherwise from the profile | a message says what is missing, and **Geometry Calibration…** opens the calibration. The analysis starts by itself once there is a geometry |
| Pulses | the spray log: the newest CSV file with *spray*, *pulse* or *event* in its name and a column of times (`time`, `utc` …) in the folder, otherwise in the folder above. While the run goes on, the log is read again every 2 s | the states have no pulse numbers |
| Bare substrate | the frames that ended before the first pulse, or as many of the first frames as you enter under **Options** | on silicon its scattering is modelled, which is less reliable. A cellulose film needs these frames: a run in progress waits for its first pulse, a finished run says what is missing |
| Network | a trained network for the substrate and the photon energy (**Options ▸ Install a Network…**) | there is no quick estimate and the first fit takes longer |

**View frames…** on the bare-substrate entry lists, in file order, the exposures used as the reference and the first
sample frame, each with the time its exposure ended relative to the first pulse (positive: after the pulse) and where
its time and angle come from.

![Reference exposures and the first sample relative to the first pulse](manual_images/en/20_prediction_reference.png)

**Check timing** means the first pulse cannot be placed between two frames: compare the detector clock and the spray
log, their dates and time zones, and check that the log belongs to this run. A count of bare frames under **Options**
chooses the reference frames; it does not correct the times. In a run in progress the boundary is checked again as
frames arrive, and the reference is chosen once a frame after the pulse is there.

Frames are taken in the order of the numbers in their file names (`img_2` before `img_10`). The frames that ended
before the first pulse are the reference. A frame whose end is known only to the whole second, the second of the
first pulse, may already have been sprayed: it is a sample frame, not a reference. When no reference frame is left,
on silicon the substrate is modelled and the status line says *No reference frame: network estimate skipped*; on a
cellulose film the analysis waits for a count under **Options ▸ First frames that show the bare substrate**.

Take frames of the bare substrate before the first pulse, at the same spot and at **every** incidence angle you may
use. A frame without one at its angle cannot join the others, and only these angles are ranked.

**A run in progress** (its newest frame is less than 2 minutes old) is followed until you press **Stop**. The folder
is looked at five times a second. A frame is read once it is whole: an EDF as soon as it has the size its header
announces, other formats once they are the same at two looks, and, where the other frames have a side file with the
incidence angle, once its own is there. GIMaP stays with the newest frame: frames that arrive meanwhile are passed
over. The status line counts them, and they stay in the folder. Of the frames that were there before, at most 12,
evenly spread, are analysed first; new frames wait for these a few seconds. While a run waits for its first pulse,
GIMaP gets its processes ready with the frames that are there.

**A finished run** uses up to 300 evenly spaced sample frames. The counts at the top separate bare substrate
frames from sample frames. Up to 80 bare frames contribute to the reference. A skipped frame remains on disk.
The number of states counts analysed sample frames, including states without a fit.

**Run as Finished** analyses the folder as a finished run and stops watching it — for a run just copied, whose recent
file times make it look live. **Resume Auto**, or another folder, returns to automatic detection.

![A recently copied run with skipped frames and the option to analyse it as finished](manual_images/en/20_prediction_live.png)

**States.** Each analysed frame gives a *state*: what the sample is at that moment. It joins the frames at the same
angle just before it (**Add up frames over**, 1 s) and the newest frame at each other angle that is not too old (**Use
frames at other angles for**, 5 s), never across a pulse. With a network, the state gets an estimate at once. Then the
model is fitted to the last state before each pulse and, in a run in progress, to the newest state when nothing else
waits. A fit starts from the estimate and from the fit before it; only the first fit without a network has to search
and takes longer. **Fit This State** fits the state shown first, also when **Fit the model to the states** is off. A
new frame waits neither for a fit nor for a ranking. In a finished run the status line counts the fits still to come
(*Fitting state 7: … · 3 more to fit*) and, at the end, says how many states were fitted; the others keep the
network's estimate.

**Which exposures made this image?** The frame count beside the state number lists the state's exposures with their
angle, exposure time and time after the pulse. A frame without a valid exposure time makes the total unknown (1 s is
used for it in the calculation).

![Exposure list with one missing duration](manual_images/en/20_exposures.png)

**The pattern** (top left) is the state's frame at the chosen angle (αi), in q_y and q_z. After a fit you can also
show **Measured and model** (left half measured, right half the model) and the **Residual** (in standard deviations,
red where more was measured and blue where less). Pixels without data, the specular spot and shadows stay empty.
Follow the states with **◂**, **▸**, the arrow keys or a click on the course; **Follow the newest** goes back to the
newest one.

A state opens at the angle of its newest frame; **State αi** names that frame's angle, and **Image** shows the state
at another of its angles (hover for the file names).

**The values** (top right): each with its 68 % interval, drawn as a bar in the model's range. Point at a value to
see what it is; click it to see its course below.

- *Pale*: the data say little about this value. Do not read it.
- *Diamond* beside a fit: the network's estimate. The fit's values are the ones to use.
- **Above the substrate** comes straight from the counts and needs neither a network nor a fit.
- The **gold** amounts are relative while the intensity scale is not calibrated: compare the small with the large
  spheres and follow them through the run, but do not read them as an absolute thickness.
- A warning says when the model misses the frames by more than 10 % beyond the noise (the values are then
  *indications only*), when another solution fits nearly as well, and when a value is at the end of the model's range.

**The next incidence angle** (bottom right). For each angle with frames of the bare substrate, the bar says how many
bits a further frame there would add, with the same exposure as the newest one. One bit halves the uncertainty of one
value. The thin line is how much this differs between the solutions, and *narrows* names the values that gain most.
**Choose** notes the angle you take. **GIMaP does not move anything**: set the angle at the beamline yourself. When a
frame at that angle arrives, the line under the list says so. In a finished run you see the ranking of each fitted
state, without **Choose**.

**The record.** With **Write a record** enabled, each analysis creates `2d_prediction_<date>_<time>/` under `gimap_analysis` in the run's folder.
If you set **Options ▸ Record folder**, the new folder goes directly inside the folder you choose.

- `run.jsonl` has one line for the run (versions, settings, geometry, the network with its SHA-256, the frames of the
  bare substrate, the pixels left out) and one for every state, fit, ranking and choice, with the SHA-256 of each
  frame. The file is updated as the analysis runs. See Physics and Methods, section 14.11.
- `states.csv` is the table of the values, written at the end: each state's fit, or the network's estimate where it
  was not fitted.

**Stop** keeps the results so far; its message counts the sample frames analysed and left, the frames skipped or
unreadable and the fits, and the record says whether the analysis was stopped. **Analyse Again** starts at the first
frame with a new record. After Stop or the end, **Save ▸ Save a Copy of This Record…** copies `run.jsonl` and
`states.csv` to a folder you choose. A new **Record folder** under **Options** takes the running analysis's record
with it, without restarting; when the record cannot be written, **Choose a Folder…** in the message does the same.
**Save** also writes the table so far, the course and the pattern; a saved pattern names its state, angle and source
frames in its title and description.

![Stopping a fit after the last sample frame](manual_images/en/20_prediction_stopped.png)

**SEM Comparison…** opens SEM Particle Analysis (section 9.3) with the sphere sizes of the state shown: the share of
all spheres, by number, in each radius bin of 0.25 nm, from the two log-normal populations. It is a copy, and a later
state does not change it. The two distributions are different quantities: SEM gives the projected-area radius of the
particles in a small field of view, 2D Prediction the spheres of a model from the scattering of the illuminated area.
A difference between them is a result to discuss; it does not show that either is wrong.

**Options:**

| Option | Default | Meaning |
|---|---|---|
| **First frames that show the bare substrate** | From the spray log | or the number of the first frames that show it; this number then counts, not the log |
| **Dry film: thickness**, **Dry film: cellulose** (cellulose film only) | Not known: 200 nm and 70 % | the film before the first pulse, as measured (ellipsometry, X-ray reflectivity): its thickness, and the share of its volume that is cellulose, that is its density over 1.5 g/cm³. How the film's own scattering changes is computed from them. A wrong film makes wrong values, so enter both; the line below the values says which film was used, and whether it was assumed |
| **Add up frames over** | 1 s | limit for both the sum of the exposures and the time between frame ends at one angle; the newest frame is always included |
| **Use frames at other angles for** | 5 s | how much older a frame at another angle may be |
| **Fit the model to the states** | on | off: only the network's estimates; **Fit This State** still works |
| **Mask** | none | an image of the detector (`.npy`, `.edf`, `.tif`, `.msk`) whose non-zero pixels are left out |
| **Write a record**, **Record folder** | on, in the run's folder | see above |
| **Network ▸ Install a Network…** | — | copies a trained network (`.npz`, with its `.json` beside it) into the user data folder (`networks/`) after checking its SHA-256, model version, parameter ranges and cells |

Changing the substrate or an analysis option starts a new analysis; changing the record folder does not. The
substrate, the dry film, the times, the switches and the record folder are kept for the next run; the mask and the
number of bare frames are not.

**What to keep in mind**

- GIMaP comes without a trained network for 2D Prediction at present; until you install one, the first fit of a run
  has no estimate to start from.
- The model knows spheres in two sizes, on the surface or in the cellulose film, as single particles and in fractal
  clusters, dry or under a water film. It does not know rods, wires or layers of stacked particles.
- **Check every fit: it can be wrong without a warning.** In simulated tests on cellulose films, 10 of 12 fits with
  a start close to the truth found the state again, and 3 of 6 without a start; on silicon 6 of 8 and 5 of 6. None of
  the wrong fits was marked: all were below the 10 % limit. Enter the measured dry film, use frames at several angles,
  and compare neighbouring states, the residual and other solutions before you use a value.
- **An interval can be far too narrow** where two values make up for each other: a water film below about 1 nm, and
  the median radius and width of a broad size distribution. There a fit can be off by many intervals at the same
  misfit (*Physics and Methods* 13.4).
- **Enter the dry film as measured.** A wrong one is not marked: told 60 % and 230 nm instead of 70 % and 200 nm, the
  fit still described simulated frames to about 1 %, but only about half of its values were in their intervals.
- **How long it takes** (Apple M1 Pro): Pilatus 2M frames arriving ten a second had their state 0.1 s after each
  was written, and with a network of the released size their estimate after 0.25 s, all within 1 s once GIMaP had
  caught up (about 2.5 s). Ranking four angles took about 5 s. A fit, in the background, takes about 1–1.5 minutes on
  silicon and 5–10 minutes on a cellulose film.
- It has been checked with simulated data only, not against an independent measurement of sprayed films.

### 11.2 Trainset Build

Trainset Build has been removed from GIMaP. Existing training files are not deleted.

### 11.3 Where the networks are

- **2D Prediction**: the networks you installed are in `networks/` of the user data folder. Those for this version
  are trained with `tools/ml2d/` (see its `README.md`).
- **Predict parameters** uses its network in `src/gimap/features/fitting/domain/posterior/data/` (section 6.4).

The 1D Predict `request.json` and `fitting_run_summary.json` identify the network's record by SHA-256 (the record
names the SHA-256 of the weights, checked when they are loaded). The request records the normalized options and the
random-seed policy: Predict parameters uses a fixed seed.

## 12. Output files

**Reading a reported uncertainty.** Reports and result labels round positive uncertainties to two significant digits and estimates to the same decimal place. In a cell table, `8.9335(22) Å` means `8.9335 ± 0.0022 Å`. A measured angle keeps this precision wherever the report repeats it. A nonzero estimate or interval end that would round to zero keeps two significant digits: `3.0e+2 ± 1.1e+4`, not `0.0e+4 ± 1.1e+4`. A zero uncertainty appears as `± 0` or `(0)`. If the uncertainty is unavailable, only the estimate appears. For long table entries, read the numbered notes below the table. Calculations and JSON and CSV exports keep their full precision.

GIMaP keeps your input files intact. Analyze's **Export** and **Send to Fitting** write to **`gimap_analysis/` next to the data** without asking, or to the folder you chose with **Change…** in the Export step; a folder is asked for only when that one cannot be written. Most other exports open a save dialog. On a read-only share, choose a writable folder for XRR CSVs, the Format Converter’s `converted/` output, calibrations and projects.

Open **Help ▸ Open User Data Folder** to find settings and saved runs (section 3.11). The default is `%APPDATA%\GIMaP` on Windows and `~/.config/gimap` elsewhere. Set `GIMAP_HOME` to use another folder.

| Action | Files written | Default location | Record that comes with it |
|---|---|---|---|
| Analyze ▸ Data ▸ **Save raw sum as TIFF…** | `<source>_from<first>_sum<count>.tif` | chosen folder | matching JSON, numbered together on a name clash |
| Analyze ▸ **Combine Detector Positions…** | `<frame>_positions<N>.tif` and `<frame>_positions<N>_sigma.tif` | chosen folder | matching JSON (inputs with SHA-256, shifts, overlap checks, gap guard, pixels covered by each number of frames), numbered together on a name clash; `<frame>_positions<N>.poni` (the calibration of the frame shown) unless a calibration chosen for the data applies to the folder; N counts detector positions |
| Analyze ▸ Data ▸ **Pixel maxima and rates…** ▸ **Save pixel table…** | `pixel_maxima.csv` | chosen folder | source and settings in the CSV |
| Analyze ▸ **Export Curves** (`Ctrl+E`, §5.8) | `<stem>_<curve>.csv` per curve, plus `<stem>_fit_input.dat`, `<stem>_analysis.json` and `<stem>_methods.txt` (the Methods paragraph). Names include `_frameNNNN` for a multi-frame source and `_sumN` for a sum. **Also as NXcanSAS (.h5)** adds `<stem>_nxcansas.h5`. | `gimap_analysis/` beside the data, shown under the button in the Export step; **Change…** picks another, which applies while you stay with data of the same folder. A repeated export goes into a new numbered subfolder (`curves_2`, …). | `<stem>_analysis.json` (settings, geometry with the tilt of a `.poni`, corrections, pixels left out, error model, binning, the ranges each curve has no points in, UTC time of writing) and `#` header lines (`# no points between` names where a curve has no rows: a module gap, a masked range) |
| Analyze plots ▸ **Save ▸ Curves as Data…** | the CSV files of that plot and `_analysis.json` | folder dialog in `gimap_analysis/` | as Export |
| Analyze plots and images ▸ figures (**Plot as Figure…**, **View as Figure…**, **Analyze ▸ Figures ▸ Save Image…** …) | PNG, TIFF, SVG or PDF, light colours | dialog in `gimap_analysis/` | none |
| Analyze ▸ **Save q-Map Data…**, **View Data as CSV…** (also **Analyze ▸ Figures**) | `<stem>_qmap.csv`, `<stem>_cake.csv` | dialog in `gimap_analysis/` | `#` header lines (source, frame, axes) |
| Analyze ▸ Series ▸ **Export** (**Map as CSV Table…**, **Map as Figure…**, **Stages as Table…**, **Selected Frame's Curve as Figure…** / **as Table…**, **Shown Frames as q Maps…**, **Trace as Figure…** / **Trace as Table…**, **Map and Trace as Figure…**, **Peak in the Window as Table…**) | `<series>_<curve>[_<halves>]_map.csv`, `…_map.png`, `…_stages.csv`, `…_trace_<value>.csv` and `….png`, `…_map_trace.png`, `…_peaks.csv`, `…_qmaps.png` with `…_qmaps.json`; the frame picked as `<frame>_<curve>[_<halves>].csv` and `.png` (figures also as TIFF, SVG or PDF) | dialog in `gimap_analysis/` | `#` header lines (curve, halves, frames, cut) and a `.json` of the settings next to each table and to the q maps; none for the other figures |
| Analyze ▸ Series ▸ **Export ▸ Save Results Database…**; Watch ▾ ▸ **Record Every Frame in the Results Database** | `gimap_series.sqlite` (SQLite: every frame's curve as reduced, with its frame, file and time; the skipped files) | dialog in `gimap_analysis/`; while watching, `gimap_analysis/` next to the data | the settings of the map, in the database |
| Analyze ▸ **Fit Peaks in a Window…** ▸ **Save Table…**; ▸ **d Along the Ring…** ▸ **Save Table…** | `<stem>_<curve>_peaks.csv`; `<stem>_peak<k>_d_along_ring.csv`; each with a `.json` beside it | dialog in the last export folder, else beside the data | `#` header lines (source, the cut, the input files with their SHA-256, the geometry, window, model; for d along the ring also the line, the geometry and how far it moves the difference) and the `.json` |
| Analyze ▸ Series ▸ **Export ▸ Timeline as Table…** | `<series>_<curve>[_<halves>]_timeline.csv` | dialog in `gimap_analysis/` | `#` header lines and a `.json` (method, reference frame, jumps) |
| Fitting ▸ In-situ series ▸ **Save ▸ Fits as NXcanSAS…** / **Results Database…** | `series_fits.h5` (points fitted and model of every fitted frame); `gimap_series.sqlite` (every frame's fit) | the folder of the curves; a database found there or up to two folders above | each entry holds the frame's record; the database the fit settings |
| Analyze ▸ **Send to Fitting** | `<stem>_fit_input.dat` (q in Å⁻¹) and `<stem>_fit_input.json`. **Send Both Cuts to Fitting** also writes the vertical cut as `<stem>_fit_input_qz.dat` and `.json`. | The folder Export writes to (`gimap_analysis/` beside the data unless another was chosen), or the writable folder chosen for this session | JSON reduction record and `#` header lines (source, frame, sum, curve and observation) |
| Analyze ▸ **Batch Export…** | Each curve has a `<batch>_<curve>_frames.csv` table (or `.txt`, `.dat`). Its `#` lines, and those of the fit tables, name the GIMaP version, the `<batch>_batch.json` record, the calibration and other files besides the frames with their SHA-256, and the geometry (the first frame's, and where frames differ). Fitting adds `<batch>_peak_fits.csv`, `<batch>_gisaxs_numbers.csv`, `<batch>_model_fits.csv`, `<batch>_window_fits.csv` or `<batch>_orientation_fits.csv` and its trend plot of the same name (`.png`). Optional fitted curves go in `fits/<frame>_<peak, model, window or orientation>_fit.csv`. Other selected outputs use `curves/`, `nxcansas/`, `fit_input/`, `maps/`, `images/` and `frames/`. Frame names keep the zero-based index (`…_frame0003_sum3_…`). | Last batch folder, otherwise `gimap_analysis/` beside the data. The default subfolder uses the frames’ folder name, the filename for a single file, or `batch` for several folders. **Keep Both** creates a new subfolder. | `README.txt` and `<batch>_batch.json` list files written, each frame’s cut and reasons for failed frames. `README.txt` is written last: a folder that has it holds the whole batch. `curves/` also holds an `_analysis.json` per frame. |
| Analyze ▸ **Send Series to Fitting…** | `fit_input/<frame>_fit_input.dat`, `README.txt`, `<batch>_batch.json` | a folder of its own, `<name>_fitting/`, next to any Batch Export of the same data | `README.txt`, batch JSON |
| Analyze ▸ **Export New Frames While Watching** | for each new frame, the curve files of Export (`<stem>_<curve>.csv`, `<stem>_fit_input.dat`, `<stem>_analysis.json`) | `gimap_analysis/` beside each frame. If it is read-only, choose a writable folder once per session. Cancelling disables watched exports and the status line explains why. | `<stem>_analysis.json` and `#` header lines |
| Analyze ▸ **Save Settings…**; Mask step ▸ **Save…**; Regions ▸ **Add ▸ Save Cuts…** | `analyze_settings.json`; `masks.json` or a mask image (section 5.2); `cuts.json` | dialog in `gimap_analysis/` | JSON recipes are self-describing. Mask images have a companion `<filename>.json`. |
| **Preview peak CSV without paths…** ▸ **Save CSV only** | `peaks_share.csv`, then `peaks_share_2.csv`, … | folder shown below the preview | peak measurements, warnings and software version only, no report |
| Run Automatic Analysis ▸ Peaks ▸ **Save Peak Table…** | `<stem>_peaks.csv` | the folder proposed by the save dialog | source, settings and phase assignment in the CSV header |
| Run Automatic Analysis ▸ **Save Report…** | `.html` (with pictures), `.md`, or a replayable `.json` for a completed run | Last save folder used this session for frames from the same folder. Otherwise, Export’s folder: `gimap_analysis/` next to the data (made when missing) or the folder chosen in the Export step. | select JSON for replay |
| Process with AI ▸ **Save Report…** | `<stem>_ai_report.html` + `<stem>_ai_report.json` | Last save folder used this session for frames from the same folder. Otherwise, an existing `gimap_analysis/` or the frame’s folder. | the JSON |
| Process with AI (automatic) | a record of every run; missing analyses | user data folder: `assistant_runs/`, `assistant_feature_requests.jsonl` | — |
| Process with AI, when the AI exports | the curves as Export, and `<stem>_assistant.json` | `gimap_analysis/` next to the data | `<stem>_analysis.json`, `<stem>_assistant.json` |
| Fitting ▸ Single analysis ▸ **Save ▸ Save Curve and Parameters…** | `<curve>_fit.csv` (or NXcanSAS `<curve>_fit.h5`) + `<curve>_fit.json` (written as a pair; `<curve>_fit_2…` when the folder already has them); after a Refine or Search also `<curve>_fit_methods.txt` (the paragraphs of Copy Methods Text, in English and then in Chinese) | the folder saved to last, else the folder a curve was last opened from, else the curve's folder | the JSON (model, method, range, left-out points; every solution of Predict parameters) |
| Fitting ▸ Single analysis ▸ **Save ▸ Solutions…** (**Export Solutions…**) | `<curve>_solutions.csv` + `<curve>_solutions.json` (written as a pair) + `<curve>_solutions_curves.csv` | as Save Curve and Parameters | the JSON (the fit record with every solution, its values and intervals) |
| Fitting ▸ **Save ▸ Plot…**, **Save ▸ Model…** | `<curve>_fit.png` / `.svg` / `.pdf` (suffix follows the state, e.g. `_trial`, `_stale`); `<curve>_model.json` (without a curve, `fit_model.json`) | as above | model preset and its state at save time |
| Fitting ▸ Batch / In-situ series ▸ **Save ▸ Table of Every Frame…** | `series_fit.csv` + `series_fit.json` | the series folder | the JSON (`gimap_series_fit_v2`: start model, halves and where they came from, every frame's state and reason; for detector frames Analyze's settings) |
| Fitting ▸ Batch / In-situ series ▸ **Save ▸ Series report…** | `series_fit.md` | series folder | Methods and Results paragraphs, frame decisions, probabilities and run settings |
| Fitting ▸ Batch / In-situ series ▸ **Trend Plot…**, **Selected Frame's Plot…** | `series_trend_<value>.png` uses the table column name, e.g. `series_trend_chi2_reduced.png`. The paired radius and spacing trend for particle 1 uses `series_trend_1_R_D_nm.png`. `series_frame_<NNNNN>.png` uses a five-digit frame number starting at 1. TIFF, SVG and PDF are also available (one-column figures, section 3.4). Before fitting, the defaults are `series_trend.png` and `series_frame.png`. | the series folder | none (the title in the picture names the value or frame) |
| **Tools ▸ 1D Predict — Fit Many Curves…** | a run folder: `request.json`, `batch_summary.json` …, a subfolder per curve with `solutions.json`, `fitting_curves.csv` … | `AI_Fitting_Output/v5_<date>_<time>_<µs>/` in the GIMaP user data folder; never removed automatically | `request.json` |
| Compare ▸ **Export Results ▸ Table of Every Series… / Table of Every Frame…** | `compare_series.csv` / `compare_frames.csv` + `.json` | the previous Compare export folder in this window, then the first file series’ folder, last import folder or home folder | `#` header lines and the JSON |
| Compare ▸ **Export Results ▸ Change Plot… / Paths Plot… / End States Plot…** | `compare_*.png` or `.svg` | as above | end states only — comparison mode, axis, range and end frame numbers in image metadata |
| Sputter ▸ **Analyze** (section 8.1) | a folder per request: `analysis.json` (status, model family, steps, the files, the numerical mode), the package's `REPORT.md`, `report.png`, `report.csv`, `windows.csv`, `summary.json`, `evolution.png`, `patterns.png` and step logs, and `main/` with `main.json` and one `w_<t>.npz` + `w_<t>.png` per time window (the measured image and the model image of every solution) | the scan's folder in the user data folder (or **More options ▸ Save results in**): `sputter/<scan>-<code>/iampred-<code>/`; the same request to the same package shows the result it has. The frames as the package read them are kept in GIMaP's local folder (`%LOCALAPPDATA%\GIMaP\sputter_client\` on Windows, `~/Library/Caches/GIMaP/sputter_client/` on macOS), at most 5 GB by default (**Details ▸ Storage**); the steps' details are in the result's `trace/` | `gimap_request.json` (the request, the label of the imported scan, the package and its version, the Python, the command) |
| Sputter ▸ **Export All…** | the package's figures and tables of the scan (`evolution`, `patterns`, `solution.csv`, `all_solutions.csv`), and `on_demand.csv` for the times analysed on demand | `<scan>_export` in the folder you choose; exporting the same scan there again replaces its files | README, `METHODS.md`; in `on_demand.csv` the SHA-256 of the scan's record and of the on-demand record |
| Sputter ▸ another **Solution shown** on the main screen | `choices.json`: the solution chosen per time window, where it is not the default | the result's `main/`; when it cannot be written, the user data folder: `sputter_client/choices/` | the file itself (result folder, GIMaP version, time) |
| Sputter ▸ **Compare…** ▸ **Export…** (section 8.1) | `compare_curves.csv` (every quantity of every ticked result against the nominal deposit or the time), `compare_growth.csv` (the growth table), `compare.png` (300 dpi) and `compare.pdf` | a folder you choose (starts beside the first result) | `#` header lines: every result's folder, scan, metal, substrate, model family and mode, and where the values come from |
| XRR Series Extractor ▸ **Export CSV…** | `<source>_xrr.csv` + `.json` | next to the source file; for a folder chosen with **Folder…**, inside it, named after it | the JSON (every value that determines qz and its origin; `center_convention`; `source_layout` with every file read) |
| Format Converter | converted frames: `<source>.<ext>` for a single-frame source; for a multi-frame source by default `<source>_<frame counted from 1, 6 digits>.<ext>`; `_001` … added on a name collision; or one `converted_images.h5` (`converted_images_001.h5` … when it exists) | `converted/` next to the first input | `conversion_report.json`, `conversion_metadata.json` (matching suffixes on repeats, or one JSON per frame) |
| SEM Particle Analysis ▸ **Export SEM results…** | the files of section 9.3 | a new `SEM_analysis_<date>_<time>/` in the folder you choose; never overwrites | `sem_analysis.json`; `#` header line in the CSVs |
| 2D Prediction (automatic when recording, section 11.1) | `2d_prediction_<date>_<time>/` with `run.jsonl` and, at the end, `states.csv`; never overwrites | `gimap_analysis/` in the run's folder, or the **Record folder** set under **Options** | `run.jsonl` |
| 2D Prediction ▸ **Save** | the values as `<run>_values.csv`, the course and the pattern as PNG, TIFF, SVG or PDF | a file you choose (starts in the record's folder) | `#` header lines in the CSV |
| 2D Prediction ▸ **Try the Example Run** | the simulated run: `example_runs/spray_on_silicon/` (44 MB; safe to delete, made again when needed) | GIMaP's local folder (Windows `%LOCALAPPDATA%\GIMaP`) | `example.json` (says that it is simulated) |
| 2D Prediction ▸ **Options ▸ Install a Network…** | `<network>.npz` + `.json` | user data folder: `networks/` | the JSON (SHA-256 of the network, how it was trained) |
| Geometry Calibration ▸ **Export .poni…** | `<image>.gimap-calibration.poni` | beside the standard image by default | pyFAI geometry and wavelength, with pyFAI's generic detector (its pixel sizes and frame shape); the detector model, the 1σ of distance, beam centre and tilt, and the source of the energy in comments |
| Geometry Calibration ▸ **Export Calibration…** | `<image>.gimap-calibration.json` | next to the calibrant image | the file (beam centre counted from pixel centres at 0, 0.5 px lower than the windows show; `metadata.center_convention`) |
| Geometry Calibration ▸ **Apply** | the instrument profile | user data folder: `instrument_profiles.json` | — |
| **Tools ▸ Settings… ▸ Assistant** ▸ **API key** ▸ **Save** | API credential for the selected provider. **Remove** deletes it. | OS credential store when available, otherwise `claude_api_key.txt` or `assistant_provider_keys.json` in plain text in the user data folder | section 10.1 |
| **File ▸ Save Project** | `<name>.gimap`; `<name>.<generation>.compare.npz` when Compare holds embedded arrays | next to the first frame | the project (data referenced by path); move the current `compare.arrays_file` with it (section 3.8). The project holds the Sputter form and references its result folder; the result files stay in that folder |
| **File ▸ Fitting Parameters ▸ Save As…** | `gimap_parameters.json` | save dialog in the current working folder | — |
| Errors (automatic) | `logs/errors.log` (moved to `errors.old.log` above 2 MB) | user data folder | — |
| **Help ▸ Example Data** | the example's frame with its `.poni` (and mask), and `SOURCE_AND_LICENCE.md` | a folder you choose, by default `Documents/GIMaP examples/<example>/`; files already there are kept | `SOURCE_AND_LICENCE.md` (source and licence of the data) |
| `tools/gimap_agent.py` | Each frame folder contains `report.md`, `report.json`, a q map, curves and fit tables. CSV `#` headers give the release, input SHA-256 digests and geometry. Module files share one folder per scan. `--series` uses `<name>_series/`. Same-name frames from different folders use `<name>_<folder>/`. Top-level `summary.md` links each report, with `summary.json` alongside. | `--out`, otherwise `assistant_runs/cli/<time>/` in the user data folder. To reuse a folder containing an earlier summary, specify `--overwrite`. | `report.json` records the release, UTC time, original options, each input’s path, size and SHA-256, mask or absence of one, and Analyze’s frame record. Fits also record network, weight SHA-256 and seed. |

**Which release wrote a file.** Look for `software_version`, for example `GIMaP v0.2.0`, in the following records.

- Analyze writes it in `_analysis.json`, the settings file and the JSON beside series and stages tables.
- Batch Export and Send Series to Fitting write it in `<batch>_batch.json`. Their `README.txt` says *Written by GIMaP v…*.
- Fitting writes it in `<curve>_fit.json` and `series_fit.json`. Compare, Geometry Calibration, the XRR Series Extractor, SEM Particle Analysis, 2D Prediction and the Format Converter also record it.

In Analyze records, `software_version` gives the release and `software` gives `GIMaP Analyze 1`, the name
of the record format. The records of Sputter, the AI assistant, `tools/gimap_agent.py` (`report.json`,
`summary.json` and the `#` lines of its CSV tables) and 1D Predict's run folders name it too; records written by
earlier versions may not ([Physics and Methods, section 14.5](Physics_Manual.md#145-version-of-the-software)).

**Reproduce a reduction or fit.** Choose **File ▸ Reproduce from Record…** or **Analyze ▸ Tools ▸ Reproduce from Record…**. Select the record for your result, then choose an output folder.

- For one frame, use `<stem>_analysis.json`. For Batch Export, use `<batch>_batch.json`.
- For a Series map or the selected frame’s profile, use the JSON beside its CSV table.
- For Fitting, use the fit or solutions JSON saved with the result.
- For **1D Predict — Fit Many Curves**, use `fitting_run_summary.json` for the run or `solutions.json` for one fitted half.

You can also reproduce a reduction from a terminal.

```text
gimap reproduce example_analysis.json --out check
```

For a completed automatic analysis, select its exported JSON or run `gimap reproduce report.json --out check`. GIMaP reads the original frames, repeats the angle measurements and reduction, then uses the recorded settings for structural analysis. If the run used `--assume-fibre-normal`, replay uses that assumption when measuring sample roll.

With phase CIFs, replay compares GIWAXS phase assignments, orientation verdicts and parameters, and cell refinement results. It includes the reason for withholding a cell. For GISAXS fits, it compares each solution and its probability or BIC weight. Read `reproduced_report.json` for the new values and `comparison.json` for the differences by section.

Use a fresh destination for each comparison. Without `--out`, the command creates `<record stem>_reproduced/` beside the JSON. This folder holds the recalculated CSV columns and `comparison.json`. Batch results use numbered subfolders. A batch replay compares what the batch wrote: the tables column by column, and the curve files, curves for Fitting and fits of each frame where they were written. A frame that appears only in the tables shows `in_tables` in its subfolder's result.

**identical** means every numerical column matches bit for bit, including recorded uncertainties and pixel counts. For **different** results, check the largest relative difference in each column. The exit code is 0 for identical values, 2 for a difference and 1 for an error.

`comparison.json` names the original and the current numerical environment where the record has it, and the
completion notice says when they differ (for example another SciPy version). Check the per-column differences and,
where possible, replay in the original environment.

Keep the input files with the record. Relative paths start in the record’s folder. If an input has moved, place an identical copy with its original filename beside the JSON. Replay verifies the SHA-256 and lists the paths and digests it used under `relocated_inputs` in `comparison.json`. For inputs with the same filename, keep separate folders. Update their paths in a copy of the JSON and retain the original digests.

The reduction record includes frame indices and sums, the geometry and instrument profile, and mask edits in order with their source files and final bitmaps. It also records dark, background and flat-field settings, intensity corrections, normalisation, cuts, bins and the error model. A manual fit records fitted points, starting model and solver settings. Predict parameters records the network, sampling settings and seed. To check bitwise agreement, use the same software and numerical environment. The record gives the GIMaP version and, when available, the source commit; for a source copy whose code differs from that commit, `local_changes: true` stands beside it.

**Reading `<stem>_analysis.json`.**

- `created` gives the UTC time the record was written (ISO 8601).
- `error_model` gives the source of each point’s σ. `poisson` applies to photon counts and `scaled_poisson` to counts with GIWAXS intensity corrections. `pixel_scatter` applies to processed values, such as dark- or background-subtracted data or pixels filled from the mirror side.
- `binning` gives the GIWAXS radial bin count, q range and bin width. It also gives the rule for joining sparse bins and the final I(q) point count. GISAXS gives one point per detector column or row.
- In `geometry`, `rot1_rad`, `rot2_rad` and `rot3_rad` are pyFAI detector rotations. All three are zero for a detector perpendicular to the beam (section 4.2). Geometry includes tilt, so `dropped_tilt_deg`, `flat_detector_q_error_max` and the other `flat_detector_…` and `dropped_…` fields are `null`.
- The instrument profile’s `source` identifies who chose the geometry. Run Automatic Analysis and `tools/gimap_agent.py` write `automatic analysis: <file>`. Process with AI writes `assistant: <file>` followed by the provider and model. Profiles saved before 0.2.0 use `assistant:` for both workflows. [Physics and Methods, section 14.2](Physics_Manual.md#142-the-record-stem_analysisjson)

**Replacing files.** A single-file save dialog asks before replacing the selected file. It replaces the companion record (such as a `.json`) without another prompt.

- If a manual curve file would collide or the folder contains an automatic report or peak table (section 5.8), the whole set goes into a new numbered folder such as `curves_2`. This also applies to **Curves as Data…** (section 5.8).
- Send to Fitting, watched exports and AI exports can replace same-name files in the destination folder.
- The Format Converter keeps existing reports and combined metadata. It adds the same unused suffix, such as `_001`, to the new pair.
- Batch Export and Send Series to Fitting ask what to do with an earlier export of the same data. Choose **Replace**, **Keep Both in a New Subfolder** or **Cancel** (section 5.7).
- The Format Converter protects converted images (it adds
`_001` … or stops), and SEM Particle Analysis and the records of 2D Prediction never overwrite results. Sputter
writes the tables of a result folder again when you change the rate, t0 or end or add refined windows.

**Text files.** Read CSV, TXT, DAT, Fitting curves and `README.txt` as UTF-8 without a byte-order mark. GIMaP writes ASCII symbols (`1/A`, `deg`, `2theta`, `alpha_i`, `chi`, `sigma`, `+/-`) and preserves file names, frame names and paths in exports and JSON records. In a script, use `encoding="utf-8"`, for example `numpy.loadtxt(path, encoding="utf-8")`. Double-clicking a CSV in Excel can garble non-ASCII names. The numbers keep their values.

**In the user data folder.** Besides the files of the table, GIMaP keeps there `settings.json` (the settings
and what the pages remember, section 3.9), `instrument_profiles.json`, `session.json`, `model_parameters.json`
(Fitting's model), `last_analyze_setup.json` and `logs/`; the AI assistant's `assistant_runs/`,
`assistant_feature_requests.jsonl` and any file-based API keys (section 10.1); and Sputter's result folders in
`sputter/`, which are never removed. Delete old
result folders yourself, or choose **More options ▸ Save results in** on a data disk for long scans. The frames Sputter ▸
Analyze imports are in the local folder `%LOCALAPPDATA%\GIMaP\sputter_client` (macOS
`~/Library/Caches/GIMaP/sputter_client`, Linux `~/.cache/gimap/sputter_client`), kept under a limit (**Details ▸
Storage**, default 5 GB); those an older GIMaP kept in `sputter_client/` of the user data folder are still used, and
Storage lists and removes them. Outside
that folder, `Start_GIMaP.bat` keeps Matplotlib's font cache in `%LOCALAPPDATA%\GIMaP\matplotlib`.

**The Windows package.** In the ZIP, `licenses\` holds the component licences and `licenses\README.txt` lists them. The ZIP also includes `THIRD_PARTY_NOTICES.md` (**Help ▸ Third-party Notices**) and `LICENSE`. The release page lists the SHA-256 for each download in `SHA256SUMS.txt`. Check a file with `Get-FileHash -Algorithm SHA256 <file>` in PowerShell, or check the files you downloaded with `sha256sum -c --ignore-missing SHA256SUMS.txt`.

## 13. Known limitations

These are the limitations of version 0.2.0. For the assumptions of each method, see [Physics and Methods, chapter 15](Physics_Manual.md#15-what-gimap-does-not-model).

### 13.1 Calibration, frames and corrections

| Limitation | What to do |
|---|---|
| **Signed directions differ between pyFAI versions.** | For reversed detector axes (PONI orientations 1, 2 and 4), check the coordinate convention before comparing signed maps. GIMaP agrees with pyFAI 2026.9.0. The sign of a transverse component can differ from 2025.3.0 even when radial q agrees. See *Physics and Methods* §3.6. |
| **An automatic calibration match can come from another experiment.** An instrument profile matches by detector and frame size only. | Check the reported file and the distance in **Geometry**; a calibration from another experiment's folder is used only after you confirm it (§4.1). Supply the right calibration directly or in the notes and remove a wrong profile with **Geometry…** ▸ **Delete profile** (§4.2). |
| **Calibration 1σ depends on the parameter and the matched rings.** | Check the ring overlays for a shared shift. Even with several rings, 1σ can be too small for beam x and rot1 (Physics and Methods §3.3). |
| **Powder rings leave rot3 undetermined and constrain tilt weakly at SAXS distances.** | Use a wide-angle standard for rot1 and rot2. Check rot3 against a GISAXS ridge and the horizon in **Geometry ▸ Check rot3**. |
| **GIMaP reads flat-detector `.poni` orientations 1–4.** | Load the frame in the same row and column order as the calibration (§4.2). |
| **NeXus/HDF5 files written outside the Lambda server are read in their stored orientation.** A mask or geometry made for another orientation does not line up. | Check the beam centre and mask alignment and recalibrate if needed (§5.1). |
| **Flat-field errors treat the measured flat mean as fixed.** | Supply a uniform exposure in counts or ADU to estimate Poisson noise. Account for shared uncertainty when comparing curves that use the same flat (§5.2). |
| **GIMaP subtracts dark and background in frame units before normalisation**, so a background measured with another exposure or flux needs its scale; the Mask step asks when the headers give another ratio. | Set **Scale** and **Dark scale** from the exposure or monitor ratio of the sample to each reference (**Auto** beside **Scale** does it for the background in every frame). Enter the sample transmission and thickness (§5.2). |
| **A frame may give an ambiguous incidence angle.** A single feature (a compact diffraction spot on the specular axis, a spot at the edge of a beamstop shadow) can carry almost all the weight of the frame estimate. | Check the direct-beam calibration and the estimates from the shadow edge, specular spot and Yoneda band (**Review αi**). One feature alone does not replace a reference angle; compare its value with the logbook before **Use frame αi**. If a feature is missing or ambiguous, use a known reference and **Keep entered αi**. |

### 13.2 Analyze

| Limitation | What to do |
|---|---|
| **At ψ = 0 the automatic Yoneda search and horizontal cut average detector rows.** | Analyze warns if the horizon varies by more than half a row across the frame. Add a horizontal band in q for a constant exit angle. |
| **Kinematic q omits film refraction.** | Near or below the film's critical angle αc, q_z shifts by about k·sin αi, and by up to k·sin αc more next to the Yoneda band; a reflected-beam ring can remain after a transmitted-channel correction. Check the reported q axis, apply the film critical angle if known, and quote geometry uncertainty separately from peak-fit errors. |
| **Run Automatic Analysis (GIWAXS) fits at most 12 candidate peaks.** | The peak table, sectors, rings and series hints use the most prominent candidates. The line under the peak table gives the total; **Fit the 24 Most Prominent** there fits more, as do `tools/gimap_agent.py auto … --max-peaks N` (§10.7) and `find_peaks` with `max_peaks` from the AI. |
| **On a q-box cut along qz or q∥ more than 15° from \|q\|, Fit Peaks in a Window gives no sizes; nearer \|q\|, a wide box makes them too small.** Across \|q\| the width of the arc of a ring is not a crystallite size; a ring sloping across the box widens its peak (section 5.4). | Fit the peak on **q box I(q)** for d and L; quote 2π/\|qz\| or 2π/\|q∥\| only as the spacing along that axis; narrow the box across the cut until the tooltip no longer says the slope widens it. |
| **A q-scale error can mimic lattice strain.** | Check the calibrant and sample distance before interpreting strain. Cell errors assume the calibration and chosen indices, so compare the measured ring sequence with those indices and inspect peak residuals (§5.9). |
| **The film transmission model misses asymmetric ring shadows.** | Measure incidence and roll, compare signed sectors and check the q window on the frame. Use the size and χ of the largest residual to judge whether the fit supports reporting an oriented fraction (§5.9). |
| **Mirror filling needs a measured partner and leaves the missing wedge empty.** | For the Hermans factor f, check f_iso, the assumptions at both systematic limits and the pole fit (§5.9). A hidden peak stronger than the edge band can put f outside that range. |
| **Series maps store x and I without σ.** | Read timeline χ² as a distance scaled by each column’s frame-to-frame noise (§5.6). For pointwise σ, use Batch Export ▸ Each frame: its curves, with error bars. |
| **Quitting during Batch Export skips the batch summary.** | Completed frame files stay. End the batch with **Stop** to write the batch tables, `README.txt` and the JSON record; after a forced exit, export again into a new subfolder. |

### 13.3 Fitting, Predict parameters and Compare

| Limitation | What to do |
|---|---|
| **Cancel waits for the current Compare or Fitting read.** | Press Cancel or Stop once. When the read finishes, GIMaP discards the unfinished import or skips the frame fit and keeps completed results (§§6.5, 7.2). |
| **Curve import cannot identify three headerless columns or read interleaved errors.** | Choose `q I [sigma]` or `q I1 I2 …` in **Import Curves…** (§6.1). Split `q I1 sigma1 I2 sigma2` into one `q I sigma` file per curve. |
| **A fixed import cannot watch for new files or columns.** | Import again to change the selection, or use folder mode to watch single-curve files (§6.1). |
| **Broad sizes, roughness or a low-q rise can favour the wrong particle shape.** | From the cut alone, Run Automatic Analysis and Batch Export try one or two populations of spheres or upright cylinders (Gaussian sizes by number, local monodisperse approximation, §5.5). To test a known composition, including random cylinders, choose **The particles in Model** in **Fitting**, run Predict parameters, refine and check the residuals. |
| **A side peak can appear without particle interference.** | Report 2π/q\* as a characteristic length. Use independent evidence to establish particle spacing. [Physics and Methods, section 8.5](Physics_Manual.md#85-the-model-fit-and-how-the-solution-is-chosen) |
| **Core–shell spheres, hemispheroids, lying cylinders and two interference models need a manual fit.** | In Model, select core–shell spheres (q_z = 0), hemispheroids, lying cylinders, the 2D hexagonal paracrystal (infinite domains) or Percus–Yevick hard spheres (a 3D liquid of spheres; for a single layer of particles on the substrate an approximation). Run Refine or Search from known values or a Predict solution with spheres. [Physics and Methods, section 9.14](Physics_Manual.md#914-models-for-manual-fitting) |
| **Intensity weighting and random cylinders slow the fit.** | Allow tens of seconds for **Search the ranges** with *Gaussian, by intensity* and up to minutes for random cylinders. Narrow the R, h and σR/R ranges, set **Sizes** to *Gaussian, by number* if appropriate, or start **Refine** close to the curve. |
| **Vertical cuts support spheres, upright cylinders, hemispheroids and lying cylinders only.** | Take the vertical cut beside the specular rod and use horizontal cuts for random cylinders and core–shell spheres. Fitting ▸ Fit Several Curves Together uses the columns’ q∥, omits q resolution and the rod, and fits each cut’s population scales separately (§6.6). |
| **Joint refinement can converge at an incorrect cylinder height.** | Different starting values or SciPy builds can lead to different local minima, even on the same computer. Inspect the vertical fit, compare both ranges and repeat with **Search the ranges, then refine** (section 6.6). An unstable height can have a small reported fit error. |
| **Correlated radii and heights can bias cylinder heights in both fit ranges.** | The joint fit assumes a dilute layer with independent radii and heights. Compare heights from the two ranges and check the vertical cut’s reduced χ² (§6.6). |
| **The material table covers the substrates Si, SiO₂, plate glass, Au and Kapton and the polymer films polystyrene, PMMA and cellulose (at bulk density), from 4.9 to 30 keV.** | Enter δ and β for other substrates (sapphire, ITO, FTO) and for a porous film. At level 4 (smooth interfaces, particles in air), enter the film's thickness under **Top layer** and choose it under **Layer material** (or enter its δ and β) (§6.4). |
| **Particles inside a layer: spheres and upright cylinders on horizontal cuts only; the depth is given, not fitted.** | For other shapes, a vertical cut or **1D Predict — Fit Many Curves…**, set **Particles** to *On the top surface*. Give the depth from the sample's preparation: one horizontal cut hardly fixes it (§6.4). |
| **A posterior check can miss a distant solution.** | Compare Predict’s other solutions even when both MCMC ensembles agree (§6.2). Allow hours for a check with random cylinders. |
| **Predict results can differ between computers.** Another processor, operating system or NumPy/SciPy build changes the last digits. On a cut with several solutions of nearly the same probability this can change which solution comes first and whether the compositions are compared by evidence or by BIC; rarely, two runs on the same computer differ in that way. | Keep the cut and settings, record the operating system and the Python, NumPy and SciPy versions, and reproduce a result on the same kind of computer. |
| **Surface reflection affects sphere radii above q₊R ≈ 1.7.** | Without both incidence and exit angles, Predict uses the Born term at the cut’s q_z or the effective interface. Give both angles above this threshold (R ≈ 3 nm at α_i = 0.4°, 12 keV) and use level 4 (four-term DWBA) for a known substrate. [Physics and Methods, section 9.13](Physics_Manual.md#913-predict-parameters) |
| **Weak reflection leaves the sphere radius ambiguous.** | With both angles and an unknown substrate, a smaller sphere with a larger \|r\| can give the same two-path fit. Far above the critical angle, compare `refl_amp` in Model with the substrate value and fix it to that value before refining if they differ substantially. |
| **A joint search is sensitive to the numerical environment, even on the same computer.** Small changes in a calculated intensity can change the search path and the effective degrees of freedom. | Keep the original result. Compare the sizes, residuals and parameter uncertainties of both fits, and the per-column differences in `comparison.json` (§12). |

### 13.4 Tools

| Limitation | What to do |
|---|---|
| **XRR exports raw intensities.** | Check the ROI and valid-pixel counts because XRR skips Analyze masks and bad-pixel detection. Apply monitor, footprint, background, resolution and θ-offset corrections to the exported curve as needed (§9.2). |
| **Format Converter does not read EDF.** | Use **Analyze ▸ Batch Export ▸ Converted detector frames**. |
| **A TIFF that GIMaP writes holds values that are not whole numbers as 32-bit float** (about 7 significant digits). Whole-number data, a floating-point sum of counts included, are written in an integer type that holds them (uint32 or int32); whole numbers that no 32-bit integer type holds, and values beyond the float32 range, are written as float64, which some programs do not open, and the completion message says so. In Format Converter, **Save as 32-bit float** rounds counts above 16,777,216. | For full double precision, use HDF5 or NumPy; for exact counts in Format Converter, keep the stored data type (§9.1). |
| **In uint16 TIFF or CBF, missing pixels read back as valid 65535 values.** | In Format Converter, keep the stored data type (the default) or write HDF5 to preserve gaps and bad pixels (§9.1). |
| **SEM extraction needs a scale for each image.** | Enter the known nm per pixel or calibrate from a scale bar of known length. |
| **SEM sizes depend on segmentation.** | Check every outline and prefer a model trained on SEM images. The default StarDist weights were trained on cell nuclei. |
| **Reproduce from Record needs a record with a reproduction recipe** (its `reproduction` block). | For a record without one, export a fresh record from the original inputs and settings (§12). |
| **Without a supported credential store, saved API keys are plain text.** | Anyone who can read your user data folder can read the keys. On a shared computer, use the provider’s environment variable or **Remove** the saved key after use (§10.1). |

### 13.5 Labs ▸ 2D Prediction

| Limitation | What to do |
|---|---|
| **2D Prediction: a fit can be wrong without a warning.** In simulated tests 2 of 12 fits on cellulose films with a start close to the truth ended at a wrong state, and 2 of 8 on silicon, all below the 10 % limit (*Physics and Methods* 13.4). | Enter the measured dry film, use frames at several angles, and compare neighbouring states, the residual and other solutions before you use a value. |
| **2D Prediction on cellulose films needs the dry film as measured.** Without it 200 nm and 70 % are assumed (the page says so); a wrong film makes wrong values without a warning. | Enter the thickness (ellipsometry, X-ray reflectivity) and the cellulose share under **Options**. |
| **2D Prediction intervals can be too narrow even for a good fit.** The 68 % interval describes uncertainty within the model and can miss the true radius. | Compare with independent size measurements such as SEM and check the residuals at several angles (§11.1). |
| **2D Prediction comes without a trained network.** | Fits work without one; the first fit of a run searches and takes longer. Networks are trained with `tools/ml2d` and installed under **Options** (§11.1). |
| **2D Prediction models gold spheres only and has been checked with simulated data only.** Rods, wires and stacked layers are not in the model; the gold amounts are relative while the intensity scale is not calibrated. | Judge a fit by its model error and residual, and compare with SEM where you can (§11.1). |
| **2D Prediction reads folders of CBF, EDF and TIFF frames, not NeXus/HDF5 series.** | Convert a series with the Format Converter (§9.1). |

### 13.6 Sputter

| Limitation | What to do |
|---|---|
| **Sputter ▸ Analyze reads Cu with networks trained for Cu on two polymer films (a homopolymer and a block copolymer)**. | For Cu on another substrate, choose **Polymer** for a polymer film and compare the model image with the measured one before using the values. |
| **Sputter draws and reports no metal inside a polymer film.** The model has no metal that went into the polymer. For Cu on polymer films two forms were tested — clusters buried below the film, also in the whole-scan fit, and a Cu/polymer composite layer with Cu domains — and the data resolve neither; Ag on polymer films was not tested. Why these measurements cannot tell: the incidence angle (0.4°) is above the critical angles of the metal, the polymer and Si, so the beam goes through the whole film and the image holds no depth selection; clusters smaller than about 1.5 nm and dissolved atoms scatter almost evenly over the measured q_y range; the polymer films have no lateral structure of their own that metal in one of their phases could make stronger; and metal missing against the quartz balance cannot be told from an error of the balance or of the intensity scale. A line under the **Real Space** views and the last section of the report (*What the model does not describe*) say so. | Do not read the missing metal in the picture as no metal: GISAXS here cannot tell. Use a depth-resolved measurement for it: GISAXS at several incidence angles around the critical angles of the polymer and the metal, XRR or neutron reflectivity, or cross-section microscopy (TEM with EDX). |
| **Sputter can miss the thickness fringes of a continuous film on a polymer** — the horizontal stripes along the exit angle once the film has formed. Refine and Full start the film windows from a dense film with the film-density fluctuation on and keep only the metal amount and the film thickness from decreasing, which matches them on the tested scans; a window whose joint solution does not take that film, and a result of Quick (no joint fit), can miss them and then has part of its fit deviation from them. | Take the film thickness from the fringes themselves (the report's film thickness is read from them); in the film stage read the model's base layer as its closest description, not as a measurement, and compare the model image with the measured one (**Patterns**, a line drawn on the images). |
| **Sputter ▸ Analyze away from 12 keV: the any-energy networks were checked on simulated scans, not on measured ones.** Every system has a network trained at one wavelength (0.105 nm for Cu, 12 keV for the others) and αi 0.40°, and an any-energy network trained at 8–15 keV and αi 0.25–0.55°. Within 5 % of the one-wavelength network's wavelength (for Au: at 12 keV only) the package runs that network, the other networks of the same kind and, where the optical constants are the same, the any-energy network, and shows the one that fits best. Elsewhere in 8–15 keV it analyses the scan with the any-energy network at its own energy. On simulated scans at 10 and 14 keV the any-energy networks come closer to the true values than the one-wavelength networks; they are not checked on measured scans at other energies or from other beamlines. On TiO₂ neither network fits every measured scan best: at 12 keV both run and the better one is shown, away from 12 keV only the any-energy network is available. Outside 8–15 keV the package computes the optical constants at the scan's own energy from its table (4–30 keV), the networks give only the starting solutions, and **Auto** picks **Refine**; the result is the joint fit's. A photon energy outside 4–30 keV is refused when the scan is imported, with the reason. A scan analysed by an any-energy network at an αi outside 0.25–0.55° gets a warning in the log of the network step under **Details**. | Away from 12 keV (Cu: 0.105 nm) judge the result by its fit deviation; outside 8–15 keV use **Refine** or **Full**. Keep the photon energy that was measured: changing it to match a network scales every q. |
| **Sputter ▸ Analyze on porous TiO₂: with Quick the Cap share and the Film share are only roughly known.** **Auto** uses **Quick** for TiO₂ at 12 keV. On the package's reference scans the joint fit of **Refine** keeps the island size, the island share and the lateral scale close to the network's values but moves the cap share, and less the film share, far from them — in most windows outside the network's own uncertainty range (16–84 %, in `windows.csv`). Which of the two is closer to the sample was not checked against an independent measurement. | When it matters where the metal sits (on the particles or in the pores), run **Refine** and read the two shares from its joint fit; compare the model image with the measured one. |
| **Sputter can return different refinements of a time analysed on demand from one run to the next, even on the same computer.** This variation has no calibrated error bound. | Keep the result folder and `on_demand.csv`. Check the solution shown and its fit against the pattern before quoting a size. |
| **Sputter ▸ Analyze: a refined value of a single time window depends on the last bits of the calculation.** The refinement stops after a fixed number of steps, so a difference in the last bit of a calculation can end a single window at another local solution with another fit deviation. Such differences come from another operating system, an ARM processor (Apple silicon) or the fast sums of Refine; the partial Jacobian of Refine's start variants changes the path in the same way (*Physics and Methods* 12.1). This is not rare: a relative change of 10⁻⁸ in one sum moves a noticeable share of the windows, and their values change by about as much as the refinement changes the network's result. The package does not report this spread. On 64-bit x86 computers with AVX2 that run the same operating system and library versions, the same request gives the same numbers. | Compare a single window's refined value with its neighbours, with the preliminary (network) result and with the model image, and rely on what several windows show. Compare results made on the same kind of computer with the same GIMaP version and the same `sums` and `variant_jacobian`. For a publication, note the computer, the operating system, the GIMaP version, and `numerics`, `sums` and `variant_jacobian` in `analysis.json`. |
| **Sputter ▸ Analyze runs the analysis package that comes with GIMaP**, which analyses only the pairs of metal and substrate the package has a network for; its values are model values that were not compared with an independent measurement of your sample (section 8.1). The frames it reads are kept, one copy per request that changes the import (rate, geometry, mask, substrate …), in GIMaP's local folder, at most 5 GB together by default: the ones not used for the longest time are removed first. | Judge a solution by its model image beside the measured one, and compare with SEM, AFM or XRR where you can. **Details ▸ Storage** lists the imports, removes them and sets the limit. |
| **Sputter reads folders of CBF frames only** (chapter 8). | For NeXus series, use Analyze's series map (section 5.6) and Fitting's in-situ series (section 6.5). |
| **Sputter keeps every result folder** in the user data folder unless you chose another place; nothing removes them, and **File ▸ Save Project** holds the Sputter form and references its result folder. | For long scans choose **More options ▸ Save results in** on a data disk; delete old folders yourself; open a result again with **Open Result…**. |

### 13.7 Everywhere

| Limitation | What to do |
|---|---|
| **Some text keeps its original language after a language switch.** | Run the analysis again or restart GIMaP. |

## 14. Troubleshooting, FAQ, version and contact

### 14.1 A file cannot be loaded

Read the message under the image. It identifies empty files, damaged or incomplete NeXus files, other file types and permission errors.

- If a file is empty or still being written, wait for the writer to finish and close it. If the writer stopped with a NeXus/HDF5 file open, run `h5clear -s` on a copy.
- For an unreadable HDF5 compression filter, install `hdf5plugin` (section 5.1, *NeXus and HDF5 files*). HDF5/NeXus also needs `h5py` and a detector dataset in a supported location. For `.cbf`, check that `fabio` is installed.
- For a permission error, check read access. To request support for another format, use **Help ▸ Report a Problem…** or contact the author (section 14.12).

### 14.2 A `.csv` curve asks for its columns

Fitting asks when the header leaves q, I or σ ambiguous (section 6.1). Examples include two intensity columns, two q axes or more than three columns without a header.

In **Choose Columns**, select a different column for each quantity, or rename the header to `q, I, sigma`. If Fitting refuses the file type, use one of the supported formats `.dat`, `.txt`, `.csv` or `.h5`.

### 14.3 1D Predict Does Not Start

In Fitting and 1D Predict, *Predict parameters* checks `src/gimap/features/fitting/domain/posterior/data/flow_v1.npz` against the SHA-256 in `flow_v1.json`. If either file is missing or the weights have changed, the message names the file.

The portable package and Git repository include both files. For a source checkout, update missing files as described in section 2.4. If you edited a network file, the update keeps your changes and `git status` lists it as modified. To discard edits in that folder and restore the repository copies, run `git checkout -- src/gimap/features/fitting/domain/posterior/data`. Git stores the weights as binary (`.gitattributes`).

Without the network, Fitting skips its GISAXS recommendation for Predict parameters. Select it to see the missing file under **Method** (section 6.2). *Refine the values in Model* and *Search the ranges, then refine* work without network files.

### 14.4 2D Prediction does not start

The row under the buttons and the message below it say what is missing (section 11.1). GIMaP looks again every few seconds and starts by itself.

- **No geometry.** Calibrate the detector with **Geometry Calibration…** and apply the result, or put one `.poni` file for this detector into the run's folder. When there are several `.poni` files, none is used.
- **No incidence angle.** It must be in the frames' headers, in their side files or in the instrument profile. A `.poni` file holds none.
- **A cellulose film without frames of the bare film.** Give their number under **Options ▸ First frames that show the bare substrate**, or check that the spray log's times and the frames' times come from the same clock.
- **No network, although you installed one.** Point at the *No network* entry: it says why. The network may be for the other substrate, another photon energy or an older model.
- **The record cannot be written.** Choose another folder in the message. Nothing is lost.

### 14.5 SEM Particle Analysis does not extract

- **Run button disabled.** Extraction needs a scale for this file. Set a positive **Image calibration**.
- **StarDist (local AI)** fails to start if a local resource is missing. It needs a local Python with StarDist and TensorFlow (`requirements-sem-stardist.txt`), plus a model folder containing `config.json` and the weights. Provide these locally and press **Check local resources**.
- For **Existing instance labels**, GIMaP needs an integer label image. Use labels with the dimensions of the SEM image or its ROI.
- **No particles remain.** The filters rejected all outlines. Inspect the rejected outlines and their reasons, then adjust the threshold, contrast polarity, area limits or ROI.

### 14.6 The AI assistant does not start

The start dialog shows whether the selected AI provider is ready. Open **Tools ▸ Settings… ▸ Assistant** and check the setup for that provider.

- **Claude Code** needs an installed program and an active sign-in. Install Claude Code, or use **Browse…** beside **Program** to select the `claude.exe` that the Claude desktop app includes, under `%LOCALAPPDATA%\Packages\Claude_…\LocalCache\Roaming\Claude\claude-code`. Then use **Sign In…** and **Check**.
- **Claude API** needs the Python package and a valid key. Run `pip install anthropic`, enter the key and press **Test Connection**.
- **Other providers** also need a model that supports tool calling. Run `pip install openai`, enter the key, choose that model and press **Test Connection**.

If an environment key seems to have no effect, GIMaP checks the saved key first. Replace an incorrect or expired key, or press **Remove** to use the environment variable.

### 14.7 Sputter does not analyse, or TensorFlow is missing

**TensorFlow and other packages.** `requirements-tensorflow.txt` asks for TensorFlow `>=2.15,<=2.16`
(`tensorflow-intel` on Windows), which in practice installs a 2.15 release; 2.15.1 is the tested version. For a
missing package, activate the right Python environment and run `pip install -r` with the file the message names
(`requirements-full.txt` for everything).

**Sputter ▸ Analyze.** The job status in the input bar says what stopped it:

- *The analysis package was not found*, or *… is not an analysis package: … is missing*: the program folder has no
  complete `utils/sputter_client` (the package that comes with GIMaP), and no package was chosen. Choose
  the package's folder with **Choose Folder…** (the folder that holds `code` and `models`), or set the environment
  variable `GIMAP_SPUTTER_CLIENT` to it (section 8.1).
- *Give the deposition rate (Å/s or nm/s)*, *Give the photon energy or the wavelength* and the like: a value of the
  input bar or of the geometry is missing; the line under the bar names the geometry still to enter, and **Edit**
  shows its fields.
- *Could not calculate the shadow background.* No new result was made. Check the direct beam centre, incidence
  angle and sample-to-detector distance against the scan record, and that the mask leaves usable pixels below the
  sample horizon on both sides; **Details** shows the original message.
- *The analysis stopped with an error (failed at …)* or *(exit code …)*: press **Details**; the log under
  **Analyze options** ends with the package's last lines. A last line *no network for … on …* means that the
  package has no network for this metal on this substrate; the line names the pairs it has.
- *No progress for …: the analysis package's processes are all waiting*: the package has stopped working without
  ending. The note in the live view shows the last line of its log, and **Stop Analysis** ends it (section 8.1,
  *When nothing happens*).
- An import that stops with *this scan is at … keV …; the optics are tabulated from 4 to 30 keV*: the photon energy is
  outside the package's table of optical constants; check the energy or wavelength under **Details ▸ Sample and
  geometry** (chapter 13).
- *The analysis finished, but this package does not write the data of the main screen*: the package is an older
  one; its report is in the folder named. Use a newer package.
- **Open Result…** says *… holds no result of the analysis (main/main.json)*: the folder holds no finished
  result of Analyze.

### 14.8 Windows warns about the installer

Windows warns about the unsigned installer and launcher (`.bat`), and your institution's security software may block them. Use the files from GIMaP's GitHub Releases page and verify them against `SHA256SUMS.txt` (chapter 12, *The Windows package*). If your institution blocks batch files, run GIMaP from source in a local Python environment (section 2.2).

### 14.9 An export is empty or fails

- **Export is empty.** The selection may contain no valid data. Check the q or frame range, masks, cut and frame values. In Fitting, also check the fitting range, parameter bounds, scale and background. In 2D Prediction, there must be at least one state.
- **Export fails.** The destination may be missing or read-only. Choose an existing, writable folder outside protected system folders. Analyze's **Export** and **Send to Fitting** ask for one when they cannot write `gimap_analysis/` beside the data. On a read-only share, choose another folder for XRR CSVs, Format Converter, Geometry Calibration exports and projects too.

### 14.10 The window is too large for the screen

GIMaP follows the operating system’s display scaling and fits a 1280 × 720 screen. If the text looks too large or small, adjust **View ▸ Font Size** or **Tools ▸ Settings… ▸ Appearance**. Scroll to see the rest of a dense panel; on the Series tab, a trace you choose is scrolled into view. GIMaP restores the window size and position at the next start.

### 14.11 FAQ

**Is GIMaP production-ready?** The workspaces of version 0.2.0 (Analyze, Fitting, Compare, Sputter) are for daily work; the Labs pages and 1D Predict are experimental. Every number GIMaP reports says its unit, its uncertainty or why it is not determined, and where it came from: check the ones your conclusions rest on.

**Can I use my own trained model?** In 2D Prediction, install a network trained with `tools/ml2d` for this version's model (section 11.1). In SEM Particle Analysis, select a local StarDist model
folder. Predict parameters uses the network that comes with GIMaP (`tools/ml1d` trains another one). Sputter uses
the analysis package that comes with GIMaP in
`utils/sputter_client/`, or another one you choose (section 8.1); a new package comes with a GIMaP update.

**Where are the results of 1D Predict saved?** Open `AI_Fitting_Output/v5_<date>_<time>_<µs>/` in the GIMaP user data folder. For fits saved with **Save**, look in the folder you chose (chapter 12).

**Which fitting method should I choose?** For a GISAXS cut with unknown particles, use **Predict parameters**. This is Fitting’s network method and gives each solution with its probability. If the model is close to the curve, use **Refine the values in Model**. If the starting values are poor but you know the particle family and its ranges, use **Search the ranges, then refine** (section 6.3).

**Where are Sputter's results saved?** In `sputter/<scan>-<code>/` of the user data folder, or in the folder
set with **More options ▸ Save results in** (section 8.2; chapter 12); a result of Analyze is in its subfolder
`iampred-<code>/`. They are kept until you delete them.

**Does anything leave my computer?** Your data leave it only when you use a remote AI assistant (Claude Code, Claude API or another provider's server), which receives notes, file names and full paths, frame information, settings and tool results including numerical curves. The detector file stays on your computer. Sending a small q-map image requires your permission (section 10.6). With a model on your computer or lab server, the data stay on that network. StarDist, Predict parameters and 2D Prediction run locally without downloads. GIMaP itself goes online only when you choose **Help ▸ Check for Updates…** in a source folder: it then asks GitHub for the newest version and downloads it (section 2.4). Nothing about you or your data is sent.

**Help ▸ GitHub Repository**, **Report a Problem…** and, outside a source folder, **Check for Updates…** open your browser on request. **Report a Problem…** copies the GIMaP and system versions to the clipboard and opens a new GitHub issue. You choose what to paste and submit. The clipboard summary contains no paths or data.

### 14.12 Version and Contact

This manual describes **GIMaP 0.2.0**. Check your installed version in **Help ▸ About GIMaP**. The program folder contains `CHANGELOG.md` with changes since 0.0.2, unreleased changes and known limitations.

- **Help ▸ Check for Updates…** in a source folder (a Git clone or Download ZIP) shows what is new on GitHub and offers **Update and Restart** (section 2.4). In the portable version and in a copy installed with pip it opens GitHub Releases in your browser: compare the latest version (pre-releases included, newest first) with the version in About, and update as in section 2.4.
- **Help ▸ How to Cite GIMaP…** displays the reference from `CITATION.cff`, including a DOI if the file supplies one. Use **Copy** or **Copy BibTeX**. Cite the version recorded in `software_version` (chapter 12). If the field is missing, as in older records, check **Help ▸ About GIMaP** (chapter 13).
- **Licence.** GIMaP uses the MIT licence (`LICENSE`). For the licences of bundled components (including PyQt5 under GPL-3.0) and example data, open **Help ▸ Third-party Notices**. **Help ▸ About GIMaP** shows the licence and the Python, Qt, PyQt and numpy versions. Use **Copy** to copy them.

Contact: [yufeng.zhai@desy.de](mailto:yufeng.zhai@desy.de)
