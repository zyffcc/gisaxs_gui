# GIMaP Physics and Methods Reference

This reference states what GIMaP computes, from a detector frame to a reported number. It gives each equation as implemented, with its symbols, units, defaults and thresholds, its assumptions, what it leaves out, and how its uncertainties are estimated. With the equations and the settings in the export records, a reader can reproduce a reported number. Each method names in one short clause where the program uses it; the windows and buttons are described in the User Manual.

Applies to GIMaP 0.2.0.

In **Help ▸ Physics and Methods** this reference has an expandable chapter outline and **Search this document**
for headings and text. Both work offline; click a result to jump to its section. Equations are in fixed-width
blocks; scroll a wide block sideways to see the whole equation and its number.

The [User Manual](User_Manual.md) (`docs/User_Manual.md`, Help ▸ User Manual) explains how to use the program; this reference explains what the program does with the data. Both describe the same version. Please report any place where they disagree, or where this text disagrees with the program.

To cite GIMaP, use the metadata in [`CITATION.cff`](../CITATION.cff) at the root of the repository, or Help ▸ How to Cite GIMaP…, and name the version you used. Methods taken from other work are cited where they are used; the full list is under References at the end.

## Contents

- [0. Notation and conventions](#0-notation-and-conventions)
  - [0.1 Symbols](#01-symbols)
  - [0.2 Units](#02-units)
  - [0.3 Conventions of this reference](#03-conventions-of-this-reference)
- [1. Detector geometry and pixel coordinates](#1-detector-geometry-and-pixel-coordinates)
  - [1.1 The detector model](#11-the-detector-model)
  - [1.2 Canonical pixel coordinates](#12-canonical-pixel-coordinates)
  - [1.3 Conventions that count pixel centres from 0](#13-conventions-that-count-pixel-centres-from-0)
  - [1.4 Where the geometry of a frame comes from](#14-where-the-geometry-of-a-frame-comes-from)
  - [1.5 Exception: Trainset's legacy convention](#15-exception-trainsets-legacy-convention)
- [2. The scattering vector in grazing incidence](#2-the-scattering-vector-in-grazing-incidence)
  - [2.1 Frames and assumptions](#21-frames-and-assumptions)
  - [2.2 Derived quantities](#22-derived-quantities)
  - [2.3 Horizon, specular and Yoneda rows](#23-horizon-specular-and-yoneda-rows)
  - [2.4 GISAXS or GIWAXS](#24-gisaxs-or-giwaxs)
  - [2.5 What the q map does not model](#25-what-the-q-map-does-not-model)
  - [2.6 Refraction in the film (optional)](#26-refraction-in-the-film-optional)
- [3. Calibration](#3-calibration)
  - [3.1 Calibrants](#31-calibrants)
  - [3.2 Ring model](#32-ring-model)
  - [3.3 What the engine refines and how](#33-what-the-engine-refines-and-how)
  - [3.4 Quality measures](#34-quality-measures)
  - [3.5 From a calibration to an instrument profile](#35-from-a-calibration-to-an-instrument-profile)
  - [3.6 pyFAI `.poni` files](#36-pyfai-poni-files)
  - [3.7 The detector tilt of a `.poni`](#37-the-detector-tilt-of-a-poni)
  - [3.8 Detector tilt from the rings of the standard](#38-detector-tilt-from-the-rings-of-the-standard)
- [4. Reading and preparing frames](#4-reading-and-preparing-frames)
  - [4.1 Stored values and valid pixels](#41-stored-values-and-valid-pixels)
  - [4.2 NeXus and HDF5 sources](#42-nexus-and-hdf5-sources)
  - [4.3 Summing frames](#43-summing-frames)
  - [4.4 Bad pixels found in the frame](#44-bad-pixels-found-in-the-frame)
  - [4.5 Masks and value limits](#45-masks-and-value-limits)
  - [4.6 Background subtraction](#46-background-subtraction)
  - [4.7 Gap guard](#47-gap-guard)
  - [4.8 Mirror filling (GIWAXS)](#48-mirror-filling-giwaxs)
  - [4.9 The order of the steps](#49-the-order-of-the-steps)
  - [4.10 Flat field (detector response)](#410-flat-field-detector-response)
  - [4.11 Dark frame](#411-dark-frame)
  - [4.12 Normalisation: exposure, monitor, transmission, thickness, absolute scale](#412-normalisation-exposure-monitor-transmission-thickness-absolute-scale)
  - [4.13 Frames with the detector moved](#413-frames-with-the-detector-moved)
- [5. Intensity corrections for GIWAXS](#5-intensity-corrections-for-giwaxs)
  - [5.1 Definition](#51-definition)
  - [5.2 Solid angle](#52-solid-angle)
  - [5.3 Polarisation](#53-polarisation)
  - [5.4 Absorption in the film](#54-absorption-in-the-film)
  - [5.5 Uncertainty of corrected photon counts](#55-uncertainty-of-corrected-photon-counts)
  - [5.6 Lorentz factor of a fibre texture](#56-lorentz-factor-of-a-fibre-texture)
- [6. Reduction to curves and uncertainties](#6-reduction-to-curves-and-uncertainties)
  - [6.1 Principles](#61-principles)
  - [6.2 Fixed-edge bins](#62-fixed-edge-bins)
  - [6.3 Native detector lines (GISAXS)](#63-native-detector-lines-gisaxs)
  - [6.4 Curve error models](#64-curve-error-models)
  - [6.5 Merging sparse bins along q](#65-merging-sparse-bins-along-q)
  - [6.6 GIWAXS curves](#66-giwaxs-curves)
  - [6.7 GISAXS cuts](#67-gisaxs-cuts)
  - [6.8 The q map and the cake](#68-the-q-map-and-the-cake)
  - [6.9 The two halves of a signed cut](#69-the-two-halves-of-a-signed-cut)
  - [6.10 Reference-peak corrections of a series](#610-reference-peak-corrections-of-a-series)
  - [6.11 SAXS/WAXS in transmission](#611-saxswaxs-in-transmission)
  - [6.12 Numbers of an isotropic curve without a model](#612-numbers-of-an-isotropic-curve-without-a-model)
  - [6.13 Powder rings in transmission](#613-powder-rings-in-transmission)
- [7. GIWAXS automatic analysis](#7-giwaxs-automatic-analysis)
  - [7.1 Input: technique, frames and the reduced curves](#71-input-technique-frames-and-the-reduced-curves)
  - [7.2 Background: SNIP on LLS-transformed data](#72-background-snip-on-lls-transformed-data)
  - [7.3 Peak finding](#73-peak-finding)
  - [7.4 Peak profile fit and its uncertainties](#74-peak-profile-fit-and-its-uncertainties)
  - [7.5 Which rings are analysed](#75-which-rings-are-analysed)
  - [7.6 In-plane and out-of-plane sectors](#76-in-plane-and-out-of-plane-sectors)
  - [7.7 Ring orientation and the Hermans orientation factor](#77-ring-orientation-and-the-hermans-orientation-factor)
  - [7.8 Crystallite size (Scherrer)](#78-crystallite-size-scherrer)
  - [7.9 What the report states](#79-what-the-report-states)
  - [7.10 Reflection overlay and phase assignment](#710-reflection-overlay-and-phase-assignment)
  - [7.11 Pole figure of a ring and its orientation distribution](#711-pole-figure-of-a-ring-and-its-orientation-distribution)
  - [7.12 Unit-cell refinement from indexed peaks](#712-unit-cell-refinement-from-indexed-peaks)
  - [7.13 Relative degree of crystallinity of a ring](#713-relative-degree-of-crystallinity-of-a-ring)
  - [7.14 Peaks and an amorphous halo in one window; apparent crystallinity](#714-peaks-and-an-amorphous-halo-in-one-window-apparent-crystallinity)
  - [7.15 d of one peak along its ring (sin²ψ)](#715-d-of-one-peak-along-its-ring-sin²ψ)
- [8. GISAXS automatic analysis](#8-gisaxs-automatic-analysis)
  - [8.1 Yoneda band and the cuts](#81-yoneda-band-and-the-cuts)
  - [8.2 Beam-centre column from mirror symmetry](#82-beam-centre-column-from-mirror-symmetry)
  - [8.3 The halves of the cut](#83-the-halves-of-the-cut)
  - [8.4 Length scale 2π/q* of the cut](#84-length-scale-2πq-of-the-cut)
  - [8.5 The model fit and how the solution is chosen](#85-the-model-fit-and-how-the-solution-is-chosen)
  - [8.6 What the GISAXS analysis does not model](#86-what-the-gisaxs-analysis-does-not-model)
  - [8.7 The specular reflection in the horizontal cut](#87-the-specular-reflection-in-the-horizontal-cut)
  - [8.8 Numbers of the cuts without a model](#88-numbers-of-the-cuts-without-a-model)
  - [8.9 Lattice of an ordered film](#89-lattice-of-an-ordered-film)
- [9. Model fitting of 1D curves (Fitting)](#9-model-fitting-of-1d-curves-fitting)
  - [9.1 Points that are fitted](#91-points-that-are-fitted)
  - [9.2 The intensity model](#92-the-intensity-model)
  - [9.3 Size distributions](#93-size-distributions)
  - [9.4 Form factors as coded](#94-form-factors-as-coded)
  - [9.5 Structure factor: one-dimensional paracrystal](#95-structure-factor-one-dimensional-paracrystal)
  - [9.6 Parameters and defaults](#96-parameters-and-defaults)
  - [9.7 Objective and the scales](#97-objective-and-the-scales)
  - [9.8 Refine, Search, goodness of fit and the errors](#98-refine-search-goodness-of-fit-and-the-errors)
  - [9.9 Find the particle shape (removed in 0.2.0)](#99-find-the-particle-shape-removed-in-020)
  - [9.10 Spheres and cylinders in a horizontal cut: the effective interface approximation](#910-spheres-and-cylinders-in-a-horizontal-cut-the-effective-interface-approximation)
  - [9.11 The three-population model](#911-the-three-population-model)
  - [9.12 fit1d (removed in 0.2.0)](#912-fit1d-removed-in-020)
  - [9.13 Predict parameters](#913-predict-parameters)
  - [9.14 Models for manual fitting](#914-models-for-manual-fitting)
  - [9.15 Links and constraints between parameters](#915-links-and-constraints-between-parameters)
  - [9.16 Uncertainty after Refine and Search](#916-uncertainty-after-refine-and-search)
  - [9.17 The four-term DWBA with a known substrate](#917-the-four-term-dwba-with-a-known-substrate)
  - [9.18 Several curves fitted together; the vertical cut](#918-several-curves-fitted-together-the-vertical-cut)
  - [9.19 Posterior check by MCMC](#919-posterior-check-by-mcmc)
- [10. 1D Predict (many curves)](#10-1d-predict-many-curves)
  - [10.1 Input](#101-input)
  - [10.2 The method](#102-the-method)
  - [10.3 Workflow V5, removed in 0.2.0](#103-workflow-v5-removed-in-020)
- [11. Series](#11-series)
  - [11.1 The series map](#111-the-series-map)
  - [11.2 Traces and the peak in a window](#112-traces-and-the-peak-in-a-window)
  - [11.3 Batch fitting of the ring peaks of every frame](#113-batch-fitting-of-the-ring-peaks-of-every-frame)
  - [11.4 Curves made comparable](#114-curves-made-comparable)
  - [11.5 Odd frames](#115-odd-frames)
  - [11.6 Main components](#116-main-components)
  - [11.7 Stages: segmentation and its stopping rule](#117-stages-segmentation-and-its-stopping-rule)
  - [11.8 How fast: the half and 90 % frames](#118-how-fast-the-half-and-90--frames)
  - [11.9 Where the stages are used](#119-where-the-stages-are-used)
  - [11.10 Compare](#1110-compare)
  - [11.11 Limits of the series methods](#1111-limits-of-the-series-methods)
  - [11.12 Neighbour-frame and reference comparisons](#1112-the-timeline-how-far-each-frame-is-from-its-neighbour-and-from-a-reference-frame)
  - [11.13 Chained fits, Predict choices and the continuity prior](#1113-chained-fit-of-an-in-situ-series)
  - [11.14 The results database](#1114-the-results-database)
  - [11.15 A logged quantity as the frame axis, and the map along the run](#1115-a-logged-quantity-as-the-frame-axis-and-the-map-along-the-run)
  - [11.16 Frames at several incidence angles: depth](#1116-frames-at-several-incidence-angles-depth)
  - [11.17 A Yoneda band that moves during the run](#1117-a-yoneda-band-that-moves-during-the-run)
  - [11.18 Quantities of the file names as the frame axis](#1118-quantities-of-the-file-names-as-the-frame-axis)
- [12. Sputter](#12-sputter)
  - [12.1 Analyze: what the main screen shows](#121-analyze-what-the-main-screen-shows)
  - [12.2 The deposition rate](#122-the-deposition-rate)
  - [12.3 The real-space picture](#123-the-real-space-picture)
  - [12.4 The forward model: component library](#124-the-forward-model-component-library)
- [13. Tool windows and Labs](#13-tool-windows-and-labs)
  - [13.1 XRR Series Extractor](#131-xrr-series-extractor)
  - [13.2 SEM Particle Analysis](#132-sem-particle-analysis)
  - [13.3 Format Converter](#133-format-converter)
  - [13.4 2D Prediction: spray runs (Labs)](#134-2d-prediction-spray-runs-labs)
  - [13.5 Trainset Build (Labs)](#135-trainset-build-labs)
  - [13.6 A layered sample in 2D (scripts)](#136-a-layered-sample-in-2d-scripts)
- [14. Provenance and reproducibility](#14-provenance-and-reproducibility)
  - [14.1 Sources of a curve on the detector](#141-sources-of-a-curve-on-the-detector)
  - [14.2 The record `<stem>_analysis.json`](#142-the-record-stem_analysisjson)
  - [14.3 Header lines of the text tables](#143-header-lines-of-the-text-tables)
  - [14.4 Pixels left out](#144-pixels-left-out)
  - [14.5 Version of the software](#145-version-of-the-software)
  - [14.6 Records of the tool windows and Labs](#146-records-of-the-tool-windows-and-labs)
  - [14.7 Checksums](#147-checksums)
  - [14.8 Seeds and deterministic runs](#148-seeds-and-deterministic-runs)
  - [14.9 What the records do not yet contain](#149-what-the-records-do-not-yet-contain)
  - [14.10 The record of a run without the window](#1410-the-record-of-a-run-without-the-window)
  - [14.11 The record of a spray run](#1411-the-record-of-a-spray-run)
  - [14.12 The Methods paragraph](#1412-the-methods-paragraph)
  - [14.13 Checks against independent references](#1413-checks-against-independent-references)
- [15. What GIMaP does not model](#15-what-gimap-does-not-model)
  - [15.1 Scattering physics](#151-scattering-physics)
  - [15.2 Instrument and geometry](#152-instrument-and-geometry)
  - [15.3 Statistics and uncertainties](#153-statistics-and-uncertainties)
  - [15.4 Data preparation](#154-data-preparation)
  - [15.5 Series and Sputter](#155-series-and-sputter)
  - [15.6 Tool windows and Labs](#156-tool-windows-and-labs)
  - [15.7 Records](#157-records)
- [References](#references)

## 0. Notation and conventions

### 0.1 Symbols

The table lists the symbols that occur in more than one chapter. Every other symbol is defined where it is used and holds only in that section. The same quantity has the same symbol throughout; where the program labels a quantity differently, the label is given too.

| Symbol | Unit | Meaning | Defined in |
|---|---|---|---|
| E | keV (eV in the Sputter tools) | photon energy | (1.1) |
| k | Å⁻¹ | wavenumber 2π/λ, the length of k_i and k_f | (1.2) |
| k_i, k_f | Å⁻¹ | incident and scattered wavevectors | (2.4), section 2.1 |
| α_i | ° | grazing angle of incidence between the beam and the sample surface | section 1.1 |
| α_f | ° | exit angle above the sample surface, negative below the horizon | (2.8) |
| 2θ_f | ° | in-plane exit angle | (2.9) |
| 2θ | ° | scattering angle between k_i and k_f; θ is half of it (in XRR, θ is the sample angle) | (2.12) |
| q_x, q_y, q_z | Å⁻¹ | components of the scattering vector q = k_f − k_i in the sample frame: q_x along the projection of the beam onto the surface, q_y in the surface across the beam, q_z along the surface normal | (2.5)–(2.7) |
| q | Å⁻¹ | magnitude of the scattering vector (written with bars or abs() where the sign of a signed coordinate is dropped) | (2.10) |
| χ | ° | polar angle of q from the surface normal: 0° out of plane, ±90° in the plane, sign of q_y | (2.13) |
| L | m (entered in mm) | sample–detector distance, measured along the direct beam | section 1.1 |
| L_p | m | distance from the sample to the centre of pixel p | (2.2) |
| X, Y | m | position of a pixel centre on the detector relative to the direct beam, X to the right, Y up | (1.3), (1.4) |
| x, y | px | canonical pixel coordinates: pixel corners on integers, row 0 at the top | section 1.2 |
| i, j | – | row and column index of a pixel | section 1.2 |
| x_c, y_c | px | position of the direct beam in canonical coordinates | section 1.1 |
| p_x, p_y | m (entered in µm) | pixel size along the columns (x) and the rows (y) | section 1.1 |
| I | counts per pixel | intensity: the mean of the valid pixel values of a bin or a detector line | section 6.1 |
| K, B, D_ff | counts (after ADU conversion) | dark, background and uniform flat exposures, respectively | sections 4.6, 4.10 |
| F_ff | – | flat-field response relative to the mean over retained pixels | (4.11) |
| t_exp | s | exposure time | sections 4.11, 4.12 |
| d | as specified | sample thickness for normalisation (entered in mm) or film thickness for absorption (entered in nm) | sections 4.12, 5.4 |
| A_abs | depends on intensity units | absolute-scale factor | (4.15) |
| n | – | number of valid pixels in a bin or a detector line | section 6.1 |
| N | – | number of points or bins of a curve | where used |
| σ | unit of the quantity | standard error (one standard deviation) of a point or a parameter | section 6.4 |
| χ²_red | – | reduced χ²: the sum of squared σ-normalised residuals divided by the number of degrees of freedom | sections 7.4, 9.8, 11.3 |
| FWHM | unit of the abscissa | full width at half maximum of a peak | section 7.4 |
| d | Å | lattice spacing of a reflection, d = 2π/q | section 7.4 |
| τ | Å, reported in nm | Scherrer crystallite size (`L` in the code) | section 7.8 |
| f | – | Hermans orientation factor (the program writes "Herman's f") | section 7.7 |
| q* | Å⁻¹ (nm⁻¹ in Sputter) | position of the in-plane correlation peak of a GISAXS cut | section 8.4 |
| R | nm | radius of a particle or an island | section 9.4 |
| σ_R/R, σ_h/h, σnn/D | – | relative spreads of R and h (by the size distribution chosen, section 9.3) and relative standard deviation of the neighbour distance D (Hosemann; w/D in fit1d results written before 0.2.0) | sections 9.3, 9.5 |
| σ_D/D | – | the paracrystal spread written by earlier versions of Fitting, the quick fit and 1D Predict V5: (σnn/D)/√(2π) | (9.13) |
| P(q), S(q) | – | form factor and structure factor | sections 9.4, 9.5 |
| p | – | paracrystal factor exp(−q² σ_nn² / 2) | (9.12) |
| δ, β | – | refractive-index decrement and absorption index, n = 1 − δ + iβ | section 13.5 |
| α_c | ° | critical angle of total external reflection | section 8.6 |
| t | s | time; t_exp is an exposure time | chapters 11, 12 |

### 0.2 Units

- **Analyze, Geometry Calibration and XRR Series Extractor** use q in Å⁻¹ and d in Å. The curves Analyze exports, `<stem>_fit_input.dat` included, are in Å⁻¹.
- **Fitting works in nm⁻¹ internally.** A curve read in Å⁻¹ is multiplied by 10 (1 Å⁻¹ = 10 nm⁻¹; 1 nm = 10 Å). Sizes and distances of the models are in nm. The model fit of the GISAXS automatic analysis (Predict parameters) converts in the same way (section 8.5).
- **Angles** are in degrees in the windows and the records. Formulas use radians wherever an angle enters a trigonometric function or is a width in radians (for example β in (7.30)).
- **Detector lengths.** Pixel coordinates are in px. L, X, Y and the pixel sizes are in metres in the formulas; the windows take L in mm and pixel sizes in µm.
- **Intensities** default to mean counts per pixel. Calibration against a secondary standard gives a differential scattering cross section per unit volume in cm⁻¹ (section 4.12).

### 0.3 Conventions of this reference

- Equations are numbered per chapter: (5.3) is the third numbered equation of chapter 5, while "section 5.3" is a section.
- A "valid pixel" is defined in section 4.1. A "usable pixel" is valid and above the sample horizon (section 2.3).
- Each method ends with a line "Implementation:" that names the modules, with paths relative to the root of the repository. Paths under `utils/` are research code that GIMaP runs in separate processes.
- Defaults and thresholds are those of GIMaP 0.2.0.
- Numbers in the examples come from the public data in `tests/data/external` (with the geometry in its README), from the example frames in `TestSAXSdata` (the authors' own measurements), or they are invented and marked as such.
- Numerical routines named `scipy.…` are those of SciPy (Virtanen et al., 2020).

## 1. Detector geometry and pixel coordinates

Every q value in Analyze comes from one geometry object and one pixel convention. This chapter defines both. The equations of the scattering vector follow in chapter 2.

### 1.1 The detector model

GIMaP describes the beam, flat detector and sample by the quantities below. Three additional rotations set the detector orientation relative to the beam (section 3.7).

| Symbol | Stored field | Unit | Meaning |
|---|---|---|---|
| `p_x`, `p_y` | `pixel_size_x_m`, `pixel_size_y_m` | m | pixel pitch along the columns (x) and the rows (y) |
| `L` | `distance_m` | m | distance from the sample to the point where the direct beam meets the detector, measured along the beam |
| `x_c`, `y_c` | `beam_center_x_px`, `beam_center_y_px` | px | position of the direct (transmitted) beam, in the canonical coordinates of section 1.2 |
| `λ` | `wavelength_angstrom` | Å | X-ray wavelength |
| `α_i` | `incidence_deg` | ° | grazing angle between the beam and the sample surface; 0 means transmission |
| `ψ` | `sample_roll_deg` | ° | sample roll about the beam, positive toward lab right from lab up, default 0 |

The pixel sizes, `L` and `λ` must be positive and finite. The beam centre must be finite; it may lie outside the frame. The grazing angle must satisfy `−90° < α_i < 90°`. When a wavelength is derived from a photon energy, GIMaP uses

```text
λ [Å] = 12.398419843320026 / E [keV]                                (1.1)
k = |k_i| = |k_f| = 2π / λ          [Å⁻¹]                            (1.2)
```

The constant is hc in keV·Å (CODATA 2018; Tiesinga et al., 2021). Because lengths are in metres and λ in Å, every q in Analyze is in Å⁻¹.

Implementation: `src/gimap/shared/geometry/detector_geometry.py`, `src/gimap/shared/detector_io/radiation.py`

### 1.2 Canonical pixel coordinates

All positions on the detector use one continuous coordinate system, called canonical in the code:

- The origin is the outer corner of the first stored pixel. x grows to the right, y grows downwards, both in pixels.
- Pixel corners lie on integers. The pixel in row `i` and column `j` covers `[j, j+1] × [i, i+1]`.
- The centre of pixel `(i, j)` is therefore `(x, y) = (j + 0.5, i + 0.5)`.
- Row 0 is the top row of the displayed image. For most formats this is the first stored row; section 4.2 lists the one reader that transforms the array.
- `(x_c, y_c)` is the position of the direct beam, not the point of normal incidence (PONI). The two coincide only for an untilted detector; section 3.6 gives the conversion.

This is the pixel-corner convention of pyFAI (Ashiotis et al., 2015) and of a Matplotlib image drawn with `extent = (0, W, H, 0)`. Analyze, Geometry Calibration and XRR Series Extractor show and accept beam centres in these coordinates. They display an applied calibration centre to four, three and two decimal places, respectively. Drawn masks use the same coordinates (section 4.5). The SEM ROI uses the same corner convention, as `(left, top, right, bottom)` in pixels of the original image.

The displacement of a pixel centre from the direct beam, in metres on the detector, is

```text
X_j = (j + 0.5 − x_c) · p_x                                          (1.3)
Y_i = (y_c − (i + 0.5)) · p_y                                        (1.4)
```

X points to the right of the image and Y points up: Y decreases as the row index grows. `X`, `Y` and `L` share one length unit. Example: with `(x_c, y_c) = (3.5, 2.5)` the centre of pixel (row 2, column 3) sits at `X = Y = 0`, and the pixel one row up has `Y = +p_y`.

For a sub-image whose top-left corner is pixel `(top, left)`, the beam centre becomes `(x_c − left, y_c − top)`. Every physical pixel keeps its q.

Implementation: `src/gimap/shared/geometry/q_mapping.py`, `src/gimap/shared/geometry/detector_geometry.py`

### 1.3 Conventions that count pixel centres from 0

Some stored numbers count pixel centres from 0 (the "index" convention: the centre of the first pixel is (0, 0), row 0 at the top). They are 0.5 px smaller on both axes:

```text
x_canonical = x_index + 0.5,      y_canonical = y_index + 0.5        (1.5)
```

The conversion is done only in `src/gimap/shared/geometry/conventions.py`. The index convention is used in these places:

- **The calibration engine and the exported calibration `.json`.** The candidates' `center_x_px` and `center_y_px` are index coordinates. The file says so in `metadata.center_convention` (`"name": "index"` and a sentence that explains the 0.5 px difference). A file without that key is read as index coordinates; a file that declares `"canonical"` is converted on reading. The window converts for display.
- **XRR Series Extractor.** The extraction, the exported CSV (`roi_center_x_px`, `roi_center_y_px`) and its JSON record (`beam_center_x_px`, `beam_center_y_px`) use index coordinates, and the record names them with `center_convention`. The window converts for display.
- **Settings.** `detector.beam_center_x` and `detector.beam_center_y`, written when a calibration is applied, are index coordinates.

A third, legacy convention counts rows from the bottom: `x_canonical = x + 0.5`, `y_canonical = rows − y − 0.5`. It is read once, when a geometry stored by the former Cut & Fitting page is converted into an instrument profile.

Example (public GALAXI frame, section 1.4): the beam centre (597.1, 719.6) px shown in Analyze is written as (596.6, 719.1) in a calibration `.json`.

Implementation: `src/gimap/shared/geometry/conventions.py`, `src/gimap/features/calibration/domain/models.py`, `src/gimap/features/calibration/presentation/pixel_coordinates.py`, `src/gimap/features/xrr/application/export_record.py`, `src/gimap/features/xrr/presentation/pixel_coordinates.py`

### 1.4 Where the geometry of a frame comes from

Analyze takes the geometry of a frame from an instrument profile: a stored geometry with a detector name and a frame shape. A profile is made from a calibration (chapter 3), from a pyFAI `.poni` (section 3.6) or entered by hand (Analyze, Geometry step).

- **Order.** (1) The profile picked by the user, when it is for frames of this size or has no stored size. (2) The `.poni` beside the frame: in the frame's own folder, the `.poni` whose name begins like the frame's (or the frame's like its), else the only `.poni` there; it is used when it states a wavelength, its `max_shape` (if stated) equals the frame shape and its pixel size agrees within 1 % with the header's (if stated). (3) The profile matched by score (below). (4) None: nothing is reduced.
- **Another detector.** A profile picked by the user for frames of another size is not used on this frame: the frame then takes (2) or (3), and the message says which profile was set aside and why. Only an explicit **Use Anyway** for that frame size uses it.
- **Projects and Analyze settings.** Loading either selects its embedded profile. Its geometry takes precedence over a different local profile of the same name, which is kept as it is; the embedded geometry is stored as a separate copy with its reference to any absolute calibration. Such a copy is used only when selected: it scores zero for automatic matching and is not restored at startup. Frame shape checks still apply. A previous size override does not transfer to a newly loaded setup.
- **Score.** Every other profile gets a score: a profile with a stored frame shape that differs from the frame scores 0 and is never used; an equal shape adds 1; a detector name that equals or prefixes the other (case-insensitive, runs of spaces ignored) adds 2. The highest score wins; ties go to the most recently updated profile.
- **Batch Export with several adjacent PONI files.** One explicitly chosen file applies to the selected frames from that folder; filename similarity and a single-frame profile do not decide. The export uses the chosen PONI directly, without substituting a profile or carrying a profile's angle over. Frames that need different files are exported in separate groups.
- **Profiles loaded from a PONI.** Such a profile is matched without asking only for frames in the folder of its file and in the folders it was confirmed for (`confirmed_folders`, kept with the profile). For a frame of another folder it is held back: the frame takes (2) or no geometry, the message names the profile and its folder, and one confirmation adds the folder. Loading the file or selecting the profile confirms it for the folder of the frame shown; a selected PONI profile is set aside before a frame of a folder it is not confirmed for is read.
- **A `.poni` beside the frame and a matched profile.** The file wins over a profile matched by score, because a profile of the same detector may come from another experiment. A profile whose `source` names that file or the frame's folder wins over the file: it holds a beam centre or geometry saved in Analyze while the file was in use, so the later values are used.
- **Overrides.** Each override replaces one field and nothing else:
  - a beam centre set in the session (only on frames of the shape it was set on);
  - the beam centre written in the file header (CBF `Beam_xy`, NeXus `beam_center_x/y`), only when the user opts in; the default is off;
  - the grazing angle α_i. In the interactive frame list an entered angle is kept when the next frame lies in another folder, and it is marked as carried over from the previous folder until it is confirmed or changed. A project or settings file supplies its own angle;
  - the distance (used by the series distance alignment, section 6.10).
- **α_i and calibration.** A new profile made from a calibration starts with `α_i = 0`, because the calibration image is a transmission pattern. Updating an existing profile from a calibration keeps its α_i.
- **Symmetry refinement.** The GISAXS action Make Left and Right Symmetric changes `x_c` only (section 6.7).

Example used in this reference. The public GISAXS frame `tests/data/external/gisaxs_galaxi/galaxi_data.tif` (GALAXI, Pilatus 1M, 981 × 1043 px) has, as documented by BornAgain: `λ = 1.34 Å`, `α_i = 0.463°`, `L = 1.730 m`, `p_x = p_y = 172 µm`, and the direct beam at (597.1, 323.4) px counted from the bottom-left. In canonical coordinates that is `(x_c, y_c) = (597.1, 1043 − 323.4) = (597.1, 719.6)`.

Implementation: `src/gimap/features/analyze/application/geometry_resolution.py`, `src/gimap/shared/geometry/instrument_profile.py`, `src/gimap/features/calibration/domain/instrument_profile.py`

### 1.5 Exception: Trainset's legacy convention

The Trainset research code, outside the application, keeps the convention of its training data. Its detector grid is

```text
X_j = (j − x_c,index) · p_x,      Y_i = (y_c,index − i) · p_y          (1.6)
α_f = atan2(Y, L) − α_i,          2θ_f = atan2(X, L)                   (1.7)
k̂_f = (cos α_f cos 2θ_f,  cos α_f sin 2θ_f,  sin α_f)                  (1.8)
```

with the beam centre in index coordinates, pixel sizes and `L` in mm and `λ` in nm, so q comes out in nm⁻¹. The scattering vector then follows equations (2.5) to (2.7) and (2.11).

- The pixel positions (1.6) are the canonical ones of (1.3) and (1.4) after the shift (1.5).
- Only the exit-angle model (1.7) differs from the exact model of chapter 2. In the plane of incidence (`X = 0`) the two agree to 10⁻¹⁵; away from it they differ.

Implementation: `src/gimap/shared/geometry/legacy_conventions.py`

## 2. The scattering vector in grazing incidence

### 2.1 Frames and assumptions

The q map of Analyze rests on these assumptions:

1. The detector is flat. `L` is the distance from the sample to the direct beam on the detector, measured along the beam. The detector may be tilted: the rotations rot_1, rot_2, rot_3 of a `.poni` are part of the geometry (section 3.7). The formulas of this section are written for the untilted detector, perpendicular to the direct beam (all three rotations 0); for a tilted one the ray `(L, X, Y)` of a pixel is replaced by the vector (3.15), and everything after it is unchanged.
2. The incident beam makes a grazing angle α_i with the surface. The sample roll ψ sets the direction of the surface normal about the beam. Both angles are specified independently of the detector rotations.
3. The scattering is elastic and comes from a point at the origin. There is no refraction (the vacuum, kinematic q).
4. Each pixel is represented by its centre.

In the laboratory frame, the axes point along the incident beam, to the right and up. Apply the PONI detector rotations and orientation first to obtain the pixel ray `t = (L, X, Y)` in those axes. A positive ψ tips the sample normal toward lab right, the convention of Sputter’s `sample_roll_deg`. Express the transverse ray in axes aligned with the rolled sample:

```text
X′ = X cos ψ − Y sin ψ,        Y′ = X sin ψ + Y cos ψ
n  = (−sin α_i, cos α_i sin ψ, cos α_i cos ψ)
```

Use `X′, Y′` in place of `X, Y` in (2.1)–(2.9). The incident ray lies on the roll axis. The norm of the ray and the vacuum |q| are invariant. χ, signed q∥, q_z and the exit angle use the rolled components. The inverse projection uses the opposite rotation to place reflections on the detector. The beam polarization stays in the laboratory frame. At ψ = 0 the laboratory-to-sample conversion is

```text
x_s = x_L cos α_i + z_L sin α_i,    y_s = y_L,    z_s = z_L cos α_i − x_L sin α_i     (2.1)
```

The ray from the sample to a pixel centre has the laboratory direction `(L, X, Y)/L_p`. Rotated into the sample frame:

```text
L_p = √(L² + X² + Y²)                                                   (2.2)
k̂_f = ( (L cos α_i + Y sin α_i)/L_p ,  X/L_p ,  (Y cos α_i − L sin α_i)/L_p )      (2.3)
k_i = k (cos α_i, 0, −sin α_i)                                        (2.4)
```

The scattering vector is `q = k_f − k_i = k k̂_f − k_i`:

```text
q_x = k (k̂_f,x − cos α_i)                                             (2.5)
q_y = k k̂_f,y = k X / L_p                                               (2.6)
q_z = k (k̂_f,z + sin α_i)                                             (2.7)
```

The exit angles are defined by `k̂_f = (cos α_f cos 2θ_f, cos α_f sin 2θ_f, sin α_f)`:

```text
sin α_f = (Y cos α_i − L sin α_i) / L_p                                 (2.8)
tan 2θ_f = X / (L cos α_i + Y sin α_i)                                (2.9)
```

The code computes the three components of (2.3) directly; it never forms 2θ_f.

Signs at ψ = 0 for a perpendicular detector in orientation 3: `q_y > 0` to the right of the direct beam on the image, `q_z > 0` above the horizon. At the direct beam `q = 0` and `α_f = −α_i`. Three reference points: the direct beam gives `q = (0, 0, 0)`; the horizon (`X = 0`, `Y = L tan α_i`) gives `q = k (1 − cos α_i, 0, sin α_i)`; the specular beam (`X = 0`, `Y = L tan 2α_i`) gives `q = (0, 0, 2k sin α_i)`. For every pixel `|k_f| = k` to 10⁻¹³ Å⁻¹. With `α_i = 0` the map reduces to transmission rings.

This exact flat-detector model is the only q mapping that Analyze uses. Its derivation is standard (Renaud et al., 2009; Hexemer & Müller-Buschbaum, 2015).

Implementation: `src/gimap/shared/geometry/q_mapping.py`

### 2.2 Derived quantities

```text
|q| = √(q_x² + q_y² + q_z²)                                            (2.10)
q_∥ = sign(q_y) · √(q_x² + q_y²)                                       (2.11)
2θ = 2 arcsin( |q| λ / 4π ),    cos 2θ = L / L_p                         (2.12)
χ = atan2(q_∥, q_z)                       (GIWAXS, in degrees)         (2.13)
```

- **q_∥** (labelled q∥ or qr) is the full in-plane magnitude, including `q_x`, with the sign of `q_y`. The sign is applied with `copysign`, so a pixel with `q_y = +0.0` gets a positive q_∥.
- **|q| and 2θ are independent of α_i and ψ.** A rotation keeps the angle between `k_i` and `k_f`, so 2θ from (2.12) is the true scattering angle. In the laboratory frame `cos 2θ = k̂_i · k̂_f = L/L_p`. The optional 2θ axis of the GIWAXS I(q) curves converts the q of each point with (2.12); the bins stay uniform in q.
- **χ** (GIWAXS polar angle): 0° along the surface normal (out of plane), ±90° in the sample plane, with the sign of `q_y`. Above the horizon `q_z > 0`, so χ lies between −90° and +90°. Because `q_∥² + q_z² = |q|²`, a point at (|q|, χ) has `q_∥ = |q| sin χ` and `q_z = |q| cos χ` exactly.
- **Missing wedge.** In the plane of incidence (`X′ = 0`, the beam column for an unrotated detector and ψ = 0) `q_y = 0` but `q_x ≠ 0`, so χ is not zero there. With the public P08 geometry (section 2.4), the beam column reaches χ ≈ 2.2° at |q| = 0.73 Å⁻¹, 5.7° at 1.83 Å⁻¹ and 9.0° at 2.87 Å⁻¹. Smaller χ at these |q| is not measured by a flat detector (Baker et al., 2010).
- For grazing-incidence frames, every χ shown or exported by Analyze is the χ of (2.13). Transmission frames use the detector azimuth (section 6.11).

Implementation: `src/gimap/shared/geometry/q_mapping.py`, `src/gimap/features/analyze/domain/giwaxs.py`

### 2.3 Horizon, specular and Yoneda rows

At ψ = 0 on a perpendicular detector in orientation 3, equation (2.8) in the plane of incidence gives the following continuous row coordinates on the beam column.

```text
row(α_f) = y_c − L tan(α_f + α_i) / p_y                               (2.14)
row_horizon  = y_c − L tan α_i / p_y          (α_f = 0)               (2.15)
row_specular = y_c − L tan 2α_i / p_y         (α_f = α_i)             (2.16)
```

and the exit angle at a row on the beam column is `α_f = atan2((y_c − row) p_y, L) − α_i`, which is (2.8) at `X = 0`.

- **Tilted horizon.** For the full laboratory ray of section 3.7, the horizon satisfies `t · n = 0`. This is a line on any flat detector. At α_i = 0 it passes through the direct beam. For a perpendicular detector in orientation 3 its slope in image coordinates is `d(row)/d(column) = (p_x/p_y) tan ψ`.
- **Above the horizon.** The vacuum exit angle satisfies `sin α_f = t · n / |t|`. Tilted GISAXS vertical cuts select pixels individually at α_f ≥ 0 (α_f ≥ α_c for refracted q_z). At ψ = 0 on a perpendicular detector in orientation 3, the whole-row selection in (6.14) applies.

Example (GALAXI geometry of section 1.4): `row_horizon` = 638.3 and `row_specular` = 557.0. The Yoneda band of this frame lies at row 607.5, which (2.14) turns into `α_f` = 0.18°.

**Measuring ψ on one frame.** Two estimators use the calibrated rays and the valid measured pixels, without film absorption, Lorentz weighting or mirror filling. Each searches ψ from −8° to +8° in steps of 0.1°. The first uses the horizon, a straight line on the detector: it scores the intensity drop across that line in strips of columns near the horizon. A free offset lets the observed edge lie above or below the geometric horizon (for example at a Yoneda band). Leaving out contiguous groups of strips shows how much the slope depends on the part of the edge used.

At fixed vacuum |q|, rays on opposite sides of the incidence plane have equal |χ|. Write their laboratory azimuths from vertical as β = atan2(X,Y). For each strong ring, the second estimator minimises the mean of `[I(ψ+β) − I(ψ−β)]²` over the same measured pairs of angular bins at every trial ψ. A ring with a flat profile, an ambiguous minimum or too little coverage on both sides gives no estimate. The uncertainty includes angular sampling, correlated sector residuals and differences between rings. In GISAXS the second estimator fits the direction of a narrow central specular rod in laboratory coordinates.

A shadow edge, Yoneda band or specular rod alone can give the roll. A tilted fibre axis gives the same ring symmetry as a rolled substrate. A GIWAXS ring estimate is therefore applied only when the edge also lies three standard errors from zero and agrees with the rings, or when the user states that the fibre axis is the surface normal. Conflicting estimates give no roll. Two estimates with standard errors s₁ and s₂ agree when `|ψ₁ − ψ₂| ≤ 2√(s₁²+s₂²)`; they are then averaged with inverse-variance weights. Both come from the same frame, so the error of the mean is the larger of the smaller single error and half their difference. A disagreement is recorded with both estimates. Automatic analysis uses a roll supplied for the run or set in Analyze (zero included) and keeps a nonzero roll of the resolved geometry. Otherwise it applies the frame estimate when `|ψ| ≥ 3s`. **Measure from frame** in Analyze's Geometry step applies a measured ψ under the same condition; a smaller one is shown but not applied, and the current ψ stays. The incidence angle measured at the same time (below) uses the ψ applied. The errors assume a correct detector calibration.

Implementation: `src/gimap/shared/geometry/detector_geometry.py`, `src/gimap/features/analyze/domain/gisaxs.py`, `src/gimap/features/analyze/domain/giwaxs.py`

**Measuring the external incidence angle.** The direct beam, pixel pitches and detector rotations define a ray for each pixel. Write its components as (b, x, z) along the beam, across it and up in the plane of the rolled sample normal. On the horizon the exit angle is zero, giving αᵢ = atan2(z,b). For an on-axis specular reflection the ray has turned through 2αᵢ, giving αᵢ = ½ atan2(z,b). A GISAXS band at a known material critical angle α_c satisfies (z cos αᵢ − b sin αᵢ)/|r| = sin α_c. On the incidence plane this gives αᵢ = atan2(z,b) − α_c. For a band from a multilayer, choose the interface. For a selected material of the table of §9.17 (a substrate or a polymer film), the program computes α_c ≃ √(2δ) in radians from the density and the wavelength-dependent forward scattering factors given there. Outside the table's 4.895–30 keV the band is left out, the report says why, and the other estimators still run. A known α_c can also be entered directly.

The shadow fit finds its intercept with the input αᵢ set to zero. Its error includes sampling, leaving out contiguous detector strips, and the shift when only strips near the beam are used. The specular search tests incidence angles of 0–3° and needs a localized peak on the calculated ray, above both flanks, by at least six times the noise of that excess: the noise along the unbroken stretch of the ray and the noise in the 15 samples on either side of the peak, whichever is larger. A quiet beamstop or the sample's shadow in the stretch would otherwise lower the noise, and a fluctuation of 0.5 % on a bright band would count as a spot. A diffuse band that crosses the axis brightest at q_y = 0 (the Yoneda band of a film with long lateral correlations, above all when a beamstop hides the specular spot) rises in the side strips too, a reflected beam does not: a candidate is rejected when the side strips rise there, above their lowest level within two of its widths and three samples on either side, by as much as the candidate stands above them. The spot's row gives αᵢ, so the region connected to the maximum above half of it must span at least two pixel rows: the reflected beam is the image of the incident beam, spread by its height and divergence, the sample's curvature and the detector's point spread, while a hot pixel, a read-out spike or a one-row streak stays above half maximum in one row only. Across the axis two columns above 15 % of the peak suffice, since a narrow synchrotron beam can fill one large pixel at half maximum, and the brightest pixel may hold at most 55 % of the excess over the flanks summed in the 7 × 7 pixels around it. A beamstop that hides the lower part of the spot does not disqualify it; the visible maximum is located. A film's thickness fringes along the rod at q_y = 0 are maxima on the same ray, and with the reflected beam behind a stop the brightest of them would pass for it; the reflected beam outshines the diffuse scattering around it by orders of magnitude, while a fringe has neighbours of a similar strength. A candidate is therefore rejected when other maxima on the ray lie at nearly even distances (within a quarter): one on each side at about the same distance d, each at least 0.35 of its prominence, or the next two on one side at about d and 2d, the nearer at least 0.35 and the farther at least 0.2 of it (fringes fade by about half from one to the next); and a candidate no more prominent than the nearest maximum rejected so at a smaller angle is rejected too (the top fringe of a series, alone in a stretch between detector gaps, has no neighbours there; fringes fade towards larger angles, so a reflected beam weakened by a stop above bright fringes near the Yoneda band is still found). To reject Bragg arcs it follows the cone of constant |q|: after subtraction of a local radial background, the peak is rejected when either side keeps at least half the axial signal at 1.5–3 radial widths. In GIWAXS it is rejected too when a ring goes on at its scattering angle away from the axis: the median of the pixels on the cone 20–45° to either side of the axis, within ±0.25 radial widths of the peak's radius, stands above the mean of the medians 1.25–1.75 widths inside and outside it by more than five errors of that difference (each pixel counted once, at least 20 on each side, so that a background falling with 2θ and seen on one side only does not pass as a ring; in a frame of counts the pixel spread is taken as at least √max(level, 1), the counting noise, so that a one-count step in a sparse frame is no ring). The reflection of edge-on layers on the surface normal (the (100) ring of a lamellar polymer) sits on the specular axis like the reflected beam, but the isotropic part of its ring goes on around the detector; the reflected beam has no ring. Were the peak the reflected beam, the cone would meet the horizon at 60°; the test is made only when the samples lie within a fifth of the scattering angle of the peak's radius (closer to the direct beam the inner ones would reach the horizon well inside 45°), and not in GISAXS, where the cone crosses the Yoneda band. A compact diffraction spot exactly on that ray, without a ring, can still pass as a specular reflection. The specular error is half the larger of one sampling interval and FWHM/2.355 of the peak, in scattering angle. The GISAXS band uses the off-axis Yoneda estimate; its width and row sampling give its error, and its illuminated flank does not also count as a shadow. A specular candidate at the band's row, within two of their combined row errors, may be the band's crest on the axis: a film with long lateral correlations is brightest at q_y = 0, and a beamstop that hides the reflected beam leaves the crest the brightest feature on the axis. With α_c given, such a spot gives no αᵢ of its own; the band gives the angle of that row, and a reflected beam that does fall on the band (αᵢ = α_c) would otherwise count as two features. With no α_c it stays the specular estimate, and the report says that it is the reflected beam only if αᵢ equals the band's α_c. Since the layer that makes the band decides the angle, the report also gives the αᵢ the band would give for each substrate of the table (§9.17).

The program takes the largest set of estimates in which every pair agrees within three combined standard errors. When that set is unique, it reports their inverse-variance weighted mean. The error of the mean is at least the smallest single error and grows with excess scatter between the methods. A selected angle must exceed zero by more than three standard errors. The errors assume a correct calibration, feature identification and supplied critical angle. The weight of estimator j is (1/sⱼ²)/Σ(1/sₖ²) over the selected estimates. The report names an estimator with a weight of 90 % or more, for example a single specular-like spot. A feature corroborates the selected angle when it belongs to the selected set and lies more than three of its own standard errors both above zero and from the nominal angle (from zero when there is none). The selected angle replaces a nominal angle only when at least two features corroborate it: one misidentified feature (a compact diffraction spot on the specular axis, a spot at the edge of a beamstop shadow) can carry almost all of the weight. With fewer, the nominal angle is kept (decision `uncorroborated`), and the report names the feature, its value and how to adopt it. Without a nominal angle the selected angle is used; when fewer than two features corroborate it, the report lists it as a point to check. On the public P08 frame, for example, the specular spot gives 0.501 ± 0.012° and the shadow edge 0.65 ± 0.57°, which does not resolve the angle: an entered 0.075° (the value of the example notebook) is kept and the frame value is offered. On the public GALAXI frame the specular spot gives 0.4615 ± 0.0042°; with the Si substrate named for the Yoneda band, the band gives 0.444 ± 0.026°, and both exclude an entered 0.2°. The near-beam intercept checks the full shadow trace. The JSON keeps the individual estimates (also when none is selected), the calibrated direct beam, the unsmoothed spot and flank intensities, and the strongest edge position of each strip used.

### 2.4 GISAXS or GIWAXS

When a frame has a geometry, Analyze proposes the technique from the largest scattering angle on the detector. For a flat detector that angle is reached at a corner, so the four pixel corners of the frame are tested:

```text
2θ_max = max over (x, y) ∈ {0, W} × {0, H} of atan2( √( ((x − x_c) p_x)² + ((y − y_c) p_y)² ), L )      (2.17)
```

where `W` and `H` are the numbers of columns and rows. The frame is GIWAXS when `2θ_max > 20°` or when the detector reaches `q_max = 4π sin(θ_max)/λ > 1.5 Å⁻¹` (spacings below 4.2 Å, as at a short wavelength), and GISAXS otherwise. A GISAXS set-up with a Pilatus 2M at 1.46 m and λ = 1.03 Å reaches about 10° and 1.1 Å⁻¹. A high-energy frame (60–100 keV) taken a few metres from the sample reaches q of 2–3 Å⁻¹ and is taken as GIWAXS; choose **GISAXS** in the top bar when its small-angle part is the one to analyse. The user can force either mode; Analyze then points out when the forced mode disagrees with this rule. Without a geometry nothing is reduced. `tools/gimap_agent.py` uses the same rule (`--technique` forces it).

**SAXS/WAXS in transmission.** A powder calibrant measured in transmission at a SAXS distance would be GISAXS by this rule. Analyze's Auto therefore takes a frame as transmission (mode **SAXS**, SAXS/WAXS in transmission, section 6.11) when no incidence angle is known (none set, and 0° in the geometry) and either the file name names a standard (the words `agbh`, `agbe`, `behenate`, `lab6`, `ceo2`) or the rule gives GISAXS and the frame shows three or more complete rings by the test below, or it scatters below the beam about as strongly as above it (the symmetry test below). An incidence angle above 0 always means grazing incidence. The mode can also be chosen by hand. The tests run once per frame and beam centre (`analyze/application/technique.py`).

The ring test averages the valid pixels in 1-pixel rings about the beam centre and in 24 sectors of 15°. A ring is a maximum of the ring average that exceeds its 61-pixel running median by 6 robust σ and by 30 % of that median, and is at most 25 pixels wide at half height. It is complete when the detector covers at least 90° of azimuth at its radius and at least 80 % of the covered sectors show 30 % of its height above their own background. With three or more complete rings Analyze reduces the frame in transmission. A complete ring is also *sharp* when its FWHM is at most 0.08 of its radius and at most 0.25 of the distance to the nearest other complete ring, as the Bragg rings of a powder, a calibrant or an ordered mesophase are (the orders √3 and 2 of hexagonally packed cylinders are 0.27 of the first ring's radius apart). The maxima of a particle form factor are not: each is 0.32–0.40 of their spacing wide, and spheres with a 0.3–3 % spread of radii give complete rings but no sharp ones. With three or more sharp complete rings and no incidence angle, the automatic analysis fits their peaks (§6.13) and gives no R_g or Porod exponent, which describe particles (`analyze/domain/ring_frame.py`, `assistant/application/ring_frames.py`). The public silver behenate frame has five complete rings, all sharp; the public GALAXI GISAXS frame none. At wide angles the rule above gives GIWAXS and Auto keeps it: a polycrystalline film at grazing incidence shows complete sharp rings too (seven on the public P08 MAPbI₃ frame). A transmission frame at wide angles is analysed in transmission when **SAXS** is chosen.

The symmetry test is for a sample in transmission without sharp rings (particles in solution, a polymer), which
scatters as strongly below the beam as above it; at grazing incidence the sample shadows everything below its
horizon. At every 1-pixel radius about the beam centre it takes the pixel median within 45° of straight up and
within 45° of straight down, each above the frame's 1st percentile. A radius counts when the upper median reaches
5 % of its 95th percentile over the radii and 5 times the pixel noise (1.4826 times the median absolute deviation of
the darkest quarter of the pixels): the beam stop and the flat far field are left out. With at least 12 such radii,
the frame is taken as transmission when the 25th and the 75th percentile of the ratio lower / upper both lie
between 0.5 and 2. The public GALAXI GISAXS frame gives a median ratio of 0.25 (quartiles 0.10 and 0.43), the public
silver behenate frame 1.00 (0.97 and 1.02), the P03 GISAXS frames of the test data 0.00. A median below 0.35 counts
as evidence of grazing incidence. With fewer than 12 radii (a detector that hardly covers what lies below the beam)
the frame tells neither, and choosing **SAXS** for it is not pointed out as disagreeing with Auto
(`analyze/domain/ring_frame.py`, `below_beam_ratio`).

Examples from the public data: the GALAXI frame reaches `2θ_max` = 5.3° (GISAXS). The P08 GIWAXS frame (`giwaxs_p08_mapi`, PerkinElmer 2048 × 2048 px, `p` = 200 µm, `λ` = 0.6888 Å, `L` = 811.8 mm, direct beam (545.5, 1826.9) px from its `.poni`, `α_i` = 0.075°) reaches 30.2° (GIWAXS).

The choice decides the reduction (chapter 6). Mirror filling and the intensity corrections are applied only to GIWAXS frames.

Implementation: `src/gimap/features/analyze/domain/classification.py`

### 2.5 What the q map does not model

Analyze, the q map included, leaves out these effects or applies them only when chosen:

- **Refraction and the distorted-wave Born approximation (DWBA).** `q_z` is the kinematic vacuum value unless the film's critical angle is given (section 2.6). No reflected-wave terms of the DWBA are computed.
- **Detector tilt and rotation** are included: all three rotations enter the pixel rays, q, χ, the solid angle and the polarisation factor (section 3.7). Geometry Calibration fits rot1 and rot2 (section 3.8).
- **Sample azimuth.** The sample axes are fixed by the surface normal and the incident beam. A crystallographic azimuth about the surface normal needs separate information.
- **Parallax and sensor thickness.** A pixel is its centre; there is no depth of interaction and no pixel splitting.
- **Flat field and efficiency.** A flat field (detector response) divides the frames only when one is chosen (section 4.10; off by default). No detector-efficiency, air or window absorption correction is applied.
- **Absolute intensity.** Normalisation by exposure time, monitor, transmission and thickness, and calibration in cm⁻¹, are optional (section 4.12); they act after the flat-field and geometric corrections (section 4.10 and chapter 5). Normalising a series to a reference peak gives a relative intensity (section 6.10).
- **Beam properties.** Divergence, energy bandwidth and footprint are not modelled.

Implementation: `src/gimap/shared/geometry/q_mapping.py` (the only q mapping Analyze uses)

### 2.6 Refraction in the film (optional)

With **Refraction in the film, αc** ticked (**Corrections**, folded; `--critical-angle-deg` of
`tools/gimap_agent.py auto`), q_z is the one inside a film of critical angle α_c:

```text
q_z = k ( Re√(sin²α_f − sin²α_c) + Re√(sin²α_i − sin²α_c) )                                       (2.18)
```

α_f is the exit angle of the ray in vacuum (2.8). The in-plane part of the wavevector is kept at the surface, so q_x,
q_y and q_∥ do not change; |q| of (2.10) and χ of (2.13) use the q_z of (2.18). Off (the default), q_z is (2.7).

- Below α_c a wave in the film is evanescent and its term is 0. q_z then no longer tells α_f, so pixels with
  α_f < α_c are left out of the q maps, of I(q), I(χ), the sectors and boxes of GIWAXS, and the vertical GISAXS cut
  stops at the row of α_c. The horizontal cut I(q_y) does not change. With α_i < α_c the incident term is 0.
  A horizontal band that lies wholly below the α_c given — the Yoneda band at α_f ≈ α_c of the layer that makes it, so a
  band below the α_c given points to an α_c too large for that layer — is described by its exit angles and its
  vacuum q_z, and the Methods paragraph says that it lies below the critical angle assumed for refraction.
- Example: λ = 1 Å, α_i = 0.2°, α_c = 0.15°, α_f = 1.0°: q_z = 2π (0.0172549 + 0.0023088) =
  0.122923 Å⁻¹, against the kinematic 2π (sin 1° + sin 0.2°) = 0.131583 Å⁻¹.
- The model is one homogeneous film with the transmitted waves only, without the reflected-wave terms of the DWBA, a
  substrate or a depth profile. α_c is taken as given (for example from the film's density, or from the Yoneda band,
  section 2.3). A wrong α_c moves q_z most near α_f ≈ α_c.
- **From composition…** beside the field computes α_c = √(2δ) from a formula and density (a common material fills
  both, and two can be mixed by volume) or from a phase in Phases (9.17); a phase gives the density of its crystal, the α_c of a dense film (a film with pores or ligands has a
  smaller one). The record keeps where α_c came from (`corrections.critical_angle_source`), and the Methods paragraph
  names it (a composition, the crystal, the Yoneda band, tabulated constants; never a file name). The field starts at
  0.15°, a value of no film: ticked with that value neither typed nor computed, the source reads *the field's default,
  not entered*, a warning says so, Run Automatic Analysis lists it under *Needs attention* and Methods calls it the
  program's starting value.
- The value is a setting of the measurement, kept with the Analyze settings and not in the instrument profile. The
  record gives it as `geometry.critical_angle_deg` (0: kinematic), `geometry_convention` says what q_z is, the CSV headers of
  the command line name it, and the automatic report's *q* decision reads *q_z corrected for refraction in the film
  (αc = …)* (sections 7.9, 8.6).

- **Without α_c.** Run Automatic Analysis (a point to check) and Fit Peaks in a Window (Analyze menu; a line under the
  table, for a curve that can hold peaks along the surface normal: the full ring, the out-of-plane sector, a region
  not confined to |χ| ≥ 70°) say how far refraction can move q_z when 0 < α_i < 2 α_c,max, with α_c,max = 0.25° × λ/Å
  the largest critical angle of common films (organic films 0.10° × λ/Å to lead-halide perovskites): the
  difference of (2.7) and (2.18) at the lowest significant peak taken along the normal,
  k Σ (sin α − Re√(sin²α − sin²α_c,max)) over the incident and exit angle. On a sector or region that does not reach
  the normal, the nearest |χ| = χ_n of the cut is used instead: the shift of |q| is Δq_z(q cos χ_n) cos χ_n (to first
  order), and the line names χ_n. With α_c given, Fit Peaks says *q_z
  corrected for refraction in the film (α_c = …)*. Example (a synthetic lamellar film, λ = 1 Å, α_i = 0.15°,
  α_c = 0.12°, d = 15.0 Å along the normal): with α_c the out-of-plane peak gives d = 15.000 Å; without, 14.763 Å
  (1.6 % too small), and the line gives the bound for α_c up to 0.25°: up to 0.017 Å⁻¹, 4.1 % at q = 0.43 Å⁻¹.
  When α_i was kept as entered against the frame's estimate (more than 3σ apart), Run Automatic Analysis also gives
  the shift at the estimate and asks to settle α_i first.
- **α_i below the α_c given.** Then the incident term of (2.18) is 0: the beam is evanescent in the film (1/e depth
  λ/(4π√(α_c² − α_i²)): a few nm well below α_c, tens of nm just below it) and q_z keeps only the exit term. Run
  Automatic Analysis lists it as a point to check (*Incidence below αc*) with that depth, and with the frame's estimate of α_i when that lies more than 3σ above α_c: rings of the
  whole film at such an α_i more often mean an α_i that is off than a surface layer.

Implementation: `src/gimap/shared/geometry/q_mapping.py` (`refracted_qz`), `src/gimap/features/analyze/domain/giwaxs.py`,
`src/gimap/features/analyze/domain/gisaxs.py`, `src/gimap/shared/refraction_notes.py`,
`src/gimap/features/analyze/application/peak_window.py`

## 3. Calibration

**Which calibration file is used.** The desktop automatic analysis (GISAXS, GIWAXS and SAXS) and Find Calibration
Automatically adopt a calibration file only when it is the one calibration in the frame's folder and its
subfolders, or when the user has chosen or confirmed it. A `.json` and a `.poni` whose distance, wavelength and
pixel sizes agree to a relative 10⁻⁶, whose beam centres agree within 10⁻³ px and whose rot1–rot3 agree within
10⁻⁶ rad (no tilt counts as zero) are one calibration: the `.json` is used, and *Decisions* says that the other
file gives the same geometry. Files that differ are reported as a conflict and need a choice. A calibration confirmed for a folder is used for the later frames of
that folder; in another folder it is preselected and needs one confirmation. A candidate found outside the frame's
folder supplies no q scale, fit or saved instrument profile until it is confirmed. When the notes name several
calibration files, a choice is needed as well; a file chosen in the window takes precedence over the notes. The
command line keeps its own search order (section 14.10).

Geometry Calibration (Tools menu) finds the beam centre, the distance and the detector tilt (pyFAI's rot1 and rot2, section 3.8) from a powder pattern of a standard. The energy and the pixel size are fixed inputs. The energy comes from the file header (or the companion NXS of a CBF) or is entered, and the record says which (`metadata.energy_source`: `file header`, `companion NXS`, `entered by user`, `imported calibration`). Without an energy, Auto Calibration does not start. The same engine runs without the window in Run Automatic Analysis and in `tools/gimap_agent.py`.

### 3.1 Calibrants

Geometry Calibration accepts the measured beam energy in keV or wavelength in Å.
For a wavelength entry it uses equation (1.1) to fill the energy field. The ring fit uses
the displayed energy in keV (five decimal places). For example, 1.0 Å gives 12.39842 keV.

| Key | Standard | Values in the code | Lines used |
|---|---|---|---|
| `agbh` | silver behenate | lamellar `d_001` = 58.38 Å | orders n = 1 … 20 |
| `lab6` | lanthanum hexaboride | cubic, `a` = 4.1569 Å | 20 lines, `N = h² + k² + l²` ∈ {1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22} |
| `ceo2` | cerium dioxide | fluorite, `a` = 5.41165 Å | 17 lines with h, k, l all odd or all even, `N` ∈ {3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40, 43, 44, 48} |
| `lab6_ceo2` | mixture | both sets | the union of both line lists |
| `si` | silicon | diamond structure, `a` = 5.4312 Å | 12 lines with h, k, l all odd, or all even with h + k + l = 4n: `N` ∈ {3, 8, 11, 16, 19, 24, 27, 32, 35, 40, 43, 48} |
| `au` | gold | face-centred cubic, `a` = 4.0782 Å | 14 lines with h, k, l all odd or all even, `N` ∈ {3, 4, 8, 11, 12, 16, 19, 20, 24, 27, 32, 35, 36, 40} |
| `al2o3` | corundum | R-3c, `a` = 4.7570 Å, `c` = 12.9877 Å | the first 20 spacings allowed by R-3c (3.4)–(3.5), from 3.4787 Å (012) |
| `cr2o3` | chromium oxide (eskolaite) | R-3c, `a` = 4.9590 Å, `c` = 13.5959 Å | the first 20 spacings allowed by R-3c, from 3.6308 Å (012) |

```text
q_n = 2π n / d_001                     (AgBH, n = 1 … 20)              (3.1)
q_hkl = 2π √(h² + k² + l²) / a          (cubic standards)               (3.2)
d_hkl = a / √(h² + k² + l²)                                            (3.3)
1 / d_hkl² = 4 (h² + hk + k²) / (3 a²) + l² / c²   (hexagonal axes)      (3.4)
−h + k + l = 3n;  l = 2n when h, k or i = −(h + k) is 0   (R-3c, obverse) (3.5)
```

- For LaB6, N = 7 and 15 are absent because they are not sums of three squares. The first spacings are 4.1569 Å (100), 2.9394 Å (110), 2.4000 Å (111) and 2.0785 Å (200); q runs from 1.5115 to 7.0896 Å⁻¹.
- For CeO2 the first spacings are 3.1244 Å (111), 2.7058 Å (200), 1.9133 Å (220) and 1.6317 Å (311); q runs from 2.0110 to 8.0440 Å⁻¹.
- For AgBH, q runs from 0.10763 Å⁻¹ (n = 1) to 2.1525 Å⁻¹ (n = 20). The relative intensities 1/n provide a weak ordering prior in the final comparison of candidate geometries (section 3.3).
- For Si the diamond structure removes 200 and 222; the first spacings are 3.1357 Å (111), 1.9202 Å (220), 1.6376 Å (311) and 1.3578 Å (400). For Au they are 2.3545 Å (111), 2.0391 Å (200), 1.4419 Å (220) and 1.2296 Å (311).
- For corundum and Cr2O3, (3.5) is the R centring and the c glide of R-3c in hexagonal axes; it removes 003, 101 and 107, among others, and keeps 300. The first corundum spacings are 3.4787 Å (012), 2.5501 Å (104), 2.3785 Å (110) and 2.1646 Å (006); q runs from 1.8062 to 5.4185 Å⁻¹ (Cr2O3: 1.7305 to 5.1916 Å⁻¹). A line too weak to be seen (006 and 202 of corundum) is missed by the match, which needs only the lines it finds.
- With the standard set to Auto, the line sets of AgBH, LaB6, CeO2 and the mixture are tried. Si, Au, corundum and Cr2O3 are fitted only when chosen or named: the 111 spacing of Si (3.1357 Å) lies 0.36 % from that of CeO2 (3.1244 Å), so either line set can match the other's rings with a distance 0.36 % off.
- The values are fixed and do not depend on temperature. The AgBH spacing equals the 58.380(3) Å of Huang et al. (1993). The LaB6 value differs from the certified lattice parameter of NIST SRM 660c (4.156826 Å at 22.5 °C; Black et al., 2020) by 1.8 × 10⁻⁵ relative, the CeO₂ value from that of NIST SRM 674b (5.41153 Å at 22.5 °C; NIST, 2017) by 2.2 × 10⁻⁵ relative.

- The cells of Si, Au, corundum and Cr2O3 are those of pyFAI's calibrant library (Ashiotis et al., 2015), which gives their sources (for Si, NIST SRM 640c–640e; for Cr2O3, NIST SRM 674b), so that a distance fitted here and one fitted in pyFAI on the same image agree. If the certificate of your powder gives another cell, the fitted distance differs by about the same relative amount.

Implementation: `src/gimap/features/calibration/domain/standards.py`

### 3.2 Ring model

The rings of a powder standard are circles on the flat detector perpendicular to the beam, centred on the direct beam:

```text
2θ = 2 arcsin( q λ / 4π )                                              (3.4)
r = L tan 2θ                    [m]                                     (3.5)
r_px = L tan 2θ / p̄,      p̄ = (p_x + p_y) / 2                           (3.6)
```

For an offset (Δx, Δy) in columns and rows, the radial scan uses
r_px = hypot(Δx p_x, Δy p_y) / p̄. Its azimuth is measured in the physical detector plane.
This applies to centre sharpness, peak detection, the guided sector search and the centre
displacement used for ranking. In array coordinates the direction of a radial vote is
(∂I/∂x / p_x², ∂I/∂y / p_y²), since both differentiation and the displacement use pixel indices.
One radial step at angle φ samples (p̄ cos φ / p_x, p̄ sin φ / p_y) in the original array.
The record marks this convention with metadata.radial_profile_unit = mean_pixel_pitch.
Joint refinement uses the two pitches separately. For a perpendicular detector, the overlay has width `2r/p_x` and height `2r/p_y`. For a tilted detector it follows contours of constant 2θ. A line with `qλ/4π > 1` cannot be reached and is refused.

Implementation: `src/gimap/features/calibration/domain/geometry_model.py`, `src/gimap/features/calibration/domain/ring_geometry.py`

### 3.3 What the engine refines and how

A uniform change of scale in both pixel pitches and detector distance leaves the ring positions in
pixels unchanged, so the ring residual does not test the absolute length scale: it rests on the pixel pitches.
The window needs both pitches before fitting. The JSON record identifies their source in `metadata.pixel_size_source`
(file header, inference from frame shape, detector model, manual input or imported calibration).
A pitch inferred from the frame shape is wrong for a cropped or binned image of the same dimensions.
The energy is not refined either. A line of spacing d lies at r = L tan 2θ with sin θ = λ/2d; at small angles
r ≈ Lλ/d, so the rings fix only the product Lλ, and a wrong energy gives a distance wrong by the inverse factor with
the same residual. At larger angles the compensation is incomplete: a relative error ε of λ changes r by the
relative amount Δr/r = ε/(cos²θ cos 2θ) instead of ε (1.48 ε at 2θ = 40°), so the lines of a wide-angle calibrant drift apart in the line
check (3.4).

Inputs: the image, the energy (λ from (1.1)), the pixel sizes, the standard or Auto, an optional estimated distance, and a distance range of 30 to 10 000 mm. Internally all positions are index coordinates (section 1.3), and so are the candidates of the result and of the exported `.json`; the window, Apply (section 3.5) and the summary of the automatic analysis shift them by +0.5 px with (1.5).

1. **Preprocessing.** Valid pixels are finite, not masked by the reader and above 0, so zero-filled gaps and apertures are left out. Percentiles and the maximum are taken on a sample of about 2.5 × 10⁵ valid pixels. When the maximum exceeds `max(20 P_99.95, 10⁶)`, the pixels at that value are dropped. Values are clipped to `[0, P_99.9]` and transformed with `ln(1 + I)`. By default a smooth background is subtracted: a Gaussian of σ = `max(6, min(H, W)/90)` px, normalised by the smoothed valid mask so that gaps do not bleed in; negative results are set to 0.
2. **Beam-centre proposals.** Up to 14 initial proposals, at least 3 px apart, each with a support between 0 and 1. They come from the direct beam and beam stop along the bright beam column, from voting of intensity-gradient lines of partial arcs (which can place a centre outside the detector), from the image centre, from the header centre (support 0.70), from 180° symmetry by phase correlation (support 0.20), and from a coarse-to-fine search for the sharpest radial profile.
   For transmission and grazing-incidence images alike, the engine also tests refined copies of up to four arc-voting proposals. It centres a radial profile on each trial position and maximises the sharpness of the rings using the brightest quarter of valid pixels. The grid step decreases from 4 to 2, 1 and 0.5 px. A refined centre is added if it lies at least 1 px from every existing proposal.
3. **Ring detection for each proposal.** The image is resampled onto 360 azimuths × 1 px radii. The radial profile is the 60th percentile over azimuth, which is robust against streaks and gaps (the plain radial mean when OpenCV is missing). The profile is smoothed with a Gaussian of σ = 1.2 px. Peaks need a prominence of at least `max(2.3 MAD, 0.08 (P_85 − median), 10⁻⁵)`, an azimuthal coverage of at least 1.5 % and a radius of at least 40 px. Peak radii stay on the 1 px grid.
   For the polar profile, let e(r,φ) be the signal above the local background along the ray at φ.
   That background is a radial Gaussian average (σ = 8 px) over valid samples. At radius r, coverage is the
   fraction of all 360 rays that are valid and satisfy e(r,φ) > max(1.5 MAD_φ(e), 0.005) in the preprocessed
   signal. An arc with similar intensity at every illuminated azimuth can therefore support a peak.
4. **Distance hypotheses and matching.** Each of the first 35 peaks paired with each standard line gives a distance by inverting (3.6). Distances inside the range are clustered within 0.8 %. At each distance, predicted and observed radii are paired in order of increasing absolute difference. For AgBH the tolerance is h = max(2.5 px, 0.012 r). For other standards it is max(3 px, 0.018 r, 0.6 w), where w is the peak width. The paired radii give L by (3.7). If any AgBH pair exceeds its tolerance after this fit, the engine removes the largest |Δr|/h and refits until the remaining pairs agree. For each centre proposal at most 50 hypotheses are kept, ordered for AgBH by the lowest matched order and then the number of matched rings, for the other standards by the number of matched rings, then by the residual. The best hypothesis of every distance band 15 % wide (bands of ln L / ln 1.15) is kept as well: at short distances the many lines of a crystalline standard coincide with noise peaks, and these chance matches would otherwise crowd out a long-distance solution that has only the few rings the detector holds (three Si rings in a detector corner at 140 mm).
5. **Preliminary ranking.** A weighted score rewards matched rings, azimuthal coverage, valid area, centre support, an unbroken run of orders and prominence, and a Gaussian prior of 20 % width around an estimated distance. A matched ring counts in proportion to its prominence up to 0.1 in the log-scaled profile (about 10 % contrast) and fully above it, so that noise-level peaks do not outweigh fewer clear rings. The score penalises the residual, inconsistent per-ring distances, unexplained inner peaks and (for AgBH) a missing first order.
6. **Joint refinement.** For up to 6 groups of proposals with up to 3 distinct distances each, the beam centre and L are refined together. Ring points are the valid pixels within `h = clip(0.012 r, 3, 10)` px of each predicted ring whose preprocessed signal reaches the 70th percentile of the annulus, at most 800 per ring. The residual (3.8) is minimised with `scipy.optimize.least_squares` (soft-L1 loss, f_scale 2 px, at most 80 evaluations). The centre may move by 5 px (direct-beam proposal), by 40 to 140 px (arc voting) or by 12 to 60 px (other proposals); L may move by ±15 %. Only `x_c`, `y_c` and `L` are free.
   Within 25 % of a supplied distance estimate, hypotheses differing by at least 1.5 % in distance may
   enter the same group's refinement. Farther from the estimate, or without one, the separation is 25 %.
   Up to 8 further hypotheses are refined too: in order of the preliminary score, each whose distance lies more
   than 25 % from every hypothesis already chosen for the same standard. With an estimate, its best hypothesis
   within 25 % is always refined.
7. **Re-matching.** At the refined centre the rings are detected again and matched at the refined L, and L is solved again with (3.7). The ring-radius RMS from this step enters the preliminary ranking.
8. **Candidate selection.** The guided ring search (below) checks up to 20 distinct geometries. When it confirms at least two lines, these lines enter the point fit. A radial peak resolved on its own also enters when the line spacing leaves less than 2 px of search half-width after its flanks and its angular support is at least 4/72 of a full circle; it takes the untested half-weight in S below. A short arc without enough supporting sectors adds no order. With fewer than two confirmed lines the radial assignments are kept. Up to five geometries go to the point fit: candidates of the guided and radial rankings and, in Auto mode, of competing standards. The search is repeated on the fitted ellipses, and a change of assigned lines starts another point fit. The record holds the SHA-256, size and modification time of the image, the energy, λ, pixel sizes, candidates and image shape. A single matched ring carries a distance-ambiguity warning.

```text
L = Σ_m u_m r_m / Σ_m u_m²,     u_m = tan 2θ_m / p̄     (r_m: observed radii in px)     (3.7)
ρ_p = [ √( ((x_p − x_c) p_x)² + ((y_p − y_c) p_y)² ) − L tan 2θ(q_p) ] / p̄             (3.8)
```

In (3.8), `(x_p, y_p)` are the integer index coordinates of ring pixel p, `q_p` the line it was assigned to, and ρ_p is in pixels.

**Guided ring search.** At a trial geometry, let (a,b,c) be the displacement in metres for one pixel step along
a detector ray, expressed along the incident beam, to its right and upwards. For a standard line q and
t = tan[2 arcsin(qλ/4π)], the predicted intersection lies at r = L t / (√(b² + c²) − a t) pixels from the beam
when the denominator is positive. This follows the ellipse on a tilted detector with either pixel aspect ratio.
The engine samples 72 sectors of 12 rays each, averaging the valid preprocessed signals at integer offsets
from each predicted r. A radial bin needs at least four valid rays. On a recognised grazing-incidence frame,
the search leaves out the specular rod and the half-plane shadowed by the sample.

The search half-width w is ⌈0.012 L t / p̄⌉, clipped to 4–12 px and narrowed where lines are close. The search
and its two background flanks together extend at most 45 % of the nearest predicted line spacing on either side.
Lines below 40 px in equivalent radius, or with less than 2 px available for w, are skipped. Each flank begins
at w + 3 px and ends at most w + 10 px from the prediction. A sector needs four populated bins on each flank
and w + 1 in the search window. Let B₋, B₊ and v₋, v₊ be the sample means and variances on the two flanks.
The peak P is the maximum of the search profile after smoothing with weights (1,2,1)/4. A sector supports
the ring when the peak lies inside both endpoints, P − max(B₋,B₊) > max(4√[(v₋ + v₊)/2], 10⁻⁵), and its
offset lies within 3 px of the median offset of the significant sectors. Acceptance needs at least four
supporting sectors and at least 20 % of the observable sectors.

**Final geometry and ranking.** With at least two matches and enough points, the engine refines the centre
and distance on the sector centroids in section 3.8. Automatic tilt refinement frees rot1 and rot2 with
at least three orders contributing centroids. Warnings about unexplained inner peaks are evaluated
again with the final orders. The comparison of ring assignments uses the following dimensionless score.

```text
S = ½ Σ_confirmed (1 + s/o) + ½ Σ_untested min(1, p/0.1) − ½ Σ_absent o/72
    − U − ln(1 + R²) + 0.2 exp[−½ ((L − L_est)/(0.2 L_est))²] + 0.1 K
```

Here s and o are the supporting and observable sector counts, and p is the prominence of an independently
matched radial peak whose predicted ring has fewer than four observable sectors. An absent line has at least
four observable sectors and fails the acceptance test. For each supporting sector, use the interval between
the smallest and largest equivalent radius r(φ) + δₛ on its valid rays at the measured peak offset δₛ.
A match from an untestable arc contributes its observed radial-scan radius. U counts independent radial
peaks of at least 30 % of the strongest prominence whose radius r lies farther from every such interval
or observed radius than max(3 px, 0.018 r) plus the beam-centre displacement since that scan. R is the final ring-point RMS
in pixels (2 when unavailable). The distance term is zero without an estimate. K is the mean sign of
(Iᵢ − Iⱼ)(pᵢ − pⱼ) over pairs of confirmed lines with tabulated intensities I and measured guided peak heights
p. K is zero when a comparison is unavailable. The engine evaluates S again on the final geometry, after any
tilt refinement and refit with newly confirmed orders. The largest S ranks first.

Wavelength, pixel size and rot3 are fixed. Powder rings measure angles to the incident beam and so cannot give a rotation about it; rot3 keeps its supplied value (default 0°). The physical rotations of a candidate are `rot1_deg`, `rot2_deg` and `rot3_deg`.

**Uncertainty.** The sector centroids from one ring can shift together. With n ≥ 3 rings contributing points,
the engine omits each whole ring in turn and refits the remaining centroids. For a parameter θ, the jackknife
variance is σ²_J = (n − 1)/n · Σ (θ_i − θ̄)², where θ_i is its estimate after omitting ring i and θ̄ is the mean
of the n estimates.

- With four or more rings, each refit varies the same parameters as the full fit. With three rings and tilt refinement disabled, each refit varies x_c, y_c and L.
- With three rings and fitted tilts, each pair of rings is first fitted with all five parameters free. All three refits must converge to finite values, have |rot1| and |rot2| below 30° and give 0.75 L_full < L < 1.25 L_full. For each refit, the solver's final Jacobian with columns normalised to unit length must satisfy s_min/s_max > √ε, where s_min and s_max are its extreme singular values and ε is double-precision machine epsilon. When these checks pass, all five parameters receive the joint ring-jackknife σ. This includes the coupling between beam centre, distance and tilt.
- If any two-ring refit fails those checks, all three pairs are refitted with both tilts fixed at their three-ring values. The full five-parameter fit gives C = s² (JᵀJ)⁻¹, where J is the Jacobian of the pixel residuals (3.17) and s² = Σ ρ_p²/(N − 5) for N centroids. Each tilt has σ = √C_ii. For x_c, y_c and L, the reported σ is max(σ_J, √C_ii). If JᵀJ is singular, only the conditional jackknife uncertainties for x_c, y_c and L are available.
- With two rings, uncertainties come from the covariance alone, with denominator N − p for p free parameters. The default fit keeps the tilts fixed, so p = 3. This is a lower bound, because the point residuals within a ring can be correlated.

The estimates assume the ring assignments are correct and omit systematic errors shared by all rings. At small
angles the rings fix `L λ / d` for a calibrant spacing d, so a relative error of λ or of the calibrant's lattice
constant changes L by the same relative amount. q computed with the same λ and that L stays right for an error of λ
but scales by `1/(1 + ε)` for a relative error ε of the lattice constant. The calibration
record gives `center_x_sigma_px`, `center_y_sigma_px`, `distance_sigma_mm` and `uncertainty_method`. The result tooltips
show these uncertainties and the instrument profile carries them into each `<stem>_analysis.json`.

**Measured coverage of calibration standard errors.** The benchmark calibrates simulated Pilatus 1M AgBh frames
with three to nine visible rings, rotations within ±3° and a distance estimate within 15 % of the truth. Every
geometry returned by the line-position check (section 3.4) was recovered: direct beam within 5 px, distance within
5 %. For x_c, y_c, L, rot1 and rot2, the interval θ ± σ held the true value in 53–69 % of the fits with four or more
matched rings, near the 62–65 % a Student t with n − 1 degrees of freedom gives for so few rings. The 95th
percentile of the tilt error √[(rot1_fit − rot1_true)² + (rot2_fit − rot2_true)²] was 0.036°.
[The calibration benchmark](../tools/benchmarks/README.md#geometry-calibration-against-pyfai-and-the-coverage-of-its-1σ)
gives the conditions and the results per ring count.

Implementation: `src/gimap/features/calibration/domain/engine.py`, `src/gimap/features/calibration/domain/preprocessing.py`, `src/gimap/features/calibration/domain/center_estimator.py`, `src/gimap/features/calibration/domain/radial_profile.py`, `src/gimap/features/calibration/domain/peak_detector.py`, `src/gimap/features/calibration/domain/peak_matcher.py`, `src/gimap/features/calibration/domain/guided_rings.py`, `src/gimap/features/calibration/domain/candidate_ranker.py`, `src/gimap/features/calibration/domain/optimizer.py`

### 3.4 Quality measures

GIMaP uses two measures of a calibration.

For a guided match, the recorded observed radius is r₀ + medianₛ(δₛ r₀/rₛ). Here r₀ = L tan(2θ)/p̄
is the equivalent radius on a perpendicular detector, rₛ is the mean predicted radius of the rays in
supporting sector s, and δₛ is the measured radial peak offset: the maximum of the sector's profile, sampled in
integer pixel steps, refined to the vertex of the parabola through it and its two neighbours (at most half a step).
Thus the record gives one radius per matched order in units of the mean pixel size. The ring-point RMS uses
individual subpixel centroids on the detector.

**Ring residual (the Geometry Calibration window).** *Ring-point RMS* gives the RMS of (3.17) for the final geometry with fixed or fitted tilt. Its tooltip gives the starting geometry on the same points. After fitting tilt, it also gives the RMS for centre and distance refitted at zero tilt on those points. *Ring-radius RMS* is shown when no point fit is recorded. The ring-radius value `rms_residual_px` is the RMS of observed minus predicted equivalent radii for the final assigned orders. It enters the confidence rating. `distance_consistency` is the standard deviation divided by the mean of the per-ring distances. `azimuthal_coverage` is the mean coverage of the matched rings. The window shows a confidence:

For the confidence thresholds below, RMS is the larger of the ring-radius RMS and the available ring-point RMS.

| Confidence | Condition |
|---|---|
| High | at least 4 rings, RMS ≤ 2 px and coverage ≥ 0.18. A free tilt fit also requires ring-point RMS < 1 px |
| Medium | at least 2 rings and RMS ≤ 6 px; or at least 4 rings, centre support ≥ 0.8, RMS ≤ 8 px and coverage ≥ 0.05; or at least 5 rings, centre support ≥ 0.8, RMS ≤ 10 px and coverage ≥ 0.015 |
| Low | otherwise |

After the point fit, an alternative solution whose score S lies more than 2 below the best solution's (about two
rings' worth of evidence on the image) is Low, whatever the table gives. When a distance estimate is given and the
solution lies more than 25 % from it, the solution warns: *The distance found differs from the estimated distance
by more than 25 %*.

For AgBh with no detected specular rod, the final sector search also tests the assigned orders
that have at least four observable sectors. With at least two tested orders but fewer than two
confirmed, the candidate is Unverified. With at least four tested, High requires four confirmed
orders each supported over at least half its observable sectors. Otherwise a provisional High
becomes Medium. The denominator excludes sectors without usable flanks or search pixels. A low
point RMS can result from fitting only the intersections of the predicted and measured rings.
The horizontal-band warning is checked again at the final beam centre.

For AgBh every order between the lowest and the highest matched order shows on the image at the true distance (the
weak orders above the last ring seen are not counted). A solution that matches fewer than 75 % of the orders in that
span is not High; at 60 % or fewer it is Low. Both warn: *Orders this solution predicts between the matched rings are
missing in the image*. A solution at half the distance matches every other order (50 %). On the public AgBh frame the
solution at 816 mm (orders 2, 4, 6, 8 and 10) is Low, the one at 1633 mm (orders 1–5) High.

An automatic assignment with too few confirmed orders is marked unverified, as a warning of the selected
candidate in a GIMaP calibration JSON and as a comment in a PONI written by GIMaP. Automatic analysis does
not adopt such a calibration for fitting or for a saved profile, and its report says why.

**Line positions (the Geometry Calibration window, Run Automatic Analysis, `tools/gimap_agent.py`).** The ring residual depends on how many rings are fitted and on what the model cannot describe. Every calibration therefore also checks where the standard's lines land in q:

1. The calibration image is integrated with the candidate geometry, canonical centre and flat detector: `q = (4π/λ) sin(½ atan2(r, L))`, with r from the pixel centres; a tilted candidate is integrated with its rotations (GIMaP's pixel→q mapping, section 3.7). Bins are 0.0015 Å⁻¹ wide, or one pixel in q at the lowest line of the standard when that is finer, `Δq_px = (4π/λ) cos θ · ½ cos²2θ · p̄/L` (a calibrant far from the detector); bins with at least 20 pixels count.
2. For every line with at least 12 such bins within ±0.025 Å⁻¹, a Gaussian on a linear background is fitted.
3. A line is accepted when the amplitude exceeds 5 times the noise (the standard deviation of the points more than 3 widths from the centre), the fitted centre lies within 0.02 Å⁻¹ of the line, and the Gaussian σ lies between 0.0008 Å⁻¹ (times the bin width over 0.0015 Å⁻¹ with finer bins) and 0.015 Å⁻¹.

The Geometry Calibration window shows, beside *Matched rings*, the largest |q_m,fit − q_m,line| / q_m,line of the
selected solution, and each line's signed value in the tooltip: the error of q the geometry gives on this image. On
the public AgBh frame at λ = 1.0 Å (section 3.8) the five orders lie at −0.077, −0.009, −0.021, +0.005 and +0.023 %
(ε = 0.027 %).
One line off alone points to a misidentified ring or an asymmetric peak; all lines off together, to a wrong
wavelength or standard. A harmonic assignment (every second order) also places its lines; the tooltip then lists
only every second line number. The guided-match offsets above are not used as errors of q: they are maxima of
sector profiles of the log-contrast image with its smooth background subtracted (made to find weak rings), and on
the public AgBH frame they lie +0.05 to +0.08 % out from these line positions. Measured on the recorded counts at the
same geometry they lie −0.01 to +0.05 % out; the rest is the difference between a sector's maximum and the centre of
an asymmetric ring.

```text
ε = (1/M) Σ_m |q_m,fit − q_m,line| / q_m,line          (M accepted lines)          (3.9)
```

| Verdict | Condition |
|---|---|
| good | ε ≤ 0.2 % with at least 3 lines |
| usable | ε ≤ 0.5 % with at least 3 lines |
| doubtful | ε larger |
| good (no line check possible) | at least 3 rings, RMS ≤ 1.5 px and confidence High or Medium |
| unreliable (no line check possible) | fewer than 2 rings |

An automatic AgBh assignment marked Unverified by the sector check is unreliable even when
individual peak positions look accurate. It cannot win a line comparison. A downgrade for partial
sector support needs independent line positions to be rated good or usable.

When AgBh assignments ranked by guided ring evidence are compared, the accepted lines of the first-ranked AgBh
solution form a reference set if there are at least three. An alternative AgBh assignment must measure every line
of that set, and ε is compared on exactly those q values, so that another harmonic assignment cannot win by fitting
a different subset. For other standards, with fewer than three reference lines, or for older records, each
candidate's ε is taken on its own set of at least three accepted lines. The record names the rule in `chosen_by`.

"Good" means agreement with the calibration image. Check in the acquisition records that the calibration belongs to the sample data. Section 3.8 compares the GIMaP and pyFAI calibrations of the public AgBh frame.

Implementation: `src/gimap/features/calibration/domain/candidate_ranker.py`, `src/gimap/features/calibration/domain/line_check.py`, `src/gimap/features/calibration/application/headless.py`, `src/gimap/features/assistant/domain/calibration_quality.py`

### 3.5 From a calibration to an instrument profile

Apply in Geometry Calibration turns the selected candidate into an instrument profile:

- the beam centre from index to canonical coordinates (1.5), the distance from mm to m, λ from the energy, and the two pixel sizes;
- `α_i = 0` for a new profile; an updated profile keeps its α_i;
- GIMaP asks before an update moves the beam centre by more than 10 px or the distance by more than 5 %;
- the detector tilt: rot1, rot2, rot3 of the candidate become the rotations of the geometry (centre and distance stay those of the direct beam);
- the profile's `source` names the standard, the time, the image, the 1σ of centre and distance, the fitted tilt with its 1σ and where the energy came from;
- the calibration in numbers (`geometry_calibration`): the standard, the lines matched, the ring-point RMS, the 1σ of distance, centre and tilt with their method, the wavelength, the line check (number of lines, mean and largest |Δq/q|, and the q range of the lines) and the largest |Δq/q| the tilt makes (section 3.8). Changing the geometry afterwards removes it. The analysis record of every frame reduced with the profile copies it, and *Copy Methods Text* states the standard, the ring-point RMS, the 1σ and the line check when the frame's distance, wavelength, beam centre and tilt are the calibration's (never the image's name).

How the 1σ of the distance enters a d-spacing: with r = L tan 2θ fixed on the detector, `Δd/d = cos²θ cos2θ · σ_L/L`
(at most σ_L/L, reached at small angles). The beam centre enters through the radius: on a full ring the shifts on
opposite sides cancel to first order; on a partial ring (a GIWAXS half-ring, a sector) of radius r it adds about
`cos²θ cos2θ · f σ_c / r`, with f = 2/π for a half-ring averaged across the horizon and f = 1 for a narrow sector
along the shift. Errors common to the calibrant and the sample cancel (a wrong wavelength the same for both); the
calibration does not cover a sample displaced from the calibrant's position along the beam, nor a different
wavelength.

Implementation: `src/gimap/features/calibration/domain/instrument_profile.py`, `src/gimap/features/calibration/domain/manual_refinement.py`

### 3.6 pyFAI `.poni` files

Analyze compares the wavelength λₕ reported by the reader with the wavelength λᵤ used for q.
For finite positive values it flags |λₕ − λᵤ| > 0.002 λᵤ, equivalent to |Eᵤ − Eₕ| > 0.002 Eₕ.
The automatic report records λₕ in `header_wavelength_A` and λᵤ in `geometry.wavelength_A`, in Å.
A header that gives λ = 1.0 Å together with a distance of 1.0 m (to a relative 10⁻⁶; the values a detector writes
when the beamline has set none), or one of the two with the other zero, not finite or missing, counts as unset and
is not compared; a wavelength or distance that is zero, not finite or missing is not compared either. A single value
of 1.0 beside a real other value is compared as usual.
A CBF or EDF wavelength hint does not supply an acquisition energy for automatic replacement.

For a file calibration with known energy E₀ and acquisition energy E, automatic analysis uses
λ = hc/E if |E − E₀| > 0.002 E. It carries the calibration distance, beam centre, detector tilt
and both pixel pitches at their original precision. The energy replacement precedes any GISAXS
symmetry adjustment. The original wavelength stays in the calibration record. A desktop automatic
match is rechecked when the frame energy changes beyond this tolerance or an earlier energy
override is no longer supplied. With no explicit answer or frame header energy, different
energies in the notes pause desktop analysis. The parser accepts values from 1 to 200 keV and
compares them to the first reading with an absolute tolerance of 0.001 keV.

Run Automatic Analysis, `tools/gimap_agent.py` and Analyze (**Load .poni…**, and the `.poni` beside a frame, section 1.4) accept a pyFAI `.poni` file as the geometry. Its PONI is converted to the direct beam with the relations of pyFAI's `getFit2D` (the Fit2D geometry; Hammersley, 2016):

```text
x_c = (poni_2 − L_poni tan rot_1) / p_2                                     (3.10)
y_c = (poni_1 + L_poni tan rot_2 / cos rot_1) / p_1                          (3.11)
L = L_poni / (cos rot_1 cos rot_2)                                           (3.12)
tilt = arccos(cos rot_1 cos rot_2)                                      (3.13)
```

- `L_poni` is the normal distance in metres. Equations (3.10)–(3.11) give the beam centre in orientation 3. For a detector of width W and height H, orientation 1 uses `(W − x, H − y)`, 2 uses `(x, H − y)`, 3 uses `(x, y)` and 4 uses `(W − x, y)`. These transforms act on continuous corner coordinates. A reversed array index uses `N − 1 − i`. GIMaP applies the same signs to pixel displacements before the rotations. If an axis is reversed, its dimension must be available from the detector configuration, a known detector shape or the frame. Unsupported orientation values are rejected.
- The pixel sizes come from `PixelSize1/2`, from `detector_config`, or from a known detector name (Pilatus 172 µm, Eiger 75 µm, PerkinElmer 200 µm, Lambda 55 µm, MAR345 100 µm, Jungfrau 75 µm). The wavelength is converted from m to Å.
- The rotations go into the geometry with the direct beam and the distance (section 3.7); the instrument profile also keeps the file's distance, PONI, rotations and pixel sizes (`tilt` in `instrument_profiles.json`; `dropped_tilt` in profiles saved by 0.2.0 development versions, still read). Above 0.5° the file's inspection notes the tilt.
- Analyze compares the stated detector dimensions and pixel sizes against the frame. **Load .poni…** reports a shape mismatch or a pixel size differing by more than 1 % from the header. Automatic loading skips incompatible files. A file without a wavelength needs one typed. Run Automatic Analysis requires matching ordered dimensions for flipped detectors. The signed ray coordinates of all four orientations agree with pyFAI 2026.9.0.
- **Writing.** Analyze and Geometry Calibration export PONI 2.1 with the pixel sizes, frame shape, detector orientation, normal distance, PONI coordinates, rotations and wavelength. Undo the orientation flip before applying the inverse of (3.10)–(3.12). The default orientation is 3.

```text
L_poni = L cos rot_1 cos rot_2,   poni_2 = x_c p_2 + L_poni tan rot_1,   poni_1 = y_c p_1 − L_poni tan rot_2 / cos rot_1      (3.16)
```

  Reading a written file gives the geometry back to rounding (the q of every pixel to 10⁻¹²). GIMaP stores ψ and available measurement details in `# GIMaP sample_roll_deg` and `# GIMaP sample_roll_measurement` comments. pyFAI’s detector angles keep their usual values. α_i is no part of a `.poni`.

Examples from the public data: the P08 file gives (545.46, 1826.95) px, `L` = 811.77 mm, tilt 0.31°; the pyFAI AgBh file gives (179.98, 263.86) px, `L` = 1583.31 mm, tilt 0.57° (note); the Xeuss file gives (7.05, 589.49) px, `L` = 147.58 mm, tilt 6.06° (note).

Implementation: `src/gimap/shared/geometry/poni.py`, `src/gimap/features/assistant/domain/calibration_files.py`, `src/gimap/features/analyze/application/geometry_files.py`

### 3.7 The detector tilt of a `.poni`

Automatic analysis also uses these rotations for GIMaP calibration JSON. The selected candidate's
`rot1_deg`, `rot2_deg` and `rot3_deg` are converted to radians before computing q; a rotation that the
file does not give is zero. The stored distance in mm is along the direct
beam. The PONI distance is the perpendicular distance.

A `.poni` tilt is part of the geometry: the rotations rot_1, rot_2, rot_3 are stored with it (`rot1_rad`,
`rot2_rad`, `rot3_rad`) and every pixel is placed where pyFAI places it. pyFAI's vector from the sample to the
centre of pixel (row i, column j), with `p_1 = (i + ½) p_1 − poni_1`, `p_2 = (j + ½) p_2 − poni_2` (the pixel sizes
`p_1`, `p_2` of the file), `c_k = cos rot_k` and `s_k = sin rot_k`, is

```text
t_1 = p_1 c_2 c_3 + p_2 (c_3 s_1 s_2 − c_1 s_3) − L_poni (c_1 c_3 s_2 + s_1 s_3)
t_2 = p_1 c_2 s_3 + p_2 (c_1 c_3 + s_1 s_2 s_3) − L_poni (−c_3 s_1 + c_1 s_2 s_3)            (3.14)
t_3 = p_1 s_2 − p_2 c_2 s_1 + L_poni c_1 c_2
```

with `t_3` along the beam. The vector is linear in the pixel position and vanishes across the beam at the direct
beam (3.10)–(3.11), at distance L (3.12). GIMaP therefore writes it relative to the direct beam:

```text
(along the beam, right, up) = L ê_beam + X ĉ + Y r̂                                          (3.15)
ĉ = M ê_2,   r̂ = −M ê_1,   M = R_3 R_2 R_1,   laboratory axes (t_3, t_2, −t_1)
```

Equations (3.14)–(3.15) show orientation 3. For orientations 1, 2 and 4, apply the row and column signs of section 3.6.
X and Y are the displacements (1.3), (1.4) from the direct beam, ĉ the direction of the detector columns and r̂
that of its rows upward. Without rotations in orientation 3, (3.15) is `(L, X, Y)`. Every quantity of a pixel comes from this vector: q of
(2.8), 2θ and χ, the exit angle of a row, the solid angle `(L / |t|)³` and the polarisation factor (section 5).

- **Ray intersection.** Let `n = ĉ × r̂` and `b = (L, 0, 0)`. A laboratory ray `u` reaches the detector at `s u`, where `s = (n·b)/(n·u)`. A finite positive s is required. Project `s u − b` onto the two signed detector axes to obtain the pixel displacements. Mirror filling and XRR use this same intersection.
- A beam centre moved later (the GISAXS symmetry axis, a centre set by hand) moves the detector in its own plane;
  the rotations stay.
- `tools/benchmarks/pyfai_comparison.py` compares with pyFAI 2026.9 on the four public frames, tilts 0 to 6.06°:
  |q|, 2θ, and q∥ and q_z against pyFAI's fiber units `qip` and `qoop` (sample orientation 4) agree to 10⁻¹³. The
  solid angle agrees to 10⁻⁷ up to one constant (pyFAI normalises to the PONI, GIMaP to the direct beam), the
  polarisation factor exactly.
- pygid (0.2.20) places pixel i at i·p from the PONI; pyFAI and GIMaP place it at its centre, (i + ½)·p. With
  GIMaP's direct beam moved by half a pixel along both axes, q∥ and q_z of every pixel agree with pygid's to 10⁻¹⁵;
  without the shift they differ by up to 2.4 × 10⁻³ Å⁻¹ (`tools/benchmarks/pygid_comparison.py`).
- Leaving the tilt out would put |q| off by up to 0.20 % on the P08 file (tilt 0.31°) and 6.3 % on the Xeuss file
  (6.06°, at the corner farthest from the beam). Rot3 alone leaves |q| unchanged and turns χ by rot_3.
- The automatic analysis lists the tilt under *Decisions* (`detector tilt: 6.06° in the geometry`), and the
  Geometry step and its summary say `detector tilt 6.06°`. The record has the rotations in `geometry`.
- Profiles saved by 0.2.0 development versions kept the tilt beside a flat geometry (`dropped_tilt`); they are read with the tilt
  in the geometry. The Detector geometry dialog of Analyze has fields for rot1, rot2 and rot3 (degrees).
- **Checking rot3 with a GISAXS frame.** In **Geometry ▸ Check rot3**, pick two distant points on the observed rod. On the plane of incidence the exact condition is `q_y = k X′/|t| = 0`. The signed magnitude q∥ includes q_x and can be nonzero along that plane. For the two rays, the tool holds ψ fixed and solves `ΔX′ = 0` as rot3 varies, taking the solution nearest the current angle modulo 180°. Both endpoint q_y values test the beam centre as well. Enter the angle in the geometry dialog. A second pair on the horizon or the same Yoneda band tests Δα_f = 0 using (2.8).
- The initial ring search before tilt refinement still assumes a perpendicular detector. A horizontal cut defined by detector rows can also mix exit angles (section 6.7).

Implementation: `src/gimap/shared/geometry/detector_geometry.py` (`in_plane_axes`),
`src/gimap/shared/geometry/q_mapping.py` (`lab_rays`), `src/gimap/shared/geometry/instrument_profile.py`,
`src/gimap/shared/geometry/detector_tilt.py`

### 3.8 Detector tilt from the rings of the standard

A detector that is not perpendicular to the beam turns the rings into conic sections. After the centre-and-distance
fit (section 3.3, steps 1–7), the sector centroids determine the direct beam `(x_c, y_c)` and the distance `L`. When tilt refinement is enabled they also determine rot_1 and rot_2. Rot_3 stays at its supplied value (default 0°). The geometry is GIMaP's (1.3)–(1.4) with (3.15), the one
Analyze uses, so a calibrated geometry and the q of Analyze agree by construction.

**Ring points.** For each matched ring of q_m, the valid pixels within `h = 2 clip(0.012 r, 3, 10)` px (first pass)
or `clip(0.012 r, 3, 10)` px (later passes) of the ring of the current geometry are split into azimuthal sectors
about 2 px of arc long (36 to 720 per ring). Each pixel has weight w = max(0, I − I₂₅), where I is the measured
detector intensity and I₂₅ is the sector's lower quartile. A sector needs at least three valid pixels,
including one at an offset ≤ −h + 1 px and one at ≥ h − 1 px in the residual coordinate (3.17). These
conditions exclude profiles cut short by detector edges and gaps. Among sectors that span both flanks,
the peak weight must be positive and at least 0.3 of the median peak weight for the ring. Each qualifying
sector gives one subpixel centroid (Σ w x / Σ w, Σ w y / Σ w).

**Residual and fit.** With `t = (along, right, up)` the laboratory vector of a point (3.15) and
`tan 2θ_p = √(right² + up²) / along`,

```text
ρ_p = L ( tan 2θ_p − tan 2θ(q_m) ) / p̄                                            (3.17)
```

in pixels; for an untilted detector (3.17) is exactly (3.8). It is minimised with `scipy.optimize.least_squares`
(soft-L1 loss, f_scale 2 px, at most 200 evaluations); the centre may move by `clip(0.04 max(W, H), 12, 60)` px,
L by ±25 % within the distance range, rot_1 and rot_2 within ±30°. The points are taken again around the rings of
the new geometry and the fit repeated, four passes at most (fewer when the centre moves less than 0.01 px and the
rotations less than 10⁻⁶ rad). On the final set of points the record gives the RMS of the starting geometry (`initial_point_rms_px`) and the fitted geometry (`point_rms_px`). A tilted fit also reports `untilted_point_rms_px` after fitting centre and distance on these points with rot_1 = rot_2 = 0.

**Tilt direction.** Opposite tilts can give similar distances but different outer arcs. For a fitted tilt
with at least three assigned rings and ring-point RMS ≥ 1 px, the engine retries the same orders from
(rot_1, rot_2) multiplied by −1, 2 and −2 in turn, clipped to ±30° per axis. Each trial starts from the
original point fit. Acceptance requires a lower point RMS and a higher ranking score, retaining all orders
contributing points, all confirmed assigned orders and at least their total sector support. Retries stop
on reaching a point RMS below 1 px. The calibration metadata `tilt_restarts` gives each accepted change
as [rot_1 (°), rot_2 (°), point RMS (px)] before and after, with zero-based order indices. The 1 px
threshold flags a discrepancy on the pixel scale.

**Bright ellipse as a starting point.** If the leading solution is below High, AgBh is among the
standards searched, tilt fitting is enabled and no specular rod is detected, a separate proposal uses
valid raw pixels at or above percentile 99.94 (120 to 50,000 points). Coordinates use mean pitch
as the length unit. On coordinates x relative to the sample mean of these pixels, fit
xᵀ H x + dᵀ x = 1 with Cauchy loss (scale 0.04, at most 60 evaluations). Require positive H with
eigenvalue ratio ≤ 2, semiaxes a ≥ 1.03 b and b ≥ 40. After scaling both axes to the unit circle,
at least 90% of points must have radial error ≤ 1.5/b and populate at least 32 of 36 angular bins.

For each of the first three orders let t = tan(2θ), h = (b/a)² and u be a physical offset from the
direct beam (row coordinate down). If g is the in-plane projection of the incident direction,
|u|² − (g·u)² = t² (L + g·u)². Hence |g|² = (1 − h)/(1 + t²), L = (b/t) √[h/(1 − |g|²)].
Try both signs of the major axis for g = (−cos(rot2) sin(rot1), sin(rot2)). Subtract t² L g/h
from the ellipse centre to obtain the direct beam. Enforce the distance range and ±30° per axis.
Before and after point refinement each of orders 1–4 must be supported by at least 36 of 72 sectors.
The fit must use four or more orders, have High confidence, beat the previous score and improve any
previous point RMS. The five highest scoring candidates are retained. The field `center_method`
identifies this starting point as `bright ellipse`.

**When.** The point fit needs at least 30 accepted centroids on at least two distinct orders. With the
window's **Refine rot1, rot2** option enabled, tilt is fitted when three or more orders contribute centroids
after the sector checks. With two contributing orders, or with the option cleared, the centre and distance
are fitted at fixed tilt. An explicit engine request for `tilt="on"` allows two contributing orders.

In a calibration JSON, `metadata.ring_point_fits` stores the before and after values for each geometry and its matched lines. Headless summaries give both values directly on each solution.

**Uncertainty.** Section 3.3 gives the uncertainty for each parameter from the final set of centroids. For a fitted tilt, the record includes `rot1_sigma_deg` and `rot2_sigma_deg`.

**What the tilt changes.** Beside rot1 and rot2 the window gives the largest `|q_tilted/q_flat − 1|` over the valid
pixels of the calibration image at q at or above the lowest matched line (every second pixel in each direction), with
the tilted and the untilted detector at the same direct-beam centre and distance. It tells whether the tilt matters
for the error of q a result needs; the fitted tilt is always used. On the public AgBh frame rot_1 = −0.30 ± 0.15° and
rot_2 = 0.67 ± 0.18° change q by up to 0.15 %.

A manual centre or distance change does not refit the rings. It invalidates the assignments,
the confidence rating, both kinds of RMS and their uncertainties. The current solution is unverified.
In the JSON record `matched_ring_count = 0` means no verified assignments for this geometry and
`rms_residual_px = null` means no measured residual. The original automatic solution, when known,
is in `metadata.manual_geometry.prior_fit`. Subsequent manual edits keep that original fit.
The selected row and `selected_candidate` contain the current geometry. Intermediate changes
are not logged. A PONI comment and the instrument profile source flag manual changes.

**Validation.** From an untilted start 3 % off in distance, ring points of the public Xeuss `.poni` geometry
(tilt 6.06°) give rot_1 and rot_2 within 0.012° of the file's values. On the public AgBh frame at λ = 1.0 Å, GIMaP
matches orders 1–5 with a ring-point RMS of 0.142 px. Its direct beam lies 0.193 px from that of the independent
pyFAI calibration, and the two distances to the direct beam are 1633.473 and 1634.053 mm.

Implementation: `src/gimap/features/calibration/domain/tilt_fit.py`, `src/gimap/features/calibration/domain/optimizer.py`
(`estimate_uncertainty`), `src/gimap/features/calibration/domain/engine.py`

### 3.9 Distance from a known peak

**Analyze ▸ Geometry ▸ Distance from a known peak** changes only the sample–detector distance L, so that one peak of
the frame's I(q) whose spacing d_k is known lies at q_k = 2π/d_k. The beam centre, the detector tilt rot1–rot3 and the
wavelength stay as they are; the result is only as good as they are.

The candidates are the fitted peaks of the radial I(q) (section 7.3) within |q/q_k − 1| ≤ 0.15, nearest first. With
more than one candidate the person chooses the reflection; nothing is computed before. For the chosen peak (centre q₀,
FWHM w, local linear background b + s(q − q₀)), the pixels used are the valid ones (above the sample horizon for
GIWAXS, mirror-filled pixels excluded) with |q − q₀| ≤ w. Each has the net weight

```text
w_p = max(0, I_p − b − s(q_p − q₀))                                                  (3.18)
q̄(L) = Σ w_p q_p(L) / Σ w_p                                                          (3.19)
q̄(L) = q_k + (q̄(L₀) − q₀)                                                            (3.20)
```

where q_p(L) is the |q| of pixel p computed with distance L and all other geometry unchanged (section 2.2; the
transmission q for transmission frames). (3.20) keeps the offset between the weighted pixel mean and the fitted centre
at L₀, so a peak that is asymmetric in its pixels moves as a whole. The root is found by Brent's method in [L₀/4, 4L₀].
The uncertainty is that of the peak position alone,

```text
σ_L = |L(q_k − σ_q₀) − L(q_k + σ_q₀)| / 2                                            (3.21)
```

with σ_q₀ the fit uncertainty of q₀; it does not contain the uncertainty of the centre, tilt or wavelength, nor that
of the beam footprint on a grazing-incidence sample (its length along the beam shifts the scattering point).

The dialog states the relative change ΔL/L₀ and says when |ΔL/L₀| > 10 % (another reflection or a unit error is then
more likely than a distance error). For GIWAXS it gives the share of the weights Σ w_p at |χ| < 45°; above 70 % the
peak is mostly out of the sample plane, and without a critical angle (section 2.6) refraction shifts its q_z, so an
in-plane peak gives a distance free of that shift. The saved profile records d_k, q_k, q₀, L₀, L and σ_L. Once saved,
the peak lies at q_k by construction: refitting it checks the solution, not the geometry, and it is no longer an
independent measurement. The record lets the automatic analysis find q_k again and mark the peak as the calibration
reference (section 7.9).

The automatic analysis without the window (`tools/gimap_agent.py auto --known-peak d_k`) solves the same equations for a
GIWAXS frame after the geometry is applied and before αi and the roll are measured from the frame. Nobody is there to
choose or to look at the peak, so it solves L for every candidate in the window and counts only those with |ΔL/L₀|
within 3 % when L₀ came from a calibration (a standard image or a calibration file) or within 10 % otherwise. A sample
stands at most a few mm off the calibrant's position, about 1–2 % of a GIWAXS distance, so a larger change more likely
answers another reflection or a unit error. Exactly one such candidate sets L; candidates set aside are recorded with
their L and raise a point to check of the result, since a detector moved further than the limit would make one of them
the reflection. With two or more such candidates, none, or a frame not analysed as GIWAXS, L stays L₀ and the run asks,
listing each candidate with its L; a limit given by the person (`--known-peak-max-change`, at most the 15 % of the
window) replaces 3 % or 10 %. A peak mostly out of the plane without a critical angle is a point to check of the
result. The dialog lists the same L and ΔL/L₀ beside each candidate, marks |ΔL/L₀| > 10 % as unlikely, and chooses the
candidate when only one is within 10 %; the person confirms it. Each frame of a batch solves its own L.

Implementation: `src/gimap/features/analyze/domain/known_peak.py`, `src/gimap/features/analyze/application/known_peak.py`,
`src/gimap/features/assistant/application/known_peak_step.py`

## 4. Reading and preparing frames

### 4.1 Stored values and valid pixels

The readers apply no rescaling or offset. They use single precision except for double-precision
input or integer frames with magnitudes above 2²⁴ (16,777,216), which require double precision.
They reject integer samples outside ±2⁵³ to avoid rounding consecutive counts. A NeXus sentinel
excluded by the reader is exempt. They record the stored data type in `metadata["stored_dtype"]` (TIFF, EDF, CBF and NeXus/HDF5; a frame without this entry is treated as integer counts). Each reader also returns a mask of pixels that carry no data:

- **CBF:** non-finite or negative values.
- **EDF:** non-finite values, and `|I − Dummy| ≤ DDummy` when the header gives a non-zero `Dummy`.
- **TIFF:** non-finite values; negative codes are left to Analyze. Unsigned 32-bit samples are read as unsigned, and the value 0xFFFFFFFF (the largest of the type, the gap and bad-pixel code as in NeXus) is masked. The largest value of an 8- or 16-bit TIFF is a saturated pixel and stays data.
- **NeXus/HDF5:** the `pixel_mask` bits with a defined invalid meaning, bits 0, 1, 2, 3, 4, 6 and 8 (`0x15F`: gap, dead, under-responding, over-responding, noisy, problematic cluster, user mask); undefined bits such as 10 and the virtual-pixel bit 31 are kept. Also the largest value of an unsigned integer type (the detector's "no data" value), non-finite values, and parts of a stitched canvas that no module covers. These pixels are NaN in the data.

Analyze then decides which pixels are valid:

```text
valid(p) = finite(I_p) ∧ ¬mask_reader(p) ∧ (I_p ≥ 0 unless the stored type is floating point)     (4.1)
```

- On an integer counting detector, negative values are gap or defect codes (Pilatus writes −1 and −2) and are left out.
- On a floating-point frame (dark- or background-subtracted), negative values are data and are kept.
- **Module gaps stored as 0.** Some files (ALS 7.3.3 EDF frames, some converted TIFFs) store the gaps between the
  modules of a Pilatus as 0, which reads like a measured zero. For an integer CBF, EDF or TIFF frame of a Pilatus size
  (300K 487 × 619, 300K-W 1475 × 195, 1M 981 × 1043, 2M 1475 × 1679, 6M 2463 × 2527 pixels, width × height, also
  turned by 90°), the gaps follow from the layout: modules of 195 × 487 pixels, 17 rows between two rows of
  modules, 7 columns between two modules of a row. A gap band (whole rows, or whole columns) that holds no value
  above 0 is a gap of the file; its zeros are added to the reader's mask, and the record gives their number
  (`module_gaps_left_out`, section 14.4). A gap band that holds counts (a file that filled its gaps, or a detector
  whose modules sit closer) is left as it is, and so is a zero inside a module. The layout, not the counts, says
  where a gap can be: in a short exposure a whole detector row can be zero and still be measured.
- The rule follows the stored type, not the physical meaning of the values (section 6.4). A floating-point type counts as such in either byte order (`float32`, or `>f4` as h5py and fabio report a big-endian one).

Examples: the GALAXI frame is stored as int32 and has between 5 000 and 10 000 gap pixels at −1. The P08 frame is stored as float32 (dark-subtracted); about 9.8 × 10⁵ of its pixels (23 %) are negative and are kept as data.

**Side files.** ALS 7.3.3 writes beside each EDF a text file `<stem>.txt` with the motors and counters of the
exposure. It is read when it has the line `Motors: n` and one of the names below: `Sample Alpha Stage` gives the
nominal incidence angle αi of the frame, frame by frame, unless the image header states one (the source is recorded as
`side file <name>: Sample Alpha Stage`); `Izero`, `I1`, `GiSAXS Beamstop Counter` and `Beam Current` are offered as
monitors (section 4.12). The side file is recorded with the frame's files and their SHA-256. The motor reading is
taken as αi as it is; the frame measurement of section 2.3 compares it with the frame.

**Incidence angle from the file name.** When the person chooses it (User Manual 4.1), a frame whose header and side
file give no αi takes the angle its file name gives. The extensions are taken off first, so the dots of a number
stay. Only a number with a tag of its own counts, standing apart from other letters and digits: `ai`, `alpha`,
`alpha_i` (also `alpha-i`, `alphai`), `aoi`, `inc` or `incidence` before it, with `_`, `=` or `-` between or nothing,
or `deg` after it unless the name of another angle (φ, ψ, χ, a rotation or tilt, θ, 2θ, ω) stands before; `p` between
two digits is a decimal point (`0p20`). So run counters (`_00031`), sample names (`P3HT`, `Si100`) and beamline names
(`P08`) give nothing. A name with two different angles, or an angle outside (0, 5]°, gives none. A sum takes the angle
only when the names of all its frames give the same one. The source is recorded as `file name <name>: <word>`
(`all summed file names` for a sum). The name says what was planned when the file was named, not what the motor read;
the frame measurement of section 2.3 compares it with the frame.

Implementation: `src/gimap/features/analyze/domain/validity.py`, `src/gimap/shared/detector_io/loading.py`, `src/gimap/shared/detector_io/nexus_reading.py`, `src/gimap/shared/detector_io/module_gaps.py`, `src/gimap/shared/detector_io/side_files.py`, `src/gimap/features/analyze/application/name_values.py`

### 4.2 NeXus and HDF5 sources

NeXus files follow the NeXus format (Könnecke et al., 2015). The content of the files decides what a source is; a file name only proposes. A source is one of:

- `single_frame`: one file, one frame;
- `stack`: one file holding the whole series;
- `module_set`: one file per detector module, each with all frames (P03 Lambda 9M). Files named `…_mNN` form a set only when all hold the same dataset and module shape and carry pairwise distinct module positions (`<detector group>/translation/distance`);
- `chunked_master`: a master file whose frames are in data files (Dectris `data_NNNNNN` links, a virtual dataset, an external link);
- `no_image`: no detector image.

Every frame of a source is read by its index.

**Orientation.** A file written by the Lambda server (it has a module position, a `layout` such as `1556X516`, or "lambda" in its description, type or local name) gets the P03 Lambda transform:

1. a module stored the other way round from its declared layout (columns × rows) is transposed first;
2. the modules are placed at their translations on a canvas whose origin is translation 0 (the canvas is shifted only when a translation is negative, so that the smallest one becomes 0); uncovered parts are invalid;
3. the canvas is transposed;
4. the canvas is flipped vertically.

Every other NeXus/HDF5 image is read as stored, row 0 at the top. `metadata["transformations"]` lists what was done, for example `stitched using P03 translations`, `canvas transpose`, `vertical flip`. A header beam centre `(fast, slow)` of a single Lambda module becomes `(slow, rows − fast)` after the transform; a stitched set has no single header centre.

Implementation: `src/gimap/shared/detector_io/nexus_layout.py`, `src/gimap/shared/detector_io/nexus_modules.py`, `src/gimap/shared/detector_io/nexus_reading.py`

### 4.3 Summing frames

Sum N groups consecutive frames within a multi-frame source or consecutive single-frame
files of one format in one folder. A folder boundary closes even an incomplete group.

Frames listed with Sum N are added pixel by pixel:

```text
I_sum(p) = Σ_k I_k(p)    if p is valid in every frame k;   otherwise NaN and invalid      (4.2)
```

The running total uses double precision. The sum is stored in single precision unless a magnitude exceeds 2²⁴, in which case it stays in double precision. For integer counts a sum above 2⁵³ at a valid pixel is refused before rounding. A sum of photon counts is still photon counts, so the Poisson model of section 6.4 applies to it.

For the raw maximum, take the largest valid sum in (4.2), before automatic bad-pixel removal,
user masks and corrections. The mean rate there is max(I_sum) / Σₖ tₖ, using all header exposures
in seconds. It requires positive exposures for all frames and unambiguous units and indexing.
This can differ from both the highest individual rate and the average of the frame maxima.
A hot pixel may dominate this raw statistic. For corrected data use the detector range scan.

Both the single-sum and batch TIFFs store the raw sum with the coding of §13.3.
The count is the number of inputs to this addition. If an input is a recognised sum, `contains_sums`
flags that inputs may overlap, so the count is then not the number of distinct exposures.
Where durations can be checked individually, `first_unconfirmed_input` identifies the first
missing or invalid one in input order starting at 1. An integer sum that outgrows its
stored type uses a wider type. On reopening, the reader takes the recorded frame count and confirmed
exposure from the GIMaP sum header only when shape, type and the SHA-256 of the pixel array match.
The digest covers the pixel array only, not the header.

Implementation: `src/gimap/features/analyze/application/frame_preprocessing.py`, `src/gimap/features/analyze/domain/corrections.py`, `src/gimap/features/analyze/application/detector_sum.py`

### 4.4 Bad pixels found in the frame

Leave out hot and dead pixels (Mask step; setting `analyze.bad_pixels`) is on by default. The search runs on the frame as loaded (the sum, for summed frames), among its valid pixels, before masks and background. Let `b` be the largest value among the valid pixels of the 8-neighbourhood.

```text
hot:   I > 5 · max(b, 0) + σ    and    I − b > 10 σ                                   (4.3)
       σ = √(max(b, 0) + 1)                       (integer frames)
       σ = 1.4826 · median|Δ − median(Δ)|,   Δ = I − S_8 / 8      (floating frames)     (4.4)
dead:  I ≤ 0    and    every valid neighbour ≥ 20 counts         (integer frames only)  (4.5)
```

- A pixel needs at least one valid neighbour to be judged. In (4.4), `S_8` is the sum of the valid neighbours (invalid ones count as 0), and the robust noise is taken over the whole frame (on a sample of about 2 × 10⁵ pixels). On a floating frame with fewer than 16 valid pixels, or with a zero spread, no hot pixel is flagged.
- For the dead test, a true zero next to neighbours of at least 20 counts has a Poisson probability of at most e⁻²⁰.
- Candidates are selected first; only these are compared with their eight neighbours. On an integer frame with no valid pixel below 0 and at most 2 % of its pixels above 10 counts (a short exposure), the candidates are the pixels above 10 counts and the pixels next to one of at least 20 counts: by (4.3) and (4.5) every hot pixel, pixel of a defective line and dead pixel is among them. On other frames a separable 3 × 3 sum selects them. Both ways flag the same pixels; the first is several times faster (a Pilatus 2M frame of 0.1 s: about 30 ms instead of 230 ms).
- **Defective rows and columns.** A pixel is a line candidate when it passes (4.3) against the two pixels across the line (the pixels above and below for a row, left and right for a column), with `b` the larger of the two. A row or column is defective when it has at least 10 candidates, spread over at least 50 px, with no run longer than 10 consecutive pixels. Only the candidate pixels are left out, never a whole line. Pixels already flagged as hot are not counted again.

Anything wider than one pixel, such as a Bragg spot, a streak, a rod, the beam-stop edge or the Yoneda band, is kept. The numbers go into the record as `bad_pixels_left_out` (`hot`, `dead`, `defective_line_pixels`). Clusters of bad pixels and bad pixels of the background frame are not searched for.

Implementation: `src/gimap/shared/bad_pixels.py`

### 4.5 Masks and value limits

- **Mask order.** The editable user mask starts empty or with a loaded mask image. Edits are replayed in order for each frame. An image adds every non-zero pixel (the pyFAI convention). The shape must match the detector array, with row 0 at the top. An exclude operation adds a region and an include operation removes it. Detector validity and the automatic bad-pixel exclusions apply independently. [pyFAI mask convention](https://pyfai.readthedocs.io/en/stable/conventions.html)
- **Pixel shapes.** Test the centre of each pixel, `(j + 0.5, i + 0.5)`. Rectangle edges are included. Polygons use Matplotlib's point-in-path test. For a centre `(cx, cy)`, write `u = x − cx`, `v = y − cy`. A disk has `u² + v² ≤ R²` and an annulus has `r² ≤ u² + v² ≤ R²`. An axis-aligned ellipse with semiaxes `a, b` has `(u/a)² + (v/b)² ≤ 1`. A brush or eraser selects centres within the chosen radius of any segment of the stroke, including the endpoints. A single click gives a disk.
- **Beam-centred q annulus.** Select `q_min ≤ |q| ≤ q_max`, in Å⁻¹, where `|q| = (4π/λ) sin(2θ/2)`. The laboratory scattering angle 2θ is measured from the direct beam to the ray through the pixel centre. It includes detector tilt and both pixel pitches (section 2). The limits refer to vacuum scattering angles for any film refraction setting.
- **Value rules.** Write `I` for the finite raw value in the frame in Analyze (section 4.1), before subtracting dark or background frames. During frame summing, `I` is the sum (section 4.3). Above and below select `I > T` and `I < T`. An absolute threshold is in the frame's units. A relative threshold is `T = k × median(I)`, computed over detector-valid pixels remaining after automatic bad-pixel removal and preceding user edits. The saturation rule uses `I ≥ S` with an explicitly supplied saturation level. The negative rule uses `I < 0`.
- **Beam stop.** Find beam stop traces the shadow as one exclude polygon, a fixed edit replayed unchanged on every frame. On the raw frame `I` of the value rules, with the automatic bad pixels left out, each valid pixel gets the mean `Ī` of the valid pixels of its 3 × 3 neighbourhood, so that a gap does not darken its neighbours. The shadow is the 8-connected set of pixels with `Ī < T` that meets a disk of 20 px about the beam centre. At grazing incidence it is limited to the pixels above the sample horizon (α_f > 0) and seeded also where the plane of incidence meets the horizon and at the specular beam: below the horizon the sample's own shadow is as dark as the stop. The set is dilated four times with the 3 × 3 square and its outer outline, through the centres of the outermost pixels, is simplified to within 1 px: the shadow, any bright spot inside it (the direct beam through a semi-transparent stop), a margin of 2 px for the half-lit edge and 1 px that the mean can lose next to a bright edge. The suggested `T` comes from the pixels within 0.15 of the detector's smaller side of a seed, counted from their darkest level `I₀` (the 0.5th percentile of `Ī`: zero, a pedestal, or below zero after an offset). Otsu's method on `log₁₀(max(Ī − I₀, 0) + f)`, with `f` = 10⁻³ × the median of `Ī − I₀` (its 90th percentile when the median is 0; a stop and its holder can cover less than 5 % of these pixels), splits them into a dark and a lit group (the middle of the range of best splits). Then `T = I₀ + max(2d, s)`, not above the split, with `d` the 99th percentile of `Ī − I₀` over the dark pixels whose whole 3 × 3 window is dark and `s` the smaller of the 1st percentile of the positive `Ī − I₀` and `f/10` (a shadow of exactly zero counts has no spread): just above the shadow, since the holder runs out into a far field weaker than the lit pixels near the beam. No `T` is suggested when the two groups' medians differ by less than a factor of 4 on that axis, or when fewer than 20 dark pixels have a wholly dark 3 × 3 window (scattered dark pixels of the noise, no shadow). At grazing incidence none is suggested either when the median `D` of `Ī` over the dark group lies above `S` by more than 5 σ_S and by more than 1/30 of `L − S`, with `S` and σ_S the median and 1.4826 × the median absolute deviation of `Ī` (3 × 3 mean over those pixels) of the valid pixels below the horizon and `L` the lit group's median: behind a stop there is only background, about as dark as the sample's own shadow or far below the scattering beside it, while the weak scattering above the horizon (the band below the Yoneda band, a dip of the structure factor between correlation peaks) lies well above that shadow and is only a few times weaker than the lit pixels. Measured from `S`, a pedestal or an offset cancels. Where the scattering itself falls to that level (far out along q_y, and in a strip just above the horizon, where the transmission to the exit angle goes to zero), it is as dark as a stop; GISAXS stops are discs and rods that cross the rows, so at grazing incidence a run of pixels with `Ī < T` along a row longer than a tenth of the frame's width (and 60 px) is left out of the shadow, unless 80 % of its pixels lie in a dark bar at most 30 px thick along the columns, with valid pixels at `Ī ≥ T` just above and below it: the arm of a stop held from the side (the dim far field is a wide area that ends at the horizon). A stop at grazing incidence holds the direct or the specular beam, both in the plane of incidence, so only the dark sets that cover the seeds' column are kept, or, when none does, those that reach within 3 px of it: the dim strip just above the horizon between the specular rod and the first Bragg rod of a laterally ordered film is shorter along the row than the wide-run limit, but it is the scattering's. It begins a few pixels from the rod's centre, so with the beam centre more than about 2 px off the plane of incidence the strip on one side can cover the column too and, being larger, be traced instead of a small stop. A holder of thin wires is darker than `T` but narrower than the 3 × 3 window, so `Ī` misses it. In transmission a pixel belongs to a thin dark line when `I − I₀` is below 0.3 × (`I_side − I₀`), `I_side` the darker of the two valid pixels 5 px away along its ring about the beam centre (a ring or the edge of a shadow is not dark on both sides), and its ring's median (1 px rings) exceeds `I` by more than 5 σ_r, σ_r the ring's interquartile range / 1.349 from at least 20 pixels. Pieces of a line (such pixels at most 2 px apart) are chained outward along the line's own direction (from the pixels of its last 32 px of radius): of the pieces of at least 3 pixels with a pixel up to 16 px ahead of the far end and within 1.5 px plus 10 % of that distance of the line, the one with the least distance ahead plus 4 × distance aside is joined, with the gap between them, until none is left. This bridges a line across a sharp ring, whose 1 px rings spread widely, and no line grows past its ends. Chains start from the pieces within 6 px of the shadow, the largest first; the pieces of a chain that is not kept stay free for another. A chain is kept when its pixels run outward over at least a quarter of the way from its inner end to the detector edge and at least 12 px, with 0.4 to 12 of them per pixel of length (one dead pixel is no line). Each kept chain, with its gaps (across a module gap too, whose pixels are left out anyway) and the gap from its innermost pixel within 6 px of the shadow to the shadow, is dilated twice with the 3 × 3 square and added to the polygon; a lit area enclosed between lines and the shadow stays outside it, the outline going round it through a cut of no width (the hole's outline simplified to 0.25 px only, so that it cannot cross the outer one). At grazing incidence no line is looked for: the scattering above the horizon is not the same along a ring. On the public silver behenate frame (`saxs_agbh_pyfai`) the two wires of the holder are found from the stop, one out to the detector edge and the other to 20 px from it, where it crosses a bright ring (2959 px with the stop, against 1712 for the stop alone; the beam centre of its `.poni`); on the three grazing-incidence public frames treated as transmission, no line is found. A shadow larger than 15 % of the detector is flagged. While the frame has no user mask, the same trace at the
  suggested `T` runs once per folder, frame size, kind of frame, geometry and corrections; a shadow found that is not larger
  than 15 % of the detector makes the Mask step one to check. It masks nothing by itself.
- **Shadow at the edge of the detector.** In transmission a flight tube, a window frame or a slit can shade a part of the detector away from the beam: its pixels read nearly nothing while the rest of their rings is lit, so I(q) drops at the q where the shadow begins and the invariant is biased. On the raw frame `I` of the value rules, with the detector's gaps, the automatic bad pixels and the user mask left out, each pixel gets the mean `Ī` of the valid pixels of its 7 × 7 window (where they fill at least half of it). Write `I₀` for the 0.5th percentile of `Ī` and `L` for the lit level of a pixel's ring: the 75th percentile of `Ī` on its 2 px ring about the beam centre (rings of at least 40 pixels), which stays on the lit side while up to three quarters of the ring are shaded. A pixel is a seed when `Ī < I₀ + 0.2 (L − I₀)` and its ring stands clear of the counting noise, `0.8 (L − I₀) > 6 σ / 7`, with σ the standard deviation of `I` over the ring's lit quarter: at a few counts per pixel the zeros of counting would otherwise look like a shadow. Groups of seeds (8-connected, at least 5 pixels) whose nearest pixel lies within 0.3 of the largest distance of a valid pixel from the beam are left to Find beam stop. Every other group, the largest first and at most 32 of them, grows into the 8-connected pixels with `Ī ≤ min(m + 3 s, I₀ + 0.35 (L_s − I₀))`, with m and s the median and 1.4826 × the median absolute deviation of `Ī` over the group and `L_s` the median lit level there; a pixel of a detector gap takes the mean of the valid pixels of its 25 × 25 window (where they fill at least a fifth of it), so that a shadow continues across a gap only when both sides are dark. A grown region, its holes filled, is kept when its valid pixels are at least 0.5 % of the detector's, it reaches to within 4 px of the frame's edge and its nearest valid pixel lies beyond 0.3 of that largest distance. It is dilated four times with the 3 × 3 square (the 7 × 7 mean ends about half a window inside the shadow's edge) and its outer outline, round the outer edges of the pixels on the frame's edge, is simplified to within 1 px. The largest region is the one offered: its share of the detector, its nearest valid pixel's distance from the beam and that pixel's q (section 2) are reported, and once it is masked the next region is. On the public silver behenate frame (`saxs_agbh_pyfai`) the shadow in its lower right corner is found: 37 512 pixels (3.67 % of the detector), from 923 px from the beam centre of its `.poni`, that is from q = 0.627 Å⁻¹. On the P08 and Xeuss public frames treated as transmission nothing is found; on the GALAXI frame the region below the sample horizon (28.6 % of the detector), the sample's own shadow: frames at grazing incidence are not checked. The check runs once per folder, frame size, geometry and corrections, and again after a mask edit. A region found makes the Mask step one to check, and Run Automatic Analysis lists it to check; nothing is masked by itself, since the dark sector of an oriented sample can look alike. A polygon applied from this preview is recorded with `origin` = `edge_shadow`.
- **Morphology.** For an integer radius n in pixels, use the disk of integer offsets satisfying `dx² + dy² ≤ n²`. Dilation masks a centre if any pixel in that disk was masked. Erosion keeps it masked if all pixels in the disk were masked. Pixels outside the frame count as unmasked. Inversion complements the user mask within the detector array. Clearing returns it to zero everywhere.
- **Record.** `drawn_mask_pixels` counts the final user mask. `corrections.mask_path` names an initial image if present, `corrections.mask_shapes` records each subsequent edit and its parameters (`origin` = `beam_stop` for a shadow traced by
Find beam stop, `edge_shadow` for a shadow at the edge of the detector, section 4.5), and `corrections.mask_sources` lists the source paths. Their file digests are in `input_sha256`. Exporting a mask image writes 0 or 1 for this frame's user mask.
- **Valid value range.** Optional limits `[I_min, I_max]`, both inclusive, applied to the pixel value at that step of the order (section 4.9), that is after background subtraction.

Implementation: `src/gimap/features/analyze/domain/mask_raster.py`, `src/gimap/features/analyze/domain/corrections.py`, `src/gimap/features/analyze/domain/beam_stop.py`, `src/gimap/features/analyze/domain/edge_shadow.py`, `src/gimap/features/analyze/application/frame_preprocessing.py`

### 4.6 Background subtraction

Let `I` be the sample frame, `B` the background, `K` the dark and `s_B` the background scale. Subtract the dark from each exposure before scaling the background:

```text
J = (I − s_D K) − s_B (B − s′_D K)                                         (4.6)
```

The background must have the sample's detector shape and orientation. Each input has its own validity mask. Negative differences remain valid. With no dark, `J = I − s_B B`. Section 4.11 gives the source of the background dark scale.

**The background scale.** `s_B` is the entered Scale (default 1), or with **Auto** the dose ratio of the frame
and the background, counted as the normalisation counts the dose (section 4.12):

```text
r = t_I / t_B                              no header monitor in the normalisation
r = M_I / M_B                              a header monitor without the exposure (an integrated count)
r = (t_I / t_B) · (M̄_I / M_B)              a header monitor with the exposure (a rate; M̄ the mean over a sum)   (4.6a)
s_B = r · T / T_B                          a frame in transmission with T and T_B entered                       (4.6b)
```

`t` are the header exposure times (of a sum, their sum; a typed exposure time stands for a frame without one) and
`M` the monitor of that name in both headers. A missing or non-positive value gives no ratio: Auto then uses the
entered Scale and says which value is missing; with a monitor missing in one header, the exposure ratio is used.
For a frame in transmission (**SAXS** mode) the two measurements see the background through different
absorbers. With `T` the sample's transmission (Normalisation; the sample in its cell, against the empty beam) and
`T_B` that of the background measurement (**Background transmission T_B**; 1 for air or the empty beam, the empty
cell's or the cell with the buffer otherwise, against the empty beam), `I = D_I T (S + S_B)` and `B = D_B T_B S_B`,
so that `S = (I − r (T/T_B) B) / (D_I T)`: Auto uses (4.6b) and the normalisation divides by `T` (section 4.12),
which keeps the absolute scale. `T / T_B` can exceed 1 (a solute that absorbs less than its solvent). With one of the two
missing, Auto uses `r` alone and the Mask step asks for the other: `T` alone would be exact only for an empty-beam
background (for a dilute sample in water, `T ≈ T_B ≈ 0.3`, the scale `r · T` would leave 70 % of the buffer). A frame in
transmission with the untouched Scale 1 and no dose ratio is also asked about: the scale, `r · T / T_B`, is then the
user's to enter. In grazing incidence `T` and `T_B` are not used: the film attenuates the substrate's scattering by
an amount that depends on q and α_f, and no constant scale is exact. `s_B` enters (4.6),
the dark coefficient `c_K` and the variance (section 4.10) as used. While Scale is the untouched 1, Auto is off and
`|r − 1| > 0.02` (`|r · T / T_B − 1|` when T and T_B are entered), the Mask step asks to look at it:
a 10 s background subtracted from a 30 s frame with scale 1
removes a third of the background the frame holds. A sum of N > 1 frames with no exposure times and scale 1 is
said too (one background frame is subtracted from N). Exposure times are exact and monitors fluctuate by a few
tenths of a percent, so 2 % separates a real mismatch from noise. The record keeps `corrections.background_scale_used`
(value, source, the ratio with its exposure times, monitors and the transmissions it includes, and why there is
none); each curve file has a
header line `background frame: <name> (index k) x s_B (<source>), subtracted after the dark frame`.

**A curve below zero after the background.** When at least 5 adjacent bins with data of a curve along q lie below
`−3σ` (a bin without data ends a run; the 3 bins with data at the beam stop's edge are not looked at: the first of
the curve, or on a signed cut those nearest q = 0 on each side), the background subtracted holds more than the frame there;
Gaussian noise puts five such points in a row at a given bin with a probability of about 10⁻¹⁴. Unless the scale
itself is asked about (above), the Mask step names the curve and its q range and asks
to check the scale (the dose ratio and, in transmission, `T` and `T_B`) and that the background was measured like
the frame. Two causes are physical: particles in a solvent displace some of it, which leaves a small negative constant
at high q (in transmission with Auto, the dose ratio and both transmissions, the line is shown without marking the
step); and in grazing incidence the film attenuates the substrate's scattering, so a substrate frame subtracted
whole is too much.

Implementation: `src/gimap/features/analyze/domain/background_scale.py`, `src/gimap/features/analyze/application/frame_preprocessing.py`, `src/gimap/features/analyze/domain/below_zero.py`

### 4.7 Gap guard

Pixels next to module gaps and bad pixels often read wrong (edge pixels, charge sharing). The gap guard removes every pixel within N pixels of an invalid pixel:

```text
valid′(p) = valid(p) ∧ no pixel of the (2N + 1) × (2N + 1) square centred on p is invalid      (4.7)
```

- `0 ≤ N ≤ 20`. The default is 3 px in the Analyze window (Corrections; remembered as `analyze.gap_guard_px`). The domain object and settings files without the key default to 0.
- It grows around every pixel that is invalid at this point: reader-masked pixels and gap codes, pixels invalid in any summed frame, bad pixels, drawn and file masks, pixels invalid in the background frame, and pixels the flat field leaves out (section 4.10).
- It does not grow around pixels excluded later by the value range, nor around the horizon. The border of the frame does not count as invalid.

Implementation: `src/gimap/features/analyze/domain/corrections.py`

### 4.8 Mirror filling (GIWAXS)

Fill gaps from the mirror side (Mask step) is off by default and acts only on GIWAXS frames with a geometry. At zero roll on a flat detector perpendicular to the beam, the reflection `X → −X` maps `q_y → −q_y` and leaves `q_x`, `q_z`, |q|, α_f and 2θ unchanged; it changes the signs of q_∥ and χ. A pixel without data is given the value at its mirror position about the beam-centre column, in the same row:

```text
m_j = 2 x_c − (j + 0.5) − 0.5 = 2 x_c − j − 1        (fractional column index)       (4.8)
j_0 = ⌊m_j⌋,    w = m_j − j_0                                                          (4.9)
I_fill(i, j) = (1 − w) I(i, j_0) + w I(i, j_0 + 1)                                     (4.10)
```

- Only pixels that are invalid at this point are filled: gaps, masks, bad pixels, gap-guard and value-range pixels.
- For a rolled sample or tilted detector, reflect the outgoing ray in the sample plane of incidence. In the transverse coordinates of section 2.1 this changes the sign of X′ and preserves Y′. Intersect the reflected ray with the detector plane to find the opposite 2θ_f at the same α_f. Bilinear interpolation uses only originally valid pixels with nonzero weight. At ψ = 0 on a perpendicular detector in orientation 3 the calculation reduces to (4.8)–(4.10).
- A partner outside the measured image, or one with a missing interpolation neighbour, leaves the gap empty. The reciprocal-space missing wedge has no measured partner. The record counts filled detector pixels in `pixels_filled_from_mirror`.
- Mirror filling assumes symmetry in ±q_∥. It reuses measured intensities, so the error model switches to pixel scatter (section 6.4) and the fit input records `counting_model_valid: false`.

Implementation: `src/gimap/features/analyze/domain/preprocess.py`

### 4.9 The order of the steps

1. Load the frame or the sum of frames; validity (4.1).
2. Bad pixels found in the raw frame (section 4.4).
3. User mask from ordered image, shape and rule edits (section 4.5).
4. Dark frame (section 4.11), then background subtraction (section 4.6).
5. Flat field, first part: the pixels it does not keep are left out (section 4.10).
6. Gap guard (section 4.7).
7. Valid value range (section 4.5), on the values before the flat-field division.
8. Flat field, second part: the division `I / F_ff` (section 4.10).
9. Mirror filling, GIWAXS only (section 4.8), uses intensities after flat-field division. For a rotated detector with angle-dependent intensity corrections, step 10 precedes interpolation so each donor has its own correction.
10. Intensity corrections, GIWAXS only (chapter 5), the Lorentz factor among them (section 5.6).
11. Normalisation (section 4.12): one constant per frame, last.

Steps 4 to 9 run only when at least one of them is active. The raw frame is kept: changing any setting recomputes from the raw frame, so corrections never stack. Curves, q maps, the cake and every export use the result.

Implementation: `src/gimap/features/analyze/application/frame_preprocessing.py`, `src/gimap/features/analyze/application/use_cases.py`

### 4.10 Flat field (detector response)

Choose a uniform exposure `D_ff` from the same detector, either a detector image (first frame) or a NumPy `.npy` array. The flat field is off by default. For a raw flat, `r = t_exp,ff / t_exp,K` when both exposures are available, otherwise `r = s_D`. Selecting **Flat is already dark-subtracted**, or omitting the dark, sets `r = 0`.

```text
U_p = D_ff,p − r K_p,     m = mean(U_p over kept pixels)
F_ff,p = U_p / m                                                               (4.11)
kept(p) = valid(p) ∧ F_ff,p > h                                                (4.12)
I′_p = J_p / F_ff,p                                                            (4.13)
```

Start with valid positive responses. Remove pixels with `U_p ≤ h m` and recompute the mean until the kept set is stable. The flat-field threshold `h` defaults to 0.05 and accepts `0 ≤ h < 1`. The gap guard grows around excluded pixels. The value range applies before division. Mirror filling and GIWAXS intensity corrections follow it. The flat must match the detector shape. `corrections.flat_field` records its file, SHA-256, mean, threshold, dark scale and source, masked count and shape.

For Poisson or supplied σ errors, let `V_X` be the pixel variance of frame `X` in count units. First-order propagation treats the flat normalisation mean `m` as fixed:

```text
Var(F) = (V_Dff + r² V_K) / m²                         (F = F_ff,p)
Var(J/F) = Var(J)/F² + J² Var(F)/F⁴                    (independent J and F)
c_K = s_B s′_D − s_D,   J = I − s_B B + c_K K
∂(J/F)/∂K = c_K/F + Jr/(mF²)
Var(J/F) = (V_I + s_B² V_B)/F² + J² V_Dff/(m² F⁴)
           + (c_K/F + J r/(m F²))² V_K                 (shared K)
```

The same dark pixel changes the numerator by `c_K` and the flat response by `−r/m` per count. Adding the two contributions to the derivative before squaring retains the cross term `2 c_K J r V_K/(m F³)`. With automatic errors, subtracting a dark or background selects pixel scatter. With forced Poisson or supplied σ errors, raw reference variances use nonnegative counts as Poisson estimates. A reference supplied after dark subtraction holds only net counts, so its original dark and read noise are lost. A supplied σ frame provides `V_I`. Because `m` is held fixed, the propagation omits the interpixel covariance it causes and the correlations across frames that reuse a flat.

The flat exposure must retain its count or ADU scale. A unit-mean response map alone cannot supply its counting variance.

### 4.11 Dark frame

The dark `K` is a beam-off exposure of the same detector. Enter the sample dark scale `s_D`, usually the sample-to-dark exposure ratio. For a raw background, `s′_D` defaults to the background-to-dark exposure ratio when both headers provide it and to `s_D` otherwise. Entering a background dark scale overrides the ratio. **Background is already dark-subtracted** sets it to zero. Reduction requires valid pixels in the sample and the reference frames. Collecting the dark terms shows when they cancel:

```text
J = I − s_B B + (s_B s′_D − s_D) K                                           (4.14)
```

`corrections.reference_dark` records the background dark scale, its source and the already-subtracted flag. `dark_path`, `dark_frame` and `dark_scale` identify the sample's dark exposure. Automatic mode uses pixel scatter for a dark- or background-subtracted sample (section 6.4).

### 4.12 Normalisation: exposure, monitor, transmission, thickness, absolute scale

After every other correction (section 4.9) each pixel is multiplied by one constant `c` of the frame (Mask &
corrections ▸ Normalisation; every term off by default):

```text
I_norm,p = c · I′_p,      c = A_abs / (t_exp · M · T · d)                              (4.15)
```

| Term | Meaning | Source |
| --- | --- | --- |
| `t_exp` | exposure time (s) | the file header (`exposure_time_s` of the reader: CBF `Exposure_time`, EDF `ExposureTime` / `count_time`, NeXus `count_time` / `exposure_time` / `collection/count_time`) or typed |
| `M` | monitor (ion chamber, diode, `Flux` of a Pilatus CBF, ring current) | a header value chosen by its name (EDF keywords such as `Monitor`, `I0`, `Intensity0`; NeXus `NXmonitor` `data` / `integral` or `control/integral` of the frame; the counters of a 7.3.3 side file, `Izero`, `I1`, `GiSAXS Beamstop Counter`, `Beam Current`, section 4.1), typed, or a column of the run's log over its median (below) |
| `T` | transmission of the sample, `0 < T ≤ 1` | typed |
| `d` | thickness entered in mm, converted to cm for a standard-derived scale | typed |
| `A_abs` | absolute-scale factor | typed or fitted to a standard measured in the same set-up |

- The [NeXus NXdetector definition](https://manual.nexusformat.org/classes/base_classes/NXdetector.html)
  includes readout in `frame_time`. This field is excluded from exposure. Use the first present exposure field
  in the order above. Accept a scalar or one value per frame, ignoring singleton axes. A mismatched length,
  unknown unit or nonpositive or nonfinite entry leaves the exposure unavailable. Missing units retain the
  seconds convention for header normalization.
- A term that is off is 1. The Normalisation section lists the header values of the frame shown (exposure time
  and monitors). A frame whose header lacks the chosen value is not analysed, and the message says why.
- **A sum of N frames** (section 4.3) is divided by its dose, N times that of one frame, so that a sum of N
  identical frames gives the intensity of one. `t_exp` is the sum of the exposure times (a typed time: N times it).
  With the exposure divided out as well, `M` is a rate (a flux, a ring current) and its exposure-weighted mean
  `Σ t_i M_i / Σ t_i` is used (a typed value as it is; a monitor of the log, its mean over the frames summed), so
  that `t_exp M = Σ t_i M_i`. Without the exposure, `M` is the dose itself and their sum is used (a typed value: N
  times it). The record names the frames summed and which of these was used.
- **What it changes.** Only the intensity scale; q, the shape of every curve, the cuts and the peak positions stay.
  The standard-derived scale gives cm⁻¹. Manual normalisation gives `counts/(pixel·s·monitor·mm) × A_abs` with the terms in use; a monitor of the log is a ratio and adds no unit.
- **Uncertainty.** Normalisation scales the sample and reference variances together. Conditional on the scale,

```text
Var(I_norm,p) = c² · Var(I′_p)                                                (4.16)
σ_norm,k = c · σ_k                                                            (4.17)
```

  The same factor `c` scales point errors estimated from pixel scatter or a supplied σ frame.
- **Record.** `normalisation` of `<stem>_analysis.json` gives the factor `c`, the unit and every term with its
  value and source (`typed`, `header (exposure_time_s)`, `header (<name>)`); `header_values` lists what the header
  offered; `corrections.normalisation` keeps the settings. Each curve file carries a header line
  `intensity: <unit>; normalised I = A_abs*I/(t_exp*M*T*d), factor c (…terms…); sigma scaled by the same factor`.
- **A monitor of the log.** A column of the run's log (an ion chamber before the sample, the ring current)
  is matched to the frames of the Series map as a logged quantity is (section 11.15). With m_f its value at frame
  f and m̃ the median of the values at the frames,

```text
M_f = m_f / m̃                                                                 (4.15a)
```

  so the frames keep about the counts they had. For a sum of frames M is the sum of their values over m̃ (a row of
  a map built with sums: its value times the number of frames). A frame without a value, or with m_f < 0.05 m̃
  (probably no beam: the ratio would be one of noise; a counter reads 0 while the shutter is closed), is not
  analysed, and m̃ is the median of the values above zero. The column must not be negative, must be above zero at
  most frames, and at least half of the frames need a value. A monitor that counts over each exposure (its value follows the
  exposure time: the exposures differ by more than 1 %, the correlation of m with t_exp is above 0.7, and the
  relative spread of m/t_exp is below 0.75 times that of m) already holds the exposure time; dividing by both
  divides by it twice, and GIMaP says so. A diode behind the sample measures the sample's absorption and
  reflectivity as well and is no monitor of the incident beam. A counter with a dark offset (counts without beam)
  needs that offset taken off in the log first, and a log whose clock is not the detector's needs the clock offset
  of section 11.15 (a monitor that changes within a frame's exposure is taken at the frame's time stamp).
- **Background.** GIMaP subtracts the background and dark frame in detector units before normalisation. Scale a background measured at a different exposure (Auto, section 4.6) or transmission (by hand) accordingly. Supply the measured transmission and thickness for each sample.

#### Absolute scale from a secondary standard

Measure the standard in transmission with the same beam, detector geometry and corrections used for the sample. Use a background-subtracted radial mean. For water, subtract the empty cell and select the flat small-angle region. The forward cross section of liquid water at 20 °C is 0.01632 cm⁻¹. It varies with temperature as the product of squared scattering length density, absolute temperature and isothermal compressibility. GIMaP linearly interpolates the Graz water table at 1 °C intervals from 0 to 100 °C at ambient pressure. The table gives a nominal value without an uncertainty. [Orthaber, Bergmann & Glatter (2000)](https://doi.org/10.1107/S0021889899015216). [Graz temperature table reproduced in BioXTAS RAW](https://sources.debian.org/src/bioxtasraw/2.3.0-2.1/bioxtasraw/RAWSettings.py/).

For glassy carbon, supply the reference for the material measured. Write independent, one-standard-deviation point uncertainties in its third column. Enter any common fractional scale uncertainty separately. For example, the published SRM 3600 calibration gives a 2.58% standard uncertainty (6.25% expanded uncertainty, coverage factor 2.423). When treating this as a common scale uncertainty, enter 2.58% once. Put any additional independent point uncertainties in the third column, or use zero if none are supplied. [Allen et al. (2017), §3.1.1](https://journals.iucr.org/j/issues/2017/02/00/vg5064/index.html).

Let `x_i = I_i/(t_exp M T d_cm)` be the corrected standard intensity and `u_i` its statistical uncertainty after the same division. Within the chosen overlap in q (Å⁻¹), the reference `R_i` is the water level or the linear interpolant of file values `r_j`. With interpolation coefficients `L_ij` and independent file uncertainties `s_j`,

```text
R_i = Σ_j L_ij r_j,        v_i² = Σ_j L_ij² s_j²
w_i = 1/(u_i² + b² v_i²),  χ²(b) = Σ_i w_i (x_i − b R_i)²,     A_abs = 1/b       (4.18)
```

The iterative least-squares fit estimates one positive slope through the origin. The weights in (4.18) use the diagonal elements of the covariance matrix. The plotted residual is `A_abs x_i − R_i` in cm⁻¹. Water has `v_i = 0`. Bins with zero combined variance are omitted when other bins have positive variance. If no point uncertainties are available, all weights are one. At least two distinct measured q values are required.

For the first-order uncertainty, define `z_i = R_i + b v_i² w_i (x_i − b R_i)`, `D = Σ_i w_i z_i²`, and `h_i = w_i z_i/D`. For `n` fitted bins and common fractional standard uncertainty `f`, the calculation is

```text
V_b = Σ_i (h_i u_i)² + b² Σ_j (s_j Σ_i h_i L_ij)² + max(0, χ²/(n−1) − 1)/D
σ_A_abs² = V_b/b⁴ + (A_abs f)²                                                       (4.19)
```

Accumulating the interpolated contributions at each original reference point accounts for shared reference values. Excess residual scatter increases the uncertainty. In the equal-weight case with no point uncertainties, `V_b = Σ_i (x_i − b R_i)²/[(n−1)D]`. Uncertainties in the entered normalisation terms are outside the fit. The JSON record identifies the standard and measurement, fit range, date and `A_abs ± σ_A_abs`. This calibration uncertainty is shared by all points and frames using that scale. Its contribution to a sample intensity is `|I_norm| σ_A_abs/A_abs`.

Implementation: `src/gimap/features/analyze/domain/absolute_scale.py`, `src/gimap/features/analyze/domain/normalisation.py`, `src/gimap/features/analyze/application/frame_preprocessing.py`, `src/gimap/features/analyze/application/export_record.py`.


### 4.13 Frames with the detector moved

Detectors built from modules leave gaps of invalid pixels. A second frame of the same sample with the detector moved puts other pixels at those positions. **Analyze ▸ Combine Detector Positions…** puts such frames on the pixel grid of the frame on screen (the reference) and combines them. The detector is translated in its own plane; the beam, the sample, the beam stop and the incidence angle stay. A pixel of the moved frame then sees the same direction as the reference pixel it lands on, with the same q and solid angle. A frame taken with the detector moved by (Δrow, Δcol) pixels records at its pixel (i − Δrow, j − Δcol) what the reference records at (i, j). A change of distance or tilt between the positions is not modelled.

Each frame keeps the pixels its reader marks invalid (gap codes, NaN, the zero-filled module gaps of a known Pilatus size; section 4.1). Its hot and dead pixels (section 4.4) are found, and the gap guard (section 4.7) is applied, on its own grid before the shift, because both move with the detector. The guard is the one of the frame on screen unless changed in the dialog for this combination, and the overlaps (4.22) are checked with the guard in use; the combined frame records it and is not guarded again when it is analysed, since the edges of a pixel no frame covers are no detector edges. A gap of width w, widened by a guard of g pixels on each side, is filled only by a shift of at least w + 2g along the gap's normal. The dialog therefore counts the pixels no frame covers for every guard from 0 to g. When the guard leaves more than 0.1 % of the detector, and more than half of what a guard of 0 leaves (where the gaps of two frames cross), empty beyond what a guard of 0 leaves, it names the largest smaller guard that leaves at most a tenth of that excess. Masks drawn or loaded in Analyze are not applied to the frames being combined; they apply to the combined frame when it is analysed. A dark frame or a flat field also moves with the detector, so frames are not combined while either is set; photon-counting detectors with module gaps need neither.

**Finding the shift.** The shift maximises the normalised cross-correlation of a = ln(1 + I_ref) and b = ln(1 + I) over the pixels valid in both frames (masked correlation; Padfield, 2012):

```text
C(u) = Σ' (a(x) − ā)(b(x − u) − b̄) / √[ Σ' (a(x) − ā)² · Σ' (b(x − u) − b̄)² ]           (4.20)
```

Σ' runs over the pixels x valid in the reference and at x − u in the moved frame, and ā, b̄ are means over the same pixels. Gaps and masks carry no weight, so the gaps, which sit on the same pixels of both frames, do not pull the match to zero shift. The logarithm lets faint rings and bands count as much as the region near the beam. All shifts are evaluated at once with FFTs of arrays padded to twice their size. Shifts whose overlap is below 5 % of the reference's valid pixels are not considered. A frame larger than 1.5 million pixels is searched first in n × n blocks (the mean of the valid pixels, a block valid when half of them are), and the shift is then refined at full resolution around the block shift. A parabola through the best whole-pixel value of (4.20) and its two neighbours along each axis gives the sub-pixel estimate. A regular pattern (a lattice of spots, fringes) matches at every period, the smaller overlaps a few % better by chance: of the local maxima more than 3 px apart that come within 5 % of the highest, the one with the largest overlap, the smallest move, is taken. Another local maximum at least 90 % as high is reported with its shift, as the pattern repeats. A typed shift is checked against the one found and reported when they differ by more than 1 px.

**Applying it.** The shift is applied in whole pixels, rounded. No pixel is interpolated, so counts stay counts. The fraction left over, f = max(|Δrow − round Δrow|, |Δcol − round Δcol|), is reported above 0.25 px together with the q offset it causes in the pixels a frame fills, at most f · 2πp/(λD) (p the pixel size, D the distance).

**Combining.** With the dose d of a frame its exposure time, times the monitor reading when **Normalisation ▸ Monitor M** is a monitor of the header, each pixel of the combined frame is

```text
Î(p) = d_ref Σ_k I_k(p) / Σ_k d_k,      σ_Î(p) = d_ref √(Σ_k max(I_k(p), 1)) / Σ_k d_k      (4.21)
```

The sums run over the frames valid at p. Î is in counts at the reference's dose: where only the reference is valid it is the reference's value; where several frames are valid it is the maximum-likelihood estimate for Poisson counts, which for equal doses is the mean. A pixel that no frame covers stays invalid. σ_Î is written as a second frame (`_sigma.tif`) beside the combined frame. With **Error model** Automatic, Analyze takes the curve errors of the combined frame from it (the given σ frame of section 6.4), unless a dark or background frame is subtracted, whose noise σ_Î does not hold, or the frame is mirror-filled or summed with others; then its floating-point values give the scatter model. The σ frame names the frame it belongs to (its file name and the SHA-256 of its pixels, so a renamed combined frame keeps it) and is refused on any other frame, and on its own once its pixels changed.

**Checking the overlap.** Each moved frame, scaled to the reference's dose, is compared with the reference over the pixels valid in both with at least 20 counts in both (bright pixels):

```text
R = Σ_bright I·d_ref/d / Σ_bright I_ref
e = √max(s² − c², 0)                                                                       (4.22)
```

R compares the intensities. For e, the moved frame is scaled by d_ref/(d R), so that the choice of bright pixels does not depend on a wrong dose, and the bright pixels are summed in 16 × 16-pixel blocks with at least 32 of them; s is the spread of the block ratios divided by their overall ratio (interquartile range / 1.349), and c the median of their counting error, √(1/A_b + d_ref/(d R B_b)), with A_b and B_b the block sums of the reference and of the scaled frame. e is the structure of the ratio beyond counting noise: a moved sample, beam damage, another αi or a wrong shift leave it, while blocks absorb a ring or band displaced by the fraction f. |R − 1| above 0.05 is reported, together with e (whether the pattern is the same), and above 0.15 stops the combination; e above 0.03 is reported and above 0.10 stops it. With fewer than four blocks, R is given without a verdict on the pattern; with fewer than 32 bright pixels in common the comparison is not made. Both are said.

**Scale this frame to the overlap** multiplies the dose of that frame by R, so that R becomes 1: for frames without monitor, or when only one of the two headers gives an exposure time or the monitor in use (the combination stops then until it is set). It needs the bright pixels of R; without them the frame is not combined. When neither header gives an exposure time, the frames are combined as equally exposed and that is said; R shows whether they were.

**Record.** The TIFF keeps the reference's pixel size, energy, wavelength, distance, exposure time and monitor, and the αi its header or file name gives; it is read back and compared with what was written. It also names its frames with their whole-pixel shifts and exposure times (and the intensity factor 1/R of a frame scaled to the overlap), the gap guard of each frame and the pixels no frame covers. The detector positions are the distinct shifts, the reference's included: two frames taken at one position are two frames and one position, and the file is named after the positions. Reopened, it is recognised by the SHA-256 of its pixels, and its curves' CSV header, `_analysis.json` (`combined_positions`) and Methods text say that it is combined, from which frames at how many positions with which shifts, the gap guard and any scaling, and that its counts are at the reference's dose (the Data step gives the exposure of the reference with the sum of the exposures of all frames); `_analysis.json` gives the gap guard applied when it is analysed as 0 (`corrections.gap_guard_px`), with a note that the frames were guarded before combining; with its own σ frame, the Methods text gives the counting errors of the frames as the uncertainties. A sum or a combination of the combined frame and one of the frames it holds, or of two combined frames that hold the same frame, is refused, since it would count that frame twice. The JSON record lists for each input its file, frame and SHA-256, the shift found or typed, the shift applied and the fraction left, the match C, R and e, any scaling, the exposure and monitor, the bad pixels removed and the gap guard, and the number of pixels filled and of pixels covered by 1, 2, … frames; a frame checked in the dialog and taken out again is listed under `left_out` with what its check said.

Implementation: `src/gimap/features/analyze/domain/detector_positions.py`, `src/gimap/features/analyze/application/detector_positions.py`

## 5. Intensity corrections for GIWAXS

### 5.1 Definition

Frame-wide intensity corrections are off by default. Ring orientation has its own default polarisation correction (§7.7). When at least one is on, every pixel is divided by a factor:

```text
I′_p = I_p / F_p,      F_p = F_Ω · F_P · F_A · F_L                               (5.1)
```

- Each factor is optional; a factor that is off equals 1.
- q never changes. Peak positions therefore do not change; intensities compared across χ or q do.
- `F_Ω` and `F_P` are 1 at the direct beam and `F_A` is 1 at `α_f = α_i`, so corrected values stay close to counts per pixel. The Lorentz factor `F_L` (section 5.6) is not normalised.
- Pixels where F is not finite or not positive become invalid.
- With a flat field (section 4.10), `F_p = F_Ω · F_P · F_A · F_L · F_ff`: the flat field is divided earlier in the order (section 4.9), the factors here last, and the counts' variance (5.9) uses the whole product.
- They are applied after all other preparation steps (section 4.9) and need the geometry. X, Y and L_p are those of (1.3), (1.4) and (2.2), and `cos 2θ = L/L_p` (2.12). On a tilted detector the vector t of a pixel is (3.15), its length |t| takes the place of L_p, and cos 2θ is its component along the beam over |t|.
- Comparable geometric corrections are part of other grazing-incidence packages, for example GIXSGUI (Jiang, 2015).

**What leaving them off changes.** For a GIWAXS frame with `F_Ω` or `F_P` off, what dividing by the corrections
that are off would do to each pixel, 1/F, is averaged over the pixels of every bin k of the curves against q shown
(the radial I(q), the in-plane and out-of-plane sectors, the regions drawn):

```text
s = max_k G_k / min_k G_k − 1,      G_k = ⟨1 / (F_Ω F_P)⟩ over the pixels of bin k               (5.1a)
```

- `F_P` takes the factor the source suggests (section 5.3: 0 at a laboratory Kα wavelength, else 0.99).
- Bins with fewer pixels than 0.1 of their curve's median count (edges, gaps) are left out.
- A frame of more than 10⁶ pixels is sampled at every n-th row and column, `n = ⌊(N_pixels/10⁶)^½⌋`, in the bins of
  the full frame. 1/F is smooth: on a 2048 × 2048 frame this changes s by less than 0.1 % of its value.
- s is the largest relative change between two points of these curves that the corrections would make. Peak positions
  and widths do not depend on it. Hermans f does not either: ring orientation divides out its own polarisation and,
  on a tilted detector, the change of solid angle around the ring (section 7.7).
- From `s ≥ 0.10` the Mask step says so, written as a percentage, or from 100 % as the factor 1 + s. The automatic
  analysis gives the same as a decision, and the record keeps s in `correction_spread`.
- Example: on the P08 frame (2θ up to 30°, section 7.7) s = 0.71. A GISAXS frame (2θ below 2°) gives
  s ≈ 0.02 and nothing is said.

Implementation: `src/gimap/features/analyze/domain/intensity.py`, `src/gimap/features/analyze/application/frame_preprocessing.py`,
`src/gimap/features/analyze/domain/correction_spread.py`

### 5.2 Solid angle

A pixel of a flat detector, with its centre at the vector t from the sample (3.15), subtends
`Ω_p = p_x p_y L_n / |t|³`, where L_n is the perpendicular distance from the sample to the detector plane. The
correction is this solid angle relative to that of the pixel at the direct beam, where `|t| = L`:

```text
F_Ω = Ω_p / Ω_beam = (L / |t|)³                                                  (5.2)
```

The code uses (5.2) for every geometry, tilted or not. L_n cancels, and F_Ω is 1 at the direct beam. pyFAI
normalises to the point of normal incidence; the two differ by one constant (section 3.7). For an untilted
detector (all rotations 0: perpendicular to the direct beam) `|t| = L_p` (2.2) and `L/L_p = cos 2θ`, so

```text
Ω_p = p_x p_y L / L_p³ = (p_x p_y / L²) cos³ 2θ,      F_Ω = cos³ 2θ      (untilted)      (5.3)
```

On a tilted detector `L/|t|` differs from cos 2θ, because the component of t along the beam changes across the
detector; there only (5.2) applies.

Implementation: `src/gimap/features/analyze/domain/intensity.py`

### 5.3 Polarisation

```text
F_P = ½ [ 1 + cos² 2θ − f_pol · cos 2φ · sin² 2θ ]                                  (5.4)
cos 2φ = (X² − Y²) / (X² + Y²)          (taken as 0 at the direct beam)          (5.5)
```

φ is the azimuth on the detector measured from the horizontal X axis. The formula and the sign of f_pol follow pyFAI. Typical values of f_pol are 0.95 to 0.99 for a horizontally polarised synchrotron beam, 0 for an unpolarised laboratory source and −1 for vertical polarisation. The window proposes `f_pol` = 0.99 when the box is ticked, or 0 when the wavelength is that of a laboratory Kα line (below); the domain default is off. With `f_pol = 1`, `F_P = cos² 2θ` along the horizontal through the beam and 1 along the vertical; with `f_pol = 0`, `F_P = (1 + cos² 2θ)/2` everywhere. For the physics of the correction see Kahn et al. (1982).

**Source from the wavelength.** Where no factor is given (ring orientation, §7; the proposal above), a wavelength within 0.2 % of a laboratory Kα line is taken as an unpolarised source, `f_pol = 0`, and any other wavelength as a horizontally polarised synchrotron beam, `f_pol = 0.99`. The lines are those of Cr, Fe, Co, Cu, Ga, Mo, Ag and In (from Kα₁ − 0.2 % to Kα₂ + 0.2 %; Cu Kα: 1.5375–1.5475 Å). A tube, rotating anode or metal-jet source with mirror optics gives an unpolarised beam; a crystal monochromator polarises it partly, and a synchrotron tuned to a Kα energy is polarised: for these, enter the factor in Options. Applied to an unpolarised source, `f_pol = 0.99` would raise the in-plane intensity of an isotropic ring relative to the normal by `(1 + cos² 2θ) / (2 − 1.99 sin² 2θ)` against `(1 + cos² 2θ) / (2 − 0.01 sin² 2θ)`: about 20 % at 2θ = 24° (q ≈ 1.7 Å⁻¹ at Cu Kα), a texture that is not there. The report names the factor and the source it assumed.

Implementation: `src/gimap/features/analyze/domain/intensity.py`

### 5.4 Absorption in the film

For a homogeneous film with optical constants δ and β at wavelength λ, let s = sin α in vacuum and k = 2π/λ. At the vacuum–film interface the transmitted wave has

```text
v(α) = √(s² − 2δ + 2iβ),      Im v ≥ 0
k_z(α) = k v(α),              t(α) = 2s / (s + v)
g = 2 Im[k_z(α_i) + k_z(α_f)]
A(α_f,d) = |t_i|² |t_f|² ∫₀ᵈ exp(−gz) dz = |t_i|² |t_f|² [1 − exp(−gd)] / g
F_film = A(α_f,d) / A(α_i,d)
```

The reciprocal exit wave enters with the same decaying root as the incident wave. Below α_c ≈ √(2δ), its imaginary normal wavevector limits the depth contributing to diffraction even for very weak absorption. The model includes transmission at the top surface and omits reflection at the substrate. The depth integral tends to d for gd ≪ 1 and to 1/g for gd ≫ 1. Normalisation to specular exit cancels the incident transmission. The correction divides each pixel by F_film before binning, using its external exit angle (2.8). It requires α_i > 0 and excludes pixels at or below the horizon. Wavelength, depth and wavevectors in these formulas must use consistent length units.

**Large-angle limit (Table 2).** When both sin²α ≫ 2δ, 2β, the fields approach unit amplitude and Im k_z ≈ kβ/sin α. With μ = 4πβ/λ and attenuation length Λ_att = 1/μ this gives

```text
S(α_f) = 1 / sin α_i + 1 / sin α_f                                               (5.6)
A(α_f,d) ≈ (1 − exp(−μ d S)) / (μ S)                                             (5.7)
F_A = A(α_f,d) / A(α_i,d)                                                        (5.8)
```

When only Λ_att is supplied, GIMaP uses (5.6–5.8) directly. F_A tends to 1 in the thin limit and to S(α_i)/S(α_f) in the thick limit. Film thickness is entered in nm and the tabulated attenuation length in µm. [Gasser et al., §§2.5–2.6 and Table 2](https://journals.iucr.org/j/issues/2025/01/00/xx5064/)

**Thick-film limit of the ring orientation.** When no film absorption is entered, the ring orientation uses the
intensities as measured, which is the thin-film limit F_A → 1. Analyze also reduces the same ring in the thick-film
limit of (5.8),

```text
F_thick(α_f) = S(α_i) / S(α_f) = 2 / (1 + sin α_i / sin α_f),     α_f ≥ α_i            (5.8a)
I_thick,p = b + (I_p − b) / F_thick(α_f,p)                                                (5.8b)
```

for the pixels of the nominal ring with α_f ≥ α_i (b: the ring's radial background; shadowed |χ| bins of the nominal
ring stay unmeasured). F_thick runs from 4/3 at the default exit cut α_f = 2α_i to 2 along the surface normal, so the
limit raises the in-plane part of the ring relative to the out-of-plane part. f computed from both (section 7.7)
brackets the f of a film of unknown thickness and absorption. The difference f_thick − f_thin is taken over the |χ|
bins the thick-film I(χ) has, so that the bins next to the horizon (α_f < α_i) do not enter it, and the reported
thick-film f is the measured f plus this difference; section 7.9 says when it is reported as a point to check.

Implementation: `src/gimap/features/analyze/domain/refracted_film.py`, `src/gimap/features/analyze/domain/intensity.py`,
`src/gimap/features/analyze/domain/orientation_reduction.py` (`THICK_FILM`)

### 5.5 Uncertainty of corrected photon counts

For observed Poisson errors (section 6.4), let `I_p` be the sample count before reference subtraction and `I′_p = I_p / F_p` its contribution after correction. The sample shot variance per pixel and its contribution to the error of a bin mean are

```text
Var(I′_p) = Var(I_p) / F_p² = I_p / F_p² = I′_p / F_p                           (5.9)
σ_k = √max( Σ_{p∈k} I′_p / F_p ,  f̄_k² ) / n_k,      f̄_k = (1/n_k) Σ_{p∈k} 1/F_p      (5.10)
```

The sums run over the n_k pixels of bin k. The factor F_p includes the flat response F_ff when used (section 4.10).
With a flat field alone, a GISAXS detector line uses (5.10) with F_p = F_ff. The one-count floor f̄_k² gives a
bin of zero counts the error of one count at its mean scale. Setting every F_p to one gives (6.5).

For measured dark, background or flat frames, section 4.10 gives the reference variance, including the covariance
from a shared dark. Divide that variance by the square of the remaining GIWAXS factors before adding it to the
sample contribution. For a Lorentz-weighted radial sum, multiply the standard error of the mean by n_k (section 5.6).
Section 6.4 gives the corresponding errors for the smoothed Poisson, pixel-scatter and supplied σ options.

The fit input records `counting_model_valid: false` whenever a GIWAXS correction or flat field is on.
The JSON record `<stem>_analysis.json` holds `intensity_corrections` with the formulas and parameters.
The factor is computed in blocks of 512 rows and kept while shape, geometry and options stay the same.

Implementation: `src/gimap/features/analyze/domain/intensity.py`, `src/gimap/features/analyze/domain/binning.py`, `src/gimap/features/analyze/application/export_record.py`

### 5.6 Lorentz factor of a fibre texture

**Lorentz factor for peak areas** applies the fibre-texture Jacobian of Jiang (2015, Eq. 5) to detector intensities from crystalline reflections. The radial curve sums the weighted pixels in each q bin for peak-area integration. The default radial curve averages its pixels. The switch is off by default.

~~~text
1/L = cos α_i cos α_f |sin 2θ_f| = cos α_i |q_y|/k                              (5.11)
sin χ = q_xy/q,   q_xy = √(q_x² + q_y²)                                        (5.12)
~~~

Equation (5.11) converts between detector solid angle and the fibre-averaged (q_xy, q_z) plane. Its zero extends across the plane of incidence. On corrected maps and sums, GIMaP excludes |q_y|/k below the selected half-width in horizontal pixels times pixel pitch / detector distance (default 2 px). The correction and its mask are recorded. The variance of a weighted sum is the sum of its pixel variances (5.9–5.10). A peak area fitted against q integrates the bin sums over q. On a uniform grid, the fitted area divided by Δq gives the corresponding total weighted counts under the peak.

A ring bin averages the intensities of its pixels. For a fibre texture this mean samples pole density per steradian, so crystallites per unit polar angle have density proportional to (I − b) sin χ. Applying (5.11) before this average would introduce the angular factor |q_y|/q_xy. At zero incidence on a kinematic ring it equals √(1 − sin²θ/sin²χ), reaching zero at the missing-wedge edge χ = θ. At finite incidence the detector geometry gives q_x and q_y directly. The ring profile, its background, and its error bars are taken before this weighting or its mask (§7.7).

Implementation: `src/gimap/features/analyze/domain/intensity.py`, `src/gimap/features/assistant/domain/orientation.py`

## 6. Reduction to curves and uncertainties

### 6.1 Principles

- Each point normally gives the mean of its valid pixels. The GIWAXS Lorentz-weighted radial curve gives the sum of corrected pixel intensities in each q bin (§5.6). For independent pixels its variance is the sum of their corrected variances. For a mean both the intensity and standard error are divided by the number of contributing pixels. The intensity unit of a mean is counts per pixel (`I (counts/pixel)`) before normalisation.
- **No pixel splitting.** Each pixel goes whole to the one bin or detector line that holds its centre's coordinate; pyFAI's split-pixel integrators distribute it instead.
- **Checked against pyFAI.** On the four public frames, GIMaP's I(q) and pyFAI's `integrate1d` (2026.9, histogram, no splitting) agree to 10⁻⁷ on every bin that holds the same pixels in both. With the solid angle and polarisation, pyFAI divides the sum of the counts by the sum of the factors (`Σ I / Σ F`) and GIMaP takes the mean of `I / F`. The two differ where F and I both vary across a bin, by a median of 0.26 % on the Xeuss frame, close to the sample (`tools/benchmarks/pyfai_comparison.py`).
- No smoothing and no interpolation across gaps. A bin without pixels gives no point, and the plotted curve is broken there. A gap is a step between neighbouring points more than 5 times the local spacing (the larger of the median step and the smaller of the steps just before and after). The CSV header (`# no points between`), the fit input and the record's curve entry (`no_points_between`) name the points on either side of each gap, and the plot's readout inside a gap names them too.
- Each curve carries, per point, x, I, σ and n (the number of pixels).
- Two samplings are used: one point per detector line (GISAXS cuts, section 6.3) and fixed-edge bins (GIWAXS, section 6.2).

### 6.2 Fixed-edge bins

For a coordinate x (q, q_z, q_∥ or χ) and N bins over `[x_lo, x_hi]`:

```text
e_k = x_lo + k (x_hi − x_lo) / N,            k = 0 … N                              (6.1)
pixel p goes to bin k  when  e_k ≤ x_p < e_{k+1}   (x_p = x_hi: the last bin)        (6.2)
x̄_k = (e_k + e_{k+1}) / 2,     S_k = Σ_{p∈k} I_p,     I_k = S_k / n_k                 (6.3)
```

Pixels outside the range or non-finite are ignored. Empty bins are left out. Before merging (section 6.5), the x of a point is the bin centre, not the mean x of its pixels.

Implementation: `src/gimap/features/analyze/domain/binning.py`

### 6.3 Native detector lines (GISAXS)

A GISAXS cut has one point per detector column (horizontal cut) or per detector row (vertical cut). For line l with n_l valid pixels in the band:

```text
x_l = (1/n_l) Σ_{p∈l} x_p,       I_l = S_l / n_l,       S_l = Σ_{p∈l} I_p              (6.4)
```

x is the mean of the exact `q_y` (or `q_z`) of the line's valid pixels, not the value at the band centre. Lines without valid pixels give no point; the points are sorted by x.

Implementation: `src/gimap/features/analyze/domain/binning.py`

### 6.4 Curve error models

Automatic mode chooses Poisson errors for integer storage and scatter for floating-point, dark-subtracted or background-subtracted data; a frame combined from detector positions takes its own σ frame (section 4.13). Integer storage alone gives no detector noise calibration. A CCD or flat panel can store offset ADU, and an Eiger can store counts after detector corrections. Choose the detector model under **Detector and curve errors**. The instrument profile stores gain `g` (counts per ADU), offset `o` (ADU), model and optional σ frame. The JSON record gives both the request and the model used. Mirror filling uses scatter because it duplicates measurements.

**(a) Poisson.** For raw sample and reference frames use `C = g (raw − o)`, with `g = 1` and `o = 0` by default. For a sum, subtract one offset per exposure. Already dark-subtracted references use `g raw`. Negative corrected intensities remain valid. The shot variance estimate in counts is `max(C, 0)`. For an unscaled bin of `n` pixels with total counts `S` the default error of its mean is

```text
σ² = max(S, 1) / n²       (radial or azimuthal bins)                             (6.5)
σ² = max(S, 1) / n²       (detector rows or columns)                             (6.6)
```

At about 1–10 counts per point an observed downward fluctuation also shrinks its own error, giving it greater weight in a fit. **Smoothed intensity** estimates the shot variance from up to two occupied bins on each side, excluding the target and stopping at gaps. It uses the observed estimate for an isolated bin. With corrections, write `S_k` for the sum of sample shot variances and `W_k` for the sum of one-count scale factors. The smoothed prediction is `W_k Σ_neighbors S / Σ_neighbors W`. Floor the shot variance at `(W_k/n_k)²`, add the summed reference variance (4.10), then divide by `n_k²`. This changes only the exported σ; Fitting keeps its own weighting. Near a sharp feature the neighbours can have a different mean.

**(b) Scatter of the pixels.** For corrected pixel values `X` in bin `k`,

```text
s_k² = [Σ X² − (Σ X)² / n_k] / (n_k − 1)                                      (6.7)
σ_k² = s_k² / n_k                                                              (6.8)
```

For `n_k < 10`, the default estimates pixel variance from a line `v_k = a + b I_k`. The fit uses the unbiased variances of bins with at least two pixels on this curve, weighted by `n−1` and downweighted for large residuals using Huber weights. With sparsely populated bins, groups of nearby intensity are first averaged by degrees of freedom (target up to 24 per group). Evaluation is restricted to the fitted intensity range. For one distinct intensity the fit gives a constant.

If the line predicts `v_j ≤ 0` for bins with `n_j ≥ 2`, their measured scatter sets a floor `V = Σ (n_j−1)s_j² / Σ (n_j−1)`, summed over those bins. Otherwise `V = 0`. The variance of a sparse bin's mean is `σ_k² = max(v_k, V) / n_k`. Where the line crosses zero, χ bins with measured scatter thus keep a positive σ and take part in the orientation analysis. With pooling off, a singleton takes the median measured variance. If every bin is a singleton the scatter is unmeasurable and the reported σ is zero. Texture and gradients within a bin contribute to scatter.

**(c) Propagated errors.** Scaled Poisson uses sections 4.10 and 5.5. **Given σ frame** takes an independent standard deviation in sample input units for each pixel (for a sum, supply σ of the sum). Convert it by `g`, propagate through all corrections, add reference variance and use `σ_k² = Σ Var(X_p) / n_k²` without a one-count floor. Charge sharing, correlations between bins and covariance between frames using the same references are outside these point uncertainties.

### 6.5 Merging sparse bins along q

For a transmission plot showing only the radial profile, the cursor selects the stored bin with
the smallest absolute difference in q. It uses the reduced q, mean intensity and pixel count after
merging. It neither interpolates between bins nor fits a peak. The readout excludes gaps in the
drawn line and hides non-positive intensities on a log axis.

Near the beam, at the edge of a sector, next to a gap or in the missing wedge, a bin can contain few pixels. Analyze joins sparse bins along x in GIWAXS radial, sector, q-box and region profiles, transmission radial profiles, and user-defined GISAXS sector and line cuts. I(χ), native GISAXS detector-line profiles and peak-fit windows retain their original sampling.

- Threshold: `n_min = max(8, round(0.1 · median n))`. A curve whose bins all reach `n_min` is returned unchanged.
- The filled bins are walked in order of x and added to a group. A group closes when its pixel count reaches `n_min`.
- A step to the next filled bin of more than 2.5 median bin steps also closes the group, even when it is still sparse: a gap stays a gap.
- A sparse group at the end joins the previous point if it lies within 2.5 steps of it.

A merged point uses the pixel counts as weights for its coordinate and intensity. For independent constituent means with standard errors `σ_k`, propagation gives

```text
x = Σ n_k x_k / Σ n_k,      I = Σ n_k I_k / Σ n_k,      n = Σ n_k                   (6.9)
σ = √(Σ n_k² σ_k²) / n                                                              (6.10)
```

Observed Poisson errors use (6.10), including the one-count floor in each constituent bin. For scatter errors, (6.10) carries the within-bin uncertainty to the merged point. With pooling enabled, final points with fewer than ten pixels instead receive the fitted pixel variance from §6.4(b), divided by their pixel count. This fit uses the pixel moments of the final points. For smoothed Poisson errors, each group accumulates sample and reference variances and one-count scales. The neighbouring final points supply the smoothed estimate in §6.4(a).

Implementation: `src/gimap/features/analyze/domain/binning.py`

### 6.6 GIWAXS curves

All GIWAXS curves use the usable pixels: valid (chapter 4) and above the horizon (section 2.3). Their q range `[q_lo, q_hi]` is the smallest and largest q of the usable pixels.

**Bin count.** The pixel q step δq is the 99th percentile of `|∇q|` on every fourth pixel, divided by 4. It is close to the largest q change between neighbouring pixels, which occurs near the beam. The radial bin count is

```text
N = clip( ⌈(q_hi − q_lo) / δq⌉ , 100, 3000 )                                      (6.11)
```

unless Radial bins (More cut settings) sets N. The bin width `(q_hi − q_lo)/N` then equals δq to within one part in N, so no bin is narrower than the coarsest pixel step; farther from the beam a bin spans several pixel steps. The clip can make bins narrower (fewer than 100 pixel steps in the range) or wider (more than 3000). Example (P08 geometry): δq = 0.00224 Å⁻¹, q from 0.012 to 4.757 Å⁻¹, N = 2114.

**Curves.**

| Curve | Pixels | x and bins | Merged |
|---|---|---|---|
| I(q) | valid pixels, averaged by default or summed with Lorentz weighting | q, N bins over `[q_lo, q_hi]` | means only |
| In-plane sector I(q) | `abs(χ) ≥ 90° − w_ip` | as I(q) | yes |
| Out-of-plane sector I(q) | `abs(χ) ≤ w_oop` | as I(q) | yes |
| I(χ) | ring q window, measured pixels above the orientation exit threshold, before Lorentz weighting | χ, 180 bins of 1° over [−90°, 90°] | no |
| Sector I(q) | `χ_1 ≤ χ ≤ χ_2` (signed), optional q range | q, N bins over the sector's q range | yes |
| Sector I(χ) (with a q range) | the sector | χ, `round((χ_2 − χ_1)/1°)` bins | no |
| q box I(q), I(q_z), I(q_∥) | the box in q_∥ × q_z | `max(20, min(3000, ⌊√n_box⌋))` bins over the box's q range (for I(q)) or its sides | yes |
| Region I(q) | q range × χ range | `max(20, round(N Δq_region / (q_hi − q_lo)))` bins over the region's q range | yes |
| Region I(χ) | the region | χ, bin width `max(1°, 2 δq / q̄)` (in degrees, q̄ the middle of the q range), at least 10 bins | no |

- The sector half-widths `w_ip` and `w_oop` default to 10° (window range 0.5° to 45°).
- A region's χ range is taken on |χ| when Both sides is ticked (the default), within [0°, 90°]; otherwise on signed χ within [−90°, 90°]. A new ring region spans ±max(0.01 Å⁻¹, 1.5 % of q) over all χ.
- A sector with a q range keeps N bins over that narrower range, so its bins can be narrower than δq; sparse ones are merged.
- **The I(χ) window** is the user's, or the strongest ring of I(q). That ring is found on ln I after skipping the first 5 % of the points. A 3-point median removes spikes, a running median of `max(5, n/10)` points (odd) is the baseline, and the peak with the largest prominence of at least 0.05 and a width of at least 3 points wins. The window is ±max(3 point steps, 1.5 % of q).
- **The peak-fit window** of a region is binned at the pixel step δq (at least 10 bins) and not merged.
- **2θ axis.** With the I(q) axis set to 2θ, the q of every point of the I(q)-type curves is converted with (2.12).

Implementation: `src/gimap/features/analyze/domain/giwaxs.py`, `src/gimap/features/analyze/domain/regions.py`, `src/gimap/features/analyze/domain/binning.py`

### 6.7 GISAXS cuts

**Yoneda band.** The search window runs from the row of `α_f = 1.5°` down to the row of `α_f = −0.2°` (equation (2.14)). The 0.2° below the computed horizon absorbs small errors of α_i or of the beam centre. The columns are two bands of 100 px on both sides of a 31-column strip around the beam column `c_0 = ⌊x_c⌋`, namely `[c_0 − 115, c_0 − 15)` and `[c_0 + 16, c_0 + 116)`. This keeps the direct beam, the specular rod and a rod-shaped beam stop out. The profile is the median of the valid pixels in each row; for whole counts, the median of grouped data, `m − ½ + (n/2 − n_<)/n_=` (`n` pixels, `n_<` of them below the median `m`, `n_=` equal to it), which is not held to whole numbers: in frames of one or two counts per pixel a plain median takes the same value on many rows, and the brightest of them was the first, several rows above the band. Both ignore up to half of a row's pixels as outliers (hot pixels along a module edge). The profile is smoothed with a 3-row moving average that ignores missing rows. The brightest row gives `r_Y = row + 0.5`, and `α_f` follows from (2.14). The window needs at least 3 rows. The band is the one described by Yoneda (1963).

**Two Yoneda bands.** A film on a substrate can show a band at the critical angle of each. Since
`α_c = λ √(r_e ρ_e / π)`, the lower band belongs to the layer of lower electron density: the film for a polymer or
hybrid film on silicon, the substrate under a dense film (a perovskite, a metal) on glass. Structures inside a film
scatter most at the film's band. The cut stays on the brightest row. A local maximum of the smoothed profile counts as
a band when it
- lies at least 4 rows (and two smoothing widths) from `r_Y`, above the horizon (`α_f > 0.02°`) and more than
  max(0.03°, 3 rows) from the specular reflection `α_f = α_i`;
- has a prominence of at least 6 standard errors of the profile (from the median absolute difference of neighbouring
  rows) and 15 % of its height above the profile's minimum, so that the profile dips between the bands;
- has measured rows on both sides, with detector gaps bridged linearly (a gap's edge is no maximum), and is a local
  maximum in each half of the side columns on its own.

Maxima closer than that separation are one flat top (a median of counts steps by whole counts). A second band is
reported when exactly one maximum counts anywhere in the search and it lies at an exit angle a critical angle can have
at this wavelength, `α_f ≤ 0.42° · λ/Å + 0.05°` (the densest metals, about 0.37–0.40° · λ/Å, and an α_i a little
off). Thickness fringes and the oscillations of a vertical form factor give several maxima, and then none is
reported. Particles on a substrate can give one maximum below the substrate's band from the interference of the four
DWBA paths: upright cylinders of R = 6 nm and spheres on Si at α_i = 0.4° and λ = 1 Å show it at α_f ≈ 0.04–0.07° from
a height of about 14 nm, and several maxima from about 30 nm. It passes the rule; the report names this reading
beside that of a film. Nothing is reported without α_i, or when `r_Y` itself lies above that limit. The Cuts step names both bands
and moves the cut to the other on request; the record gives `yoneda_second_band_alpha_f_deg`.

With nonzero sample roll the Yoneda search follows constant exit angle across the side bands. The horizontal and vertical cut widths define q_z limits on the beam column and q_y limits at the horizon, respectively. The mean and error use the original measured pixels inside these limits. The detector displays the projected bands. The row and column rules below describe ψ = 0, where a horizon-height change of more than half a row across the detector triggers a warning.

**Horizontal cut I(q_y).** The centre `r_c` is the Yoneda row or the row set by hand. If the search finds no band, move 10 rows from the horizon on the beam column towards positive exit angles and clamp to the frame. If that column has no unique horizon crossing, use the middle row and warn.

```text
rows i = ⌊r_c − h⌋ … ⌈r_c + h⌉ − 1,       h = 2.5 px by default                    (6.12)
```

For detector-row and column cuts, pixel inputs give the edges directly. The primary vertical cut converts q or angle inputs to columns first. An edge within 10⁻⁹ px of an integer is treated as that integer before applying (6.12) or (6.13) to avoid including an extra detector line through roundoff.

These are all rows whose area overlaps `[r_c − h, r_c + h]`: 5 rows when `r_c` is a pixel centre, 6 otherwise. Every valid pixel of these rows is used, including pixels below the horizon if the band is moved there. One point per column (6.4), `x = mean q_y`, signed.

**Fixed q_z interval.** Editing q_z or α_f on the primary horizontal cut replaces (6.12) with the same
pixel-centre criterion as a horizontal band in q. Convert α_f to q_z at the time of editing. Require
`q_z,min ≤ q_z(i,j) ≤ q_z,max` on the single-precision q map, with the same validity and exit-angle mask
as an added band. Each occupied column contributes its signed mean q_y and its mean intensity with the
selected error model. In a series, use the same q_z limits for each geometry. The minimum and maximum
occupied rows are descriptive. A row inside that span need not contribute at every column.

**Vertical cut I(q_z).**

```text
columns j = ⌊c − w⌋ … ⌈c + w⌉ − 1,        w = 5 px by default                       (6.13)
rows i = 0 … ⌊row_horizon⌋ − 1    (perpendicular detector, orientation 3, vacuum)    (6.14)
```

The default band clears the full visible q_y = 0 rod by 15 columns at its inner edge, using the exclusion already used for the Yoneda search. It tries the right side, then the left, and warns if only a smaller clearance fits. A user-specified centre c is kept. For a tilted plane, use pixel-centre exit angles (section 2.3). Each occupied row gives one point, `x = mean q_z`. Add ▸ Vertical Band uses the nominal q step `k p_x/L` for its initial clearance (15 steps) and width (10 steps).

The nominal band sizes are therefore "5 px high" and "10 px wide". The error model is that of section 6.4.

**Where the automatic bands lie in q.** Their curves' records (the `# region:` line of the CSV and `_analysis.json`)
also give `qz_edges` and `alpha_f_edges_deg` (the q_z and α_f of the horizontal band's row edges `⌊r_c − h⌋` and
`⌈r_c + h⌉` on the beam-centre column) and `qy_edges` and `two_theta_f_edges_deg` (the q_y and 2θ_f of the vertical
band's column edges where each meets the horizon). The band limits are pixel edges, (6.12)–(6.14).

**Your own cuts, defined in q.** The Cuts step holds any number of named cuts besides the two automatic ones.
Each is defined in the `q_y`–`q_z` plane (Å⁻¹, `q_y` signed), so it means the same on every frame of the geometry and
is drawn alike on the detector (mapped back to pixels) and on the q map. A pixel belongs to a cut when the q of its
centre lies inside it — whole pixels, never split — and only usable pixels count (valid and above the horizon, as in
6.8):

```text
horizontal band   z_0 ≤ q_z,p ≤ z_1                  one point per column, x = mean q_y   (6.4)
vertical band     y_0 ≤ q_y,p ≤ y_1                  one point per row, x = mean q_z      (6.4)
box               both, one point per column (along q_y) or per row (along q_z)
sector            c_0 ≤ atan2(q_y,p, q_z,p) ≤ c_1,   r_0 ≤ q_yz,p = √(q_y,p² + q_z,p²) ≤ r_1        (6.14a)
line              0 ≤ s_p ≤ L,  |t_p| ≤ w,   s_p = (q_p − q_A)·û,  t_p = (q_p − q_A)·n̂                (6.14b)
```

χ of a sector is measured from the `q_z` axis (0°, the surface normal) with the sign of `q_y`; its origin is the direct
beam. A line runs from `q_A` to `q_B` (`û` along it, `n̂` across, `L = |q_B − q_A|`, half width `w`). Sector and line
curves are fixed-edge bins (6.2) of width `Δq = k p/D` (`p` the smaller pixel size: the q of one pixel near the direct
beam) over `[r_0, r_1]` (a sector without a q range: over the range of its pixels) or `[0, L]`, sparse bins joined as
in 6.5; their x is `q_yz` or the distance `s` along the line. The errors follow the frame's model (6.4), as for every
curve. A horizontal band at the q_z of the Yoneda row does not reproduce the automatic cut exactly: a row of constant
q_z curves a little across a flat detector, so off the beam column it takes slightly different pixels.

**Typing a cut in angles or pixels.** Each axis converts on its own, exactly and invertibly:

```text
q_z = k (sin α_f + sin α_i)       (with refraction: k (√(sin² α_f − sin² α_c) + √(sin² α_i − sin² α_c)))   (6.14c)
q_y = k sin 2θ_f                  (2θ_f on the sample horizon, α_f = 0)
row y of q_z:  q_z(x_c, y) = q_z on the beam-centre column;   column x of q_y:  q_y(x, y_h(x)) = q_y along the horizon   (6.14d)
```

The rows and columns are found by mapping q back to the detector (the exact model of section 2, tilted detectors
included). A line's half width typed in pixels is `w/(k p/D)`, in degrees `w/k` (small angles). The values shown in
the two other units are these conversions; the cut is the q region.

**Cuts on another set-up.** The cuts are kept with the set-up they were made on: detector name, frame size, pixel
size, distance (±0.5 mm), wavelength (relative 10⁻⁴), beam centre (±1 px) and detector tilt (±0.01°). A frame of
another file that differs in any of these asks whether to keep or remove the cuts; until then they are applied (they
are in q). α_i is not compared: in q the cuts mean the same at another α_i.

**Make Left and Right Symmetric** (Cuts step) moves `x_c` onto the mirror axis of the horizontal band and changes nothing else. The Cuts step and Run Automatic Analysis use the same method; section 8.2 gives it.

**GISAXS q map.** A grid of at most 600 × 600 cells in `q_y`–`q_z` over the range of the usable pixels (section 6.8).

Implementation: `src/gimap/features/analyze/domain/gisaxs.py`, `src/gimap/features/analyze/domain/gisaxs_cuts.py`, `src/gimap/features/analyze/application/gisaxs_cuts.py`, `src/gimap/shared/geometry/q_inverse.py`, `src/gimap/features/analyze/domain/binning.py`, `src/gimap/features/analyze/domain/symmetry.py`, `src/gimap/features/analyze/domain/symmetry_coarse.py`

### 6.8 The q map and the cake

Both are means of pixel values on a regular grid:

```text
cell(p) = ( ⌊N_y (y_p − y_0)/(y_1 − y_0)⌋ , ⌊N_x (x_p − x_0)/(x_1 − x_0)⌋ ),    value = mean of I_p in the cell      (6.15)
```

| Map | x | y | Grid | Range |
|---|---|---|---|---|
| GISAXS q map | `q_y` | `q_z` | at most 600 × 600 | min to max of the usable pixels |
| GIWAXS q map | `q_∥` | `q_z` | at most 800 × 800 | min to max of the usable pixels |
| Cake | q | χ | 800 (q) × 360 (χ, 0.5° each) | q from 0 to the largest q; χ from −90° to +90° |

- Only usable pixels (valid and above the horizon) enter.
- A q map is never finer than the detector samples q. Along each axis the cell is at least the step of that coordinate between a usable pixel and its right and lower neighbours (their root sum of squares; the 95th percentile over the usable pixels), so `N = min(N_max, ⌊range / step⌋)`, at least 32. A 619 × 487 frame then gets about 490 × 580 cells.
- Empty cells are NaN; in the cake, the missing wedge next to χ = 0° stays empty.
- The q maps are stored with row 0 at the largest `q_z`; the cake with row 0 at χ = −90°.
- The maps carry no σ. They are for display and for export as tables (Save ▸ View Data as CSV…); no curve is computed from them.

Implementation: `src/gimap/features/analyze/domain/binning.py`, `src/gimap/features/analyze/domain/cake.py`, `src/gimap/features/analyze/domain/gisaxs.py`, `src/gimap/features/analyze/domain/giwaxs.py`

### 6.9 The two halves of a signed cut

The horizontal GISAXS cut has signed `q_y`, and I(χ) has signed χ. The plots show both halves as measured (±), one half (+ or −), or both folded onto |x|. This choice changes only the display. The horizontal CSV and fit input retain signed qy in Å⁻¹ before any averaging of the halves.

A model is a function of |q|, so a fit takes one curve: one half, or the mean of the halves on |q|:

```text
I(|q|) = ½ [ I_+(|q|) + Ĩ_−(|q|) ]                                                  (6.16)
σ(|q|) = ½ √( σ_+²(|q|) + σ̃_−²(|q|) )                                               (6.17)
```

- The |q| points of the mean are those of the `q_y > 0` half, in the prepared cut of Run Automatic Analysis and its model fit, in the Series map and in Fitting, so one cut gives one mean curve. A half with fewer than two points never sets the grid.
- Between two independent bins on the other half, at fractional distance `t`, the interpolated intensity is `(1−t) I₁ + t I₂` and its variance is `σ̃² = (1−t)² σ₁² + t² σ₂²`. Equation (6.17) gives the marginal standard error of the average.
- Points are averaged only where the other half has measured points on both sides without a hole, or a point at the same |q| (within 1 % of a step). A hole is an interval wider than 2.5 times the local step, the median of the 9 surrounding intervals.
- Elsewhere the measured half stands alone with its own σ. Points of the other half that lie in a hole of this half, or beyond its ends, are added as measured. Nothing is interpolated across a hole.

An endpoint used in two averaged points correlates their errors. Let `Wᵢₖ` be the weight of original bin k in output i, including any merging. Then `Cᵢⱼ = Σₖ Wᵢₖ Wⱼₖ σₖ²`. Two adjacent interpolated midpoints each use one quarter of their shared bin after averaging the halves, giving a covariance of `σ_shared²/16`. The pointwise error is `√Cᵢᵢ`. For fitting with diagonal weights GIMaP uses `fit_sigmaᵢ = √(Σⱼ Cᵢⱼ)`. This accounts for all reused bins and gives a conservative variance for any linear combination because each off-diagonal covariance is nonnegative.

**Automatic choice** (Run Automatic Analysis and its model fit). Only points with finite values, `I > 0` and at least one pixel are used. For each half GIMaP takes:

- the **reach**: its largest |q_y|;
- the **coverage**: the share of bins of width 1.5 × the median |q_y| step that hold at least one point. The bins run from the larger of the two halves' fourth |q_y| values to the half's reach, so the three points next to `q_y = 0` (specular rod, beam stop) are skipped.

The decision, in this order:

1. Only one half is on the detector: that half is fitted.
2. A half is not used when its reach is below 0.3 times the other's, or when its coverage is below 0.6 and more than 0.1 below the other's. The other half is fitted.
3. Otherwise both halves are interpolated linearly onto the |q_y| of the `q_y > 0` half within the common range (from the skipped points to the shorter reach; at least 5 points are needed). The mismatch is `m = median |ln(I_−/I_+)|`. When `m > 0.15` (about 16 %) the halves still disagree after the centre correction (a shadow, an absorber or real in-plane anisotropy): both are kept for display, and the better-covered half is fitted. With the σ of the points, m is taken over the well-measured points only:

```
s = √((σ_−/I_−)² + (σ_+/I_+)²)  ≤  0.10
```

(a 16 % difference is there at least 1.5 σ); far out, at a few counts per bin, the halves of a symmetric pattern differ by tens of percent from counting noise alone. The noisier points are compared in blocks of 20 consecutive points: a block whose weighted mean of ln(I_−/I_+) (weights 1/s²) exceeds 0.15 by 3 of its standard errors — a shadow or an absorber on the weak part of the cut — makes the halves differ too (noise alone passes this about once in 10⁴ blocks; on synthetic cuts a 50 % shadow over the outer 40 % at about one count per pixel is found in 9 of 10). Halves whose overall m exceeds 0.15 only through the noise are averaged, and the reason says so.
4. Otherwise the mean (6.16) is fitted.

**Prepared curve and files.** In the prepared cut a point without a usable σ gets the median relative σ of the other points. A cut without any σ gets 10 % of I in automatic analysis. `<stem>_fit_input.dat` holds both halves with signed q in Å⁻¹. Its record names the halves to fit. Fitting works in nm⁻¹ internally (1 Å⁻¹ = 10 nm⁻¹). Above 1000 points, consecutive groups of `g = ⌈n/1000⌉` points are merged. Intensity uses inverse marginal variance weights, q uses the arithmetic mean, and the weights enter W above. With independent bins the merged error reduces to `(Σ σ⁻²)^(−1/2)`. Without σ both means use equal weights. The last incomplete group is dropped. For an averaged cut the automatic fit table gives the pointwise error in `sigma` and the error used for weighting in `fit_sigma`.

Implementation: `src/gimap/shared/signed_cut.py`, `src/gimap/features/analyze/application/export_record.py`

### 6.10 Reference-peak corrections of a series

The Series map, its traces and the peak followed in a window are described in sections 11.1 and 11.2. This section gives the two corrections that Batch Export can apply to each frame of a GIWAXS series (In-situ corrections; both off by default). A peak that does not change during the run, such as a substrate reflection or an internal standard, is fitted in each frame within `q_ref ± Δ` (defaults 2.132 and 0.035 Å⁻¹; Batch Export says whether the frame on screen has a peak there): a Gaussian on a straight background, weighted by the points' σ as in section 11.3, gives its centre q_obs and its height I_peak above the background. A window without a significant peak (an area below 3 times its error) stops the frame with that reason.

```text
L′ = L · tan 2θ_obs / tan 2θ_ref,   sin θ = q λ / 4π   (repeated up to 3 times, until |ΔL|/L < 10⁻⁶)   (6.18)
g = I_target / I_peak                (I and σ multiplied by g; q unchanged)                        (6.19)
```

Equation (6.18) keeps the peak's radius R = L tan 2θ on a flat detector at right angles to the beam (beyond 2θ = 90° the small-angle L q_obs / q_ref is used); re-reducing the frame with L′ and repeating makes it exact for a tilted detector too. Because the centre is fitted, L′ follows the peak to a small part of a bin. At grazing incidence a change Δz of the sample's height moves the illuminated spot along the beam by Δz / tan αi, a change of L that (6.18) corrects. The reference is taken not to move: its own thermal expansion α_ref ΔT enters every Δd/d₀ with the opposite sign (Si: α = 2.6 × 10⁻⁶ K⁻¹, 0.026 % per 100 K). The target `I_target` is 1 by default; the height above the background, not the highest point, keeps a background that changes during the run out of g. The factor g is taken from the first frame for the whole series, or from each frame. The record of each frame gives the aligned distance and the reference peak's q before and after the alignment, with its error, FWHM and height.

On an invented heating series (60 frames, αi = 0.2°, L = 300 mm, the stage rising 15 µm so that L grows by 1.43 %; a film ring at 1.000 Å⁻¹ whose d grows by 0.400 %, a Si standard at 2.004 Å⁻¹ whose d grows by 0.033 %), Δd/d₀ of the ring at the last frame is −1.01 % uncorrected and +0.353 ± 0.001 % with the distance aligned to Si, within 0.015 % of the 0.367 % the two expansions give, and it changes smoothly from frame to frame.

Implementation: `src/gimap/features/analyze/domain/series.py`, `src/gimap/features/analyze/application/series.py`

### 6.11 SAXS/WAXS in transmission

A frame taken in transmission (a calibrant, or a sample in transmission) has no sample surface: no horizon, no
Yoneda band, no missing wedge. In the mode **SAXS** (SAXS/WAXS in transmission; chosen by hand, or by Auto, section 2.4) every valid pixel
is used:

- q = 4π sin θ / λ of every pixel, and q_y (to the right), q_z (up) from (2.8) with α_i = 0, which are the
  components of q across the beam;
- χ = atan2(q_z, q_y): 0° to the right of the beam, 90° up, ±180° to the left (the detector azimuth); it is not the
  GIWAXS χ of section 6.6;
- `radial`: I(q) over the whole ring, with the bins and errors of section 6.6;
- `azimuthal`: I(χ) from −180° to 180° in 1° bins, in the q window of the strongest ring (or the one set);
- the cut regions (rings, sectors, spots) in this χ. For paired horizontal cuts of half angle δ,
  the left selection is |χ| ≥ 180° − δ and the right is |χ| ≤ δ. Both include their boundaries.
  Each side uses the valid pixels of that side alone. Folding to |χ| combines positive and negative
  angles without counting any pixel twice, including at ±180°. The allowed δ is 0.5° to 89.9°
  in 0.1° steps, initially 10°. The two sectors do not overlap;
- the q map in q_y–q_z and the cake over χ from −180° to 180° (0.5° rows).
  On the q map a ring of magnitude q has a projected radius q cos θ, with sin θ = q λ / (4π).
  Its coordinates are (q cos θ cos χ, q cos θ sin χ).

Mirror filling and the GIWAXS intensity corrections are not applied. A pinned GISAXS or GIWAXS mode on such a frame
is pointed out like any mode that disagrees with Auto. On the public silver behenate frame (five complete rings)
Auto takes this mode; I(χ) covers −180° to 180°, where the GIWAXS mode keeps only the half above the horizon.

Implementation: `src/gimap/features/analyze/domain/transmission.py`, `src/gimap/features/analyze/application/technique.py`

### 6.12 Numbers of an isotropic curve without a model

In the mode **SAXS** the Results tab gives four numbers of the full-ring curve `radial` (section 6.11) that need no
particle model. Each is given with its window and unit, or as *not determined* with the reason and what to do next.
They are computed again whenever the frame or its reduction changes. The points are sorted by q; a point without σ
takes the scatter of its neighbours.

```text
ln I(q) = ln I₀ − q² R_g² / 3                      (straight in q², q·R_g ≤ 1.3)            (6.20)
I(q) = A q^−p + B                                  (high-q points)                          (6.21)
d = 2π / q*,   L = 2π / q*_L                       (maxima of I and of I·q²)                (6.22)
Q = ∫ I q² dq                                      (measured q only, trapezoids)            (6.23)
```

- **Radius of gyration R_g (6.20).** Weighted straight lines of ln I against q², each from one of the first 10 points
  with at least 8 points, ending where q·R_g ≤ 1.3 and starting where q·R_g ≤ 1.0; the widest window whose quadratic
  term is below 3σ wins. R_g is not determined when I rises with q at low q (the highest point of the low-q third is
  3σ above the first points: interference between particles, or the edge of the beam stop), when already the first
  points have q·R_g > 1.3 (structures larger than about 1.3/q_min), or when ln I against q² is curved there (a broad
  size distribution or aggregates). For homogeneous spheres R = √(5/3) R_g = 1.29 R_g (Guinier & Fournet, 1955).
- **Porod exponent p (6.21).** Fitted with a constant B from q·R_g = 4 when R_g is known, else over the upper 40 % of
  log q; the window must span 0.3 decades. p is limited to 0.5–6. The same law is fitted over the upper half of the
  window in log q: when the two exponents differ by more than 0.3 the slope is still changing and the range of the two
  is given instead of one value. p is not determined when it ends within 0.05 of a bound, when I has a maximum of 3σ
  inside the window (Bragg peaks, or the oscillations of particles of one size), when A q^−p is below 2|B| in the lower
  half of the window (the background dominates), or when its σ exceeds 0.5. The words next to p follow Hammouda
  (2010): 4 sharp, smooth interfaces (Porod, 1951); 3–4 rough interfaces, D_s = 6 − p; 2–3 a mass fractal, D_m = p;
  near 2 Gaussian chains or thin sheets; near 1 thin rods; above 4 graded interfaces.
- **Characteristic length (6.22).** The peaks of I are the local maxima of a moving average over 2·⌊N/100⌋ + 1 points
  whose prominence (the height above the higher of the lowest points between the peak and a higher one on either
  side) is at least 3σ of that average. q* is the most prominent; the same is done for the Lorentz-corrected I·q²
  (Strobl & Schneider, 1980). A position is the vertex of the parabola through the highest measured point and its
  neighbours; its ± is half the bin width. Three or more peaks at the ratios of an ordered structure (below) are its
  reflections: q₁ is fitted to all of them, d₁ = 2π/q₁ is given with the structure's lattice length, and R_g and p,
  unless determined, *do not apply*. With R_g determined, a maximum of I·q² at q·R_g ≥ 1 is the particles' own (Kratky) maximum and is not given, and a peak of I
  at q·R_g ≥ 3 is said to be a peak of the shape of particles of similar size, not a spacing.
- **Invariant (6.23).** Over the measured q with the counting σ propagated, without extrapolation to q = 0 or q = ∞.
  Its unit is that of I times Å⁻³; it compares frames of the same set-up, thickness and corrections only, and it
  includes any part of the curve that is not masked (the beam-stop edge, a shadow).

**Ordered structures from peak ratios.** Mesophases — block copolymers, surfactant and lipid phases, mesoporous
silica — give Bragg peaks at fixed ratios to the first, q_n / q₁ = √(m / m₁), with m the allowed h² + k² + l²
(h² + hk + k² for a 2D hexagonal lattice, n² for lamellae):

| Structure | Ratios (first ones) | d₁ | Lattice length a |
|---|---|---|---|
| lamellae | 1 : 2 : 3 : 4 : 5 | d₀₀₁ | period a = d₀₀₁ |
| hexagonally packed cylinders | 1 : √3 : 2 : √7 : 3 | d₁₀ | centre-to-centre distance a = 2 d₁₀ / √3 |
| body-centred cubic spheres (BCC, Im3̄m) | 1 : √2 : √3 : 2 : √5 | d₁₁₀ | a = √2 d₁₁₀ |
| face-centred cubic spheres (FCC, Fm3̄m) | √3 : √4 : √8 : √11 : √12 | d₁₁₁ | a = √3 d₁₁₁ |
| double gyroid (Ia3̄d) | √6 : √8 : √14 : √16 : √20 | d₂₁₁ | a = √6 d₂₁₁ |

Structures with a free axial ratio (hexagonal close packing, Fddd) are not checked: they match nearly any set of
peaks. Peaks less prominent than 5 % of the most prominent are not judged. The lowest peak is taken as the first
reflection; when that names no structure, the second is tried, and a peak below it (such as the edge of the beam
stop's shadow) is recorded apart. A first peak at q₁ ≥ 0.3 Å⁻¹ (d₁ < 2.1 nm)
is taken as an atomic reflection, not judged. A peak matches a reflection of ratio r within max(1.5 % · r, (1 + r) δ / q₁),
δ the ± of one position. A structure is named when it explains every peak up to 5 q₁ (lamellae: up to the tenth
order; peaks further out, such as a particle form factor's, are not judged), with at least three peaks (four for a
cubic structure, on whose close reflections three random peaks fall about one time in twelve) and no more of its
reflections up to the highest peak unseen than seen. Of several, the one with the fewest reflections up to the
highest peak is named: the reflections of lamellae and cylinders are among those of BCC and those of FCC among the
gyroid's, so the denser lattice is named only when a reflection that only it has is seen. Another that explains
the peaks with at most half as many reflections unseen as seen is also given, with the reflections it would add,
and the result is then marked to check. q₁ is the least-squares fit of q_n = r_n q₁ through the origin, its ± the
larger of the scatter and δ / √Σr_n². Reflections allowed but not seen are listed: a form factor can extinguish
some (symmetric lamellae lose the even orders). The result reads *consistent with*: peak ratios of a 1D curve
cannot prove a structure (the 2D pattern of an oriented sample decides). On sets of random peaks between q₁ and
2.5 q₁, three, four or five peaks name a structure in under 1.5 % of cases.

On synthetic curves (q = 0.004–0.35 Å⁻¹, 600 points, 10⁹ counts at the maximum) R_g of spheres of R = 3 and 10 nm is
found within 1 %, p of a q⁻⁴ curve within 0.05 and of a q⁻²·³ curve within 0.02; spheres of R = 50 nm give *not
determined* (structures larger than about 33 nm). On the public silver behenate frame the five orders 1:2:3:4:5 give
d = 5.653 ± 0.002 nm on the q scale of its `.poni`, which is a test geometry 3.3 % off this image (the data README);
R_g and p do not apply.
**Save…** writes the rows as CSV (`<stem>_model_free.csv`, the record in a `#` line) and the analysis record beside it
(`.json`).

**Run Automatic Analysis of a SAXS frame** (SAXS chosen, Auto taking the frame for transmission, §2.4, or
`--technique saxs` of `tools/gimap_agent.py`) gives these numbers after two steps and uses no αi. The geometry is found
as for the other techniques (§3). When the frame has no mask of the user's, Find beam stop (§4.5) runs at its suggested `T` and its
polygon becomes the mask, and the frame is reduced again: an unmasked stop gives a rise or a false peak at the lowest q,
and R_g is then not determined. No mask is drawn when no `T` is suggested, or when the shadow covers more than 15 % of
the detector (it may have joined another dark region); the latter is a point to check. A row marked ! is a point to
check, the others are decisions of the report; no particle model is fitted. On a synthetic frame of spheres of
R = 6 nm (λ = 1.54 Å, 2 m, 172 µm pixels, beam stop and holder at almost no counts), the run masks the stop and finds
R_g = 4.69 nm against √(3/5) R = 4.65 nm.

Implementation: `src/gimap/features/analyze/domain/model_free.py`, `src/gimap/features/analyze/application/model_free.py`,
`src/gimap/features/assistant/application/transmission_procedure.py`

### 6.13 Powder rings in transmission

**Run Automatic Analysis** of a transmission frame without an incidence angle that shows three or more sharp complete
rings (§2.4) fits the peaks of the full-ring curve `radial` (§6.11) as the GIWAXS analysis fits those of its I(q)
(§7.2–7.4), after the geometry, flat-field and beam-stop steps of §6.12. A frame in transmission has no horizon, no
surface normal and no αi: there is no refraction correction, no in-plane/out-of-plane ratio and no orientation, and
R_g and the Porod exponent are not given (Analyze ▸ Results still shows them, with a line saying that the frame shows
powder rings). The report gives:

- q, d = 2π/q, FWHM and area of every peak, with the warnings of §7.4, and the phases given assigned (§7.10);
- the range of the FWHM over the peaks without a caveat. No instrumental width is removed: only on a calibrant of large
  crystallites (LaB₆, Si, CeO₂) are these widths the instrument's resolution, which Fit Peaks in a Window removes from
  a sample's peaks (7.31, §7.14); silver behenate's small crystallites widen its rings;
- the Scherrer length L of each peak without a caveat (§7.8), a lower bound;
- the ordered structure the positions of the peaks without a caveat are consistent with, by the ratio test of §6.12
  (lamellae, hexagonally packed cylinders, BCC and FCC spheres, the double gyroid; a first reflection below
  0.3 Å⁻¹), with d₁ from all its reflections. A position counts as known to half a bin or to twice the median fitted
  error of the peaks, whichever is larger, so that one uncertain peak does not widen the match for all. All the peaks
  are judged; when they name no structure, those higher than 1 % of the highest, then 5 % as in §6.12. The peaks left
  out within the structure's range are named (a second phase, or weaker rings); when three or more of them stand at
  the ratios of lamellae by the same test, with never two orders missing in a row (three peaks at 1:2:5 match by
  chance too often), they are said to be consistent with a second lamellar series with its own d₁ (another phase, or
  in a calibrant an impurity). On the public silver behenate frame the peaks above 1 % are its orders 1–5; the three
  weaker peaks at 0.130, 0.260 and 0.390 Å⁻¹ are consistent with a second lamellar series, d₁ = 4.833 nm (orders
  1:2:3). Analyze ▸
  Results then gives this structure's spacing in the row *Characteristic length 2π/q\** of the same frames, in place of
  the estimate from the maxima of the curve. Heights and
  areas are not corrected for solid angle or polarisation (§6.11): compare them only between peaks close in q.

A peak narrower than three bins and higher than five times its background is a *spike* (§7.4), as hot pixels and
zingers are on I(q); a sharp ring at a short distance is one too. The valid pixels within ±FWHM/2 of each peak's
centre (the band) and 1–2 FWHM from it (the sides) are therefore compared in 24 sectors of 15° of χ. A sector shows
the ring when the mean of its band exceeds that of its sides by three standard errors, taken from the (unbiased)
scatter of the side pixels; a sector with fewer than 3 band or 6 side pixels is not counted, and fewer than 4 counted sectors give
no value. A spike (not a flat-topped box) that shows in at least 80 % of the counted sectors is kept as a peak, and
the report says how many were kept. A hot pixel or a zinger shows in one sector. The GIWAXS analysis makes the same
check over the sectors above the horizon.

**A frame of a calibration standard.** When the file name of a frame names a calibration standard, its rings check
the geometry in use: in Run Automatic Analysis the fitted peaks without a caveat; in Analyze's step Geometry, with any
geometry, the maxima of the azimuthal mean that stand out by at least 0.05 in log(1 + I − I_min), each fitted with a
Gaussian on a sloping background within half the gap to its neighbours (at most 0.025 Å⁻¹) and kept when its
amplitude exceeds five times the noise. Each ring q within 6 % of a line q_line of the standard gives a trial factor
f = q/q_line; the factor that pairs the most rings within 0.3 % of it is kept (each line once; ties: the factor nearest
1), and at least three paired rings are needed. The geometry fits the image when the median of q/q_line − 1 lies within
0.5 %, the limit of a usable calibration (§3.4); a geometry fitted on the image gives about 0.1 %. Otherwise the run
lists a point to check and the step Geometry is marked, with the distance that puts the paired rings on their lines on
a flat detector,

```
L′ = L · median(tan 2θ_ring / tan 2θ_line),                                               (6.24)
```

where 2θ follows from q with the wavelength in use (below 2θ = 90°, where r = L tan 2θ holds; beyond it the ratio
q/q_line is used). The check knows the standard only from the file name: a sample of the same material named like it
(nanoparticles with an expanded lattice, a strained or grazing-incidence film) can lie off the lines by more than
0.5 % with a correct geometry, so the texts say *if this is an image of it*. The public silver behenate frame with its `.poni` (a test
geometry, L = 1583.3 mm) gives +3.16 % on its five fitted rings in the run and L′ = 1633.5 mm (+3.18 % and
1633.7 mm on six rings in Analyze); the calibration of the frame gives 1633.42 ± 0.35 mm, and with it the rings lie
within 0.06 % of their lines in Analyze (five rings) and within 0.11 % in the run (five fitted rings, median −0.03 %),
while the line check of the calibration window gives 0.077 %. The three locate the peaks differently (a Gaussian on
the azimuthal mean, the run's peak fits, the calibration's own integration), so they agree to the error of a peak
position, a few hundredths of a percent here, not to the digit.

On a synthetic frame of an invented cubic powder (a = 10 Å, six rings of FWHM 0.012 Å⁻¹ between q = 0.63 and
1.54 Å⁻¹, λ = 1 Å, 0.2 m, 172 µm pixels, Poisson noise) the six rings are 2.3 bins wide and kept as peaks; their centres
lie within 0.003 % of the drawn ones and their FWHM is 0.0125–0.0126 Å⁻¹, the drawn width widened by the bins. On a
synthetic lamellar frame (d = 100 Å, three orders, 2 m) the run gives d = 100.0 Å from the three orders.

Implementation: `src/gimap/features/assistant/application/powder_procedure.py`,
`src/gimap/features/assistant/application/ring_frames.py`, `src/gimap/features/analyze/domain/peak_pixels.py`,
`src/gimap/shared/radial_peaks.py` (`rings_not_spikes`)

## 7. GIWAXS automatic analysis

The automatic GIWAXS analysis takes the curves that Analyze has reduced from one frame (or a sum of frames) and
derives peak positions, d-spacings, widths, a coarse in-plane/out-of-plane comparison, the orientation
distribution and Hermans orientation factor of the strongest rings, and Scherrer sizes. It needs no AI. It runs
from Analyze's **Run Automatic Analysis**, and the same tools serve the command line (`tools/gimap_agent.py`)
and **Process with AI**. Every step is a fixed rule, so the same input and the same saved instrument profile give
the same numbers. Each rule and its reason is written into the report's *Decisions*.

The order of the steps is fixed: peak search on the full I(q) → comparison of the in-plane and out-of-plane
sectors at every peak → choice of the rings → for each ring, the orientation distribution and Hermans factor, and
the Scherrer size when the ring is a reliable fitted peak.

Units: q in Å⁻¹, d in Å, sizes reported in nm (τ in Å divided by 10), χ in degrees.

Implementation: `src/gimap/features/assistant/application/pipeline.py`

### 7.1 Input: technique, frames and the reduced curves

**Technique.** The frame is classified by the rule of section 2.4 (GIWAXS when `2θ_max > 20°` or `q_max > 1.5 Å⁻¹`). Without a geometry nothing is classified and nothing is analysed. A technique that the user gives, or the mode chosen in Analyze, takes precedence over the classification.

**Frames of a series.** By default the analysis sums the last frames of a series, counted back from the last frame:

```text
n_sum = max( 1, min( 10, ⌊N_frames / 5⌋ ) )                                               (7.1)
```

A series of fewer than 10 frames is therefore represented by its last frame alone. A frame and a sum given by the
user replace this rule.

**Curves.** The analysis uses four curves of the GIWAXS reduction (section 6.6): the radial I(q), the in-plane and out-of-plane sectors (half widths 10° by default), and I(χ) in 1° bins over the ring window of section 7.7. All use the valid pixels above the sample horizon (section 2.3), with the binning, the merging of sparse bins and the standard errors of sections 6.2 to 6.6. χ is that of (2.13): 0° along the surface normal, ±90° in the sample plane, with the sign of `q_y`. Orientation uses the exit-angle selection and default polarisation in §7.7. The other curves use the configured frame corrections (chapter 5).

Implementation: `src/gimap/features/assistant/application/pipeline.py`, `src/gimap/features/analyze/domain/giwaxs.py`

### 7.2 Background: SNIP on LLS-transformed data

The background under the peaks is estimated with the SNIP clipping algorithm (Ryan et al., 1988; Morháč et al.,
1997; Morháč & Matoušek, 2008) on log-log-square-root (LLS) transformed values, with a decreasing clipping window:

```text
v_i = ln( ln( √(y_i + 1) + 1 ) + 1 ),   y_i clipped to ≥ 0                                  (7.2)
v_i ← min( v_i , ½ (v_{i−p} + v_{i+p}) )   for p = P, P−1, …, 1                             (7.3)
b_i = ( exp( exp(v_i) − 1 ) − 1 )² − 1                                                      (7.4)
```

P is the half width, in points, of the widest clipping step. It is derived from a width W in q and the median
bin spacing Δq of the curve:

```text
P = clip( round(W / Δq), 3, ⌊N / 3⌋ ),   W = 0.15 Å⁻¹ for GIWAXS (0.02 Å⁻¹ for GISAXS)        (7.5)
```

Features broader than about W count as background. Because SNIP follows the lower edge of the noise, GIMaP applies
it to a copy of the curve smoothed with a Gaussian of σ = 2 bins, and then lifts the baseline onto the noise:

```text
b_i ← b_i + median{ y_j − b_j : abs(y_j − b_j) < 3 σ_j }                                    (7.6)
```

Here y is the unsmoothed curve and σ its bin error. The shift (7.6) is applied when at least `max(5, ⌊N/5⌋)` bins
satisfy the condition. The baseline serves to find candidates (section 7.3), to start each peak fit and to compare the
sectors (section 7.6). Reported peak heights refer to the local linear background of the profile fit (section 7.4).
The ring orientation fits its own background (section 7.7).

Implementation: `src/gimap/features/assistant/domain/profiles.py`

### 7.3 Peak finding

The search runs on the measured bins of the radial curve (finite values, at least one pixel, `σ > 0`), over its whole
q range. At least 12 bins are needed.

1. The residual `r = y − b` is smoothed with a Gaussian of σ = 1 bin. Local maxima are found with
   `scipy.signal.find_peaks` (any prominence, width ≥ 1 bin). The width w (in bins) is the width at half
   prominence.
2. For each maximum at bin i, the local significance and the relative height are

   ```text
   SNR_loc = mean_k( r_k ) / ( √(Σ_k σ_k²) / m ),   k = i − round(w/2) … i + round(w/2), m bins       (7.7)
   h_rel = r̃_i / abs(b_i)                                                                          (7.8)
   ```

   with r̃ the smoothed residual.
3. A maximum becomes a candidate when `SNR_loc ≥ 3`, `h_rel ≥ 0.02` and `w ≥ 2` bins. The relative-height test is
   needed because bins of many pixels make tiny ripples statistically significant.
4. At most 12 candidates, those of largest prominence, are fitted (section 7.4), in order of prominence. A fit that
   converges closer than half the larger FWHM to a peak already accepted is dropped, unless the widths differ by more
   than a factor 3 and both have SNR ≥ 5 (a sharp reflection on a halo).

**Search status.** The radial search requires at least 12 measured points after range selection,
merging sparse bins and excluding non-finite values, empty bins and nonpositive errors. The configured
bin count can be larger. In the automatic analysis record, `peak_search.status` is `insufficient_points`
below this minimum and `failed` on a search error. In both cases `peak_count` is null. A
`completed` search with `peak_count` zero found no reportable peak under these conditions.

**The cap.** The limit of 12 keeps a run short: candidates that fail or merge take most of the time. When more
candidates qualify, the report says so. The *Decisions* line *peak search* gives "N candidate peaks
found; the 12 most prominent were fitted", the peak search record gives `candidates`, `max_peaks` and `truncated`, and
the title of the series hints says that they come from the fitted peaks only. The peak table, the sector comparison,
the rings analysed and the series hints all use the fitted peaks. Fitting merges or rejects many candidates, so
fitting all of them gives fewer peaks than candidates. `--max-peaks N` (command line) or `max_peaks` (the tools
`find_peaks` and `run_standard_pipeline`) fits more; Run Automatic Analysis in the window always uses 12. On the
public P08 frame 115 candidates qualify; fitting all of them gives 32 peaks in about 8 s, against 12 peaks in under 1 s.

**Peaks seen only in a sector.** In GIWAXS the same search then runs on the in-plane and the out-of-plane sector
curves (section 7.6). A peak found there is added to the peaks of the frame when it has SNR ≥ 5, none of the flags
weak, spike, step edges, broad, fit failed, at edge or resolution limited, and no peak of the full ring is the same
peak, neither a fitted one nor a candidate left beyond the cap (whose position and width at half prominence stand
for it). Two fits are taken as one peak when

```text
|q₁ − q₂| ≤ max( 0.75 (FWHM₁ + FWHM₂), 3 √(σ_q1² + σ_q2²) )   and   max(FWHM₁, FWHM₂) ≤ 3 min(FWHM₁, FWHM₂)
```

The first bound allows for the shift of a ring between the two sectors by refraction when αc is not set; for a peak
of the out-of-plane sector it is at least k sin αi (with αi = 0.2° when αi is not known), the most that refraction
of the incident beam moves a ring along q_z. The second keeps a sharp reflection on a halo apart from the halo and
from a narrow bump fitted on the halo's flank. A peak found on both sectors is added once, with the values of the
sector where its SNR is higher. An out-of-plane peak below the specular q = 4π sin αi / λ, or less than
max(2 FWHM, 0.01 Å⁻¹) above it, is the reflected beam or the Yoneda band and is not added. At most four peaks are
added per sector, those of highest SNR. Such a peak is a reflection that lies in one direction of a textured film and
is diluted in the ring average, or lies there under a broader peak: the π–π stacking of an edge-on polymer on its
amorphous halo. It keeps the q, FWHM and Scherrer size of its sector fit, and its row says on which sector it was seen.
It takes part in the phase assignment and the sector comparison, and is analysed as a ring like the others, with the
halo's shape as the background under it (§7.7, *A ring on a broad peak*). The halo is isotropic: a straight
background beside the window leaves part of it in I(χ), counted as crystallites at random (on a synthetic edge-on
film the random share of (010) came out at more than twice the true one); with the halo's shape, on three synthetic
frames of a film with edge-on and face-on crystallites (αi 0.06°–0.30°), the three shares of (010) came out within
2.5 percentage points of the true ones and the systematic range of f contained the true f.

When no peak qualifies, the report gives the reason and the strongest feature seen (its q, SNR_loc and h_rel).

Implementation: `src/gimap/features/assistant/domain/peaks.py`

### 7.4 Peak profile fit and its uncertainties

Each candidate is fitted with a Gaussian on a local linear background:

```text
I(q) = h_pk exp( −½ ((q − q_0)/s)² ) + b_0 + b_1 (q − q_0)                                        (7.9)
s = FWHM / ( 2 √(2 ln 2) )                                                                  (7.10)
```

**Window and start.** With `FWHM_guess = max(w Δq, 2 Δq)`, the fit uses the bins within
`h = max(3 FWHM_guess, 5 Δq)` of the candidate, and at least 7 of them. The start is h_pk = r at the candidate (at
least 10⁻¹²), q_0 at the candidate, FWHM_guess, b_0 = the SNIP baseline there and b_1 = 0. Bounds: h_pk ≥ 0, q_0 within the
window, 0.5 Δq ≤ FWHM ≤ 2h; b_0 and b_1 are free.

**Fit.** Weighted least squares (`scipy.optimize.curve_fit`, bounded trust region, at most 5000 evaluations) with the
bin errors as absolute σ: Poisson counting errors for photon counts as measured, otherwise the pixel scatter of each
bin (section 6.4). The report's *Decisions* line *uncertainties* names which. The fit is rejected when q_0 lies on the window edge, when FWHM reaches its upper bound,
or when h_pk ≤ 0. If the fitted centre leaves the candidate's half-maximum span (a shoulder or neighbour widened the
candidate), the peak is fitted again with twice the width of its cleaner flank; the refit is kept when it stays
inside the span and is significant.

**Neighbouring peaks.** Alone, the window of one peak can take in the flank of a resolved neighbour, which its linear
background cannot follow. Fitted peaks whose windows overlap and whose centres lie within 3 (FWHM_1 + FWHM_2) of each
other are therefore fitted together, two to four at a time: the Gaussians of (7.9) on one line b_0 + b_1 (q − q_1)
over the union of their windows (q_1 the first centre), started from the single fits, at most 20 000 evaluations.
Each centre stays inside its own window and between the midpoints to its neighbours' single-fit centres, so two peaks
cannot swap or merge; halos (*broad*), spikes, flat-topped boxes and failed fits stay out. The joint fit replaces the
single ones when its χ²_red is below the largest single χ²_red and it turns no peak that fitted well alone
(χ²_red ≤ 10) into a poor fit, and when it changes no peak's FWHM by more than a factor of 2 and makes none a halo
(a broad Gaussian taking up a curved background describes the curve differently, not the same peaks better). Every peak of the group then carries the joint χ²_red, with n − (3K + 2) in place of
n − 5 in (7.11) for K peaks, and the background and slope of the joint line at its centre. A peak that the joint fit
no longer finds significant by (7.13) was part of its neighbour's flank: it is left out and the others are fitted
again. Each peak keeps its own window, and the report says which peaks were fitted together. On an invented curve
with rings at 0.913 and 1.010 Å⁻¹ (FWHM 0.024 and 0.026 Å⁻¹, 3.9 FWHM apart, about 2 × 10⁵ counts at the top), the
single fits give χ²_red = 780 and 1480 (poor fits, SNR 29 and 24 after (7.12)); fitted together, χ²_red = 1.07, SNR
798 and 912, and both centres lie within their errors of the truth.

**Peaks with tails.** A single peak (not fitted with neighbours, neither narrower than 3 Δq nor a halo) that the
Gaussian leaves at χ²_red > 10 is fitted again over its window, from the Gaussian's values, as a pseudo-Voigt of one
FWHM on the same line:

```text
I(q) = h_pk [ η / (1 + 4u²) + (1 − η) exp(−4 ln 2 · u²) ] + b_0 + b_1 (q − q_0),   u = (q − q_0) / FWHM        (7.9a)
```

with 0 ≤ η ≤ 1 and the bounds of the Gaussian. It replaces the Gaussian when its χ²_red (n − 6 degrees of freedom)
is at most half the Gaussian's. Small or strained crystallites give a peak Lorentzian tails, which a Gaussian widens
to take in: its FWHM then exceeds the width at half maximum. The area is A = h_pk FWHM (η π/2 + (1 − η) √(π / (4 ln 2))),
σ_A from the covariance of h_pk, FWHM and η; the report names the shape and η. On the public silver behenate frame the
Gaussians of orders 1–5 leave χ²_red = 3 100–160 000 with FWHM 0.0045–0.0050 Å⁻¹. The pseudo-Voigts (η = 0.82–0.98) give
FWHM 0.0038–0.0039 Å⁻¹, within 2 % of the widths at half maximum of the points, χ²_red 3–14 times lower, and centres
that move by less than 5 × 10⁻⁵ Å⁻¹. A peak still above χ²_red = 10 is asymmetric or has an unresolved shoulder
(*poor_fit*).

**Goodness of fit and errors.** With n points in the window and C the covariance matrix returned for absolute σ:

```text
χ²_red = Σ_i ((y_i − I(q_i)) / σ_i)² / (n − 5)                                                 (7.11)
σ_p = √(C_pp) · max(1, √χ²_red)                                                                (7.12)
```

The errors are inflated when `χ²_red > 1` and never deflated. After the fit, a peak is kept if

```text
SNR = h_pk / σ(h_pk) ≥ 3   and   h_pk ≥ 0.02 abs(b_0)                                                  (7.13)
```

A candidate whose profile cannot be fitted is kept when `SNR_loc ≥ 6`, with the flag `fit_failed` and the width from
step 1 of section 7.3.

**Derived quantities.**

```text
d = 2π / q_0                                                                                 (7.14)
σ_d = 2π σ(q_0) / q_0²                                                                         (7.15)
A = h_pk · FWHM · √( π / (4 ln 2) ) ≈ 1.0645 h_pk · FWHM                                          (7.16)
σ_A = 1.0645 √( FWHM² C_hh + h_pk² C_ww + 2 h_pk FWHM C_hw ) · max(1, √χ²_red)              (7.16a)
```

h_pk is in counts per pixel above the local linear background; A is in counts per pixel × Å⁻¹. σ_A (7.16a) takes the
covariance of h_pk and FWHM from C (indices h and w), so their correlation is included; the peak CSV writes it as
`sigma_area`.

**Flags.** Δq is the median bin spacing.

| Flag | Condition | Consequence |
|---|---|---|
| weak | SNR below 5 | caveat |
| at_edge | q_0 ± 1.5 FWHM outside the searched range | not reliable: "at the end of the data: check" |
| resolution_limited | FWHM below 3 Δq | reported; a size is a lower bound |
| spike | resolution-limited and h_pk above 5 × abs(b_0), the local background; not when its ring shows in ≥ 80 % of the directions measured (§6.13) | caveat |
| step_edges (with spike) | a flat-topped box: its 20 %→80 % rise or fall within 3 bins of the 3-bin average, half-maximum width ≥ 15 bins and ≥ 3 × its edges, top ≥ 10 σ | caveat |
| broad | FWHM above 0.15 q_0 (a halo) | caveat; no size |
| overlap | another peak closer than 0.75 (FWHM_1 + FWHM_2) | reported only |
| poor_fit | χ²_red of the peak fit above 10 (of the pseudo-Voigt when it replaced the Gaussian) | reported ("shape misfit") in the peak table; the errors are those of equation 7.12; position and width are approximate; not used as the instrument's resolution |
| fit_failed | no usable profile fit | caveat |

A peak with a caveat (step_edges, spike, fit_failed, weak or broad, in this order of precedence) is listed in the
report with the reason but is not used for ring selection, sizes or series hints. The same holds for a peak flagged
at_edge, since the end of the searched range may cut off its shape, position and width; the report lists it as "at the
end of the data: check". The peaks left, without a caveat and not at the edge, are the *reliable* peaks.

**Series hints.** From each of the three lowest-q reliable peaks below 0.5 Å⁻¹ (d above 12.6 Å: a lamellar stack or a
mesophase; the orders of an atomic lattice, such as h00 of a perovskite, are reflections the phases index), GIMaP looks
for the orders of a hexagonal series (1 : √3 : 2 : √7 : 3), each order matched within 2 % of its expected q. A series
is reported when at least three orders (the first included) match, √3 or √7 among them. Only the matched ratios are
listed beside the series name. No phase is assigned. Orders 1 : 2 : 3 … of one spacing are not a hint: they are the
layer period below, whose spacing is fitted to every order with its error (a check of ratios within 2 % of the lowest
peak would call series that the layer period rejects); the tool find_peaks gives them by the same rule, without the
sector comparison and the phases.

**Layer period.** The orders q_h = h q₁ of one spacing among the reliable peaks give the repeat distance D = 2π/q₁
of a layer stack: a layer and its spacer, not the thickness of one layer. Peaks that the phases given index are left
out, and peaks the sector comparison marks out of plane are never put into one series with peaks it marks in plane.
The seeds for q₁ are each of the three lowest peaks as the first order, the lowest as the second, and the distance from
the lowest peak to each of the next two. From each seed the orders are taken one after the other, each the peak
nearest h q₁ within 0.10 q₁, with q₁ fitted through the origin after each order,

```text
q₁ = Σ h q_h / Σ h²                                                                             (7.16b)
```

so that a high order is predicted from the lower ones and cannot pull q₁. Then the order furthest beyond
min(0.10 q₁, max(0.05 q₁, 3σ_h)) of h q₁ is dropped and q₁ fitted again, until every order lies within it; the
tolerance is a share of the spacing, the same for every order. A series has at least three orders, at least 60 % of
the orders from its lowest to its highest (1, 3, 5 is a series, 1, 5, 9 is none), no two missing orders in a row (it
ends before them: a peak near 5q₁ without 3q₁ and 4q₁ is not taken as the fifth order; single orders may be missing,
as a layer's form factor can extinguish them), no common factor (2, 4, 6 of q₁ are 1, 2, 3 of 2q₁), q₁ below 0.5 Å⁻¹, and its first order, unless q₁ lies below the start of the
data. Of several, the one with most orders is kept, then a strict one, then the one with fewer missing orders, then
the larger q₁. The series is strict when every |q_h − h q₁| ≤ min(0.05 q₁, max(0.02 q₁, 3σ_h)), and is reported as

```text
D = 2π/q₁ ± 2π σ(q₁)/q₁²,   σ(q₁) = max( √(Σ h² σ_h²) / Σ h² ,  s / √(Σ h²) ),
s² = Σ (q_h − h q₁)² / (N − 1)                                                                  (7.16c)
```

Otherwise the orders do not lie at one spacing within their errors (an asymmetric or overlapping peak, a peak of
another origin among them, the geometry): with four or more orders only the range of 2π h/q_h is reported, without ±,
and a series of three orders that is not strict is not reported. With four or more orders the line q_h = c + h b is
fitted as well, σ(c) and σ(b) the larger of the scatter about the line and the peaks' errors propagated through it.
When |c| > 3σ(c) (and above 10⁻⁶ b, the rounding of exact positions) and the line is a strict series, every order is
shifted by c, which the line through the origin cannot take up: the refraction of the
incident beam (out of plane, c > 0, no film critical angle given) or the beam centre. Then D = 2π/b, and the
deviations and the spacings 2π h/(q_h − c) are taken about that line. Peaks whose fit is poor (χ²_red > 10, 7.4) count
for their position and are named. The errors of the wavelength and the distance are not in the ±. The coherence length
of the stack follows from the widths of its orders (Fit Peaks in a Window, 7.14). Among peak positions drawn at random
(uniform in 0.15–3 Å⁻¹, σ = 0.001 Å⁻¹), a strict series appears in 0.8 % of sets of six peaks and a reported range in
0.3 % (3.1 % and 2.6 % of sets of ten); the rings of fcc, diamond and bcc lattices give none up to a = 15 Å, and above
that the orders 1, 2, 3 of their lowest ring, which are orders of one spacing.

Out of plane, refraction in the film moves the low orders most (2.6), so the spacing depends on the film's critical
angle α_c. A series out of plane (at least one of its orders marked out of plane by the sector comparison, none in
plane) is therefore also computed on the other q_z axis: in vacuum when α_c was given (the kinematic q_z of each peak
by inverting (2.18), sin α_f = √((q_z/k − Re√(sin²α_i − sin²α_c))² + sin²α_c)), else inside a film of
α_c,max = 0.25° × λ/Å, the largest critical angle of common films (2.6), where a peak below the exit angle α_c,max is
left out. When D ± 2σ (or the ranges) of the two do not overlap, both are reported (or that the other axis gives no
series), and D is marked to check unless α_c was given, not computed from the density of a crystal and not left at
the field's starting value: a film with pores or ligands has a smaller α_c, and its D lies between the two. Without α_c, a series found only inside the film of α_c,max is reported, marked to
check, when it is strict with at least four orders: among random peaks (as above, α_i = 0.1–0.2°) this adds one to
0.02 % of sets of six and 0.18 % of sets of ten. The peaks left out within 0.10 q₁ of an order, up to one order beyond
the highest, and the peaks that are orders only on the other axis are named with their distance from h q₁. A phase
scale (7.10) is named beside D: an error of the geometry moves D by the same share. The Methods of report.md describe
the series and the other axis.

Implementation: `src/gimap/features/assistant/domain/peaks.py`, `src/gimap/shared/layer_orders.py`,
`src/gimap/features/assistant/application/pipeline_layers.py`

### 7.5 Which rings are analysed

Among the reliable peaks (no caveat, not at_edge), the analysis takes the **three of largest area A** (7.16); the
number is an option (`--rings N`). A ring the user names (`ring_q`) is added when no chosen peak lies within half its
FWHM. Each chosen ring gets an orientation analysis (section 7.7). A Scherrer size (section 7.8) is computed when a
reliable peak lies within half a FWHM of the ring. A peak seen only in a sector (section 7.3) gets its size from its
sector fit and no orientation analysis. The rings left out, and why, are listed in the *Decisions*.

Implementation: `src/gimap/features/assistant/application/pipeline.py`

### 7.6 In-plane and out-of-plane sectors

For every radial peak and every peak seen only in a sector (q_0, FWHM), the in-plane and out-of-plane sector curves
are compared. Each sector gets its own
SNIP baseline b_s (7.2–7.6; P from W = 0.15 Å⁻¹ and the coarser of the two sector bin spacings, at least 3 points).
The net intensity per pixel and its error are averaged over the m bins with `abs(q − q_0) ≤ h`:

```text
h = max( 0.5 FWHM, 1.5 Δq )                                                                 (7.17)
N_s = mean( I_s − b_s ),   σ_N = √(Σ σ²) / m                                                 (7.18)
```

A sector "sees" the peak when `N_s / σ_N ≥ 3`. When both do,

```text
ρ_oi = N_oop / N_ip                                                                            (7.19)
σ_ρ = abs(ρ_oi) · √( (σ_oop / N_oop)² + (σ_ip / N_ip)² )                                        (7.20)
```

ρ_oi ≥ 2 is reported as *mainly out-of-plane*, ρ_oi ≤ ½ as *mainly in-plane*, anything between as *both sectors*.
A sector whose own background is below 0.2 times the background of the full ring at that q (the radial baseline)
is taken as shadowed (beam stop, absorber, insensitive area) and is not compared. A sector without pixels at q_0 is
named as not measured.

This is a coarse comparison of two 20°-wide sectors; sections 7.7 and 7.11 give the orientation distribution.

Implementation: `src/gimap/features/assistant/domain/orientation.py`

### 7.7 Ring orientation and the Hermans orientation factor

With a phase assignment, the joint crystal orientation fit of §7.11 uses the same radial windows, detector errors and folding. When the CIF supplies film optical constants, that fit models refraction and attenuation of both film waves and uses measured pixels down to the horizon of the active q map; an exit-angle or polar-angle limit set by the user still applies. The single-ring Hermans factor and pole figure use the pixel selection described below.

**Ring window.** The ring is centred on the fitted q_0 of the nearest radial peak (when one lies within
`max(2 FWHM, 3 Δq)` of the requested q), with the half width

```text
h_χ = max( 0.75 FWHM, 2 Δq ),   limited to 0.04 q_0 for a broad peak                          (7.21)
```

Without a fitted peak the window is ±1.5 % of the requested q. The pixels with q in this window give I(χ) in 1° bins.

**Radial sampling.** A ring a few pixels wide in q is caught by a few tens of pixels per 1° bin, and where they fall
across its radial profile changes from bin to bin (more of one bin's pixels at the ring's top, more of the next one's
on its flanks): on a Pilatus-like detector (172 µm pixels, 200 mm) a ring at q = 1 Å⁻¹ with a FWHM of 0.019 Å⁻¹ gives
bin means that scatter by ±6 % about the orientation distribution, more than the counting error of a strong ring,
and a model that describes the ring fails its χ² test. With a line fitted to I(q) under the window (centre q_c,
FWHM w, the fit that gives b below), the net intensity of each bin is multiplied by

```text
s_χ = ⟨g⟩_window / ⟨g⟩_bin,     g(q) = exp(−4 ln 2 (q − q_c)² / w²)                         (7.21a)
```

the mean of g over the window (uniform in q) divided by its mean over the bin's pixels, and its error by the same
factor; for a pseudo-Voigt line g is (1 − η) times this Gaussian plus η times the Lorentzian of the same FWHM. Over a window of ±0.75 w a bin whose pixels sample the ring evenly has s_χ = 1, one whose pixels all lie at
its top 0.65, one whose pixels all lie at the window's edges 3.1 (where a detector edge or gap cuts the ring's top);
there its mean depends on the shape of the tails, where a Lorentzian ring lies above the Gaussian. A bin with
s_χ > 4, possible in a window much wider than the ring, is unmeasured. A bin of one or two pixels is corrected
like the others; its error, scaled by the same factor, is large. The correction assumes that the
ring's centre and radial shape are the same at every χ; a ring whose q changes with χ (strain, refraction near the
sample horizon) is corrected with the shape at its mean q. This leaves about ±1–2 % in the example, from the polar
angles of the pixels inside each bin. Without a fitted line the bins are not corrected. The record of I(χ) gives
the range of s_χ and the bins left unmeasured (`radial_sampling`). The correction is on by default and can be switched
off (Mask & Corrections), which leaves each bin the plain mean of its pixels.

**Pixel selection and background.** The orientation profile uses measured pixels, with polarisation correction on by default (when no frame value is selected: factor 0 for a laboratory Kα wavelength, else 0.99; §5.3) and the selected solid-angle, absorption and flat-field corrections. On a tilted detector (pyFAI's rot1, rot2) a ring lies at different distances from the sample around its circumference, and so does the solid angle of a pixel: ∝ L/|t|³, L = D cos τ the perpendicular distance, D the distance to the direct beam, τ the tilt and t the vector from the sample to the pixel. Unless the frame is divided by its solid angle, the profile divides each pixel by its solid angle relative to a detector perpendicular to the beam at the same 2θ, cos τ (D/t_∥)³ with t_∥ the component of t along the beam; this is 1 on an untilted detector, where the solid angle is the same all around a ring. With rot1 = 5° and rot2 = 3°, at 2θ ≈ 22°, the ratio spans 0.88–1.14 around the ring. Pixels with α_f below the selected minimum are removed before binning. The automatic minimum is twice the film critical angle when supplied, otherwise twice the incidence angle, but not below twice the critical angle of the least dense common films, 0.10° per Å of wavelength: at an incidence below it, the transmission of the exit wave through the film surface and the Yoneda band of the diffuse scattering raise the intensity within about 2 αc of the sample horizon, where the in-plane part of a ring lies. The background fit uses I(q) in the same intensity units: in each χ sector 5° wide that reaches every radial bin, the mean of its pixels per bin, and these sector means averaged with one weight per sector at all q, the inverse of the median variance of its bin means (with fewer than three such sectors, the mean of all pixels per bin). The baseline is then the same weighted mean of the sectors' backgrounds: a sector of high background, such as one next to the horizon, has the larger variance and the smaller weight, and the side bands below are referred to b with these weights. The mean of all pixels of a bin weighs each χ by its share of the bin's pixels, and that share jumps from bin to bin with the pixel grid: over a ring whose intensity lies in a few degrees of χ the jumps make I(q) jagged, and no line shape fits it. A Gaussian and a pseudo-Voigt (Lorentzian share η between 0 and 1), each on a straight baseline, are fitted over three ring-window widths, and the pseudo-Voigt is kept when its corrected Akaike criterion (below) is the lower and η is not at 0: a Gaussian leaves a ring's Lorentzian tails to its baseline, which then rises under the ring by a few per cent of the ring's height and is subtracted at every χ; on a ring without such tails η free only widens the error of b. Where I(q) bends there (the steep small-angle tail under a low-q ring, an amorphous halo under a sharp ring), a straight baseline passes above or below it at the ring: by about 2 % of the background on the tail 30 + 300 exp(−q / 0.25 Å⁻¹) under a ring at 0.40 Å⁻¹ with a window 0.06 Å⁻¹ wide, which a weak ring feels most. The chosen line, η fixed at its value, is therefore also fitted on a quadratic baseline, its FWHM held between two q steps and twice the window width; the quadratic baseline is kept when its corrected Akaike criterion, AICc = N ln(χ²/N) + 2K + 2K(K + 1)/(N − K − 1) with K = p + 1 for the p parameters and the scale of the errors and N the number of points (no model is preferred with N ≤ K + 1), is the lower and its quadratic term and the peak area each exceed three standard errors. The mean of the baseline over the window is the background b (I(χ) takes the mean pixel of the window; on a curved baseline this is not its value at the window centre), and the centre of the line is the ring's centre in q. A bin of I(χ) whose pixels cover only part of the window (beside a module gap, at the edge of the missing wedge, at the exit-angle cut) holds the baseline's mean over the q of those pixels, not b; before binning, each pixel of the window therefore gives up B(q) − b, with B the fitted baseline (straight, quadratic or on a broad peak, below), and keeps the counting variance of its counts (the baseline's shape across the window is taken to be the same at every χ; a baseline that falls below zero in the window is not used for this). Without this step the bins beside a gap stand many standard errors off on a steep background: on a synthetic polymer film at αi above αc the two-direction fit (§7.11) of the π–π ring on its amorphous halo had χ²_red of 25–35 without it and below 0.5 with it, and its shares came within one point of the true ones. Without a peak fit whose centre lies in the window, a straight line and a parabola are fitted to I(q) over three window widths without the window, and the parabola is kept when the corrected Akaike criterion prefers it and its quadratic term exceeds three standard errors: b is then its mean over the window, with the error from the fit (scaled by √χ²_red when above 1), and the parabola is the baseline B. On the steep small-angle tail the mean of I(q) beside the window lies above the mean under it (the tail curves upward), and a frame without a ring then gets a net intensity below zero at every χ: on 16 noisy synthetic frames of that kind rDoC averaged about four of its standard errors below zero, and with the parabola less than half a standard error from zero. Otherwise the straight line's mean over the window gives b, with its error scaled the same way, and the line is the baseline; with fewer than three radial bins on a side of the window, the mean of the bins within half a window of it gives b, without an error. The test of section 11.19, (11.75), keeps a background from being read as a ring. Results ▸ Orientation
applies that test to the frame on screen too, and Run Automatic Analysis to each ring it analyses: without a ring
above the background it gives rDoC and says why the measured f and the pole fit are not determined.

**A ring on a broad peak.** A sharp ring on the flank of a broad peak of I(q) (an amorphous halo, a liquid, a broad
ring of small crystallites) sits where the baseline turns, and a line fitted on a straight or quadratic baseline over
three window widths can take the broad peak's top for the ring. On a synthetic polymer film with an amorphous halo
under its π–π ring, b came out a tenth below the true value at an αi below αc and a third to a half below it above
αc, and the random share of that ring more than twice the true one. The broad peaks of the frame are therefore found
in its radial I(q): the peaks of the radial search (7.3) wider than 0.15 q, fitted and not cut off at the end of the
data, each fitted again as a Gaussian on a straight line over its centre ± 1.5 FWHM, without the points within 1.5
FWHM (at least 4.5 q steps) of every sharp peak and every candidate left beyond the search's cap, in I(q) and in the in-plane and
out-of-plane sector curves (a ring that stands out on one sector only lies under the halo in I(q)). The search fits a
halo together with the rings on it, which bias its centre and width. A ring whose window is narrower than 0.6 w_h,
with the window centre q₀ within w_h of q_h (within 1.5 w_h when the amplitude A there exceeds three standard
errors), has the baseline

```text
B(q) = A exp[−4 ln 2 ((q − q_h) / w_h)²] + c₀ + c₁ (q − q₀),    b = ⟨B⟩_window                      (7.21b)
```

with q_h and w_h the broad peak's refitted centre and FWHM, held; A ≥ 0, c₀ and c₁ free; under a pseudo-Voigt with
η free, over three window widths. Where A comes out at 0 or the fit finds no ring, the baselines above decide. The
error of b combines in quadrature the error from the fit (scaled by √χ²_red when above 1), the larger shift of b when
η is held 0.2 below and above its fitted value, within 0 to 1 (the ring's Lorentzian tails and A trade against each
other), and half the change of b when q_h moves by its error either way, and the same for w_h. On the synthetic film this b of the π–π ring, of rings on the
halo's other flank and of a ring 1.2 w_h from it came within a few per cent of the ring's height of the true mean
background over the window, each within two of its standard errors, at αi below and above αc;
below αc the shares of the π–π ring, with their errors or ranges, contained the true ones, and above αc its
two-direction shares came within one point of them. The record of the ring gives the broad peak (`background_halo`: q, FWHM
and their errors) with the background's source; rings far from a broad peak keep the baselines above.

**Background around the ring.** b is the level averaged over χ. Counts flat on the detector (fluorescence, an
unpolarised source) become uneven around the ring once divided by the polarisation factor, and next to the sample
horizon the long exit path through the film lowers the background together with the ring; a b constant in χ then
moves intensity between χ. The level is therefore also measured beside the ring, in sectors of signed χ 5° wide (the
two sides of the detector separately). Two side bands in q, one below and one above the window, start max(3σ, h_χ)
from the ring centre (σ = FWHM / 2.355 of the fitted ring, h_χ the window half width of (7.21)); each is half a
window wide (at least four radial steps) and split into four slices. In each sector a slice has the unweighted mean
of its pixels, with the larger of the detector-model error and the standard error of the pixel values; a sector with
fewer than 20 pixels in a side band or in the window, or fewer than 4 in a slice, is joined with the next, up to 30°
(next to the horizon a low-q ring has a few pixels per slice in 5°, and the background there can change within 5°);
sectors left over at χ = +90° join the group before them, as those at −90° join the group after them.
A ring with Lorentzian tails adds to the bands in proportion to its own intensity: the line of the background fit
(else a pseudo-Voigt on a straight baseline fitted to the radial means over the bands) gives the line shape, and each
slice loses that line shape times the sector's net window mean (window mean minus the level,
solved in four rounds; a sector without net ring intensity loses nothing, and the level's error is divided by
1 − t̄, t̄ the mean share of the line shape in the bands). A weighted straight line through the eight slice means gives the sector's level at the ring
centre, B_s, and its error σ_s. A sector whose slices leave the shape all sectors share (the whole ring's residuals,
scaled to its level) with a χ² probability below 10⁻³ and by more than 5 % of its level holds a spot or an arc of its
own and is left out. A background changes both bands together, another reflection beside the ring only one: the
means of the lower and the upper band, sector by sector, must lie on one straight line U = a + c L with
1/3 ≤ c ≤ 3 (χ² with the errors of both, σ_U² + c² σ_L²), and the sector farthest from it is left out until χ² has a
probability of at least 10⁻³ or the largest residual is within 2 % of U. The levels are used when they differ: χ² about their weighted mean with probability below 10⁻³
and the largest deviation above max(5 % of the mean, 3 × the median σ_s). They are then shifted together so that
their mean with the sector weights of the I(q) above is b, which keeps the curvature correction above, and b(χ) is the straight line
between neighbouring sector centres, constant beyond the outermost. Each band alone must then also change around
the ring (χ² of its sector means about their mean with probability below 0.01). Otherwise, and when more than a third of the
sectors are left out or the tails add more than 30 % of the ring to the bands, b is constant in χ. An arc of another
reflection whose edge stays within the 2 % still lifts the sector next to those left out: by up to 3 % for an arc
30 % above a background that changes by 40 %. An arc of another reflection some 40° wide or more that peaks where
the background does changes both bands alike and is not told from it.

On the public P08 MAPbI₃ frame (α_i = 0.075°) the level beside the ring at 2.00 Å⁻¹ is 26–33 counts/pixel up to
|χ| = 70° and falls to 20 at 75–80°, 15 at 80–85° and 5 at 85–90°, next to the horizon at 89°, while b = 28.0. A b
constant in χ removes up to 23 counts/pixel too much from the ring there.

The ring profile records the sector levels, their errors and both tests in `orientation_settings.background_chi`;
the pole-figure record gives the measured f with b constant in χ as `background.herman_measured_constant`, and the
pole-figure CSV the background subtracted in each |χ| bin as its last column.

Each measured I(χ) bin has the σ of the detector error model of §6.4. Mirror filling of the radial curve leaves the
ring pixels and their errors unchanged. The saved ring records the model in `orientation_settings.error_model`.

**Folding.** The two halves ±χ are combined into 90 bins of `abs(χ)`, bin k covering [k°, k+1°), with centre
χ_k = k + 0.5°, by inverse-variance weighting:

```text
Ī_k = Σ_j w_j (I_j − b_j) / Σ_j w_j,   w_j = 1/σ_j²                                          (7.22)
σ_k = 1 / √( Σ_j w_j )                                                                       (7.23)
```

b_j is b, or b(χ_j) when the background was measured in sectors. Bins without pixels are unmeasured. When `b > 0`,
bins whose intensity is below 0.2 b (a shadow), and their neighbours, count as unmeasured too; b is the ring average
here also when the background was measured in sectors, since next to the sample horizon the background falls together
with the ring. Where the background changes around the ring by more than a factor of five, the darkest bins can count
as a shadow although nothing covers them.

At the high-|χ| edge set by the exit-angle cut, GIMaP also excludes a contiguous run of weak bins.
Starting in the last measured bin at that edge, it moves inward while Ī_k ≤ 0.05 M, where M is the
median net intensity of measured, unshadowed folded bins. When the background was measured in sectors, a bin
with Ī_k ≤ 0.25 M is judged against the ring average of b, Ī_k + b̄_k − b̄ with b̄_k the folded b(χ_j), for the same
reason as the shadow test; a brighter bin is not dimmed by the horizon. A gap or a bin above the threshold ends the
run. The test requires M > 0. An isolated weak bin inside the ring stays in the sum. The report gives
the edges of the excluded 1° bins. The pole fit uses the same selection.

**Requirements.** No factor is computed when fewer than 10 χ bins are measured, when no folded bin reaches
`Ī_k / σ_k ≥ 3`, or when the measured share of the sin χ weight is below 80 %:

```text
C_w = Σ_{k measured} sin χ_k / Σ_{k = 0…89} sin χ_k ≥ 0.8                                    (7.24)
```

The sin χ weight makes the range near the sample plane count most. A missing wedge of `abs(χ)` below 10° costs only
1.5 % of the weight (C_w = 0.985); an isotropic ring seen only for `abs(χ)` below 60° gives C_w = 0.50 and is refused.

**Hermans factor.** For a fibre texture about the surface normal, with signed background-subtracted bin means and positive total weight:

```text
⟨cos²χ⟩ = Σ_k Ī_k sin χ_k cos²χ_k / Σ_k Ī_k sin χ_k                         (7.25)
f = ( 3 ⟨cos²χ⟩ − 1 ) / 2                                                                    (7.26)
```

The sums run over the measured bins. f = 1 means all orientations along the normal, f = 0 random, f = −½ all in the
plane (Hermans & Platzek, 1939; for GIWAXS see Baker et al., 2010).

Both sums use the solid-angle measure for pole density, sin χ (5.12), for either map Lorentz setting. Signed net intensities allow upward and downward background fluctuations to cancel. Near zero total signal the ratio is unstable: an f outside [−½, 1] by more than twice its statistical error is shown with the note that it lies outside the range of an orientation factor and is no orientation.

**Isotropic reference.** Because unmeasured bins bias f, the report gives the value an isotropic ring would have on
the same measured bins:

```text
f_iso = f  evaluated with Ī_k = 1 on every measured bin                                      (7.27)
```

Compare f with f_iso: on a partly measured ring a random orientation does not give f = 0. With the code's 1° bins, an
isotropic ring with `abs(χ)` below 10° missing gives f_iso = −0.015; with `abs(χ)` below 20° missing, f_iso = −0.058
(C_w = 0.94); a ring measured only up to `abs(χ)` = 80° has f_iso = +0.10.

**Uncertainty.** Monte Carlo with 200 draws and a fixed seed (0):

```text
f^(m) = f( Ī_k + ε_k^(m) ),   ε_k^(m) ~ N(0, σ_k²),   m = 1 … 200                             (7.28)
σ_f = standard deviation of { f^(m) }                                                        (7.29)
```

σ_f is a statistical uncertainty: it propagates the bin errors σ_k of section 6.4 (on the public P08 frame, a
floating-point frame, these are the pixel scatter). With a background measured in sectors, each draw also moves every
sector level by ε_s ~ N(0, σ_s²) with the mean over the ring kept at b, so the bins a sector reaches move together.
The uncertainty of the level b, of the window and of the geometry is not in it; the systematic range below covers b
and the bins next to the sample horizon.

**Maxima and texture text.** The folded profile is interpolated across unmeasured bins and smoothed with a Gaussian
of σ = 1.5 bins. Maxima need a prominence of at least 3 times the median σ_k, and are reported only in measured bins
(at most three, by height). Their FWHM is the width at half height above the lowest measured value; a maximum at the
fold edge (0° or 90°) has its width doubled. The texture sentence follows these rules, in order:

| Condition | Text |
|---|---|
| max − min of the smoothed measured profile below 3 × median σ_k | isotropic within the noise |
| a second maximum ≥ 0.85 × the highest and ≥ 30° away | no single preferred orientation |
| abs(f − f_iso) below max(0.1, 3σ_f) and the highest maximum within 20° of 0° or 90° | no clear preferred orientation (f − f_iso and the margin are given) |
| highest maximum below 20° but f − f_iso < 0, or above 70° but f − f_iso > 0 | no single preferred orientation (the maximum and f disagree) |
| highest maximum below 20° | oriented along the surface normal |
| highest maximum above 70° | oriented in the sample plane |
| otherwise | tilted, maximum at ±χ |

A maximum next to an unmeasured range is flagged, since the true maximum may lie inside that range.

Once the pole fit (§7.11) has run, a ring whose fit converged with χ²_red ≤ 5 and identifiable parameters (its
isotropic fraction or width may end at a bound, or its FWHM exceed 100°: that is what a ring without an oriented part
gives) is said to have *no preferred orientation*, in place of the sentence above, when all of these hold: abs(f − f_iso) < max(0.03, 3σ_f); the net I(χ)
is flat, the reduced χ² of a constant over the measured bins at most 2.5 with 2 % of each bin's intensity added to
its error; the fit finds no second direction; and its oriented fraction 1 − φ is below three standard errors, or its
FWHM is 100° or more. The maxima of such a ring are its noise and the remaining unevenness of the corrections. A ring
with maxima at χ ≈ 0° and 90° can give f ≈ f_iso, but its I(χ) is not flat; a broad real texture lies more than 0.03
from f_iso. When the fit cannot identify its parameters (a ring of a few counts, whose fit takes a spike of noise for
the oriented part) but the other conditions hold, the ring is said to have no preferred orientation from its flat
I(χ) and f alone, without a value of 1 − φ. Conversely, when the sentence above names no orientation (*isotropic
within the noise* or *no clear preferred orientation*) but the pole fit passes its test with one oriented part
above three standard errors, narrower than 100° and with χ₀ within 20° of 0° or 90°, the ring is said to hold *a
minor part with these planes parallel to the substrate* (or *perpendicular to the substrate*), with 1 − φ and the
FWHM; from 1 − φ = 20 % it is *an oriented part*, since an in-plane part of 25–50 % can leave f near f_iso. A few
per cent of the crystallites in a narrow cone change f by little, but the fit resolves them.

A systematic range of f that includes 0 does not exclude a random ring by itself, but the pole fit can: when it
resolves an oriented part (it passes its test, 1 − φ is above three standard errors and the FWHM below 100°), the
report gives that part and its χ₀ in place of *a random orientation is not excluded*. (f − f_iso is not used for this:
σ_f is statistical, and a background that slopes around the ring moves f by more.) Planes tilted near the angle where
the second Legendre polynomial vanishes,

```
P₂(cos χ₀) = (3 cos² χ₀ − 1) / 2 = 0   ⇒   χ₀ = arccos(1/√3) = 54.74°
```

give f ≈ 0 whatever share of the crystallites is oriented; within 5° of it (|P₂| ≤ 0.12) the report says so. f does not measure
such a texture; 1 − φ, χ₀ and the FWHM of the pole fit do, and the Results row gives them with the tilt of the planes
from the substrate.

The report's *Decisions* line *texture rule* states the rule, and every ring row gives the measured f, its statistical error and
its systematic range. f − f_iso is a coverage diagnostic for the texture rule; it does not restore the intensity
missing from f.

**Systematic range.** f (7.25–7.26) is recomputed for each combination of exit-angle minimum × {0.5, 1, 2}, horizon intensity threshold {off, 0.05 M, 0.10 M} and background shift {−σ_b, 0, +σ_b} (of the whole b(χ) when it was measured in sectors). Without a fitted standard error of the background, σ_b is 20% of |b|. Each resulting folded profile is used in these ways:

- The measured bins, with the gaps left empty. The nominal selection gives the reported central f and f_iso.
- The unmeasured high-angle edge continued to 90° at the mean net pole density of a 10° band. The band lies before an attenuated tail: among contiguous tails in the last 10° of measured coverage, from the longest down, the first whose bins are all measured and below 75% of the mean net density of the 10° before it. Without such a tail the band is the final 10° of coverage.
- With an attenuated tail, also the tail dropped with the horizon gap left empty, and tail and gap both filled at the band density.
- Separately, the wedge from 0° to the first measured bin filled at the mean net density of the first 10° of coverage. When the nominal pole fit and the fit for that selection are both determined, their model fill of this wedge also enters, with one propagated standard error on either side (§7.11); when the ring has two directions (§7.11), their model fills it instead.

Band means are arithmetic means of the measured folded Ī_k. A continued density is bounded below by zero and multiplied by sin χ_k **at the target bin** in both sums. Elsewhere the signed measured densities are kept. Internal gaps stay empty. The bracket gives the smallest and largest f across these alternatives and names the settings and scenario of each endpoint. When its width exceeds 0.05, the report gives f as this range, rounded to two decimals, in place of the central value; a range that includes 0 adds that a random orientation is not excluded. An unmeasured peak stronger than the neighbouring band can put f outside this range; errors of the geometry, and a background that varies with χ on a finer scale than the 5° sectors, also shift f.

For the public P08 MAPbI₃ ring at 0.997 Å⁻¹ and α_i = 0.075°, with the background measured in sectors, the central estimate is f = 0.137 ± 0.0028 (stat), with f_iso = 0.0563; with b constant in χ it would be 0.142. The unmeasured 84–90° interval accounts for 10.5 % of the full sin χ weight (7.24). Continuing the band before the attenuated bins through them and the gap gives the lower limit of 0.0708 at b − σ_b. Removing the attenuated bins and leaving the gap empty gives the upper limit of 0.145 at b + σ_b.

Implementation: `src/gimap/features/assistant/domain/orientation.py` and `src/gimap/features/analyze/domain/crystal/pole_systematics.py`, with the window in
`src/gimap/features/assistant/application/tools.py`

### 7.8 Crystallite size (Scherrer)

The Scherrer equation (Scherrer, 1918) written in q gives the crystallite size τ (the code's `L`) from the FWHM of the peak fit (7.9, or the pseudo-Voigt 7.9a) in Å⁻¹:

```text
τ = 2π K / β_q                                                                               (7.30)
β_q = √( FWHM² − FWHM_instr² )                                                               (7.31)
σ_τ = τ · FWHM · σ_FWHM / β_q²                                                                (7.32)
```

(7.30) is the usual `τ = K λ / (β cos θ)` with `β = Δ(2θ)` in radians, since `β_q = (2π/λ) cos θ · β`.
(7.31) removes an instrumental width by Gaussian quadrature; (7.32) is the exact derivative of (7.30–7.31) with
respect to FWHM. Defaults: K = 0.9 (Patterson, 1939; Langford & Wilson, 1978). **Run Automatic Analysis passes no
instrumental width (FWHM_instr = 0)**, so every automatic size is a lower bound of the coherence length and is
reported with "≥". The beam footprint and divergence, the sample–detector distance and pixel size, the q binning, the
mixing of directions over all χ (Smilgies, 2009), strain and paracrystalline disorder all broaden the radial peak, and
none of them is subtracted. **Fit Peaks in a Window** removes the footprint by convolution (§7.14). A size is also a lower bound when FWHM is below 3 bins (binning-limited). A script or
Process with AI can pass K and FWHM_instr to the tool.

**FWHM_instr from a calibrant.** **Use as Instrument Resolution** in the results of a powder run (§6.13) keeps the
FWHM of its rings without a caveat whose shape the fit describes (not *poor_fit*), (q_k, FWHM_k, σ_k): of the
Gaussian, or of the pseudo-Voigt (7.9a) of a ring with tails, as Fit Peaks in a Window measures a width. It keeps
them with the run's distance, wavelength and pixel size. Fit Peaks
in a Window then takes FWHM_instr at the centre q_c of its window, linearly between the two rings about q_c (σ from
those of the two rings), or the FWHM of the nearest ring when q_c lies beyond them; a law fitted to a few rings
(Caglioti) can swing far beyond the last one. It does so only for a frame whose distance is within 1 %, and whose
wavelength and pixel size are within 0.1 %, of the calibrant's; on another frame the dialog says which differ and
does not use it. Nor is it used on a GISAXS cut along q_y: the rings' widths are radial widths at their q, not the
resolution along q_y. The calibrant is kept, with the date it was given, for later sessions, which offer it for a
frame of its set-up and take it only when accepted: the beam size and the slits, which the set-up check does not see,
change the widths too. The record and the CSV header name the calibrant (with its SHA-256), its rings and set-up, q_c
and how FWHM_instr was taken. The calibrant's own crystallites must be large: LaB₆, Si or CeO₂ give the instrument's width, while the
rings of silver behenate, and of any ordered mesophase, are wider. The button is therefore not offered for a frame
whose file name names silver behenate, for rings that name an ordered structure (§6.12), or when every ring is
*poor_fit*; the Results say which.

No size is given when FWHM ≤ FWHM_instr or FWHM > 0.15 q_0. For such a halo the report gives 2π/FWHM as a correlation
length.

For example, q_0 = 1.50 Å⁻¹ and FWHM = 0.03000 ± 0.00060 Å⁻¹ give d = 4.19 Å and
τ ≥ 188.5 ± 3.8 Å. In nm the report gives τ ≥ 18.85 ± 0.38 nm.

Implementation: `src/gimap/shared/crystallite_size.py`

### 7.9 What the report states

For each peak: q_0 ± σ, d ± σ_d, FWHM ± σ, height, local background, area, SNR, χ²_red, flags and caveat, the sector
preference and ρ_oi, and the size with its lower-bound mark and note. For each ring: the q window, coverage (unweighted
share of measured 1° bins), C_w, measured f ± σ_f [systematic range], isotropic reference, peak directions, missing and shadowed ranges, fitted f and oriented fraction. The record keeps the background, polarisation, exit threshold, scenario results and fit-quality reasons. Reports round each positive statistical uncertainty to two significant digits and the estimate to the same decimal place. Decimal ties round to even. The systematic range is shown separately. In compact tables, parentheses give the uncertainty in units of the last displayed digit. Search limits, settings and open questions accompany the results. The *Decisions* say what the numbers are:

- *q*: kinematic, no refraction correction. Near or below the film's critical angle, refraction shifts q_z by up to
  about k sin α_i, and the line gives that number for the frame (`2π/λ · sin α_i`; 0.0119 Å⁻¹ for the public P08
  frame at α_i = 0.075°, λ = 0.6888 Å), or says that it is unknown when α_i is missing (0°). With the
  film's critical angle given (section 2.6) it reads *q_z corrected for refraction in the film (αc = …)*;
- *uncertainties* names the statistical error model and the separate sensitivity range for f.
- *peak search* records the candidate cap, *texture rule* gives the isotropic comparison, and *ring orientation* states the exit cut and polarisation.
- *phase assignment* when phases were given, and *pole figure* when rings were analysed (sections 7.10, 7.11).

Free-text notes accept a decimal point or comma between digits, without thousands separators.
For example, `Einfallswinkel 0,463°` gives 0.463° and `12,75 keV` gives 12.75 keV. Angles are in degrees,
energy in keV and detector pixel size in µm. Distinct in-range values for the same quantity leave
that quantity unresolved in the notes.

**Acquisition angle check.** `header_incidence_deg` preserves the recorded sample angle in degrees,
including a value from a side file when applicable. `header_incidence_source` identifies that source.
`header_incidence_status` compares the recorded value with `geometry.incidence_deg` as used.
For two finite values strictly between 0° and 90°, the result is `within_tolerance` when their
absolute difference is at most the larger of 10⁻⁹° and 10⁻⁹ times the larger angle. Otherwise
it is `conflict`. Missing or invalid input yields `unverified`. The tolerance covers numeric rounding only;
the comparison with the frame measurement below is separate.

*Incidence angle* records the nominal value from the run options, notes, Analyze command bar, a unit-labelled sample incidence in the selected frame header (or the `Sample Alpha Stage` of its side file, section 4.1), or instrument profile, in that order. A frame sum uses a header value only when its members agree. The frame measurement in §2.3 supplies a missing nominal angle (listed under *Needs attention* as *frame estimate of αi* when fewer than two features corroborate it) and replaces a nominal angle that differs by more than three measured standard errors when at least two features corroborate it. With fewer, the nominal angle is kept, and *Needs attention* names the feature, its value and how to adopt it (exit code 2). **Keep entered αi** or `--keep-incidence` retains the nominal angle and still reports the comparison. An angle entered with Review αi ▸ Use frame αi comes before the notes, is kept as a choice of the user and is recorded as the frame estimate, with the nominal angle and the source it replaced; *Decisions*, the summary and the Methods paragraph (14.12) say so. When both sources are missing, the run uses 0° and asks for αi. The JSON record keeps geometry and peak-fit values to 15 significant digits. The tool-response snapshots use the precision specified in section 14.10.

**Points to check of a GIWAXS run.** Defaults that can make a number wrong without a sign in it become points to
check (exit code 2). They qualify results the run computed, so the run is *completed with checks*:

- *refraction*: no critical angle is given and 0 < α_i < 2α_c,max, with α_c,max = 0.25° × λ/Å the largest critical
  angle common at the wavelength (organic films about 0.10° × λ/Å, lead-halide perovskites about 0.25° × λ/Å; α_c ∝ λ).
  The line gives the overestimate of the kinematic q_z (2.7) over (2.18) for α_c = α_c,max,

  ```text
  Δq_z = k [ (sin α_i − Re√(sin²α_i − sin²α_c)) + (sin α_f − Re√(sin²α_f − sin²α_c)) ]       (7.32a)
  sin α_f = max(sin α_c, q₀ / k − sin α_i)                                                       (7.32b)
  ```

  at the lowest reliable peak q₀ taken along the surface normal, and Δq_z / q₀. Below α_c the incident term is
  k sin α_i; above it the term falls as sin²α_c / (2 sin α_i), so the size shrinks as α_i rises. In-plane peaks
  (q_z ≈ 0) barely move. Without a peak, (7.32b) is sin α_c, the largest exit term. The answer is the critical angle
  (section 2.6); the hint gives 0.10–0.25° × λ/Å.
- *film absorption*: no film absorption is entered and |f_thin − f_thick| > max(2σ_f, 0.05), with f_thin the measured f
  and f_thick that of the thick-film limit (5.8a–b, over the same |χ| bins). A ring with f_thin or f_thick outside
  −0.5 − 0.05 to 1 + 0.05 is not compared: its χ range does not determine f, which is a point of its own.
- *saturation*: at least one saturated pixel that is not isolated lies within q₀ ± w of a peak: two saturated pixels
  side by side (4-neighbours), or one with a pixel above half the level among its 8 neighbours. The level is the upper
  limit of the valid raw range when one is set, else the counter's full scale 2ⁿ − 1 (12 ≤ n ≤ 32) when it equals the
  frame's highest value (single frames only). Saturation lowers the height and area and flattens I(χ), so f moves
  towards the isotropic value. A frame with neither level (an integer frame whose highest value is no full scale, a
  floating-point or processed frame, a sum) is not checked, and a decision of the run says so.
- *peak edge*: the share of valid pixels among those above the horizon differs by more than 20 % between the six equal
  q slices of q₀ ± w: a gap, the beamstop or a mask edge runs along the peak and shapes its position, width and area
  in I(q). A smaller difference (more than 2 %) counts when it changes I(q): in each slice, the mean of the valid
  pixels over the mean of the valid pixels in the 1° |χ| bins valid in every slice (the same part of the ring
  throughout), and this ratio spreads by more than 5 % and three standard errors over the slices (the error from the
  pixel scatter, the two means taken as independent). On a textured ring the masked part can be the bright one: a
  gap tangent to the rings along the surface normal masks a few % of a ring whose crystallites lie there, over part
  of q₀ ± w, and makes a step in I(q). The same gap on an isotropic ring changes no mean and is not a peak edge.

Two further conditions are noted with the peak and change no exit code: the share of 1° |χ| bins (0–90°, folded) with
a valid pixel above the horizon within q₀ ± w/2 is below 25 % (area, width and orientation rest on a small part of the
ring); and the peak nearest the known q of a profile whose distance was set from a known peak (section 3.9), within
max(w/2, 10⁻³ q), is the calibration reference: its q and d are not measurements.

Implementation: `src/gimap/features/assistant/application/pipeline_rows.py`,
`src/gimap/features/assistant/application/giwaxs_checks.py`, `src/gimap/features/analyze/domain/peak_pixels.py`

### 7.10 Reflection overlay and phase assignment

Analyze ▸ **Phases** (the image toolbar) takes known phases and shows where their reflections fall; the automatic
analysis assigns its rings to them. A phase is a unit cell `(a, b, c, α, β, γ)` with its symmetry and, optionally,
its atom sites. It is read from a CIF (`_cell_length_*`, `_cell_angle_*`, the operations of
`_space_group_symop_operation_xyz` or `_symmetry_equiv_pos_as_xyz`, `_atom_site_label`, `_type_symbol`,
`_fract_x/y/z`, `_occupancy`, `_U_iso_or_equiv` or `_B_iso_or_equiv`; parenthesized standard uncertainties on the cell parameters are retained for strain)
or typed in with a lattice centring (P, A, B, C, I, F, R in the hexagonal setting).

**A CIF without operations.** The operations are then generated from the space group the file names: its Hall
symbol (`_space_group_name_Hall`), else its Hermann–Mauguin symbol (`_space_group_name_H-M_alt`,
`_symmetry_space_group_name_H-M`), else its number (`_space_group_IT_number`, `_symmetry_Int_Tables_number`). A table
gives the Hall symbol of each of the 230 types in the settings of *International Tables* A (both origin choices where
there are two; hexagonal and rhombohedral axes of the R groups; the monoclinic groups with unique axis b, also as
`P 21/n`, `P 21/a`, `I 2/a`) and the other five axis settings of every orthorhombic P group (`P b n m` for P n m a);
the group is the closure of the Hall generators with the lattice translations (Hall, 1981). The symbol is read with
or without spaces, with `2_1` or `2(1)` for 2₁, the old cubic `Fm3m` and `Cmca` for Fm3̄m and Cmce. Where the symbol
leaves a choice open it is made and said: the origin choice that puts the atoms on fewer sites (atoms sit on special
positions at the right origin and spread over general ones at the wrong one; choice 2 when that is a tie), and the
hexagonal or rhombohedral axes from the cell. The cell must have the shape of the system and setting (a = b and 90°
for a tetragonal group, γ = 120° on hexagonal axes, α = γ = 90° for unique axis b; lengths within 0.2 %, angles
within 0.2°). Tests check the general positions, glide planes and screw axes of every entry and the extinctions of
16 groups (among them I4/mcm, Pnma, Fm3̄m and R3̄m); a MAPbI₃ CIF that names only I 4/m c m gives the reflections and
intensities of the CIF with all 32 operations.

When the operations cannot be found — a symbol that cannot be read or is not in the table, a cell of another shape,
no space group named — the phase gives **positions only**: every (h, k, l) ≠ 0 of the cell, |F|² = 1, no
extinctions. Its warnings stay with the phase (the Symmetry column, the record and the report), and a ring assigned
to it is `tentative` (7.42).

**Common phases.** **Add Common Phase** reads one of twelve entries of the Crystallography Open Database (COD, public
domain) shipped with GIMaP, unchanged below a header that names the entry, as a CIF; the record's `source` is
`library:<key>` and its `reference` the publication. Each is a bulk structure at room temperature (the temperature
where the entry gives it); a film can differ from it by strain, composition or temperature.

| Phase | Key | Space group | COD | Structure |
| --- | --- | --- | --- | --- |
| Si | `si` | F d 3̄ m (origin 1) | 9011998 | Hom, Kiszenick & Post, *J. Appl. Cryst.* 8 (1975) 457, 298 K |
| Au | `au` | F m 3̄ m | 9008463 | Wyckoff, *Crystal Structures* 1 (1963) |
| Ag | `ag` | F m 3̄ m | 9008459 | Wyckoff, *Crystal Structures* 1 (1963) |
| In₂O₃ (for ITO) | `in2o3` | I a 3̄ | 2310009 | Marezio, *Acta Cryst.* 20 (1966) 723 |
| SnO₂ (for FTO) | `sno2` | P 4₂/m n m | 2101853 | Bolzan *et al.*, *Acta Cryst. B* 53 (1997) 373 (operations from the symbol) |
| TiO₂ anatase | `tio2_anatase` | I 4₁/a m d (origin 1) | 9008213 | Horn *et al.*, *Z. Kristallogr.* 136 (1972) 273, 298 K |
| ZnO wurtzite | `zno` | P 6₃ m c | 2300450 | Schreyer *et al.*, *J. Appl. Cryst.* 47 (2014) 659, 298 K |
| PbI₂ | `pbi2` | P 3̄ m 1 | 9009114 | Wyckoff, *Crystal Structures* 1 (1963) |
| MAPbI₃ tetragonal | `mapbi3` | I 4 c m | 4335638 | Stoumpos *et al.*, *Inorg. Chem.* 52 (2013) 9019, 293 K |
| α-FAPbI₃ cubic | `fapbi3_alpha` | P 4̄ 3 m | 7236563 | Huang *et al.*, *J. Mater. Chem. A* 5 (2017) 8537, 300 K |
| δ-FAPbI₃ hexagonal | `fapbi3_delta` | P 6₃ m c | 4335640 | Stoumpos *et al.*, *Inorg. Chem.* 52 (2013) 9019, 293 K |
| CsPbBr₃ orthorhombic | `cspbbr3` | P n m a | 4510745 | Stoumpos *et al.*, *Cryst. Growth Des.* 13 (2013) 2722, 293 K |

I 4 c m and P 4̄ 3 m, in which the two entries were refined, allow the same reflections as I 4/m c m and P m 3̄ m. The
three hybrid perovskites have no hydrogen sites; their organic cations enter |F|² as C and N.

**Reciprocal lattice.** With the columns of A the vectors **a**, **b**, **c** in the Cartesian frame of the cell
(**a** along x, **b** in the x–y plane):

```text
B = 2π (A⁻¹)ᵀ,    q_hkl = B · (h, k, l)ᵀ,    d = 2π / |q_hkl|                                         (7.33)
```

Every (h, k, l) ≠ 0 with `|q| ≤ q_max` (3 Å⁻¹ by default) is tested. A reflection **h** is **systematically
absent** when an operation `x′ = R x + t` of the space group leaves it unchanged while its phase shift is not an
integer:

```text
h R = h   and   h · t ∉ ℤ                                                                          (7.34)
```

The contributions of an atom and its image then cancel for every position, so the rule needs no atoms.

**Intensity.** With atom sites (expanded by the operations; images closer than 10⁻³ in each fractional coordinate
count once), the squared structure factor is

```text
F(h) = Σ_j o_j f0_j(s) exp(−B_j s²) exp(2πi h · x_j),    s = sin θ / λ = |q| / 4π                     (7.35)
f0(s) = Σ_{i=1..4} a_i exp(−b_i s²) + c                                                              (7.36)
```

o is the occupancy, B = 8π² U the isotropic displacement (0 when the CIF gives none) and (7.36) the Cromer–Mann form
of the neutral-atom scattering factor with the coefficients of *International Tables* Vol. C, Table 6.1.1.4
(Cromer & Mann, 1968; Prince, 2004), kept in `scattering.py` for 66 elements; each row gives f0(0) = Z to within
0.06 electrons (tested). An element not in the table takes the f0 of the listed element nearest in Z, scaled by
Z/Z_listed (the record names it). Ions are taken as neutral atoms; anomalous terms f′, f″ are left out. Reflections
with |F|² below 10⁻⁶ of the strongest are not listed. Without atoms every allowed reflection has |F|² = 1.

**Powder rings.** Reflections at the same |q| (within 10⁻⁶ Å⁻¹) form a ring with the multiplicity m and the
intensity `I = Σ |F|²` (m |F|² for equivalent ones); the label names one reflection per family (related by a
rotation of the space group or by Friedel's law; for a typed cell, the same indices up to order and sign). Rings are
drawn as dashed lines on I(q) for every phase shown, and as arcs on the q map and the detector for a powder phase.

**Fibre spots.** For crystallites at random about the surface normal with the plane (h_p k_p l_p) parallel to the
substrate, or the axis [u v w] along the normal,

```text
n = B h_p / |B h_p|   or   n = A u / |A u|,     q_z = q · n,     q_∥ = √( |q|² − q_z² )                  (7.37)
```

Reflections at the same (q_∥, q_z) are one spot with their multiplicity and Σ|F|². Only q_z ≥ 0 is listed: the
crystallites turned upside down put the spot of −h there. Each spot is drawn at +q_∥ and −q_∥, its size grows as
√(I / I_max) of the phase, and its χ = atan2(q_∥, q_z) is the polar angle of the plane normal (the χ of a pole
figure, 7.11).

**Refraction and the two channels.** Optionally (*Shift the fibre spots for refraction in the film*) a spot is
placed where refraction in a film of critical angle α_c puts it. The incident wave inside the film has

```text
k_z,i = k Re√( sin²α_i − sin²α_c )                                                                  (7.38)
```

and a reflection at the true (q_∥, q_z) leaves the film upwards in two channels of the distorted-wave Born
approximation (Jiang, 2015; Toney & Brennan, 1989; Savikhin et al., 2020):

```text
transmitted (T):  k_z,f = q_z − k_z,i          reflected (R):  k_z,f = q_z + k_z,i                     (7.39)
sin α_f = √( (k_z,f / k)² + sin²α_c ),     k_z,f ≥ 0                                                  (7.40)
```

The reflected channel is the wave reflected by the substrate first; the two terms with a reflected exit wave leave
along the same two directions. The spot is drawn at the q_z of its exit angle on the map shown: `k (sin α_f +
sin α_i)` on the kinematic map (2.7), or (2.18) when Analyze's refraction correction is on, so with the same α_c the
T spot falls on its true q_z. A T spot with q_z < k_z,i is scattered into the substrate and not drawn. α_c of the
shift is the one typed in the window, or else Analyze's. Without the shift every spot is drawn at its true q_z, and
q_∥ does not change at the surface. Hand check (tested): λ = 1 Å, α_i = 0.2°, α_c = 0.15°; a spot at the true
q_z = 0.122923 Å⁻¹ appears at 0.131583 Å⁻¹ on the kinematic map (α_f = 1.0°, the example of 2.6), and 2 k_z,i higher
in the reflected channel on a corrected map.

**Detector position and missing wedge.** The exit angle follows from the map q_z (`q_inverse.exit_sine_of_qz`), the
in-plane angle from q_∥:

```text
cos 2θ_f = ( cos²α_f + cos²α_i − (q_∥ / k)² ) / ( 2 cos α_f cos α_i ),   q_y = sign(q_∥) k cos α_f sin 2θ_f     (7.41)
```

and the ray is met with the detector plane, tilted or not (the inverse of (2.3), `q_inverse.positions_of_q`). A
spot with |cos 2θ_f| > 1, i.e. `q_∥ < k |cos α_f − cos α_i|`, lies in the missing wedge: it is drawn hollow on the q
map and not on the detector. Tested: the detector position of a spot gives back its q_∥ and q_z to 10⁻⁹ Å⁻¹.

**Assignment of the rings.** A peak of I(q) at q_0 ± σ(q_0) with width FWHM (7.4) is assigned to the nearest powder
ring position |q_hkl| of the phases shown when

```text
|q_0 − q_hkl| ≤ δ,    δ = max( 3 σ(q_0), FWHM / 2 )                                                 (7.42)
```

σ(q_0) of a strong ring is often 10⁻⁴ Å⁻¹, below the accuracy of the cell constants and the geometry, while a
reflection within the half width still lies under the peak; the window therefore takes the larger of the two. For each candidate the differences are `Δq = q_0 − q_hkl` and
`Δd/d = (d_0 − d_hkl)/d_hkl = q_hkl/q_0 − 1`. The latter is the exact fractional difference relative to the reference
spacing. For a CIF phase whose cell was edited (a trial cell), q_hkl comes from the edited cell, and each match also
gives Δd/d against the CIF's own cell, from the same hkl; the phase's name carries the edited values
(*PbTe, cell edited: a = 6.9 Å*). Two or more reflection families in the window make the assignment ambiguous, even if all belong to one phase.
The name of the peak then joins the hkl of that phase within δ in order of q_hkl (*002/110*), in the report, on the
plot and in the table of Fit Peaks in a Window: which of two reflections closer than δ is nearest changes with the
noise in q_0 and with a refraction correction, the peak does not.

The *Phase assignment* report identifies the q used for I(q). With no film refraction correction it is the kinematic
|q|. With a film α_c applied to the reduction it is the transmitted-channel |q| using the internal q_z of (2.6).
Near the horizon q_z can shift by about k sin α_i; the report gives this value for the frame. Above α_c one reflection
can give two rings, one per channel; the assignment compares radial peak centres with powder positions and does not
tell the channels apart. The reflected channel carries the share of the beam in the film that the substrate reflects,

```text
|r|² = | (k_z,i − k_z,s) / (k_z,i + k_z,s) |²,     k_z,s = k √( sin²α_i − 2δ_s + 2iβ_s )                    (7.40a)
```

with k_z,i of (7.38) (k sin α_i without a film α_c) and δ_s, β_s of silicon and of glass at the frame's wavelength
(§9.17; the larger |r|² is used). It is near 1 between the film's and the substrate's critical angles and falls as
((α_c,s² − α_c²) / 4α_i²)² above both ((α_c,s / 2α_i)⁴ without a film α_c): for silicon at λ = 1 Å (α_c,s = 0.144°) and a film α_c of 0.1°, 28 % at α_i = 0.15°, 1.4 % at 0.2° and
0.1 % at 0.3°. From 1 % the report names a second ring for each hkl, up to 2 k_z,i higher in q_z; below 1 % it says
that none is expected unless the substrate holds heavier elements (ITO, metals), which reflect more; outside the
tabulated 4.9–30 keV it names the two channels without a weight.

Provide candidate phases in the Phases window or with `--phase CIF` of `tools/gimap_agent.py auto`. The report
lists the nearest and alternative reflections, marks ambiguous assignments and lists the measured q of unassigned
peaks. The JSON records the q axis, match tolerance, Δq, Δq/σ(q_0), Δd/d and alternatives. A match to a phase
known only by its reflection positions is also marked tentative.

**Fit Peaks in a Window** (7.14) applies (7.42) to each fitted peak whose area is at least 3 × its error, with
σ(c_k) and the FWHM as observed: √(w_k² + w_b²) when the peak is fitted convolved with the footprint (w_b the
Gaussian FWHM the footprint and the instrument add at c_k), so that removing them does not narrow δ. A peak wider
than 0.15 of its q, or whose width ended at its limit (half the window), is not assigned: its δ would hold
reflections far from it, and the note says so. The match uses |q| only; on a χ sector a
reflection of another direction at the same |q| can match. A cut along qy gets no assignment. A reflection other than
the assigned one with |c_k − q_hkl| ≤ FWHM/2 lies under the peak: a single peak may then hold both, and the size (7.8)
from its width is too small by an unknown amount; the peak's note and the saved table say so. After a fit the labels on
the plot go to the assigned reflections first.

**Ranking candidate phases (Rank Phases).** The peaks i of the frame's radial I(q) (the 20 most prominent; with
*Only the peaks the listed phases leave unexplained*, those that (7.42) assigns to no phase shown) are compared with
the N powder rings r of each candidate inside the q range [q_min, q_max] of I(q):

```text
E = Σ_i A_i [∃ r: |q_i − q_r| ≤ δ_i] / Σ_i A_i                                                   (7.42a)
S = Σ_r P_r [∃ j: |q_j − q_r| ≤ δ_j] / Σ_r P_r,     P_r = m_r |F_r|² / q_r²                          (7.42b)
M = E · S                                                                                         (7.42c)
c_i = 1 − exp(−2 δ_i ρ_i),     ρ_i = 3 N q_i² / (q_max³ − q_min³),     C = Σ_i c_i                  (7.42d)
p = Prob( Σ_i B_i ≥ n ),     B_i = 1 with probability c_i, else 0                                     (7.42e)
p_N = 1 − (1 − p)^N_ph                                                                              (7.42f)
```

with δ_i of (7.42), A_i the fitted peak area (7.4), P_r the ring's intensity in an azimuthally averaged powder I(q)
(the 1/q² Lorentz factor of a ring; no polarisation, absorption or Debye–Waller factor) and j over all peaks found,
so that a ring under a peak of a listed phase counts as seen. E is the share of the peak area the phase explains, S
the share of its powder intensity that lies at a measured peak; the candidates are ranked by M, then by E. A phase
known only by its cell (no space group) has P_r = 1: S is the share of its rings seen, and no ring is called strong.
A phase with many rings explains peaks at random: with its N rings spread as reciprocal lattice points are (density
∝ q²), c_i is the probability that peak i lies within δ_i of one of them, C the expected number explained and p
(7.42e, a Poisson-binomial tail) the probability of explaining at least the n peaks it explains. Among the N_ph
phases ranked together, one reaches p at random with probability p_N (7.42f, Šidák's correction for many
comparisons); a phase with p_N > 0.05 is marked as possibly a coincidence, and the table gives both p and p_N. Every phase after the first phase that is no coincidence is also
scored against the peaks that first phase leaves (with C and p over those peaks alone), as if it were added and the
ranking run again: a minor phase's few peaks lie among many, and most of what rings as dense as its own match by
chance are the first phase's peaks. The line gives p over those peaks and, for the N_ph − 1 phases scored so, p_N
(7.42f): a small p there can still be chance among them. A phase that could be chance among all the peaks but not
among those left is said so, with both p. The strong rings (P_r at least 10 % of the strongest in the range)
without a peak are listed, and the median Δd/d of the explained peaks is given. A cell with more than 2 × 10⁵
reciprocal lattice points up to the largest q, (4/3)π q³ V/(2π)³, is not ranked; at most 2000 CIFs of a folder are
read, and the count of the rest is reported. Even with p_N, a phase high in the ranking is a lead, not a result. Texture lowers S (rings whose poles lie
outside the measured χ are weak in I(q)), and strain or a geometry error moves rings out of δ_i: the ranking points
to the phases to check with the unit cell (7.12) and pole figures (7.11) and does not identify a phase. With peaks at
the positions of the public P08 frame and the MAPbI₃ and PbI₂ CIFs, MAPbI₃ ranks first; ranked against the peaks
MAPbI₃ leaves unexplained, PbI₂ ranks first (tested). A phase with rings on every peak ranks above one with a ring on
a single peak; one with 400 rings in the range is marked as a possible coincidence, three rings on three broad peaks
are not (tested). On the public frame's own peak search, MAPbI₃ explains 15 of 18 peaks with p < 10⁻⁷, and ZnO, with
3 of 18 at p = 0.10, is marked.

**A phase at one common scale.** A wrong sample–detector distance or wavelength scales every q by nearly one factor
(exactly for the wavelength; for the distance by −cos²θ cos 2θ ΔL/L, which drifts with 2θ), as a lattice larger or
smaller by that factor does. A phase given that explains at most one peak at its own cell in a run of the automatic
analysis is therefore tried at factors g = q_obs/q_hkl from 0.90 to 1.10, outside 1 ± 0.015 (where (7.42) decides):

```text
|q_i − g q_r| ≤ δ'_i = max(δ_i, 0.005 q_i)                                                         (7.42g)
K = ⌈ ln(1.10/0.90) / median(δ'_i/q_i) ⌉,     p_K = 1 − (1 − p(g))^K                                  (7.42h)
```

with p(g) of (7.42e) for the rings at g q_r and the windows δ'_i (the 0.005 q_i allows for the drift of a distance
error across the frame). The factor that explains the most peak area is refined to the geometric mean of q_i/q_r of
its matches and reported, with (d_obs − d_hkl)/d_hkl = 1/g − 1, when it explains at least three peaks, no strong ring
of the phase in the range lacks a peak, and p_K < 0.1: the phase is one the person gave, tested once, and the result
is a pointer to the geometry, not an identification. Only the scale is searched, not an offset (with three peaks a
scale and an offset leave one degree of freedom). On the public Xeuss frame (`.poni` as shipped) the bulk PbTe CIF
explains none of the peaks; at g = 0.935 (every d 7.0 % larger) its 111, 200 and 220 explain three, with p_K = 0.06,
and no library phase passes (tested).

Validation (tested). The first nine LaB₆ rings (Pm3̄m, a = 4.1569 Å) fall on their d-spacings to 10⁻⁴ Å and on
GIMaP's LaB₆ calibrant lines (3.1) to 10⁻⁶ Å⁻¹. In MAPbI₃ (I4/mcm, from a CIF with its 32 operations) 111, 101, 100,
001, 113 and 301 are absent by (7.34). On the public P08 frame the peaks at 0.8989, 0.9972, 1.4091, 1.9902 and
2.2255 Å⁻¹ are assigned to PbI₂ 001 and MAPbI₃ 110, 112, 004 and 114 (MAPbI₃ 002 also lies in the window of the
0.9972 Å⁻¹ peak); the peak at 0.452 Å⁻¹ has no reflection within ±0.026 Å⁻¹ and stays unassigned.

Not modelled: the Lorentz–polarisation and absorption factors of the ring and spot intensities (the sizes and the
I column are m|F|²), peak widths, the DWBA amplitudes of the channels (the reflected spots are drawn without a
weight), more than one film layer, and anomalous scattering.

Implementation: `src/gimap/features/analyze/domain/crystal/` (`cell.py`, `symmetry.py`, `cif.py`,
`scattering.py`, `reflections.py`, `fibre.py`, `assignment.py`, `phase_ranking.py`),
`src/gimap/features/analyze/application/indexing.py`, `src/gimap/features/analyze/application/phase_ranking.py`,
`src/gimap/features/assistant/application/pipeline_phases.py`

### 7.11 Pole figure of a ring and its orientation distribution

**Profile.** The pole fit uses the same signed I(χ) means, background, exit-angle threshold, polarisation, folding and shadow mask as the Hermans calculation (§7.7). The dialog can also take a user-supplied b.

~~~text
N_k = Ī_k sin χ_k,   σ(N_k) = σ_k sin χ_k                                    (7.43)
~~~

**Models.** χ is the polar angle of the plane normal from the surface normal; ρ(χ) is the pole density per
steradian, normalised over the hemisphere, and N(χ) the fraction of crystallites per radian of χ:

```text
∫₀^{π/2} ρ(χ) 2π sin χ dχ = 1,        N(χ) = 2π ρ(χ) sin χ                                         (7.44)
ρ(χ) = (1 − φ) g(χ) + φ / 2π                                                                        (7.45)
Gaussian:      g ∝ Σ_{c = χ₀, −χ₀, 180°−χ₀} exp( −(χ − c)² / 2s² ),   s = FWHM / 2√(2 ln 2)             (7.46)
Maier–Saupe:   g ∝ (1/2π) ∫₀²π exp(m u²) dψ                                        (7.47)
u = cos χ cos χ₀ + sin χ sin χ₀ cos ψ
```

The Gaussian in (7.46) is a cone with a Gaussian spread in polar angle and image terms at the folds. **Gaussian mosaic** uses the same azimuthal average as (7.47) with the antipodal Gaussian kernels exp[−arccos(±u)²/(2s²)] summed in the integrand. Its width describes the spread about the tilted director. For Maier–Saupe the intrinsic FWHM is 2 arcsin √(ln 2 / |m|) when |m| > ln 2. Fibre averaging integrates over all director azimuths ψ.

**Fit.** `N_k = A · ⟨N(χ)⟩_k · 1°`, the model averaged over each 1° bin (12 points), is fitted by weighted least
squares (`scipy.optimize.least_squares`, bounded: 0 ≤ φ ≤ 1, 0.3° ≤ FWHM ≤ 150°, −60 ≤ m ≤ 60000, 0° ≤ χ₀ ≤ 90°) to
the measured bins after the exit-angle selection. An optional additional upper χ limit defaults to 90°. The direction is fixed at 0°
(along the normal, the default of the window), at 90°, at a value typed in or at the χ of a reflection chosen in the
table (*Pole Figure of This Ring*), or fitted; a fitted direction that ends within 1° of 0° or 90° is fixed there,
where its error is not defined. Starting values come from the data (the scale from the sum, φ from the lowest pole
densities, χ₀ from the highest), and the fit also starts from FWHM = 4°, 15° and 45° and, for a free direction, χ₀ = 20°, 45° and 70°. The polar-angle Gaussian also starts at φ = 0.5 and Maier–Saupe at m = −20 for a girdle. The converged solution with the lowest χ² is kept. Errors are `√diag((JᵀJ)⁻¹) · max(1, √χ²_red)` as (7.12);
those of derived quantities by linear propagation through the numerical Jacobian. They are statistical; with a
background measured in sectors (§7.7) each bin's σ_k has the change one σ_s of every sector level makes there added in
quadrature. The level b, the window and the model are taken as exact.

**Systematic error in χ²_red.** The flat-field, polarisation, absorption and solid-angle corrections are taken as
uncertain by 2% in each corrected 1° bin, an error that counting statistics do not contain. The χ²_red reported and
judged adds it to σ,

```text
σ_tot,k² = σ_k² + (0.02 · N_tot,k)²,     N_tot,k = N_k + b sin χ_k   (≥ 0)                              (7.48a)
```

where N_tot is the bin's density before the background is subtracted. The fit weights, the errors and the model
comparison use σ alone. The record gives both values (`reduced_chi2`, `reduced_chi2_statistical`) and the factor
(`relative_systematic_floor`). Bright rings, where counting errors are smallest, gain most.

**Results.** The oriented fraction 1 − φ, the FWHM, χ₀, and the Hermans factor of the fitted distribution

```text
⟨cos²χ⟩ = ∫ ρ cos²χ sin χ dχ / ∫ ρ sin χ dχ,     f = (3⟨cos²χ⟩ − 1)/2 = (1 − φ) f_oriented             (7.48)
```

which includes the missing wedge as the model fills it, next to f from the measured bins alone, its same-bin isotropic reference f_iso (7.27),
and the 2D order `2⟨cos²χ⟩ − 1` of ρ along the ring without the sin χ weight (the orientation parameter
SciAnalysis reports). Statistical errors of the fit and of its derived moments use the fitted covariance. For the filled-wedge sensitivity, the measured bins are held fixed and the Jacobian of the hybrid moment propagates covariance of all fitted parameters through the extrapolation.

**Automatic analysis.** A Gaussian cone plus an isotropic component is fitted to each selected ring. The highest I(χ) maximum fixes χ₀ to 0° below 20° or to 90° above 70°. Other directions are fitted. **Phases ▸
Pole Figure** chooses its direction by the same limits on the first fit of a ring, from the strongest measured bins
(the pole density N(χ)/sin χ averaged over 5 bins), until a direction is picked by hand. The report gives the measured f, the model f and the oriented fraction together. **1 − φ depends on the background b.** A fit is *not determined* when it does not converge, reaches a bound of a free parameter, gives χ²_red > 5 (7.48a) or FWHM > 100°, or has parameters that cannot be identified (an infinite standard error, or
an error of the isotropic fraction above 1, its whole range: a fit of a few counts that takes a spike of noise for
the oriented part). *Decisions* gives the reason; the values of such a fit are diagnostic only and are not reported as the ring's width or oriented fraction, and its extrapolation is left out of the systematic range of §7.7. The ring's f, from the measured bins (7.25–7.26), does not depend on it.

**Export.** *Export…* writes the profile as CSV (`chi_deg N sigma measured model`; the source, geometry and fit in
`#` lines) and `<stem>_indexing.json` beside it: the record of the frame (14.2), the phases with their source files
and SHA-256, the reflection table, the settings and the pole-figure fit at full precision.

Assumptions: a fibre texture (isotropic about the surface normal), one oriented population plus an isotropic
fraction (two along the normal and in the plane below), the background of §7.7 (constant in χ unless measured in sectors) and the sin χ measure on the hemisphere. The low-angle wedge is extrapolated from the chosen model.

Implementation: `src/gimap/features/analyze/domain/crystal/pole_figure.py`, `pole_models.py`,
`src/gimap/features/analyze/application/pole_figure.py`

#### Two directions in one ring

A film can hold crystallites with a set of planes parallel to the substrate and others with the same planes
perpendicular to it: edge-on and face-on crystallites of a conjugated polymer, or layered perovskites. One direction
with an isotropic fraction (7.45) cannot describe such a ring, and the Hermans factor of the mixture,
f = φ_n f_n + φ_p f_p, can be near 0 though no crystallite is random: a third along the normal and two thirds in the
plane, both well aligned, give f ≈ 0. Every ring fitted by (7.45) is therefore also fitted with

```text
ρ(χ) = φ_n g(χ; 0°, w_n) + φ_p g(χ; 90°, w_p) + (1 − φ_n − φ_p) / 2π,     φ_n = o (1 − s),  φ_p = o s      (7.48b)
```

g the Gaussian of (7.46) with FWHM w, o the oriented fraction and s its share in the plane (0 ≤ o, s ≤ 1;
3° ≤ w ≤ 90°: a streak narrower than three 1° bins, such as the specular rod beside the missing wedge, is not
resolved and is no population of crystallites), by the fit above (16 starts: o = 0.5 and 0.9, s = 0.3 and 0.7,
w = 8° and 25° for each part). An attenuated run of bins at the horizon edge (the pole density below 0.75 of the 10°
before it, the rule of the systematic range in §7.7) is left out of this fit and of the one-direction fits it is
compared with: a part in the plane rises toward the horizon, where absorption and the exit-angle cut lower the last
bins. The ring has **two directions** when this fit converges with χ²_red ≤ 5 (7.48a) and no width at a bound, each
oriented part holds at least 10 % of the crystallites or of the intensity in the measured bins and φ_n and φ_p are each
at least three standard errors, and BIC = χ² + k ln N (k = 5, χ² with the systematic floor
of (7.48a), so that a difference within the 2 % the corrections leave open does not decide) is at least 10 lower than
that of the one-direction fit of the ring and of one with its direction free (strong evidence on the scale of Kass and
Raftery, 1995). The floor is on either scale because the pole density is weighted by sin χ: a lobe at χ ≈ 0 holds
few crystallites for the intensity the detector records (two lobes of FWHM 19° and equal height on the detector give
9 % along the normal),
and a part in the plane holds many crystallites for little intensity (15 % in the plane can be 6 % of the intensity).
A diffuse streak along q_z near χ ≈ 0 changes the background beside the ring too and leaves with b(χ) (§7.7,
*Background around the ring*); where the result does not say that the background changes around the ring, check the q
map for such a streak before reading a small share along the normal. The reports then give φ_n, φ_p and the random part 1 − o with their 1σ instead of "a random
orientation is not excluded", say that one direction does not describe the ring (in place of "pole fit not
determined") or describes it less well (in place of its estimates, when it passes its own criteria), and give the two
widths, χ²_red and the BIC gain; f stays as measured (§7.7). The model with two directions then also fills the
unmeasured χ in place of the one-direction fit: the low-angle wedge in the systematic range of f (§7.7; refitted from
its own values on each selection of bins) and rDoC filled (§7.13). On the same selections, with the exit-angle cut
halved and doubled and the background ± 1σ (§7.7), the shares themselves are refitted: each share's systematic range
runs from the least value minus its 1σ to the greatest plus its 1σ, within 0–1. A share that the selections move by
more than its nominal 1σ (and by at least 0.01) is given as that range, as f is: its systematic error is then the
larger; a share with a wide 1σ alone keeps its value ± 1σ. Near the horizon the in-plane part meets the transmitted exit wave and the
Yoneda band, which the exit-angle cut keeps out only in part (§7.7); a selection that does not keep the model
within its limits is counted in `share_refits_failed` and does not enter the range, and the result says how many
selections did not fit. Two directions
can also be two reflections of one texture in one ring whose planes are perpendicular, such as (002) and (110) of a
[001] fibre; *Crystal orientation from assigned rings* (below) tells them apart when the phase is known.

On synthetic rings (FWHM 12° and 15°, no pixels at |χ| < 6°) the shares come back within three standard errors for
mixtures from 70/15 to 15/70 % with up to 15 % random, and from 5/85 % (14 % of the intensity along the normal) and
7/93 % (FWHM 19°, 22 % of the intensity); neither one direction, an isotropic ring nor a trace (2 % of the
crystallites along the normal, 6 % of the intensity; 3 % in the plane, 1 %) is read as two; on the public P08 frame no
ring is. The record gives the reading in `systematics.two_directions` (whether found,
the three shares, f of the model and the two widths with their errors, the shares' ranges, the BIC gain, and why not
when not found), the refits in `systematics.share_ranges`, `share_shifts` (how far the values move), `share_errors` (the nominal 1σ),
`share_refits` and `share_refits_failed`, and the full fit
in `two_directions`.

Implementation: `src/gimap/features/analyze/domain/crystal/pole_two_directions.py`

#### Crystal orientation from assigned rings

All usable rings assigned to a phase constrain its fibre texture. A ring keeps its radial peak window and the local background from §7.7. The fit excludes windows shared by visible phases and assignments with unknown symmetry. In a unit cell without atom sites, each allowed reflection has unit intensity.

An oriented population a has a reciprocal-lattice plane normal **n**ₐ preferentially along the substrate normal, so planes (hkl) lie preferentially parallel to the substrate. Its mosaic FWHM is wₐ and sₐ = wₐ / √(8 ln 2) in radians. For reflection direction **ĝ**, cos ψ₍g,a₎ = |**ĝ**·**n**ₐ|. Averaging over rotation of the crystal about **n**ₐ gives the pole density Gₐ. With absolute population fractions pₐ and isotropic fraction φ,

```text
Kₐ(γ) = Cₐ {exp[−γ²/(2sₐ²)] + exp[−(π−γ)²/(2sₐ²)]},   ∫₀^{π/2} Kₐ(γ) sin γ dγ = 1
Gₐ(χ,ψ) = (1/2π) ∫₀^{2π} Kₐ(arccos[cos χ cos ψ + sin χ sin ψ cos α]) dα
Nᵣₖ = Aᵣ ⟨F_film⟩ᵣₖ ∫bin k sin χ [φ + Σₐ pₐ Σg Wᵣg Gₐ(χ,ψ₍g,a₎)] dχ
φ + Σₐ pₐ = 1,    Σg Wᵣg = 1
```

Each ring has its own scale Aᵣ. Every equivalent reflection in its window contributes |F|² (§7.10). An alternative fit estimates nonnegative family weights per ring while preserving calculated ratios within each family. The family curves include their shares of the isotropic signal and sum to the plotted prediction. Even Legendre moments evaluate the spherical average over the 1° bin.

**Film transmission.** Let nⱼ be the occupied number of atoms of element j in the unit cell of volume V. The CIF formula sum multiplied by the number of formula units Z supplies these populations when available. Otherwise the fit expands the occupied sites by symmetry. The phase record lists both occupied sites and formula × Z. A mismatch is flagged when elemental counts differ by more than the larger of 0.001 of the count and 0.0001 atom per cell; for an element on partly occupied sites the absolute tolerance is 0.005 per position of those sites (occupancies printed with two decimals, 0.17 for 1/6). Hydrogen absent from the sites, as in most X-ray structures, is left out of the comparison and noted. With a formula but no Z, only the relative elemental populations can be compared. At the frame wavelength λ, the neutral electron density, film index and reciprocal exit-wave field are

```text
ρₑ = Σⱼ nⱼ Zⱼ / V,    n = 1 − δ + iβ
(δ, β) = [rₑ λ² / (2πV)] Σⱼ nⱼ (f₁ⱼ, f₂ⱼ)
β = μλ/(4π)                                                (μ is the linear absorption coefficient)
u = sin αf = q cos χ / (2π/λ) − sin αi                    (external q)
|T_f|² = |2u / [u + √(u² − 2δ + 2iβ)]|²,    u > 0
```

Zⱼ is the atomic number. The forward factors for H, C, N, O, Na, Si, Ca, I, Au and Pb are interpolated over 4.895–30 keV. When factors are unavailable, δ is estimated from rₑλ²ρₑ/(2π), β is unknown and the fit retains the §7.7 exit cut. With film optics, each signed bin averages the full depth-integrated factor F_film (§5.4) over its measured pixels at their external exit angles, then combines ±χ with the intensity profile's weights. The fit takes the external exit angle from each measured detector ray, including when the q map uses refraction. For display bins without pixels it uses the ray at the centre of the ring window when that ray exists. Within the radial window of the active q map, each measured pixel is binned by its internal pole angle χ = atan2(|q∥|, qzᶠ), where qzᶠ = k Re[√(sin²αi − 2δ + 2iβ) + √(sin²αf − 2δ + 2iβ)]. Both square roots use the branch with nonnegative imaginary part. The in-plane momentum transfer is conserved. The single interface describes the enhancement near the critical angle; it does not describe a beam stop, an asymmetric sample shadow, a diffuse background that varies with χ, or a peak leaving the extraction window. [Henke scattering factors](https://henke.lbl.gov/optical_constants/asf.html) · [Gasser et al., 2025, §2.6](https://doi.org/10.1107/S1600576724010628)

The default orientation model uses the thick-film limit when the thickness is unknown. For a frame corrected with the geometrical absorption factor, the model uses the supplied thickness and divides F_film by the factor already applied to each pixel. A frame corrected with the refracted-wave model needs no further film multiplier. The P08 benchmark also fits one thickness shared by all rings of each phase, including that parameter in BIC and the degrees of freedom. It reports the optical depth τ = μd for a finite thickness. At the thick limit only the angular dependence can be inferred.

The search compares isotropic material with one or two oriented populations. Each has its own width (2°–120°) and axis, including two widths about the same axis. Primitive (hkl) with |h|, |k|, |l| ≤ 2 are grouped by symmetry and inversion. For N measured bins, BIC = χ² + k ln N. With m oriented populations, k includes 2m shared continuous parameters and one scale per ring, or one amplitude per family per ring when its weights are free. A pair must improve on each constituent's single-component BIC. Two distinct axes require noncollinear reflection poles. Against each constituent alone and its supported two-width fit, the two-axis prediction must change at least one measured ring by √(Σₖ(ΔNₖ/σₖ)²) > 1 after refitting scales and weights.

An orientation is **determined** when the joint and every ring’s reduced χ² with the systematic error of (7.48a) are ≤ 5, the next candidate is at least 6 BIC units worse, the parameters are identifiable, widths lie away from their bounds and φ is below the isotropic limit. The per-ring degrees of freedom subtract that ring’s share of the weighted Jacobian leverage. The full covariance, scaled by max(1, χ²_red) with σ alone, gives conditional 1σ errors for each width and each absolute fraction including their correlations. These local errors exclude uncertainty in the background, optical constants, phase assignment and model choice. A parameter on a bound can have an asymmetric interval.

Each population is tested against an isotropic replacement on the measured bins, with the other populations and the ring amplitudes refitted. A BIC increase below 6 is weak evidence for that population. If either of two components can be removed, the better single-component fit is kept (the closer width for a tie). A second test uses the joint covariance. If pₐ < 3σ(pₐ) and corr(pₐ, φ) < −1/√2, more than half the local variance of pₐ is exchange with random material; the component is **near-random** when its replacement also raises χ² by at most one per measured bin on average. In a two-component fit the broader fraction is also pooled when |corr(p_broad, φ)| > 0.99 and p_broad < 3σ(p_broad), even when it improves the profile shape. For a single fibre component φ = 1 − p forces correlation −1, so this test does not apply. Near-random components and components with weak BIC support are pooled with φ, and their axes are omitted. The pooled error follows from the covariance of 1 − Σ pₐ over the retained components. An axis whose share is below three standard errors leaves the orientation undetermined. For two widths about one
axis the share is their sum 1 − φ with σ(φ): their widths and shares trade with each other, which inflates the error
of each share but not that of the sum. Such a pair describes one non-Gaussian mosaic distribution; a share of one
width below 3σ leaves only the split between the widths *not determined*. The oriented share also depends on the ring
window through the background b under the ring (§7.7): on the public P08 frame the PbI₂ (001) ring gives
1 − φ = 0.24–0.42 for windows 0.012–0.038 Å⁻¹ wide, each with σ = 0.03–0.06, so frames are compared with the same
window, which the result states with its source (automatic, (7.21), or the I(χ) band). The saved record gives the replacement ΔBIC, the fraction correlation and the original fitted width.

The reported crystal Hermans factor is Σₐ pₐ ∫ Kₐ(γ) P₂(cos γ) sin γ dγ over the hemisphere, with P₂(x) = (3x²−1)/2. The sum includes the resolved populations, and each population’s own axis defines γ, so with populations about different planes f is named as of each population's own plane. Each ring also reports its model-free f over the measured bins (§7.7). When the fit fails the quality criteria, its axes, widths and fractions are diagnostic estimates.

With **Fit up to χ** below 90° the fit is repeated with the cutoff 5° lower and 5° higher (at most 90°) on the same
peaks and windows. A determined orientation holds when both repeats are determined with the same planes; otherwise
it is reported as not determined, with the cutoff at which it fails, and its planes and widths are conditional. The
bins near the plane carry the largest refraction and absorption corrections, so an orientation that appears or
changes within 5° of the cutoff rests on where the cut is made rather than on the frame.

For the public P08 frame (λ = 0.688801 Å), the MAPbI₃ formula with four units per cell gives ρₑ = 1.0423 e Å⁻³, δ = 2.183 × 10⁻⁶, β = 1.269 × 10⁻⁷ and αc = 0.1197°. The benchmark CIF has refined positions for Pb and I only, and with automatic frame angles the roll stays at 0°. The fit to the film pole angles has joint reduced χ² = 2.26 (2.94 with counting errors alone); the 1.990 Å⁻¹ ring has 6.36. The preferred candidate has two (001) populations, 4.9 ± 0.5% with FWHM 27.0 ± 1.8° and 2.03 ± 0.24% with FWHM 8.82 ± 0.50°; 93.1 ± 0.6% of the phase is isotropic. The orientation is undetermined. [Public-frame benchmark](../tools/benchmarks/README.md#p08-crystal-orientation-with-internal-film-angles)

### 7.12 Unit-cell refinement from indexed peaks

For each visible phase, the observations are fitted radial centres qⱼ in Å⁻¹ with finite positive standard errors σⱼ from §7.4. Each measured peak contributes once. The assignment window is ±max(3σⱼ, FWHM/2). Tentative assignments and windows with distinct families of one or more phases are left out: texture can change the intensity ratio, so the centre of an unresolved multiplet has no measured weight for its families. After the first fit, all candidate positions are recalculated with the refined metrics and q offsets and the measured peaks are assigned again, until the assignments are stable. Reflections equivalent under the free metric count as one family.

Let A contain the direct lattice vectors as columns, M = (AᵀA)⁻¹ and hⱼ be the column of CIF indices. The independent entries of the reciprocal metric are fitted by minimizing

```text
q̂ⱼ = 2π √(hⱼᵀ M hⱼ) + Δq₀
χ² = Σⱼ [(qⱼ − q̂ⱼ)/σⱼ]²
```

The cubic cell has one independent length, tetragonal and hexagonal/trigonal cells have a and c, and orthorhombic cells have a, b and c. A monoclinic cell also has the unique-axis angle (normally β), and a triclinic cell has all three angles. For rhombohedral CIF indices, the reported conventional hexagonal lengths are |bᵣ−aᵣ| and |aᵣ+bᵣ+cᵣ| and the reported volume is 3Vᵣ. The CIF symmetry defines the constraints; for a typed cell with centring alone the reference metric sets them.

An additive q zero shift Δq₀ represents an empirical offset over the measured range. For p independent metric parameters, it is fitted only with at least p+2 usable peaks and an independent shift column in the weighted Jacobian. Otherwise it is fixed at zero. The report gives the fitted offset and its standard error. The sensitivity to each
centre refits the metric and the offset with that centre left out; a subset too small to refit an offset the full fit
has is undetermined, since a cell fitted without it absorbs the offset (tested). A wavelength error rescales q. A detector-distance error approximates a common scale only at small scattering angles. The metric design must have full rank. For example, tetragonal 202 and 404 constrain only 4/a² + 4/c², even with both centres measured precisely.

**Refraction.** With a supplied film critical angle, use transmitted-channel q for both the incoming and outgoing beam as in §7.10. For a propagating exit ray, q∥ is conserved and qz = k[√(sin²αf − sin²αc) + Re√(sin²αi − sin²αc)]. When the overlay selects a different αc, the frame is binned again on this map and peak positions and errors are fitted again. A full ring has no single exit angle. A curve already reduced with that αc supplies its fitted centres directly. For a supplied 2D spot, the measured direction gives its exit angle, and its radial error is propagated at fixed direction as σT = |∂qT/∂qmap| σmap. The model assumes the transmitted branch for these positions. [Jiang, J. Appl. Cryst. 48, 917–926 (2015)](https://journals.iucr.org/j/issues/2015/03/00/rg5085/).

**Errors.** For the weighted Jacobian J and ν = N − number of fitted parameters, C = (JᵀJ)⁻¹ max(1, χ²/ν). At ν = 0 the supplied absolute peak errors determine C and χ²red is undefined. The full covariance propagates to the direct cell and V = |det A|. For a length u, εᵤ = u/u₀ − 1 and σ²(εᵤ) = (σᵤ/u₀)² + (u σ₀/u₀²)² for independent measured and reference cells. The volume change follows the same formula, with reference-cell errors propagated through V. Dimensions tied by symmetry share their CIF uncertainty. Other reference parameters are treated as independent. A missing CIF uncertainty contributes no known variance. Leave-one-centre-out fits give the range of parameters over the subsets that determine the cell and the number of subsets that do not (for example, of insufficient rank). The errors of the wavelength and of the sample–detector distance are not included: a relative wavelength error ε scales every length by ε, a distance error ε by cos²θ cos 2θ ε, which falls with 2θ (for ε > 0 both make every d too large, as q is then too small). Separate fits remeasure radial positions with refraction off and on at the supplied film critical angle or the angle from CIF optics. Residuals are observed minus fitted q in Å⁻¹.

**A change like a calibration error.** When every refined length a, b, c (one for a cubic cell) differs from the reference by more than 2 % in the same direction, the Unit Cell tab says that an error of the sample–detector distance or the wavelength gives this pattern and asks for the geometry to be checked against a known reflection first. A wavelength error scales every q alike; a distance error moves every q the same way, by a fraction that falls with the scattering angle; strain or a change of composition of several percent in every direction is rarer.

**Directional strain.** For one resolved fibre pole, each reference reciprocal vector is split into P perpendicular to the director and Z along it. The directional model fits q̂ = √[(P/(1+ε∥))² + (Z/(1+εz))²] + Δq₀ against independent measured radii with the same weighting and rank rules. A measured spot direction selects its symmetry-equivalent pole. For sector I(q) the angular limits must select a single distinct reference pole angle. The panel uses the non-overlapping in-plane and out-of-plane sectors. The fitted pole indices are held fixed. For the directional strains and any fitted offset, the reported covariance adds G C₀ Gᵀ. G is the derivative of the refitted parameters with respect to each independent CIF cell coordinate, including the change in director and reciprocal-vector projections. C₀ contains the reported reference variances.

**Series.** The selected range and stride refer to individual physical frames. Each accepted ring is tracked in both directions, starting near the indexed frame. The Series centroid initializes a Gaussian on a linear background fitted to native radial intensities with their σ. The search half-width is the larger of 2.5 indexed FWHM and five radial sampling steps, limited by midpoints between neighbouring peaks in the indexed frame. Each frame uses its own fitted qⱼ, σⱼ and covariance. A provisional fit to the tracked orders sets the metric and offset for checking every visible phase against the measured peak widths. Only isolated families that retain their tracked identity enter the final fit. An unresolved or missing peak is left out; an undetermined frame leaves a gap in the plot.

### 7.13 Relative degree of crystallinity of a ring

The integrated pole density of a ring is proportional to the number of crystallites that diffract into it, whatever
their orientation (Baker et al., 2010). N_k of (7.43) is the mean over the ring's q band of width Δq (Å⁻¹); times
Δq it is the intensity integrated over the band. With 1° bins (Δχ = π/180):

```text
rDoC_meas = Δq Σ_measured N_k Δχ,   σ(rDoC_meas) = Δq √(Σ_measured σ(N_k)²) Δχ                          (7.49)
rDoC = rDoC_meas + Δq Σ_unmeasured N_fit(χ_k) Δχ,   s = (rDoC − rDoC_meas) / rDoC                       (7.50)
```

The band of Run Automatic Analysis spans ±¾ FWHM of the radial peak (at least two bins) and holds 92 % of a Gaussian
peak whatever its width, so a peak that sharpens on annealing does not raise rDoC; a band mean alone would rise as
1/FWHM. With a band chosen by hand, the peak must stay inside the same band in every frame compared.

The measured bins are those of the pole fit (§7.11, up to **Fit up to χ**); N_fit is the fitted distribution of §7.11 at
the centre of every other bin, the missing wedge included. The background b is that of §7.7.
The result is reported as rDoC ± σ(rDoC_meas) when the fit passes its quality criteria (§7.11) and fills s < 5 % of
it, with s when s ≥ 0.5 %; as rDoC_meas ± σ(rDoC_meas) and rDoC with s when s ≥ 5 %, because the fill depends on the
model below χ_min; and as the lower bound rDoC ≥ rDoC_meas when the fit is not determined. A ring with rDoC_meas ≤ 3
σ(rDoC_meas), or below zero (the background above the intensity of the band), does not stand above its background:
its rDoC is *not determined*, with the value and the reason, and is not compared. An rDoC_meas more than 3
σ(rDoC_meas) below zero is not an absent ring: the background b, measured beside the ring, lies above the background
under it (at low q the specular rod, the beam-stop tail or a neighbouring peak), and the report says so and that b can
be typed. When the ring has two
directions (§7.11), N_fit is their model. The error is that of the
counting statistics; with a background measured in sectors (§7.7) σ(rDoC_meas)² also gains Σ_s (Δq Σ_k m_sk Δχ)²,
m_sk the change one σ_s of sector level s makes in N_k with the mean kept at b, so each sector moves all its bins
together. The error σ_b of b (§7.7) adds (Δq σ_b Σ_k sin χ_k Δχ)², since b moves every bin together (a b typed by
hand and the mean of I(q) beside the window have none); the model is taken as exact. Frames of the same αi share the measured χ range, so their
rDoC_meas compare like with like whatever the fill.

rDoC carries the frame's intensity units times Å⁻¹ times radians. It compares the crystallinity of the same reflection between
frames measured with the same film thickness, incidence angle and footprint, exposure or normalisation, and
corrections. The illuminated volume, absorption in the film and the structure factor are not divided out, so a
ratio between different reflections or different samples of other thickness is not a ratio of crystalline
fractions. Intensity that a changing texture moves into the unmeasured χ near the film normal leaves rDoC_meas: a film
that turns face-on while it crystallises can show a falling rDoC_meas.

Implementation: `src/gimap/features/analyze/domain/crystal/pole_figure.py` (`PoleFit.relative_crystallinity`,
`over_band`), `src/gimap/features/analyze/application/pole_figure.py` (`PoleFigure.relative_crystallinity`),
`src/gimap/shared/orientation_notes.py` (`crystallinity_text`)

### 7.14 Peaks and an amorphous halo in one window; apparent crystallinity

**Fit Peaks in a Window** (Analyze) fits to the points of one I(q) curve with low ≤ q ≤ high

```text
I(q) = Σ_k A_k S(q; c_k, w_k, η) + H(q) + b(q)                                               (7.51)
H(q) = A_h G(q; c_h, w_h)   or   H(q) = s · I_ref(q)   or   H(q) = 0                          (7.52)
b(q) = b_lo + (b_hi − b_lo) (q − low) / (high − low)                                          (7.53)
```

S is the unit-area Gaussian, Lorentzian or pseudo-Voigt of §7.4 with FWHM w_k; the pseudo-Voigt has one η for all
peaks of the window. A_k is the integrated intensity of peak k. The halo is a unit-area Gaussian G of FWHM w_h, or a
measured amorphous curve I_ref interpolated linearly onto the points and scaled by s, not shifted. The fit is weighted
least squares with the curve's σ as in §7.4; the covariance is scaled by max(1, χ²ᵣ). A curve without σ is fitted
unweighted, and the covariance is scaled by χ²ᵣ, which is then the residual variance; the notes on χ²ᵣ below are not
given for it. The statistical error assumes that the window and the straight background under it are right: a
curved background, a neighbour's tail or, on a cut along q_y, a peak broader than 15 % of its q (a correlation peak,
often as wide as its window) move the peak with the window even at χ²ᵣ ≈ 1. So every fit is refitted with each edge
of the window moved alone inward and outward by 5 % of its width (from the first fit; an edge moved inward past a
starting position is skipped), and the largest |Δq| of each peak over the windows that keep the same peaks, its
window spread s_w, enters its error:

```text
σ_q = √( σ_fit² + s_w² ),   σ_d = d σ_q / q                                                      (7.53a)
```

σ_fit is the statistical error above. A peak's note gives both parts when s_w exceeds σ_fit, and says that the window
decides the position when s_w exceeds 15 % of q. When every refit with a moved edge fails, the note says so and the ±
is σ_fit alone; a peak whose centre stopped at an edge of the window has no position, and gets no s_w. The saved table and the batch tables give s_w in its own column
(`q window spread`). The spread measures how much the window and the background under it move a peak, not the bias of
its shape. Neither contains the calibration: on the public silver-behenate frame (pseudo-Voigt, windows of
±0.012 Å⁻¹) the first order gives d = 58.437 Å with σ_fit = 0.011 Å (scaled by √χ²ᵣ), but lies 0.073 % from the spacing
of the second and third orders, about four times σ_fit and as large as the largest |Δq/q| of the calibration's line
check (0.077 %).

Each c_k stays between the midpoints to its neighbours' starting positions (two peaks cannot swap) and inside the
window; starting positions closer than one point step to the one before are fitted as one peak, and the result names
them (two peaks there would share one bound); w_k lies between half a point step and half the window, and with a Gaussian halo at most 0.6 × the lower
limit of w_h, so that a peak cannot widen into the halo (a π-stacking peak of 0.1–0.2 Å⁻¹ fits under the default).
w_h runs from max(halo_min_fwhm, 3 × the widest
starting peak width, 4 point steps) to twice the window, with halo_min_fwhm = 0.25 Å⁻¹ by default (the amorphous halo
of a polymer or a glass is about 0.3–0.6 Å⁻¹ wide). With a halo, b_lo and b_hi are ≥ 0: a broad halo and a background
that falls below zero would otherwise trade off. The starting widths and areas of the peaks are measured on the curve
above its lower envelope (a grey opening, smoothed), which follows a halo. The errors of FWHM, area and L are statistical (σ of the points, scaled by √χ²ᵣ above
1), those of q and d add the window spread (7.53a); the calibration moves q and d too and is in none of them: its distance and λ every peak alike, its beam centre and tilt
each line differently: on the standard by as much as its line check (3.4) finds, on a partial arc or beyond the
standard's lines possibly more. When the frame's geometry is still a fitted calibration with a line check (3.5), the
dialog, the table's `#` lines and the record (`calibration_line_check`) give its largest |Δq/q| and the q range of the
standard's lines (a bound on absolute q and d; a shift between frames with the same geometry is not limited by it), and add when a peak lies more than 2 % above the highest line and when the curve is not a full
ring (a half ring at grazing incidence, a sector, a cut), where an error of the beam centre does not cancel. They also
give how much a sample that does not sit where the standard did moves every peak: with tan 2θ = r/D on a flat detector
normal to the beam, a change ΔD of the distance moves q by Δq/q = −cos²θ·cos 2θ·ΔD/D, at most ΔD/D, which they give
for ΔD = 1 mm (0.5 % at D = 200 mm, 0.067 % at D = 1500 mm). Above χ²ᵣ = 10 the dialog and the table
say that the scatter about the fit, not σ, makes the errors; below χ²ᵣ = 0.2 they say that the points scatter much
less than σ, so the errors, not scaled down, are conservative.

A window much wider than its peaks can also decide their widths: a form-factor lobe, a curved background or another
feature beyond a peak is not the straight background (7.53), and the fit takes part of it into the widths. So a
weighted fit without a halo with χ²ᵣ > 10, whose window reaches more than 4 FWHM beyond its outer peaks on either
side, is fitted again in the outer peaks ± 2.5 FWHM (inside the window and holding the starting positions; a second
time from the widths of the first refit; at least 8 points per peak). When that fit is better, with χ²ᵣ at most 10
or half that of the whole window, a peak whose FWHM there differs by more than 15 % from the fit in the whole window
has its width decided by the window: its FWHM and L are not determined, its note gives both widths and the narrower
window (on a wide-angle curve also that a halo under the peak can be fitted instead), and the dialog offers
**Narrow Window**, which fits again in it. A misfit of the peak's own shape (asymmetry, a profile between those of
§7.4) does not drop in the narrower window, so its width is not blamed on the window: on invented peaks of 10⁵
counts in windows of ±8.75 FWHM (a Pearson VII of exponent 1.5, a Lorentzian with sides of FWHM 0.0012 and 0.0022 Å⁻¹, a
narrow Gaussian on a broad one), the FWHM moved by 0.3–7 % in the narrower window. Its position stays, with the window
spread in its ±. A halo needs a wide window and is not tested this way; neither are peaks at a limit, unresolved
from a neighbour or not significant. The saved table says in a `#` line when the narrower window was tried and what
it gave. On an invented cut (a Lorentzian of FWHM 0.0016 Å⁻¹ at 0.02 Å⁻¹ on a decay and a form-factor lobe 0.01 Å⁻¹
above it, Poisson noise, six noise draws), the window 0.012–0.07 Å⁻¹ gives χ²ᵣ ≈ 350 and a FWHM 1.35–1.37 times the
true one; the narrower window, about 0.016–0.024 Å⁻¹, gives χ²ᵣ 0.7–1.9 and the FWHM to within 2.3 %.

**Find Peaks** starts a peak on every local
maximum that stands at least 5σ above the envelope and at least 1 % as prominent as the most prominent one (the
weak higher reflections of an ordered film are 1–2 % of its first), the 8 most prominent of them; a maximum closer
to a more prominent one than half its FWHM (and at least 3 bins) is its flank and gets none. Its envelope opens over
a twelfth of the window's points or three FWHM of the most prominent peak, whichever is wider (at most a quarter of
the window), so a peak in a narrow window is not followed by the envelope. The top of a tall halo, which an envelope
narrower than the halo cuts off, stands above it as a maximum at least 0.125 Å⁻¹ wide (half the narrowest Gaussian
halo): when the fit has a halo it gets no starting peak, nor do the maxima on its flanks; without one the dialog says
that it is as broad as a halo (not on a cut along q_y or in a q box, which have no halo). Without a halo and with
nothing found, the highest point of the curve smoothed over two points gets the starting peak when it lies at least
5σ above the straight line through the means of the window's three first and three last points, six points or more
from either end, and the smoothed curve rises to it and falls after it by 5σ each (a falling curve that bends, as a
Guinier roll-off does, lies above that line as well and has no peak): a peak broader than the envelope, which follows it (the correlation peak of particles on a cut along
q_y often fills its window). Another frame, while the dialog is open or when it is opened again on another frame,
keeps the window and finds the starting peaks again. On a cut along q_y
the window opens at the first minimum of the smoothed curve beyond q_y = 0, past the specular reflection and the beam
tail, and a peak broader than 15 % of its q is said as the correlation peak of particles or domains, whose width is
the spread of their distances, not a size (2π/FWHM: about the length over which their positions stay correlated),
and whose 2π/q is an in-plane length scale: a falling form factor moves so broad a peak to lower q, so 2π/q is
typically larger than the mean centre distance (§8.4); the Methods paragraph says so. A Gaussian halo is started at the window's
centre, quarter and three quarters, and the lowest χ² is kept. In a batch a frame can start from the last frame
whose fit was clean: fitted, Xc determined, and no peak at a limit of its width or position or below 3 × its error.
When the fit from that start is not clean, the frame is also fitted afresh and the clean fit, else the one of lower
χ²ᵣ, is kept. A peak stands out in a frame when its area is at least 3 × its error; the batch gives the first frame in
which each peak does, and names a peak that does in no frame.

On GISAXS frames with one starting peak and no halo, a batch moves the window with the peak
(Batch Export ▸ *Move the window with the peak*, on by default). The correlation peak of growing islands moves inward (q ≈ 2π/D) and narrows
with its q, so a window set on one frame cuts the peak off in later frames, or holds the central tail. Frame k is
fitted in

```text
s_k = q_t / q_1,   a_k = max(q_min, s_k a_1),   b_k = min(q_max, s_k b_1)                       (7.53b)
```

with [a_1, b_1] the window set up, q_1 the peak's position in the first frame whose fit is trusted (until then
s_k = 1: a starting peak placed by eye is no reference), q_t its position in the last earlier frame whose fit is
trusted, and q_min, q_max the lowest and highest measured q_y > 0 of the frame's cut; the starting
peak is scaled alike. The scale is always taken from the window set up, never multiplied frame by frame. A fit is
trusted when it converged and its peak is at no limit, narrower than half the window, at least 3 × its error in area,
and moved by at most 25 % and changed its FWHM at most 2.5-fold from the last trusted frame; a larger step is taken
as another peak entering the window, so the window stays, the next frame keeps its start values, and the note says
so. A window clipped at an end of the cut
is said; one that holds fewer than 8 measured points is not fitted. The table gives each frame's window
(`window from (1/A)`, `window to (1/A)`), the record its first and last.

The apparent crystallinity:

```text
C = Σ_k A_k ∫_low^high S(q; c_k, w_k, η) dq,        H = ∫_low^high H(q) dq                    (7.54)
Xc = C / (C + H)                                                                              (7.55)
σ²(Xc) = ∇Xc · V · ∇Xc                                                                        (7.56)
```

The integrals of (7.54) are analytic (erf for the Gaussian, arctan for the Lorentzian); for I_ref the trapezoid rule
on a fine grid. ∇Xc is taken numerically and V is the full covariance of the fit, so the trade-off between the peaks
and the halo enters σ(Xc).

Xc is *not determined*, and the reason given, when the halo's area correlates with the background's, with the sum of
the peaks' or with one peak's by |ρ| > 0.95; when w_h ends within 0.5 % of its range of a limit; or when more than
20 % of a Gaussian halo lies outside the window. Two neighbouring peaks are *not resolved* when their centres are
closer than half their mean FWHM or their areas anti-correlate by ρ < −0.95: their sum holds, their single areas do
not, and they get no size. A peak whose area is below 3 × its error is *not significant*: there is no peak, so its position, d and width
are *not determined* (with where the fit ended), and its area and error stay. A peak whose width ended at its limit
gets no size and no verdict of a broad halo either, since the fit does not determine its width; the width at its
limit is shown as *not determined (limit …)*, without a ±. A peak whose centre ends within 0.5 % of the
window's span of one of its ends lies at the window's edge: the tail of something outside the window, or a peak the
window cuts. Its position, d, width and size are *not determined*, its area is not compared with the other peaks',
and the dialog asks to move or widen the window. The tables and the record leave the values that are not determined
empty and say where the fit stopped; such positions are not indexed and do not enter the ordered-structure check or
the calibration line check. A gap of
the curve (a step of more than 1.5 bins between the points left, from bins without pixels) within 1.5 FWHM of a
peak's centre is noted: its width and area rest on fewer points. When every peak of the
window is not significant, Xc is near 0 and is also given as an upper bound, Xc < max(0, Xc) + 1.96 σ(Xc) (95 %).

Xc is the share of the intensity in the window that lies in the peaks. It is apparent: one-dimensional (a cut of the
2D pattern of an oriented film holds only part of each ring), not corrected for the Lorentz and polarisation
factors, the Debye–Waller factor, incoherent scattering or the different scattering of the crystalline and the
amorphous phase (Ruland, 1961), and it depends on the window. It compares frames of one sample measured and cut
alike, such as a crystallisation series; it is not a mass fraction. At grazing incidence the halo H also holds the
scattering of an amorphous substrate (glass, SiO₂) unless a frame of the bare substrate was subtracted (§4.6); a frame at
grazing incidence with no background frame gets this caveat beside Xc, in the record (`crystallinity.substrate`) and in
the table header (tested).

**Out of plane and in plane.** On the full ring of a GIWAXS frame Xc is also found in the out-of-plane and the
in-plane sector I(q) of §7.6. Each is fitted over the window with every shape of (7.51)–(7.52) fixed at the ring's
fit and only the amplitudes and the straight background free, a weighted linear least squares with the amplitudes of
the peaks and the halo ≥ 0:

```text
I_s(q) = Σ_k a_k,s A_k S_k(q) + a_h,s H(q) + b_s(q),        s = op, ip                        (7.56a)
Xc,s = Σ_k a_k,s C_k / (Σ_k a_k,s C_k + a_h,s H)                                               (7.56b)
```

C_k and H are the areas of (7.54) and σ(Xc,s) comes from the covariance of (7.56a), scaled by max(1, χ²ᵣ). The
amorphous halo is the internal standard: absorption, polarisation, the footprint and the solid angle scale the peaks
and the halo of one sector alike and cancel in Xc,s to first order, so crystallites without a preferred direction
give Xc,op ≈ Xc,ip. The peaks are *textured* when |Xc,op − Xc,ip| ≥ 3σ and either |Xc,op − Xc,ip| ≥ 0.05, or
(C/H)op and (C/H)ip differ by a factor 2 (also beyond 3σ), or one sector holds no peak. The Xc of the full ring
weighs the crystallites by detector pixels, so it then changes with the texture as well as with the crystalline
fraction; the rDoC of a ring (§7.13) weighs them by sin χ. A sector's Xc is not determined when its points span less
than 80 % of the window or leave a gap wider than 20 % of it (the missing wedge, which widens with q, or the mask),
when its halo amplitude is below 3σ, or when its χ²ᵣ exceeds 3 max(1, χ²ᵣ of the ring): its peaks are then moved
(refraction moves the out-of-plane q_z, §2.6; strain) or broadened, and fixed shapes would underestimate them. The
halo is assumed nearly isotropic (a strongly drawn polymer can orient its amorphous phase too). Across a batch, the
texture changes when Xc,op − Xc,ip spans at least 0.10, or (C/H)op / (C/H)ip a factor 2, each beyond 3σ of the two
extremes.

The size of every resolved peak is the Scherrer size of §7.8 (K = 0.9 by default, FWHM_instr given by the user;
without it every size is a lower bound). The centres of three or more significant, resolved peaks are checked
against the ordered structures of §6.12 (δ = 2 σ of the least certain centre). On a GISAXS cut along qy the
window holds no halo, the footprint is not applied (it broadens qy little), and τ = 2πK/w_k is the lateral coherence
length L∥ of the in-plane order.

**Cuts of a q box.** The q box of a GIWAXS frame (§6.6) gives I(q) over the box and I(q_z), I(q_∥) along its sides.
On I(q) the fit is as above, with d = 2π/c_k. On I(q_z) and I(q_∥) the abscissa is one component of q: c_k is that
component (q_∥ signed), and the table gives 2π/|c_k|, the spacing of the reflecting planes measured along the axis
(d / cos ψ, ψ the angle between q and the axis), not d; none when |c_k| ≤ 3σ(c_k). On the Bragg rod of a crystal
tilted from the surface normal the peaks lie at q_z = q_z,0 + l c*: the repeat along the normal is 2π/Δq_z between
consecutive peaks, not 2π/|q_z| of one. τ = 2πK/w_k is the coherence length along the axis (within 15° of |q|, below). A box holds a part of the rings, so no halo is fitted on any of its curves; on I(q) a peak is
matched to the powder reflections of §7.10 by |q| alone, and on I(q_z) and I(q_∥) to none. The footprint broadens a
peak along |q| and FWHM_instr is measured along |q| (on a calibrant's rings); how either projects onto a cut across
|q| depends on whether the peak is a spot or the arc of a ring. On I(q_z) and I(q_∥) they are therefore taken into account only when the cut runs within 15° of
|q| everywhere in the window, θ_max = arctan(largest |other component| of the box / smallest |c| of the window) ≤ 15°
(cos 15° = 0.966). Beyond that the width of the arc of a ring along the cut is not a crystallite size, so no τ is
given: 2πK/w_k stays in the peak's note, a coherence length only if the peak is a spot. For the arc of a ring at χ
from the surface normal, 2π/|c_k| is then d / cos χ on I(q_z) and d / sin χ on I(q_∥), and the result says so (I(q)
of the box gives d and τ along |q|). Within 15° a ring still slopes across the box: the ring through c_k at the middle
of the box's other side, q² = c_k² + m², m = (a + b)/2, with a and b the smallest and largest |other component| in
the box (a = 0 when the box spans 0), moves along the cut by s = |√(q² − a²) − √(q² − b²)| from one side of the box to
the other. When s ≥ 0.2 w_k the peak's τ is marked as too small if the peak is the arc of a ring (a lower bound),
with s, s / w_k and the advice to narrow the box in the other component. Such a cut has
no orders (Williamson–Hall, paracrystal) and no ordered-structure check: the q of its peaks turn along the cut, so
they are not n q₁ of one set of planes. Refraction in the
film moves q_z and not q_∥ (§2.6): the note on refraction is given on I(q_z), on I(q) unless the whole box lies within
15° of the sample plane (largest |q_z| ≤ sin 15° × smallest |q| of the box), and never on I(q_∥). On I(q_z), when the
substrate reflects 1 % or more of the beam in the film at αi ((7.40a), silicon or glass, the larger), the result says
that each reflection can give a second peak up to 2 k_z,i = 2k √(sin²αi − sin²αc) higher in q_z. The table, its
record and the Methods text give the axis and the box (`axis`, `q_box_A^-1`, `across_q_deg`, `second_peaks`,
`ring_slope`: the largest s and s / w_k of the peaks marked).

**What the curve is.** The table names where its curve was cut (a `cut:` line: the χ range, folded onto |χ| or on one
side of the surface normal, and the q range of a region or sector; the record's `cut`) and, before the window and the
model, the frame's inputs with their SHA-256, the frame, the geometry (distance, direct beam, λ, α_i, sample roll,
detector tilt, α_c) and the intensity corrections, as the `#` lines of every curve export (14.3); the record keeps
them as `frame_record`. When α_c of the film is set and 0 < α_i < α_c, the result says that the incident wave is
evanescent in the film (2.6): it reaches only the top nanometres (a few well below α_c, tens just below it), the peaks
come from the top of the film, and q_z has no incident term.

**The beam footprint.** At grazing incidence the beam lights a length of the sample along its path, and every
point of it is a source: a scatterer x along the beam moves a ring by Δ(2θ) = x sin 2θ / R on the detector, R the
sample–pixel distance, in every direction around the ring (Smilgies, 2009). For a detector normal to the beam at
distance D (R = D / cos 2θ):

```text
∂q/∂x = k cos θ sin 2θ cos 2θ / D,   k = 2π/λ                                                 (7.57)
p(x) ∝ exp(−4 ln 2 · x² sin² αi / h²)  for |x| ≤ L_s/2,  0 beyond                              (7.58)
I_k(q) = A_k Σ_j v_j S(q − o_j; c_k, w_k, η),   o_j = x_j ∂q/∂x at c_k,  v_j ∝ p(x_j) ⊗ G_instr  (7.59)
```

h is the beam height (FWHM) at the sample and L_s the sample length along the beam, the sample centred on the beam;
either may be left out (a long sample: the Gaussian alone; a sample lit all over: a box of L_s). When either is
given, each peak of (7.51) is replaced by (7.59): the peak's shape convolved with the footprint p mapped to q at its
starting centre and with a Gaussian of FWHM_instr, as discrete weights v_j at offsets o_j spaced at most a quarter
of a point step. w_k is then the peak's own width, and τ = 2πK / w_k with no subtraction; it may go down to a tenth
of a point step. Subtracting the footprint's FWHM in quadrature instead is wrong when the sample cuts the footprint
(a box) or the peak has Lorentzian content: for 30 nm crystallites under a 10 mm box (D = 300 mm, 2θ = 10°,
λ = 1 Å) it gives 46–108 nm, the convolution 30 nm. αi, D and λ are the frame's; a frame without αi, and a transmission frame (whose profile may still carry an αi),
are fitted without the footprint, and the result says so; for a transmission curve **Beam height** and **Sample
length** are greyed out. The window is also fitted without the footprint; when its χ²ᵣ exceeds 5 χ²ᵣ(without) + 5, or
2 χ²ᵣ(without) + 2 with a peak pinned at its narrowest, the footprint given is longer than the peaks allow (a sample only partly
lit, a wrong αi or h), and the fit without it is kept with that said. The fit is repeated with h and L_s 10 %
smaller and larger; when the size moves by more than 5 %, the sizes of both are given beside it. A peak whose own width the footprint hides — w_k at its lower limit, below
2 σ(w_k), or halved by the 10 % longer footprint — gets only the lower bound τ ≥ 2πK / max(w_k + 2σ(w_k),
w_k at the shorter footprint). The variance-equivalent FWHM of the kernel at each peak is recorded as its broadening.
(7.57) holds for a detector normal to the beam; a detector tilted by a few degrees changes it by a few per cent
around the ring. FWHM_instr, measured on a standard, holds the rest: the beam's width and divergence, the pixel
size and the binning.

**Widths against the order.** When three or more usable peaks of a fit (no note but the window spread, no saturated
pixel under them) are
the orders q_h = h q₁ of one spacing d = 2π/q₁, a strict series as in 7.4 "Layer period" (h ≤ 10, the lowest
order 1 or 2; every |q_h − h q₁| within 2 % of q₁ or three errors, at most 5 % of q₁),
their own widths tell size from strain or disorder (Williamson & Hall, 1953; Hosemann & Bagchi, 1962). The own
width is the fitted FWHM when the footprint and the instrument were convolved in the fit, else w_k with the
instrument's width taken off in quadrature (as for L); without the instrument's width L₀ is a lower bound. S of
(7.51) is a unit-area Lorentzian times η plus a unit-area Gaussian times 1 − η (η = 0 for Gaussian peaks, 1 for
Lorentzian), so the integral breadth, its area over its height, is

```text
β_h = w_h / [ 0.6366 η + 0.9394 (1 − η) ]        (integral breadth)                           (7.60)
β_h = 2π/L₀ + 2ε q_h                              (Williamson–Hall: ε the apparent strain)       (7.61)
β_h = 2π/L₀ + π² g² q₁ h²  = 2π/L₀ + 2π³ g² h²/d  (paracrystal: g = σ_d / d)                    (7.62)
```

Both lines are fitted with weights 1/σ²(β_h), σ(β_h) from the FWHM's error with the window's one η held fixed, and
the errors scaled by √(χ²/ν) when χ²/ν > 1; q₁ = Σ h q_h / Σ h². When even the better line leaves χ²/ν > 9 the
widths scatter about both lines, and both are given with that said. Otherwise a slope not above twice its error means
the widths do not grow with the order: the size alone broadens them, and L₀ = 2π/β̄ with β̄ the weighted mean breadth
(its error scaled likewise). Else one line is named only with four or more orders, a slope above twice its error and
a χ² lower by more than 4 (in units of the better line's χ²/ν when that is above 1); with three orders, or χ² closer
than that, both are given. L₀ is not determined when the intercept is not above its error. L₀ uses integral
breadths, so it is the volume-weighted thickness of the coherent stacks (the Scherrer form with K = 1); on a cut
along qy it is the lateral coherence length.
ε is the apparent strain Δd/d of the Williamson–Hall form; for a Gaussian spread of the strain its root mean square
is ε √(2/π) ≈ 0.80 ε. On a curve across the rings of a grazing-incidence frame the beam footprint (above) widens
each peak in proportion to sin 2θ cos 2θ cos θ, nearly in proportion to q: unless the footprint was removed in the
fit, it adds to the slope, and ε and g are upper bounds; when the widths do not grow, L₀ is a lower bound.
Transmission frames have no footprint.

**Saturated pixels.** A fitted peak gets a note when pixels that its curve averages are saturated (not isolated and
at or above the level, as for the *saturation* point of section 7.9) and lie within FWHM/2 plus half a bin of its
centre (its FWHM on the detector: its own and the footprint's); the note gives their number. Saturation cuts the
top of the peak, so its height and area are too small and its FWHM too wide, and with a halo Xc is too small. The
batch fit of the window notes it per frame. When a Series map is built, the saturated pixels of every frame's curve
are counted per bin of the curve, and a peak trace names the frames that have any inside its window (the ratio of
two windows, those with any in either window). Mirror-filled pixels are not counted. Pixels are
counted only when a level is known (the upper limit of the valid raw range, or the counter's full scale reached in a
single frame); pixels outside the valid range are not averaged, so they are not counted.

Implementation: `src/gimap/features/analyze/domain/peak_window.py` (`fit_window`),
`src/gimap/features/analyze/application/peak_window.py` (`fit_peaks_in_window`, `window_curves`),
`src/gimap/features/analyze/application/peak_window_batch.py` (`window_row`),
`src/gimap/features/analyze/application/peak_window_footprint.py`, `src/gimap/shared/crystallite_size.py`
(`broadening_kernel`), `src/gimap/features/analyze/application/peak_pixels.py` (`saturated_bins`),
`src/gimap/features/analyze/domain/peak_orders.py` (`analyse_orders`),
`src/gimap/features/analyze/application/peak_window_orders.py` (`order_series`)

### 7.15 d of one peak along its ring (sin²ψ)

**d Along the Ring…** in Fit Peaks in a Window (§7.14), on the full ring I(q) of a GIWAXS frame after Fit, fits one
peak again in sectors of 10° of signed χ from −90° to 90°. On a GIWAXS frame χ = atan2(q∥, q_z) (§7.6) is the polar
angle ψ of q from the surface normal: ψ = 0 along the normal, 90° in the plane.

**Sectors.** The pixels inside the window that the full ring uses (valid, above the sample horizon, not filled from the
mirror side; the same image and error model) are binned on the window's bins, as the full ring is (with the Lorentz
correction, the sum of the weighted pixels). In each sector the window's peaks and halo are fitted again with (7.51):
η, the halo's form (the Gaussian's centre and FWHM, or the measured curve) and the footprint's kernel are those of the
full ring; each peak's centre (within max(2 FWHM, 3 % of q) of the ring's, between the midpoints to its neighbours
and inside the window), FWHM (0.5 to 2 × the ring's) and area (≥ 0), the halo's amplitude (≥ 0) and the straight
background are free. Each centre starts where a linear fit of the ring's shapes (amplitudes ≥ 0) fits the sector best
among 41 positions across its range, so that a centre a FWHM or more from the ring's is still found. A sector is left
out with fewer than 5 points more than the free values, points over less than 80 % of the window or a gap wider than
20 % of it, a fit that does not converge, χ²/ν above max(10, 5 × that of the full ring) (a peak that the window's fit
does not have, or an artefact), the peak's area below 5 × its error (the peak absent there: texture), or its centre
on a bound. sin²ψ of a sector is the mean of sin²χ over its pixels within FWHM/2 of the ring's peak centre.

**The line.** For a film whose in-plane stress σ is the same in every in-plane direction (σ₁₁ = σ₂₂ = σ, σ₃₃ = 0) and
an elastically isotropic crystal of Young's modulus E and Poisson's ratio ν, the strain of one reflection is

```text
(d(ψ) − d₀) / d₀ = (1 + ν)/E · σ sin²ψ − 2ν/E · σ                                            (7.63)
d(ψ) = d⊥ + (d∥ − d⊥) sin²ψ                                                                    (7.64)
σ = E/(1 + ν) · (d∥ − d⊥)/d⊥                                    (first order, d₀ ≈ d⊥)          (7.65)
```

so d is linear in sin²ψ, with d⊥ = d(0) along the surface normal (planes parallel to the substrate) and d∥ = d(90°)
in the plane; σ > 0 is tensile. (d∥ − d⊥)/d⊥ is not the in-plane strain ε∥ = (d∥ − d₀)/d₀, which needs the unstrained
d₀.
GIMaP gives d⊥, d∥ and (d∥ − d⊥)/d⊥ with their errors; σ needs E and ν of the film, which it does not ask for. Sectors
at +χ and −χ of one |χ| are averaged with equal weights (the error of the mean √(σ₊² + σ₋²)/2), and a straight line
(7.64) is fitted to the means with weights 1/σ²; the covariance of the intercept a and slope b is scaled by χ²/ν
when that is above 1, and d⊥ = a, d∥ = a + b, (d∥ − d⊥)/d⊥ = b/a with its error from the covariance.

**The two sides.** A horizontal beam-centre error or a sample roll moves q in opposite directions at +χ and −χ, which
the mean of the two sides cancels to first order; a stress does not. The weighted mean Δ± of d(+χ)/d(−χ) − 1 over the
pairs is given; when |Δ±| exceeds 3 errors and max(0.3 |(d∥ − d⊥)/d⊥|, 0.05 %), a note says so and only the |χ|
measured on both sides enter the line; above 2 % the result is refused (the first-order cancellation no longer
holds). The note gives the change of Beam centre x that would bring the sides together, −Δ± / (∂Δ±/∂x), with ∂Δ±/∂x
computed as for the shifts below with the beam centre 1 pixel to the right (a sample roll moves the sides apart too,
and is not told apart from it). The same error widens the peak of the full ring.

**Not determined** when fewer than 4 directions of |χ| hold the peak, when the sectors used span less than 0.4 in
sin²ψ (d⊥ and d∥ would be extrapolated), when the line leaves χ²/ν > 4 (d is not linear in sin²ψ: refraction near
the horizon, a neighbouring peak in some sectors, a stress that differs between in-plane directions, or a ring of
several reflections), when the two sides differ and fewer than 4 directions are measured on both, or when the
frame's incidence angle was not entered (the sample horizon and χ then use αi = 0).

**Geometry.** The distance and the wavelength scale every q of one ring alike to first order and cancel in
(d∥ − d⊥)/d⊥ (they move d⊥ and d∥ by the same fraction). The vertical beam centre does not: 1 pixel moves q by about
cos χ (most along the normal), as a stress does. For the beam centre 1 pixel lower, and, when q_z is corrected for
refraction in the film, for αc and for αi each 0.01° higher, the mean change of q over the peak's pixels (within
FWHM/2 of its centre) of every sector is computed from the geometry, the line is fitted again with the centres
moved, and the change of (d∥ − d⊥)/d⊥ is given in percentage points. A pixel that falls below the sample horizon in
the moved geometry is left out of the mean, and a sector without any pixel of the peak there is left out of that
line. Without the refraction correction (|q| then does not depend on αi), the change for αc at the largest of common
films at the wavelength (0.25° per Å of λ) is given instead, as the bias of leaving refraction out: refraction
raises q_z, most near the surface normal, so it makes d⊥ too small and leaves d∥ nearly unchanged. When that change
exceeds max(0.1 percentage points, half the difference), the answer is the range between the two values, for αc = 0
and for that αc, until the film's αc is set. The window also warns when 1 pixel of beam centre moves the difference
by half of it or more, or by twice its error.

A difference between d∥ and d⊥ is a strain when the peak is one family of planes. In a textured film of a crystal
of low symmetry, reflections of different (hkl) with nearly the same d lie at different ψ, and d then changes with ψ
without any strain.

Tested on synthetic GIWAXS frames with d = d⊥ (1 + 0.005 sin²ψ): d⊥ and the relative difference within their
errors, also with the beam centre drawn 1.5 pixels off in x (the note given, the difference unchanged and the
correction of Beam centre x within 0.3 pixel); on synthetic sector curves for the refusals, a peak absent where a
neighbouring reflection lies (not taken for it) and a sector with an unfitted peak (left out).

Implementation: `src/gimap/features/analyze/domain/ring_spacing.py` (`fit_sector`, `along_ring`),
`src/gimap/features/analyze/application/ring_spacing.py` (`ring_spacing`, `beam_x_correction`, `write_ring_spacing`)

## 8. GISAXS automatic analysis

For a GISAXS frame the automatic analysis places the horizontal cut at the Yoneda band, moves the beam-centre column
to the mirror axis of the cut, decides which halves of the cut to use, gives the length scale 2π/q* of a side maximum
or shoulder (section 8.4), and fits the prepared cut with Predict parameters (section 8.5). It runs from **Run Automatic Analysis** in
Analyze and from the command line. The technique and the frames are chosen as in section 7.1.

Units: q_y and q_z in Å⁻¹ in Analyze; the fit converts to nm⁻¹ (q_nm = 10 q_Å); lengths in nm.

Implementation: `src/gimap/features/assistant/application/gisaxs_procedure.py`

### 8.1 Yoneda band and the cuts

Section 6.7 defines the horizontal Yoneda-row band and the off-rod vertical band. Each gives one point per occupied detector line with the standard errors of section 6.4. Gaps between measured lines remain gaps.

The Yoneda search of section 6.7 is empirical: it takes the brightest diffuse row between `α_f = −0.2°` and `α_f = 1.5°`, whatever its origin. When a second band stands out (a film and its substrate, section 6.7), the decision names it and the cut stays on the brighter. The report gives r_Y and its exit angle α_f(r_Y) from (2.14). When the window holds no valid pixels, the cut is placed 10 px above the horizon, with a warning and a *Needs attention* item (check α_i).

Implementation: `src/gimap/features/analyze/domain/gisaxs.py`

### 8.2 Beam-centre column from mirror symmetry

The direct beam is usually hidden by the beam stop, but the diffuse scattering is symmetric in q_y. The column of
q_y = 0 is found by mirroring the band of the horizontal cut. Only x is refined; the beam-centre row is kept.

**Profile.** For every column j, Ī_j is the mean of the valid pixels in the cut's rows. It is compared on a
compressed scale:

```text
T_j = asinh( Ī_j / s ),   s = 25th percentile of the positive Ī_j                             (8.1)
Huber_δ(u) = ½ u²  for u ≤ δ,   δ (u − ½ δ)  for u > δ                                         (8.2)
```

**Coarse scan (global).** Every integer and half-integer axis c across the detector is tried (with a stride on very
wide frames). For each, the columns c − d and c + d (d ≥ 1 px) are paired only where both are measured; no gap is
bridged. An axis is a candidate when at least 60 % of the possible pairs are measured (and at least 40), when the
pairs carry at least half of the profile's prominent contrast, and when the paired values keep at least 10 % of the
profile variance. The prominent contrast is that of the peaks above the median of T or of the dips below it,
whichever has the more prominent interior extremum (how far it rises above the higher of the lowest points that
separate it from higher ones on either side). A low tail running into one edge of the frame, as when the beam is
near the other edge, deviates far from the median but stands out only by its noise. Its score is

```text
E_0(c) = mean_d Huber_1( abs(T_{c−d} − T_{c+d}) ) / Var( paired T )                              (8.3)
```

The best score must not exceed 0.25. Several similarly supported minima (a repeated scattering lobe) stop the search
with a message instead of a guess.

**Fine search (subpixel).** Around the coarse axis, within ±min(4 px, 10 % of the distance to the nearer frame edge),
T is interpolated linearly and

```text
E(c) = Σ_d w_d Huber_1( abs(T(c − d) − T(c + d)) / √g_d(c) ) / Σ_d w_d,   w_d = 1/d,   d = 1, 1.5, 2, … px  (8.4)
g_d(c) = ½ [ γ(c − d) + γ(c + d) ],   γ(x) = (1 − {x})² + {x}²,   {x} = x − floor(x)
```

is minimised: first on a grid of about 1 px spacing, then by bounded scalar minimisation between the neighbours of the
best grid point, with a stopping tolerance of 10⁻⁴ px. The offsets d stop a margin (at most 80 px) before the nearer
frame edge, and only offsets whose interpolation support is measured over the whole search interval are used (at
least 40 and 60 % of them). The weights 1/d give equal logarithmic ranges of distance similar weight, so the many far
pixels do not outweigh the low-q structure; the distance is in pixels, approximately proportional to `abs(q_y)`. The
coarse axis, the best grid point, the minimiser and the initial centre (when inside the interval) compete, and the
lowest E wins. The result is given in canonical pixel coordinates (centre of column j at j + 0.5).

A value interpolated at the fraction {x} between two columns carries γ(x) of their noise variance, half of it
midway between them. Dividing each residual by √g gives it the same noise at every subpixel axis. Without this
factor the noise of E is smallest where both mirrored positions fall between columns, and on a noisy cut the axis
is pulled towards quarter-pixel positions. A noise-free mirror axis is unchanged, its residuals being zero. On 36
synthetic Pilatus frames with Poisson noise (5-row band, 800–8000 counts at the side maxima) and a known axis, the
axis was found to 0.06 px (root mean square; largest error 0.16 px).

**No uncertainty is reported for the centre.** The 10⁻⁴ px tolerance is a numerical stopping rule, and E is not a
probability. A shift of more than 20 px from the calibrated centre is put under *Needs attention*. The automatic
analysis does not apply a shift of more than 100 px, since the calibration of a measurement is off by a few pixels at
most: it keeps the calibrated centre and reports that the calibration does not match the frame. An axis that cannot be
found is an open item too. The report's *asymmetry a → b* is E at the calibrated and at the refined axis.

Implementation: `src/gimap/features/analyze/domain/symmetry.py`, `src/gimap/features/analyze/domain/symmetry_coarse.py`

### 8.3 The halves of the cut

After the centre correction the two halves, `q_y < 0` and `q_y > 0`, should agree. The analysis decides which halves to fit by the automatic choice of section 6.9 (reach, coverage and the mismatch m, with the limits 0.3, 0.6 and 0.15, judged on the well-measured points). It prepares the fitted curve as described there: the mean of the halves (6.16)–(6.17) on the |q_y| of the `q_y > 0` half, or one half, with at most 1000 points. The *Decisions* of the report give the reason of the choice, with the coverage of each half and the mismatch.

Implementation: `src/gimap/shared/signed_cut.py`

### 8.4 Length scale 2π/q* of the cut

The peak search of sections 7.3–7.4 runs on the prepared `abs(q_y)` curve with W = 0.02 Å⁻¹. Maxima closer to q_y = 0 than
10 bins belong to the central peak and are ignored. The strongest (highest SNR) remaining peak without the flags
spike, broad or fit_failed and with SNR ≥ 5 is a **maximum** (the search keeps peaks from SNR 3, flagged weak; among the
many local maxima of a cut such a peak is often noise — on the public GALAXI frame a bump of three bins one standard
error high), and

```text
D* = 2π / q*                                                                                  (8.5)
```

is reported as a **length scale of the cut** (in nm: 2π/q*/10): the decision *2π/q\* = … nm at the peak of the cut
(|qy| = … Å⁻¹)*, with the reason *a length scale, not necessarily the particle spacing; check it with a model fit*.
If there is none, or the innermost maximum of the cut itself lies inside it and not within its FWHM, a resolved peak
on that maximum (within its FWHM) is reported instead, with its q and ±, and without one that maximum is reported as
a **broad peak** (`broad_maximum`): *… at a broad peak of the cut (…)*, with the same reason. (A weak
maximum far out, such as a ripple of the form factor near the end of the cut, can be the only peak the search resolves
while the correlation peak, with a module gap under it, cannot be fitted.) The innermost maximum is taken, not the most
significant one: the interference maximum of particles that do not overlap (D ≥ 2R) lies below π/R, inside the first
side maximum of their form factor (about 5.76/R for spheres), which can be the more significant of the two. A maximum
of the cut beyond 1.15 q* that is more significant than every maximum at or inside q*, and than the reading itself
(its SNR), is named beside the length: *a
more significant maximum lies farther out, at |qy| = … Å⁻¹ (2π/q … nm): another length of the sample, a maximum of
the form factor or a second order; a model fit tells which* (key `spacing.outer_maximum`). When no maximum of the
cut stands at √3, 2, √7 or 3 × q* (the next reflections of hexagonal order and of lamellae, within the tolerance of
6.12), the length says that the cut does not tell the arrangement, and names those positions that fall in a gap of
the cut (measured points more than 3 steps apart) or beyond its end: a minimum of the particles' form factor can hide
the reflections, and particles without long-range order give the first maximum alone. A first maximum that
continues as a ring rather than a rod (*Rods or rings* below) gets no such note, since the ratios of an in-plane lattice do not apply
to it. The peak search looks at
the cut minus a background, in
which a change of slope looks like a peak too, and a broad peak — the correlation peak of particles is wider than the
0.15 q_0 "broad" limit of GIWAXS — is partly taken for background or missed; this rule asks the measured cut. A local
maximum of the cut (found on the cut smoothed with a Gaussian of 2 bins) counts when the mean over ±h around it lies
at least 5 standard errors and 3 % above the mean at the lowest point between the 10-bin limit and the maximum, and
above that at the lowest point within twice that distance beyond it (or up to the end of the cut); both dips lie at
least 4 bins away, and h is a quarter of the distance to the nearer one, at least 2 bins and at most 0.45 of it, so
that the means never share a bin. The dips are chosen on the same noisy cut, among many local maxima: at 3 standard
errors some 7 % of cuts of noise alone (flat, falling or a central peak, 5–5000 counts a bin) gave a maximum, at 5
none of 600. Its position is the vertex of a parabola through the smoothed cut at the maximum and its neighbours (the
maximum's bin when a gap is beside it); its significance (the smaller of the two drops, in standard errors) is
recorded as its SNR. The form factor and the background under a broad peak move its maximum by more than its statistical error, so it
has no ±. If there is no maximum either, the strongest broad or fit_failed feature with SNR ≥ 5 is reported as a
**shoulder** (a change of slope, not a resolved peak) where the log-log slope of the cut flattens between two steeper
stretches: *… at a shoulder of the cut (…), no resolved peak*, with the same reason and *a form factor or the beam
tail makes a shoulder too*. The local slope s = d ln I / d ln q is that of a straight line through ln I against ln q,
weighted by (I/σ)², over q/1.15 to 1.15 q (at least 5 points). The feature counts when, at some q_s within 0.65–1.35
times its position, s is at least 5 standard errors and 0.25 less steep than the steepest s between the 10-bin limit
and q_s/1.15², and than the steepest s between 1.15² q_s and 2.5 q_s (the three slope windows share no point); its
position stays that of the feature. The peak search finds a feature on the bend of any falling cut, about a third of
the width of a central peak out (194 nm on a Lorentzian-squared central peak 0.01 Å⁻¹ wide, 90 nm at 0.02 Å⁻¹),
where the slope only steepens, as it does through a Guinier knee; a power law falling into a flat background flattens
it for good.
None of these is a length of the sample, and a cut without a maximum or such a flattening reports none: *none: no
side maximum or change of slope of the horizontal cut away from q_y = 0*, with the model fit (section 8.5) as the
next step. Analyze's numbers without a model (section 8.8) and Run Automatic Analysis report a bound instead when such a cut
rises to the end of its range (`rise_to_end`): beyond the 10-bin limit the smoothed cut falls to its lowest point, at least 4 bins past the
limit, and rises from it to the end, its highest point in the last stretch h (a quarter of the distance from the
lowest point to the end, at least 2 bins and at most 0.45 of it); the mean over that stretch lies at least 5 standard
errors and 3 % above the mean over ±h around the lowest point, each mean over at least 3 points and the last stretch
over at least half its bins (not one bin beyond a gap of the detector); a cut whose maxima name an ordered structure
gives none. A side maximum that the end of the detector cuts off lies beyond the start q_h of that stretch: *none
inside the measured range: … highest from q_h …, so 2π/q\* is at most 2π/q_h nm*; a shoulder beyond the lowest point
lies on the flank of that peak and gives way to the bound. Scattering near the edge of the detector (a window, the
flight tube) rises too, which the image shows, with a shorter sample–detector distance, or the frames in which the peak has moved inside the range, as the
next step. On invented cuts of 390 bins up to 0.0607 Å⁻¹ (a central Lorentzian plus a Gaussian peak of σ = 0.15 q*,
5 to 200 counts a bin, 200 noise draws each), a peak at q* = 0.058, 0.0596 or 0.062 Å⁻¹ gives the bound in every draw
and no broad peak; the bound held whenever it was given (peaks from 0.054 Å⁻¹ on; closer in, the broad peak is
found); a peak at 0.040 or 0.046 Å⁻¹, a cut without a peak, and 300 draws each of q⁻² into a flat background, a
Guinier plateau and an exponential decay give none.
Among maxima, and among shoulders, a feature flagged at_edge (within 1.5 widths of the end of the searched range) is
taken only when no other qualifies: where the search starts, the tail of the central peak is strong in counts but has
no position of its own. On invented film frames with a Lorentzian-squared central peak (0.01 Å⁻¹) and a correlation
peak (σ 0.004 Å⁻¹) at |q_y| = 0.030 Å⁻¹ of 0.6 times its height, the broad peak gives 21.0 nm (2π/q = 20.9 nm); at
0.025 Å⁻¹ and 0.1 times its height, which the peak search misses, 25.6 nm (25.1 nm); at 0.02 times its height the cut
has no maximum and gives a shoulder, 24.0–25.0 nm in three noise draws; without the correlation peak it gives none.
On invented cuts with a central peak of 6000 counts, a shoulder of 0.02 times its height at 0.025 Å⁻¹ is found in 20
of 20 noise draws (median 24.2 nm); one of 0.1 times its height on the steep tail at 0.015 Å⁻¹ (41.9 nm) in 14 of 20
(20 of 20 at 20 000 counts; median 40 nm); one of 0.05 times on the tail or of 0.01 at 0.025 Å⁻¹ mostly not. Central
peaks 0.01 and 0.02 Å⁻¹ wide, q⁻² and q⁻⁴ into a flat background, the form factor of spheres of R = 6 nm and a central
peak of 60 counts give no length scale.
Example (invented): q* = 0.020 Å⁻¹ gives D* = 314 Å = 31.4 nm.

**Why D\* is not called a spacing.** A side maximum of I(q_y) can come from the interparticle correlation, but the
knee of a form factor and the tail of the direct beam make a shoulder too, and with the paracrystal model of chapter 9
the fitted D differs from 2π/q* when the disorder is large. On the public GALAXI frame the search finds a feature at
|q_y| = 0.0113 Å⁻¹ (55.6 nm) on the bend of the central peak, through which the slope steepens (−0.45, −0.50, −0.64,
−0.94 from 0.010 to 0.016 Å⁻¹); no length scale is reported. BornAgain's model of the frame (section 9.10, log-normal
radii), simulated on the measured cut with its radial paracrystal of D = 53.6 nm and without any interference, scaled
to the measured counts with Poisson noise, shows no flattening either way: such a feature moves with the noise, over
43–53 nm with the paracrystal and over 38–74 nm without it (three draws each). The nearness of 55.6 nm to 53.6 nm is
chance. D* is therefore a result of its own, and the fit of section 8.5 takes no start from it. The
records keep its value under the key `spacing.distance_nm` and what it was read from under `spacing.kind` (`maximum`,
`broad_maximum` or `shoulder`). After the fit of section 8.5, a peak (`maximum` or `broad_maximum`) that the reported
solution describes without a paracrystal, converged, with χ²ᵣ ≤ 10 and no competing model, is read again as *a
maximum of the particles' own form factor, not a spacing* (`spacing.reading`: `form factor`): dilute upright cylinders
of R = 6 nm give one at 2π/q* ≈ 7.6 nm, their second lobe.

**Why D\* is usually larger than the centre distance.** For I(q) = P(q) S(q), with a correlation peak
S(q) = 1 + A exp(−(q − q_0)² / (2σ_q²)) and the local slope s = d ln P / d ln q of the form factor at q_0, the maximum
q* lies where d ln I / dq = 0:

```text
(q* − q_0) / q_0  ≈  s · ((1 + A) / A) · (σ_q / q_0)²                                        (8.4a)
```

A form factor that falls under the peak (s < 0) moves the maximum inward, so 2π/q* exceeds 2π/q_0, the more the
broader and the weaker the peak. On an invented cut (spheres of radius 0.25 D with a 20 % spread of radii,
A = 1.6, σ_q = 0.22 q_0, s = −1.53 at q_0) the maximum lies at 2π/q* = 1.125 D (11.25 nm for D = 10 nm, 20.25 nm for
18 nm), and (8.4a) gives 1.136 D. The equation is not used for a correction: A and s cannot be read from the cut
without a model (the background and the beam tail add to P, a fitted straight background takes part of its slope
away), it holds while the peak is narrower than about 0.2 q_0, and on a rising part of the form factor (s > 0) the
shift is outward. The tooltip of the in-plane length says that for particles it is often larger than their centre
distance, and the model fit (§8.5) gives D.

**Ordered films.** The same maxima — at least 10 bins from q_y = 0, without the flags spike, broad or fit_failed, each
position known to half a bin — are compared with the reflection ratios of section 6.12 (lamellae, hexagonally packed
cylinders, BCC, FCC, gyroid). When one structure explains them (the rules of 6.12, without the strength cut), the
decision `ordered structure` names it; when none explains all of them, they are judged once more with their
significance as strength (the cut of 6.12: maxima below 5 % of the strongest left out), so that a weak maximum
between the reflections — a side lobe of the particles' form factor (for cylinders of radius 0.25 a at 2.83 and
4.64 q₁₀) — does not hide the lattice; the maxima left out are named with the structure. Reflections not seen are
named by index for cylinders and lamellae (20 at 2 q₁₀, 002 at 2 q₀₀₁), by ratio for the cubic structures. The
decision gives the structure with its first spacing and its lattice length, and no particle model is fitted: Bragg reflections of
a lattice are not the form factor of particles with a short-range structure factor (section 8.5). Fit Peaks in a Window
(section 7.14) fits the reflections. A particle shape given for the run (section 8.5) fits the cut all the same. A cut
along q_y holds only in-plane spacings: standing cylinders give 1:√3:2, standing lamellae and lying cylinders 1:2:3,
lamellae parallel to the substrate none (their peaks lie along q_z). The correlation peak of particles is broader than 0.15 q and is not judged.
On a synthetic frame of standing cylinders (centre distance 30.0 nm) the structure is named from
the 1, √3 and √7 reflections, with 30.003 ± 0.067 nm. On one of radius 0.25 a, d₁₀ 25.0 nm and a weak form-factor
lobe at 4.7 q₁₀, the second judgement names it with d₁₀ = 25.035 ± 0.052 nm. On the public GALAXI frame of Ag
particles no structure is named.

**Rods or rings.** A cut along q_y gives the q_y of a maximum only. A structure arranged in the plane of the film —
domains standing on the substrate with every rotation about its normal (standing cylinders or lamellae), or a layer
of particles — scatters into rods, lines of constant q_y, and its spacing is 2π/q_y; a structure that takes every
orientation scatters into rings of constant |q|, and its spacing is 2π/|q|. The check runs for the first reflection
of an ordered structure (above) and otherwise for the side maximum of the cut when a resolved peak on it is no wider
than 0.25 q₁ (a broad hump of particles is left out: a background fitted under it takes the hump itself). It does not
run without α_i, or when the Yoneda row finds the brightest diffuse row below the horizon or above any critical angle:
the rows' q_z are then in doubt. The maximum, at q₁ on a cut at q_z,cut, lies on both the rod q_y = q₁ and the ring |q| = Q =
(q₁² + q_z,cut²)^½. In a film the ring appears more than once (the distorted-wave Born approximation): at
q_z = K_f + K_i and, from the wave reflected at the substrate, at q_z = K_f − K_i, with K_i and K_f the normal
wave-vector components of the incident and exit beams in the film. With the substrate reflecting strongly — α_i
between the critical angles of film and substrate — that second branch is about as bright, crosses q_y = q₁ again at
K_f + K_i = 3 K_i and ends at Q + 2 K_i. The rod is looked for above all of them: from Q + 2 K_i + 2w over the
largest of 0.03 Å⁻¹, 10 w and one period 2π/d of the film's fringes (at most 0.06 Å⁻¹) when Results reads the
thickness d, with w the FWHM of the resolved peak on the maximum (0.15 q₁ for a structure's reflection without
one). With
the film's critical angle set, Q, K_i and the rows' q_z are the film's, K_i = k(sin²α_i − sin²α_c)^½ and
q_z,cut = K_i + K_f averaged over the exit angles of the band's rows (K_f = 0 below α_c, where the exit wave runs along
the surface);
without it they are the vacuum ones, K_i = k sin α_i, which lie higher on the detector than the film's. Each row there
and each side of the specular rod is fitted against |q_y| (within ± 2.5 w of q₁) by weighted least squares with a
quadratic background, which takes up the slope and curvature of the smooth scattering under the rod (the particles'
form factor), and a Gaussian of FWHM w at q₁; the error of its amplitude is scaled by the fit's reduced χ² when that
exceeds 1. A row holds a single q_z, so the film's fringes and the transmission function along q_z do not enter. The
amplitudes are averaged with their weights. A rod (spacing from q_y): four standard errors or more above zero, and two
or more in at least two of three equal parts of the q_z range and on each side that has five rows; a peak in part of
the range or on one side only is a spot or a streak and leaves it not determined. No rod, to be checked against the
image — a ring or arcs (then the spacing is 2π/Q), or a rod that fades in the form factor of the film or the
particles: below two standard errors, with the rod's contrast (amplitude over the background under it, plus two
standard errors) below a quarter of the maximum's contrast in the cut's own rows; a frame too faint for that, or a
maximum that cannot be measured in the cut's rows, is not determined. In between, with fewer than five detector rows,
or on a frame that does not reach that high: not determined.
Without the film's critical angle, 2π/Q is given as a range: from the vacuum q_z of the cut (α_c = 0) to α_c equal
to the exit angle at the top of the cut's band (a band on the Yoneda band holds α_c; at most the densest material's
α_c), where K_f = 0 over the band and q_z,cut = k(sin²α_i − sin²α_c)^½; for a cut at or above α_i, the vacuum value
alone. A single value's ± joins the error of the maximum's q_y with half the spread of q_z,cut over the band's rows.
On the
synthetic frame of standing cylinders above (vacuum q_z), the run finds the rod from q_z = 0.0831 to 0.113 Å⁻¹, with an
assumed width of 0.0015 to 0.0025 Å⁻¹ alike. On a synthetic frame of a film whose hexagonal cylinders (d₁₀ 22.0 nm,
film α_c 0.10°) take every orientation, the cut shows a broad peak at q_y = 0.02156 Å⁻¹ (2π/q_y = 29.1 nm) and no
rod is found above q_z = 0.0912 Å⁻¹; the spacing 2π/Q of that maximum is given as 16.4–22.4 nm for α_c from 0 to
0.105°, and with α_c = 0.10° set as 21.8 ± 0.9 nm. On invented frames, a rod a quarter as high as the background under it gives 10–14
standard errors; a strong ring with its reflected branch, or the smooth form factor of discs alone, give none
(|z| < 2 in each of eight noise draws); a spot about three rows high and a streak on one side are not determined.
Results (section 8.8) show the verdict as the row Rod or ring, the export records it as `rod_or_ring`, and the
Methods paragraph says that the rod was followed when it was found.

**Rings indexed in |q|.** When no rod is found and the maxima name no structure in q_y, each maximum of the cut is
taken to |q| = (q_y² + q_z,cut²)^½ and the lattices of the ordered films above are tested again on those positions,
with Q₁ fitted to all reflections. A ring crosses the cut at a slant, so a maximum's width is taken to |q| as
w·q_y/|q| and the flag broad is judged on that width. With four maxima or more on a cut on the film's Yoneda band
below α_i, q_z,cut is first fitted with them: rings of radius Q₁(m_j/m₁)^½ (m_j the h² + k² + l² of reflection j)
cross the cut at one q_z,cut, so that

```
q_y,j² = Q₁² m_j/m₁ − q_z,cut²
```

and q_z,cut drops out of the differences of q_y². Each pair of the first three maxima, taken as a pair of a lattice's
six lowest reflections, gives a q_z,cut; the maxima are indexed in |q| there, Q₁² and q_z,cut² are fitted by least
squares weighted with σ(q_y²) = 2q_y·max(σ(q_y), half a bin), the covariance scaled by the reduced χ² when it exceeds
1, and the maxima are indexed again at the q_z,cut found. q_z,cut must lie between K_i with α_c at the band's exit
angle and k sin(α_i + δ), for α_i ± δ with δ = max(2σ(α_i), 0.015°) (σ of a measurement of α_i on the frame) and the
band's θ_Y = α_i + α_f fixed by its pixel row. A lattice needs four maxima matched, a cubic one six (five maxima at
random in q fall on a cubic lattice's close reflections in about 3 % of cases with q_z,cut free); the most matched,
then the fewest reflections unseen, wins, and another lattice that takes as many maxima at another q_z,cut is named
as also consistent, the row then marked to check. The rings are then determined whatever α_i and α_c are entered: the
row In-plane length gives the lattice (*rings of hexagonally packed cylinders (1:√3:2:√7 in |q|): d₁₀ = …*), its
tooltip and that of the row Rod or ring give the fitted q_z,cut, and the error of d is that of the fit. The fitted
q_z,cut is an effective value — the band's rows above α_c and the asymmetric maxima pull every q_y in, which one
q_z,cut absorbs — and is not taken as a measurement of α_c; Lattice (User Manual 5.10) draws the rings at the film's
α_c set, else at the band's exit angle, so that rings drawn away from the image's show an α_i or α_c that is off. Of
1500 sets each of four, five and six maxima at random between 0.012 and 0.09 Å⁻¹ (at least 0.004 Å⁻¹ apart), 0.7 %,
0.5 % and 1.5 % index so; read at one known q_z,cut, 1.2 %, 2.4 % and 1.0 % of such sets index four maxima or more.
With three maxima, or when no lattice fits, q_z,cut comes from α_c as follows. The error of d joins that of the fitted
Q₁ with half the change of Q₁ between q_z,cut ± half its spread over the band's rows; the record also gives how much d changes for an α_c
0.01° higher. With the film's critical angle set, q_z,cut is taken in the film at it: K_i + K_f averaged over the
band's rows, or K_i alone when the cut lies on the frame's Yoneda band and α_c within or above its rows, since the
band's maximum, at α_c where K_f = 0, makes the maxima (the spread of K_f over the rows stays in the error). The row
In-plane length then gives the lattice (*rings of hexagonally packed cylinders (1:√3:2:√7 in |q|, film αc 0.1°): d₁₀
= …*) and says that 2π/q_y of the cut's maximum is not the ring spacing; the row Rod or ring
reads *rings (every orientation)*; the Methods paragraph says how the rings were indexed. When the maxima index no
lattice at the α_c set, or α_c ≥ α_i, they are suggested as without it, and the rows say that the α_c set does not
index them (*rings of … if the film's αc is about 0.0973°, not 0.105°: check αc*); at α_c ≥ α_i the rod is also looked for
with the vacuum q_z, since no incident beam would enter such a film. Without it the lattices are
tested at α_c equal to the exit angle of the middle of the cut's band (a cut on the film's Yoneda band, whose exit
angle is α_c; absorption puts the band a little below α_c), with K_f = 0 over the band and q_z,cut = K_i, and the
error joins the spread of K_f at that α_c and of K_i over the band; the cut must hold the frame's Yoneda band and lie
below α_i and the densest material's α_c. A lattice found so is only suggested in the row Rod or ring, with the step
to set the film's critical angle; the row In-plane length then begins with *not determined* and gives d₁ of the
suggested rings at that α_c, as Run Automatic Analysis does, since 2π/q_y of the maximum is no spacing of rings; the run
lists it under Needs attention, and the Methods paragraph names the α_c the rings were read at (and, when one was set,
that they index no lattice at it). When no rod is found and the maxima index no lattice, In-plane length marks 2π/q_y
to check: without a rod it is likely no spacing of the plane of the film. q_z,cut = K_i depends on α_i as much as on
α_c. A run that reads rings as the structure fits no particle model to
the cut. On the synthetic frame of randomly oriented cylinders above, the maxima at q_y = 0.0213, 0.0456, 0.0538 and
0.0731 Å⁻¹ index as hexagonally packed cylinders, 1:√3:2:√7 in |q|, with q_z,cut fitted: d₁₀ = 22.01 ± 0.05 nm (true
22.0 nm) and q_z,cut = 0.01904 ± 0.00025 Å⁻¹, the same with α_i entered as 0.192°, 0.20° or 0.21° and with any α_c or
none (K_i at the true α_c is 0.01838 Å⁻¹). Read at q_z,cut from α_c instead, as for three maxima: with α_c = 0.10°
set, d₁₀ = 22.10 ± 0.24 nm, 0.09 nm more for an α_c 0.01° higher, and with 0.090° to 0.100° set, 22.02 to 22.10 nm; without it, at
α_c = 0.0973°, d₁₀ = 22.08 ± 0.30 nm. With 0.105° set (a PS/PMMA mixture of bulk densities) they index no lattice, the
first maximum being broad and its |q| changing most with q_z,cut, and are suggested at 0.0973°. With α_i entered as
0.192° instead of 0.20°, the band's exit angle becomes 0.105° and the maxima index no lattice so, with or without α_c.
On an invented frame of such rings with d₁₀ = 20.0 nm and α_c = 0.10°, d₁₀ = 20.00 ± 0.04 nm with q_z,cut fitted,
20.03 ± 0.12 nm at α_c.

Implementation: `src/gimap/shared/cut_spacing.py` (also for the Results tab, section 8.8),
`src/gimap/features/assistant/domain/gisaxs_cut.py`, `src/gimap/features/assistant/application/gisaxs_tools.py`,
`src/gimap/features/analyze/domain/rod_ring.py`, `src/gimap/features/analyze/application/rod_ring_check.py`

### 8.5 The model fit and how the solution is chosen

The prepared curve (section 8.3; q = 10 `abs(q_y)` in nm⁻¹) is fitted with **Predict parameters**, the network method
of Fitting (section 9.13): GIMaP's network proposes compositions and values, every solution is refined by bounded
least squares in Fitting's model (9.1), its posterior is sampled around it, and the solutions are weighted by their
posterior probability. The same function fits the cut in Batch Export's *Particle model of the horizontal cut*, in
Process with AI and the MCP tool `fit_horizontal_cut`, and on the command line (`tools/gimap_agent.py`). On one core it
takes a median of 69 s per cut when both angles are known (level 3; 200 simulated cuts, `tools/benchmarks/auto_shape.py`)
and about 25 s when they are not (level 1).

**Model and compositions.** When the geometry supplies α_i and λ and the cut is on the Yoneda band of exit angle α_f,
the automatic fit uses four-term DWBA if the session or frame metadata identifies the substrate (level 4).
Otherwise it uses the Born term at the cut's vacuum q₊ = (2π/λ)(sin α_i + sin α_f), in nm⁻¹ for λ in nm, and for
spheres also the exit-reflected path at k_i − k_f = (2π/λ)(sin α_i − sin α_f) with a free effective reflection
coefficient r (level 3, section 9.13). When either angle is unknown, it uses the effective interface at q_z = 0
(level 1).
Batch Export gives each frame its own α_i and λ and the α_f of its cut, as Send to Fitting does, and no substrate:
its frames are fitted at level 3, a frame without α_i at level 1 with a note in its row. It counts the frames whose
verdict (section 9.8) is *poor fit*, *systematic misfit* or *not converged* and draws their values apart in its
trend, since they are not measurements.
The report states the level under *Decisions*. The other model settings are Fitting's defaults: sizes Gaussian
by number, the paracrystal of section 9.5 in the LMA, the beam tail A / (1 + (q/w)²), the diffuse term of a rough
interface and a constant background (9.1).

Without a given composition (as in Run Automatic Analysis) the network chooses among one or two populations of
spheres and upright cylinders, each with or without a paracrystal (the head's four most probable of these, and its
most probable of one and of two populations). With the particle shape given (**Particle shape** in the Results step,
`--shape`, the tool's `shape`), it chooses between one population of that shape with and without a paracrystal. A
given composition (1 sphere, 2 random cylinder, 3 upright cylinder,
each population with a paracrystal: Batch Export's **Model**, the `components` of the tool) is fitted whole. Random
cylinders and three populations are fitted only then; random cylinders take far longer. The network needs no start.
The fit needs at least 8 points; a cut of more than 1000 points is merged first (section 6.9). The horizontal cut lies
at the Yoneda band, where q_z·h is small, so the height of upright cylinders is not a parameter of its fit; for such a
solution the decision *height* says so and points to the fit of both cuts (section 9.18). With the shape given as
upright cylinders, the flag that a cylinder may stand for a sphere of its radius (section 9.13) is a decision, not a
point to check.

**Scores.** For each solution, with r_i = (I_model(q_i) − I_i)/σ_i:

```text
χ²ᵣ = Σ_i r_i² / (N − k)                                                                      (8.6)
logRMSE = √( mean over I_i > 0 of ( ln(I_model,i / I_i) )² )                                      (8.7)
```

N counts the points Predict parameters fitted and k its free values (the scales included); σ is the curve's own.
Predict leaves out the points below the network's q window (q < q_max/300, section 9.13) and those without a usable
value, and every report says how many (*596 of 598 points; 2 below the network's q window*; `points` of a solution:
`fitted`, `given`, `below_window`, `unusable`). χ²ᵣ is Fitting's χ²_red (9.23) of the same solution on those points.
It is the one number shown for a solution on the Fit page, in the automatic analysis's table, report, CSV and JSON,
and in Batch Export's table.

The probability p of a solution is its composition's posterior probability times the solution's share of it
(section 9.13). The solutions are sorted by p, most probable first, and the five most probable are kept.
Probabilities are relative to the compositions tried; the single solution of a given composition shows none. A
solution's "weight" `a_j / Σ a` is a normalised amplitude, not a probability or a volume fraction.

**Values at a bound.** The least squares of Predict parameters keep every population inside the box of the network's
prior (section 9.13: R from 0.5/q_max to 5/q_min, σR/R, σh/h and σnn/D 0.02–0.5, D and h within the prior's D/2R and
h/2R ranges at the current radius, the tail's w at most q_min, the diffuse term's w_d at most 3 q_min and H 0–1). A
free shape, tail or diffuse value
within 10⁻⁴ of its range of a bound has *ended on the bound*, and the solution names it in `at_bounds` (parameter,
lower or upper bound, component). The keys `sigma_Res` and `nu_Res` are the tail's w and ν, which every text calls
Tail w and Tail ν, the names of Fitting's Model table; `shared/fit_names.py` holds the one name of every quantity
and the sentence of every flag. With Tail A = 0 the tail is absent, and its w and ν are neither listed nor flagged
(with Diffuse A = 0, the same holds for Diffuse w and H);
the same holds for the values of a population whose Scale is 0. The linear terms a_j, BG, A and A_d are solved by
non-negative least squares and are not in `at_bounds`. One at 0 is held by that limit (a background the curve would
want below zero, or an absent beam tail, so that w and ν no longer change the curve); the report names it for the
reported solution among the *Decisions* (*fit caveat*: *Background at 0, the non-negativity limit*).

**The solution the automatic analysis reports** is the most probable one, the first. The fit record keeps its index
(`chosen`), the Results tab selects it, and `fit_curve.csv` holds its curve. When the input rows match the recorded fit,
`used_in_fit` marks the points used for χ²ᵣ (1 included, 0 excluded). For these rows `I_fit` is evaluated on the fitted grid,
with NaN at excluded points. Resolution integration depends on that grid. Use the rows marked 1
with `fit_sigma` for χ²ᵣ. The report's *Decisions* give:

- *fit*: the model, the R of every population and the D of those with a paracrystal in the order of the radii
  (`R = 3.06 / 6.02 nm, D = 49.4 / – nm`), χ²ᵣ and the probability;
- *fit intervals*: the refined R, h and D of every population, each followed by its 68 % interval
  (`R (1) 3.17 [3.04, 3.26] nm`), from the posterior sampled around the solution, or the least-squares errors when the
  sampling did not converge (section 8.6, *uncertainties*);
- the notes of the fit: the flags of section 9.13 as sentences, one per kind, with those about the background, the
  beam tail and the resolution in one line after those about the particles;
- *fit caveat*: its values at a bound.

Further rules of the report (`gisaxs_choice.py`):

- If another composition has probability or BIC weight ≥ 0.2, *Needs attention* (**model**) lists the reported
  composition and each such alternative with its composition probability or BIC weight. Each composition is represented
  by its most probable solution, and the report marks representatives whose D is within 15 % of D* (section 8.4).
  For a model with several solutions, the fit decision gives both the model's total weight and the reported solution's weight.
  The same point gives the range of R of the main population over the probable models. The main population of a
  solution is the one with the largest share of the model's intensity over the fitted points,
  s_p = ⟨I_p(q_j)/I(q_j)⟩_j, I the whole model with its background and other terms. Its R is taken from every
  solution of probability or BIC weight ≥ 0.05 whose main R is off its bounds, poor fits left out unless all are,
  and the range min–max is given, with the number of models and their summed weight, when these solutions are of
  two or more models and the range exceeds both 2 % of the reported R and the half-width of its 68 % interval. Each
  model counts once, with its composition weight (else the sum of its solutions' weights): the reported solution for
  its own model, the most probable solution for another; the reported R must be among the values compared. The R row
  of the Results overview carries the same range, and its D row the range of D found the same way. s_p is also the share of the intensity the overview gives a
  population and the share below which (1 %) a population is left out of the comparisons below; a record without
  s_p uses the normalised amplitude a_p/Σa.
- Another solution of the reported composition is compared with the reported one on the refined R, h and D of each
  population when the curve does not strongly reject it: its BIC at its own optimum (with the model error σ_m of
  section 9.13) is at most 6 above that of the reported solution, or its weight is at least e⁻³ ≈ 0.05 of the reported
  solution's weight and its BIC at most 10 above. A BIC difference up to 6 is not strong evidence against a model
  (Kass & Raftery, 1995). The weight alone does not decide: with few effective posterior samples a mode that fits as
  well can receive a small share. A record without these weights compares the solutions with weight ≥ 0.2. When the 68 % intervals of every applicable value overlap, the two starts
  ended in one mode, and the fit decision records this. When the intervals of a value do not overlap or an interval is
  missing, *Needs attention* (**values**) names the parameter and shows the estimates and the available intervals.
  A population with less than 1 % of the intensity in both solutions is left out: a share this small hardly
  constrains its values.
- A value of a population of the reported solution at a bound: *Needs attention* (**fit**) says that the curve does
  not determine it. Values of the whole curve at a bound (background, beam tail, resolution, diffuse term) are a
  *fit caveat* under *Decisions*.
- When another composition has p ≥ 0.2, when another solution of the reported model places a value elsewhere, or
  with `cyl_sphere`, the point to check asks for the particle shape (option `particle_shape`, `--shape`), unless it
  was given (`cyl_sphere` is then a *fit caveat*: the shape given settles it). One cut of a broad size distribution often fits several compositions, and a shape known from the sample
  removes that choice.
- A sphere or random-cylinder radius flagged `qzR_cov` (level 3, q₊R above 1.7, section 9.13) is *not determined*
  when the network chose the composition: other fits of such a cut often place it elsewhere. With the shape given,
  the Results tab gives the radius to two digits with *within about 23 %*: on the 200 DWBA cuts on Si of
  `tools/benchmarks/posterior_dwba_pairs.json` (`si_tp_new`: level 3, the true composition given), 9 of 10 sphere
  radii lay within 17 %, 21 % and 23 % of the truth at q₊R 1.7–2.3, 2.3–3.5 and above (median errors 4.0 %, 6.7 %
  and 7.0 %), while their 68 % intervals held the truth in 36 %, 48 % and 53 %. A 68 % interval wider than ±23 % of
  the radius is the larger error, and the row gives it instead (*68 % interval 3.0–10.4 nm*). Fit details and the
  report give such a radius the same way: the Methods paragraph *R = 5.6 nm (within about 23 %: 9 in 10 fits of
  simulated cuts like this)*, the posterior table and *fit intervals* without its interval or median. The flag's sentence is a
  *fit caveat* under *Decisions*; a radius that is *not determined* is also a point to check under *Needs attention*
  (**values**), which asks for the particle shape (below level 3, with the shape given, for a fit at level 3 in
  Fitting). A radius flagged `qzR_fail` is *not determined* too. The report says these radii, and the D of their
  populations, as the Results tab does: its Methods paragraph gives *not determined (this fit … nm; …)* with the
  flag's reason, and its tables and *fit intervals* give no interval for them. In Fitting the flags stay notes on an
  approximate interval.
- D ≥ 250 nm in the reported solution: there is no interparticle correlation in the q range, and the curve does not
  determine D.
- On the Results tab, the D of a population whose R is not determined (competing values of the same model, a bound,
  or an undetermined flag) is *not determined*: with the form factor unknown, the curve does not separate it from the
  structure factor. A D whose σnn/D is at its upper bound (0.5) is *not determined* too: at that disorder
  p = exp(−2π² (σnn/D)²) ≈ 0.007 at q = 2π/D in (9.12), and S(q) has no peak left to place D. While a population's
  R is not determined, the model row is tentative, as when another model is probable.
- An upright cylinder with the flag `cyl_sphere` (fitted q₊R above 2, section 9.13) makes the model row tentative,
  and its R row says that it may stand for spheres of a similar radius; the value stays. On 200 cuts simulated with
  the four-term DWBA on Si (one or two populations of spheres or upright cylinders with a paracrystal;
  `tools/benchmarks/auto_shape.py`), the automatic analysis at level 3 reported such a cylinder for 135: the families
  were right in 37 and every R within 15 % of the truth in 90 (median of the largest R error 10 %). In the other 65
  the families were right in 47 and every R within 15 % in 49 (median 5.0 %). Over all 200 cuts the families were
  right in 84 and every R within 15 % in 139, against 66 and 118 at level 2.
- The reported solution is tested as Fitting tests a fit (section 9.8), on the points it fitted with the σ of the
  cut: with χ²ᵣ > 10, or with the windowed residual s > 1, it is a **poor fit** (*Needs attention*, **fit**). With
  χ²ᵣ > 10 none of the compositions tried describes the cut, and its R and D are not measurements; with s > 1 alone
  the model leaves out something the curve shows, and the residuals are to be checked before R and D are quoted.
  A poor fit (χ²ᵣ > 10) and a fit that did not converge give no measurement: the report gives their values without
  intervals (*fit intervals: none*) and the Methods paragraph of Fitting without errors. With 0 < ε ≤ 1 % the
  deviations are the precision of the data and the Decisions say so (fit caveat) instead. Fitting uses the same
  limit of χ²ᵣ for the poor fits of a series (User Manual, section 6.5).

The table and *Needs attention* use the same fit record. Where a 68 % interval is available, its half-width sets the decimal place for R, h and D. **Save Fit Table…** writes one line per
population of each solution: rank, model, χ²ᵣ (`chi2`; a `#` line gives the fitted points), probability, log RMSE, the parameters (nm; the spreads relative), the
68 % intervals of R, h and D, `at_bounds` (`name:upper` or `name:lower`), `chosen`, `fit_quality` (*poor*,
*unconverged*, *systematic*, *precise* or empty, as above) and `not_determined` (the values the curve does not
determine).

**GALAXI.** On the public GALAXI frame (α_i = 0.463°, `galaxi_bornagain.poni`; the worked example of User Manual
section 10.7) Predict parameters at level 3 finds several solutions that fit about equally well; which of them come
first, and whether the compositions are weighed by evidence or by BIC, depends on the computer (User Manual,
chapter 13; stability below). On a Mac with Apple silicon the leading model (probability 0.86) is an upright cylinder
with a negligible share of the intensity plus spheres with a paracrystal; its three solutions put the spheres at
R 25.0–26.1 nm with D 380–720 nm and χ²ᵣ 1.007–1.047. The second model, a sphere with a paracrystal plus a sphere
(0.14), puts the two populations at R 2.7 and 5.3 nm (χ²ᵣ 1.114). The interval of the 26 nm radius is not calibrated
at its q₊R (`qzR_cov`): the Results tab gives this R and its D as *not determined*, and *Needs attention* asks for the
particle shape (**values**). The curve does not decide the sphere radius. Two populations can describe the cut's broad log-normal sizes and its low-q rise. The sample's particles are spheres (BornAgain's model, section 9.10); a fit with a sphere in Model and the
particles of Model as the composition describes them (section 9.13). The choice of model is the user's: the automatic
analysis describes the cut and gives Fitting a start.

**Stability on GALAXI.** The automatic analysis of the same frame was repeated 16 times at level 3: α_i from 0.455 to
0.471° (the frame's own estimate is 0.4615 ± 0.0042°), the cut limited to |q| ≤ 0.20 or 0.15 Å⁻¹, the cut rebinned to
about 100 log-spaced points, and four seeds of the network, each run on one thread. The cut gives no length scale
2π/q* in any run (section 8.4). The population that scatters most is a sphere population in every run. Its R is 5.3–6.6 nm in 7 runs
(the frame's model has spheres of R = 5.75 nm with a broad log-normal spread, section 9.10), 7.4–9.4 nm in 5 and
17–52 nm in 4; which solution comes first changes with α_i changed by 0.3 % and with another seed, and the Results tab gives this R as *not determined* in every run. Where that population has a paracrystal
(3 runs), its D, 268–616 nm against the model's 53.6 nm, is *not determined* as well (rule above). In two runs a
second sphere population of R 2.7 nm with D 17 nm takes 34–38 % of the intensity and is shown with its values: two
populations can describe one broad size distribution, which is why the model row is tentative in every run. A
population with less than 1 % of the intensity is shown as negligible, without R or D. One sphere population with a
paracrystal fits the cut with χ²ᵣ 1.17 (R 5.6 nm, σR/R 0.49; σnn/D at its upper bound).

Implementation: `create_curve_fit()` in `src/gimap/features/fitting/bootstrap.py` (Predict parameters as a function:
`domain/posterior/refine.py`, the rows of `infrastructure/adapters/posterior_job.py`), the choice and its texts in
`src/gimap/features/assistant/application/gisaxs_choice.py` and `gisaxs_procedure.py`, forward model `cut_model`
(`src/gimap/features/fitting/domain/cut_model/`)

### 8.6 What the GISAXS analysis does not model

- At level 3 (section 8.5) the fit uses a single vacuum q₊ and k_i − k_f for the Yoneda band. The exit-reflected path
  of spheres has a free effective r in place of the substrate's reflection coefficient; the reflected paths of
  cylinders, refraction and the change of the Yoneda enhancement across the band are left out.
- The beam tail and the diffuse term are added to the particle terms; the particle terms are not convolved with the
  beam's Lorentzian wings.
- The Yoneda row is found without αc, and the beam-centre row is not refined (sections 8.1, 8.2).

Like the GIWAXS report (section 7.9), the GISAXS report's *Decisions* always say what its numbers are:

- *q*: kinematic, no refraction correction. Near the critical angle refraction mostly shifts q_z, most of all on the
  Yoneda band (α_f ≈ α_c), by about k sin α_i; the line gives that number for the frame (`2π/λ · sin α_i`; 0.0379 Å⁻¹
  for the public GALAXI frame at α_i = 0.463°, λ = 1.34 Å). q_y and 2π/q* barely change. With the film's critical
  angle given (section 2.6) it reads *q_z corrected for refraction in the film (αc = …)*;
- *uncertainties*: statistical only, from the σ of the cut's points (which normalise χ²ᵣ) with the error model of the
  frame (Poisson counting statistics, or the pixel scatter of each bin). The geometry and refraction are not included.
  The 68 % intervals of R, h and D (*fit intervals*, section 8.5) are those of the posterior within the model given
  these σ; the choice of model is not in them. A run that fits no model (an ordered structure or rings) says that the
  ± of the maxima's positions and of the lattice follow from these σ, and that the film's α_c is not included.

### 8.7 The specular reflection in the horizontal cut

On the vacuum side the reflected beam leaves the sample at α_f = α_i in the plane of incidence (q_y = 0), whatever
the film's critical angle; on the detector it lies at `row_specular` of (2.16) (with a sample roll ψ, at the rolled
point of section 2.3). With α_i close to α_c — a common choice, for the strongest Yoneda band — it lies inside the
Yoneda band, and the horizontal cut holds it at q_y = 0 unless a beam stop covers it. That peak is the reflected beam,
not lateral structure.

Analyze says so when all of the following hold:

- the calculated point (q_y = 0, α_f = α_i, in vacuum) lies on the detector and within the rows of the horizontal
  cut, widened by 2 rows on each side (a bright spot spills over the band's edges);
- at least 20 % of the pixels within 3 px of it are not masked (a beam stop over half of the spot still lets most of
  it into the cut);
- the peak of the cut stands out of the diffuse scattering. In pixels' worth of q_y (k p / D per pixel), with both
  sides together: the peak P is the second-largest value within 3 of q_y = 0 (one hot bin is no spot); m₁ and m₂
  are the medians between 12 and 20 and between 20 and 36 (each with at least 3 points, both above zero). The local
  power-law slope s = ln(m₁/m₂) / ln(28/16), kept between 0 and 4, carries m₁ in to 4: I_base = m₁ · (16/4)^s. The
  note needs P ≥ 5 · I_base.

  Smooth diffuse scattering (Guinier, Lorentzian, Porod) is concave in log I against log |q_y|, so I_base bounds it
  from above: a cut that falls as (1 + (q_y/q₀)²)⁻² with q₀ eight pixels' worth — some fifty-fold from q_y = 0 to the
  side bands — gives no note. The reflected beam, a spot a few pixels wide, leaves m₁ ≈ m₂ and stands far above m₁.

**Mask it** adds an ellipse about the calculated point to the user mask. It starts from the brightest unmasked pixel
within 4 px of the point and follows that pixel's row and column while the pixels stay above max(2 · m₁, 5 % of that
pixel), crossing at most 2 masked pixels (a dead pixel or a narrow gap, not a beam stop). The half-axes are the
farthest such pixel on either side of the point, plus one pixel, kept between 3 and 20 px. A mask holds for every
frame: in a run at several α_i it covers the spot of one angle only.

In a Series map of the horizontal cut every row records whether its cut held the reflection (α_i and the detector
row). The finished map names those frames and their α_i, its exports record them, and an odd frame among them says
so. In an α_i scan the reflection passes through a held cut where α_i equals the cut's exit angle: a stage boundary
there may be the beam crossing the cut.

Limits. An ordered film with a Bragg rod at q_y = 0 (lamellae parallel to the substrate) also scatters at q_y = 0 at
that exit angle; the note says that the peak includes the reflected beam, not that it is only the beam. A wrong α_i
moves the calculated point; α_i measured from the specular spot itself (section 2.3) agrees with it.

Implementation: `src/gimap/features/analyze/domain/specular_cut.py`

### 8.8 Numbers of the cuts without a model

On a GISAXS frame Analyze's Results tab opens with three numbers of the cuts that need no particle model, computed
again with every reduction.

**Thickness or height d⊥ from fringes of the vertical cut.** At a fixed α_i, a film whose interfaces are correlated
(conformal roughness) and a layer of upright objects of one height both modulate the vertical cut with extrema evenly
spaced in the exit part of the wavevector inside the film:

```text
k′_z = k √(sin²α_f − sin²α_c),        Δk′_z = 2π / d⊥   (from a maximum to the next)            (8.8)
```

The incident part is the same for every point of the cut, so one period holds d⊥ once, not twice as the fringes of a
reflectivity curve. Each point's α_f follows from its q_z: sin α_f = q_z/k − sin α_i in vacuum, or (2.18) inverted
when q_z is the one inside the film.

- *Window.* α_f ≥ max(2 α_c, α_Y + 0.1°), with α_Y the exit angle of the Yoneda band (section 8.1): closer to α_c the
  transmission function moves the extrema. The window ends where the median of I/σ over 15 points falls to 3. Gaps of
  more than three median steps (between detector modules) split it into stretches; each stretch of at least 20 points
  is analysed alone as below; of those that give d⊥ the one with the most extrema is used (among equal counts the
  smaller error), and when none does, the longest one says why. The fringes fade with α_f, so the longest stretch,
  often the module farthest out, can hold the fewest.
- *Period.* ln I is resampled on a uniform k′_z grid (the median step δk) and a cubic in ln k′_z is subtracted. The power
  spectrum of the rest (Hann window, zero padding), over d from 6π/ΔK (three periods in a window ΔK wide) to π/(2δk)
  (four points a period), must peak above log₂(N/0.01) times its median power away from the peak, N the number of
  independent frequencies: counting noise alone passes in about 1 % of cuts.
- *Extrema.* The cubic is fitted again together with a sinusoid of that period, so that it takes none of the fringes.
  The rest, smoothed by a quadratic Savitzky–Golay filter over a quarter period, gives alternating maxima and minima,
  each refined by the parabola through three points; each must differ from its neighbours by three combined standard
  errors (those of ln I through the filter). The longest run of such extrema is kept: at least three maxima and three
  minima.
- *Line.* With orders m = 0, ½, 1, … a straight line k′_z = a + b·m gives d⊥ = 2π/b. Its standard error combines that of
  the slope (from the scatter about the line, at least δk/√12 per extremum) with half the difference between d⊥ of the
  lower and of the upper half of the extrema, fitted alone: a spacing that changes along the cut (objects of several
  heights) is not seen in the scatter about one line. The extrema must lie within 0.15 periods (RMS) of the line, and
  d⊥ within 25 % of the power spectrum's. With five fringes or fewer, the two halves' d⊥ must also agree within 20 %
  of d⊥: a few maxima that happen to stand almost evenly, as where the vertical cut crosses the rings of a structure of
  every orientation, are not fringes of one thickness. When the maxima of the horizontal cut index rings (section 8.4),
  the vertical cut's maxima are compared with where it crosses them, at k′_z = (Q_j² − q_y²)^½ ∓ K_i for each ring Q_j
  seen, at the middle q_y of the cut and K_i at the rings' α_c (the fitted q_z,cut when section 8.4 fits it): when
  half of them or more lie within 0.15 of a fringe
  period (at most 0.1 Q₁) of a crossing, on two crossings or more, and maxima placed at random would hit as many with
  a chance of 5 % or less, given the share of the cut the crossings take up, no thickness is given and the row names
  the rings. When no rod is found but the maxima index no lattice, the rings seen are the maxima's |q| from the cut's
  first reflection on, at the q_z,cut and α_c section 8.4 takes. Fringes not shown to be such crossings keep their
  thickness, marked to check, since the vertical cut crosses those rings anyway. On the synthetic frame of randomly
  oriented cylinders (section 8.4) the four maxima of the vertical cut are such crossings; with α_i entered 0.008° low
  and α_c = 0.105° set they are not shown to be, and the 73 nm they give is marked to check.

The ± comes from the fringe positions alone, not from the α_c given. The row therefore names the α_c it was read
with and says how much d⊥ falls for an α_c 0.01° higher (the line fitted again with it); on the synthetic cuts below that is about 0.25 % of d⊥, several
times the ± at good counts.

Without the film's α_c, d⊥ is fitted at α_c = 0, the upper end, and at α_c,hi = min(α_Y, 0.25° × λ/Å), the lower end
(the largest critical angle of common films, section 2.6): d⊥ falls as the α_c assumed rises, by some 15 % at most
when the window starts at 2 α_c. The row gives the range and asks for the film's α_c (**Refraction in the film, αc**).

On synthetic cuts — fringes of visibility 0.3–0.6 under the Fresnel transmission function and a q⁻³ decay, Poisson
counts, λ = 1 Å, α_i = 0.30°, α_c = 0.15°, 0.0035° a row — films of 20, 50 and 120 nm come out within 2 % and three
standard errors with 2 × 10⁴ counts at the first row, and within three standard errors with 500–2000 counts; without α_c the
range, with the errors of its ends, holds the thickness. The band that sets α_c,hi lies slightly below α_c
(absorption), so d⊥ can lie just under the lower end (by up to 0.2 % in these cuts, within its error), and further when the brightest band is that of a substrate with a smaller α_c than the film's: then give the film's α_c; and without
the refraction correction the extrema are not evenly spaced in k′_z, so the errors of the two ends are several times
the error of one value. A detector frame of the same model (0.4° incidence, 4.2 m), reduced as Analyze reduces it
and with α_c set under **Refraction in the film**, gives 40.0 and 200.0 nm within 0.5 %. Without fringes, with fewer than three periods (4 nm), fewer than four rows a period
(500 nm) or fringes washed out by a resolution of 0.02° (120 nm) the row gives no value. Spheres of one radius give
the height 2R (20.0 nm for R = 10 nm with a 5 % spread); a 20 % spread of radii moves the minima, and the error widens
with the halves' difference.

Limits. A film without correlated roughness shows no fringes, and the row says *none*. The Bragg sheets of a
multilayer or of lamellae parallel to the substrate hold several periods, not one thickness. Particles of one height on
a film give two periods; the one of the strongest peak in the power spectrum is taken.

**In-plane length 2π/q\*.** The rule of section 8.4 on the horizontal cut, with the halves of section 8.3; an ordered
film names its structure. Run Automatic Analysis and the Results tab share it. A resolved maximum is given with the ±
of its fitted position (σ(q_0) of (7.12), as a length by (7.15)); a broad peak and a shoulder are marked ≈, without
±. Without a maximum or a flattening of the slope the row reads *none* and names the model fit as the next step.

**Yoneda band.** Its exit angle α_Y (section 8.1), ± half a row as an angle (or the band's own error when it was found
as an isolated peak). It is the critical angle of the film or substrate that makes the band only when α_i is right.
Measured on the frame from the specular reflection or the sample horizon (section 2.3), α_i holds without α_c, and the
row gives

```text
α_c = α_Y,        ρ_e = π sin²α_c / (r_e λ²),        σ_ρ / ρ_e = 2 σ_α / α_c                     (8.9)
```

with r_e = 2.818 × 10⁻⁵ Å and σ_α the half row combined with the error of α_i. An α_i measured from the band itself
assumed an α_c and cannot give it back, and a typed α_i counts only when that measurement on the frame agrees with it
within 3σ (the tooltip then gives both values): otherwise the row gives the exit angle and asks for the measurement. A brightest row at or below the sample horizon (α_Y ≤ 0) cannot be a Yoneda band where α_i and
the beam centre place the horizon: one of them is likely off, and the row says so and asks to check them. A brightest
row within one row of an end of the search window (α_f = 1.5° or the top of the frame) is no band either: the intensity
still rises there, and the row says that none lies inside and gives no α_c or ρ_e. Nor is a brightest row above
0.44° per Å of wavelength (0.59° at λ = 1.34 Å): no material has a larger critical angle, since osmium, the densest
solid (5.4 e⁻/Å³), gives 0.40° per Å by (8.9), and the bound keeps a tenth to spare. Such a row comes from a beam centre
or α_i that is off, most often a centre whose y was counted from the bottom edge of the image, or from a Bragg or
form-factor maximum brighter than the band; the row says so and gives no α_c or ρ_e, and Run Automatic Analysis lists
the beam centre to check. When that row is the row of the specular spot found on the frame (within two rows, or the
spot's own error if larger), the row says so and gives the α_i the spot implies against the α_i in use. When the two
agree within 3σ, the reflected beam outshines the band at this α_i and neither α_i nor the centre is called off: the
band lies below the bound above, and the row asks to drag the cut down to it. Otherwise α_i or the centre is the
likely cause. The horizontal cut stays at that row until the centre is corrected or the band is moved by
hand. Absorption moves the maximum of the band slightly below α_c and the angular resolution
slightly above, so α_c is called apparent. Example (invented): α_Y = 0.180° at λ = 1 Å gives ρ_e = 1.10 e⁻/Å³.
The row compares ρ_e with Si, SiO₂ and plate glass at the frame's energy (section 2.3) within 2σ: below all three, a
layer on the substrate makes the band (a film, or particles with voids between them), and the row gives that layer's
δ = sin²α_c / 2 with twice the relative error of α_c, the δ a porous or less dense film needs in Fitting (**Top layer
▸ Typed δ, β**) where the table's bulk densities do not hold (a polymer substrate such as Kapton lies there too);
between them, the substrate makes it, unless 2σ exceeds 10 % of ρ_e, when the row says the density is too uncertain to
tell a layer from the substrate (a polymer or porous layer is only some tens of percent less dense); above all three, a
denser substrate (sapphire, a metal), or α_i or the beam centre is off. Without an error of α_c the row gives no
reading.
With a second band (section 6.7) the row gives its exit angle too, and with α_i measured on the frame its α_c and ρ_e
by (8.9), with the same σ_α: a film and its substrate.
A film's critical angle set for refraction (section 2.6) more than max(0.03°, 3 (σ_Y² + σ_αi²)^½) above every band,
with σ_αi the error of an α_i measured on the frame (0 otherwise), makes the row ask to check the film's material and
density, or the energy: absorption puts the band a little below α_c, and α_i is seldom known better than 0.01°, so a
smaller excess is no sign of a wrong α_c. A band from a substrate less dense than the film lies below the film's α_c
too, which the row names. Not when α_i was taken from the band itself. An α_c at or above α_i is questioned whatever the
band, since no incident beam would enter such a film (an evanescent wave only).

**Save…** writes the rows as `<stem>_model_free.csv` with the record of each (window, extrema, both ends of a range,
the line) and the analysis record beside it. Batch Export ▸ **Numbers without a model** applies the same rules to
every frame of a series, each on its own cuts, one row per frame; a band at or below the horizon gives no exit angle
there, and the note says why.

Implementation: `src/gimap/features/analyze/domain/film_fringes.py`,
`src/gimap/features/analyze/application/gisaxs_model_free.py`, `src/gimap/shared/cut_spacing.py`,
`src/gimap/features/analyze/application/batch_gisaxs_numbers.py`

### 8.9 Lattice of an ordered film

**Analyze ▸ Lattice** (the **Lattice** button of the image toolbar on a GISAXS frame) draws where the reflections of an
ordered structure in the film appear: block-copolymer and surfactant-templated films, nanoparticle superlattices. It
gives positions only. The intensities depend on the form factor of the domains and are not computed, so a reflection
can be missing where the form factor has a minimum. The method is that of GIXSGUI (Jiang, 2015; see also Hexemer &
Müller-Buschbaum, 2015).

*Start.* At its first opening, when Results indexed rings on the frame (8.4, *Rings indexed in |q|*), the window
starts on those rings: their structure in every orientation, d₁ = 2π/q₁ in |q| and the α_c they were indexed at (the
cut's exit angle when the film's α_c is not set, which the window then says), and a window still on them follows
when Results indexes them again (the film's α_c set). Otherwise, when the horizontal cut of
the frame names hexagonal cylinders or lamellae (8.4), the window starts on standing cylinders or standing lamellae
with d₁ = 2π/q₁ of the cut: a horizontal cut holds the
reflections normal to the surface, which for these two structures are those of the standing orientation. A cubic
structure in that cut is not used, since which of its reflections lie in the plane depends on the plane parallel to
the substrate, which the cut does not tell. A cut that names no structure but has a resolved maximum gives
d₁ = 2π/q* of it (8.4), and nothing is drawn until a structure is chosen: the reflections of a structure the frame
does not name would look like a finding.

**Structures.** Six orientations, each with fibre texture: the plane named lies parallel to the substrate and the
domains take every rotation about the surface normal, so each reflection is a ring about the normal and appears at
+q_∥ and −q_∥. With q₁ = 2π/d₁ and d₁ the first spacing typed:

| Structure | Reflections | d₁ is | Lattice length |
|---|---|---|---|
| Lamellae parallel to the substrate | Bragg sheets at q_z = n q₁ | the period | d₁ |
| Lamellae standing on the substrate | Bragg rods at q_∥ = n q₁ | the period | d₁ |
| Cylinders standing on the substrate | rods at q_∥ = q₁ √(h² + hk + k²) | d₁₀ | a = 2 d₁ / √3 |
| Cylinders lying in the plane, (10) parallel | spots at q_∥ = \|k\| (√3/2) q₁, q_z = (h + k/2) q₁ | d₁₀ | a = 2 d₁ / √3 |
| Spheres, BCC, (110) parallel | spots, h + k + l even | d₁₁₀ | a = √2 d₁ |
| Spheres, FCC, (111) parallel | spots, h, k, l all even or all odd | d₁₁₁ | a = √3 d₁ |

For the cubic lattices a reflection **G** = (2π/a)(h, k, l) lies at

```text
q_z = G · n / s,     q_∥ = | G − (G · n) n |,     n = (1, 1, 0)/√2 (BCC)  or  (1, 1, 1)/√3 (FCC)           (8.10)
```

and the lying cylinders likewise have q_z divided by s. s is **Spacing normal ÷ in plane** (default 1): a film that
shrank normal to the substrate on drying or calcination has s < 1, and its spots move up in q_z while q_∥ stays. d₁
is then the spacing before the film shrank; the spacing normal to the substrate, s d₁, is shown next to s.
Reflections at the same (q_∥, q_z) are one spot, labelled by the index with the most non-negative entries. Spots and
Bragg sheets with −k_z,i < q_z < 0 in the film are listed too and seen in R only: this is the +q_z reflection
scattered downwards and then reflected by the substrate. Up to 80 reflections are listed, the lowest |q| first, out
to 1.5 times the largest |q| of the frame.

**Every orientation (rings).** Domains of every orientation give each reflection as a ring of radius
|q| = q₁ (m / m₁)^½ in the film, with m the n², h² + hk + k² or h² + k² + l² of the lattice's allowed reflections
(8.4, the double gyroid's included), labelled by its index (for a cubic lattice the allowed hkl with the smallest
largest entry). A point of the ring leaves the film where its exit wave has k_z,f ≥ 0 by (7.38):

```text
(q_∥, q_z) = |q| (cos θ, sin θ),        T: k_z,f = q_z − k_z,i,        R: k_z,f = q_z + k_z,i
```

T is the cap above q_z = k_z,i and R the ring above q_z = −k_z,i; for |q| < k_z,i only R is seen, as a closed loop.
Both branches end on the Yoneda line (k_z,f = 0, α_f = α_c) at |q_∥| = (|q|² − k_z,i²)^½, and R reaches |q_∥| = |q|
where k_z,f = k_z,i. Each point is projected through its vacuum exit angle, as the spots are. On a map corrected with
the film's α_c, T is the circle q_y² + q′_z² = |q|² and R the same circle 2 k_z,i higher. T is drawn solid and R
dashed, each labelled at its top; the table gives the top of each ring (q_∥ = 0, q_z = |q|) and where T and R put it.
A ring is marked on each cut where a branch crosses the middle of the cut's band; a horizontal band on the Yoneda line
(rows below α_c count, on a map refracted with α_c, as α_f = α_c) is marked where both branches end. On a frame,
absorption (β > 0) spreads the ends of the branches a little below α_c. Refine from the Frame does not apply; the
spacing of rings comes from Results (8.4).

**Refraction and the two channels.** Each spot and each Bragg sheet leaves the film in the two channels of section
7.10, with (7.38)–(7.40): T, scattered from the incident wave, and R, scattered from the wave the substrate reflected,
about 2 k_z,i higher in q_z. α_c is the film's: the one typed in the window, else that of **Mask & corrections ▸
Refraction in the film**, else 0, which the window then names (no refraction). When α_i ≤ α_c the incident wave does
not enter the film (k_z,i = 0) and T and R coincide; the window says so. An in-plane reflection (q_z = 0) then
leaves at α_f = α_c; above α_c it appears in R only, at α_f = α_i (in T, k_z,f = −k_z,i < 0). In a thin film the
spots are stretched along q_z, and an in-plane one often shows most on the Yoneda band. A Bragg rod is a line along
q_z at its q_∥ and has no channels. The positions are drawn on the detector image and on the q_y–q_z map, where the
map's own refraction correction applies as in 7.10 (on a corrected map with the same α_c, T falls on the film's q_z);
the table lists every reflection that leaves the film in a channel drawn, and the reflections drawn are in the
image's exported figure. Filled markers are T, hollow ones R.

The detector does not reach in-plane q below k |cos α_f − cos α_i| near q_y = 0 (the missing wedge): 8.6 × 10⁻⁵
Å⁻¹ at α_f = 0.5°, 8.0 × 10⁻⁴ Å⁻¹ at 1° and 3.7 × 10⁻³ Å⁻¹ at 2° (λ = 1 Å, α_i = 0.4°). A spot inside it, such as
110 of BCC or 111 of FCC on the specular rod, is drawn at q_y = 0, the nearest point the detector reaches, and listed;
its tooltip gives how far inside the wedge it lies, to compare with the width of the spots on the frame.

On I(q_y) a mark stands at each rod and at each column of spots (one q_∥), labelled by its spot nearest the
horizontal cut, since a thin film stretches its spots along q_z. On I(q_z) a mark stands at each sheet and at the spots
of the columns the vertical cut takes in: those whose q_∥ lies within 0.05 q₁ of the q_y range of the cut (about the
half-width of a spot of a film of ten or more periods), so that a cut placed on or grazing a column takes in its
spots while the neighbouring columns stay apart.
Reflections at the same place share a mark. On the image a reflection is labelled once (its T spot when T is drawn,
else its R spot), labels at the same spot are joined, and a label that would overlap another on its row, or lie less
than a line's height above or below one it would overlap (the tops of rings stand in one column), is left out;
the tooltip and the table still name the spot.

Hand check (tested): λ = 1 Å, α_i = 0.4°, α_c = 0.16°, lamellae parallel to the substrate with a period of 15 nm:
k_z,i = 0.040202 Å⁻¹, and the first order at q_z = 0.041888 Å⁻¹ appears on the kinematic map at 0.061491 Å⁻¹
(α_f = 0.1607°) in T and at 0.127809 Å⁻¹ (α_f = 0.7655°) in R. Without refraction (α_c = 0) its T lies below the
horizon, since q_z < k sin α_i.

**Refine from the Frame** fits d₁, s and, when asked, α_c of the film to the positions of the spots on the frame
(lying cylinders, BCC, FCC). A spot's position follows from the start values by scaling, q_∥ ∝ 1/d₁ and the film's
q_z ∝ 1/(s d₁), then refraction and its channel as above.

1. *Search.* q_∥ and q_z together, and q_z alone, are scaled by up to ±15 % of the start in steps of 0.25 %. Each step
   scores the mean of log(1 + c) at its T spots plus that at its R spots, at most the T one, where c is the frame
   smoothed over 2 pixels minus its mean over 17 × 17 pixels, in units of the pixel-to-pixel noise. Capping R at T
   keeps the R spots of one spacing from standing in for the T spots of another: a step scores only where its T spots
   lie on spots of the frame (above the critical angle |r_i| < |t_i|, so an R spot is seldom the brighter). A best
   step on the edge of the range is not taken.
2. *Channels.* A channel is used when log(1 + c) at its lowest spots (the twelve lowest reflections, 4 pixels or
   more from a spot of the other channel) averages 0.8 or more and at least 0.3 of the other channel's; noise alone
   gives about 0.3. R fades where the substrate reflects little (α_i well above its α_c); where the R spots fall on T
   spots they cannot be judged and T alone is used. The window says which.
3. *Matching.* Each spot drawn is looked for within 0.4 × the distance to the nearest other spot drawn, T or R (at
   most 25 pixels; not at all below 2), in the first round among the six lowest reflections only. A maximum of the
   frame smoothed over one pixel counts when it lies inside that circle, stands 5 noise levels above the ring around
   it and 3 above the frame on its left and right at its height, which a band along q_y (the Yoneda band, a Bragg
   sheet) does not; for photon counts the noise at the maximum is at least √N of its N counts. Its position is the
   centroid of the 5 × 5 pixels around it above the higher of the ring and the edge of those pixels, so that a
   sloping background does not pull it. Two spots on one maximum are both left out. Spots on the specular rod
   (q_∥ = 0), where the specular beam and its fringes lie, are not used; spots with q_z = 0 in the film (T on the
   Yoneda band, drawn out along it) give their side position only.
4. *Fit.* Least squares in pixels; a spot farther from the fit than 4 robust standard deviations of the residuals
   (and 1 pixel) is left out and the fit repeated, and the spots are matched again around the new positions until
   the same ones are found; what the spots left can fix (s needs two rows) is decided again after each cut. α_c is
   fitted only from T spots of two rows and three R spots, between 0 and 0.99 α_i (at α_i ≤ α_c T and R coincide),
   and kept when its correlation with s exceeds 0.95 or its fit ends on the edge of that range; when the spots found
   could fix it and it was not asked for, the window says so. The errors are √(χ²_r (JᵀJ)⁻¹) of the positions:
   distance, wavelength, α_i and a fixed α_c count as exact. The spacing normal to the substrate s·d₁ has the error
   √((s σ_d)² + (d₁ σ_s)² + 2 s d₁ cov(d₁, s)). The window gives the change of s for +0.01° of α_i (the fit repeated
   at α_i + 0.01°) and, with α_c fixed, for +0.01° of α_c. d₁ scales with the sample–detector distance and the
   wavelength (q ∝ sin 2θ / λ with the angle ∝ pixels / distance at small angles); s, a ratio of two such lengths,
   to first order does not.
5. *Checks.* Nothing is fitted when the solver does not converge or a parameter ends on the edge of its range or
   without a finite error; when fewer than three spots are found; when fewer than half of
   the six lowest reflections drawn are; when the RMS residual exceeds 15 % of the median distance between
   neighbouring spots; when the spots of one row (one film q_z and channel, three or more) lie off by more than
   1 pixel and 8 standard errors of their mean, the mark of neighbouring spots taken for them or of a wrong α_c,
   which shifts the lowest rows most; or when as many maxima of the frame or more lie away from every spot drawn as
   on them
   (within the area of the spots drawn: the window lists the lowest reflections only; farther than 0.4 spacing from
   a spot drawn, outside
   0.3 q₁ of q_y = 0, as strong as the weakest quarter of the spots used, T and R of the channels seen). Lying
   cylinders with (10) parallel to the substrate have the spots of BCC (110) with d₁₀ = d₁₁₀ and lack others, such
   as 1-10 at q_∥ = q₁, q_z = 0; for them the window names BCC (110). From 3 such maxima and 10 % of the spots
   used, the fit is given with a note. Spots left of the beam lying more than 2 pixels higher or lower on average
   than their partners on the right point to the beam centre or the sample roll: a note, or the reason when the fit
   is poor.

Tested on invented frames (Poisson noise, T and R, a Yoneda band): BCC (110) with d₁ = 15 nm and s = 0.85 refined
from starts 5 % off in d₁ and 8 % in s gives both back within three errors (about ± 0.004 nm and ± 0.0004 from some
40 spots); α_c, fitted from 0.14°, comes back as 0.160°; FCC (111) refined as BCC or as lying cylinders, and lying
cylinders on a BCC film, are refused.

While the lattice is drawn, an export records it in `<stem>_analysis.json` under `lattice_overlay`: the structure,
d₁, the lattice length, s, the channels, α_c and where it came from, α_i, and `positions_only: true`; while the fields
hold refined values, also `refined_from_frame`: d₁, s and α_c with their errors, the spacing normal to the substrate
with its error, the change of s per 0.01° of α_i and of a fixed α_c, the spots used (T, R), drawn and left out, the RMS residual in pixels and what the errors include. Not done:
intensities, the choice of the structure, other structures (gyroid, HCP), a refinement of rods and sheets (their d₁
comes from q* or the peaks of the vertical cut).

Implementation: `src/gimap/features/analyze/domain/mesophase_lattice.py`,
`src/gimap/features/analyze/application/lattice_overlay.py`, `src/gimap/features/analyze/application/lattice_refine.py`

## 9. Model fitting of 1D curves (Fitting)

Fitting fits one curve, or every frame of a series, with its own model. The Fit step has three methods: the
numerical *Refine the values in Model* (Refine) and *Search the ranges, then refine* (Search), described in this
chapter, and *Predict parameters*, GIMaP's network and the posterior of this model (section 9.13). Predict parameters
also fits the cut of the GISAXS automatic analysis (section 8.5); the 1D Predict window is chapter 10.

**Units: Fitting works in nm⁻¹ internally.** A curve read in Å⁻¹ (an Analyze `_fit_input.dat`) is multiplied by 10.
Sizes and distances are in nm, w in nm⁻¹, the spreads σ_R/R, σ_h/h, σnn/D are relative.

**The cut's q_z.** With αi, αf and λ, Predict parameters evaluates spheres with two paths and a free effective r
when the substrate is unknown (section 9.10), or with four paths and fixed reflection coefficients when the substrate
is known (section 9.17). Both Predict panels accept the substrate under **Cut geometry and substrate…**.
The 1D Predict window also accepts a single **Cut qz (nm⁻¹)** for a Born fit (chapter 10). The effective interface
uses q_z = 0. Run Automatic Analysis takes αf from the Yoneda band and αi and λ from the geometry (section 8.5).

### 9.1 Points that are fitted

**Unit of q in Single analysis.** Opening or dropping a single curve whose header gives no unit requires
a choice, which is remembered for the file's folder (the last 50 folders): the next such file of that folder is read
in it without asking. The fit record says where the unit came from in `q_unit_from` (`chosen for this curve` for a
choice). The original columns
remain unchanged. Both q and dQ are multiplied by 10 for Å⁻¹ input and by 1 for nm⁻¹ input to work in nm⁻¹.

**Text-table input.** The import preview shows the header and the first ten rows of a `.dat` or `.txt` file.
The single-curve layout reads `q I [sigma]` without named columns. A header line counts as column names only
when every field is a short name (at most 24 characters besides a unit in brackets) containing a letter and not a
number; a sentence describing the data is a header line, not column names. Names that are not recognised are read
by position as `q I [sigma]` when the table has at most three columns, the recognised names stand in their places
and the third column can be sigma: no negative value, and not larger than I in more than half of the preview rows.
Otherwise the columns are chosen in the preview. When q, intensity and its uncertainty
are uniquely named, their roles follow the names. For example, in `q sigma I` the third column supplies
I and the second supplies its standard deviation. A different declared order in a subsequent data block
stops the read. The shared-q layout reads `q I1 I2 …` as separate curves, each paired
with the first q column. Column names such as `q I1 I2` suggest the shared-q layout; an unlabelled three-column table
stays single-curve until you choose otherwise. Analyze's marked exports and its `q I sigma pixels` schema are always
one curve. Named uncertainty columns (such as `sigma1`, `sigma2`) also turn off shared-q splitting. An interleaved
`q I1 sigma1 I2 sigma2 …` table is read as one curve, from its first q/I/sigma triple. A unit stated in the file
overrides the unit chosen at import. **Import Curves…** requires an explicit unit for unmarked curves, including
measured NXcanSAS groups with no recognized Q unit. Contradictory unit declarations in text files are an error. A named intensity
column is never used as sigma: rearrange a table such as `q I1 I2 sigma` into a supported layout.

Each curve takes its q, I and optional sigma from the same row. Rows whose selected values are missing, unreadable or
not finite are dropped from that curve. When the table keeps its column positions (an empty comma-separated cell or
`nan`), a missing I1 leaves a valid I2 at that q. A whitespace-separated row with too few values is skipped, since the
missing column cannot be identified. Missing sigma stays missing; no counting errors are added. The legacy
single-curve reader also skips a row whose sigma is malformed.

Each imported curve records its source file, the selected column indexes, the original column names (if any), the
table width and whether sigma came from a column. Projects and fit records keep this mapping. When the header has
changed or a selected column is missing, the program reports it and asks you to import the table again.

A curve with signed q (a horizontal GISAXS cut) is fitted on one of: the mean of both halves (6.16)–(6.17), both halves on
`abs(q)`, or one half. Then the fitting range and points left out apply. Of these points only `abs(q) > 0` with finite
values are kept. With file weighting, only finite, positive intensity uncertainties are used.
If the selection has no usable σ, its positive intensities are fitted in ln I (9.7).

Implementation: `src/gimap/features/fitting/application/curve_sources.py`, `src/gimap/features/fitting/infrastructure/adapters/curve_tables.py`, `src/gimap/features/fitting/infrastructure/adapters/scattering_curve_files.py`, `src/gimap/features/fitting/application/single_fit.py`, `src/gimap/features/fitting/domain/fit_engine.py`

### 9.2 The intensity model

```text
I(q) = BG + k · [ Σ_i Int_i · T_i(q) + A / ( 1 + (q / w)^ν ) + A_d ( 1 + (q / w_d)² )^−(1+H) ],   q = abs(q) in nm⁻¹   (9.1)
T_i = P_i · S_i  (LMA)   or   P_i + C_i (S_i − 1)  (DA),   P_i(0) = 1
```

Int_i is the scale of component i. Every family is normalised to P(0) = 1 (section 9.4), so Int_i is the intensity
of component i at q = 0 (times S_i(0)). BG is a constant background (not multiplied by k), A, w and ν the amplitude,
width and exponent of the beam-tail term, A_d, w_d and H those of the diffuse term, and k an overall factor fixed at 1
by default. By default the model depends on
`abs(q)` only: spheres are evaluated at q_z = 0, the effective interface approximation. With the angles of the cut
entered, spheres can use the direct and the exit-reflected path of the DWBA instead (section 9.10). The beam-tail term is
additive, not a resolution convolution. With w ≤ 0 or ν ≤ 0 the term is 1.

**The two terms at low q.** The beam tail is the wing of the resolution function about the direct and the specular
beam; a Lorentzian profile gives ν = 2, the value Predict parameters uses. The diffuse term is the diffuse scattering
of a self-affine rough interface (Sinha et al., 1988) with the power spectrum (1 + q²ξ²)^−(1+H) (Palasantzas, 1993):
ξ = 1/w_d is the correlation length and H the Hurst exponent. Beyond q = w_d it falls as q^−2(1+H). With H = 1 it is
also the form of Debye & Bueche (1949) for large inhomogeneities. In a new model the diffuse term is off (A_d = 0,
fixed); Predict parameters uses it.

**q resolution (σ_q, off by default).** With σ_q > 0 each particle term `Int_i·T_i` is convolved with a Gaussian
of standard deviation σ_q in q; the beam-tail term, the diffuse term and BG are not. The terms are made on a uniform grid from
max(0, q_min − 5σ_q) to q_max + 5σ_q, at most σ_q/5 apart, folded at q = 0 (the cut is symmetric: I(−q) = I(q)),
convolved with the Gaussian cut at ±5σ_q and interpolated back to the points (within 10⁻³ of a direct convolution).
Set σ_q for well-ordered films: when σ_q is above about 0.3 of the width of the structure peak, a fit without it takes
up the resolution as disorder in σnn/D.

**Resolution from the file (Refine and Search).** For a measured Gaussian standard deviation dQᵢ, each particle term
T(qᵢ) in (9.1) becomes E[T(|qᵢ + dQᵢ Z|)], Z ∼ N(0,1); a zero width gives T(|qᵢ|).
The integral uses the normalized Gaussian over −7 ≤ Z ≤ 7, with adaptive Gauss–Legendre quadrature and explicit
subdivision at sharp 1D paracrystal peaks. Each scale column uses the same convolution. BG, the beam tail and
the diffuse term keep their values at the measured qᵢ. A named dQ or sigma_q text column, or a Gaussian NXcanSAS Qdev,
supplies one finite, nonnegative standard deviation in inverse length per fitted point. With both halves
on |q| each measurement keeps its width. For their mean, the two Gaussian responses are approximated by
one Gaussian with the mean of their variances, interpolating variances as needed. Where only one side contributes
its width is used.

The plot's **Components** are the additive intensities `k·Int_i·T_i`, the scaled beam-tail and diffuse terms and `BG`;
their sum
is the total model. Component visibility and axis limits change only the plot. A logarithmic axis leaves out zero and
negative values.

**One forward model.** Fitting computes (9.1) with `cut_model`, GIMaP's one implementation of a 1D cut, which the
proposal network's training and refinement use as well. On q = 0.02–3 nm⁻¹ its largest relative deviation over a
curve is 2.7 · 10⁻⁵ from an independent implementation (`tools/benchmarks/yoneda_truth.py`, no shared code) and
3.9 · 10⁻⁴ from BornAgain 24 for spheres and upright cylinders on Si in the four-term DWBA with σR/R = 0.2
(`tools/benchmarks/cut_model_checks.py`, `cut_model_bornagain.py`; [README](../tools/benchmarks/README.md)).
`cut_model` uses the reflection of the specified substrate with air around the particles, so BornAgain's *average
layer materials* is off in this comparison. BornAgain's default gives the particle layer its volume-averaged
refractive index, which changes the reflection the DWBA terms carry: for spheres R = 4 nm on a paracrystal of
D = 14 nm (about 17 % of the layer) the curve then differs by 32 % (median). The free effective r of the two-path
model takes up such a difference (section 9.10). One core computes 1000 curves of 500 points (R 1–15 nm, σR/R
0.05–0.4) in 1.4 s (spheres), 1.2 s (upright cylinders) and 11 s (random cylinders).

**Conventions of the earlier models** (`cut_model/conventions.py` is the one place that converts them):

| Quantity | Fitting now | Fitting earlier | fit1d (until 0.2.0) | 1D Predict V5 and the quick fit (until 0.2.0) |
|---|---|---|---|---|
| sizes | Sizes of each component (section 9.3) | Gaussian by intensity (spheres, random cylinders), by number ±3σ (upright cylinders) | Gaussian by number | Gaussian by intensity (all three) |
| spacing disorder | σnn/D | σD/D = (σnn/D)/√(2π) | w = σnn (nm) | σD/D, as earlier Fitting |
| upright cylinder at q = 0 | P = 1 | 10⁻⁶ ⟨R⁴⟩/4 (R in nm) | P = 1 | P = 1 |
| low-q term | A / (1 + (q/w)^ν) | the same | C / (1 + (q/w)^ν), ν = 2 by default | relative to the particle curve (10.5) |

A model saved by an earlier version (`gimap_fit_model_v1`) is converted when it is read: σnn/D = √(2π)·σD/D (with its limits),
an upright cylinder's Int times 10⁻⁶ ⟨R⁴⟩/4, and the sizes it had (Gaussian by intensity for spheres and random
cylinders, by number for upright cylinders). Its curve then changes only by the size rule (section 9.3).

Implementation: `src/gimap/features/fitting/domain/cut_model/`, `src/gimap/features/fitting/domain/fit_model.py`

### 9.3 Size distributions

Each component's **Sizes** defines the fitted location and spread. New manual populations use a normalized
number distribution n(x) for radius x. The same law applies independently to a fitted cylinder height.

```text
Gaussian, by number (default)    n(x) ∝ exp( −½ ((x − R)/σ)² ),   max(0, R − 4σ) ≤ x ≤ R + 4σ                 (9.2)
Log-normal, by number (median)    n(x) = exp(−½[ln(x/M)/s]²)/(x s √(2π)),   x > 0                              (9.3)
Schulz (Gamma), by number         n(x) = x^(k−1) exp(−x/θ)/(Γ(k) θ^k),   k = 1/w², θ = R w², x > 0
Gaussian, by intensity            g(x) ∝ exp( −½ ((x − R)/σ)² ),   n(x) = g(x)/V(x)²,   same range as (9.2)
P(q) = Σ_j n_j V_j² |A_j(q)|² / Σ_j n_j V_j²,     C(q) = | Σ_j n_j V_j A_j(q) |² / Σ_j n_j V_j²                  (9.4)
```

A_j is the amplitude of a particle of size x_j normalised to A(0) = 1 (section 9.4) and V_j its volume, so P(0) = 1
whatever the law. The Gaussian by number is cut at ±4σ, as in `tools/benchmarks/yoneda_truth.py`. The cut is part of
the definition: weighted by R⁶, the upper cut removes about 1.5 % of a sphere's intensity at σR/R = 0.35, more above.
The **older mean-parameterized log-normal** takes R and σR/R as the number mean and relative standard deviation. It is
integrated from 4s below its median to 4s above the median of its V²-weighted form (a log-normal of the same s with
the median times exp(p s²), V² ∝ R^p), so its largest particles, which dominate the intensity of a broad
distribution, are included. The Gaussian by intensity is the distribution of spheres and random
cylinders in models saved by earlier versions (section 9.2): every size scatters the same at q = 0.

For (9.2), R and σ = R·w are the Gaussian centre and standard deviation before truncation. The reported
number mean and relative width are ⟨x⟩ and √(⟨x²⟩ − ⟨x⟩²)/⟨x⟩ of the retained population.
For (9.3), M is the median and s = SD(ln x). The number mean is M exp(s²/2) and the relative width is
√(exp(s²) − 1). For Schulz they are R and w. Zero spread gives a single size. The contact condition in
section 9.6 uses the fitted radius parameter (M for the median log-normal).
**Refine with Log-normal Sizes** (Analyze's GISAXS results, when σR/R of a solution ends at its upper bound) starts
(9.3) from the solution's number mean ⟨x⟩ and relative width c of its own law: M = ⟨x⟩/√(1 + c²) and
s = √ln(1 + c²), which keep both; heights are converted the same way.
The median and log-width convention follows [SasView's distribution definitions](https://www.sasview.org/docs/user/qtgui/Perspectives/Fitting/pd/polydispersity.html#lognormal-distribution).

Manual integration resolves the size oscillations for these three distributions. For a log-normal, the
integration in ln x extends from ln M − 6.5s to ln M + p s² + 6.5s. For Schulz the bounds are the 10⁻¹⁰
quantile at shape k and the upper-tail 10⁻¹⁰ quantile at shape k+p, both at scale θ. Here p accounts for
the forward intensity (6 for sphere radius, 4 for cylinder radius, 2 for cylinder height). The quadrature
weights are normalized before computing (9.4). Independent integrations of the sphere intensity check all
three laws up to relative width 0.5 within a relative tolerance of 10⁻⁴.

**Quadrature.** Composite Gauss–Legendre with 8 nodes per panel. A form factor squared oscillates in x with
period π/q, so the panels are the number of such periods across the distribution at the largest q of the curve,
rounded up to a power of 2, at least 2 (at most 4096).

**Large q·σ in Predict and earlier models.** Averaged over sizes that vary on a scale σ (σ = R·σR/R; for the log-normal the lower
end of its intensity-weighted part), the oscillating part of |F|² is damped by about e^{−2(qσ)²}. From
q_cut = 6/σ on it is negligible, and the average is that of the envelope of |F|², its average over one oscillation:
9(1 + x²)/(2x⁶) for a sphere (for two DWBA paths (9/(2ab)) Re[h₁(a)h₁(b)*] with the spherical Hankel function h₁),
2(J₁² + Y₁²)/x² for a disc and 2/x² for the height factor of a cylinder. Between q_cut and 2·q_cut the average goes over
smoothly (a smoothstep in q) from the resolved one to the envelope's, so the model stays a smooth function of R and σ,
and the rule only has to resolve 2·q_cut. The coherent term C fades to 0 with the same step (it is damped by
e^{−(qσ)²/2}). The envelope leaves out the ringing of the hard cut at R + 4σ of the Gaussian by number, an artefact
of the cut: compared with the fully resolved average the curve differs by at most 3 · 10⁻⁵ for σR/R ≤ 0.2, 10⁻³ at
0.35 and 10⁻² at 0.5. A Gaussian by intensity keeps much weight at small R; it is always fully resolved.

**Tables for Predict and earlier models.** For sizes by number (a Gaussian or a log-normal with 0.02 ≤ σR/R ≤ 1) and one scattering
path (the effective interface, or Born at the cut's q_z), the averages come from small tables (`cut_model/tables.py`,
3.4 MB, built by `tools/ml1d/build_tables.py` and checked against a fresh build). Each form factor splits exactly into
a smooth part and a smooth amplitude times an oscillation, f(x)² = env(x) + Re[G(x) e^{iωx}] (ω = 2 for the sphere and
the disc, 1 for the height factor). Averaged over sizes, ⟨env⟩/env(x̄) and ⟨G e^{iωx̄(t−1)}⟩/G(x̄) (t = R/R̄) are smooth
in ln x̄ (respectively u = q·σ) and ln(σR/R); they are interpolated with four-point Lagrange polynomials. The width grid
has a node at σR/R = 0.25, where the Gaussian starts to be cut at R = 0. The tables carry the definition above
(resolved below q_cut, the envelope beyond) and agree with the direct quadrature to 10⁻⁴ (typically 2 · 10⁻⁵). One
evaluation of a sphere or an upright cylinder then takes about 1 ms at 750 points, whatever R and σ.

Spheres with two paths (A = c₁ f(aR) e^{−iQ₁R} + c₂ f(bR) e^{−iQ₂R}, a = √(q² + Q₁²), b = √(q² + Q₂²)) are the two Born
terms from the tables and a cross term X = ⟨f(aR) f(bR) e^{−i(Q₁−Q₂)R}⟩, P̂ = |c₁|²⟨f(aR)²⟩ + |c₂|²⟨f(bR)²⟩ + 2 Re(c₁c₂* X).
With f(x) = Re[A(x) e^{ix}], A(x) = −3/x² − 3i/x³ exactly, X is a sum of four terms e^{iωR̄} times exact powers of aR̄
and bR̄ times the moments m_k(ν) = ⟨n t^{6−k} e^{iν(t−1)}⟩/⟨n t⁶⟩ (k = 4, 5, 6, ν = ωR̄, ω = ±a ± b − (Q₁ − Q₂)), which
depend on ν and σR/R only. They are tabulated on the nodes of the direct quadrature (3.6 MB more) and interpolated in
the same way. As in the direct quadrature, the terms the envelope of the pair leaves out (ω ≈ ±(a + b) − (Q₁ − Q₂)) fade
with the smoothstep of the in-plane q, and below bR̄ = 2 X is taken on the nodes. A row comes from these tables when the
direct quadrature would need 16 panels (128 nodes) or more; on fewer panels the direct quadrature is as fast and is
kept. On 800 random rows the result differs from the direct quadrature by at most 1.4 · 10⁻³ of the curve's largest
value, and two paths are about 23 times faster. Narrower distributions (and points below x̄ = qR̄ = 2), sizes by
intensity, the DWBA, two paths in the decoupling approximation and the coherent term at q_z ≠ 0 use the direct
quadrature.

**By number and by intensity.** After a fit the results give each particle's mean radius and relative spread both
ways (*Sizes by number | by intensity*; `derived` in the exported record: `R_number_mean_nm`, `sigma_R_number_rel`,
`R_intensity_mean_nm`, `sigma_R_intensity_rel`), weighted by V² ∝ R⁶ for spheres and R⁴ for cylinders. Microscopy
counts particles; the curve is dominated by the intensity. For the log-normal the moments are exact: by intensity it
is a log-normal with the same width and the mean R (1 + (σR/R)²)^p.

The number distribution of a Gaussian by intensity is G(R)/R⁶ for spheres. It has a maximum only for
σR/R < 1/√24 ≈ 0.20 (1/√16 = 0.25 for cylinders); above that it rises towards small R, and its mean would be set by
where the distribution is cut. GIMaP gives the number mean only when the largest number weight lies inside the range
and the smallest node holds less than 10 % of it; otherwise it writes *not defined*. A broad intensity-weighted sphere
distribution therefore does not say how many small particles there are.

New components have sizes by number; models saved in earlier versions keep the sizes they had (section 9.2).

Implementation: `src/gimap/features/fitting/domain/cut_model/sizes.py`, `src/gimap/features/fitting/domain/fit_model.py`
(`number_size`, `intensity_size`)

### 9.4 Form factors as coded

**Sphere** (amplitude normalised to F(0) = 1; series `1 − x²/10 + x⁴/280 − x⁶/15120` for x below 0.05; V ∝ R³):

```text
F_s(x) = 3 ( sin x − x cos x ) / x³,   x = q R                                                      (9.5)
```

**Random cylinder** (homogeneous cylinder of radius R and height h, isotropic orientation, V ∝ R² h; R and h have
independent distributions):

```text
F_c(q, R, h, α) = [ 2 J_1(q R sin α) / (q R sin α) ] · sinc( q h cos α / 2 ),   sinc(u) = sin u / u     (9.7)
P_cyl(q) = ∫₀¹ du  ⟨R⁴ (2 J_1(q R √(1−u²)) / (q R √(1−u²)))²⟩ / ⟨R⁴⟩  ·  ⟨h² sinc²(q h u / 2)⟩ / ⟨h²⟩,   u = cos α   (9.9)
```

For the manual size laws the two independent size averages are tabulated on a grid linear near q = 0 and
logarithmic at large q. For broad Gamma and log-normal cylinders the oscillatory factors are integrated
on a rotated size contour where they decay. The axial Gamma factor also has an analytic characteristic function.

⟨ ⟩ are averages by number (9.4). The orientation average is taken in α on [0, π/2] with weights sin α, by composite
Gauss–Legendre with one panel per period π/(q · max(R, h/2)). In α the arguments q sin α and q cos α are smooth; in
u = cos α the radius argument q√(1 − u²) oscillates ever faster towards u = 1. The radius average depends on q sin α
only and the height average on q cos α only. For legacy size laws each is made once on a uniform 1D grid with 64
points per period of the largest size and taken at every (α, q) by four-point interpolation; with the envelope of
section 9.3 the grids and the orientation rule end at 2·q_cut, and beyond it the envelope averages are taken directly.
For one size the result agrees with adaptive quadrature to 10⁻⁵. With sizes by number the radius and height averages
on the grids come from the tables of section 9.3, and the orientation rule follows the characteristic size of the
intensity-weighted distribution. A random cylinder takes 15–200 ms to evaluate once (a broad log-normal up to 0.8 s),
much more than a sphere.

**Upright cylinder** at q_z = 0 (cylinders standing on the substrate, q in the plane; V ∝ R² at a fixed height):

```text
P_vc(q) = ⟨R⁴ (2 J_1(q R)/(q R))²⟩ / ⟨R⁴⟩,   P_vc(0) = 1                                                (9.10)
```

For independent radii and heights, the horizontal scale absorbs the axial factor in P_vc. The DA also needs the
coherent height average (section 9.5). The form factor separates into a q_y and a q_z factor, so along a horizontal
cut every path of the two-path and DWBA geometries has the same q_y dependence: the substrate and the reflection
coefficient change only the scale of upright cylinders, except through the coherent height average of the DA, which
is taken over the paths. The Methods paragraph says so for the terms whose curve the substrate does not change. In models saved by earlier versions the upright cylinder
is not normalised (`P_vc = 10⁻⁶ ⟨R⁴ (2 J_1(qR)/(qR))²⟩/4`, R in nm), so its Int has other units than a sphere's; such a model is
converted when read (section 9.2).

In the two-path or DWBA geometry the sphere's amplitude is the sum of its paths (9.29, 9.27). Random cylinders are
averaged at |q| = √(q² + q_z²): with q_z = 0 in the effective interface and the two-path model, with the cut's vacuum
q_z in the Born and DWBA geometries of `cut_model`.

**Hemispheroid** (islands with their base on the substrate at z = 0: base radius R, height H = a R, V = 2π a R³/3; the
aspect a is the same for every size, so V ∝ R³; manual fits, 9.14):

```text
A(q, Q) = (1/V) ∫₀ᴴ e^{−iQz} π ρ(z)² · 2 J₁(q ρ(z)) / (q ρ(z)) dz,   ρ(z) = R √(1 − (z/H)²)                (9.10a)
        = 3 ∫₀¹ e^{−i y u} (1 − u²) J₁(x √(1 − u²)) / (x √(1 − u²)) du,   x = q R,  y = Q H
Re A = F_s(√(x² + y²)),   A(q, −Q) = A(q, Q)*,   A(q, 0) = F_s(q R)                                        (9.10b)
P̂ = Σ_j n_j R_j⁶ |Σ_m c_m A(q R_j, Q_m a R_j)|² / Σ_j n_j R_j⁶,   C = |Σ_j n_j R_j³ Σ_m c_m A|² / Σ_j n_j R_j⁶  (9.10c)
```

The island and its mirror image below z = 0 make a spheroid, whose amplitude is real: Re A is the sphere's amplitude
(9.5) at the spheroid's scaled |q|. Im A is taken by Gauss–Legendre in u on 24 + ⌈0.6 (x + |y|)⌉ nodes: J₁(t)/t
depends on t² only, so the integrand is an entire function of u, and the rule is within 10⁻⁹ of the envelope
3/(1 + x² + y²) of |A|. At Q = 0 every aspect gives F_s(qR): in the effective interface a hemispheroid scatters like
a sphere of the same radius (9.10). A flat island (a → 0) keeps the lens profile of a hemisphere, F_s(qR), not the disc
2J₁(qR)/(qR). The paths (c_m, Q_m) are those of the cut: one at Q = 0 in the effective interface, two with r free
(9.29) or the four of the DWBA on a known substrate (9.40), and the vertical cut's (9.18). The base on the substrate
sets the phase, so no factor e^{−iQR} is added. Sizes are averaged by number as for a sphere (V² ∝ R⁶).

The points are taken in blocks of increasing q (in a vertical cut, of increasing |Q|), each with the rule in R its
largest q needs (one panel per period π/q over the span of 9.3); within a block the radii are grouped by the rule in u
they need. At large q R the largest radii add almost nothing to P̂, yet need the longest rules in u: they are left out
where a bound of |A| without Bessel functions (|J₁(t)/t| ≤ min(1/2, 0.83 t^−3/2), |J₂(t)| ≤ min(0.487, 0.87 t^−1/2),
Im A also integrated by parts, which gives its 1/y fall-off) shows that they change P̂ and C by less than 10⁻⁷ of P̂
at every point. For log-normal and Schulz sizes, from q = 6/σ on (σ = R_I s/(1 + s), R_I and s the mean radius and
relative width weighted by intensity) the curve has no oscillation left (damped by e^{−2(qσ)²}): there P̂ and C are
taken at 32 points per decade and interpolated (cubic splines in ln q, of ln P̂ and of C), checked at the middle of
the first two intervals and of every fourth; a miss larger than 10⁻⁵ of P̂ makes every point exact. The four paths of
the DWBA are two pairs ±Q, and A(q, −Q) = A(q, Q)*: each pair is computed once. Against the same averages with twice
the rules in R and u, nothing left out and nothing interpolated, P̂ and C differ by less than 10⁻⁵ of P̂ (in half of
the cases tested below 10⁻⁸). One evaluation of a horizontal cut of 600 points in the four-term DWBA takes 10–60 ms
for Gaussian sizes by number, 0.1–0.2 s for log-normal or Schulz sizes up to σR/R = 0.3, and 0.3–1.1 s for broad ones
(0.4–0.5); a vertical cut of 300 points takes 10–70 ms up to σR/R = 0.3 and 0.2–1.3 s for broad log-normal sizes.

Checked against BornAgain 24.1 (`SpheroidalSegment`, the four-term DWBA on Si, λ 0.1045 nm, α_i 0.40°;
`tools/benchmarks/hemispheroid_bornagain.py`): horizontal cuts at the Yoneda angle and at α_f = 0.60° of
(R, a) = (6, 1.0), (8, 0.5), (5, 1.6) nm, sizes σR/R = 0.10 and a radial paracrystal deviate by a median 2 × 10⁻⁴ to
1.7 × 10⁻³; the largest relative deviations, 1–5 %, lie in the deepest form-factor minima (10⁻⁵ of the peak), as for
spheres; vertical cuts at q_y ≈ 0.3 nm⁻¹ by at most 6 × 10⁻⁴.

**Lying cylinder** (rods or wires lying on the substrate at a random azimuth: radius R, length L, the axis at height R,
V = π R² L; manual fits, 9.14):

```text
A(q, Q; θ) = sinc(a L) · Λ(R √(q² cos² θ + Q²)) · e^{−iQR},   a = q sin θ / 2,   Λ(t) = 2 J₁(t)/t           (9.10d)
S₂(a) = [2 sin²(aL) − cos(2aL) (e^{−2a²s²} − 1)] / (2a² (L² + s²)),   S₁(a) = e^{−a²s²/2} sin(aL) / (a √(L² + s²))  (9.10e)
P̂ = Σ_j n_j R_j⁴ ⟨S₂ |a_j|²⟩_θ / Σ_j n_j R_j⁴,   C = |Σ_j n_j R_j² ⟨S₁ a_j⟩_θ|² / Σ_j n_j R_j⁴               (9.10f)
a_j(q, θ) = Σ_m c_m Λ(R_j √(q² cos² θ + Q_m²)) e^{−iQ_m R_j}
```

q is the in-plane momentum transfer and θ the angle between q and the normal to the axis in the plane, uniform on
[0, π/2]. The paths of one cylinder interfere first; then the cylinders are averaged over θ, over the radii as chosen in
**Sizes** (V² ∝ R⁴ at a fixed length) and, independently, over the lengths: a Gaussian by number of mean L and
standard deviation s = (σL/L)·L, folded at 0. S₂ is ⟨L² sinc²(aL)⟩/⟨L²⟩ of the folded Gaussian (L² sinc²(aL) is even
in L); S₁ is ⟨L sinc(aL)⟩/√⟨L²⟩ of the Gaussian before folding, which differs by less than twice the share below 0
(below 0.3 % for σL/L ≤ 0.36, 2.3 % at 0.5) and enters only C. For s = 0 they are sinc² and sinc; below a √(L² + s²) =
10⁻³ S₂ is taken as its series. In the effective interface (Q = 0) rods of random azimuth in the plane scatter as
2/(qL) between q ≈ 2π/L and q ≈ 1/R (π/(qL) for random orientation in space): a curve whose lowest q lies above about
2π/L shows that the rods are at least that long, not their length. With every rod of one length (σL/L = 0) the side
lobes of the sinc fill the minima of Λ, and χ² has a minimum in L wherever they meet; the default σL/L = 0.2, held,
smooths them as in samples of real rods.

The rule in θ is made of 16-node Gauss–Legendre panels: one on [0, θ_c], θ_c = min(π/2, 6/(qL)), where the main lobe
of the sinc lies, then one per two side lobes of the sinc or four oscillations of the cross-section in u = q cos θ
(those of the radius above which 1 % of Σ n R⁴ lies), whichever needs more, up to θ_d, where a s = q sin θ (σL/L) L/2
reaches 8. Beyond θ_d the average over the lengths no longer oscillates (e^{−2a²s²} < 10⁻⁵⁵ in S₂, e^{−a²s²/2} <
10⁻¹³ in S₁) and panels that double in width follow 1/a². The points are taken in blocks of 48 of increasing q, each
with the rule of its lowest and highest q; rods up to L = 5000 nm need a few hundred nodes at q = 2 nm⁻¹ (σL/L = 0.2).
Against the same rule four times as fine without θ_d, P̂ and C differ by less than 10⁻¹⁰ of P̂. In a horizontal cut the paths' Q are the same at every point, so
the size averages depend on q and θ only through u = q cos θ: H(u) = Σ_j n_j R_j⁴ |a_j(u)|² and M(u) = Σ_j n_j R_j²
a_j(u) are taken once on a grid in u and interpolated by cubic splines. The grid is built in blocks, [0, 4/R_max] and
then each block twice as wide, with a spacing of 0.02/R in each, R the largest radius it keeps. From the start u_a of
a block on |a_j| ≤ Σ_m |c_m| min(1, 1.66 (R_j u_a)^−3/2) (√t |J₁(t)| ≤ 0.825), and the largest radii are left out
while what they could add stays below 5 × 10⁻⁸ of H at every point of the block and, for M, below 3.3 × 10⁻⁸ of
√(H/Σ n); as |M|² ≤ H Σ n and S₁² ≤ S₂, P̂ and C then change by less than 10⁻⁷ of P̂. A vertical cut sums over the
radii, the points and θ directly. For log-normal and Schulz sizes the large-q interpolation of hemispheroids applies.
Against direct sums (every radius, a rule in R three times as fine, 4000 midpoints in θ) P̂ and C differ by less than
2 × 10⁻⁵ of P̂. One evaluation of a horizontal cut of 600 points in the four-term DWBA takes 5–15 ms for Gaussian sizes
(L = 25–1000 nm), 15–45 ms for log-normal or Schulz sizes up to σR/R = 0.3, 0.05–0.2 s for broad ones (0.4–0.5) and
about 0.9 s for log-normal sizes of 0.5; a vertical cut of 300 points takes 10–20 ms for Gaussian sizes, 0.06–0.14 s
up to σR/R = 0.3 (Schulz 0.5), 0.3 s for log-normal sizes of 0.4 and about 0.8 s for 0.5.

Checked against BornAgain 24.1 (`Cylinder` turned by `RotationY(90°)` and centred in a `Compound`, which gives the
intensities of its `HorizontalCylinder` to 10⁻¹⁴, at 720 or more azimuths over 180°; the four-term DWBA on Si, λ
0.1045 nm, α_i 0.40°; `tools/benchmarks/lying_cylinder_bornagain.py`): horizontal cuts at the Yoneda angle and at
α_f = 0.60° of (R, L) = (4, 25), (5, 80), (3, 200) nm, sizes σR/R = 0.10, lengths σL/L = 0.2 and a radial paracrystal
in the DA deviate by a median 2 × 10⁻⁴ to 1.3 × 10⁻³; the largest relative deviations, 1–5 %, lie in the deepest
minima near q = 2.1–2.5 nm⁻¹, as for hemispheroids; vertical cuts at q_y ≈ 0.3 nm⁻¹ by a median 3 × 10⁻⁴, the
largest 6 × 10⁻³ near the second zero of Λ at the top of the cut.

Implementation: `src/gimap/features/fitting/domain/cut_model/shapes.py`,
`src/gimap/features/fitting/domain/hemispheroid.py`, `src/gimap/features/fitting/domain/lying_cylinder.py`,
`src/gimap/features/fitting/domain/smooth_tail.py`

### 9.5 Structure factor: one-dimensional paracrystal

For a component whose structure factor is switched on, with `D > 0` and `σnn/D > 0` (Hosemann & Bagchi, 1962; for
GISAXS see Renaud et al., 2009):

```text
S(q) = ( 1 − p² ) / ( 1 − 2 p cos(q D) + p² ),   p = exp( −q² σ_nn² / 2 ),   σ_nn = (σnn/D) · D             (9.12)
```

σnn/D is the relative standard deviation of the distance between neighbours, a Gaussian of mean D.
S is evaluated as `−expm1(2 ln p) / (expm1(ln p)² + 4p sin²(qD/2))`, without cancellation at small q, and
`S(0) = (σnn/D)²`. Otherwise S = 1.

Models saved by earlier versions use σD/D with `p = exp(−π q² σ_D²)`, σ_D = (σD/D)·D. This is the same function for

```text
σ_nn = √(2π) · σ_D,   i.e.   σnn/D = √(2π) · σD/D ≈ 2.507 · σD/D                                       (9.13)
```

A model saved by an earlier version is converted when read, its limits too: σD/D = 0.2 becomes σnn/D = 0.50.

D is kept at or above 2R by the fits (section 9.6).

**No neighbour order.** As σnn/D grows, p falls and S(q) flattens towards one: at the upper end of its range
(σnn/D = 1, section 9.6) the structure factor has no peak and the curve no longer fixes D. When a fit leaves σnn/D
of a component at that end, Fitting reports D of that component as *not determined (value nm)* with ⚠, and the
saved report and Copy Methods Text say so (*D not determined*): fit the curve without the structure factor.

**Coupling: LMA or DA.** With **Coupling** of a card (shown when Distance D is on) the paracrystal enters in one of
two ways:

```text
LMA:  I = P(q) · S(q)                                                                              (9.14a)
DA:   I = P(q) + C(q) (S(q) − 1)                                                                   (9.14b)
```

- LMA (the default) takes every size among neighbours of its own size. DA takes sizes and positions as independent.
- C = |⟨VA⟩|²/⟨V²⟩ is the coherent term of (9.4), the amplitude averaged by number (random cylinders also over
  orientation).
- For upright cylinders with an explicit height distribution, let G(H) = H Σₚ cₚ sinc(QₚH/2) exp(−iQₚH/2)
  on the paths of the horizontal row. Its scale absorbs ⟨|G|²⟩. The coherent radial term is therefore multiplied
  by |⟨G⟩|²/⟨|G|²⟩, averaging the complex amplitudes by number. At q_z = 0 this factor is ⟨H⟩²/⟨H²⟩.
  A single height gives a factor of one wherever the row scatters. Level 4 of Predict parameters carries a given
  height distribution into the DA. With fixed height, or with the LMA, the radial model suffices.
- With one size, DA and LMA are the same curve for spheres and upright cylinders; randomly oriented cylinders differ,
  their orientation being a disorder of its own. With a size spread, DA keeps the part `P − C` free of the spacing:
  more intensity below the structure peak, a weaker peak. At σR/R = 0.2 and σnn/D = 0.75, the low-q intensity of
  spheres is about 1.5 times that of the LMA with a Gaussian by intensity, 1.2 times with a Gaussian by number.
- This is the part that a same-size population without a structure factor takes up in a three-population fit
  (section 9.11). On simulated films the curve tells the two couplings apart (a film made in the DA: χ²ᵣ ≈ 2.5 in DA,
  8.3 in LMA), and D and σnn/D come out within 0.3 % and 0.005 of the true values with either coupling.

Implementation: `src/gimap/features/fitting/domain/cut_model/structure.py`, `src/gimap/features/fitting/domain/cut_model/model.py`

### 9.6 Parameters and defaults

| Key | Label | Unit | Default | Range | Free |
|---|---|---|---|---|---|
| Int | Scale | – | 1 | ≥ 0 (solved, section 9.7) | yes |
| R | R | nm | 5 | 0.3–500 | yes |
| sigma_R | σR/R | – | 0.2 | 0.01–1.0 | yes |
| h | h | nm | 10 | 0.5–1000 | yes |
| sigma_h | σh/h | – | 0.2 | 0.01–1.0 | yes |
| D | D | nm | 30 (a new component: max(3R, 1)) | 1–3000 | yes |
| sigma_nn | σnn/D | – | 0.25 | 0.01–1.0 | yes |
| background | Background (BG) | – | 0 | ≥ 0 (solved) | yes |
| res_amplitude | Tail A | – | 0 | ≥ 0 (solved) | yes |
| res_width | Tail w | nm⁻¹ | 0.02 | 0.001–0.1 | yes |
| res_exponent | Tail ν | – | 3 | 1–20 | yes |
| diffuse_amplitude | Diffuse A | – | 0 | ≥ 0 (solved) | no |
| diffuse_width | Diffuse w (1/ξ) | nm⁻¹ | 0.02 | 10⁻⁴–0.1 | no |
| diffuse_hurst | Diffuse H | – | 0.5 | 0–1 | no |
| k | Factor k | – | 1 | 10⁻⁶–10⁶ | no |
| q_resolution | σ_q | nm⁻¹ | 0 | 0–0.1 | no |
| alpha_i | αi | ° | 0 | 0–5 | no |
| alpha_f | αf | ° | 0 | 0–5 | no |
| wavelength | λ | nm | 0.1 | 0.005–1 | no |
| refl_amp | \|r\| | – | 0 | 0–1 | no |
| refl_phase | arg r | rad | 0 | −π–π | no |
| t_shell | t (core–shell sphere, 9.14) | nm | 2 | 0–200 | yes |
| core_contrast | ρc/ρs (core–shell sphere) | – | 2 | 0–100 | yes |
| aspect | H/R (hemispheroid, 9.14) | – | 1 | 0.1–3 | yes |
| L | L (lying cylinder, 9.14) | nm | 50 | 1–5000 | yes |
| sigma_L | σL/L (lying cylinder) | – | 0.2 | 0–0.5 | no |
| R_hs | R_HS (hard spheres, 9.14) | nm | 1.1 × the outer radius | 0.3–1000 | yes |
| phi | φ (hard spheres) | – | 0.2 | 0–0.55 | yes |

Each component has Int, R, σR/R (h and σh/h for random cylinders; t and ρc/ρs for core–shell spheres; H/R for
hemispheroids; L and σL/L for lying cylinders) and, with its
structure factor (**S(q)**), the values of its **Interference** function — D and σnn/D of the 1D paracrystal (the
default) or the 2D hexagonal paracrystal, R_HS and φ of hard spheres (9.14), its **Sizes** (9.3) and,
with S(q), its **Coupling**.

**D is at least 2R.** A fit keeps the distance of a component's paracrystal at or above twice its mean radius, so
particles of the mean radius do not overlap. With R and D both free, D is searched between max(D_min, 2R) and
D_max at every R; with R fixed, D's minimum is raised to 2R; with D fixed, R's maximum is lowered to D/2. A D that
ends at 2R is reported at its lower bound (section 9.8): the particles touch, and the curve does not hold D there.
Values that are not fitted are left as they are. For a random cylinder 2R is the smallest in-plane size, so the limit
is a lower bound of its contact distance. The contact is the switch **Particles do not overlap** of the Model step (on
by default; 9.15); for core–shell spheres and hard spheres it is the inequality of 9.14.

**The beam tail in Refine and Search.** With the generic ranges of the table (A ≥ 0 without an upper limit, w
0.001–0.1 nm⁻¹, ν 1–20), a tail of huge A and a width far below the first point acts as a power law over the whole
curve, with no defined error. The tail's ranges are therefore tied to the curve where a model meets one: when a curve
is opened with the starting model (or with the ranges the page set for the previous curve), when Refine or Search
starts from the generic ranges (said in the status line; a step of Undo), and for every frame of a series whose start
model has them:

```text
0 ≤ A ≤ 10 · max(I) / k,    0.3 q_min ≤ w ≤ min(30 q_min, q_max),    1 ≤ ν ≤ 6       (over the fitted points)
```

A starting model also takes w = q_min and ν = −(slope of the first six
points in log–log) when that slope is below −1 (else 3; at most 6); A is then solved with the scales (9.17). Ranges typed
in Model are kept, and the fit itself never changes a range (9.8). After Refine or Search, a tail in use (A above the
lower edge of its range) is flagged when A, w or ν is at an edge of its range or has no finite error. The Results step
and the report then show a warning. In a series the frame counts as **flagged**, as does a frame with any value
without a finite error; the series record lists them under `flagged`. A beam's wing falls from the first point on;
a tail in use whose width w is above q_min, the first fitted point, is flat there and can take up scattering of the
sample instead (the spread of sizes in the decoupling approximation, large clusters). When such a tail also gives more
than 10 % of the model at 2 q_min, the Results step and the report say so, with w, q_min and that share, and suggest
fixing w at q_min or below and comparing. Predict parameters keeps its own prior's ranges
(9.13), and its solutions are left unchanged.

**A curve with a background frame subtracted.** A background frame (an empty capillary, the bare substrate) is
measured with the same beam and holds the same tail; subtracting it removes the tail from the curve. A free A then sits
at its zero bound and is strongly correlated with the scale (r near −1), which leaves the errors of the other values
depending on the tail's starting shape. When the fit input records `background_subtracted` (section 14.3), a curve opened
with the starting model therefore has the tail off: A = 0, and A, w and ν fixed, as the diffuse term is off by default
(the status line says so). The next curve opened without that key gets Tail A, w and ν back as they were before,
unless Tail A was changed in between. A model the person edited
keeps its tail; ticking **fit** on Tail A brings it back.

The constant left after the subtraction can lie below zero: the particles displace solvent, and the transmissions of
sample and background differ slightly. With the starting model the Background of such a curve therefore gets the lower
limit −10ⁿ, the power of ten above the largest |I| of the curve (as good as unlimited); the next curve without the key
gets the limit 0 back unless it was changed in between. A Background at 0 on its lower limit 0 says that a subtracted
curve may want a lower limit. Predict parameters fits a tail of its own and a constant of at least 0; its solutions
take the limits and fixed values Model holds for such a curve (the tail off where they have A = 0, and Background's
limit), never its values, so that their χ² stays their own.

**A term held off.** With an amplitude fixed at 0 (Tail A, Diffuse A) the term's width and exponent change nothing:
a fit neither varies nor counts them as free values, whether their **fit** boxes are ticked or not, and N − p in χ²ᵣ
counts only the values varied. A free amplitude at its lower limit 0 is a term the curve does not show; the result
says so and that unticking **fit** on it leaves the term out.

Implementation: `src/gimap/features/fitting/domain/fit_model.py`, `domain/beam_tail.py`,
`domain/fit_engine.py` (`fitted_parameters`), `application/single_fit.py` (`tail_for_curve`),
`presentation/single/tail_ranges.py` (`tail_for_background`), `presentation/single/background_sign.py`

### 9.7 Objective and the scales

**Residuals.**

```text
r_i = ( I_i − m_i ) / σ_i                         with σ                                          (9.15)
r_i = ln I_i − ln max( m_i, 10⁻³⁰⁰ )               without σ (each point the same relative weight)    (9.16)
```

m_i is the model (9.1). The fit minimises Σ r_i².

For **Refine** and **Search**, **σ from the file** uses the measured intensity uncertainty in (9.15).
If no usable σ is available, it uses (9.16). **Relative** sets σᵢ = Iᵢ and **Poisson** sets σᵢ = √Iᵢ in (9.15).
**None** uses (9.16) with equal log weights. The last three choices use only Iᵢ > 0. With positive measured
σᵢ, zero and negative intensities enter (9.15) too. With relative weights or log residuals the reduced sum of squares
measures the misfit in that metric; it is a statistical reduced χ² only with a suitable noise model.
The fit record stores both the selected weight and the residual that was used.

**Scales by bounded least squares (variable projection).** The intensity is linear in Int_i, BG and A. Those of
them that are free are eliminated at every evaluation of the model (Golub & Pereyra, 1973). With the non-linear values
set, the columns `k P_i S_i`, `1` and `k / (1 + (q/w)^ν)` form the matrix X, the fixed terms the vector m_fixed, and

```text
c = argmin_{l ≤ c ≤ u} ‖ W ( X c − (I − m_fixed) ) ‖²,   W = diag(1/σ_i), or diag(1/I_i) without σ        (9.17)
```

Solved with bounded linear least squares (`scipy.optimize.lsq_linear`, BVLS, `tol=1e-10`, at most 100 times the number of free linear terms iterations). Columns are scaled to unit norm. l and u are the Model limits, default [0, ∞). Without σ, (9.17) minimises relative residuals while the outer objective is logarithmic (9.16), so there the elimination is approximate.

Implementation: `src/gimap/features/fitting/domain/fit_engine.py`

### 9.8 Refine, Search, goodness of fit and the errors

For a single curve, Refine and Search flag a converged fit as poor when the fit uses the supplied
pointwise σ and χ²ᵣ > 10. For 3 < χ²ᵣ ≤ 10, review the residuals and the noise estimate. With the supplied σ a fit
is also flagged when its residuals rᵢ = (Iᵢ − Mᵢ)/σᵢ, in order of |q|, stay on one side along stretches of the curve:

```text
m_k = (1/11) Σ_{i=k}^{k+10} r_i,     s = √( mean_k m_k² ) > 1                                    (9.17a)
```

Residuals of noise give s ≈ 1/√11 ≈ 0.3. Noise whose σ is too small by a factor c gives 0.3 c, which exceeds 1 only
where χ²ᵣ ≈ c² > 11 and the χ²ᵣ test applies already; a model that stays about σ off the curve over 11 neighbouring
points gives s ≈ 1 whatever χ²ᵣ. Very precise data reveal effects the model leaves out (binning, q resolution, the
shape of the size distribution) as such stretches, and as a χ²ᵣ above 10, even where the model follows the curve
closely. The deviations the noise does not explain are therefore also measured relative to the intensity:

```text
ρ_i = (Iᵢ − Mᵢ) / max(|Mᵢ|, 2σᵢ)
ε = max( RMS over windows with |m_k| > 1 of (mean of ρ over window k),  max over points with |rᵢ| > 5 of |ρᵢ| )   (9.17b)
```

(2σ keeps ρ finite where the model nears zero, as on a background-subtracted tail; ε = 0 when no window and no point
is beyond the noise). The windows give the typical size of a stretch beyond the noise; their largest would measure the
noise of the weakest points rather than the model. Single points enter at their full size so that a narrow misfit,
such as a missed peak, is not averaged away. With 0 < ε ≤ 1 % neither χ²ᵣ > 10 nor s > 1 flags the fit; a note says
that where the model departs from the curve beyond the noise, it does so by up to ε of the intensity (ε is the larger of the
typical stretch and the worst point), so the values are usable and their errors, which treat these deviations as noise, may
be too small (`fit.quality_note`). A result saved without ε is tested on χ²ᵣ and s alone. The same tests are applied
to the solution of Predict parameters shown in Model, on the points it fitted, and to the solutions an automatic
GISAXS analysis reports (section 8.5). Curves of fewer than 22 points are not tested. These
are screening thresholds: χ²ᵣ ≤ 3 does not ensure that the model and the σ values are appropriate. Relative, generated Poisson and log-intensity weights do not trigger this test.
When the optimizer has not converged, parameters and errors remain provisional. The fit record
stores the warning separately from the numerical convergence flag (`fit.quality_warning`).

**A peak the model misses.** After a flagged fit of a horizontal cut in which no particle has S(q) on, the next step
names S(q) when the curve shows an interference peak the model misses. On ln I as a running median of seven points, the
peak is a maximum (the highest within three points either side, falling by more than 10 % after it) that is not among
the first or last 5 % of the points nor below 1.3 q_min (a beamstop edge); the curve rises into it by more than ln 1.25
from points above 2σ (a trough of noise near zero is no rise); it lies at q R ≤ 3.5 for the largest R of the model (a
form factor alone does not rise there; its first maximum after a minimum lies at q R ≈ 5–6) and less than a factor 30
below the highest intensity at smaller q (a bright beam tail is allowed; a form factor's first maximum after its minimum
is below 1/58 of I(0)); and the model lies more than 10 % and, with σ, more than 3σ below the curve there. Its button
turns S(q) on and starts the distance from the peak: D = 2π/q for the 1D paracrystal, the lattice constant 4π/(√3 q) for
the 2D hexagonal one, R_HS = π/q for hard spheres (φ at least 0.2), never below 2.1 R (R for R_HS); the distance is
freed unless it is linked; then it refines. On simulated cuts with D = 12, 15, 20 and 30 nm the peak was found at q =
0.47, 0.38, 0.28 and 0.19 nm⁻¹ (2π/q = 13.5, 16.5, 22 and 33 nm), also beside a beam tail 20 times brighter than the
peak; dilute spheres fitted with a wrong radius (nine cases), a beamstop shadow and a background-subtracted tail near
zero showed no such peak. Otherwise the advice stays general (`fit_quality.missed_peak`).

**A peak lost with S(q) on.** A fit whose distance starts far from the peak can wash the peak out instead of moving to
it, most often where a bright beam tail and a curve the model does not follow exactly shape the χ² surface. When a
particle's paracrystal has σnn/D ≥ 0.5 or its distance at a bound and the curve shows a peak found as above (without the
factor-30 limit below a beam tail: with S(q) in the model, q R ≤ 3.5 alone keeps a form factor's maxima out), the
next step names the peak, and its button starts the distance from it as above, σnn/D from its default 0.25 when it
was 0.5 or more, and refines (`fit_quality.lost_peak`).

**Coordinates.** Every free non-linear parameter needs a finite range [l, u] and is mapped to t ∈ [0, 1]:

```text
x = l + t (u − l)                                                     (linear)                     (9.18)
x = exp( ln l + t (ln u − ln l) )            when l > 0 and u ≥ 10 l   (logarithmic)                 (9.19)
```

With the default ranges of 9.6 every non-linear parameter is searched on a log scale.

**Refine** (`method = local`). Bounded least squares, trust-region reflective (Branch et al., 1999;
`scipy.optimize.least_squares`), on offsets from the start in the unit cube, bounds [−t_0, 1 − t_0], `x_scale = 0.02`
(the first steps are about 2 % of each range), `ftol = xtol = 10⁻⁶`, `gtol = 10⁻⁸`. With p free parameters and n_nl of
them non-linear, the budget is B = 150 (p + 1) evaluations, unless *Evaluations at most* is set, and

```text
max_nfev = max( 5, ⌊ max(20, B) / (n_nl + 1) ⌋ )                                                   (9.20)
```

so that with the finite-difference Jacobian a start uses about B evaluations. Refine returns the best model evaluated
during the whole run, which need not be the last iterate. "Converged" means the solver ended on a convergence
criterion.

The starting curve competes too, by the reported objective. When it beats every curve the fit tried by more than
10⁻⁶ of its Σr², the start values are returned unchanged and the result says so (`start_kept`, *did not improve on the
start values*). Such a fit is not called converged and has no errors, since no minimum was found. Without σ a start
can stay ahead this way, because the scales are solved with relative weights (9.17) while the objective is in ln I.

A manual fit (Refine, Search, a frame of an In-situ series refined) then **goes on from its own result**: the same
least squares runs again from the values it returned, as long as each run lowers χ²ᵣ by more than 10⁻³ of itself, at
most 5 times (`REFINE_RESTARTS`, `RESTART_TOLERANCE`). The result says how often it improved (`restarts` in the record
and the report, a line in the Run Log). In a long, narrow valley of χ² (values correlated near ±1) a run ends on `ftol`
with a small trust region; the next run starts again with the first steps of `x_scale`. The least squares that gives a
solution of Predict parameters its errors and χ² (Predict each frame, the chain's restart) is not run again, and
Predict's own refinement (9.13) calls the engine directly.

Refine and Search refuse a curve with no more points than free values and one without an intensity above zero. With
σ in the file, points whose σ is zero, negative or not a number are left out and counted (`sigma_invalid` among the
curve's notes); σ is dropped only when no point has one.

**Search** (`method = global`). Differential evolution (Storn & Price, 1997; `scipy.optimize.differential_evolution`)
over the unit cube of the non-linear parameters, then Refine from the best three distinct members. With the default
budget B = 4000:

```text
population = max( 8, 5 n_nl ),   initialised by a Latin hypercube with seed 1729, member 0 = Model   (9.21)
generations = max( 1, ⌊ (3B/4) / population ⌋ − 1 )                                                (9.22)
```

`polish = False`, `tol = atol = 0` (all generations run), `updating = immediate`, seed 1729, and SciPy's default
strategy and mutation. The three starts are the best members whose ∞-norm distance from each other in the cube
exceeds 0.05 (fewer when fewer are distinct); the last quarter of the budget is shared among them, each start getting
`max(20, ⌊(B/4)/n_starts⌋)` evaluations through (9.20). With fixed seed and budget, Search
is deterministic.

**Reduced χ².** With N points and p free parameters, including the scales solved by bounded least squares:

```text
χ²_red = Σ_i r_i² / ( N − p )                                                                          (9.23)
```

With σ this is the usual reduced χ². Without σ it is the variance of ln I about the model, corrected for degrees of
freedom. The logarithmic error `logRMSE = √( mean( ln(I_i/m_i)² ) )` over the positive points is reported too.

**Parameter errors.** At the solution, the Jacobian J of the residuals with respect to *all* free parameters
(non-linear and scales, the scales held at their solved values) is taken by central differences with step 10⁻⁴ × the
parameter's size (its absolute value, or its range width when the value is 0). The columns are scaled by the same size
before the inversion:

```text
G = diag( size_1 … size_p ),   s² = Σ_i r_i² / ( N − p )                                            (9.24)
C = G [ (J G)ᵀ (J G) ]⁺ G · s²      ( = (JᵀJ)⁻¹ s² when JᵀJ is invertible )                          (9.25)
σ_k = √( C_kk ),   ρ_kl = C_kl / √( C_kk C_ll )                                                       (9.26)
```

⁺ is the pseudo-inverse. The errors are linearised (Wald) 1σ errors, not profile intervals. They are **always scaled
by s² = χ²_red**, so they also shrink when χ²_red is below 1 (the peak fits of chapter 7 only inflate, (7.12)).
Pairs with `abs(ρ) ≥ 0.95` are listed as strongly correlated. A non-linear parameter within 10⁻³ of either end of its
(log-)unit range, and a scale at either of its limits, is listed as at a bound; its error is not meaningful.

Implementation: `src/gimap/features/fitting/domain/fit_engine.py`

**Values at the edge of their range.** Model's fixed values and limits are hard constraints: Refine and Search never
widen a range or fix a free parameter. The values still at an edge are named under **Fit details…**
(*… is still at the … edge of its range: the curve does not determine it beyond there*).

Implementation: `src/gimap/features/fitting/domain/fit_engine.py`, `src/gimap/features/fitting/domain/fit_edges.py`,
`src/gimap/features/fitting/application/single_fit.py` (`fit_resolving`)

### 9.9 Find the particle shape (removed in 0.2.0)

*Find the particle shape (no AI)* was the quick numerical fit of the Fit step and of the GISAXS automatic analysis in
versions before 0.2.0. Fitting and the automatic analysis (section 8.5) use *Predict parameters* (section 9.13) in its
place; **Show in Fitting** takes over the automatic analysis's solutions unchanged. `native_solution.py` converts the
quick fit's solutions in records made before 0.2.0.

Implementation: `src/gimap/features/fitting/application/single_fit.py` (`model_from_solution`,
`cut_model_solution`), `src/gimap/features/fitting/domain/native_solution.py`

### 9.10 Spheres and cylinders in a horizontal cut: the effective interface approximation

**The full expression needs the substrate.** For particles sitting on a surface, the distorted-wave Born
approximation (DWBA) adds the waves reflected by the surface before and after the scattering:

```text
A(q_y) = F(q_y, k_i+k_f) + r_i F(q_y, k_f−k_i) + r_f F(q_y, k_i−k_f) + r_i r_f F(q_y, −k_i−k_f)      (9.27)
k_i = k sin α_i,   k_f = k sin α_f,   F(q_∥, Q) = ∫ V e^{−i q_∥·r_∥} e^{−iQz} dr
```

r_i and r_f are the reflection coefficients of the surface at α_i and α_f. They depend on the whole layer stack
under the particles (polymer film, oxide, roughness, the particle layer itself), which is usually not known.
Example: at the Si critical angle, r_f = 0.82 − 0.15i on bare Si and −0.64 − 0.29i on Si covered with 100 nm
polystyrene (λ = 0.1045 nm).

**What GIMaP does by default.** A horizontal cut sent from Analyze carries its αi, αf and λ, and Model takes them
when the cut opens (section 9.13); with both angles, Predict parameters uses the two-path model of level 3. Fitting
otherwise (and Predict parameters without the angles in Model or *Cut qz*) uses the effective interface approximation
(EIA) of the Müller-Buschbaum group: the transmission factors are constant along a horizontal cut, so they go into
the scale, and the form factor is taken at q_z = 0. No substrate information is needed.

**Upright cylinders at a fixed exit angle.** For a cylinder standing on the surface the amplitude separates:

```text
F(q_∥, Q) = πR²H · [2J₁(q_∥R)/(q_∥R)] · sinc(QH/2) e^{−iQH/2}                                    (9.28)
```

All four terms of (9.27) share the in-plane factor 2J₁(q_∥R)/(q_∥R). For a fixed H their axial sum is constant along
the row and changes only the scale. Independent height and radius distributions preserve the radial shape of P.
In the DA, a spread of heights changes the strength of the interference through the coherent average in section 9.5.
Heights correlated with radii would also change the radial weighting (section 9.18).

**Why spheres are an approximation.** A sphere has no such separation: its form factor depends on
|q| = √(q_y² + Q²), and the four terms have different Q. The two that matter at the Yoneda angle (|r_f| ≈ 0.8,
|r_i| ≈ 0.04 at α_i = 0.4°) are q₊ = k_i + k_f and q₋ = k_i − k_f. Setting Q = 0 changes the positions of the
minima, and the radius moves to compensate. The error grows with q₊R. A hemisphere at q_z = 0 has exactly half
the amplitude of the full sphere, so the EIA cannot tell them apart; R is the in-plane radius. With the cut's
angles the height is seen (*Hemispheroids*, below).

Simulated cuts (four-term DWBA, checked against BornAgain 24.1), λ = 0.1045 nm, α_i = 0.40°, cut at the Si Yoneda
angle α_f = 0.150° (q₊ = 0.577 nm⁻¹), σ_R/R = 0.15, D = 3.2R, σ_nn/D = 0.2, 10⁵ counts at the peak, fitted in the EIA
with the right family:

| Particles | R (nm) | q₊R | R error, bare Si | R error, 100 nm PS on Si |
|---|---|---|---|---|
| upright cylinder, H = 6 nm | 4 | – | 0.0 % | 0.0 % |
| sphere | 2 | 1.15 | −0.4 % | +1.9 % |
| sphere | 3 | 1.73 | +1.4 % | +5.0 % |
| sphere | 4 | 2.31 | −4.0 % (χ²ᵣ 31) | −1.6 % (χ²ᵣ 52) |
| sphere | 6 | 3.46 | −39 % | −33 % |
| hemisphere | 2 | 1.15 | −1.1 % | −4.1 % (χ²ᵣ 1.0) |
| hemisphere | 3 | 1.73 | −1.0 % | −7.3 % (χ²ᵣ 1.5) |
| hemisphere | 4 | 2.31 | −5.1 % | −16 % |
| hemisphere | 6 | 3.46 | −24 % | −43 % |

- For the cuts in this table the EIA radius is within about 5 % up to q₊R ≈ 1.7 for spheres and ≈ 1.2 for
  hemispheres. Section 9.13 gives the distribution of errors over simulated cuts.
- Beyond that the error depends on the unknown substrate, sign included, so it cannot be corrected afterwards.
  χ²ᵣ usually shows it, though not for the hemispheres on PS in the table. On bare Si hemispheres stay within 3 % up
  to q₊R ≈ 2.0.
- D and σ_nn/D stay within 1 % in every case: the spacing comes from the structure factor.
- With α_i and α_f entered, Fitting shows q₊R of every sphere under the result, as information. Predict parameters
  fitted at q_z = 0 flags a sphere above q₊R 1.7 when it knows the cut's angles (*qzR*, section 9.13).

**Hemispheroids.** The family *Hemispheroid* (9.4, 9.14) models islands with their base on the substrate. Its height
needs the angles of the cut. On simulated cuts as above (four-term DWBA on Si, a radial paracrystal of D = 20 nm, 10⁵
counts at the peak, the substrate known), fitted from a = 1 and R 15 % too large, one horizontal cut at the Yoneda angle
gives a = 0.594 ± 0.004, 1.008 ± 0.003 and 0.380 ± 0.021 for (R, σR/R, a) = (6 nm, 0.15, 0.6), (6 nm, 0.15, 1.0) and (4
nm, 0.2, 0.4), and R within 0.1 % (one fit 2–5 s); with a held at 1 the fit is poor (χ²ᵣ 75 and 31 for a = 0.6 and 0.4).
Local steps from a far value reach a poorly, so Refine compares the curve at a = 0.1, 0.17, 0.28, 0.45, 0.75, 1.25, 2
and 3 (the other values as they are, the scales solved) and refines from the value given and from up to three values of
that comparison more than a factor 1.25 away from it: its lowest local minimum, the lower of that minimum's two
neighbours, and the next minima. After these refinements it compares the same values again, at the values found so far,
and refines from up to three more that lie more than a factor 1.25 from every value already tried, with the
evaluations left; it keeps the lowest χ². The comparison alone is not used as the start: at values that are themselves off (R and D of a fit without S(q)) it pointed to a = 3 for islands
of a = 0.6, and near its bottom it is flat, so a second minimum can lie between two of its values. From a = 1 alone, a
local fit ended at a = 1.70 (χ²ᵣ 545) for R = 10 nm and a = 0.2, and used up its evaluations near a = 0.21 for R = 8 nm
and a = 0.15; with the further starts it gives 0.197 ± 0.004 and 0.139 ± 0.008 (about 4 and 5 s). Fit Several Curves
Together does the same with the residuals of all its curves added. A horizontal cut without angles fitted with a
vertical cut (9.18; α_i = 0.4°, α_f up to 1.3°) ended, from a = 1 alone, at a = 1.17 (χ²ᵣ 1.37) for R = 8 nm and a =
0.15, and at 0.46 ± 0.04 (χ²ᵣ 1.05) for R = 5 nm and a = 0.2; with the further starts it gives 0.21 ± 0.07 and 0.202 ±
0.018 (about 1 s). The height shows through the phases Q H of the paths (Q₊ = k_i + k_f = 0.58 nm⁻¹ here), so low,
narrow islands leave it open: for R = 3 nm and H = 0.9 nm a stopped at its lower limit 0.1 without an error, and for R =
2.5 nm and H = 1.25 nm it came out as 0.47 ± 0.24, whereas R = 5 nm with H = 1.0 nm gave 0.225 ± 0.017 (true value 0.2).
With r free (two paths, an unknown substrate), R stays within 1 % but a trades off against r (its 1σ from ±0.1 to not
determined). In these cases choose the substrate, or fit the vertical cut as well (9.18).

**Lying cylinders.** Curves of rods with R = 4 nm, σR/R = 0.1 and σL/L = 0.2 (held) in the effective interface, from
q = 0.1 to 2 nm⁻¹ (2π/q_min = 63 nm) with Poisson noise, refined from R = 5 nm, σR/R = 0.2 and L = 50 nm with the
background and resolution free: at 10⁵ counts at the top L comes back within 1 % for L = 10–50 nm and R within 0.3 %
(one fit 1–3 s); at 10³ counts within 5 % for L = 10–30 nm, while L = 50 nm gives 53 ± 4 and 68 ± 18 nm. Longer rods
show only through the lowest points: at 10⁵ counts L = 100 and 200 nm give 106–108 ± 10–11 and 165–225 ± 32–49 nm, which
the results mark as beyond 2π/q_min, and L = 400 nm is *not determined*; at 10³ counts every L from 100 nm on runs to the
upper bound, *not determined*. The lengths are compared twice (as H/R above) because at a radius 25 % off the shortest
rods compared best whatever their length: at 10³ counts with L = 50 nm, the first comparison alone gave L = 14 ± 1 nm
(χ²ᵣ 1.15), the second gives 68 ± 18 nm (χ²ᵣ 0.95). Fit Several Curves Together does the same.

**Two paths with a free reflection coefficient.** In *Grazing incidence and substrate* (Model step), α_i, α_f and λ
of the cut switch spheres to the two terms that dominate:

```text
A = f(√(q²+q₊²)R) e^{−iq₊R} + r f(√(q²+q₋²)R) e^{−iq₋R},   r = |r| e^{i arg r}                       (9.29)
|A|² = f₊² + |r|² f₋² + 2|r| f₊ f₋ cos(arg r + 2k_f R)
```

r is a free effective coefficient, so the model needs the measured angles but not the substrate. Free |r| and arg r
to fit them. On the simulated cuts above it brings the radius of spheres and hemispheres with q₊R ≥ 2 back to within a
few percent on both substrates, and also on a dense particle film whose own layer changes the reflection. Its limits:

- Below q₊R ≈ 1.5 the two paths differ too little: r and R trade against each other (R off by +15 % to +38 % at
  R = 2 nm). Use the EIA there.
- Two settings of r can describe a cut equally well with radii about 5 % apart. Refine from the EIA radius, and
  compare a second start with arg r shifted by π.
- r is an effective number: it also takes up r_i, the particle layer and the phase convention. It is not the
  reflectivity of the substrate (a dense film needs |r| > 1; the default range stops at 1).
- With the angles entered and |r| fixed at 0 the sphere is the Born term at the vacuum q_z. It does no better than
  q_z = 0: on Si it is worse from R = 4 nm, because the exit-reflected path pulls the effective q_z below q₊.
- Upright cylinders of one height retain the radial shape (9.28). Random cylinders stay at |q|.

When the substrate is known, Model's **Substrate** supplies the reflection amplitudes for (9.27).
Section 9.17 gives the Fresnel coefficient of a bare interface and the Parratt coefficient of a layered substrate.

Implementation: `src/gimap/features/fitting/domain/fit_model.py` (`grazing`, `qz_plus_r`),
`src/gimap/features/fitting/domain/scattering_model.py` (`sphere_two_path_pd`)

**A measured cut: GALAXI against BornAgain's model of it.** BornAgain's example of the public GALAXI frame (BornAgain
r23, `hardcode_galaxi.py`) has Ag spheres of radius 5.75 nm, buried 18.5 nm deep in HMDSO on PTFE on Si, on a radial
paracrystal (D = 53.6 nm, disorder 10.5 nm) with size–spacing coupling κ = 17.5, in the DWBA of the layer stack. With
the example's optional log-normal sizes (median 5.75 nm, σ of ln R = 0.4), BornAgain 24.1 describes the Yoneda cut of
Analyze with one scale and one background at χ²_red = 2.1 above q = 0.3 nm⁻¹; with one size, at 22.

- Fitting describes the measured cut with a sphere and a paracrystal at χ²_red ≈ 1.1 (EIA or two paths, LMA or
  DA): R = 9.4 to 11.5 nm, σ_R/R = 0.17 to 0.35. On BornAgain's model, simulated on the same cut with the counts of
  the measurement, it finds the same: R = 8.5 to 10.0 nm, σ_R/R = 0.18 to 0.35.
- These R lie between the number mean of the log-normal (6.2 nm) and its R⁶-weighted mean (16.3 nm), as a Gaussian on
  intensity weights fitted to a broad log-normal does; σ_R/R is close to the log-normal's relative spread, 0.42.
- The cut shows no correlation peak and does not determine D: the fitted D ends anywhere from about 200 to 3000 nm.
  With D and the disorder held at BornAgain's values, χ²_red rises to 6 to 22: the paracrystal of (9.12) has no
  size–spacing coupling, which damps BornAgain's S strongly at κ = 17.5.

The scripts are `physics/galaxi_bornagain.py` and `physics/galaxi_ba_model.py` of the GIMaP paper's materials.

### 9.11 The three-population model

**The habit.** Yoneda cuts of nanoparticle films are often fitted with three populations of upright cylinders,
a large, a medium and a small one, usually with a paracrystal on the main population.

**Why three.** The cut spans about two decades in q, and each part is dominated by something else:

- low q: the tail of the direct and reflected beam, roughness, aggregates;
- around the structure peak: the particles and their spacing;
- high q: the decay of the form factor.

One population per window lets each window be described without pulling the others. The fit converges, and the
residuals become flat. Some films do contain several sizes (primary particles and clusters in sputtered or sprayed
films), but a good three-population fit does not show that by itself.

**What each population takes up.** Simulated film: spheres R = 4 nm on Si (σ_R/R = 0.15, D = 12.8 nm,
σ_nn/D = 0.2), four-term DWBA, resolution 0.005 nm⁻¹; fitted with three upright cylinders in the EIA (Search,
then Refine):

| Population | What it became | What it means |
|---|---|---|
| main, with structure factor | D within 0.2 %, σ_nn/D within 0.01; R 4–9 % low | spacing and disorder are measurements; R carries the shape difference (cylinder for sphere, 9.10) |
| same size, no structure factor | appears when the true film follows the decoupling approximation or has truncated particles; takes 40–60 % of the intensity below 0.15 nm⁻¹ | the part of the same particles' scattering that the spacing does not modulate (⟨\|F\|²⟩ − \|⟨F⟩\|², from size spread and imperfect order); not a second kind of particle. *Coupling* DA of the main population describes it directly (section 9.5) |
| large, no structure factor | R of tens to hundreds of nm or σ_R/R at its limit of 1; takes the low-q upturn | roughness, beam tail, aggregates; its R has no meaning; with the low-q term free it is mostly redundant |
| small, narrow | R ≈ 2 nm with a few % of the intensity even though the film has no small particles | compensates the form-factor shape at high q (q_z, DWBA, particle shape); real small clusters would look the same |

**How to read a three-population fit.**

- Take D and σ_nn/D of the population with the structure factor as results.
- Take its R with the shape caveat of section 9.10.
- Take the other two populations as descriptions of their q windows. Read them as particles only with independent
  support: SEM or AFM, the same population at another α_f, or a size that evolves smoothly in a series.

### 9.12 fit1d (removed in 0.2.0)

*Predict parameters (fit1d)* was a separate kit (`utils/gisaxs1d_gui_kit`) with its own model, network and
least-squares fit, offered by the Fit step and the 1D Predict window in versions before 0.2.0; *Predict parameters*
(section 9.13) takes its place. Its benchmark on the held-out curves of `tools/benchmarks/recovery_cases.py`, which section 9.13 compares
with, runs with a copy of the kit in `GISAXS1D_KIT_HOME` (`tools/benchmarks/fit1d_recovery.py`, stored summary
`tools/benchmarks/history/fit1d_recovery_summary.json`; [README](../tools/benchmarks/README.md)).

### 9.13 Predict parameters

*Predict parameters* compares particle compositions on a measured cut. A network trained on simulated cuts proposes
compositions and starting values. Bounded least squares refines them. Importance samples from all retained starts
of a composition give one estimate of its evidence. Each solution receives a share of its composition's weight.
When sampling fails, the comparison uses the lowest BIC found for each composition.

**Compositions and values.** A composition is one to three populations, listed by increasing mean radius. Each is a
sphere, an upright cylinder or a random cylinder, with or without the paracrystal of section 9.5: 258 compositions in
all. Sizes are Gaussian by number (section 9.3), and the coupling is the LMA. A population has R and σR/R, h/2R and
σh/h (random cylinders), and D/2R and σnn/D (with a paracrystal). The cut adds the beam tail's width w (with ν = 2), the
diffuse term's w_d and H (section 9.2), the Gaussian resolution σ_q of the particle terms and the amplitude τ of a smooth multiplicative model
error exp(Σ_k b_k B_k(x)), b_k ~ N(0, τ²), over 8 cubic B-splines in x = ln(q/q_min)/ln(q_max/q_min). The network
does not propose the scales (every population's Int, the A of the tail and of the diffuse term, the background): they are solved for every set of
the other values.

**What the network sees.** Everything is dimensionless: q̃ = q/q_max, lengths × q_max. The model depends on q·R only
(given q_z/q_max and σ_q/q_max), so one network serves cuts at any distance and energy. The window is the measured q
range, with ρ = q_max/q_min at most 300 and at least 10; points below the window are left out and counted. The curve
is binned on 128 logarithmic points: a bin holds the σ-weighted mean of its measured points, and a bin without points
is masked. The network reads ln I relative to its median, ln(σ/I), the mask and the position. It is also told ln ρ,
q₊/q_max and q₋/q_max and whether both angles are known (q₊ = k_i + k_f and q₋ = k_i − k_f, vacuum, encoding 6). The
training curves with both angles have two sphere paths and a free r (section 9.10). On a known substrate the same
network proposes values, and the four-path likelihood below weights them.

**The prior.** The parameter coordinates are uniform over their ranges. R̃ is log-uniform from 0.5 to 5ρ, every
population above the previous one (by stick-breaking). The other ranges: σR/R 0.02–0.5; h/2R 0.1–10, with h̃ ≤ 200
and R̃ ≤ 50 for random cylinders; D/2R 1–20; σnn/D 0.02–0.5; w from 0.03 to 1 q_min (log); w_d from 0.03 to 3 q_min (log); H 0–1; σ_q/q_max
10⁻⁴–10⁻² (log); τ 0.003–0.15 (log). The scales are uniform from 0 to 10 times the curve's maximum. For a sphere at
level 3 the complex reflection coefficient r is uniform in area on |r| ≤ 1. An equal-area map takes the flow's two
square coordinates onto this disk. The prior density in (Re r, Im r) is 1/π there, or 2a for the magnitude a = |r|
with an independent uniform phase. The beam tail's width stays below the first point, so that it adds a q⁻² wing.
The knee w_d = 1/ξ of the diffuse term lies at most at 3 q_min, so that it describes correlations longer than the
window resolves; shorter ones belong to the populations.

**The network** (`src/gimap/features/fitting/domain/posterior/flow.py`):

- a 1D CNN (four stages of two convolutions and a pooling, 32–128 channels) and two dense layers give a summary h of
  the curve and its conditions;
- a head gives the probabilities of the 258 compositions from h;
- for a composition, a conditional normalising flow — ten rational-quadratic spline couplings (Durkan et al. 2019),
  10 bins on [−6, 6], conditioners of two layers of 256 — maps the values (the logit of their position in the box)
  to a standard normal. Values a composition does not have are set to 0 before every conditioner and never moved, so
  the density of the others is exact; sampling runs the couplings backwards.

It was trained by maximum likelihood (neural posterior estimation), with the cross-entropy of the head, on 5 million
simulated cuts of `cut_model` (`tools/ml1d`, `prior_v4.json`). Of these, 40 % are at the effective interface, 18 % at
the Born term of a q₊/q_max from 0 to 1 and 42 % with two paths (q₋ = q₊ × U(−0.5, 0.9), real and imaginary r drawn
from [−1, 1]²). Every population's term is computed on 8 points per bin, averaged as a measured bin is, and convolved
with the cut's resolution. Every batch draws anew the populations' shares (2.5 decades), the amplitudes of the tail and the diffuse term (each
10⁻³–10 times the particles at q_min), the background,
the model error, 100–1000 measured points (linear or logarithmic in q), Poisson counts (10²–10⁷ at the highest point)
and gaps. Training took 30 epochs (2 h) on one GPU. The weights (13 MB, float32) come with GIMaP with their SHA-256
and model card. GIMaP evaluates them with numpy, so neither PyTorch nor TensorFlow is needed.

**From the proposals to the solutions** (`posterior/infer.py`, `laplace.py`, `refine.py` `predict`). The Fit step
has one path. **Particles** chooses the compositions: *The particles in Model* (their families and whether each has
the paracrystal, in the order of their radii; with an empty Model it takes the next choice), *Spheres and upright
cylinders (1–2)* or *Any particles (1–3)*.

1. The compositions: that of Model, or the head's four most probable among the choice and its most probable of every
   number of populations among them (`infer.PER_COUNT`). The head often prefers one number of populations, and a
   composition that is not tried cannot be chosen.
2. For each composition, N = 1000 samples of the flow (300 for a composition with a random cylinder). For each
   sample, the terms of cut_model are computed on the measured points (with the sample's resolution) and the scales
   by non-negative least squares. On a cut with two paths, every sphere sample has its own r. The likelihood is
   Gaussian in σ, with the model error integrated out exactly (Woodbury identity) and the scales integrated out under
   their uniform priors (Laplace for the positive ones, a half Gaussian for those at 0). The weights are L·π/q. On a
   bright curve the likelihood is far narrower than any proposal amortised over all curves: the weights sit on a few
   samples (effective sample size of order 1), which only point at the modes. Without σ in the file, σ is a relative
   error from the scatter of ln I about its local trend (the robust second difference; at least 1 %).
3. The samples fall into modes: radii and distances 10 % apart, or spreads 0.05 apart, start a new one. Least
   squares (section 9.8; σ_q free) refines the up to three heaviest modes of each composition from their heaviest
   sample. It also refines the up to three modes of the weights tempered to 50 effective samples (w^β, the largest
   β ≤ 1 that gives them) whose heaviest sample is another one. On a bright curve the weights sit on one or two
   samples, and a mode the network proposed with a slightly lower likelihood would otherwise never be refined. Every
   population is held to the prior's box: R from 0.5/q_max to 5/q_min, the spreads 0.02–0.5, D/2R and h/2R in the
   prior's ranges at the current radius, with the random-cylinder size limits and the radius order of sampling.

   On a cut with two paths, r is free in least squares (|r| ≤ 1, its phase within ±π of the start's) and goes with
   the solution's model into Model. For sphere fits with two paths the sampled |r| and phase are summarized; phase
   quantiles use the 2π branch centred on the refined phase.

   Two more kinds of start are added. The moves (`posterior/moves.py`): a population's paracrystal peak fixes its D to
   a fraction of a per cent, while its form factor fixes R only loosely. Another R at the same D, or the paracrystals
   of two populations exchanged, often describe the curve as well, and the network seldom proposes them. For the two
   best compositions (by BIC) of two or three populations, each of their two best solutions gives two more starts.
   Every population's R × 0.5 and × 2 at its D, and every pair's (D, σnn/D) exchanged (where the radius order and
   D ≥ 2R still hold), are scored by χ² with the scales solved; the best two are refined. The search: when no solution
   of one of the two best compositions (by BIC) refines below χ²/N = 2, the network's proposals have missed the curve.
   One search of the ranges (section 9.8), started from its 16 heaviest samples, is then added.

   A composition with a random cylinder gets neither the tempered modes nor the moves: its least-squares fits take
   20–30 s each. The network weights and these first least-squares fits use the counting errors. The reported χ²ᵣ is
   evaluated with those errors.
4. From here on the σ of every point includes a model error of 5 % of its intensity, σ_m² = σ² + (0.05 I)²
   (`refine.MODEL_ERROR_FLOOR`; *The model error* below). Each candidate is refitted with σ_m and ranked by
   BIC = χ²_m + k ln N, where χ²_m is the minimized sum of squared residuals in σ_m, k the number of free values
   including the scales, and N the number of fitted data points. The σ_m fit starts from the candidate's
   counting-error fit and can reach a lower minimum. When its χ²ᵣ with the counting errors is more than 1 % below that
   of the counting-error fit, the counting-error fit is repeated from it (`prediction.counted_again`); the repeat is
   kept when its χ²ᵣ is lower, and replaces a converged fit only when it converged too. The counting-error fit, which
   gives the displayed values and χ²ᵣ, is thus not left in a poorer local minimum. Solutions more than 20 above the
   best are dropped. Around each of the others (at most four) the posterior is sampled by population Monte Carlo, in rounds of 400
   samples. The first round is a Student t (5 degrees of freedom) over the values the curve constrains. Its scale
   comes from the Gauss–Newton curvature of the residuals plus the prior's, inflated by 1.4 (and by √(χ²/N) on a
   curve the model does not describe within σ). The other values (an absent tail, a resolution at its bound, τ) come
   from piecewise densities that a scan of the likelihood along each sets. Each later round is a Student t over all
   values together, the scanned ones and τ included, with the mean and the covariance (inflated by 1.4) of all samples
   so far, their weights tempered to two effective samples per value. It follows a posterior that lies away from the
   least-squares optimum, or along a direction the first round has no width in (a spread at its bound that trades
   against the radius). Up to eight rounds run (three for a composition with a random cylinder), until 200 samples
   are effective at that start.
5. Pool all the draws for each composition c. Index the sampling rounds over *every* retained start by j.
   Proposal qⱼ generated mⱼ draws, and M = Σⱼ mⱼ. In the sampler coordinates z, use the same mixture density
   at every draw (deterministic-mixture multiple importance sampling).

   ```text
   q_mix(z) = Σⱼ (mⱼ/M) qⱼ(z)
   wᵢ = L(data | zᵢ, c) π(zᵢ | c) / q_mix(zᵢ)
   Z_c = (1/M) Σᵢ wᵢ                  P(c | data) = Z_c / Σ_b Z_b
   ```

   The retained compositions have equal prior probabilities. Assign each draw to the start that generated it.
   The share of solution s within c is Σᵢ∈s wᵢ / Σᵢ wᵢ. Its reported weight is that share times P(c | data).
   When starts cover the same peak, their individual shares depend on the proposals and still sum to their
   combined share. Conditional quantiles use the draws assigned to s.

**BIC fallback.** If any retained composition has fewer than 10 effective pooled samples or a retained solution has
no local sampler, all compositions receive BIC weights. For each composition take B_c = minₛ BICₛ over its
solutions. Normalize exp(−B_c/2) across compositions. Within c, normalize exp[−(BICₛ − B_c)/2] across its
solutions to divide that weight. Finding the same optimum twice leaves B_c unchanged. On this branch the flag
is *bic* and the reported intervals use the least-squares errors with σ_m (section 9.8).

**What the reported numbers measure.** The composition weight includes every retained solution, also those below the
display cutoff. The record names the comparison and the interval source separately. Intermediate results pool the
starts sampled so far and normalize over the compositions available at that point. The evidence uses the original
weights, and the pooled ESS = (Σw)²/Σw² governs the composition comparison. A solution with a conditional ESS below
50 takes its sampled quantiles from tempered weights. Beside the least-squares value and its reported interval,
**posterior median** gives the weighted 50th percentile with the original 16th and 84th percentiles, before the
interval is extended to the optimum. These entries are empty where sampling gave no local posterior. Scales and
background are solved for each sample and have no sampled marginal.

The Monte Carlo range of a composition's probability comes from a bootstrap. In each replicate, resample mⱼ
corrected weights with replacement within each proposal round j, compute Z*_c as their pooled mean and normalize the
Z*_c across compositions. Repeat 200 times with seed 7529. The 16th and 84th percentiles of the resulting
probabilities give the Monte Carlo range; the sample standard deviation of log Z*_c estimates the Monte Carlo error.
Both hold for the proposals observed: they leave out missed modes and other sets of adaptive proposals. Where a local
sampler is missing, the record names the network estimate using counting errors. BIC weights have no evidence-based
probability range.

**Solutions and flags.** Every solution with a normalized weight of at least 1 % is returned, in descending order.
Each carries the refined values with their least-squares errors (9.8), the posterior median and intervals, χ²ᵣ, its
probability and flags. The most probable goes into Model, the others to **Other solutions**. The displayed fit
normally uses the counting errors. When it falls outside the sampled 95 % limits and a refit with σ_m puts more of
its population parameters within those limits, the refit is selected and flagged *model_error*. An interval always
holds the displayed value: it is extended to the displayed optimum. A value the curve does not see at all (the shape
of a population whose amplitude is 0) has no least-squares error. The flags:

- a value at a bound of its range;
- *unconstrained*: its 68 % interval covers more than 0.7 of the prior's range;
- strongly correlated pairs (beyond ±0.95);
- few effective samples (below 50): the intervals are then taken with the weights raised to the largest power β ≤ 1
  that gives 50 effective samples, which moves them towards the wider proposal;
- *bic*: the composition weights are BIC weights (above);
- *large* and *small* for a population whose size the measured q range does not show. *large* (q_min·R ≥ 0.7): its
  Guinier region lies at or below the lowest q, and the decay the curve shows is also what roughness or a rise at low
  q produce; on simulated curves with roughness, such an extra population sometimes takes up the roughness. *small*
  (q_max·R < 1): it acts as a smooth background;
- *model_error*: the displayed fit is the refit with σ_m;
- *second_search*: a second search of the same composition places this R or D elsewhere (below);
- *qzR* and the other flags of the substrate levels (below).

**Second search.** With two or more populations on one cut, intensity can pass from one population to another:
another radius of one population, with another distance, can describe the curve about as well, and which of these
minima steps 1–5 report then depends on the network's random draws. On the public GALAXI cut, runs with other seeds
report other radii, each with a narrow interval. When the most probable solution has two or more populations and no
random cylinder, Predict therefore repeats steps 1–4 for its composition alone with the next seed, but without sampling
the posterior (its solutions are compared by BIC), and keeps every solution found (`prediction.second_searched`). A radius R or distance D of the
reported solution is not determined when a solution of that search

- has a BIC at most 2 ln 100 ≈ 9.2 above the reported solution's (a solution so far above has 1 % of the reported
  solution's BIC weight), or a lower one,
- gives the value more than 25 % away from the reported value, and
- places it outside the reported 95 % interval.

The flag *second_search* names each such value. The record keeps the other value and that solution's BIC minus the
reported one's (from the solution with the lowest BIC). The value is reported as not determined, with both values
and without its interval, which measures only the width of the reported minimum. The ranking, the weights and the
reported values remain those of the first search. On the 64 synthetic two-population cuts of the posterior benchmark
fitted with the true composition (`tools/benchmarks/posterior_recovery.py`, archive `posterior_r17_fresh`), the
reported solution put a radius more than 15 % from the truth on 8 cuts, and the second search flagged 5 of
them. It also flagged 18 of the 56 cuts whose radii lay within 15 %: there another solution fits about as well
with other values, and the curve alone does not decide between them. A value it does not flag is not thereby
confirmed: on 3 of the 8 cuts with a wrong radius it flagged nothing. On those cuts, where only the true composition was tried, it added a median 40 % (quartiles
28–58 %) to the time of the run; on the public GALAXI cut, with the composition chosen by the network, 15–32 s to
runs of 111–161 s.

Predict searches its prior range for each proposed parameter and keeps supplied level-4 upright-cylinder heights and
widths fixed. **Refine the values in Model** afterwards uses Model's fixed values and ranges.

Time per curve on one core (Intel Core i9-13900HX): about 6 s with the composition given and about 26 s choosing
among one or two populations (`tools/benchmarks/posterior_timing_summary.json`). Choosing among one to three spheres
and upright cylinders takes roughly 30–70 s, a few minutes when random cylinders are among the choice, and about 2.4
times as long with both angles (two paths). When the most probable solution has two or more populations, the second
search adds to this (above: a median 40 % with the composition given, less when the network chooses it).

Steps 2–4 use Model's coupling (DA) and legacy size law (the log-normal parameterized by its mean). For the other
number distributions of manual fitting, Predict uses its Gaussian, except for upright cylinders given a height
distribution at level 4. The network, trained on the LMA and Gaussian sizes, then only proposes, and the weights
correct it.

**Substrate levels and the flag *qzR*.** The information available about the cut determines its scattering model.

1. the effective interface, the form factor at q_z = 0 (the default; no angle needed);
2. the Born term at the cut's vacuum q₊ = k(sin α_i + sin α_f) (q_z alone: *Cut qz* of the 1D Predict window);
3. the two paths of spheres, the Born term and the exit-reflected path with a free r (both angles: α_i, α_f and λ
   under Model ▸ *Grazing incidence and substrate* on the Fit page), for an unknown substrate.
4. the four DWBA paths of equation (9.40) with α_i, α_f, λ and a known substrate. For each proposed sphere radius,
   the form factor uses P = ⟨|A|²⟩/⟨V²⟩ and, for DA, C = |⟨A⟩|²/⟨V²⟩, where A is the coherent sum of the four
   volume amplitudes at that radius. The fixed r_i and r_f come from (9.41) for a bare interface or (9.41a) for
   a stack. Refinement, amplitude fitting and posterior sampling use this geometry. The resulting intervals are
   conditional on the angles and the supplied optical constants and thicknesses.

At level 4 the proposal still receives q₊/q_max and q₋/q_max. Its two sampled coordinates for the free r enter
only the proposal correction. The likelihood is constant in these coordinates and their normalized prior integrates
to one. Local posterior sampling omits both coordinates and their prior factors.

For upright cylinders the horizontal scale absorbs the common axial intensity. At level 4 a given independent height
distribution multiplies the DA coherent term by |⟨G(H)⟩|²/⟨|G(H)|²⟩ (section 9.5). The ratio is one for fixed height.
For **The particles in Model**, the prediction record keeps each upright cylinder's supplied height and width together
with its size law and LMA or DA setting. For example, a lognormal specified by its median keeps the standard deviation
of ln(height) as its width. Refinement keeps these inputs fixed and preserves the order of populations by radius.
The posterior check reads the same inputs from the saved solution.
At all levels the likelihood and refinement apply the same Gaussian resolution to the particle terms.
Widths σ_q up to one quarter of the smallest positive spacing between fitted q values are treated as sharp.
For larger widths the two stages use the same convolution table over the fitted q range.
For randomly oriented cylinders, sampling and refinement both average the form factor at |q| = q at
levels 1 and 3, and at |q| = √(q² + q₊²) at levels 2 and 4 (q is the in-plane magnitude).
Level 4 includes only the direct Born path for these cylinders. It omits their reflected-wave interference.

For spheres at level 1, the median radius error stays within about 5 % up to q₊R ≈ 1.7; single fits can exceed it.
Above q₊R 1.7, on simulated four-term DWBA cuts on Si, the median error of R is 10–23 % at level 1, 4–34 % at level 2
and 4–8 % at level 3. DWBA programs such as BornAgain and IsGISAXS evaluate the terms with the substrate's refractive
index and need no such approximation, so GIMaP says when it matters:

- A solution fitted at level 1 whose sphere or random cylinder has q₊R above 1.7 (R its radius, the populations
  numbered as for *large*) gets the flag *qzR* (`refine.interface_flags`, `refine.QZR_LIMIT`): *R (n): q_z·R is
  above 1.7 at the cut's q_z, where the form factor at q_z = 0 (the default effective interface) biases the radius,
  usually too small; give both angles of the cut (αi, αf) so that spheres are fitted with the exit-reflected path
  (random cylinders stay at q_z = 0)*. This flag applies only at level 1.
- Automatic analysis uses level 4 when it knows the substrate, α_i, λ and the cut's Yoneda exit angle α_f. With the
  same geometry and an unknown substrate it uses level 3. For a cut away from the Yoneda band or without α_i, the fit
  uses level 1 and has no measured q₊ for these flags. The report records the level and the source of q₊ (section
  14.10).
- The Fit page and the 1D Predict window take the level from the angles they are given. A curve file does not carry
  the angles of its cut. At level 1 the measured q₊ can be entered separately for the flags on reflected-beam data;
  the fit still evaluates the effective interface at q_z = 0.
- For a sphere or random cylinder on a reflected-beam cut fitted at level 1 or 2, `qzR_cov:R_n` marks the intervals
  as not calibrated above q₊R = 1.2: on simulated DWBA cuts at q₊R 1.2–1.7, the 68 % intervals hold the true radius
  in only 20–24 % of cases. Level 2 adds `qzR_fail:R_n` above 2, where its model error becomes strong: use level 3 or
  a four-term DWBA fit. Level 3 raises `qzR_cov:R_n` above q₊R = 1.7. These sphere thresholds also apply to random
  cylinders, as a precaution. The flag's sentence offers the four-term DWBA only on a bare substrate of known material
  and asks for the two χ²ᵣ to be compared: its fixed reflection coefficients describe a film or oxide under the
  particles only when that layer is entered (section 9.17).
- At levels 2–4, an upright cylinder with fitted q₊R > 2 receives `cyl_sphere:R_n`: its radial profile can fit the
  scattering of spheres of a similar radius, also at level 4 with the known substrate (see the
  [paired benchmark results](../tools/benchmarks/README.md)). The horizontal cut alone leaves the cylinder height
  undetermined. At any level, a random or upright cylinder with a known height also receives this flag when
  q₊R > 1.2 and 0.8 ≤ h/(2R) ≤ 1.25.
- At level 3, a curve without a reflected wave can be described as well by a sphere of about half the radius with a
  strong r. At the Yoneda angle of the substrate |r_f| is near 1 and the reflected wave strong; on a cut well above
  the critical angle it is weak, and a solution with a large |r| and a small sphere there is suspect. Fix `refl_amp`
  to the substrate's |r_f|, or to 0, and refine. With broad sizes and α_f at the critical angle (the public GALAXI
  cut), the free r can also take up what the sizes and the paracrystal should describe. Check such solutions, which
  carry flags (*at bound*, *large*, *unconstrained*), against what is known of the sample.
- The Born-approximation flags apply to levels 1–3. Level 4 already includes the reflected sphere amplitudes.
- Predict assigns the flags after fitting. The fitted values, intervals and probabilities depend on the substrate
  level used.

**The model error.** A model error per point says how well the model can describe a measured cut. Without it, the
68 % intervals are too narrow on simulated curves that Fitting's model describes closely but not exactly: the values
the curve fixes sharply, above all D and σnn/D, move by more than the counting errors allow. 5 % is the smallest
floor at which the 68 % intervals hold the truth in at least 68 % of the cases on the simulated calibration curves, both
in Fitting's own model and with a beam tail, roughness and resolution. On the benchmark curves with these effects the
intervals of R hold the truth less often (*Benchmark* below). Steps 1–3 keep the counting errors, because the floor there leads some fits into
other modes. On curves that the model describes exactly, the 68 % intervals are therefore conservative.

The floor was calibrated on a **linear grid** of 397 points from 0.02 to 2 nm⁻¹ (Δq = 0.005 nm⁻¹; on average 198.5
points per decade). To compare the sampling at a feature, the report gives the number of points in the fitted window
and Δq at the measured intensity maximum, in nm⁻¹ and as a multiple of 0.005 nm⁻¹. This Δq is the mean of the gaps to
the nearest distinct |q| on each side, or the one gap at an endpoint. A log-binned cut can have several times the
validation spacing near its maximum. Below 80 fitted points, check that the features are resolved. Above 400,
importance sampling may fall back to a BIC comparison: a narrower fitting range, over the q where the curve has its
features, fits fewer points.

**Benchmark.** On 200 simulated cuts that the network was not trained on, half in Fitting's own model and half with
a resolution, a beam tail and roughness, the most probable solution has the true composition in 83 % and 65 % of the
cuts. With the composition given, the median error of R is 0.4 % and 1.9 %, and the 68 % intervals hold the true R in
79 % and 45 % of the cases. The head alone often ranks another composition first: many compositions describe a cut
about equally well, and the likelihood decides among the head's most probable. The runs, their summaries and the
scripts are in `tools/benchmarks/` ([README](../tools/benchmarks/README.md)).

Implementation: `src/gimap/features/fitting/domain/posterior/`, `application/single_predict.py`,
`infrastructure/adapters/posterior_job.py`; training and checks: `tools/ml1d/`; benchmarks:
`tools/benchmarks/posterior_recovery.py`, `posterior_pairs.py`, `summary_tables.py`, `v5_recovery.py`,
`galaxi_posterior.py`.

### 9.14 Models for manual fitting

Refine and Search also fit the models below. Predict parameters does not propose them: it knows only the families it
was trained on (sphere, random cylinder, upright cylinder, each with or without the 1D paracrystal, 9.13). In the
Model step they are the families **Core–shell sphere**, **Hemispheroid** and **Lying cylinder** and, with **S(q)** on, the
**Interference** choices **2D hexagonal paracrystal** and **Hard spheres (Percus–Yevick)**. The LMA and the DA (9.5)
apply to every interference function. Each is unit-scale like the others: a form factor is 1 at q = 0, a structure factor → 1 at
large q.

**Core–shell sphere.** A core of radius R (its size distribution as chosen in **Sizes**, 9.3) inside a shell of fixed
thickness t; the core's scattering contrast is ρc/ρs times the shell's (0: a hollow shell; 1: a homogeneous sphere of
radius R + t):

```text
A(q; R) = R_s³ f(q R_s) + (ρc/ρs − 1) R³ f(q R),   R_s = R + t,   f(x) = 3 (sin x − x cos x)/x³          (9.32)
P̂(q) = ⟨A²⟩ / ⟨A(0)²⟩,    C(q) = ⟨A⟩² / ⟨A(0)²⟩      (number averages over R)                          (9.33)
```

This is SasView's `core_shell_sphere` with ρc/ρs = (ρ_core − ρ_solvent)/(ρ_shell − ρ_solvent) (Guinier & Fournet,
1955). It is evaluated at q_z = 0 (the effective interface; the angles of *Grazing incidence and substrate* do not
apply). The quadrature over R is that of 9.3 (Gauss–Legendre panels following q_max times the width of the distribution),
without the envelope at large q. With *Gaussian, by intensity* the intensity weight of a core radius is taken as R⁶
(the core's V²), an approximation: V² of a core–shell particle depends on t and ρc/ρs too.

**Hemispheroid.** Islands with their base on the substrate: base radius R (its size distribution as chosen in
**Sizes**), height H = a R with **H/R** = a the same for every size (default 1, a hemisphere; range 0.1–3), on the paths
of the cut (9.10a–c). Metal islands grown by sputtering or evaporation flatten as they grow (a < 1). In the effective
interface (no α_i, α_f) a hemispheroid scatters like a sphere of radius R, and H/R is left out of the fit (the Model
step says so under the card); with the angles it is fitted from a horizontal cut, best with a known substrate (9.10),
and from a vertical cut (9.18). Refine also starts from the H/R that compare best among eight values (9.10). The results
give the height H = a R with σ_H² = a² C_RR + R² C_aa + 2 a R C_Ra from the covariance of R and a (`island_heights` in
the exported record), for a fit that took a. Switching an upright cylinder with a height to a hemispheroid starts H/R at
h/R. The contact limit of the paracrystal uses the base radius (D ≥ 2R).

**Lying cylinder.** Rods or wires lying flat on the substrate at a random azimuth (nanorods, nanowires, cylindrical
domains lying in the plane): radius R (its size distribution as chosen in **Sizes**) and length **L**, the same for
every radius (default 50 nm, range 1–5000 nm), with **σL/L**, the relative spread of the lengths (a Gaussian by
number), held at 0.2 unless it is freed; on the paths of the cut (9.10d–f). The curve shows L between q ≈ 2π/L and
1/R: a curve whose lowest q, q_min, lies above about 2π/L shows only that the rods are at least that long, while R is
not affected. Refine also starts from the L that compare best among R × (1.5, 3, 6, 12, 25, 50, 100, 200) within its
range, compared at the values given and again after a first refinement, as for H/R (9.10). The results say *not
determined* first, in the table and in a line, for an L whose 1σ exceeds a third of L or that stopped at a bound: from
L ≥ π/q_min on they give 2π/q_min and point to the χ² profile of L (Uncertainty and Report), whose one-sided Δχ² = 1
crossing is the lower limit to report for the σL/L held; below it they suggest entering a length known from
microscopy and holding it. An L that is settled but beyond 2π/q_min gets a caution (`rod_lengths` in the exported
record: L, its 1σ, whether it is determined, 2π/q_min). A settled L rests on σL/L when it is held: on synthetic cuts
(R 4 nm, L 20–40 nm, q_min 0.1 nm⁻¹, 2·10⁴ counts) holding 0.2 moved L by 2–21 % from the value with the true
spread of 0.1 or 0.3, and holding 0.1 for 0.3 or the reverse by a factor of 2–3, with χ²ᵣ rising only to 1.5–2.3.
Up to q_min·L = 3 the curve gives σL/L itself (0.10 ± 0.01 and 0.30 ± 0.01 recovered at L = 20 nm), so the results
suggest freeing it there, and otherwise entering the spread from microscopy or reporting the range of L from fits
with σL/L 0.1 and 0.3; the table shows the spread held beside the ±. Once a χ² profile of L has given a one-sided
lower limit, the table's *not determined* gives that limit in place of 2π/q_min. Switching a cylinder with a height h to a lying cylinder starts L at h, any other particle at
50 nm or 4R, whichever is longer. With S(q) on, D is the
distance between rod centres and the contact limit uses the radius (D ≥ 2R), which does not keep rods longer than D
apart; the DA (9.5) takes the azimuths as independent of the positions.

**Hard spheres (Percus–Yevick).** The structure factor of hard spheres of radius R_HS at volume fraction φ in the
Percus–Yevick closure (Percus & Yevick, 1958; solved by Wertheim, 1963, and Thiele, 1963), in the closed form of
Kinning & Thomas (1984) that SasView's `hardsphere` uses:

```text
S(q) = 1 / [ 1 + 24 φ I(x) ],   x = 2 q R_HS                                                              (9.34)
I(x) = ∫₀¹ (α s² + β s³ + γ s⁵) sin(x s)/(x s) ds
     = α (sin x − x cos x)/x³ + β (2x sin x + (2 − x²) cos x − 2)/x⁴
       + γ (−x⁴ cos x + 4 [(3x² − 6) cos x + (x³ − 6x) sin x + 6])/x⁶                                     (9.35)
α = (1 + 2φ)²/(1 − φ)⁴,   β = −6φ (1 + φ/2)²/(1 − φ)⁴,   γ = φ α / 2,   S(0) = (1 − φ)⁴/(1 + 2φ)²
```

Below x = 1 the integral is summed as its Taylor series (14 terms), which avoids the cancellation of (9.35). A new
R_HS is 1.1 × the particle's outer radius; φ is limited to 0.55 (the Percus–Yevick closure is reliable up to about 0.5).
For particles on a surface, S of a three-dimensional hard-sphere liquid is an approximation of their arrangement in the
plane; hard disks in 2D are not in the library.

**2D hexagonal paracrystal.** A hexagonal lattice of nearest-neighbour distance D (lattice angle 120°) whose
neighbours are displaced by an isotropic Gaussian of standard deviation ω = σ·D in each in-plane direction (σ is the
model's σnn/D), with infinite domains, averaged over the in-plane orientation ξ of the domains (Hosemann & Bagchi,
1962; Renaud, Lazzari & Leroy, 2009, Surf. Sci. Rep. 64, 255; BornAgain's `Paracrystal2D` with integration over ξ,
Pospelov et al., 2020, J. Appl. Cryst. 53, 262):

```text
S(q) = (1/π) ∫₀^π s(q D cos ξ) · s(q D cos(ξ + 2π/3)) dξ                                                  (9.36)
s(θ) = Re[ (1 + φ)/(1 − φ) ] = (1 − p²)/(1 − 2p cos θ + p²),   φ = p e^{iθ},   p = exp(−q² ω²/2)              (9.37)
```

s is evaluated as in (9.12), without cancellation near p = 1. The integrand has period π in ξ and is integrated by the
midpoint rule with 3 points per half-width (1 − p)/(q D) of its narrowest peak (a power of 2 per q, 64 to 2¹⁸ points;
the error of the rule falls as e^(−2π·3)). As in BornAgain and IsGISAXS, this product form rises as 1/(q D) towards
q = 0; fit windows with q D ≳ 1.

**Contact.** With **Particles do not overlap** on (the default, 9.15) and both values fitted, the paracrystal's D is
at least 2(R + t) for a core–shell sphere, and R_HS at least the outer radius R (+ t). Both act as inequalities
(9.15). The other families keep D ≥ 2R (9.6).

**Checks** (`tests/test_fit_model_library.py`):

| Model | Against | Agreement (relative) |
|---|---|---|
| Hard spheres, φ = 0.05–0.5 | the 3D Fourier transform of Wertheim's direct correlation function, by adaptive quadrature | 10⁻⁸; S(0) = (1 − φ)⁴/(1 + 2φ)² |
| Hard spheres | SasView's closed form (Kinning & Thomas) | 10⁻⁹ |
| Core–shell, one size | SasView's amplitude with scattering-length densities | 10⁻⁹ |
| Core–shell, Gaussian of R (σR/R 0.1) | the same, averaged by a 4001-point rule | 2 · 10⁻⁵ (P̂ and C) |
| Core–shell, ρc/ρs = 1 and t = 0 | `cut_model`'s sphere of R + t and of R | 10⁻⁹ |
| 2D paracrystal, D 12–35 nm, σ 0.05–0.25 | BornAgain's formula, complex, by adaptive quadrature | 10⁻⁶ |
| 2D paracrystal, D 20 nm, σ 0.1 | a BornAgain 24.1 simulation (Born approximation, particles of 0.5 nm, divided by a dilute layout and by the lattice's density) | 2 · 10⁻³ (skipped without BornAgain) |

Against BornAgain simulations over D = 12–35 nm and σ = 0.04–0.25 the largest deviation is 10⁻⁵–10⁻² (median
10⁻⁶–10⁻³), the largest at the sharp peaks of the smallest σ, where BornAgain's adaptive integration is the coarser.

Implementation: `src/gimap/features/fitting/domain/model_library.py`

### 9.15 Links and constraints between parameters

**Names.** Every parameter has a name: a component's `<key>_<n>` (`R_1`, `sigma_R_2`, `D_1`, `t_shell_1`, `R_hs_2`;
n from 1), a global one its key (`background`, `res_width`). The tooltip of a parameter's name in Model gives it.

**Links.** A parameter can be linked (its **=** button) to another (**Same as**) or to an expression of others
(**Expression…**): `sigma_R_1` shares σR/R of population 1, `2*R_1` sets R₂ = 2R₁, `R_1 + t_shell_1`… Expressions are
numbers, names, + − * / **, parentheses, the functions sqrt, exp, log, log10, sin, cos, tan, abs, min and max, and the
constants pi and e. They are parsed with Python's `ast` and evaluated by this fixed set of operations, never by `eval`
(at most 200 characters; an exponent above 1000 is refused). A linked parameter is not fitted: at every evaluation
the free values are set and then the links in the order of their dependencies (a circle of links is refused). A
linked scale (Int, BG, A) must be linear in the fitted scales it reads (`8*Int_1`, `Int_1*(R_1/R_2)**3`): its term
joins their columns in (9.17), so the scales are still solved exactly; a size linked to a fitted scale is refused. The
error of a linked value comes from the covariance (9.25):

```text
σ_link² = gᵀ C g,    g_k = ∂(link)/∂x_k   (central differences, step 10⁻⁴ × the size of x_k)               (9.38)
```

A linked parameter's own range is not enforced.

**Inequalities.** A constraint `NAME >= expression` or `NAME <= expression` (**Add Constraint…** in the card *Links and
constraints*) keeps a fitted non-linear value on one side of an expression of the others, e.g. `D_2 >= 2*R_2 + 3`. It
acts by a change of variables like the contact D ≥ 2R (9.6): with the other values set, the value is searched between
max(l, bound) and u (≥), or between l and min(u, bound) (≤), on a log scale when its range is; constraints act in the
order listed, after the contact. A constraint on a fixed value or a scale does not act (it stays in the model). A
value that ends at its bound is reported at a bound (9.8). Clearing **Particles do not overlap** switches the contact
of 9.6 and 9.14 off, for models where touching or interpenetrating particles are meant.

Links, constraints and the contact switch are saved with the model (a parameter's `tie`, `constraints`, `contact`;
written only when used) and in the fit's record (`links`). Removing a component drops the links and constraints that
read it and renumbers the names of the later ones. Predict parameters does not use links: its proposals are complete
solutions of the families it knows.

Implementation: `src/gimap/features/fitting/domain/fit_links.py`, `linked_fit.py`, `fit_engine.py`

### 9.16 Uncertainty after Refine and Search

**Correlation matrix.** The covariance C of (9.25) is kept with the fit (its parameter order with it) and shown in
**Results ▸ Uncertainty and Report…** as the correlation matrix ρ_kl (9.26): a heat map with the values (blue −1, white
0, red +1; grey for a direction the curve does not see, whose error is not defined), beside every free and linked value
with its 1σ error and relative error. The pairs with |ρ| > 0.9 are listed; the Results step's own warning uses 0.95.
The record of **Save Data and Fit…** holds the same (`fit.correlation`, `fit.covariance`, `fit.correlated_above_0.9`).

**Beam tail at zero.** When the solver flags a free beam tail amplitude at its zero lower bound and
the width or exponent is free, the fit records a `covariance_warning`. At zero amplitude the measured
curve cannot determine the tail shape, but the Jacobian column for amplitude still depends on that
shape. Different starts can then give similar residuals and different local errors on other parameters.
Compare profiles and fits from several starting values.

**Values not determined.** A free value whose 1σ error is not finite, or — for sizes, spreads, distances and the
tail's shape — larger than 10 times the value, is *not determined by the curve*: ⚠ in the Results table and the report,
`fit.undetermined` in the record. Not counted: values at a bound (said as such), a scale at 0, and the values of a term
whose scale is 0.

**χ² profile.** For one parameter x: x fixed at each value of a grid (by default 15 values over ±3σ around the fitted
value, inside its range; its range when σ is not known, on a log grid when the range spans a decade or more), the
other free values fitted again by Refine, from the neighbouring grid point outwards from the best fit, and

```text
Δχ²(x) = [ Σr²(x) − Σr²_best ] / s²,    s² = Σr²_best / (N − p)                                            (9.39)
```

The 68 % interval is where Δχ² ≤ 1 (linear interpolation between grid points; *open* on a side where the grid ends
first). With χ²_red = 1 this is the usual Δχ² = 1 rule. In units of s², the covariance errors scaled by χ²_red (9.8)
are the linear approximation of this interval: the two agree for a well-determined value, and the profile shows where
they do not (an asymmetric or open interval). With a crossing on one side only, the result is a one-sided limit,
reported as “> low” or “< high”: 1σ, which covers 84 % on its side (the 68 % of the two-sided interval leaves 16 % in
each tail), and the best-fit value is not a result of its own; the 95 % one-sided limit is where Δχ² reaches 2.71,
and when the grid points either side of a limit differ by more than a factor 1.25 the window suggests more points;
with no crossing, the value is not determined over the grid. A grid fit that did not converge can have too high a
Δχ²; the window says whether one is a grid point next to a crossing, where it can move the limit. The window draws grid fits that did not converge hollow and leaves points above Δχ² = 10
out of its automatic view, so that the crossing stays visible; it names the values at a bound in the fit or in a grid
fit with Δχ² ≤ 4, since farther points set no crossing (a term's amplitude at 0 only switches the term off). A grid point with Δχ² < 0 means the fit had not
reached its minimum: Refine again. The profile runs in the background. **Stop** keeps the points calculated so far for preview.

For a complete grid, `profile.csv` gives x, Σr², scaled Δχ² (9.39), the solver status, parameters
at a bound and all parameter values after each local fit. The selected parameter is held at x.
`start_kept` means that the solver retained the starting point. Check it and any `not_converged` rows
before interpreting crossings. The graph marks these cases and bounds. In `profile.json`,
`profile.interval` gives the two crossings in the selected parameter’s units, with null on an open side.
The record also gives parameter units, the source, point selection, model, degrees of freedom and scale, and
states what was profiled: `chi2_definition` (the total Σr² over the fitted points, not reduced),
`residual_definition` (r = (I − model)/σ, (I − model)/I, (I − model)/√I or ln I − ln model, as in the fit),
`sigma_weighted` (whether the file's σ weights r), `points` (N) and `free_parameters` (p). The third header line of
`profile.csv` repeats them.
For log residuals the total is the sum of squared log residuals. An interrupted or incomplete grid
has no reported interval and cannot be saved as a completed profile.

**Fit report.** Markdown, HTML or plain text (**Copy**, **Save Report…**), made from the same record as **Save Data
and Fit…**: the data file with its SHA-256, the points, their q range, halves and weighting; the model (families,
sizes, interference function and coupling, links, constraints, contact) and its equation; the method and its outcome;
χ²_red over the points and free values, and log RMSE; every parameter with value, ± 1σ, status (fitted, fixed,
linked, at a bound, not determined) and range; the pairs with |ρ| > 0.9; and the warnings.

Implementation: `src/gimap/features/fitting/domain/fit_profile.py`, `application/fit_uncertainty.py`,
`application/fit_report.py`

### 9.17 The four-term DWBA with a known substrate

**What it is.** A fourth level beside the three of section 9.10 (q_z = 0; the Born term at the cut's q_z; two paths
with a free effective r): when the substrate is known, Model's **Substrate** (card *Grazing incidence and substrate*)
takes a material of a small table or δ and β typed, and with αi and αf of the cut the spheres are evaluated in the
four-term DWBA of a particle on that substrate (Renaud, Lazzari & Leroy, 2009; IsGISAXS, Lazzari, 2002):

```text
A(q_∥) = F(q_∥, k_i+k_f) + r_i F(q_∥, k_f−k_i) + r_f F(q_∥, k_i−k_f) + r_i r_f F(q_∥, −k_i−k_f)              (9.40)
r(α) = (k_z − k_z,s) / (k_z + k_z,s),   k_z = k sin α,   k_z,s = k √(sin²α − 2δ + 2iβ)                       (9.41)
```

For a sphere on a horizontal cut the two paths with opposite Q have the same radial amplitude.
Writing c = cos(QR) and s = sin(QR), their complex weight is
a(c − i s) + b(c + i s), and the intensity is Re(A)² + Im(A)².

The four terms in (9.40) use the reflection amplitudes at αi and αf. Equation (9.41) gives the bare-interface
amplitude and (9.41a) below gives it for a layered substrate. Both coefficients are fixed by the optical inputs.
Random cylinders are averaged at |q| = √(q² + (k_i + k_f)²) using only the direct Born path.
The likelihood and refinement both omit their reflected-wave interference. Upright cylinders with a height
distribution use these four paths for the horizontal DA (sections 9.5, 9.10). Hemispheroids and lying cylinders use
them too (9.10a–f); core–shell spheres stay at q_z = 0.
The size average uses the quadrature of section 9.3. For batches of resolved sphere intensities, six-point
interpolation in radius lets the size distributions share one table. On a densely sampled cut, a single
distribution can be evaluated on a grid in q and interpolated with eight points. The largest lateral separation
in a sphere of radius R is 2R, so the q step is at most 0.32/(2R_max) for the largest quadrature radius R_max.
These interpolations precede multiplication by S(q) and resolution smearing. The line
under the substrate says which level is in use (*Level: Four-term DWBA, substrate known on Si (δ = …, β = … at λ =
… nm)*). With an incomplete pair of angles, the line explains that level 4 needs both αi and αf.

**The table.** δ and β of a material of density ρ and mass fractions w_j of elements of atomic weight A_j and atomic
scattering factors f₁ + i f₂:

```text
δ + iβ = (r_e λ² / 2π) Σ_j n_j (f₁,j + i f₂,j),    n_j = ρ N_A w_j / A_j                                      (9.42)
```

f₁ and f₂ are those of Henke, Gullikson & Davis (1993) as CXRO tabulates them, every fourth point from 4.9 to 30 keV
and every point between the L edges of gold; f₁ is interpolated linearly in ln E, f₂ linearly in ln f₂ against ln E
(within 0.15 % of f₁ and 0.35 % of f₂ of the full tables). Outside 4.9–30 keV the table refuses and δ, β are typed.

| Material | ρ (g/cm³) | Composition | δ, β at 8.048 keV |
|---|---|---|---|
| Si | 2.33 | Si | 7.58 · 10⁻⁶, 1.73 · 10⁻⁷ |
| SiO₂ | 2.20 | SiO₂ (thermal oxide, fused silica) | 7.12 · 10⁻⁶, 9.2 · 10⁻⁸ |
| Glass (plate) | 2.40 | NIST's “Glass, plate”: O 0.4598, Na 0.0964, Si 0.3366, Ca 0.1072 by mass | 7.74 · 10⁻⁶, 1.37 · 10⁻⁷ |
| Au | 19.32 | Au | 4.71 · 10⁻⁵, 4.85 · 10⁻⁶ |
| Kapton (polyimide) | 1.42 | C₂₂H₁₀N₂O₅ (PMDA-ODA) | 4.68 · 10⁻⁶, 9.9 · 10⁻⁹ |
| Polystyrene (PS) | 1.05 | C₈H₈ | 3.63 · 10⁻⁶, 5.0 · 10⁻⁹ |
| PMMA | 1.18 | C₅H₈O₂ | 4.10 · 10⁻⁶, 8.7 · 10⁻⁹ |
| Cellulose | 1.50 | C₆H₁₀O₅ | 5.12 · 10⁻⁶, 1.34 · 10⁻⁸ |

The values of Si, SiO₂ and Au agree with CXRO's to 1 % (δ) and 2 % (β) (`tests/test_joint_dwba.py`). The mass
fractions of the polymers follow from their formulas and the standard atomic weights; their densities are bulk values,
and a spin-coated or porous film can be less dense (cellulose films 1.2–1.5 g/cm³): δ falls in proportion to the
density and αc as its square root.
At 8.048 keV αc = √(2δ) is 0.154° (polystyrene), 0.164° (PMMA), 0.175° (Kapton) and 0.183° (cellulose), against
0.223° for Si. Si, SiO₂, plate glass, Au and Kapton are offered as a substrate (a half-space) and are the materials the
αi review compares a Yoneda band with (section 2.3); polystyrene, PMMA and cellulose are film materials, offered as a top
layer and as the chosen Yoneda material only: a polymer film on a wafer is a layer on that wafer, and a substrate band
read as a polymer's, or the reverse, gives a wrong αi. A layer chosen from the table, also one thicker than the beam
reaches, keeps its material: its δ and β are evaluated at the cut's wavelength whenever the model is computed, so a
later change of the energy changes them too; typed values stay as typed.

**A film from its formula.** The same equation 9.42 gives δ and β of a film from its chemical formula and density
(Analyze: **From composition…** beside the film's αc and among the film models; the film of a scan of αi, section
11.16). The formula counts atoms per formula unit, with parentheses and decimal counts; MA stands for CH₃NH₃ and FA for
CH(NH₂)₂. The mass fractions follow from the standard atomic weights; the elements are those of the table (H, C, N, O,
Na, Si, Ca, I, Au, Pb) and the light elements Li, Be, B, F, Mg, Al, P, S, Cl and K. These have no row of the table:
their f₁ is taken as the atomic number Z, and β is not known. Every absorption edge of them lies below 3.61 keV, so
from 4.9 keV on they are at least 1.35 times their K edge, where f₁ of the tabulated light elements C to Ca lies
within −0.5 % and +2.9 % of Z. A P3HT film (C₁₀H₁₄S, 1.10 g/cm³) gives δ = 1.718 · 10⁻⁶ and αc = 0.1062° at 12 keV;
an f₁ of S 2.9 % above Z would give 0.1065°. β is then taken as δ/100 for the depth of a scan of αi (11.16), and
said so; the absorption correction (5.4) gets δ alone and waits for β to be typed. A formula with another element is
refused with its name. The critical angle is αc = √(2δ). MAPbI₃ at 4.09 g/cm³ gives δ = 4.82 · 10⁻⁶, β = 2.90 · 10⁻⁷ at 12 keV (β/δ = 0.06) and
δ = 1.08 · 10⁻⁵, β = 1.26 · 10⁻⁶ at 8.048 keV (β/δ = 0.12). A porous film has a lower density than its crystal.
**Material** fills the formula and bulk density of polystyrene, PMMA, cellulose, Kapton, SiO₂, Si or Au (the
densities of section 9.17). **Mix with a second material** gives a film of two such materials mixed by volume, a
fraction φ of it the first, assuming no change of volume on mixing: the atoms per volume of each scale with its volume,
so

```text
δ = φ δ₁ + (1 − φ) δ₂,        β = φ β₁ + (1 − φ) β₂,        α_c = √(2δ)
```

and not a mean of the two critical angles. At 12 keV polystyrene (1.05 g/cm³, α_c = 0.1034°) and PMMA (1.18 g/cm³,
0.1099°) mixed 70 : 30 give α_c = 0.1054°; polystyrene with 10 vol% gold gives 0.1474°, where the mean of the two
critical angles would give 0.128°. The record keeps both materials and their volume percentages, and Methods names them.
The same dialog takes a phase loaded in Phases instead: its atoms per cell (the CIF's sum formula × Z, else its atom
sites) in its cell volume, as for the film transmission of section 7.11, which is the density of the crystal.

**A film on the substrate.** Each finite layer has a thickness d in nm and its own δ and β at the cut's energy.
Index the media from air (0) through the layers (1 … m) to the semi-infinite substrate (m+1). With
p_j = k√(sin²α − 2δ_j + 2iβ_j) on the decaying branch and f_j = (p_j − p_{j+1})/(p_j + p_{j+1}), the
Parratt recursion gives the reflection amplitude at the upper surface.

```text
R_m = f_m
u_j = R_{j+1} exp(2i p_{j+1} d_{j+1})
R_j = (f_j + u_j)/(1 + f_j u_j),    j = m−1, …, 0                                              (9.41a)
```

Insert R₀(α_i) and R₀(α_f) in (9.40). For m = 0 this gives the bare Fresnel amplitude (9.41).
The implementation propagates the field and its normal derivative, an equivalent form that also handles a zero
normal wavevector. Independent simultaneous matching at all interfaces checks the complex amplitude below, near
and above the critical angles for one and two layers (`tests/test_layered_substrate.py`). The interfaces are
smooth and the particle layer has the optical constants of air. The fit takes the layer thicknesses and optical
constants as given: a horizontal cut does not determine them.

**Predict parameters.** The fourth level uses these same coefficients in the likelihood and bounded refinement
(section 9.13). The fitted model records the substrate and any layers for subsequent evaluation.
[Benchmark results](../tools/benchmarks/README.md) compare simulated cuts on Si and on a 100 nm polystyrene film on Si.

**Checked against BornAgain 24.1** (`tools/benchmarks/joint_dwba_bornagain.py`, average layer materials off as in
section 9.2; Si of the table at λ = 0.1045 nm, δ = 3.46 · 10⁻⁶, β = 3.74 · 10⁻⁸; αi = 0.40°, the horizontal cut at the
Yoneda row αf = 0.151°; Fitting's model with the substrate known; q = 0.05–2.5 nm⁻¹; after one scale):

| Case | Largest deviation | Median |
|---|---|---|
| sphere R = 4 nm, one size | 2.6 · 10⁻² (at the zero near q = 1.90 nm⁻¹) | 1.0 · 10⁻³ |
| spheres σR/R = 0.2 by number (BornAgain: the 24 radii and weights of the quadrature) | 3.9 · 10⁻⁴ | 1.5 · 10⁻⁴ |
| sphere, one size, radial paracrystal D = 14 nm, σnn = 2.8 nm | 2.6 · 10⁻² (at the zero) | 1.0 · 10⁻³ |
| upright cylinder R = 4 nm, H = 6 nm, one size | at the zeros only | 1.2 · 10⁻³ |

This is the level the checks of `cut_model` reached (section 9.2).

Implementation: `src/gimap/features/fitting/domain/substrates.py`, `domain/fit_model.py` (`grazing`),
`application/substrate_level.py`, `presentation/single/substrate_row.py`

### 9.18 Several curves fitted together; the vertical cut

**Fitting ▸ Fit Several Curves Together…** fits a list of curves with one χ² (SasView's simultaneous fit; IsGISAXS's
joint fit of a q_y and a q_z cut of the same frame). Every curve c has its own model: the components of Model with the
same values, freedom and ranges, its own background, beam tail, diffuse term, factor k and cut geometry. A free non-linear value is
**shared** (fitted once; by default every particle value: R, σR/R, h, σh/h, D, σnn/D …) or each curve's own (by default
the tail's width and exponent). The scales (Int of every population, background, tail A, diffuse A) are always each
curve's own
and solved exactly for that curve at every step ((9.17), section 9.7). With several populations, their ratio is not
tied between the curves.

```text
χ² = Σ_c Σ_i r_c,i²(θ_shared, θ_c, scales_c),   r as (9.15) or (9.16) for each curve                            (9.43)
χ²_red = χ² / (N − p),   N = Σ_c N_c,   p = shared + per-curve non-linear values + every curve's free scales
```

Refine and Search are those of section 9.8 on the joint vector of the free non-linear values; the errors come from
the Jacobian of all residuals with respect to every free value (shared, per curve and the scales), (9.24)–(9.26).
Horizontal cuts exported with the vertical cut record αi, αf and λ in the horizontal file. When reloaded,
the joint fit uses the recorded values. For an Analyze horizontal cut without a recorded αf, the joint fit uses
the geometry of the current page model, and the results and the exported record say that αf was not recorded.

A shared parameter is varied in all curves together. For a parameter specific to one curve, only that curve
is evaluated at the two displaced values. The derivatives of every other curve's residuals are exactly zero.
The summary gives χ²_red and every curve's Σr²/N, and marks curves weighted differently (some by σ, some by ln I) as not
comparable. For a vertical cut with file or Poisson standard deviations, the report also gives its reduced
χ² = Σᵢr_c,i² / [N_c − tr(H_cc)]. Here H = JJ⁺ projects onto the columns of the weighted joint Jacobian J. The
diagonal block H_cc assigns the cut its share of the fitted parameters, including shared ones.

The horizontal-cut warning uses the same denominator ν_c = N_c − tr(H_cc) and only the supplied
standard deviations used in the fit. It flags Σᵢr_c,i² / ν_c > 10, using unrounded values, when ν_c ≥ 1.
With Poisson, relative or log weighting, ν_c below 1 or a nonfinite statistic the horizontal check is
unassessed. A short cut can have a large ratio even when the ratio over the entire joint fit is near one.

**Kinds of curve.** A *horizontal cut* (I(|q_y|) at one exit angle; both halves of a signed cut on |q|) has αi, αf and
λ: with both angles and a substrate chosen in the window it is in the four-term DWBA (section 9.17), without angles at
q_z = 0, otherwise at the level of Model. *Other curve*: q_z = 0. A *vertical cut* (I(q_z) at one in-plane q) has αi,
λ, its q_∥ and needs the substrate. In a vertical cut every point is an exit angle,

```text
sin α_f = q_z/k − sin α_i                                         (vacuum q_z)                                   (9.44)
sin² α_f = (q_z/k − Re √(sin²α_i − sin²α_c))² + sin²α_c            (q_z refracted in a film of critical angle α_c)
```

with its own k_f = k sin α_f and r_f = r(α_f) in the four terms (9.40). **Lowest exit angle of the vertical cut**
retains valid points with α_f ≥ m α_c,substrate, where α_c,substrate = √(2δ) radians at the cut's wavelength.
The default m = 2 excludes the region around the substrate's critical angle. Set m = 0 to keep all valid points
above the horizon. For a refracted q_z the film critical angle enters (9.44), then the substrate threshold is applied
to the recovered α_f. The record and report give the selected multiple and its angle in degrees.

If Model has no height for an upright-cylinder population, Refine scans starting heights on the retained points: a
geometric grid from 2 to 100 nm with neighbours a factor 1.12 apart (36 heights), for each the free intensity scales
of the vertical cuts solved and their residual sum of squares computed (a horizontal cut has no height fringes; at an
unrefined radius it only adds noise to the sum). The fringes of the vertical cut give this sum
a local minimum every few nanometres, and a local fit ends in the nearest: upright cylinders of R = 6 nm and H = 14 nm
(σ/mean 0.1 each, dilute on Si, αi = 0.40°, λ = 0.1 nm), started from 10 nm, end at 8.2 nm with a vertical χ²ᵣ of
320. Refine therefore starts from the three lowest local minima of the scan, refines each, and keeps the fit with the
lowest χ²ᵣ (a converged fit before one that is not): on that cut it gives 13.998 nm with a vertical χ²ᵣ of 1.07, the
answer of *Search the ranges, then refine* in a sixteenth of its time, and the same heights as before for H = 6, 25
and 40 nm. Populations are checked in model order. A supplied height starts at its value in Model. The record includes
the starting model of each curve.

For particles standing on the substrate (base at z = 0):

```text
sphere            F(q_∥, Q) = V f(√(q_∥² + Q²) R) e^{−iQR}                                                       (9.45)
upright cylinder  F(q_∥, Q) = V [2 J₁(q_∥ R)/(q_∥ R)] sinc(QH/2) e^{−iQH/2}
hemispheroid      F(q_∥, Q) = V A(q_∥ R, Q a R),  H = a R  (9.10a)
lying cylinder    F(q_∥, Q; θ) = V A(q_∥, Q; θ), averaged over θ  (9.10d–f)
P̂(α_f) = ⟨V²|A|²⟩ / ⟨V²⟩,   C(α_f) = |⟨V A⟩|² / ⟨V²⟩,   T = P̂ S(q_∥) (LMA) or P̂ + C (S(q_∥) − 1) (DA)
```

averaged over the sizes by number with R and H independent (composite Gauss–Legendre, panels following the largest
√(q_∥² + Q²) of the cut). The structure factor is that of the cut's in-plane q, the same at every point: in the LMA it
goes into the scale, and a vertical cut holds D and σnn/D only through the horizontal cut they are shared with. When
a vertical cut is among the curves, upright cylinders get their height h and σh/h as parameters in every curve
(shared). The vertical cut samples the height oscillations. In the horizontal DA, height enters through the single
coherence factor of section 9.5. Use in Model keeps h fixed at the joint value. A vertical cut
has no beam tail and no diffuse term (Tail A and Diffuse A fixed at 0) and no q resolution; a term held at 0 has its
shape fixed. A hemispheroid's H/R is a parameter like R: shared, the vertical cut and the horizontal cut fit it
together; a horizontal cut without its angles does not depend on it and takes the value the vertical cut fits (also
in Use in Model). A lying cylinder's L is shared in the same way; at the cut's single q_∥ the rule in θ and the
length averages of (9.10e) are the same at every point. Random cylinders and core–shell spheres are not available in a
vertical cut.

**Analyze ▸ Send Both Cuts to Fitting** writes the horizontal cut as Send to Fitting does (`<stem>_fit_input.dat`)
and the vertical cut beside it as `<stem>_fit_input_qz.dat` (q_z in Å⁻¹; a series folder's `*_fit_input.dat` does not
match it), with its geometry in the `# observation:` line: `cut` = `vertical`, `alpha_i_deg`, `wavelength_nm`,
`q_parallel_nm` (the q_y of the column band's centre on the sample horizon), `critical_angle_deg` (Analyze's film
critical angle when q_z is refracted) and `horizontal_alpha_f_deg` (the exit angle of the horizontal band's centre row,
on the beam-centre column). The joint fit warns when the exported vertical band intersects q_y = 0 or |q_y| at its centre is below 0.02 nm⁻¹. A wide rod can also reach a more distant band. Inspect its position on the image.

**Checked against BornAgain 24.1** (`tools/benchmarks/joint_dwba_bornagain.py`: the vertical cut at φ_f = asin(0.3
nm⁻¹/k), α_f = 0.02°–1.2°, αi = 0.40°, Si of the table; each point at BornAgain's own q_∥ = √(q_x² + q_y²); after one
scale):

| Case | Largest deviation | Median |
|---|---|---|
| sphere R = 4 nm, one size | 9.8 · 10⁻⁴ | 1.9 · 10⁻⁴ |
| the same at the cut's one q_∥ = q_y (as a fit uses it: q_x left out) | 9.0 · 10⁻⁴ | 2.0 · 10⁻⁴ |
| spheres σR/R = 0.2 by number (24 radii) | 2.0 · 10⁻⁴ | 4.7 · 10⁻⁵ |
| sphere, one size, radial paracrystal D = 14 nm | 9.8 · 10⁻⁴ | 1.9 · 10⁻⁴ |
| upright cylinder R = 4 nm, H = 6 nm, one size | 1.1 · 10⁻³ | 2.6 · 10⁻⁴ |
| upright cylinders, radii and heights by number, σ = 0.15 each (64 particles) | 2.1 · 10⁻⁴ | 1.7 · 10⁻⁴ |

The tests compare the four paths with an independent sum, the cylinder averages with a direct double sum over radii and
heights (2 · 10⁻⁵), and fit a simulated horizontal and vertical cut of upright cylinders (R = 4 nm, h = 6 nm, Poisson
noise): the joint fit finds h within its error, which the horizontal cut alone does not determine.

**Warnings.** The joint fit assumes a dilute particle layer and independent heights and radii. **Needs attention**
shows two warnings:

- the vertical cut's reduced χ² is above 3 (with supplied or Poisson uncertainties). This statistic divides the
  vertical residual sum of squares by the vertical cut's effective degrees of freedom. After a Refine that fitted a
  height, a second line asks for *Search the ranges, then refine*, which tells a neighbouring fringe from the model's
  limits;
- the fitted height of an upright cylinder depends on the range. A second joint fit uses the full valid vertical
  range, with the horizontal data and parameter links kept (from 2α_c when the selected range is already the full
  cut). With heights h and h′ on the selected and comparison ranges, the warning shows when
  |h − h′| > 2√(σ_h² + σ_h′²) or |h − h′| > 0.02|h|. The quadrature sum is a diagnostic scale for overlapping fits;
  the relative threshold also works when a fit has no finite standard error.

**BornAgain height benchmark** (`tools/benchmarks/vertical_height_bias.py`, the shipped model, ten noise draws per
case). With BornAgain's average layer off, the noise-free fit recovers σ_R/R = 0.150005 and h = 5.9997 nm for inputs
of 0.15 and 6 nm. The average layer, which the model leaves out, lowers the height from the whole vertical cut by 3 %
for a Si-like layer of 10 % coverage, by 17 % at 40 % coverage and by 13–60 % for Au-like layers of 10–40 % coverage.
From 2α_c, the default, the Au-like heights are 6–20 % low and the dense Si-like height 5.5 % low. The two warnings
above flag every case with the average layer in every noise draw. Heights correlated with the radii (H = 1.5R) come
out about 14 % high in both ranges and are not flagged.

Implementation: `src/gimap/features/fitting/domain/joint_fit.py`, `domain/vertical_cut.py`,
`application/joint_fit.py`, `presentation/single/joint_fit_dialog.py`, `features/analyze/application/both_cuts.py`

### 9.19 Posterior check by MCMC

**Results ▸ Uncertainty and Report… ▸ Posterior check (MCMC)** compares intervals for the solution in Model.
For Predict parameters it samples the same composition likelihood and prior, starting from the selected solution.
The reference intervals use the draws assigned to that solution (§9.13), so chains that visit another peak can give
different intervals. Agreement measures the sampling accuracy for the assumed model. How often an interval holds the
true value is measured by the benchmarks of section 9.13.

**What is sampled.**

- A solution of Predict parameters in Model: the posterior Predict samples for it (section 9.13): the curve's σ with
  the model error floor, σ_eff² = σ² + (0.05 I)², the likelihood with the smooth multiplicative model error of
  amplitude τ and the amplitudes integrated out, and the prior uniform in the unit box of the network's values, in its
  coordinates z = logit(v):

  ```text
  ln p(z) = ln L(values(z) | cut) + ln π(z)                                                                     (9.46)
  ```

  over the composition parameters, including the beam tail, the diffuse term, σ_q and τ. For level-3 spheres the same equal-area
  map gives |r| ≤ 1. The reference is
  Predict's sampled median and 68 % / 95 % intervals, with the same tempering as in section 9.13. If no sampled
  summary is available and the comparison used BIC, the reference is the reported least-squares interval.
- A manual fit (the last Refine or Search): its free non-linear values, uniform in the fit's coordinates t ∈ [0, 1]
  of (9.18)–(9.19) (the contact D ≥ 2R and the inequalities as in the fit), sampled in u = logit(t), the scales solved
  at every point as the fit solves them (a profile):

  ```text
  ln p(u) = −Σ_i r_i² / (2 s²) + Σ_k ln[t_k (1 − t_k)],   s² = χ²_red of the fit                                (9.47)
  ```

  the likelihood whose curvature the errors (9.25) linearise, so a curve the model describes only to χ²_red > 1 widens
  the intervals as it widens the errors. The reference is the fit's value ± 1σ (± 1.96σ for 95 %).

**The sampler** runs two independent affine-invariant ensembles of W walkers each (Foreman-Mackey et al., 2013).
W is even. The automatic setting uses at least 16 walkers and at least four per value. Each half of an ensemble
moves against its other half, at every step by the differential-evolution move of DE-MC (ter Braak,
2006; DREAM's proposal, Vrugt et al., 2009) with probability 0.8, y = x_k + γ (x_a − x_b), γ = 2.38/√(2d), or else by
the stretch move of Goodman & Weare (2010), y = x_j + Z (x_k − x_j), Z ~ 1/√z on [1/2, 2], accepted with
min(1, Z^(d−1) p(y)/p(x_k)). Predict supplies representative importance samples of the selected mode. The starting
points are divided along the first principal component of their standardised logit coordinates. Each ensemble draws
from a different half. Missing starts are drawn from the uniform prior box, also split this way. A manual fit starts
from the prior box. By default each ensemble runs for 3000 steps (**Steps**) and discards the first half.
**Seed** reproduces the starts and moves.

**Is it long enough?** For every value: the integrated autocorrelation time τ (the walkers' normalised autocorrelation
functions averaged, summed to Sokal's window M ≥ 5τ) and split R̂ across the independent ensembles (Gelman & Rubin,
1992). At each step the walkers' mean gives one trace value per ensemble. Splitting both kept traces in time gives
four series of length m. With V the mean within-series variance and B = m times the variance of the four series'
means, R̂ = √[((m−1)V + B)/(mV)]. Ensembles trapped in different modes can each look stationary while disagreeing in
R̂. The verdict is *converged* when the kept steps n per ensemble are at least 50 τ for every value and every R̂ is
below 1.05. The estimated effective sample count is 2Wn/τ. A ⚠ marks a value whose 68 % interval does not overlap
the reference. Agreement between ensembles can still miss a mode that neither visited.

**Checks.** With two ensembles of 4000 steps, the quantiles of a correlated four-dimensional Gaussian are within
0.062σ of the exact ones. On a synthetic sphere cut, both checks started from the prior do not converge (largest R̂
1984 for a manual fit and 60 for Predict): read the verdict before the intervals. [Results](../tools/benchmarks/predict_composition_checks.json)
On one core a sphere population takes about 1.5 ms per evaluation of a manual fit and 1 ms of Predict's likelihood per
row: 4000 steps of 16 walkers about 90 s, of 24 walkers on Predict's posterior about 130 s. A random cylinder takes
15–200 ms per evaluation, so a check of it takes hours.

Implementation: `src/gimap/features/fitting/domain/mcmc.py`, `domain/posterior_check.py`,
`application/posterior_check.py`, `presentation/single/posterior_check.py`

### 9.20 Which incidence angle tells most: Fisher information of a fitted cut

For a run that changes the incidence angle between measurements, the fitted horizontal cut predicts what an exposure
at another angle would add. The expected counts of point `j` at incidence `α_i` and exposure `t`, at the exit angle
of the cut (the substrate's Yoneda row in the DWBA of section 9.17), are

```text
μ_j(θ; α_i) = n_j (t / t_0) A(α_i) [ (1 − b) I_j^top(θ; α_i) + b B(α_i) I_j^in(θ; α_i) ]          (9.20.1)
B = |t(α_i)|² |t(α_f)|² / (1 + ζ (1/Λ(α_i) + 1/Λ(α_f)))                                             (9.20.2)
Λ(α) = 1 / (2k Im √(sin²α − 2δ_f + 2iβ_f))                                                            (9.20.3)
```

- `I^top`: particles on the surface, the four DWBA paths (section 9.17); `n_j` the pixels of point `j`; `t_0` the
  exposure of the fit; `A` the footprint relative to the fitted angle, `min(L, h / sin α_i) / min(L, h / sin α_0)`
  for a beam of height `h` on a sample of length `L` (0.03 mm and 20 mm by default).
- **Buried particles** (optional): a fraction `b` of the particles lies in a film `1 − δ_f + iβ_f` with a number
  density falling as `exp(−z/ζ)`. They see the transmitted wave `|t|²` damped over the intensity penetration depth
  `Λ` (9.20.3); their form factor is taken at the vacuum `q_z` (Born; refraction of `q_z` in the film and
  reflection at the film's lower interface are left out). Below the film's critical angle `Λ` is a few nm (5.7 nm at
  0.10° in a cellulose film at 10 keV, `α_c` = 0.140°) and buried particles fall dark; above it `Λ` is microns.
- **Information.** With each point's variance the Poisson count plus a model-error floor `f` (5 % by default),

```text
F_ab = Σ_j (∂μ_j/∂ln θ_a)(∂μ_j/∂ln θ_b) / (μ_j + f² μ_j²)                                         (9.20.4)
```

  Beyond about `1/f²` counts per point the model, not the photons, limits the error, so more exposure adds little.
  Information adds over measurements. A candidate angle is scored by its gain
  `log det(F_made + F_α) − log det(F_made)` (nats) and by the relative Cramér–Rao bounds `√diag(F_made + F_α)⁻¹`:
  the errors a joint fit of all measurements could reach at best, every other parameter free. Derivatives are central
  differences of relative step 10⁻³.
- **Candidate solutions** that fit the frame equally well are told apart by the expected χ² between their counts,
  `Σ_j (μ_j^a − μ_j^b)² / (μ_j + f² μ_j²)` at their mean; an angle where it is large settles which is right.

**Example.** Spheres of radius 5 nm (σ_R/R = 0.1) at a distance of 40 nm on Si at 10 keV, 30 % of them buried with
`ζ` = 50 nm in a cellulose film, 10 s measured at 0.4°: the bound of `ζ` is about 700 % — the reference angle sees all
depths alike — while 1 s more at 0.12°, just below the film's critical angle, brings it to about 45 %; 0.15°, just
above it, leaves it above 400 %. Radius and spacing, already fixed to below 1 %, change little. This is the reason for short looks below
and above the film's critical angle between spray pulses.

**What it does not cover.** Only the horizontal cut at one exit angle is scored; the vertical cut, the exit angles
below the Yoneda band (where the vertical information is, section 2.3) and a refracted `q_z` are not in it. The
score is only as good as the model: a wrong model gives confident but wrong advice. Positions, beam damage and the
time the motors take are not weighed.

Implementation: `src/gimap/features/fitting/domain/angle_information.py`

### 9.21 Particles inside the top layer

**What it is.** The four-term DWBA of section 9.17 is that of particles on a surface. Nanoparticles in a polymer film,
pores in an oxide layer and the domains of a block-copolymer film lie inside a layer instead, where the field is the
layer's own: refracted, absorbed, evanescent below the layer's critical angle, and reflected at the interface under it.
In Fitting, **Cut geometry and substrate…** (Fit step) has **Particles**: *On the top surface* (section 9.17), *Spread
through the top layer* (centres uniform in depth) or *All at one depth in the top layer* (**Depth of their centres**,
nm). The particles' layer is **Top layer** (thickness, δ and β); **Thicker than the beam reaches**, ticked instead of
a thickness, makes it semi-infinite, and it then takes the substrate's place. Model's level line says where the particles
are (*Level: Particles inside the top layer (four channels of its field), spread through 40 nm (δ = …, β = …) on Si*),
and so does the cut line of the Fit step.

**The field in the layer.** The sample from the top: vacuum, the layer (n₁ = 1 − δ₁ + iβ₁, thickness t), any layers
under it, the substrate. At depth d below the layer's top a wave arriving at the grazing angle α is

```text
ψ(d) = T e^{iKd} + R e^{iK(t−d)},   T = t₀₁ / (1 + r₀₁ r₁ e^{2iKt}),   R = r₁ e^{iKt} T                      (9.48)
K = k √(sin²α − 2δ₁ + 2iβ₁),   t₀₁ = 2k_z / (k_z + K),   r₀₁ = (k_z − K) / (k_z + K),   k_z = k sin α
```

with Im K ≥ 0 and r₁ the reflection of what lies under the layer, seen from inside it (the recursion of 9.41a started
in the layer); K drops δ₁² and β₁², and the coefficients are those of s polarisation, exact to order α² at grazing
angles. A thick layer has R = 0. Every exponential in (9.48) is at most 1 in modulus.

**The amplitude.** A particle centred at depth d₀ scatters in four channels, the incident and the exit wave each down-
or up-going (the exit wave by reciprocity):

```text
A = Σ_μ C_μ(d₀) F(q_∥, Q_μ),   Q = (K_f + K_i, K_f − K_i, K_i − K_f, −K_f − K_i)                             (9.49)
C = (T_f T_i e^{iQ₁d₀}, T_f R_i e^{iK_f d₀ + iK_i(t−d₀)}, R_f T_i e^{iK_f(t−d₀) + iK_i d₀}, R_f R_i e^{iQ₁(t−d₀)})
```

F is the form factor about the particle's centre at the complex Q_μ, its contrast that of the particle against the
layer. For a sphere, F = V · 3(sin x − x cos x)/x³ with x = R √(q_∥² + Q_μ²), a series where |x| < 0.05 (x² passes
through 0 at a finite q_∥ below the layer's critical angle).

**Where the particles are.** At one depth, ⟨|A|²⟩ takes the 4 × 4 matrix M = C C^H. Spread through the layer, the
centres of particles of half-height h (R of a sphere) are uniform over [h, t − h], and the average of C_μ C_ν* over
depths [a, b] is closed in form:

```text
M_μν(a, b) = [C_μ C_ν*]_{d=a}^{d=b} / (i (Q_μ − Q_ν*) (b − a)),   M(R) = M(R, t − R)                           (9.50)
```

(a series where the exponent is below 10⁻³). In a thick layer only T e^{iKd} is left: M₁₁ = |C₁(h)|² / (2 Im(K_i + K_f)),
the depth integral, which needs β₁ > 0 above the layer's critical angle (without absorption the fit stops with a
sentence). The size average follows section 9.3, every size with its own M:

```text
P̂(q) = Σ_n w_n R_n⁶ Σ_μν M_μν(R_n) f_μ(R_n) f_ν*(R_n) / Σ_n w_n R_n⁶                                         (9.51)
C(q) = ∫ dd |Σ_n ρ_n(d) R_n³ Σ_μ C_μ(d) f_μ(R_n)|² / ρ(d) / Σ_n w_n R_n⁶,   ρ(d) = Σ_n ρ_n(d)
```

with f the normalised amplitude (F/V), w the number weights and ρ_n(d) = w_n / (t − 2R_n) the density of size n on
[R_n, t − R_n] (w_n on [R_n, ∞) in a thick layer; a size with 2R_n = t lies at d = t/2 alone). The DA (section 9.2) uses
C: the structure factor, at the in-plane q_∥, orders particles at the same depth, and particles at different depths add without interference, as layers of ordered particles. Between
consecutive radii the sizes present do not change, so the integral is a sum of (9.50) over those slabs. One size gives
C = P̂ (the DA equals the LMA), and P̂ − C ≥ 0 keeps the curve positive for any S ≥ 0.

**Sizes that do not fit.** A sphere fits when 2R ≤ t (spread) or R ≤ min(d₀, t − d₀) (at one depth). Sizes that do not
fit are left out of the average and the weights of the others renormalised; Methods says so when they carried at least
1 % of the population's intensity at q = 0. When no size fits, the fit stops with a sentence. In every fit (Refine,
Search, Predict parameters) a sphere's radius is held below the largest that fits (its upper bound) and starts at no
more than 0.9 of it.

**Upright cylinders.** On a horizontal cut their radial factor does not depend on Q, so the layer and the depth change
only their scale, which Int absorbs: a horizontal cut gives the same radius and spacing for upright cylinders inside the
layer and on it, and cannot tell which. In the DA their coherent share changes only through a spread of heights; with
σh > 0 it is computed over heights and depths as C above, with s_μ = sin(Q_μ H/2)/(Q_μ H/2) in place of f_μ.
Hemispheroids, lying and random cylinders and core–shell spheres are not evaluated inside a layer, and Fitting does not
fit a vertical cut of particles inside one (section 9.18).

**δ of the layer.** The channels use δ₁ and β₁ of the medium around the particles. For dilute particles these are the
matrix's; when the particles change the layer's mean electron density noticeably (a few volume per cent of a metal in a
polymer, many pores in an oxide), the volume average δ₁ = φ δ_p + (1 − φ) δ_m (and so β₁), φ the particles' volume
fraction, or the δ₁ the layer's Yoneda band gives through αc = √(2δ₁). The depth is not fitted: one horizontal cut hardly
fixes it, so it is given with the placement.

**Predict parameters.** The proposal network and its posterior sampling know particles on a surface. With the particles
inside the layer, Predict therefore refines the network's proposals with them on the top surface of the same layers,
without sampling the posterior, and keeps the two best solutions of every composition it tried: a composition the
surface model fits badly is not dropped. Each is refined again by least squares with the particles inside, from its
values. Inside a layer χ² has several minima in R, so a solution that stays above χ²ᵣ = 2 is refitted from 0.55, 1.8
and 2.5 times its radii with σ_R/R = 0.15 (a free spacing D below 2.2 R starting at 2.5 R), and the best converged fit
kept. Solutions of one composition that end within 2 % of each other, or within both their 68 % intervals, in every
value they determine are one solution. The solutions carry the values and χ²ᵣ
of the particles inside and intervals of ± 1 and 1.96 least-squares errors (as for solutions compared by BIC), and are
compared by BIC with the model error of 5 % of the intensity added to σ (section 9.13); the posterior intervals of the
surface model are not reported. **1D Predict — Fit Many Curves…** treats particles on the surface.

**Why it matters.** On noise-free synthetic cuts of spheres spread through 40–120 nm films, fitted from the true
values with the surface model of section 9.17, radii of 3 nm came out within 3 %; radii of 5 nm within about 2 % at the
film's Yoneda band but 9–21 % too small at αf = 0.25°, above it; radii of 8 nm between 67 % too small and 24 % too large,
often with σ_R/R at its bound.

**Validation.** Against BornAgain 24.1 with its average-material option off (`setUseAvgMaterials(False)`; with it on,
BornAgain replaces the layer by an average of layer and particles), spheres of R = 6 nm in a 40 nm layer
(δ = 2 · 10⁻⁶, β = 3 · 10⁻⁹) on a substrate (δ = 3.2 · 10⁻⁶, β = 4 · 10⁻⁸), λ = 0.1 nm, αi = 0.2°: the horizontal cut at
αf = 0.25° agrees within 0.6 % (at 12 nm depth) and 0.3 % (spread), where the curve is above 10⁻³ of its maximum; a
vertical cut through αf from below to above the layer's critical angle, which checks (9.48)–(9.51) at other exit angles,
within 0.06 % (`tools/benchmarks/film_particles_bornagain.py`, `tests/test_particles_in_film.py`). A layer of vacuum with
the spheres on the substrate gives the four-term DWBA of section 9.17 within 10⁻⁶, and a thick layer the limit of a
200 µm one within 10⁻⁴. For the DA's coherent term, spheres of R = 4 and 7 nm (number weights 0.6 and 0.4) spread
through the same layer and ordered by a radial paracrystal (D = 22 nm, Gaussian spread 3 nm): P̂ + C (S − 1) agrees
within 0.2 % with BornAgain computed with one layout per depth (the sizes present there, weighted by ρ(d)), where
leaving out S changes the curve by a factor of up to 2.5.

Implementation: `src/gimap/features/fitting/domain/cut_model/film.py`, `src/gimap/features/fitting/domain/posterior/inside_layer.py`

## 10. 1D Predict (many curves)

The 1D Predict window (**Tools ▸ 1D Predict — Fit Many Curves…**) fits a list of curve files, or the curve open in
Fitting, one half at a time, with *Predict parameters* (section 9.13), its one method. It runs in a separate,
cancellable process and needs no TensorFlow. Settings saved with the methods of earlier versions (*General V5*,
*Single RC specialist*, the physical fit, fit1d) open as Predict parameters: their own options are dropped, and
fit1d's *Cut qz* is kept as the cut's q_z.

Implementation: `src/gimap/features/fitting/infrastructure/adapters/workflow_v5.py` (the job, its files),
`posterior_job.py`, `src/gimap/features/fitting/application/workflow_v5.py` (the options).

### 10.1 Input

Each side of a signed curve is fitted separately (no folding). A side needs 8–1000 points with strictly increasing
`q > 0`; q = 0 is dropped, and nothing is interpolated. q in Å⁻¹ is multiplied by 10; a file whose header states no
unit is read in the unit of the setting (Å⁻¹ by default, as on the Fit page). Without σ the curve gets
the estimate of Predict parameters on the Fit page (section 9.13, step 2): the
points with I ≤ 0 are left out, since ln I has no value there, and

```text
σ_i = r I_i,   r = max( 0.01, median |ln I_(i+1) − 2 ln I_i + ln I_(i−1)| / (0.6745 √6) )              (10.1)
```

(the robust scatter of ln I about its local trend; r is recorded as `sigma_relative`). For **Use current cut** on a
curve with the pixel counts of its detector columns, **Relative σ added to counting σ** (0.1) and **Absolute σ added
to counting σ** (0) in **Parameters…** are added in quadrature to the counting σ. The side's largest intensity is recorded
as its normalizer; the method sees the curve as measured. The scores of a candidate are those of the measured points:
logRMSE (natural logarithm, positive points), RMS/σ and the mean of the squared normalised residuals.

### 10.2 The method

Section 9.13 on each half, with **Complete composition** as the composition (1–3 populations, each with the
paracrystal) or, with *Auto*, the head's four most probable among all compositions and its most probable of every
number of populations. **Cut geometry and substrate…** selects level 4 with a known substrate and both angles.
Otherwise **Cut qz (nm⁻¹)** selects the Born term when ticked and the effective interface when clear.
The eight most probable solutions of a half are its candidates, with
the stage *Network + posterior*; each carries its probability, its posterior intervals and flags (`solutions.json`:
`probability`, `posterior`, `warnings`, `ess`). The run writes `request.json`, `batch_summary.json`,
`top20_candidates.json` and `fitting_run_summary.json`, and per half `solutions.json`, `display.npz` and
`fitting_curves.csv`.

### 10.3 Workflow V5, removed in 0.2.0

Until 0.2.0 the window's default was *General V5*, a TensorFlow workflow, with *Single RC specialist* for one random
cylinder. *Predict parameters* (section 10.2) replaces both; it recovers the parameters better on fit1d's benchmark
(`tools/benchmarks/v5_recovery.py`).

## 11. Series

A series is an ordered list of frames of one measurement: files, a folder, or a multi-frame NeXus/HDF5 file. GIMaP reduces every frame (or every group of `N` summed frames) with the same geometry, masks, corrections and cut, and stacks one curve per frame into a map. This chapter states what is computed on such a stack: the map itself, a peak followed in a fixed window, the fit of every frame's ring peaks, the odd frames and stages of a series, and the comparison of several series.

Units follow the source of the curves. In Analyze the x of a map is q (Å⁻¹), q_y (Å⁻¹) or χ (°). Fitting ▸ In-situ series compares its curves on the q (nm⁻¹) of the first usable curve. Compare uses the x of its series, which must all carry the same x label.

### 11.1 The series map

In a map built from a fixed list, sampling is applied after grouping. For a stride k, groups 1, 1 + k,
1 + 2k and so on are selected. The sum uses the actual number of frames in each group (section 4.3).
A short group is retained if selected. Its intensity is not rescaled to a full group.
For summed rows the CSV header distinguishes the number of rows from the number of contributing frames. The header
also gives `sampling step: k (frames|sums; 1: every one)` and `background frame: <name> subtracted, scale s` (or
`background frame: none subtracted`).
The first column identifies the start of each group. The JSON fields `summed_frames` and `sum_of` give
the actual and requested counts for that row.

Series and Batch Export compare every available header with the geometry used for that row.
The warning thresholds are |λ_header − λ_used| / λ_used > 0.002 and |L_header − L_used| / L_used > 0.05.
A header that holds the unset values of section 3.6 is not compared.
For each quantity a sum records the first conflict (`conflict`), otherwise the first missing or
invalid value (`unverified`), otherwise the first value (`within_tolerance`).

Each row of the map is one frame, or one group of summed frames, in list order. Each column is one x value. The cut found on the chosen frame is held for every frame. The map keeps the measured values and resamples only when it must (case 3).

1. When all curves have the same x, the rows are stacked as they are.
2. When the curves were measured on the same points but some points are missing in some frames (valid detector columns that differ between frames), the union of all x is the grid, and every value goes to the column of its own x. A value that occurs twice at one x (both halves of a signed cut on |x|) gets two columns. This is used when the union holds at most 1.5 times as many points as the longest curve.
3. Otherwise the curves are put on one even grid from the lowest to the highest x of all curves, with the median of the curves' usual steps. Each curve is linearly interpolated onto it, never beyond its own ends and never across a hole of its own: an interval wider than 2.5 times the median of the 9 steps around it (a detector gap, the beam stop). Cells outside or inside a hole stay empty (NaN).

A signed cut can be stacked as measured, as either half, folded onto |x|, or as the mean of the halves (6.16) on the |x| of the `x > 0` half. The map carries no σ.

The picture of the map is drawn on an even grid with the usual step, at most 8192 columns (each pixel column shows the nearest measured x, a hole stays empty). This is for display only; the exports keep the measured x.

The frame axis is the frame number counted from 1. It can be time when the frames carry one, in this order of preference:

```text
t_r = T_r − T_1                                   (time stamp or per-frame time of row r)      (11.1)
t_r = (j_r − j_1) · Δt_f                         (one multi-frame source, frame step Δt_f)    (11.2)
t_r = (T_file(r) + j_r · Δt_f) − (T_file(1) + j_1 · Δt_f)     (several multi-frame sources)      (11.3)
```

Here `T` is a time stamp, `T_file(r)` the start time of the file of row `r`, `j_r` the frame index in its file and Δt_f the frame step: the frame period that all the files state (an EIGER or PILATUS `frame_time`, exposure plus read-out), used when it is one value, not shorter than the exposure, and the frames came from one trigger (`detectorSpecific/ntrigger` 1 or absent) in a series mode (`trigger_mode` `ints`, `exts` or absent; in the enable and gated modes each frame lasts as long as its trigger); when every file states a period of its own, (11.3) takes each file's; when only some files state one, the rows have no time; otherwise the single exposure time t_exp of all frames. A file with a time stamp of each frame uses (11.1). A curve for Fitting from a frame of such a file carries T_file + j · Δt_f (from the first frame of the file when the file has no start time); a sum of frames of one file carries the mean j of its frames, a sum with frames of another file no time. With t_exp, times from (11.2) and (11.3) are lower bounds: the read-out time between frames is not in the file. Frames without a time of their own that were taken at a constant interval Δt (**Time Step…**) get t_n = (n − 1) · Δt, `n` the frame's number in the list from 1; a row of summed frames takes the time of its first frame. This time is a column of a log on the frame clock (section 11.15), in seconds and in minutes. The time axis changes only the drawing and the exports. Stages (section 11.7) are always cut in row order.

**Frames faster than their time stamps.** For one file per row, the modification times `M_r` can
estimate intervals below the resolution of the header stamps `T_r`. At least one pair of stamps must
coincide and at least one must advance. Header stamps cannot go backwards, file times must increase,
and `max_r(M_r − T_r) − min_r(M_r − T_r) ≤ 1.5 s`. If both neighbouring exposures are known, their
shorter duration cannot exceed the file interval by more than 1 µs (timestamp rounding). Then
`t_r = M_r − M_1` (`time_from` = `file_times`). If they fail, (11.1) can still give whole seconds. A shared stamp cannot resolve the
interval within that group. If all stamps coincide and no other clock is available, only frame order
is reported. The exported `time_s` is null, with the reason in `time_check`.

**Events.** An events file (Analyze ▸ Series ▸ Options) gives absolute times `E_k`. With the absolute time `A_1` of the
first row (its file time when the map's times come from files, else its header stamp), event `k` lies on the first
row `r` with `t_r ≥ E_k − A_1`, and outside the map when `E_k − A_1` falls before `t_1` or after the last row's time.
A time without a time zone is local time, as are the header stamps and file times; a clock offset between the computer
that wrote the frames and the one that wrote the events moves every event by that offset.

**Frames at several incidence angles.** The cut of the series lies at the same detector rows in every frame. At
another αi those rows are another exit angle αf and another q_z, so rows of different αi do not belong in one map.
The angle of a row is its nominal αi (typed, from the header or side file, or from the profile; section 4.1).
Angles within 0.005° are one angle. When the rows have more than one angle and the most frequent angle has at least
two rows, the map holds the rows of that angle (a tie: the angle of the first row), and the others are kept aside;
the αi list shows another angle's map or all rows. A scan with a new angle in every frame stays one map. The exports
state the angle of the map and how many frames of each other angle were left out (`incidence`). The map of another
angle keeps the same detector rows of the cut, so its rows are again one exit angle.

**Exposure times.** When the rows of a map have different exposure times and the exposure term of the normalisation
(section 4.12) is off, their intensities differ by the exposure alone; Analyze says so and offers to divide by the
exposure time of the file header.

Implementation: `src/gimap/features/analyze/domain/series_map.py`, `src/gimap/features/analyze/application/series_map.py`, `src/gimap/features/analyze/application/series_angles.py`

### 11.2 Traces and the peak in a window

Under the map (Analyze ▸ Series), a vertical band selects an x window `[x_lo, x_hi]`. The trace is either the mean intensity in the window or a property of the peak in it.

**Mean intensity.** For every row, the mean of the finite values in the columns with `|x − x_0| ≤ h`, where `x_0` is the window centre and `h` its half width (at least half the median grid step; one grid step by default). When no column lies inside, the nearest point is used, unless the window lies in a hole or beyond the ends of the map; then every row has no value.

**Default position.** The first window is put at the x where the last quarter of the rows differs most from the first quarter, in units of the noise of that column:

```text
score(x) = | mean_last(I) − mean_first(I) | / max( ν(x), median_x ν )                          (11.4)
ν(x) = 1.4826 · median_r | Δ²_r I(x) | / √6        (4 rows or more)                             (11.5)
ν(x) = √| mean_r I(x) |                             (fewer than 4 rows)                          (11.6)
```

`Δ²_r` is the second difference along the rows. A steady rise or fall cancels in it, so a trend is not counted as noise.
The window of 11 points is then centred on the peak there: the highest local maximum within 10 points of that x, in the mean of the last quarter of the rows where they grow and of the first quarter where they fade. Where a line grows or fades unevenly, (11.4) is largest on its flank, a few points from its centre, and a window placed there would hold part of the peak. Without a local maximum nearby, the window stays at that x.

For a trace of the peak's position, d, Δd/d₀ or width, the first window is instead centred on the strongest peak of the first quarter of the rows: the largest value of their mean above its running median over 4 windows (the 11 points of the window clear of both ends of the map). Δd/d₀ refers to the first frame with a peak in the window, and a phase that appears late is where (11.4) is largest. When no row of the first quarter holds a peak in that window (an amorphous film or an empty start; the criterion is that of rows whose window holds no peak, below), the window of (11.4) is used.

**A broad peak and its path.** A small-angle correlation peak spans 15–40 % of its q, and a running median over 4 windows follows such a peak instead of the background under it. The strongest peak of the first quarter is therefore also found by its prominence: its height above the higher of the two lowest points that separate it from any higher peak or from an end of the curve, an end counted at the curve's lowest value, so that a peak whose flank the edge of the detector cuts is measured from its free side (when the curve on that side never falls 5 times the noise below the peak, the peak must still rise above the mean of the 5 points at that end by 3 times the noise and 5 % of its prominence, so that a wiggle on a flat stretch beside the beam stop is no peak); its full width at half that prominence, and its centre midway between the two points at half that prominence (the curve's gaps filled across by straight lines; the end points of the curve are no peak; a peak stands out when its prominence is at least 5 times the curve's noise, 1.4826 · median |Δ²| / √6 of the measured points along x). When that width exceeds the 11 points of the window, the peak's path is followed: the rows are taken in 24 blocks of consecutive rows, and in each block the most prominent peak of their mean curve within 1.5 widths of where the peak was is the same peak when its width lies within a third and three times the last one (a narrower or wider peak is another, or noise where the peak faded, a point or two wide; the width carried on is kept within half and twice the last; the path starts at the first block that has it and ends at the first block with data but without it; a block without data is passed over). The window then runs from one width below the lowest to one width above the highest centre of the path, within the map. A peak followed through at least 80 % of the blocks *drifts steadily* (section 11.7) when it drifts and its centre `c` keeps one course by (11.48b) with `G = 0.15`, in `c` or, for a peak at positive x, in `1/c` (a length that grows at one rate bows in q). It drifts when it moves by at least one of its widths, or when, followed through at least 6 blocks, its centres span at least 0.1 of its widths and 0.15 of their median `|c|`, and Spearman's rank correlation of the centre with the block is at least 0.9 in magnitude: a broad correlation peak, as wide as its q, moves by a sixth of its q in a fraction of its width while the whole curve scales with it, and a sharp peak that moves by a sixth of its q moves by many widths. For blocks of noise alone `|ρ| ≥ 0.9` has a probability of 1.7 % over 6 blocks, 0.5 % over 8 and 0.02 % over 12.

**Peak in the window.** For every row, with the points `x_1 < … < x_N` of the window (`N ≥ 5`) and their finite values (at least 5):

```text
n_e  = max(1, min(3, ⌊N/5⌋))                                                                  (11.7)
b(x) = ȳ_L + (ȳ_R − ȳ_L) · (x − x̄_L) / (x̄_R − x̄_L)                                           (11.8)
z_j  = y_j − b(x_j),   w_j = max(z_j, 0)                                                        (11.9)
x_pk = ∑ x_j w_j / ∑ w_j                                                                       (11.10)
σ_m² = ∑ (x_j − x_pk)² w_j / ∑ w_j                                                             (11.11)
FWHM_m = 2.3548 · σ_m                                                                          (11.12)
A    = ∑ ½ (z_j + z_{j+1}) (x_{j+1} − x_j)                                                     (11.13)
h_pk = max_j z_j                                                                               (11.14)
```

`(x̄_L, ȳ_L)` and `(x̄_R, ȳ_R)` are the means of the first and of the last `n_e` finite points. So the background line uses 1 point at each end for windows of 5–9 points, 2 for 10–14 points and 3 from 15 points. `z_j` is the net intensity and `w_j` its positive part. A row without anything above the background gives no value. The area uses the unclipped net intensity on the row's own, unevenly spaced x. Position and width are in the unit of the map's x; the area is intensity × that unit.

The window is the same for every row and does not follow the peak. `FWHM_m` is a moment width; it equals the FWHM of a Gaussian that lies well inside the window. It grows with the window (tails, a sloping wing) and has no error; the batch fit (section 11.3) gives a fitted FWHM with its error. The area `A` is smaller than a fitted peak area, since the window cuts the tails and the line (11.8) goes through them: for a Gaussian on a sloping background, a window 1.5, 2, 2.5, 3 and 4 FWHM wide gives 0.50–0.56, 0.75–0.81, 0.90–0.94, 0.96–0.98 and 1.00 of its area (10–30 points in the window; fewer points, the lower value). A ratio of two windows and the change of `A` along the rows hold while the peaks keep their widths. The CSV export says this in its header.

**Rows whose window holds no peak.** A row holds a peak when its largest net intensity `max_j z_j` (11.9) lies inside the window, not among the `n_e` points at either end that the background line goes through, and is at least 5 ν̄. Here ν̄ is the smallest of three medians of ν(x) (11.5), the noise along the rows: over the window's columns, over its `n_e` edge columns at each end, and over the columns beside the window (within 3 window widths of it). A peak that moves slowly or jumps once leaves ν unchanged; one that grows or falls faster than a straight line along the rows (a fast crystallisation, an αi scan through the Yoneda band) raises ν in its own columns, and the smallest median keeps its first rows from being taken for noise. Rows with fewer than 5 finite points in the window, and frames without beam, are not counted. When at least max(3, 10 %) of the counted rows hold a peak and at least max(2, 10 %) do not, the line above the trace names the others: their peak may lie outside the window, with only its tail inside, or not be there yet. Traces of the position, d, Δd/d₀ and width leave these rows out, since the centroid of noise is no position; the area, height and mean intensity keep them.

Implementation: `src/gimap/features/analyze/domain/series_map.py`, `src/gimap/features/analyze/application/series_map.py`

### 11.3 Batch fitting of the ring peaks of every frame

Batch Export ▸ Fit ▸ Peaks of the ring regions fits one peak per cut region in every GIWAXS frame. Each cut region with a q window `[q_lo, q_hi]`, a χ range (default 0–90°) and a both-sides flag is one target. GISAXS frames have no peak targets.

**Fit window and data.** The fit window is the region's window widened by its own width on each side:

```text
W = [ max(0, 2 q_lo − q_hi), 2 q_hi − q_lo ]                                                   (11.15)
```

A window of only ± one FWHM would leave too little background to tell it from the tails of a pseudo-Voigt. With the frame's q maps, I(q) is binned straight from the valid pixels above the sample horizon in the region's χ range, at the detector's own q step (at least 10 bins; the width/100 when the step is unknown). The uncertainty is Poisson when the frame holds counts (an integer frame without a background file and without mirror filling, section 6.4); otherwise it is the pixel scatter. With an active intensity correction the variance is scaled as in section 5.5. Without q maps, the region's own I(q) curve is used (2θ converted to q).

**Model.** The single-peak fit of Analyze's cut regions:

```text
I(q) = A · P_pV(q; q_0, Γ, η) + b_0 + b_1 (q − q_0,start)                                      (11.16)
P_G(q) = √(4 ln 2 / π) / Γ · exp(−4 ln 2 (q − q_0)² / Γ²)                                      (11.17)
P_L(q) = (2 / (π Γ)) / (1 + 4 (q − q_0)² / Γ²)                                                 (11.18)
P_pV = η P_L + (1 − η) P_G                                                                     (11.19)
```

Both shapes have unit area and the FWHM `Γ`, so `A` is the integrated intensity above the background; (11.19) is a pseudo-Voigt profile with a common FWHM and a free mixing η (Thompson et al., 1987, for the profile family). `q_0,start` is the starting centre. The parameters are found by weighted least squares (`scipy.optimize.curve_fit`, σ as weights, `absolute_sigma=True`, at most 20000 evaluations) with the bounds `q_0 ∈ [q_min, q_max]` of the points, `Γ ∈ [0.5 δq, 2 S]` (δq the median step, S the span of the points), `A ≥ 0`, `η ∈ [0, 1]`. A Gaussian or Lorentzian profile is fitted with η fixed (five parameters).

```text
χ²_red = ∑ ((y − f)/σ)² / (N − p)                                                              (11.20)
err(p_k) = √C_kk · √max(1, χ²_red)                                                              (11.21)
h_pk = A · P_pV(q_0; q_0, Γ, η),    d = 2π / q_0                                               (11.22)
```

The error of d is (11.76) (section 11.20).

A fit is not reported (its row keeps the reason) when there are fewer than 7 points in the window, when `A ≤ 0` ("no peak above the background"), when `A < 3 · err(A)` ("no significant peak"), or when `Γ ≥ 0.9 S` ("the peak is as wide as the window").

**Starting values.** The person chooses one rule for the whole batch:

- *fresh*: every frame from its own data. The background line goes through the means of the first and last `max(1, min(3, ⌊N/6⌋))` points; the start centre is the highest point above that line, the start width Γ_0 its half-maximum width (at least 2 steps), `A_0 = 1.064 · h_pk · Γ_0`, `η_0 = 0.5`.
- *previous* (default): centre, FWHM, area and η of the last successful fit of the same peak. The background start is always taken from the frame's own window.
- *first*: the values of the first successful fit of that peak.

The start centre is clipped into the window. A failed fit is not remembered, so the next frame starts from the last good result. There is no extrapolation from earlier frames.

The table gives per frame and peak: q (Å⁻¹) and its error, d (Å), FWHM (Å⁻¹) and its error, area and its error, height, η, χ²_red and the note.

For GISAXS frames, the batch fit sends each frame's horizontal cut (the halves chosen) to Predict parameters, with the compositions of the automatic analysis (section 8.5); **Model** can give the composition (a sphere, a random cylinder or an upright cylinder, with a paracrystal). Every frame is predicted from its own data, so the starting-value rule applies to the peaks only. The table has the most probable solution of each frame with its probability, χ²ᵣ (8.6) and log RMSE; lengths are in nm, q in nm⁻¹. A frame takes some seconds to a few minutes, depending on the number of points and the computer.

Implementation: `src/gimap/features/analyze/application/batch_fit.py`, `src/gimap/features/analyze/domain/peak_fit.py`, `src/gimap/features/analyze/domain/regions.py`

### 11.4 Curves made comparable

Stages, odd frames and Compare work on one representation of the curves. With the image `I_{f,b}` of frames `f` and bins `b` (NaN where a frame has no data):

```text
y_{f,b} = log10 I_{f,b}            if I_{f,b} > 0,   else missing                              (11.23)
bin b kept  ⇔  q_b finite, q_b in the q range, y finite in ≥ 95 % of the frames with data      (11.24)
y_{f,b} ← median_f y_{f,b}         where missing (kept bins only)                              (11.25)
ȳ_f = mean_b y_{f,b}                                                                            (11.26)
x_{f,b} = y_{f,b} − ȳ_f            (shape only, default);   x_{f,b} = y_{f,b} otherwise         (11.27)
```

Fewer than 3 kept bins is an error ("widen the q range"). Non-positive values (gap codes, zero counts) are missing, not zero. Equation (11.25) fills gaps within a row only when at least one kept bin has finite positive intensity in that row. The frames with data in (11.24) are those with a finite positive value somewhere in the q range: a blank frame or a missing file says nothing about which bins are measured and does not count towards the 95 %. A row with no finite positive value in the q range, or with no kept bin of finite positive intensity, is marked odd before the neighbour tests. It retains its index with no level or component scores. Neighbour tests run separately on each uninterrupted block of at least four rows with data. It contributes to neither neighbours nor stage fits nor start and end states. With *shape only* an overall change of intensity (beam current, thickness, exposure) does not count as a change of structure; the level `ȳ_f` is exported separately.

Implementation: `src/gimap/shared/series_stages/comparable.py`

### 11.5 Odd frames

An odd frame matches neither the frames before it nor those after it, by far more than the series moves from frame to frame there. It is found before any principal component, because one odd frame would otherwise become a component of its own. The search needs at least 4 frames. Below, `x` holds only the frames still in the search, and `f` and `j` are positions in that list.

```text
Δ_{j,b} = | x_{j+1,b} − x_{j,b} |                                                              (11.28)
s_j     = RMS_b Δ_{j,b}                     (step j → j+1)                                     (11.29)
s_typ   = max( median_j s_j, 10⁻¹² )            (typical step)                                     (11.30)
u_b     = 1.4826 · median_j Δ_{j,b}         (usual step of bin b)                              (11.31)
S⁻_f    = median of x over rows f−3 … f−1,   S⁺_f = median over rows f+1 … f+3                 (11.32)
d^±_f   = x_f − S^±_f,   d_f = the one of d⁻_f, d⁺_f with the smaller RMS                     (11.33)
m_f     = max( median_{j ∈ J_f} s_j, s_typ ),    J_f = {f−4 … f+3} without f−1 and f           (11.34)
```

Only the sides that exist are used; at an end of the series there is one side. The distance is to the *closer* side: a frame right after a sudden change matches the frames that follow it, so it is not odd.

For a single-precision series map, the RMS difference in the numerator of each test below must also
exceed `2 ε₃₂ / ln(10) ≈ 1.04 × 10⁻⁷` in log₁₀ units, with `ε₃₂ = 2⁻²³`. For normal floating-point
intensities, this allows half an epsilon of relative rounding in each of two values and their two
row means after taking logs. This numerical check applies to each single-precision input separately
in Compare, before using an odd-frame flag. For Analyze batch tables identified by their header,
eight significant digits give an analogous threshold of `2 × 10⁻⁷ / ln(10)`, even after loading as
double precision. The comparison JSON records the applied tolerance as `odd_frame_log10_roundoff`.
Other double-precision inputs have no such extra threshold.

**Whole-curve test.**

```text
odd  ⇔  RMS(d_f) / m_f > 5   and   RMS(d_f) > 5 s_typ,    z = RMS(d_f) / m_f                       (11.35)
```

**Spike test** (only when the whole-curve test fails). The part of the difference that has the same sign against both sides:

```text
c_{f,b} = sign(d⁻_b) · min(|d⁻_b|, |d⁺_b|)   if d⁻_b · d⁺_b > 0,   else 0                      (11.36)
T_f     = the n_top bins of largest c², n_top = max(3, round(0.01 N_b))                          (11.37)
μ_f     = max( RMS_{b∈T_f} u_b,  median_{j∈J_f} RMS_{b∈T_f} Δ_{j,b} )                          (11.38)
odd  ⇔  RMS_{b∈T_f} c_{f,b} / μ_f > 8,        z = that ratio                                    (11.39)
```

`N_b` is the number of kept bins. At an end of the series `c = d` of the one side. A steady change lies between its neighbours and gives `c = 0`; a step matches one side. The threshold 8 is higher than 5 because these bins are the largest of the frame: in noise alone they reach about 3.5 times their usual step. The spike test is needed because a spike is diluted over the whole curve: a hot column 25 times too bright in 1 % of the bins is 1.4 in log10 there but only about 0.14 RMS.

**Detector or sample.** The difference is called *narrow* ("probably the detector, not the sample") when its `n_top` largest bins hold more than 80 % of its squared sum. The reported q is the median q of those bins.

**Repeated search.** An odd frame does not vote for its neighbours. After a pass, the odd frames are removed and the search is repeated, at most 3 passes. In a later pass only frames that were within 3 positions of a frame newly removed in the previous pass can be added. The search stops when nothing new is found or fewer than 4 frames remain. In the stage search, if fewer than 3 frames would be left, no frame is called odd. So two or three glitched frames in a row are all found; four or more alike frames are a state of their own (at the ends, three). A change in the first or last one or two frames cannot be told from an artefact, because only one side exists; it is reported as odd with its reason.

**Frames without beam.** In Series and In-situ series a frame of nearly no intensity is odd whatever its shape. With the mean ȳ_f of the
intensity of frame f over the compared bins (NaN bins left out), divided by its exposure time when the frames' exposures
differ and the map is not divided by them, and M the median of ȳ over the frames:

```text
dim  ⇔  ȳ_f < 0.05 M   for every frame of a run of consecutive frames,
        and ȳ ≥ 5 · median_run ȳ  for the frame before and the frame after the run (those that exist)      (11.39a)
```

A beam that was lost or a shutter that stayed closed gives such a run with a step at its edges (the median, so that
a frame half lit as the shutter closes does not hide the dark frames after it); a sample that grows from nothing
brightens by small steps and is not caught. A thicker attenuator put in during the run dims frames the same way
while the map is not normalised. In Analyze ▸ Series ȳ_f is divided by the exposure time when the frames'
exposures differ (by more than 1 %) and the map is not divided by them; a frame whose exposure is not known is then
not tested. In-situ series test the curves as they are. Compare, which knows no exposure times, gives this reason
only to a frame that is odd for its shape as well: a dimmer copy of the same curve may be a shorter exposure or an
attenuator rather than a lost beam. The reason gives ȳ_f / M (*0.4 % of the series' median
intensity: probably no beam*). A map with a background taken off (M ≤ 0) is not tested.

**Frames of another intensity.** A frame whose shape matches its neighbours but whose overall intensity does not is
odd as well. With L_f the frame's mean log10 I over the compared bins (Analyze ▸ Series adds log10 of 1 / exposure
time where the frames' exposures differ and the map is not divided by them):

```text
step  ⇔  |L_f − (L_{f−1} + L_{f+1})/2| > log10 1.5   and   |L_{f+1} − L_{f−1}| < ½ |L_f − (L_{f−1} + L_{f+1})/2|      (11.39b)
```

The frame departs by more than a factor 1.5 from the mean of the two frames beside it while those two agree within
half that departure (a frame counted twice as long on a series that dims departs by a little less than 2). A sample that grows or a film that thins brightens or dims the series by small steps, and a lasting
change (a new attenuator, a beam refill) moves every later frame with it; neither is caught. One frame at a fifth of
the beam, behind an attenuator or with a shorter exposure is. The first and the last frame, frames beside an odd
frame and frames already odd are not tested. The reason gives 10^(L_f − (L_{f−1} + L_{f+1})/2) (*20 % of the
intensity of the frames beside it, with their shape*), the causes that fit a dimmer frame (a shorter exposure, an
attenuator, a drop of the beam) or a brighter one (a longer exposure, an attenuator taken out, a stronger beam), and
names the exposure time and the beam monitor to check.
Compare tests each series the same way.

Odd frames keep their row: they are assigned to the stage they lie in, but they are left out of the components, the cut, the stage means, the end states of Compare and (on request) the next Batch Export.

Implementation: `src/gimap/shared/series_stages/comparable.py`

### 11.6 Main components

With the kept (not odd) rows `K` and their mean `x̄`:

```text
X_K − x̄ = U S Vᵀ,    γ_i = S_ii² / ∑_l S_ll²                                                          (11.40)
n_pc = min( 10, first n with ∑_{i≤n} γ_i ≥ 0.95, rank )                                            (11.41)
scores = (x − x̄) V_{n_pc}ᵀ          (rows with data, including odd ones)                              (11.42)
```

The sign of a component is arbitrary. It is turned so that the mean score of the last `n_end` kept rows minus that of the first `n_end` is not negative, `n_end = max(1, min(10, ⌊|K|/4⌋))`. The first component is the "Change along the series" trace of Analyze.

Implementation: `src/gimap/shared/series_stages/comparable.py`, `src/gimap/shared/series_stages/stages.py`

### 11.7 Stages: segmentation and its stopping rule

The scores of the kept rows are cut into at most 8 stages of at least 5 frames. Within each stage every component follows its own straight line in the frame index.

**Long series.** With more than 1500 kept rows, the kept rows are averaged in blocks of `n_blk = ⌈|K|/1500⌉` consecutive kept rows. A block's position `t` is the frame index of its first row, so the gaps of odd frames stay. The shortest stage is then `max(1, ⌈5/n_blk⌉)` blocks. Otherwise `n_blk = 1` and `t` is the frame index.

**Cost of a stage.** For the rows `i … j−1` with positions `t` and scores `s` (vectors of length `n_pc`):

```text
C(i,j) = ∑ ‖s_f − s̄‖² − ‖ ∑ (t_f − t̄)(s_f − s̄) ‖² / ∑ (t_f − t̄)²,      clipped at 0             (11.43)
C(i,j) = ∞                                    when j − i < shortest stage                       (11.44)
```

This is the summed squared residual of an independent least-squares line per component.

**Optimal cut.** Dynamic programming gives the exact optimum for every number of stages `M = 1 … 8` (optimal partitioning; Jackson et al., 2005):

```text
V_1(j) = C(0, j),    V_M(j) = min_{i<j} [ V_{M−1}(i) + C(i, j) ],    C_M = V_M(n)                (11.45)
```

**What noise would explain.** A penalty in the style of the Bayesian information criterion (BIC; Schwarz, 1978), with the noise taken from second differences of the scores (a straight drift has none):

```text
σ²_c = median_f ‖ s_{f+1} − 2 s_f + s_{f−1} ‖² / (6 n_pc)                                          (11.46)
P    = σ²_c · (2 n_pc + 1) · ln n                     (n rows or blocks cut, n ≥ 4; else P = 0)      (11.47)
```

The factor 6 is the variance of a second difference of white noise.

**Stopping rule.** Start with one stage. Add stage `M` while

```text
C_{M−1} − C_M ≥ max( 0.05 · C_1,  P )                                                           (11.48)
```

and stop at the first `M` that fails, without look-ahead. The 5 % is of the *one-stage* residual `C_1`, not of the residual still left: real curves are not exactly piecewise straight, so a noise criterion alone would keep splitting. Invented example: with `C_1 = 100`, `C_2 = 17`, `C_3 = 1.0`, `C_4 = 0.45` and `P = 0.3`, the gains are 83, 16 and 0.55 against the bar 5, so 3 stages are suggested. The share `C_M / C_1` is recorded for every `M` (`unexplained_by_stages`), and the person may choose another number of stages.

**Steady change.** An intensity that changes at one steady rate bends in log I, so a bend found by (11.45) is checked on the intensity itself. For each boundary of the suggested cut, over the kept rows `f` of the two stages it separates, the 6 bins of largest standard deviation of `x_{f,b}` (11.27), each more than 2 % of the compared q span from the others, give traces `z_f`: the mean of `10^{x_{f,b}}` over the bin and its 2 neighbours on each side, the intensity relative to the frame's geometric mean (linear in a peak's intensity while the peaks fill a small part of the compared q range, so that the geometric mean follows the background). Their common course `c_f` is the score of the first principal component of the six traces, each minus its mean and not scaled: relative to the frame's geometric mean, a weak peak that grows several times changes as much as a strong one that fades by a fifth (traces scaled to equal spread let slow, small changes outweigh a weak phase that starts late; traces scaled by their noise let the flanks of drifting peaks split a steady drift). One process that changes the curve moves every trace along it, and a steady drift of the peaks keeps it straight to first order. For a course `y_f` (a trace or `c_f`, `n` rows), `ŷ_f` is its least-squares line in the frame index and `h_f` the least-squares fit, among a line with a bend `a + b f + c max(0, f − k)` and a line with a step `a + b f + c [f ≥ k]` at a row `k` with at least three rows on each side, of the smallest residual sum of squares `S_h`. The step catches a change at mid-series, which a bend fits poorly. The noise comes from second differences of evenly spaced neighbours; rows left out as odd leave gaps, which are skipped, and with fewer than three such triples `σ_y = √(S_h / (n − 3))`:

```text
σ_y = median_f |y_{f+1} − 2 y_f + y_{f−1}| / (0.6745 √6)                                         (11.48a)
D   = max_f |h_f − ŷ_f|,     D ≥ G · (max_f h_f − min_f h_f)   and   D ≥ 3 σ_y                    (11.48b)
```

A course for which (11.48b) holds changes course there: the common course with `G = 0.04`, a single trace with `G = 0.15`; a flat course (`D` or the range zero) does not. A boundary where neither changes course is left out (`steady` in the record) and one stage fewer is suggested, until every boundary of the suggested cut has one or one stage is left. A pace that changes 1.5 times halfway departs by 0.05 of the range, 2 times by 0.09, 2.5 times by 0.11, and an induction period of a sixth of the series by about 0.1; a straight trend in noise reaches 3 σ_y in about 2 % of the courses of 12 rows and in under 1 % from 20 rows. The single traces catch a second process that starts, steps or stops while a larger one runs on and leaves the common course nearly straight. Their larger `G` is for a moving peak: the intensity at a fixed q bends as the peak passes, by up to 0.07 of the range for a drift of one to two peak widths. The common course departs by up to 0.03 for a drift of every peak by up to half its width and by 0.02–0.05 for up to one width: on invented series of 12 and 30 frames (noise 5 % of √I) a steady drift by up to half a width stays one stage, one by about one width is cut into two stages in about half of them, and one by two widths always. The position of a peak follows such a drift (section 11.2). When two or more stages are suggested and the strongest peak of the first frames drifts steadily (section 11.2, *a broad peak and its path*), the stages are said to possibly come from that steady move (the intensity at a fixed q bends as the peak and the curve's shape move past it), with the peak's first and last centre on its path and its drift in widths; Compare says the same under a series' stages. The noise comes from the traces, not from error bars, which may be under-estimated. One stage with a boundary left out reads "a steady change, without a jump, a delayed start or a change of pace by 1.5 times or more", with the frame of the bend in log I. On invented series of 12 and 30 frames (one peak growing by up to 2×, four fading by up to 60 %, noise 5 % of √I), a change linear in intensity is one stage (2–3 without this check), while a step, an onset at mid-series, a rise-and-fall, a pace that changes 1.5, 2 or 2.5 times halfway, an induction period of 15 % or 25 %, a 20 % fading of two peaks that starts halfway while the others change linearly, and a weak peak growing 5× with a late start, a step, a doubled pace or a sigmoid while strong peaks fade linearly stay 2 stages or more.

When the frames' mean intensity over the compared bins, `m_f = mean_b 10^{y_{f,b}}`, keeps one course by (11.48b)
with `G = 0.04` (no jump of the beam and no change of pace of the whole curve), the same test is made on the absolute
traces `z_f · 10^{ȳ_f}`, and a boundary where they keep their course is left out as well. A ring that grows at a
steady rate while a broad halo under the whole compared range fades changes the geometric mean of the frames, and
relative to it the ring's intensity bends although every intensity changes linearly: on an invented GIWAXS series of
12 frames in which a ring grows 2.7 times while the halo fades by three quarters, its pace relative to the geometric
mean grows 2.5 times, and the series is one stage only with the absolute traces.

**What changes between stages.** For each stage, the mean of `log10 I` over its kept rows on the compared bins (unfilled values). Between stage `s−1` and `s`:

```text
Δ_b = m_{s,b} − m_{s−1,b},    Δ_b ← Δ_b − mean_b Δ_b                                            (11.49)
change in percent = 100 · (10^{Δ_b} − 1)                                                        (11.50)
```

Up to 3 q of the largest positive `Δ` ("grows most") and of the most negative ("falls most") are listed, each more than 2 % of the compared q span from the others. The change is relative to the rest of the curve. Compare shows them in the tooltip of its folded *Odd frames and stages of every series* and writes them into its JSON record (`stage_details`: each `x` with its `percent` of (11.50)). The representative frame of a stage is its kept frame nearest (least squares) to the stage's mean `x`.

A stage is a description, not a phase: a smooth change is also cut where its pace bends. What grows or falls between stages says whether a boundary is structural.

Implementation: `src/gimap/shared/series_stages/stages.py`, `src/gimap/features/analyze/application/series_stages.py`

### 11.8 How fast: the half and 90 % frames

On the first-component scores `v` of the kept rows, in row order (at least 6 values):

```text
m_i   = median( v_{i−2} … v_{i+2} )          (window cut at the ends)                           (11.51)
start = median( m_1 … m_a ),   end = median( m_{n−e+1} … m_n )                                  (11.52)
a = max(1, min(5, ⌊n/5⌋)),   e = max(1, min(10, ⌊n/5⌋))
g_last < 0.15 · max_j g_j                                                                         (11.52a)
share_i = (m_i − start) / (end − start)                                                         (11.53)
```

The half frame is the first kept row with `share ≥ 0.5`, the 90 % frame the first with `share ≥ 0.9`. Nothing is given when `|end − start| < 10⁻¹²`. The 90 % frame is given only when the change has levelled off, (11.52a): `g_j` is the absolute slope of the least-squares line through `w = max(3, ⌊n/5⌋)` consecutive `m_i` from row `j` (in the frame index), `g_last` that of the last `w`. Otherwise the change still goes on at the last frame, and the text says so ("not yet" in Compare). Compare also withholds it while the strongest peak of a series in the compared range (section 11.2, *a broad peak and its path*, on its kept frames, at least 6) still moves: when the peak drifts steadily, or drifts and its centre `c` has not levelled off by (11.52a), in `c` and for a peak at positive x in `1/c` too. The common first component can saturate while the peak still moves at one rate. In Analyze and Fitting they are given only when more than one stage is suggested; Compare always gives them.

**The largest step (Compare).** On the scores `u_i` of the main components of Compare — (11.40)–(11.42) over the kept frames of all series together, at most 10, their number in the record — of one series' kept rows in row order (at least 6), with `a` and `e` the mean scores of its start and end frames as in (11.56)–(11.57) and `m_i` the five-row median of `u_i` as in (11.51), per component:

```text
s_i = ‖u_{i+1} − u_i‖,   σ_s = median_i ‖u_{i+1} − 2u_i + u_{i−1}‖ / √3                      (11.53a)
D   = max( ‖e − a‖,  max_i ‖m_i − a‖,  max_i ‖m_i − e‖ )                                         (11.53b)
sudden  ⇔  s_max > 5 σ_s   and   s_max ≥ 4 median_i s_i   and   s_max ≥ 0.30 D                   (11.53c)
```

`σ_s` is the step that noise alone makes (for independent noise a second difference is √3 times a step; a steady drift cancels in it). The second condition keeps a fast but even drift from counting as a step; `D`, the larger of the net change and the widest excursion, keeps a series that returns to its start from being divided by almost nothing. The factor 5 keeps pure noise below the threshold over 40–200 frames. Compare reports the two frames of `s_max` and `s_max / D`, shown as at most 100 % (the record keeps the ratio); the steps are taken between consecutive kept rows, so an odd frame between them is skipped and said. Every main component is used, so a jump along the second main change is found too. Components beyond the main ones are left out: they hold mostly noise, which would hide a jump of a few times the noise of one point.

Implementation: `src/gimap/shared/series_stages/stages.py`, `src/gimap/shared/series_stages/steps.py`

### 11.9 Where the stages are used

- **Analyze ▸ Series**: on the map's own x and halves, over the whole x axis or the x range shown. The record (`<series>_stages.csv` with a JSON) gives every frame's stage, odd flag, reason, level and component scores, and the method in words.
- **Fitting ▸ In-situ series**: on the curves as they will be fitted (halves, range and left-out points of Single analysis), on the q (nm⁻¹) grid of the first usable curve; the others are linearly interpolated, never extrapolated. Curves that cannot be used are skipped and named. The start rule *stages* begins every new stage from the model of Single analysis and otherwise from the previous converged frame.

Implementation: `src/gimap/features/analyze/application/series_stages.py`, `src/gimap/features/fitting/application/series_fit.py`

### 11.10 Compare

The Compare page puts several series side by side. All series must have the same x label.
Before gridding individual curve files, Compare multiplies q stated in nm⁻¹ by 0.1 to obtain Å⁻¹. The unit is taken only from a file's header or metadata, never from the q values. For a series with unlabelled files the page asks once for the unit, which then applies to those files before interpolation; until one is chosen they are compared as Å⁻¹, and `q_unit_notes` of the record says `q unit assumed for files without units: angstrom^-1` (`chosen` once a unit is chosen).

When a project is reopened, a curve file that changed since saving is read as it is now and named once (`changed_since_project_saved: true` for that input). A missing or unreadable file keeps its frame number as a frame without data: it is left out of averages, differences and the coverage of (11.24), and the tables write `file missing or unreadable`, the record `missing: true`.

For individual curve files the count of finite x and I pairs, zero and negative intensities included, is taken
before interpolation and can exceed the number of points compared. The percentage difference gives equal weight to
each compared position; it does not use per-point standard deviations and has no significance test.

**Common grid.**

```text
x_lo = max_series ( lowest x with data ),   x_hi = min_series ( highest x with data )           (11.54)
grid = the first series' x in [x_lo, x_hi]          (at least 3 points)                          (11.55)
```

Frames are interpolated linearly in I between adjacent finite measurements, without extrapolation.
A non-finite intensity breaks the line. When rows are omitted entirely, interpolation across a step
is suppressed if the step exceeds ten times the larger of the median positive step and the smaller
of the positive neighbouring steps (one neighbour suffices). The endpoints remain. This permits
gradually changing spacing on logarithmic grids. Shorter omissions without an explicit missing
value can still be interpolated. The same rule aligns individual curve files and stored curves
to the first frame's grid before comparing series.

**One representation, one space.**

1. The curves of all frames of all series are stacked and made comparable together (section 11.4): the 95 % coverage is counted over the stack, with the chosen q range and *shape only* (default on).
   A retained point must also have finite positive intensity in at least one frame of every series.
   This prevents median replacement from supplying an entire sample at that position. At least
   three points must remain. The JSON record lists excluded grid positions in `excluded_x`.
2. Odd frames are found per series, on that series' block of the common representation (section 11.5). They can differ from the odd frames Analyze shows for the same series, because the grid and range differ.
3. The main components (section 11.6) are computed once from the kept frames of all series. Each series' scores are its rows in that common space. Each component is turned so that, summed over all series, the mean of the last `n_end` kept frames minus the first `n_end` is not negative.
4. Per series: the half and 90 % frames (section 11.8) along the common first component; its own stages (section 11.7) on its block, with its own components (none when it is too short to cut).

If a series has no usable frame after these exclusions, the comparison stops.

**End and start states.** The default request is 10 frames per state. For a series with
`M` retained frames after exclusions, `N_e = min(requested, max(1, floor(M/5)))`, so that a short series is compared
at its start and end, not by its two halves, and the two averages never share a frame; a series of one retained frame
(a sample) has `N_e = 1`, and its two states are the same frame.
The plot shows the arithmetic mean of end-frame intensities on the common grid. The distance
table uses the mean of the log intensities, centred per frame for shape-only comparisons.

```text
e_i = mean of x over the last N_e kept frames of series i                                       (11.56)
a_i = mean of x over the first N_e kept frames of series i                                      (11.57)
δ_ij = 100 · ( 10^{ RMS_b( e_i,b − e_j,b ) } − 1 )   [%]                                        (11.58)
```

`δ_ij` is the typical ratio of the two end-state curves expressed as a percentage of intensity (of shape, when *shape only* is on). The same formula with `a` gives the table at the start. For example, an RMS log10 difference of 0.01 is 2.3 %. The change of one series, from its start to its end state, is the same formula between `a_i` and `e_i`: `Δ_i = 100 · ( 10^{ RMS_b( e_i,b − a_i,b ) } − 1 )`.

**Samples.** A sample (one curve file, Add ▸ Samples) is a series of one frame: `M = N_e = 1`, so `a_i = e_i` is its
curve, and it has no odd frames, stages, half and 90 % frames or change `Δ_i`; `δ_ij` (11.58) is then the difference
of two curves. Beside series it enters the same main components as one more frame: its score is drawn as a level on
the change plot and as one point on the paths plot. The page notes a curve of which fewer than half of the points with data lie in the compared range,
because `δ_ij` then describes only that part. From the `# observation:` line of curves Analyze wrote it also notes a
background subtracted from some curves only (the background then enters `δ_ij`) and different intensity units (only
the shape can then be compared).

**Groups** (three or more series). Ward linkage (Ward, 1963; SciPy, Euclidean distance) is run on the end-state vectors `e_i` themselves, not on the percentage matrix. With the sorted merge heights `g_1 ≤ … ≤ g_{n−1}`:

```text
r_m = g_{m+1} / max(g_m, 10⁻¹²),    m* = argmax_m r_m                                           (11.59)
no split  ⇔  r_{m*} < 2   or   max_ij δ_ij < 2 %                                                (11.60)
otherwise cut the tree at (g_{m*} + g_{m*+1}) / 2                                               (11.61)
```

Groups are numbered in series order. So "alike" and "different" are read from a jump of the merge heights, not from a fixed threshold; the 2 % floor keeps series that differ by less than about 2 % of intensity in one group (an RMS log10 difference of 0.0086). Below three series every series is in group 1.

**What the results say.** For two series: their end-state and start-state distances. For three or more: the groups and the series that differs most, the one with the largest mean of its row of `δ`. The share shown with the first main change, "Component 1 (… %)" above the change plot, is `γ_1` of (11.40), the share of the variance of all kept frames about their common mean that the first component explains.

Implementation: `src/gimap/features/compare/domain/comparison.py`, `src/gimap/features/compare/application/use_cases.py`

### 11.11 Limits of the series methods

- Stages and odd frames are found in frame order. With uneven time steps (skipped frames, a paused acquisition), a change that is steady in time is not straight in frame order and may be cut.
- A gap excludes a grid point when coverage falls below 95 % or one series has no usable intensity there. At a retained point, the median replacement of section 11.4 can still affect individual frames.
- The thresholds (5, 8, 0.8, 5 %, 2×, 2 %) are working choices stated in the code; no noise model of the user's detector gives them. Stage boundaries, odd-frame flags and groups carry no confidence values.
- A series measured on a much finer grid than the first series is compared only at the first series' points (section 11.10).

### 11.12 The timeline: how far each frame is from its neighbour and from a reference frame

The comparison of consecutive frames follows Xi-cam’s Timeline. GIMaP estimates the noise from the series as described below. [Xi-cam, section 3.4](https://journals.iucr.org/s/issues/2018/04/00/xe5032/)

Under the map (Analyze ▸ Series, the plot under the map: *χ² to the frame before* or *χ² to the reference frame*), every row `r` of the map is compared with the row before it and with a reference row `r_ref` (Options ▸ Reference frame, the first by default). The rows are mean intensities without their σ, so the noise of every x column is taken from the series itself, as in Eq. (11.5) (Eq. (11.6) below 4 rows), and no column counts as quieter than the median column.
A series of at least 100 rows takes this noise in `B = min(20, ⌊rows / 50⌋)` blocks of consecutive rows of nearly equal
size, each from its own rows (a column a block gives no noise for, most of its frames without data, takes that of
the whole series), and a row has the noise of its block: the counting noise of a run whose intensity grows
grows with it, and one noise for the whole run would put the χ² of its first frames below 1 and of its last above.

```text
s_r(x)    = max( ν_B(x), median_x ν_B )   (B: the block of row r)                                (11.62)
χ²(a, b)  = 1/n · ∑_k (I_a(x_k) − I_b(x_k))² / ( s_a(x_k)² + s_b(x_k)² )                         (11.63)
χ²_prev(r) = χ²(r, r − 1),   χ²_ref(r) = χ²(r, r_ref)                                            (11.64)
```

The sum runs over the `n` columns where both rows have a value (the x range shown in the map when Options ▸ Stages compare says so). Two frames that differ by noise alone give χ² ≈ 1, somewhat less where the floor of (11.62) raises the noise of
quiet columns. A **jump** is a row whose `χ²_prev` is a local maximum (not smaller than its neighbours) above both 3 and `median + 5 · 1.4826 · MAD` of the finite `χ²_prev` values; at most the 10 largest are marked. The plot also draws the stage boundaries (section 11.7, dashed) and the odd frames (section 11.5, ×). A click on the plot picks the row nearest on the frame axis and shows its frame. The table (Export ▾ ▸ Timeline as Table…) writes per frame `chi2_to_previous`, `chi2_to_reference`, `jump`, `stage`, `odd` (and `time_s`), with the method in its record.

`χ²` is a distance in units of the frame-to-frame noise, not a goodness of fit: σ is estimated from the series, so a series whose every frame changes (a steady drift) raises the noise estimate only through the curvature of the drift, and a column that is noisy in every frame weighs less. When the median over the columns of the median |second
difference| is at most 10⁻⁵ of the median |I| (rounding alone: synthetic, interpolated or smoothed frames; counted
frames have a noise of 1/√I of the intensity), the frames show no frame-to-frame noise: the plot's title, the table and
its record say that χ² is not in units of noise, and only the shape of the line is to be read. Implementation: `src/gimap/features/analyze/domain/series_timeline.py`, `src/gimap/features/analyze/application/series_results.py`

### 11.13 Chained fit of an In-situ series

For the fitted-parameter trend, elapsed time is the detector time of the frame minus the earliest
detector time among the fitted frames with times. The plot and the exported `elapsed_time_s` column
use the same origin. A missing acquisition time stays blank. Numeric frame times and calendar
timestamps are kept separately in the JSON. Refine error bars show the recorded local standard
errors (§9.8). For Predict, the trend shows the median and central 68% interval when available (§9.13).

When the network and the manual fit use different size laws, weights or resolution, the network supplies a
starting point for a local fit under the manual settings. The two candidate fits are ranked on the same objective.

Fitting ▸ In-situ series ▸ *Previous result, Predict at chain breaks* refines every frame from the converged result of the frame before (as *The previous frame's result*). The chain **breaks** if the fit fails or does not converge, a new stage begins, or χ²ᵣ satisfies Eq. (11.65).

```text
χ²ᵣ(i) > 2   and   [χ²ᵣ(i) > 3 · χ²ᵣ(p)   or   χ²ᵣ(i) > 3 · χ²ᵣ(s)]                      (11.65)
```

Here p is the preceding frame in the direction of the fit, and s is the most recent chain start (the first frame, a frame started from Single, or the frame of a break), using the χ²ᵣ of the fit kept there.

Bounds, undetermined values and poor fits (χ²ᵣ > 10) are flagged separately. At a break, Predict proposes a restart with the particles of the starting model. The chained fit and the restarted fit are compared on the same objective. A converged fit takes precedence, then a completed fit, then the lower χ²ᵣ. Ties retain the original fit. The optional backward pass repeats this comparison using the next frame as the starting point.

**Choosing a Predict solution.** Let pₜ(j) be Predict's probability for solution j from frame t alone. Rank 1 has the largest pₜ. For two solutions, match populations of the same family and paracrystal status in ascending order of radius within each group. For each matched population use the shared positive coordinates x = (ln R, ln D, ln(σ_R/R)), omitting D for a population without a structure factor. The distance is

```text
d²(i,j) = Σ_matched populations Σ_shared coordinates (xₜ(j) − xₜ₋₁(i))².                     (11.66)
```

A chained restart admits solutions with pₜ ≥ 0.1 p_max. *Predict each frame* with *Prefer the solution that continues the previous frame* admits those with pₜ ≥ 0.2 p_max. The closest eligible solution with matching composition is kept. Ties go to the more probable solution, as does the choice when no composition matches. With no reference frame, Predict takes rank 1. The cutoff and the pass direction can move a step in the fitted series. The closest rule leaves the single-frame probabilities unchanged. The coordinates for each candidate come from its Predict fit. The greedy rule compares them with the reference frame’s retained least-squares fit, while the HMM compares the Predict candidates on adjacent frames.

**Smooth across frames (hidden Markov model).** The states are all solutions returned by Predict for each frame. The probability of a path is proportional to the product of its single-frame evidences and its transition weights. For adjacent states,

```text
w(i,j) = exp[−d²(i,j)/(2s²)] × ε(s)^[composition changes]
ε(s) = 0.01^[(0.1/s)²].                                                                    (11.67)
```

A composition change means a change in the number of populations of any family or paracrystal status. The penalty is 0.01 at the default log step s = 0.1 (about 10% per selected frame). Larger s permits larger simultaneous changes. At s → ∞ every transition has unit weight, so the path reduces to independent choices. The pair weights are symmetric. Forward–backward sums the globally normalized path probabilities to give the marginal probability of every state, and Viterbi chooses the single most probable path. A state on that path can differ from the largest marginal at its frame. A frame without a prediction separates segments. Choosing a fresh start at each stage also splits the path at the stage boundary.

**Reading the results.** The table and exports distinguish the kept fit from each attempted Predict restart and give the selection rule, single-frame rank, chosen p, maximum p and, for the HMM, the chosen state's marginal. The record identifies the candidate populations and stores all the marginals in single-frame rank order. The trend shows the median and central 68% posterior interval of the selected mode. Its small open symbol, when enabled, marks the mode's least-squares value. These intervals describe the uncertainty within that mode; the choice of the mode is not in them.

**Time per frame on synthetic detectors.** On eight int32 TIFF frames of 1000 × 1000 and of 2000 × 2000 pixels (Intel Core i9-13900HX, one worker and one numerical-library thread, 369 fitted points per cut), reduction, cuts and chained fit together took 0.24–0.37 s per frame, and one Predict call about 2.5 s. [Benchmark settings and per-frame times](../tools/benchmarks/insitu_online.json)

### 11.14 The results database

Analyze records the curve of every row of a map (as reduced: both halves of a cut as measured, on the x of the frame, with its frame number, file, frame index, sum and time) in `gimap_series.sqlite` (SQLite, WAL), Fitting the fit of every frame (state, χ²ᵣ, values and errors in nm and nm⁻¹, flags, start), and a watch the files it skipped and why. Arrays are kept as little-endian float64; a frame written again replaces its row. Compare stacks one curve of one series on the x of its first frame by linear interpolation inside each curve's own range, preserving gaps as in section 11.10. Implementation: `src/gimap/shared/series_store.py`

### 11.15 A logged quantity as the frame axis, and the map along the run

**Matching.** A log of the run (a CSV table) gives a quantity q_k at clock values t_k. Its clock is matched to each row of the map: ISO times to the row's absolute time (the absolute time of the map's first row, from its header time stamp or file time, plus the row's seconds since it, section 11.1); seconds (`time_s`, `elapsed_s` …) to the row's seconds since the map's first row; `frame` to the row's frame number. A clock offset Δ (the log's clock minus the detector's) is taken off the log's times first: t_k → t_k − Δ. A row at time t with t_k ≤ t ≤ t_k+1 gets

```text
q(t) = q_k + (t − t_k) (q_k+1 − q_k) / (t_k+1 − t_k)
```

A row before the first sample or after the last gets no value (no extrapolation), nor does a row inside a step t_k+1 − t_k longer than max(3 Δt̃, 60 s), Δt̃ the median step of the log (for a `frame` clock: longer than 3 Δt̃): a logger that stopped is not bridged. Samples whose cell holds no number are left out of that column. The rows without a value are counted by reason (before the log, after it, in a gap, without a time). A scan file
of the beamline (a DESY FIO file, or one scan `#S` of a SPEC file) has as its clock the first column of seconds since
1970 (`timestamp`, `time`, `epoch` with values above 10⁸ s, or SPEC's `Epoch` plus the `#E` epoch), else such a
column that never falls and starts at or above 0, as seconds from the start of the scan (matched like `time_s`, the
clock offset taking up a scan started before the first frame), else a column of
point numbers (`frame`, `point`, `pt` …; counted from 1, or from 0 and then shifted by 1) matched like `frame`. A scan
with neither is matched by order — its point n to frame n of the listed frames — only when it has as many points as
frames were listed; otherwise no row gets a value, and the record says how it was matched. The unit is the text in brackets at the end of the column's name, or a unit after its last underscore (`temperature_C` → °C). Implementation: `src/gimap/shared/quantity_log.py`, `src/gimap/features/analyze/application/series_quantity.py`.

**A column as the monitor.** A column matched this way can divide every frame instead (eq. 4.15a): it is matched
once to the rows of the map built without it, every frame (in the map, on screen, in a Batch Export) is divided by
its value over the median, and the map is built again. Columns with no value above zero are not offered; those named
like a monitor (`i0`, `ion…`, `mon…`, `flux`, `…curr…`, `ring`, `diode`) are listed first. Frames listed after the
column was chosen have no value until it is chosen again. The record of every frame gives the value, the median and
the column; the settings record how the column was matched. Implementation:
`src/gimap/features/analyze/application/series_monitor.py`.

**A header monitor that changes.** When the frames are divided by no monitor, the map is checked for a monitor of
the file headers (the names of §4.12) held with a value above zero by at least half of its rows: when its spread
(max − min) / median over them exceeds 10 %, the note under the map says so, with the name and the range, since a
change of the beam (a decaying ring current, a refill, a dip) then reads as a change of the sample. Its link divides
every frame by that header value (Normalisation ▸ Monitor) and builds the map again. Of several such monitors the one
that changes most is named. A sum of frames gives no header value to this check. A monitor that counts over each
exposure (the exposures differing by more than 1 %, the values correlated with them above 0.7 and their scatter
reduced to below 0.75 of itself once divided by the exposure, as for a log column above) is judged by its rate M/t,
since its counts change with the exposure alone; its note says so, and its link divides by it in place of the
exposure time (both would divide by the exposure twice), after which the note on different exposure times is not
given either. Implementation: `header_monitor_spread` and `follows_exposure` in
`src/gimap/features/analyze/application/series_monitor.py`.

**The column chosen first.** Every column of numbers is offered under the frame axis. The one chosen when the log
is read is the first, in the file's order, not named like a monitor (as above) or a clock (`time`, `elapsed`, `epoch`,
`sec`) whose span max − min is at least 5 % of the median of its magnitudes (or nonzero, when that median is 0): a
temperature ramp or a potential sweep passes, a ring current drifting by a few per mille does not. With none, a clock
column that never falls and changes is chosen; with neither, the axis stays the frame number (or time) and the note
asks for a choice. Implementation: `axis_column` in `src/gimap/features/analyze/application/series_monitor.py`.

**Axis of the map.** A quantity whose matched values never fall (or never rise) and change at all is the axis of the map and of the trace; the map's rows keep their order and height, and their ticks name the rows' values (a row without a value has no name). A quantity that goes back and forth (heating, then cooling) cannot be the axis of a map whose rows are frames in time order: the map keeps the time (or frame) axis, and the trace is drawn against the quantity with arrows along it in the order of the frames; a click on the trace picks the frame nearest on the screen in both the quantity and the trace's value, so the heating and the cooling branch are told apart.

**The map along the run (figure).** *Map and Trace as Figure…* draws the map with the run along x and the trace below it on the same x. Each row is a strip from halfway to the row before to halfway to the row after. A step more than 2 Δx̃ (Δx̃ the median step of the run) is a pause: the rows on either side keep strips half a median step wide, and the pause stays blank. Along the map's own axis (q, q_y or χ, upwards) the cells are those of the map's even grid, as on screen; an event is a dashed line through both panels at its own time (time axis) or between the first row after it and the row before (other axes). Implementation: `src/gimap/features/analyze/infrastructure/adapters/series_figure.py`.

### 11.16 Frames at several incidence angles: depth

**When.** A map whose rows hold at least three different nominal incidence angles αi (typed, from the header or a side file, or from the profile; section 11.1) can be read for depth. The frame axis then offers αi and, once the film's index n = 1 − δ + iβ is given, the penetration depth Λ of the incident wave. Frames measured in any order of αi keep the map in the order measured; the trace is drawn against αi or Λ as points.

**Penetration depth.** The intensity of the incident wave falls inside the film as exp(−z/Λ), with

```text
Λ(αi) = 1 / (2 k Im √(sin²αi − 2δ + 2iβ)),   k = 2π/λ                                      (11.68)
αc = √(2δ)                                                                                 (11.69)
```

Below αc the wave is evanescent and Λ is a few nanometres; well above it Λ approaches sin αi / (2kβ), the absorption length along the path. δ and β come from a CIF of the film at the wavelength of the frame on screen (as for the film correction, chapter 5), follow from its formula and density (eq. 9.42, section 9.17), are typed, or follow from a typed αc with β = δ/100 assumed; a CIF with an element whose f₂ GIMaP does not hold gives β = δ/100
as well, and the dialog says so. With the assumed β, Λ below αc is right (it hardly depends on β there); above αc it scales as 1/β, and a film of heavy elements absorbs more than β = δ/100 says (β/δ = 0.06 for MAPbI₃ at 12 keV), so Λ there is several times too large. Λ describes the incident side only.

**Ratio of two peak areas.** The area of a peak (eq. 11.13) at incidence αi is proportional to the beam, the footprint, |t(αi)|² and the scatterers weighted by the depth profile of the incident wave. For two peaks of the same frame, in window A and window B, the first three cancel in

```text
R(αi) = A_A(αi) / A_B(αi)                                                                  (11.70)
```

R changes with αi only when the two reflections come from different depths, provided their exit sides differ little: both peaks at similar exit angles αf, or both at αf well above αc. A ratio that falls as αi (and Λ) grows means that the peak in window A comes more from near the surface than the peak in window B; one that rises, the reverse. No layer thickness is fitted: the ratio says which peak lies nearer the surface, not how thick a surface layer is. Unless window A was set, the two windows start on the two most prominent peaks of the mean curve of all frames, each 3 FWHM of its peak wide (at least 11 points, and not overlapping), so that the background line of eq. 11.8 runs beside the peak rather than across its flanks; a window none of whose frames holds a peak (*Rows whose window holds no peak*, above) gives no verdict. For Λ ≫ t, R ≈ c t / Λ, so a thickness t and the ratio c of the two phases' scattering powers trade off; t is fixed only by angles below αc, where the field in a surface layer of another density follows that layer's own δ, β and the standing waves between the interfaces (Parratt), not the single film's Λ.

**Errors.** An area is a linear combination of the row's values y_j in the window, A = Σ a_j y_j: the trapezoid weights of eq. 11.13 minus the share of the background line, which takes the means of the n_e edge points at each end (eq. 11.8). With the noise of the row from its second differences along x and the row's median ỹ (for a row with a background subtracted — more than 5 % of its values negative, or ỹ ≤ 0 — ỹ is raised to a tenth of the row's largest value),

```text
σ_0 = 1.4826 · median_j |Δ²y_j − median_j Δ²y_j| / √6
σ_j = σ_0 · √max(1, y_j / ỹ)                                                              (11.71)
σ_A = √(Σ a_j² σ_j²),    σ_R = R √((σ_A,A / A_A)² + (σ_A,B / A_B)²)
```

The median of the second differences is set by the background, where most points lie. Counting noise grows with the intensity, so a point above the row's median gets a larger σ in proportion to √y; a point below keeps σ_0. On Poisson frames σ_A is then within about 10 % of the spread of repeated frames, and never much smaller; for noise that does not grow with the intensity it is larger than the spread (at most about twice).

**When the sentence names a depth.** With the shallowest angle s and the deepest d (smallest and largest αi with a ratio),

```text
|R_d − R_s| > 3 √(σ_R,d² + σ_R,s²),   |R_d − R_s| ≥ 0.15 · max(|R_s|, |R_d|),
|ρ| ≥ ρ_min(n) with sign ρ = sign(R_d − R_s),   ρ_min = 1 (n = 3), 0.8 (n = 4), 0.7 (n ≥ 5)        (11.72)
```

ρ is Spearman's rank correlation of R with αi over the n rows with a ratio (at least three angles): the ratio has to rise or fall throughout, not only between the two ends; with five or more rows a plateau of noisy ratios, once Λ exceeds the film, still passes. A row has a ratio only where peak B exceeds twice its error, A_B > 2σ_A,B; the sentence names the angles without one. Otherwise the sentence says that the ratio does not change with αi beyond its errors, and where the angles lie against αc: across it (no depth difference is seen), all above it (the wave already reaches deep into the film, so a thin surface layer cannot be told apart), or all below it (only the top few nanometres were probed). The trace table gives αi, Λ, both areas with their σ, R and σ_R for every frame; its record holds the windows, the film, the rule and its numbers.

Implementation: `src/gimap/features/analyze/domain/depth_scan.py`, `src/gimap/features/analyze/application/series_depth.py`

### 11.17 A Yoneda band that moves during the run

**What moves it.** The Yoneda band lies at the exit angle αf = αc of the film above the sample horizon, which lies αi
above the direct beam. Its detector row therefore follows

```text
Δrow ≈ −(Δαi + Δαc) · L / p                                                               (11.73)
```

with L the sample–detector distance and p the pixel height (small angles; + is down the detector). Two causes give
the same move: the film's critical angle changes (a film that forms on a substrate, grows denser or swells, or whose
band takes over from the substrate's), or αi changes (a stage that tilts as it heats, a sample that bends as it
dries). In the second case the exit angles of those frames, computed with the nominal αi, are off by Δαi, and so is
q_z corrected for refraction, which takes αi and αf apart; q_z of a pixel in vacuum, about k (αi + αf), changes only
in second order. The band's brightest row moves without either as well: in the first term of the DWBA the band is
the transmission function times the particles' form factor, which falls with q_z, and particles that grow make it fall
faster and pull the brightest row below αc (spheres whose radius grows from 4.2 to 7 nm at 11 keV, αi = 0.4°,
αc = 0.165°: from 0.165° to 0.118° at q_y = 0). The specular spot, or the shadow edge where a beam stop covers it,
tells a change of αi from the other two, since they lie 2αi and αi above the direct beam whatever the film: **Measure
from frame** (User Manual 4.1) on a first and a late frame; the same αi on both means the sample changed. An αi read
from the band itself (by a material's critical angle) moves with the band and comes out low on a late frame of a
growth; it cannot tell the causes apart. The notice says
which way the band moved on the detector (down, towards the horizon, or up) and all three causes.

**What is compared.** Each row of a GISAXS map keeps the row and exit angle of its frame's Yoneda band, found as in
the automatic cut (section 8.1), and the edges of a horizontal cut held for every frame (section 11.1). With n ≥ 6
rows that have a band, all at one nominal αi, medians over k consecutive rows are compared with that of the first k:

```text
k = min(15, max(3, ⌊n/5⌋)),   m_j = median(row_j … row_{j+k−1}),
Δrow = m_{j*} − m_0,   j* = argmax_j |m_j − m_0|                                         (11.74)
```

and Δαf likewise from the exit angles of the same rows. A median of three or more is not moved by one frame whose
band was found elsewhere; the first k rows are the start of the run, also in a long one; a band that moved and came
back is found too. A map of several incidence angles is not compared, since there the band moves with αi by design.

**When it is said.** The band *moved* when |Δrow| ≥ 2 detector rows and |Δαf| ≥ 0.01° (the degrees keep the
jitter of a small-pixel detector far from the sample from being said). A held horizontal cut *misses* the band when
the running median of the band's row (over the k rows around each row, m_j of (11.74)) lies beyond the cut's edges
by more than 2 · 1.25 σ_Y / √k, twice its own error, in at least two rows and at least 10 % of the rows, or the band's
row of a frame lies farther from the cut's centre than 1.5 widths of the cut, 5 detector rows and 5 σ_Y, where
σ_Y = 1.4826 · median |Δ²row| / √6 is the scatter of the band's row from frame to frame, from second differences, in
which a steady drift cancels (in frames of few counts several rows; five, since three would be crossed by chance in
hundreds of frames); those frames are named. The second test speaks for one
frame alone and needs only three rows with a band (a frame taken at another αi, or whose film differs). A miss is said first, as a warning with both ways on: find the cut again in every frame to follow the band,
or keep it to compare one exit angle in every frame. A move alone is said as information, since in a growing film it
is the physics. The `#` lines of the map's exports record Δrow, Δαf, the frames of m_{j*} and of m_0, and the frames
outside the cut.

**αi measured in each frame.** When αi was entered or comes from the instrument profile, not from each frame's header
or name, every frame of a grazing-incidence map (Build Map, and the live map of a Batch Export) is measured as
**Measure from frame** does (section 2.3), from the specular spot and the shadow edge only: the Yoneda band would need
the film's critical angle, which may change during the run. The estimate α̂ ± σ is kept with the frame's row and never
applied. A frame differs when

```text
|α̂ − αi| > max(5σ, 0.03°)   and, with three or more frames measured,   |α̂ − median(α̂)| > max(5σ, 0.03°)
```

Five errors, since three would be crossed by chance in a series of hundreds of frames; 0.03°, since a well-lit spot has
an error of a few thousandths of a degree, less than a goniometer's jitter. When the median of three or more estimates
itself differs from αi by more than max(5 median σ, 0.03°), the angle entered is off for the whole series and that is
said once, with the median. A stage that slips and stays moves a run of frames together, by less than 0.03° perhaps,
which no frame alone shows; a run of three or more consecutive frames (frame numbers at most two apart) that each lie
more than 2.5σ from αi on the same side differs together when the weighted mean of the run, ᾱ ± σ̄, satisfies

```text
|ᾱ − αi| > max(5σ̄, 0.02°)   and   |ᾱ − median(α̂ of the other frames)| > max(5σ̄, 0.02°)
```

A goniometer's jitter moves one frame up and the next down and makes no run; a run of every frame is no run (the
median above judges the whole series); frames that agree are named with the one
value ᾱ ± σ̄. On invented series
(σ = 0.006° a frame, 200 noise draws each), 4 frames of 12 that slipped by 0.0295° were named in 191 draws; 300 frames
whose αi wandered slowly by ± 0.01° (a period of 100 frames) gave a run in 15 draws, and 500 frames without a change in
none. The frames are named with what to do: leave them out of the map and analyse them on
their own at their αi, or enter the median and build the map again. The exports record each frame's estimate and the
frames named. Not measured: frames whose angle comes from their header or name, a frame whose αi was itself measured
and applied, and GIWAXS frames under a correction that changes the pixels the measurement needs (Lorentz, mirror fill,
film absorption).

**Fitting a band that moves.** Each fit input names the exit angle of its horizontal cut (`alpha_f_deg`, section
14.3), and Fitting ▸ In-situ series fits every frame at the αf of its own cut, in place of the single αf of the model
(that of the frame Single analysis was set up on), when the model has a grazing geometry (αi and αf set) with αf
fixed; a free αf is fitted, and two exit angles within 10⁻⁴° are the same. A cut held for the series gives every frame
one αf and the fit is unchanged. Only the exit angle follows the frame: the substrate of the model, whose
reflection makes the four paths, stays as it is. Near the critical angle the cut's αf sets the DWBA weights of the four scattering
paths through the Fresnel coefficients and their q_z = k(sin αf ± sin αi): for spheres of R = 5.8 nm on Si at λ =
0.1 nm, αi = 0.4°, a cut at αf = 0.22° fitted at αf = 0.18° gives R ≈ 3.6 nm with χ²ᵣ ≈ 1, and at its own αf R within
the noise. The series table has an `alpha_f_deg` column when the frames were fitted at more than one exit angle or at
another than the model's, and the record gives each frame's αf.

Implementation: `src/gimap/features/analyze/application/series_drift.py`,
`src/gimap/features/analyze/application/series_frame_incidence.py`;
`src/gimap/features/fitting/application/series_incidence.py` (`at_frame_exit`)

### 11.18 Quantities of the file names as the frame axis

Runs whose files are named by their condition (`film_T120C_0003.tif`, `cell_-0.2V_001.cbf`) carry a quantity of
every row without a log. A number of a name counts only with its unit written right after it:

| Quantity | Units as written | Tags that may stand before the number |
| --- | --- | --- |
| Temperature (°C) | `C`, `degC`, `deg_C`, `°C` | `T`, `temp` |
| Temperature (K) | `K` | `T`, `temp` |
| Time (s), (min), (h) | `s`, `sec`; `min`; `h`, `hr`, `hrs` | `t`, `time` |
| Potential (V), (mV) | `V`; `mV` | `E`, `U` |
| Pressure (mbar), (bar) | `mbar`; `bar` | `p`, `pressure` |
| Position (mm), (µm) | `mm`; `um`, `µm` | `x`, `y`, `z` (the column is then *x (mm)* …), `pos` |
| Thickness (nm) | `nm` | `d`, `thick` |
| Relative humidity (%) | `RH`, `%RH`, `pctRH` after the number, or `RH` before it (`RH60`, `RH60pct`) | — |
| Energy (keV), (eV) | `keV`; `eV` | `E` |

Units are case-sensitive — a lower-case `c` is no Celsius, and `mM`, `uM`, `nM` are concentrations, not lengths —
except `degC`, `sec`, `min`, `hr`, `mbar`, `bar` and `pct`. The number (or its tag) stands apart from other letters,
digits and a decimal point before it, and nothing alphanumeric follows the unit: `P3HT`, `PC71BM`, `PEG2K`, `Si100`,
`120Cel` and `2Kfold` give nothing. `p` between two digits is a decimal point (`0p5V`). A `-` before the number is a
sign only for a quantity that can be negative (°C, V, mV, a position), and only where the name does not join its
words with hyphens: `_-0.2V`, `E-0.2V` after `_`, `T_-30C` and `E=-0.2V` are negative; `sample-T-30C` is 30 °C,
`film-25C` 25 °C and `-5nm` 5 nm. After a digit a `-` ends a range, which gives nothing (`25-80C`). A name in which
one quantity has two values (`25C_to_80C`) gives none of it. Extensions are taken off first. Angles are not among
these: an incidence angle in a name is read as in section 4.1. An energy in the names labels the axis only: q of
every frame comes from the wavelength of its own geometry.

A quantity is offered as the frame axis when the names of at least half of the map's rows give it and it takes at
least two values, so a sample name or an exposure written in every name is no axis. A row that sums frames takes the
name of its first frame. Rows whose name gives none have no value (no point, no tick), as rows outside a log. On the
axis the quantity is treated as a logged one (section 11.15): a ramp is the axis of the map; a quantity that goes back
and forth is the axis of the trace only. The exports record the column, the rows that have a value, one name with
its word and value, and the rule.

Implementation: `src/gimap/features/analyze/application/series_names.py`

### 11.19 The orientation of one ring in every frame

Batch Export ▸ Fitting ▸ **Orientation of the I(χ) ring** fits, in every GIWAXS frame, the ring of the I(χ) window of
the frame on screen, as Results ▸ Orientation does for one frame (sections 7.7, 7.11, 7.13), with the model and
direction of the Pole Figure. The q window is the same in every frame: a ring that moves is not followed. The
background b under the ring, the pixels above the exit-angle minimum and the measured χ bins are found in each
frame. A frame gives the measured f (7.25–7.26) with its statistical error and systematic range, f_iso over the same χ
bins, rDoC_meas and rDoC (7.49–7.50) and, when the pole fit passes its criteria (section 7.11), the pole model's f,
oriented fraction, FWHM and direction.

**A ring above the background.** The moment of a window that holds no ring is not an orientation. f is determined
only when

```text
rDoC_meas > 3 σ(rDoC_meas)   and   max_S E_S / σ(E_S) > 3,   E_S = Ī_S(window) − ½ [Ī_S(below) + Ī_S(above)]      (11.75)
```

Ī_S are mean pixel intensities, with the orientation corrections and above the exit-angle minimum, of the window
[q_lo, q_hi] and of the bands [q_lo − w/2, q_lo) below and (q_hi, q_hi + w/2] above it (w = q_hi − q_lo), over all |χ|
and in each sector of 15° of |χ|; σ(E_S) follows from the detector error model (section 6.4). The bands beside the
window take a background's slope in q out, so counts flat on the detector that the polarisation correction makes
uneven around the ring, or a steep tail, make no ring; the sectors let a ring that is narrow in χ count. A frame that
fails either test keeps rDoC_meas and its error, since a crystallinity near zero is a result, and f_iso; f, its
range and the pole fit are not determined, and the note says which test failed. An f outside [−½, 1] by more than
twice its error (section 7.7) is not determined either.

**Notes.** When the ring's centre in q (section 7.7) lies more than w/4 from the middle of the window, or outside it,
part of the ring lies outside the window and rDoC is too low: the note says so (a ring that moved during the run;
move or widen the window). Saturated pixels in the window clip the brightest part of the ring: rDoC is too low and f
lies closer to that of an isotropic ring.

**Comparing rDoC between frames.** rDoC carries the frames' intensity units (section 7.13). A line under the table's
header says when it is not directly comparable between the frames: their exposure times differ by more than 1 % of
the median and the frames are not divided by them (Normalisation), or their incidence angles differ by more than 1 %
(another depth and Fresnel enhancement). f does not depend on either.

Implementation: `src/gimap/features/analyze/application/batch_orientation.py`,
`src/gimap/features/analyze/domain/ring_background.py`

### 11.20 Spacing and its change along a series

The spacing of a peak is d = 2π/q (Å for q in Å⁻¹). In situ work follows it as d or as its relative change Δd/d₀. The
Series traces **Peak spacing d (Å)** and **Spacing change Δd/d₀ (%)** take q from the centroid of section 11.2, on a
map along q only, and carry no error. The Parameter trend of a batch peak fit (section 11.3) gives each `<name> d (A)`
with its error and its change:

```text
σ_d = d · σ_q0 / q_0                                                                             (11.76)
Δd/d₀ = 100 (d / d₀ − 1)  %                                                                      (11.77)
σ(Δd/d₀) = 100 √( (σ_d / d₀)² + (d · σ_d₀ / d₀²)² )  %                                           (11.78)
```

`σ_q0` is err(q_0) of (11.21). d₀ is d of the first fitted frame in which the peak stands out
(area at least 3 times its error) and d has an error; a condition that no frame meets is dropped. For the trace, d₀
is d of the first frame with a peak in the window. That frame has Δd/d₀ = 0 by definition and no bar; its error enters every other
frame through the second term of (11.78), so a change smaller than its bar is not resolved. Because every other frame
shares σ_d₀, their bars are correlated: to compare two later frames use d and σ_d; Fit trend (section 11.21) fits a
slope with each frame's own error and leaves out the fitted frames in which the peak does not stand out, which are
drawn hollow and without their bar. The batch peak table has
`<name> d err` beside `<name> d (A)`; the table of the trend writes `dd/d0 (%)` and `dd/d0 err (%)`, with d₀, its error
and its frame in a `#` line. On a GISAXS frame the same value is the length 2π/q in nm, as every length of a GISAXS
frame: the trace **Peak length 2π/q (nm)**, and in Fit Peaks in a Window and its batch tables the column
`2pi/q (nm)` with `2pi/q err` (11.76–11.78 hold in either unit; Δd/d₀ does not depend on it).

**What else moves a peak at grazing incidence.** The beam meets the sample where the sample's surface crosses it. A
sample that rises or sinks by Δz moves that point along the beam by Δz / tan αi, and the sample–detector distance L by
as much. A frame reduced with the calibrated L then has every q off by about that share of L, at small scattering
angles:

```text
|Δd / d| ≈ |Δz| / (L tan αi)                                                                     (11.79)
```

(11.79) is an upper bound. On a flat detector normal to the beam the shift at a scattering angle 2θ carries the factor
cos²θ cos 2θ (0.91 at 2θ = 20°, 0.81 at 30°). When the footprint of the beam is longer than the sample, the whole
sample is lit and its own position, not the footprint's, sets L: the shift is then smaller.

10 µm at αi = 0.2° and L = 300 mm give about 1 %, as much as many films expand over 100 K. A trace of d on a map of
grazing-incidence frames, and the Parameter trend of d or q of such a batch, give (11.79) for Δz = 10 µm at the median
αi of the frames and the distance of the geometry; a batch that aligned the distance of every frame to a peak that does
not change (In-situ corrections, section 6.10) says that instead.

Implementation: `src/gimap/features/analyze/domain/spacing_change.py`,
`src/gimap/features/analyze/application/fit_trend.py`

### 11.21 A model through a parameter trend

**Fit trend** (folded, under the Parameter trend of a batch fit, section 11.3) fits one model to the points of the
trend shown between **Fit from** and **Fit to**, by least squares from several starts:

```text
straight line:         y = a + b x                                                              (11.80)
exponential approach:  y = y∞ + (y₀ − y∞) exp(−(x − x₁) / τ)                                     (11.81)
Avrami (JMAK):         y = y_a + (y_b − y_a) X,   X = 1 − exp(−ln 2 · ((x − t₀) / t½)ⁿ)            (11.82)
power law:             y = A (x − x₀)^β                                                         (11.83)
```

x₁ is the first x fitted; X = 0 for x ≤ t₀. t₀ (default: Fit from) and x₀ (default 0) are entered, not fitted; a power
law leaves out the points with x ≤ x₀ and says how many. Avrami gives t½, the time from t₀ to half transformation
(with t₀ + t½, the time at which it is half transformed), rather than
the rate constant k of X = 1 − exp(−k (t − t₀)ⁿ): k = ln 2 / t½ⁿ has a unit that changes with n and is strongly
correlated with it. k and its error, from the covariance of t½ and n, are in the tooltip of the result and in the saved
table.

The fit is weighted by 1/σ² when every point has an error (its bar), and its covariance is scaled by max(1, χ²ᵥ),
χ²ᵥ = Σ((y − model)/σ)² / (N − p). Without errors it is unweighted and the covariance is scaled by the residual
variance, so the errors come from the scatter about the model. Every error given is 1σ.

**Δd/d₀ and the thermal expansion.** A change Δd/d₀ is fitted with each frame's own error 100 σ_d / d₀, the reference
frame's too, not the correlated bars of (11.78). A straight line through Δd/d₀ against a temperature in K or °C gives

```text
α = b / 100,   σ_α = √( (σ_b / 100)² + (α σ_d₀ / d₀)² )                                            (11.84)
```

in 10⁻⁶ K⁻¹, called the apparent linear thermal expansion along this spacing. In a film on a substrate the in-plane
expansion is held by the substrate and the out-of-plane one is larger than in the bulk (Poisson); a heating stage that
moves the sample shifts every q by (11.79) unless a reference peak aligns the distance (section 6.10).

**What is refused, and why.** A fit with fewer than max(6, p + 3) points or fewer than p + 1 distinct x, that does not
converge or leaves an error undetermined, or with a parameter at a physical limit (n in [0.25, 6], β in [−10, 10])
gives no numbers; neither does a curved model that explains less than half of the weighted scatter (R² < 0.5). Each
model has its own limits:

- exponential approach: τ more than twice the range fitted, or σ_τ above τ / 2 (the points cannot tell the approach
  from a straight line); τ below 0.3 of the smallest step between points (faster than the frames);
- Avrami: X below 0.85 at the last point (no plateau, so y_b and n trade off); more than 25 % transformed at the first
  point after t₀, or fewer than two points with 0.1 < X < 0.9 (the transformation between frames); a step
  |y_b − y_a| below 5 times its error. Avrami (JMAK) describes an isothermal transformation against time: it is offered
  against time or a logged column in a unit of time, against frame numbers with the caveat that they stand for equally
  spaced times, and not against another logged quantity such as a temperature;
- power law: a value ≤ 0 in the range; (x_max − x₀)/(x_min − x₀) < 2 (β not resolved).

**The start of the transformation.** n depends strongly on t₀: growth that starts 60 s after a t₀ entered at 0 gives
n ≈ 4 for a true n of 2.3, with an acceptable χ²ᵥ. Avrami is therefore refitted with t₀ free, between half the span
before the first point and t₀ + t½. When the t₀ found lies more than 2σ, and more than one step between points, from
the one entered, it is given beside the result (or beside the reason none is given) with the n and t½ it yields; the
user decides whether the transformation began then (an incubation time). When the two agree, the refit is given as a
second line: the errors with t₀ fixed take t₀ as exact, those of the refit include its uncertainty. The refit is
given only when it converges inside its limits, fits no worse and passes the checks above (R², plateau, points in
the transformation, step); its
covariance is scaled by its own χ²ᵥ. Without it, points that stay within 5 % of the step from y_a for longer than
0.58 t½ after t₀ are noted as a delay: a JMAK curve without one passes 5 % by 0.52 t½ for n ≤ 4.

**Notes beside the numbers.** χ²ᵥ > 5: the model may not follow the trend, or the frames scatter more than their
errors; χ²ᵥ < 0.2: the points scatter much less than their errors (errors too large, or shared by neighbouring frames),
and the errors given rest on the points' errors; n outside 0.5–4.5; an unweighted fit. A peak area used as the
transformed fraction assumes that the orientation and the dose do not change; with a changing texture a ring's
crystallinity or rDoC is the better measure. A power law assumes y → 0 at x₀; growth from a finite size
(L³ − L₀³ = k t of Ostwald ripening) gives a lower apparent β.

The fitted curve is drawn over the points between Fit from and Fit to. The saved trend table gets a `fit` column (the
model at each frame in the range) and `#` lines with the model, range, origin, weighting, parameters with their errors
and χ²ᵥ (α; k and the refit with t₀ free for Avrami), or the reason none were given, and the notes said.

Implementation: `src/gimap/features/analyze/domain/trend_fit.py`,
`src/gimap/features/analyze/application/fit_trend.py`

## 12. Sputter

The Sputter workspace follows an in-situ sputter deposition series. Its **Analyze** runs a separate analysis package (`iampred`, bundled with GIMaP as `utils/sputter_client`) as a subprocess and shows what the package writes. The networks, the physical forward model and the refinement are the package's; this chapter states what GIMaP does with the package's input and output (12.1), with the deposition rate (12.2), how it draws a solution in real space (12.3), and the package's forward model as a library of its components (12.4).

### 12.1 Analyze: what the main screen shows

**Inputs handed to the package.** The folder of CBF frames; the metal and the substrate; the deposition rate in nm/s, either as the rate at the sample or as the reading of the quartz balance (section 12.2); α_i; the sample–detector distance; the energy or the wavelength; the direct-beam position, entered in GIMaP's pixel coordinates and handed over minus 0.5 px as 0-based pixel centres (section 1.3), or, when it is empty, the request to estimate it from the frames; the sample roll (0° when empty); optionally a detector mask (without one the package uses the pixel mask it was built with), the time of the scan at which the deposition started, its duration, and the thickness of a polymer film. GIMaP changes none of these values. The package keeps an imported scan under a label; GIMaP derives the label from all these inputs, so a changed input is imported anew and never read from an earlier import.

**Network and photon energy.** The package picks its networks by metal and substrate. Each system has a network trained at one wavelength (12 keV; Cu 0.105 nm) and α_i 0.40°, and an any-energy network trained on images simulated at 8–15 keV and α_i 0.25°, 0.40° and 0.55°, with parts of the detector area cut away at random (as by another distance, detector size or beamstop); the any-energy network of the polymers was then fine-tuned on measured scans by rendering its candidates with the differentiable forward model and comparing them with the counts. The one-wavelength Cu network (`cu_p5`) was fine-tuned the same way on one measured Cu scan for a fixed six passes, and the last pass is kept; a second measured Cu scan was scored after each pass for the record only and did not choose the pass. Its training runs in a deterministic mode on the GPU (fixed order of the sums), so it retrains bit for bit from its recorded seed on the same GPU type. The any-energy networks use the package's optical constants at E₀ = 12 keV (Cu: 0.105 nm), changed with the energy by the ratio of the tabulated values, δ(E) = δ(E₀) · δ_tab(E)/δ_tab(E₀) and the same for β, so at E₀ they are unchanged; they read the image on a grid of k_z = k₀ sin α_f with k₀ = 2π/λ and get k₀ and k₀ sin α_i as inputs. Within 5 % of a one-wavelength network's wavelength (Au: 12 keV only) the package runs that network with its own optical constants, the other networks of the same kind and the any-energy network where it renders with the same optical constants (at that wavelength), and keeps the one with the lowest median fit deviation. Elsewhere within 8–15 keV it runs the any-energy network alone at the scan's energy: on simulated scans at 10 and 14 keV its first candidates were closer to the true values than those of the one-wavelength network in each quantity compared (size, spacing, coverage). For Au and Ag on TiO₂ the any-energy network is the primary network everywhere in 8–15 keV, and the 12 keV network runs beside it at 12 keV. Outside 8–15 keV the package computes the optical constants at the scan's energy from its table (4–30 keV) and uses the network's candidates only as starting solutions. GIMaP hands over the energy unchanged and shows which network was used.

**A time between the windows.** For a requested scan time t, the package (`iampred.at_time`) takes each solved window’s joint parameters if available, then a single-window refinement, then its best candidate. Between two such windows t_a < t < t_b it uses x(t) = (1 − w) x(t_a) + w x(t_b), where w = (u − u_a)/(u_b − u_a). Here u = ln(t − t_onset) if both anchors follow onset and u = t otherwise. At or beyond either end of the solved range it uses the nearest endpoint. The recorded source describes the nearer endpoint on that axis only. For refinement, the lower-deviation start among the interpolated and nearer solutions is fitted to the frames at t by least squares (8 evaluations per parameter).

**Time and amount.** The requested time since onset is t − t_onset. The package computes nominal deposit as rate × max(0, mean frame time − t_onset), capping the duration at the stated deposition duration when supplied. Nearby requests may use identical measured frames. The extra-window record does not store the mean frame time or frame indices. The scan figures and original grading exclude these requests. In `on_demand.csv`, `nearest_source` records joint (`seq`), single-window (`refined`) or candidate (`best`) parameters, and `refine_start` gives the chosen start.

**Quantities.** For every time window the package gives several *entries*: up to three candidates of its network, ranked, and, when it refined, the refined solution and the joint fit of the whole scan (every window refined together over the scan, smooth in time; the package then marks it as lying on its smooth evolution). For Cu and Ag on a polymer film (every network family of these systems — `cu_p5`, `cu_v4`, `cu_u1`, `polyag_p3`, `polyag_u1` — whichever the comparison of the networks chose or the energy of the scan routed to) the joint fit of modes Refine and Full has more starting points: in every window whose best candidate has at least half of its metal in the continuous layer, two copies of that candidate — one with the whole-film density fluctuation switched on (correlation length 6 nm, amplitude 1), one as a dense film (base share 0.9, grains of 3 nm radius on it) with the same fluctuation — are each refined on their own (15 evaluations in mode Full, 20 with a partial Jacobian in mode Refine; Partial Jacobian of the start variants, below), and the time path the joint fit starts from may take them; the optimiser does not switch the fluctuation on or reach the dense film by itself. For these families the no-decrease rule of the joint fit holds only for the metal amount and the film thickness, not for the grain size, spacing and coverage: on a closed film the grains are relief on it, and keeping them from shrinking holds the metal out of the film, which is then too thin for its thickness fringes. On the package's polymer scans no scan's median fit deviation exceeds that of the plain joint fit by more than 5 %, the median over the scans does not exceed it, and on a Cu scan with a thick film the residual of the fringes falls to at most 0.8 of the plain joint fit's; the joint fit takes a few times longer than without the extra starts. An entry holds the grain radius R, the grain height H, the centre-to-centre distance D, the gap D − 2R, the width σ of the log-normal distribution of the radius, the coverage (0 to 1) and the metal amount (nm), each as the package defines it for the model family of the sample; a quantity a family does not have is absent and is not shown. Every entry of a grain family also holds the thickness t_b of the continuous metal layer under the grains (0 for separate islands; the grains stand on it, their caps H − t_b high, section 12.3); it is shown as a value only when the result lists it among its quantities (a newer package), otherwise it is used for the real-space picture alone. Lengths are in nm, the time t in s from the first frame; the nominal deposit of a window is the package's value. GIMaP displays these saved values with three significant digits (two for σ and coverage). For an on-demand grain solution that reports both heights, with H ≥ t_b > 0, the additional model relief is H − t_b in nm. The subtraction uses the stored heights before display rounding.

**Fit deviation.** The package's measure of how far the model image of an entry is from the measured image (its deviance per cell with a floor for the model error; lower is better). GIMaP shows the number and does not turn it into a grade, a probability or a threshold.

**Which entry is shown.** In this order: the entry the user chose for the window; the entry the package marks as lying on its smooth evolution over the whole scan; the entry it marks as having the lowest fit deviation; the entry with the lowest fit deviation; the first entry. The evolution plots show the entries so chosen, one per window, against t; a window without a solution leaves a gap in the lines.

**Reproducibility.** The refinement steps of the package are local least-squares runs that stop after a fixed number of steps (each start variant after 15 evaluations, 20 in mode Refine, the joint fit after 6 iterations); a difference in the last bit of one forward evaluation can make such a run end in another solution, and the joint fit then starts elsewhere. NumPy and OpenBLAS choose their machine code by processor (NumPy uses AVX-512 where the processor has it, OpenBLAS picks its kernels by processor), so without a fixed numerical mode the same command can give different solutions on two processors (on one scan, one window's fit deviation 13 % apart and one parameter 0.34 apart), while on one x86 computer a scan gives the same result bit for bit, also with another number of parallel processes. The package therefore puts every process it runs, before NumPy is loaded, into one numerical mode on 64-bit x86 processors: NumPy's AVX-512 paths are off (`NPY_DISABLE_CPU_FEATURES`) and, on processors with AVX2 and FMA3, OpenBLAS uses one kernel (`OPENBLAS_CORETYPE=Haswell`; for an MKL build of NumPy `MKL_CBWR=AVX2`). In this mode the same input gives the same bits on an AMD EPYC with AVX-512 and on one without (the first runs 3 % slower); on processors without AVX-512 nothing changes. Bit-identical results are to be expected between x86-64 computers with AVX2 that run the same operating system and the same library versions; another operating system (its maths library) or an ARM processor (Apple silicon) can still differ in the last bit, which the refinement can turn into another solution in single windows. Such last-bit differences often change single windows: multiplying one sum of the model by 1 + 10⁻⁸ v (v a pseudo-random number in [−1, 1) fixed by the sum's inputs, so not smooth in the parameters, like a sum done in another order) moves a noticeable share of the windows to another local solution of the joint fit, with another fit deviation, and their reported quantities change by about as much as the refinement changes the network's result. The refined value of a single window therefore carries a spread that the package does not report. On simulated windows, where the truth is known, the refined values are closer to it than the network's result in the median. `analysis.json` and the network's `summary.json` record the mode (`numerics`); a variable the user has set is kept, and `IAMPRED_NUMERICS=native` leaves the processes as they are.

**Fast sums.** In mode Refine for Cu and Ag on a polymer film (`cu_p5`, `cu_v4`, `cu_u1`, `polyag_p3`, `polyag_u1`) the refinement of the start variants and the joint fit evaluate the grain term (12.7) with fast sums (`iampred.fastsum`); the formulas are the same. (1) σ(r, q) is read from a spline of degree 7 in r with uniform knots 0.35/q_max apart, so a pair of size and depth needs 8 spline weights instead of one Bessel function per q. (2) Each exit angle's row of field products P_n is divided by its norm |P| and written on an orthonormal real basis V_m of depth functions, grown from fixed random combinations of what it misses until no row misses more than 10⁻⁹ of its norm. With P_n = |P| Σ_m C_m V_mn,

```text
Σ_j w_j S_j(q) |Σ_n P_n σ(r_jn, q)|² = |P|² Σ_mm′ Re(C_m C*_m′) G_mm′(q)
G_mm′(q) = Σ_j w_j S_j(q) T_jm(q) T_jm′(q),   T_jm(q) = Σ_n V_mn σ(r_jn, q)
```

with r_jn = R_j r(z_n)/R and S_j(q) the interference function of size j, so the sum over the sizes is done once per q and pair of basis functions, not once per exit angle. The coherent sum uses the same spline, and the layer recursion computes the wave vectors and amplitudes of all layers at once. Sums of at most 4 × 10⁵ Bessel functions, and sums with non-finite inputs, are evaluated directly. What is computed for one geometry is reused only within one window's task, so a result does not depend on the number of processes. The model images agree with the exact sums to relative differences of order 10⁻¹¹, and the refinement is several times faster. Like any last-bit difference (Reproducibility, above), this can end single windows at other solutions. On 2000 simulated windows the median errors of R, D and H against the truth were 3.2, 3.0 and 7.2 % (exact sums: 3.3, 3.0 and 7.6 %); the 90th percentile of the errors of R and D was up to 5 % larger than with the exact sums, within the statistical uncertainty of the comparison. Si, TiO₂ and the modes Quick and Full use the exact sums. `analysis.json` and the network's `summary.json` record which sums were used (`sums`); the package's `analyze --exact-sums` uses the exact sums.

**Partial Jacobian of the start variants.** In mode Refine the start variants (Quantities, above) are refined with the same bounded least-squares method and forward differences (relative step 10⁻³) as in mode Full, but not every Jacobian is computed in full: the first and every third take every column; those in between recompute only the columns whose effect over the parameter's range, ‖∂r/∂x_i‖ (u_i − l_i), reaches 0.3 of the largest at the last full Jacobian, and keep the others (`iampred.pjac`; the joint fit uses the same scheme). Each start variant gets 20 residual evaluations instead of 15. A start variant then needs about 40 % fewer model images; the columns left out are mostly ones the fast sums compute cheaply, so the second step of Refine takes about a third less time, and up to half less on scans with many film windows. On 36 simulated scans with a known time path (Cu and Ag on polymer films, 792 windows) the median errors of R, D and H against the truth were 4.8, 5.1 and 5.1 % (full Jacobian: 5.0, 5.0 and 5.2 %) and their 90th percentiles 12.7, 15.5 and 22.1 % (14.4, 14.8 and 25.5 %), with the same bias; on measured scans the fit deviation was not higher and the values were not shifted. The partial Jacobian changes the path of the refinement, so single windows can end at another solution than with the full Jacobian, somewhat more often than after a last-bit difference (Reproducibility, above). Mode Full uses the full Jacobian and 15 evaluations; the package's `analyze --full-jacobian` gives mode Refine the same. `analysis.json` and the network's `summary.json` record the setting (`variant_jacobian`).


**Images.** The measured count rate and the model of each entry are arrays over the exit angle α_f (°) and q_y (nm⁻¹) on the package's cells, which need not be evenly spaced. Both are drawn on those cells (cell edges halfway between neighbouring centres), with q_y on a logarithmic axis when every q_y is positive, on identical axes and with one logarithmic colour scale. Its limits are the 1 % and 99.7 % percentiles of the positive measured values (of the model's when nothing was measured), so they do not depend on the entry shown. Cells without data are left empty; measured values below the lower limit, zero counts included, are drawn in the lowest colour. The arrays are not changed.

**Components.** A newer package writes, for every entry, the model image split into the physical terms of its forward model, each alpha_f-smeared and scaled like the model so that the terms add up to the model image (the package checks this to about 10⁻¹⁵): grains and islands with their interference; large clusters; the film term (density fluctuation, connected network or roughness of a continuous film); voids under the continuous layer; buried clusters; metal-rich domains in a polymer; the rough top of the continuous layer; fluorescence (flat in q_y); the substrate scattering seen through the metal; and the beam-path background (the flat share of the pre-state and, where the family has it, the difference term of the beam path, which can be negative). On porous TiO₂ the terms are the clusters in the pores and on the cap layer, the metal network in the pores (the difference with the network strength set to zero) and the substrate seen through the metal. For each entry the package gives each term's share of the model counts on the fitted cells, Σ E c_k / Σ E μ (E the exposure, c_k the term, μ the model), and per cell the term's share of the model image (float16, about three significant digits). GIMaP draws a term's image as that share times the model image, on the colour scale of the measured image (12.1, Images); it draws terms with a share of at least 0.1 % and computes nothing else. What each term is and how it is computed: section 12.4.

**Growth process.** From the entries shown by default (the joint fit when every window has one, else the smooth path) the package describes the growth against the metal amount h (nm; the equivalent thickness of the joint fit — mass factor × rate × time — so it does not depend on the X-ray wavelength): the amounts at which the coverage first reaches 0.5 and at which half of the metal is in the continuous layer (the film forms; log-linear interpolation between windows); the power laws D = D₁ h^p and R = R₁ h^q fitted by least squares in ln h over the windows before the film forms (at least three windows spanning at least a factor e^0.3 in h); the median D and R once the film has formed; for a scan whose deposition stopped, the amount then and the change of ln D per decade of time after it; the median fit deviation; and the number of steps back between neighbouring windows (R by more than 10 %, D by more than 5 %, the coverage by more than 0.03). The stage of a window is *islands* below coverage 0.5, *coalescence* above it, *continuous film* once half of the metal is in the continuous layer and *after the deposition* once the amount stays constant, taken on the running maximum of the coverage and of the film share, because sputtering only adds metal; on porous TiO₂ the stages are *clusters* and *metal film* (the film term above half of its largest value). The package lists the median and range of each descriptor over the scans of the same metal on the same substrate it was built from (development reference, without independent characterisation) and whether this scan lies within, below or above that range (only with at least two scans). GIMaP shows these values and draws the stages as bands behind the evolution plots (a boundary halfway between the windows of neighbouring stages); it computes none of them.

**Growth-law prior.** With the prior on (*Analyze options*), the joint fit of the whole scan gets, for every window before the deposition stopped and for each law X ∈ {D, R}, the residual r = √(w g(h)) (ln X − ln X₁ − p ln h) / σ(h), σ(h)² = s_a² + (ln h)² s_p², g(h) = 1 / (1 + (h / h_base)⁶). ln X₁ and p are the medians of the power laws above over the package's reference scans of the same metal on the same substrate, s_a = max(half their range of ln X₁, 0.15), s_p = max(half their range of p, 0.10), h_base the median amount at which the film forms, and w = 1, so a departure of one width costs as much as one unit of fit deviation in a window. A law of fewer than two reference scans is not used. The same terms also weigh the candidates when the start path through the scan is chosen. *Auto* switches the prior on only for the systems where it passed a leave-one-out test (each reference scan fitted with the laws of the other scans of its system and compared with its joint fit without the prior: median and sum of the fit deviation at most 1.15 times, no more steps back, and on most scans no larger jumps Σ(|Δ ln D| + |Δ ln R|) between neighbouring windows before the film): Ag on PS. The laws are model values of the reference scans (development reference, without independent characterisation).

**Deposition-stop reminder.** When no deposition duration is given, the package's model adds metal until the last window; if the shutter closed earlier, every window after the stop is fitted with too much metal. The package (`iampred/stop_hint.py`) then checks two signs, and both must be there. (A) The lateral scale L = 2π/q_knee read from the counts of each window (the knee of the horizontal cut, without the model; readings at the low-q edge of the range are left out) stops growing: the slope of ln L against ln(t − t_onset) over the second half of the readings is below 0.15 (at least three readings spanning at least a factor 1.3 in time; otherwise nothing is decided). (B) The windows after the break fit clearly worse: the median fit deviation of the windows after the break is at least 1.5 times that of the windows before (at least two before and three after; the deviation of the solution shown — joint fit, else refined, else the best candidate). The break t_b is that of the least-squares hinge ln L = a + b min(ln t, ln t_b) over all readings, with t_b among the readings' own times. The reminder gives t_b (seconds after the start of the deposition, what the duration field takes) and the nominal deposit then; it changes nothing in the analysis. Both signs are needed because L can also stop growing while metal is still added, and the model with a continuous deposition then still fits. The test of the rule on the package's reference scans is recorded with the package. L stops one or two windows after the deposition, so t_b tends to be late. With the joint fit (mode Refine) the scan's mass factor and the growth-law prior can absorb a missing stop, so that the later windows do not fit worse and no reminder appears: the reminder does not replace entering the duration.

**Compare Scans.** **Compare…** places several results side by side and computes nothing. Its curves are against the nominal deposit of each window as the package gives it (using mean frame time), or against time since onset: two scans at different rates meet at the same nominal amount. They are the solution shown of each window and, as open squares, the report's model-free readings whose source is *reading* (the film thickness from the fringes, the grain height from its fringe, (α/α_c)² of the metal's Yoneda peak, 2π/q of the knee); the report's estimates are left out. Its growth table holds the descriptors above, whose metal amounts are those of the joint fit (mass factor × rate × time): where the package's mass factor of a scan is not 1, its descriptors sit at amounts that differ from the nominal axis of the curves by that factor.

For the time axis, each solved window must give its time since deposition began. The onset times obtained by subtraction must agree within 1 ms, the resolution of the recorded relative times. Otherwise that scan is omitted on this axis. Nominal amounts are taken from the records. Report readings can cover a subset of solved windows. Every reported time must identify a distinct solved window, otherwise all direct readings from that report are omitted.

### 12.2 The deposition rate

The rate is typed in Å/s (what a quartz balance shows) or in nm/s and handed to the package in nm/s: r [nm/s] = r [Å/s] / 10, rounded to 12 significant digits so that a typed 2.2 Å/s is 0.22 nm/s exactly. With *QCM reading* the number is the balance's reading r_QCM and the package takes the rate at the sample as

r_sample = 0.6 r_QCM                                                     (12.1)

(the factor is the package's, `iampred/intake.py`); otherwise r_sample = r. A rate at the sample outside 0.005 nm/s ≤ r_sample ≤ 1 nm/s makes the page ask whether the unit is right before the analysis starts. The range is a check of the unit (a QCM reading taken as nm/s is ten times too fast), not a physical limit: the analysis runs with any positive rate once confirmed.

The line under the input bar states the nominal thickness reached at the last frame,

δ_end = r_sample (min(t_N, t_0 + Δt) − t_0),   t_N = N τ                 (12.2)

with N the number of frames, τ the exposure period of the first frame's header (its exposure time when there is no period), t_0 the start of the deposition entered (0 when empty) and Δt its duration entered (none when empty). It is shown only; the nominal deposit of each window is the package's value.

Implementation: `src/gimap/features/sputter/application/client.py` (`QCM_FACTOR`, `RATE_LOW_NM_S`, `RATE_HIGH_NM_S`), `src/gimap/features/sputter/presentation/rate_flow.py`

### 12.3 The real-space picture

**Real Space** draws the solution shown at its size; the arrangement is an illustration. The top view is a square of 7 D. Grains sit on a hexagonal lattice of spacing D, each shifted by 0.12 D times a standard normal number in x and in y; the radius of each is r = R exp(σ z), with z standard normal clipped to ±2.5, and the height of its cap above the base layer is (H − b) r/R, b being the thickness of the continuous base layer (`base_nm`; a cap of height R without H). The side view is a cut 4 D long through one row of grains. The random numbers come from one fixed seed and are drawn in the same order for every solution, so another window or solution changes the sizes and not the positions.

On a polymer film a line under the views says that no metal inside the polymer is drawn: the package's model has none. For Cu on polymer films the line says the data do not resolve it (two forms were tested with the package: clusters buried below the film, which improve single-window fits too little and which the whole-scan fit, started without them, takes up in few windows, and a Cu/polymer composite base layer with Cu domains, which the whole-scan fit does not take up); for the other metals it says the model has none. The reasons are in the measurement: at an incidence angle above the critical angles of the metal, the polymer and Si the incident field reaches the whole film, so only the narrow band of exit angles below the polymer's critical angle carries depth information, and it is shaped as much by the optics of the metal layer on top; clusters below about 1.5 nm and dissolved atoms scatter nearly evenly up to the end of the package's q_y grid (about 1.8 nm⁻¹), like fluorescence and background; the pre-deposition frames of these polymer films show no lateral correlation peak that metal in one phase would strengthen at a fixed q_y; and a metal amount below the quartz balance's is not separable from the balance's and the intensity scale's errors.

Two grains touch when their centres are no farther apart than the sum of their radii; touching grains form a cluster. The arrangement is *islands* when no two grains of the view touch, *network* when a cluster connects two opposite edges of the square (percolated), else *coalescing*. A solution with b > 0 is a closed film: the top view is the metal of the base layer over the whole square, with the grains as relief on it.

Implementation: `src/gimap/features/sputter/domain/real_space.py`, `src/gimap/features/sputter/presentation/real_space_view.py`

### 12.4 The forward model: component library

This section is the library of the analysis package's physical forward model. It states what every system shares (what the model is compared with, the layer stack, the optics, how the model image is assembled), every *component* — a physical term of the model image or an ingredient of the scatterers — with its construction as implemented, its parameters and the families that use it, the components that were tested on measured scans and not adopted, and the signals in measured scans that no component describes yet. Every in-situ deposition measured in this geometry (grazing incidence on a layer stack, a detector map over α_f and q_y) is described by the same framework and a choice of components; a new system — another metal, substrate or deposition process — chooses its components here and adds the ones it lacks, so that the list grows towards a complete library. A change of the forward model starts from this section and updates it in the same step (rules at the end of the section). Implementation: `utils/sputter_client/code/iam/` — `iam.py`, `iam2.py`, `iam4.py`, `underlayer.py`, `shadow_rows.py`, `xray_optics.py`; parameters and bounds in `iam_fit4.py` (grain families) and `iam_fit_t.py` (porous TiO₂); the switches of each family in `iampred/families/*.json`; the split of the model image into terms in `iampred/components.py` (section 12.1, *Components*).

**Status of a component.** *In use*: switched on in at least one shipped family (table below). *Available*: implemented, off in every shipped family. *Not adopted*: tested on measured scans and rejected, or not resolved by the data. *Open*: a signal in measured scans that no component describes. The networks of every shipped family were trained with an earlier state of this code (the package's `MANIFEST.json`, `current_forward_code`); their outputs are starting solutions, and every value the package reports comes from rendering with the code described here (the package notes this in each result).

**What the model is compared with.** A time window sums the frames within ±0.5 s of its centre into counts Y and exposure E (valid pixels × seconds) on a fixed grid: the two halves of the detector (±q_y), 176 cells in α_f from 0.02° to 1.5° and 70 cells in |q_y| from 0.05 to 1.8 nm⁻¹; the form factors take the cell's |q_y| as q_∥ (no q_x). A cell is fitted where E > 0, the pre-state is positive and α_f ≥ 0.03°. The model μ is a count rate per pixel and second, and its distance from the counts is the deviance per cell

```text
d = max(0, 2 [Y ln(Y/m) − Y + m] / (1 + f² m + V_pre E² / m)),   m = μ E,   f = 0.05      (12.3)
```

the Poisson deviance divided by the ratio of the total variance (counts, a 5 % model error and the noise V_pre of the measured pre-state) to the counting variance. The *fit deviation* of a window is the mean of d over its fitted cells.

**The measured pre-state is the substrate.** The substrate is not modelled. The frames from 0.3 s after the start of the scan to 0.05 s before the onset, summed and smoothed over 3 × 3 cells, give the pre-state rate I_pre and its variance V_pre; the model changes I_pre only by what the metal changes in the fields, times c_fac, the ratio of the beam profile at the window's and the pre-state's position on the sample where such a profile was measured (else 1). Whatever scatters before the deposition — substrate roughness, a polymer film, porous TiO₂, the beam path — is thus in the model as measured, and every component describes the metal or what the metal does to the scattering of the rest.

**Layer stack and fields.** The fields come from Parratt's recursion with sharp interfaces (no Névot–Croce factor), k_z = k₀ √(sin²α − 2(δ − iβ)) with Im k_z ≥ 0; the product P = E(α_i) E(α_f) of the total fields at a depth is the DWBA weight of a scatterer there. From the top: the metal as effective-medium slices (the grains' density profile in slices of at most 1 nm; the continuous base layer in slices of at most 2 nm at relative density r_b); a polymer film as one slab on Si: of the thickness entered in GIMaP (*Polymer film thickness*, handed over as `--poly-t`) when one is given, else of the default of the family or of the reference entry the scan is matched to — Ag on PS, PSBMA, PET and PEO 30 nm, Cu on any film 40 nm — and otherwise (Ag on PNO without a thickness) no film layer, the polymer being the substrate; Si as a semi-infinite substrate without native oxide; porous TiO₂ as a graded top of 150 nm in 10 slices with TiO₂ fraction fill(z) = 0.25 [1 + tanh((z − 75 nm)/30 nm)] at the slice centres, 50 slices of 20 nm at fill 0.5 down to 1000 nm, then a semi-infinite medium at fill 0.5, with the metal in the pores added to the slices' decrement (particles of radius 75 nm). A thickness entered sets `IAM_PFILM` and `IAM_POLYT_NM` of the scan, so the film of that thickness enters every term (the substrate ratio Γ, the fields of the grains, the film term and the fluorescence); the result's `summary.json` records the film used (`polymer_film`: thickness and whether it was given or is the family's setting). The networks were trained with the default thickness; with another one their outputs remain starting solutions, as they are anyway (*Status of a component*).

**Optical constants.** δ = r_e λ² n_at f₁ / (2π) and β = r_e λ² n_at f₂ / (2π) from the density and the scattering factors. Families with the networks of one wavelength (12 keV; Cu 0.105 nm) use fixed values (densities in g/cm³: Au 19.32, Ag 10.49, Cu 8.96, TiO₂ 3.9, Si 2.329; Au f₁ = 64.0, f₂ = 9.7; Ag f₁ = 47.0, f₂ = 2.15; Cu f₁ = 28.2, f₂ = 2.45 at 0.105 nm); the any-energy families scale them by the ratio of the tabulated factors at the scan's energy to those at the anchor energy (section 12.1, *Network and photon energy*); outside a family's range the package takes them from its table (Chantler's f′, f″ as tabulated by xraydb, f₁ = Z + f′, 4–30 keV). Fluorescence uses the fields at the emission energy (Au L₃: 9.70 keV; Cu K: 8.048 keV) and is off below the absorption edge.

**Exit-angle smear.** The computed terms are smeared along α_f with a Gaussian of rms σ (a fitted parameter in [0, 0.3]°), on the cells' edges e_j:

```text
K_af[i, j] = Φ((e_(j+1) − α_f,i) / σ) − Φ((e_j − α_f,i) / σ)                                    (12.4)
```

with the tail beyond the last edge added to the last cell. The measured pre-state already carries the instrument's smear: only its field ratio is smeared, normalised by the smear of a constant, (K_af Γ)/(K_af 1). Large clusters and the film term can have their own σ_L (polymer and Cu families).

**Assembly of the model image (grain families: Si, polymers, Cu).**

```text
μ = sub + K [K_af (I_gr − I_L + I_fl) + K_af,L I_L] + B                                       (12.5)
sub = c_fac I_pre (1 + g r_rep) (K_af ratio) / (K_af 1),   ratio = bg + (1 − bg) Γ
Γ = |ρ_S P_bot + r_b ρ_M (P_top − P_bot)|² / |ρ_S P_bare|²                                     (12.6)
```

I_gr is the scattering of the metal (grains, small islands, large clusters I_L, film term, voids), I_fl the fluorescence, B the beam-path difference term; K_af,L = K_af where σ_L is not a parameter. Γ is the change of the substrate's diffuse scattering by the metal: P_bot is the field product at the top of the substrate (or polymer film) under the metal, P_top at the top of the base layer, P_bare at the substrate's top without metal, ρ_M the electron density of the metal and ρ_S that of the layer under it (complex, f₁ − i f₂ per volume; the polymer where it is a film layer, else Si, also under a bulk polymer): the substrate's roughness repeated, fully correlated, at the top of the base layer. K converts dσ/dΩ per unit area into a count rate and is fixed (1.1 × 10⁵; Cu families 1.19 × 10⁵); the metal amount of a window is h = max(h_nom, 0.002 nm) exp(ln m_f), h_nom the nominal deposit (rate × time since the onset, constant after the duration) and m_f the fitted mass factor (|ln m_f| ≤ 1; none on TiO₂). The split into the terms of section 12.1 is this sum; each term's share is Σ E c_k / Σ E μ.

**Grains, the interference function and the size distribution.** A grain is a cylinder of height (1 − f_cap) T topped by a hemispheroidal cap of height f_cap T, with T = (1 − f_L) h_g / (η (1 − f_cap/3)) the same for every radius (h_g the grains' metal, η their area coverage; with s_H, T itself is log-normal over 5 nodes). The radius is log-normal in number, R_j = R exp(s x − s²/2), on a dense grid of ±3.5 s; R is the number mean. The grains scatter in sliced DWBA, with four Gauss–Legendre nodes per slice and contrast against vacuum,

```text
I_gr(α_f, q) = r_e² |ρ_M|² n Σ_j w_j |Σ_n P_n σ(R_j r(z_n) / R, q)|² S(q; D R_j / R_m),   σ(r, q) = 2π r² J₁(q r)/(q r)      (12.7)
```

n = η / ⟨πR²⟩ the number density and D = R_m √(2π / (√3 η)) the spacing; the interference function is taken at the local spacing D R_j / R_m of each size (local monodisperse approximation; Renaud et al., 2009); with the size–spacing exponent (table below) it is taken at D (R_j / R_m)^γ_D instead. S is the radial paracrystal

```text
S(q) = (1 − F²) / (1 − 2F cos(qD) + F²),   F = exp(−(q ω D)² / 2)                                  (12.8)
```

or, with the hard-disc option, the structure factor of a hard-disc fluid in Rosenfeld's (1990) form, S = 1 / (1 − (4η_d/π) ĉ(q σ_d)), packing fraction η_d = clip(0.67 − ω, 0.05, 0.62) and core diameter σ_d = D √(2√3 η_d / π). Small islands are hemispheroids (radius R_s, aspect a_s, log-normal width 0.25) in the area the grains leave free, number c_s (1 − η) / ⟨πR_s²⟩, with their own paracrystal ω_s.

**The film term.** A density fluctuation that runs through the whole metal layer. Its vertical amplitude is coherent over all metal slices, a(α_f) = Σ_slices φ Σ_n w_n t E_i E_f, so it carries the film's thickness fringes; its lateral spectrum is that of discs of radius R_P (log-normal width 0.3) or, in the self-affine form, of a continuous film:

```text
I_film = r_e² |ρ_M|² |a(α_f)|² n_P Σ_j w_j σ(R_j, q)²,   n_P = A_P / (π ⟨R²⟩)                    (12.9)
I_film = r_e² |ρ_M|² A_P |a(α_f)|² π R_P² (1 + q² R_P²)^(−(1 + H_f))       (self-affine)
```

A_P = area share × (density difference / mean density)².

**Fluorescence.** Au L₃ or Cu K emission of the metal, flat in q_y:

```text
I_fl(α_f) = ε P μ_abs h Ē_i (ω / 4π) Ē_f(α_f)                                                    (12.10)
```

μ_abs the absorption coefficient of the metal at the beam energy, P the share of absorption in the shell (Au L₃ 0.58, Cu K 0.873), ω the fluorescence yield (0.32, 0.445), ε a fixed efficiency factor (1.1, 1.26), Ē_i and Ē_f the intensities of the incident field and of the exit field at the emission energy averaged over the metal slices. Ag has no fluorescence term.

**Components of the grain families.**

| Component (term in **Components**) | Object and construction | Parameters (bounds) | Status, families |
|---|---|---|---|
| Grains and islands (*grains*) | Columnar grains and small islands, equations (12.7)–(12.8) | ln R [ln 0.5, ln 60] nm, s [0.05, 0.6], η [0.15, 0.98], f_cap [0, 1], ω [0.05, 0.6], s_H [0, 0.4]; ln R_s [ln 0.5, ln 4] nm, ln a_s [ln 0.3, ln 2], c_s [0, 0.6], ω_s [0.15, 0.6] | In use, all grain families; hard disc in `si_p3h`, `si_u1`; s_H in the Si families |
| Size–spacing exponent (changes *grains*) | Size class R_j scatters with the interference function at the spacing D (R_j / R_m)^γ_D instead of D R_j / R_m; γ_D = 1 is the local monodisperse approximation, γ_D = 0 one spacing for all sizes, γ_D fitted in every window | γ_D [0, 1] | Available (`IAM_SQ=gamma`; no shipped network uses it). On the Si reference scans (whole-run fits) the deviation is lower for both metals, and the solution in the coalescence range of Au does not depend on the start, as it does with γ_D = 1 |
| Continuous base layer (in the fields and Γ, no term of its own) | Laterally uniform metal under the grains, thickness t_b = f_b h / r_b at relative density r_b; the grains get (1 − f_b) h | f_b [0, 0.98], r_b [0.5, 1] | In use, all grain families |
| Large clusters (*large clusters*) | Flat hemispheroids (R_L, a_L, log-normal width 0.3) without positional order (S = 1), number f_L h / V_L; field products softened vertically by exp(−s_L² (±k_iz ± k_fz)² / 2); own smear σ_L | ln R_L [ln 10, ln 80] nm, ln a_L [ln 0.05, ln 1], ln f_L [ln 10⁻⁴, ln 0.8], s_L [0, 3] nm, σ_L [0, 0.3]° | In use, all grain families; σ_L in the polymer and Cu families |
| Film term (*film*) | Equation (12.9) | ln R_P [ln 8, ln 150] nm (from ln 2 in the self-affine form), ln A_P [ln 10⁻⁶, ln 5], H_f [0, 1] | In use, all grain families; self-affine in `cu_p5`, `cu_u1` |
| Voids under the film (*voids*) | Columnar voids through the base layer, area share k_v (1 − r_b), radius log-normal (width 0.25), paracrystal ω_v at the local spacing, contrast ρ_M r_b / (1 − f_v), amplitude coherent over the base | ln R_v [ln 0.5, ln 4] nm, ω_v [0.15, 0.6], k_v [0, 1] | In use, all grain families |
| Fluorescence (*fluorescence*) | Equation (12.10) | none | In use, Au (Si and TiO₂ families), Cu families |
| Substrate seen through the metal (*substrate*) | sub of (12.5), with the substrate's roughness carried by the deposit: r_rep = \|1 + i q_z (ρ_M/ρ_Si) n ⟨F(q, q_z)⟩\|² − 1 (Born, vacuum q_z, F the grains' and clusters' profiles) | g [0, 2] | In use, all grain families |
| Beam-path background (*background*) | The share bg of the pre-state that the metal does not change; in the Si families also B = bg I_pre [S₀(window)/S₀(pre) − c_fac], S₀ the count rate in the detector rows just below the sample horizon (α_f from −0.10° to −0.06°), summed over 5 q_y columns (15 above 0.25 nm⁻¹) | bg [0, 1] | In use: bg all grain families; B the Si families |
| Two optical environments at low q (Si; changes every metal term) | Every metal term = (1 − w) × (with the metal stack) + w × (in the fields of the bare substrate), w(q) = φ_S / (1 + (q L_c / 2π)⁶); phenomenological | ln L_c [ln(2π/0.30), ln 400] nm, φ_S [0, 1] | In use, the Si families |
| Buried clusters (*buried*) | Inverted hemispheroids hanging into a host film, as composite slices | mass share, radius, depth | Available (not resolved on Cu on polymer films, table *Not adopted*) |
| Metal-rich domains in a polymer (*domains*) | A composite base layer (the volume not taken by metal is polymer) whose metal content is modulated laterally with a Teubner–Strey spectrum | period, correlation length, amplitude | Available (not adopted) |
| Rough top of the continuous layer (*base roughness*) | DWBA small-roughness term, C(q) = A_r ξ² / (1 + q² ξ²)^(1 + H) times the field products at the base top | A_r, ξ, H | Available (not adopted) |

**Components of porous TiO₂** (families `tio2_v2`, `tio2_u1`). The grain model and the base layer are not available on TiO₂. The metal sits as clusters on the facets of the TiO₂ particles and in their pores; the optical metal h_opt = k_opt h is spread in the pores with an error-function depth profile (depth z₀, width w_b), of which the share k_cap forms a cap on the particle tops.

| Component | Object and construction | Parameters (bounds) |
|---|---|---|
| Clusters in the pores (*clusters in the pores*) | Hemispheroids (R, aspect a, log-normal s, paracrystal ω, plus large clusters) on the particle facets, metal f_isl h; Born form factor averaged over the facet tilt θ ∈ [0, 90°] (weight sin θ cos θ, 4 nodes) and the azimuth (5 nodes), local spacing D / √cos θ; times the field factor averaged over the metal's depth profile | ln R [ln 0.4, ln 40] nm (a relative size), ln a [ln 0.2, ln 2.5], ω [0.08, 0.6], ln f_isl [ln 0.02, ln 3], ln k_opt [ln 0.05, ln 3], z₀ [0, 1000] nm, ln w_b [ln 5, ln 150] |
| Clusters on the cap layer (*clusters on the cap*) | The same clusters at the top-surface fields, weight k_cap; the cap is a layer of density φ_cap and thickness k_cap h_opt / (c φ_cap) on the share c of the particle tops, the field intensities of the two regions mixed incoherently | k_cap [0, 1], φ_cap [0.6, 1], ln c [ln 0.02, 0] |
| Metal network in the pores (*pore network*) | Equation (12.11) | ln A [ln 10⁻⁸, ln 1000], ln ξ [ln 3, ln 300] nm, H [0.1, 1.5], ln σ_z [ln 0.3, ln 30] nm |
| Substrate seen through the metal (*substrate*) | c_fac G I_pre, G the fill-weighted field intensities of the graded stack, times the coating factor 1 + g T(α_f) (\|1 + i q_z (ρ_M/ρ_TiO₂) Φ\|² − 1) (metal coating the particle tops repeats their relief); with a cap, mixed with the cap film: (1 − w) sub + w X c_fac R(α_f) I_pre(α_f ≥ 0.25°), w(q) = φ_f / (1 + (q L_f / 2π)⁴), X = \|φ_cap ρ_M / (0.5 ρ_TiO₂)\|², R the ratio of the field products at the cap's top and at the bare graded top | g [0, 1], φ_f [0, 1], ln L_f [ln 10, ln 1000] nm |
| Fluorescence (*fluorescence*) | Equation (12.10), Au only | none |

```text
I_net = A · 8π h_opt ξ³ r_e² |ρ_M|² ⟨E_i E_f⟩ exp(−(q_z σ_z)²) (1 + q² ξ²)^(−(1 + H))             (12.11)
```

⟨E_i E_f⟩ the field factor averaged over the metal's depth profile. Penalties keep the island coverage ≤ 1 and the cap ≤ 30 nm thick. The parameters reported as *Island share*, *Cap share*, *Vertical* and *Lateral correlation* and *Film share* are f_isl, k_cap, σ_z, ξ and w at q = 0.1 nm⁻¹; the radius is a relative size. The cap share and the film share are not identified separately by the network alone (User Manual, chapter 13).

**Shipped families.**

| Family | System | Optics | S(q) | s_H | σ_L | Film term | Fluorescence | Beam-path term B | Low-q environments | Polymer slab (no thickness entered) |
|---|---|---|---|---|---|---|---|---|---|---|
| `si_p3h`, `si_u1` | Au, Ag on Si | fixed; `si_u1` any energy | hard disc | yes | no | discs | Au | yes | yes | — |
| `si_v6` | Au, Ag on Si | fixed | paracrystal | yes | no | discs | Au | yes | yes | — |
| `polyag_p3`, `polyag_u1` | Ag on polymer films | fixed; `polyag_u1` any energy | paracrystal | no | yes | discs | — | no | no | 30 nm (none on PNO) |
| `cu_p5`, `cu_u1` | Cu on polymer films | fixed (0.105 nm); `cu_u1` any energy | paracrystal | no | yes | self-affine | Cu | no | no | 40 nm |
| `cu_v4` | Cu on polymer films | fixed (0.105 nm) | paracrystal | no | yes | discs | Cu | no | no | 40 nm |
| `tio2_v2`, `tio2_u1` | Au, Ag on porous TiO₂ | fixed; `tio2_u1` any energy | paracrystal on the facets | — | — | cap film (above) | Au | no | no | — |

The networks predict every free parameter of their family (27 for Si, 25 for Ag on polymers, 26 for `cu_p5` and `cu_u1`, 22 for TiO₂); K, the polymer slab, the TiO₂ stack and the fixed widths are not fitted. The reported quantities derived from them are those of section 12.1 (*Quantities*): for Si R, D = R_m √(2π/(√3 η)), the coverage min(η + large + small, 1), the height T + t_b and the base metal f_b h; for the polymer and Cu families number- and mass-weighted R and D over grains and small islands, the film thickness t_b + (1 − f_b) h and the top height (1 − f_b) h / coverage.

**Not adopted.** Tested on measured scans.

| Component | Systems | Result |
|---|---|---|
| Connected-network (Teubner–Strey) spectrum of the film term | Cu on polymer films | Better in single windows; in the full analysis, with and without retraining, it does not pass its criteria (two trainings of one family differ by as much as the thresholds): not shown to be better |
| Hard-disc interference function | Ag on polymers, Cu | No consistent gain (adopted on Si) |
| Conformal interface: the base top's roughness repeated at its bottom, coherently | Polymer films | Rejected: the fringe residual and the attribution criteria failed, its amplitude went to its bound |
| Roughness of the base layer's top (*base roughness*) | Polymer films, Si | Rejected: amplitude at its bound, the low-q deficit unchanged |
| Narrower exit-angle smear as the cause of missing thickness fringes | Polymer films | Rejected |
| Clusters buried in the polymer (*buried*) | Cu on polymer films | Not resolved: small gains in single windows, its criteria failed in the joint fit, and the check of its convergence failed, so no upper limit is given (section 12.3) |
| Composite base layer with metal domains (*domains*) | Cu on polymer films | Rejected in the joint fit (it was not taken up in enough windows and did not lower the deviation enough) |
| Dense film with narrow through-gaps instead of tall narrow grains | Cu on polymer films | Rejected in every window |
| Lateral variation of the film thickness | Cu on polymer films | Rejected |
| One spacing for all sizes of a window (γ_D = 0 throughout) | Si | Worse in whole-run fits; replaced by the fitted size–spacing exponent |
| Hard-disc interference function in whole-run fits of the paracrystal family | Si | Worse on the reference scans (the per-window family `si_p3h` keeps it) |
| A share of the footprint coated at a lower rate (the run as a mixture of one homogeneous run at reduced amounts), as the origin of the late change at large lateral scales | Si | Rejected: the mixture fits worse than a single amount, and its large-scale change comes early |
| The substrate term from a bare-substrate scan taken before the run instead of the run's own pre-deposition frames | Si | Rejected: the two optical environments are still needed, and one reference scan fits much worse |
| A thin film without base layer; an incidence or exit angle offset; non-wetting truncated-sphere grains; a scaled or mixed optical density of the metal layer; a thicker, sparser base | Si | Rejected (the angle offset only compensated a metal amount that was too low) |
| q_z-corrected cluster terms on porous TiO₂ (four-channel DWBA with the slices' k_z; the clusters' height phase on the cap) | Au, Ag on TiO₂ | Passed the comparison with BornAgain; available, not in the shipped networks |
| A waveguide in cap and porous layer | Au on TiO₂ | Withdrawn: the peak it was to explain was specular leakage into a coarse low-q cell |
| Polymer interface-fluctuation layer; vertical shapes of the large clusters; grain height T ∝ R^γ; Debye–Waller damping in q_z; two variants of the TiO₂ film term | various | Rejected in the first model versions |

**Open.** Signals in measured scans that no component describes (reference scans, without independent characterisation):

- The thickness fringes along α_f of a continuous Cu film on a polymer: the measured ones weaken with q_y, the model's do not unless the film term carries them; the joint fit takes them only in part (section 12.1, *Quantities*).
- The model is brighter than the data below the metal's critical angle in the lowest q_y cells (Ag on polymers, Au and Ag on Si).
- Au on Si whose film turns optically dense early: in the island-to-film transition about half of the misfit remains after the joint fit, and the model's grain height and the height read from the fringes do not agree in the same way on all scans.
- Early coalescence of Cu on polymer films needs at once a structure a few nm tall through the film, objects of about 1 nm and the nominal metal amount; no combination of the components gives all three.
- Ag on polymers in coalescence: the model's dominant size lies well above the lateral scale read from the data.
- Strong diffuse scattering at low q_y reaching high exit angles from the first window on some Ag on PS samples: outside what the polymer networks were trained on.
- Some Au scans on porous TiO₂: the model's Yoneda maximum is sharper than the measured one, and an early peak at high q_y is missing; the joint fit lowers their deviation little.
- On Si, the optical density at large lateral scales can rise later than at small ones; the two optical environments describe it phenomenologically, and a lower rate on part of the footprint and the choice of the pre-state are ruled out as its origin (table *Not adopted*).
- An Au amount above the registered one on Si cannot be told from the uncertainty of Au's f₁ next to its L₃ edge at 12 keV.
- On TiO₂ small steps at low α_f come from the slice grid (a model artefact), and for Au the split between clusters on the cap and the pore network is not determined.

**Changing the library.** A component is added in this order: (1) an *Open* signal it is meant to explain, the object, the construction and its parameters with bounds are written here as a candidate; (2) it is implemented as a switch, off by default; (3) where the physics allows, it is compared with an independent calculation (BornAgain; Pospelov et al., 2020) before any fit; (4) it is tested on the reference scans of the systems concerned with criteria fixed before the runs; (5) it is *In use* only in a new family whose networks were trained with it and whose criteria passed — otherwise it goes into *Not adopted* with the reason. A component is described by what it is and how it is computed: values measured on samples do not belong here.

## 13. Tool windows and Labs

The tools of this chapter work beside the Analyze → Fitting pipeline and keep their own conventions. For each
tool this chapter states what is computed, in which units and pixel convention, what is assumed and what is not
corrected. Lengths on the detector are in pixels unless a unit is given.

### 13.1 XRR Series Extractor

**Purpose and assumptions.** The extractor turns an angle series of area-detector frames into a specular
reflectivity curve, one point per frame (Tools ▸ XRR Series Extractor). It assumes one geometry:

- the beam and the detector are fixed; the sample turns by θ about a horizontal axis through the beam;
- the detector is planar with the specified rot1, rot2 and rot3;
- the specular ray lies in the vertical scattering plane;
- θ is the sample angle as read or computed, without any offset.

**Wavelength and q_z.** λ follows from the photon energy E in keV by (1.1), and

```text
q_z = 4π sin θ / λ                                                               (13.1)
```

This is the specular wavevector transfer (Als-Nielsen & McMorrow, 2011), in Å⁻¹. It is the vacuum value, without
refraction in the film.

**Position of the specular beam.** A sample turned by θ sends the specular beam to a scattering angle 2θ from the
direct beam. With rotations, the ROI follows the intersection of the detector plane with the ray `(cos 2θ, 0, −s_dir sin 2θ)` in laboratory (along, right, up) coordinates. The pixel axes convert this intersection to fractional column and row. For the perpendicular detector in orientation 3 this gives

```text
x_s = x_b                                                                        (13.2)
y_s = y_b + s_dir · L · tan(2θ) / p_y                                                (13.3)
```

| Symbol | Meaning | Unit, default |
|---|---|---|
| (x_b, y_b) | direct-beam position at θ = 0 (column, row) | px |
| L | sample–detector distance | m (entered in mm; default 5000 mm) |
| p_y | vertical pixel size | m (entered in µm; default 172 µm) |
| s_dir | −1 for **Up in the laboratory frame** (default), +1 for **Down in the laboratory frame** | — |
| E | photon energy | keV (default 12 keV) |

In (13.2) the horizontal pixel size p_x does not enter: x_s does not change with θ.

**Integration window.** The intensity of a point is read in a circular region of interest (ROI) of radius r
around (x_s, y_s). Pixel (row i, column j) belongs to the ROI when

```text
r = 0:   j = ⌊x_s + ½⌋ and i = ⌊y_s + ½⌋   (the single nearest pixel)              (13.4)
r > 0:   (j − x_s)² + (i − y_s)² ≤ r²                                             (13.5)
```

Here x_s and y_s are 0-based pixel-centre indices (see below). Invalid pixels, defined below, are left out. The
point's intensity is then

```text
I_sum  = Σ_{valid ROI pixels} I_ij                                               (13.6)
I_mean = I_sum / N_valid                                                         (13.7)
```

`Sum` is the default; r has a default of 2 px (range 0–500 px). N_valid is written with each point. A ROI with no
valid pixel gives no intensity (an empty CSV cell). A circle of r = 2 centred on a pixel holds 13 pixels; one of
r = 1 holds 5. The ROI is clipped at the frame edges.

A pixel is invalid when it is not finite, when it is negative in an integer frame (a gap code), or when the
reader masks it (section 4.1); in a NeXus/HDF5 frame the reader masks the rejected `pixel_mask` bits, the maximum
of an unsigned type and the parts of a stitched canvas that no module covers. Negative values in floating-point
frames stay data. Analyze's bad-pixel search, drawn masks and thresholds are not applied.

**θ of each frame.** Either a linear sequence or a motor dataset in the NeXus file:

```text
θ_n = θ_start + n · Δθ,    n = 0, 1, … (position in the whole series)            (13.8)
θ_n = v_n · c_unit,         c_unit = 180/(10⁶π) for "urad", 180/(1000π) for "mrad", 180/π for "rad", 1 for degrees   (13.9)
```

Defaults: θ_start = 0°, Δθ = 0.01°. In (13.9) the `units` attribute of the dataset decides:
`deg`/`degree`/`degrees`, `rad`, `mrad` and `urad` (also µrad/μrad) are read, and a dataset without units is in
degrees. Unknown units and non-finite angles stop the extraction.

**Pixel coordinates.** The extraction works internally in 0-based pixel-centre indices (the index convention of
section 1.3: the centre of the first pixel is (0, 0), x is the column, y the row, row 0 at the top). The window
shows and accepts canonical pixel coordinates, as Analyze and Geometry Calibration do, and converts with (1.5). The exported CSV (`roi_center_x_px`, `roi_center_y_px`) and the JSON record (`geometry.beam_center_x_px`,
`beam_center_y_px`) keep the index values, 0.5 px lower than the window shows; the record states this in
`center_convention`.

**Where the geometry comes from.** Each value is tagged with its source. A value typed by the user is never
replaced. Otherwise the metadata of the first frame (`file`) replaces the last applied Geometry Calibration
(`calibration`), which replaces the built-in default (`default`). A calibration made on frames of another shape
contributes only its energy. Without any beam centre, the frame centre is used (`image center`). A beam centre
from a NeXus header is taken in the displayed (transformed) coordinates, as in Analyze; a stitched module set has
no single header centre.

**Worked example (invented geometry).** E = 10 keV gives λ = 1.23984 Å by (1.1). For θ = 0.5°, (13.1) gives
q_z = 0.0884475 Å⁻¹. With L = 2 m, p_y = 172 µm and s_dir = −1, (13.3) moves the specular beam by −202.97 px from the
direct beam.

**What is not corrected or modelled.** The intensities are raw ROI sums or means of the frame values. The
extractor applies none of the following:

- background subtraction (the diffuse scattering inside the ROI is part of I);
- footprint correction;
- monitor, flux or exposure-time normalisation;
- polarisation, absorption or resolution corrections;
- refraction (q_z of (13.1) is the vacuum value);
- a θ offset (sample misalignment).

No uncertainty is written; for photon counts and `Sum`, √I_sum is the Poisson estimate. No reflectivity model (for
example Parratt, 1954) is fitted.

A CBF frame without an energy in its header takes the energy of a NeXus file found in a sibling folder of the
scan; the record then marks the energy as `file` without naming that file.

Implementation: `src/gimap/features/xrr/domain/reflectometry.py` (equations), `src/gimap/features/xrr/application/use_cases.py`
(θ, one frame at a time), `src/gimap/features/xrr/infrastructure/adapters/detector_series.py` (series, angle units),
`src/gimap/features/xrr/presentation/pixel_coordinates.py` (coordinates).

### 13.2 SEM Particle Analysis

**Purpose.** The tool measures projected particle sizes in an electron micrograph, or reads sizes measured
elsewhere, and compares their radius distribution with the spheres found by 2D Prediction (Tools ▸ SEM Particle
Analysis). Measurements are made on the pixel grid of the original image.

**Image input.** Pillow reads the image. A palette image is first converted to RGB. A colour image becomes grey
by Rec. 709 luminance, alpha ignored:

```text
I_grey = 0.2126 I_R + 0.7152 I_G + 0.0722 I_B                                               (13.10)
```

A grey image keeps its stored values. The SHA-256 and size of the file, the stored shape and type, the image
mode and the grey conversion are recorded.

**Scale.** The scale s (nm per pixel) comes only from the user, either typed or from a scale bar of known length:

```text
s = b_nm / b_px                                                                  (13.11)
```

with b_nm the bar length in nm and b_px its length in pixels, both `> 0`. GIMaP does not read the scale-bar text,
the magnification or the DPI of the file. Without a positive scale nothing is extracted.
For a horizontal bar, the selected outer ends are rounded to the nearest integer pixel edges in the original
image. The second point is projected onto the horizontal line through the first. The length in pixels is
|x₂ − x₁| after any manual adjustment. Zoom and screen density do not enter the calculation.
The measurement settings record `calibration_source` (`nm_per_pixel`, `scale_bar_typed` or
`scale_bar_horizontal`), `scale_bar_nm`, `scale_bar_pixels` and, for a picked bar,
`scale_bar_endpoints_px` as [left, y, right, y]. Point selection uncertainty is not propagated.

**ROI.** `(left, top, right, bottom)` in integer pixel edges of the original image, row 0 at the top, with
`0 ≤ left < right ≤ W` and `0 ≤ top < bottom ≤ H`. The default is the whole image.

**Threshold segmentation.**

With the threshold method, the threshold t is either typed (in stored intensity units) or found by Otsu's method (Otsu, 1979)
on the finite ROI values. The histogram has 256 bins between the minimum and maximum value, with bin centres
c_k and counts n_k:

```text
W(k) = Σ_{j≤k} n_j,   M(k) = Σ_{j≤k} n_j c_j,   W_T = W(255),   M_T = M(255)       (13.12)
S(k) = (M_T · W(k) − M(k) · W_T)² / [W(k) · (W_T − W(k))]                         (13.13)
t = c_{k*},   k* = argmax_k S(k)                                                  (13.14)
```

S(k) is proportional to Otsu's between-class variance. The threshold is quantised to a bin centre; when all
values are equal, t is that value. The foreground is

```text
bright particles:  F = { I > t and I finite }                                     (13.15)
dark particles:    F = { I ≤ t and I finite }
```

Without splitting, each 8-connected component of F is one object. With **Split touching particles (watershed)**,
a marker-controlled watershed (Meyer, 1994) on the Euclidean distance transform E_d of F is used:

1. Markers are the plateaus of local maxima of E_d in a (2w+1) × (2w+1) window, with w the watershed peak
   distance (default 3 px). Each plateau keeps one marker, its pixel nearest to the plateau centroid.
2. A priority flood assigns the foreground pixels to the markers in order of decreasing E_d, through
   8-neighbours, without leaving F.

**StarDist instances (optional).**

A StarDist 2D model (Schmidt et al., 2018) can find the objects instead. It runs out of process in a separately installed Python, on
the CPU only, with a time limit of 900 s. The ROI is normalised first:

```text
x' = (σ_p · x − P_lo) / (P_hi − P_lo)                                             (13.16)
```

Here σ_p = +1 for bright and −1 for dark particles. P_lo and P_hi are the percentiles p_lo and p_hi (defaults 1 and
99.8) of σ_p·x over the finite ROI pixels. Non-finite pixels are filled with the median of the finite ones, and
there is no clipping. The model is read from a local folder (`config.json`, optional `thresholds.json`, and
`weights_best.h5` or else `weights_last.h5`); nothing is downloaded. Inference uses

```text
predict_instances(x', axes = "YX", scale = (a, a), n_tiles = max(1, ⌈n_ROI · a / 768⌉) per axis,
                  prob_thresh, nms_thresh)                                        (13.17)
```

with the AI image scale a (default 1; the window offers 0.25–4), n_ROI the ROI length along each axis in pixels, and
the model's own thresholds unless others are given. StarDist returns labels on the original ROI grid; labels on non-finite pixels are set to 0. The scale a
changes only the model input, never the measurement grid. The default model, `2D_versatile_fluo`, was trained on
fluorescence images of nuclei and is not validated for SEM.

Before and after the run GIMaP computes the SHA-256 of every model file it reads (and of a
`model_provenance.json` when the folder has one). If any file changed during the run, the result is refused.

**Existing labels.** A label image made elsewhere can be measured. It must be a single page of non-negative
integers within the int32 range, of the size of the image or of the ROI. The IDs are kept; labels outside the
ROI are set to 0, and the IDs clipped by the ROI are recorded. GIMaP does not check that the labels belong to the
image.

**Measurements.**

The same measurements apply to the three methods. For an object of N_px pixels:

```text
A = N_px                     (px)                                                (13.18)
A_nm² = A · s²               (nm²)                                               (13.19)
R = √(A / π) · s             (nm, the radius of the circle of equal projected area)   (13.20)
diameter = 2R                (nm)                                                (13.21)
C = min(1, 4π A / P²)                                                            (13.22)
x_cen = mean(j) + 0.5,   y_cen = mean(i) + 0.5     (canonical pixel coordinates)     (13.23)
```

P is a marching-squares perimeter (the two-dimensional case of marching cubes; Lorensen & Cline, 1987) through the half-level contour of the object mask. Each 2 × 2 cell
contributes 0 (no or four object pixels), √½ (one or three), 1 (two adjacent) or √2 (two diagonal). Holes add
their own contour to P.

**Digitisation bias of C.** C is 1 only for an ideal circle. The marching-squares contour of a straight edge at
angle φ to the pixel rows (0 ≤ φ ≤ 45°) has length cos φ + (√2 − 1) sin φ per unit of true length. Averaged over
φ this gives

```text
P / P_true → (4/π)(2√2 − 2) ≈ 1.0548,    C_disc → 1 / 1.0548² ≈ 0.899             (13.24)
```

for large digitised discs. On synthetic discs of radius 5–100 px the median C is 0.90 at every radius (spread
0.84–0.95 at 5 px). A digitised square gives about 0.81 (ideal π/4 = 0.785). A minimum circularity above about
0.85 therefore rejects digitised discs too.

**Rejection.** An object can be rejected for one or more reasons, all recorded:

| Reason | Default |
|---|---|
| `touches_roi_border` (its bounding box touches the ROI edge) | on |
| `at_scale_bar` (its bounding box meets the region about a scale bar measured on the image) | on |
| `area_below_minimum` | `A < 9` px |
| `area_above_maximum` | no maximum |
| `circularity_below_minimum` | `C < 0` (off) |

The region about a measured scale bar of length L (pixels between its clicked ends) reaches max(5 px, 0.05 L)
beyond its ends and max(5 px, 0.3 L) to either side, which holds the label a microscope writes above or below the
bar. An object in this region that does not meet the bar itself (max(5 px, 0.05 L) to either side of it) is kept when
it is round and particle-sized: circularity at least 0.8 and an area at least half the median area of the objects
accepted elsewhere (at least 3 of them). Rendered label characters stay below circularity 0.5, except a decimal point,
which has less than a quarter of the area of the largest character; the number kept is recorded
(`kept_near_scale_bar`). It applies only to a bar measured on the image; a typed scale excludes nothing.

Only accepted objects enter the radius distribution. Every result is marked `review_required`. The window states
the mean, the sample standard deviation s (N − 1) and the median of the accepted radii; s is the spread of the
sizes, and the standard error of the mean is s/√N.

**Sizes from a CSV file.** A column chosen by the user, with its quantity and unit:

```text
R = v · f_u / m,    f_u = 1 (nm), 1000 (µm) or s (px);   m = 2 for a diameter, 1 for a radius   (13.25)
```

Non-numeric, non-finite and non-positive values are rejected. A `sem_particles.csv` written by GIMaP keeps its
`accepted` flags and its upstream `#` provenance.

**Distribution and comparison with a prediction.**

The SEM distribution is number-weighted: each accepted particle counts once. With N bins (default 30; 2–500 in the
window), common edges and an optional radius scale κ (default 1, applied for the comparison only):

```text
e_k = r_min + k (r_max − r_min) / N,    k = 0 … N                                (13.26)
p_k = n_k / Σ_k n_k,    n_k = number of accepted κR in [e_k, e_{k+1})            (13.27)
```

The last bin includes its right edge. By default r_min = 0 and r_max = max(κR), or the upper edge of the
prediction when it is larger. Particles outside the range are counted and recorded, not normalised in.

A predicted distribution w_l on the axis points a_l (l = 0 … M − 1) is rebinned as a piecewise-uniform density:

```text
b_0 = max(0, a_0 − (a_1 − a_0)/2),   b_l = (a_{l−1} + a_l)/2,   b_M = a_{M−1} + (a_{M−1} − a_{M−2})/2   (13.28)
Φ(b_l) = Σ_{m<l} w_m / Σ_m w_m,   Φ linear between the b_l, 0 below b_0, 1 above b_M      (13.29)
p̂_k = max(0, Φ(e_{k+1}) − Φ(e_k)) / Σ_k max(0, Φ(e_{k+1}) − Φ(e_k))                     (13.30)
```

The mass outside [r_min, r_max] is recorded. In the *Paper display* the SEM histogram has 60 bins and the
prediction is drawn on its own axis with its minimum subtracted and its peak scaled to the largest p_k of (13.27);
the record then says `display_model_is_probability: false`.

**The sphere sizes handed over by 2D Prediction.** From the values shown for a state (section 13.4), in bins of
0.25 nm: the number of spheres of both log-normal populations at each radius,
(h/⟨V⟩) exp(−(ln(R/R̄)/s)²/2)/(R s) each with ⟨V⟩ = (4π/3) R̄³ exp(9s²/2), normalised to a sum of 1. The comparison
holds a frozen copy with every value and its interval, the frames and angles of the state, the model, and whether
the values come from a fit or from the network.

**What is and is not computed.** GIMaP computes the counts (detected, accepted, rejected, invalid pixels), the
per-particle values of (13.18)–(13.23) and the binned probabilities of (13.27) and (13.30). It computes no summary
statistic (mean, median, standard deviation, polydispersity index, distribution fit, confidence interval) and no
test of agreement between SEM and prediction; compute such numbers from `sem_particles.csv` and state the method.
The two distributions are different quantities: SEM counts particles in a small field of view, and the scattering
prediction describes the illuminated area as the module's model defines it.

Implementation: `src/gimap/features/sem/domain/segmentation.py` (Otsu, watershed, measurements, perimeter),
`src/gimap/features/sem/domain/label_measurements.py` (StarDist and existing labels),
`src/gimap/features/sem/domain/comparison.py` (distribution, rebinning),
`src/gimap/features/sem/infrastructure/stardist_worker.py` (normalisation, inference),
`src/gimap/features/sem/infrastructure/instance_runtime.py` (model files, labels),
`src/gimap/features/sem/infrastructure/readers.py` (image and CSV input).

### 13.3 Format Converter

**Purpose.** The converter writes detector frames in another container format (Tools ▸ Format Converter). It reads
NeXus/HDF5, CBF and TIFF with the shared reader that Analyze uses, so a converted frame has Analyze's orientation:
module sets are stitched, Lambda-server files get the P03 transform, other NeXus/HDF5 images are read as stored.
EDF is not an input. Outputs are TIFF, CBF, HDF5 (`/entry/data/data`, NXdata, gzip) and NumPy `.npy`, or one
NeXus/HDF5 container with one dataset per frame.

**Pixels without data.** For each frame the converter first decides which pixels hold no data, with the validity
rule (4.1) of Analyze: a pixel holds no data when its value is not finite, when the reader masks it, or when it is
negative and the stored type is not floating point. The reader's mask holds the rejected NeXus `pixel_mask` bits,
the maximum of an unsigned type and the parts of a stitched canvas that no module covers. Negative values in
integer data are the gap and bad-pixel codes of counting detectors (Pilatus −1, −2).

**Values and type.** The reader returns the values in §4.1 together with the stored type (`stored_dtype`). The data mode
decides what is written:

| Data mode (window text) | Written values |
|---|---|
| Keep the stored data type (default) | the stored type and every stored value (TIFF: as in *TIFF samples* below) |
| Save as 32-bit float | float32 |
| Convert to uint16 using the original data range | uint16, equation (13.31) |
| Clip to the uint16 range | uint16, equation (13.32) |

**TIFF samples.** A TIFF holds whole numbers in an integer type. An integer frame of up to 32 bits keeps its type
(int32 with its negative codes; uint32 when its counts exceed the int32 range, with 4 294 967 295 on the pixels
without data). A floating-point frame whose values are whole numbers from 0 to 4 294 967 294 — a frame summed in
floating point, say — is written as uint32, with 4 294 967 295 on the pixels without data. Whole numbers that no
32-bit integer type holds as data (above 4 294 967 294, or negative values in a floating-point frame) are written
as float64 when float32 would round them (beyond 2²⁴), which keeps every count up to 2⁵³. Other values are written
as float32: a float64 value keeps about 7 significant digits, and the record counts the pixels whose value changed
(`values_rounded_to_float32`). A frame with a finite value beyond the float32 range is written as float64. The
record names a float64 TIFF (`tiff_sample`), and the completion message of the converter says so; some programs
do not open such a file. **Save as 32-bit float** always writes float32. The summed TIFFs of section 4.3 and the
converted frames of Batch Export follow the same rule.
In default TIFF mode the converter reopens the file and requires matching type and pixel values after output
coding, treating paired NaNs as equal.

In the default mode an integer frame keeps its stored type and values, its stored negative codes included. A pixel
without data that has no stored code (NaN from the reader) is written as −1. An unsigned frame that needs such a
code is written in the smallest signed type that holds its values; in HDF5 it keeps its type, and the largest value
of the type marks the pixel (the NeXus convention). A floating-point frame, or a frame whose values are no longer
whole numbers, is written as float with NaN on every pixel without data. CBF holds integers only: float values are
truncated to int32 and a pixel without data is −1. A negative value (−1 or less) then reads back as a gap code under
rule (4.1), so CBF suits counts only. `pixel_values` counts those pixels (`negative_data_read_as_gap_codes`), the
values truncated (`values_truncated`) and every pixel that reads back without data
(`pixels_read_back_without_data`).

```text
I_u16 = round(65534 · clip((I − I_min) / (I_max − I_min), 0, 1)),   65535 on pixels without data   (13.31)
I_u16 = trunc(clip(I, 0, 65535)),                                     65535 on pixels without data   (13.32)
```

I_min and I_max are taken over the pixels with data; a constant frame gives zeros in (13.31). In (13.32) the
fractional part is cut off, not rounded, and a value at or above 65535 becomes 65535. The value 65535 marks a pixel
without data, as the largest value of an unsigned type does in NeXus.

An HDF5 output, and the one-file container while all frames have one size, also marks every pixel without data in
the NeXus `pixel_mask` (bit 0, "gap") at `/entry/instrument/detector/pixel_mask`.

**What reads back as it was.** A round trip of the repository's frame `TestSAXSdata/…_00005.cbf` (int32 with gap
codes) through every output format gives:

- default mode: int32 with the codes −1 and −2 in HDF5, TIFF, CBF and NumPy; GIMaP reads the same pixels as without
  data;
- 32-bit float: NaN on those pixels (CBF: int32 with −1); the same pixels read back as without data;
- the uint16 modes: the pixels without data hold 65535. HDF5 reads them back as without data (its `pixel_mask` and
  the NeXus convention); after (13.32) so are the pixels whose values were clipped to 65535. TIFF, CBF and NumPy
  files carry no mask, so there the pixels without data read back as valid pixels of 65535.

**Records.** The reader's metadata, with the source, the 1-based frame number, the output name, shape and type, goes
into the header (`GIMaP_metadata`, ASCII JSON for CBF, EDF and TIFF) or the HDF5 attribute `metadata_json`, and into
`conversion_metadata.json`. Its `pixel_values` entry gives the stored type, the written type, the number of pixels
without data, how they were written and the rule (4.1). `conversion_report.json` lists every frame written or
failed. Frame records give the selected conversion in `data_mode`. For a merged HDF5 file each successful entry gives the dataset path in `output_dataset`; for a TIFF it gives the written type in `written_dtype` and, in the default mode, the read-back check in `tiff_readback`.
Reading a converted frame, GIMaP takes the detector name, pixel size, energy, distance and exposure time from this
record where the file's own header gives none (a pixel size inferred from the frame shape gives way to a recorded one
that was not itself inferred); it never takes the format, type, frame number or transformations of the source, and
lists what it took under `restored_metadata`.

Implementation: `src/gimap/features/format_converter/infrastructure/adapters/local_files.py` (reading, writing,
records), `src/gimap/features/format_converter/domain/rules.py` ((13.31), (13.32)),
`src/gimap/shared/detector_io/output_values.py` (the rule (4.1), written type and codes), `src/gimap/shared/detector_io/writing.py`
(containers, `pixel_mask`).

### 13.4 2D Prediction: spray runs (Labs)

**Purpose.** 2D Prediction analyses grazing-incidence frames of gold spheres sprayed onto silicon or onto a film of
cellulose nanofibrils (CNF) on silicon, at one or several incidence angles. It fits one model to all frames of a
state, with intervals; a trained network, when there is one, gives a first estimate within a fraction of a second.
It then computes what a further frame at each incidence angle would add. Lengths are in nm, q in nm⁻¹.

**Cells.** Every pixel is assigned to a cell of

```text
k_z = k₀ sin α_f,   q_y,        k₀ = 2π/λ                                           (13.33)
```

with the exit angle and q_y of Analyze's q maps (chapter 2, α_i of the frame), so neither the detector nor its
distance or beam centre enters the model. Rows: 0.004 nm⁻¹ wide up to k_z = 0.25 nm⁻¹ (the Yoneda bands), then 35
logarithmic ones up to 1.6 nm⁻¹. Columns: 128 logarithmic cells of |q_y| from 0.02 to 2.5 nm⁻¹ on each side. A cell
holds the counts Y of its usable pixels and their exposure E (pixels × seconds). Rows below k_z = 0.04 nm⁻¹ (exit
angles under about 0.045° at 10 keV) see the sample's edge and are not used. The model is the same for ±q_y, so the
fit adds the two sides. A cell may be narrower than a pixel; it then holds one pixel or none.

**Pixels left out.** The gaps and codes the reader knows, the mask, the bad pixels of section 4.4, and

- pixels of 10⁶ counts or more in one frame (the limit of 20-bit counters, and the codes written above it);
- a disc of 12 pixels radius around the specular spot (α_f = α_i, q_y = 0);
- shadows (the beamstop, its holder, a flange): in the sum of the first frames of each angle, blocks of 4 × 4 pixels
  whose mean is below 0.3 times the median of the blocks up to 150 pixels away in the same rows (their own and the
  two next to it), where these hold at least 12 counts per block. Single blocks are not taken; those found are
  widened by one block.

The numbers are in the record (section 14.11).

**The frames of one state.** The newest frame always contributes. GIMaP looks back through up to 64 earlier
sample frames, newest first. For the same angle (absolute difference below 0.02°), a frame joins only
if its end time is less than *Add up frames over* (default 1 s) before the newest end, the summed
exposure stays below that limit plus 0.000001 s, and the group has at most 64 frames. For each other
angle it takes only the newest frame within *Use frames at other angles for* (default 5 s, inclusive).
The search stops at a pulse boundary or an unknown end time. The measured rate is the sum of counts
divided by the sum of valid pixel-seconds. A missing or invalid exposure duration contributes an
assumed 1 s to the calculation and makes the recorded total unknown.

**The bare substrate.** Its scattering is measured, not modelled: the frames that ended before the first pulse of the
spray log (or the specified initial frames) supply up to 80 evenly spaced exposures in total.
Readable exposures are summed by angle and image shape. At most 20 such groups per angle are combined.
One group can include more than 20 exposures. Each frame of a state
needs one at its angle; frames without one are left out when others have one. On silicon without any bare frame the
substrate is modelled (below). On a CNF film bare frames are required.

The exposure end uses the file modification time if it differs from the header time by at most
1.5 s, otherwise the header time. With only one timestamp, that one is used. Frames are searched
in acquisition order. If an end time t encountered in the search is an integer second and the first
pulse falls in [t, t + 1 s), the automatic reference count is unresolved. This conservative check
also applies to an exposure ending exactly on the second. A verified manual count selects the
reference frames without improving the time resolution. If all checked frames ended at or before
the first pulse, the live automatic count remains provisional. As further frames become ready,
the boundary is checked again even when the log has not changed. The ordering assumes frame
numbers follow acquisition order.

**Layers and wave fields.** The stack is vacuum, water (thickness h_w ≥ 0.1 nm: adsorbed water is never switched
off), the CNF film, 1.5 nm SiO₂ and Si. δ and β of n = 1 − δ + iβ come from tabulated atomic scattering factors
(section 9.17) and the densities 19.32 (Au), 2.329 (Si), 2.20 (SiO₂), 1.50 (cellulose, C₆H₁₀O₅) and 0.997 g cm⁻³
(water). The film is a mix by volume: a share c_s of cellulose, a share p_w of the pores filled with water, and the
gold inside it. Parratt's recursion (Parratt, 1954; sharp interfaces) gives the field in layer j of thickness d_j
below its top, at Δ = z − z_j ≤ 0,

```text
E_j(z) = T_j [exp(−i k_j Δ) + ρ_j exp(i k_j (2d_j + Δ))],   k_j = k₀ √(sin²α − 2δ_j + 2iβ_j)   (13.34)
```

for α = α_i and α = α_f; its two terms are the waves going down (E⁻) and up (E⁺).

**One sphere.** In the distorted-wave Born approximation (Renaud et al., 2009) a sphere of radius R with its centre at
the height z in layer j scatters with

```text
A_j = (Δδ − iΔβ) V [c₊ Φ(q₊R) + c₋ Φ(q₋R)],   Φ(x) = 3 (sin x − x cos x)/x³,   V = 4πR³/3    (13.35)
c₊ = E_i⁻E_f⁻ + E_i⁺E_f⁺,   c₋ = E_i⁺E_f⁻ + E_i⁻E_f⁺,   q±² = q_∥² + (k_f,j ± k_i,j)²
```

Δδ, Δβ are those of gold less those of layer j, and q_∥ contains q_x. A sphere on the surface is either in the water
film, with its centre at R above the solid surface, or dry on top of it. The two are blended without a switch, with
the weight w(R) = σ((h_w − 2R̄)/1 nm) σ((h_w − 2R)/1 nm), σ(x) = 1/(1 + e^(−x)): A = w A_water + (1 − w) A_vacuum.
The film holds a population when it covers its median sphere, and a sphere it does not cover is on top of it, so the
fields of the film are never taken outside it.

**The deposit.** Two populations (small and large) have log-normal radii of median R̄ and width s, cut at ±3s in ln R
(as SasView does by default). The averages run over 25 radii R̄ e^(sx), x = −3, −2.75, …, 3, weighted by the normal
density (trapezoidal rule). The intensity of a wide distribution comes from its large spheres (∝ R⁶ at small q) and
oscillates with qR. Gauss–Hermite nodes sample this too coarsely: 7 of them put the mean intensity off by up to 24 %
at s = 0.4 and 33 % at s = 0.5. The 25 nodes are within a few per cent of finer steps at s = 0.5 and much closer at
smaller widths. Their amounts are thicknesses h of compact gold, so that there are h/⟨V⟩ spheres per area. A share
σ_s of the gold is on the surface (1 on silicon); the rest is in the CNF film with a density ∝ exp(z/ℓ) below its
surface, without interference. A sphere of radius R lies with its centre between R below the film's surface and R
above its bottom (6 Gauss–Legendre nodes for each radius; in the middle of the film if the sphere is thicker than
the film). For each population the decoupling approximation (Kotlarchyk & Chen, 1983) gives

```text
D = Σ (h/⟨V⟩) {σ_s [⟨|A|²⟩ + |⟨A⟩|² (S − 1)] + (1 − σ_s) ⟨|A|²⟩_film},   S = (1 − c) S_p + c S_f      (13.36)
S_p = (1 − f²)/(1 − 2f cos(q_∥a) + f²),   f = exp(−(q_∥ω a)²/2),   a = 2R̄ · (distance/diameter)         (13.37)
S_f = 1 + [d_f Γ(d_f − 1)/(q_∥R̄)^d_f] sin[(d_f − 1) arctan(q_∥ξ)] / [1 + 1/(q_∥ξ)²]^((d_f − 1)/2)      (13.38)
```

S_p is a radial paracrystal (Hosemann & Bagchi, 1962) and S_f a mass-fractal cluster (Teixeira, 1988) that holds the
share c of the spheres on the surface. Each population has its own S: spheres of different populations do not interfere.

**Expected counts.** For a frame with its bare frame (rate I_b = Y_b/E_b), the expected rate per pixel and second is

```text
μ = [b_s g (1 − b) + b] I_b + κ D,        m = μ E                                  (13.39)
```

- g = F₁/F₀ is how much F(α_f) = ⟨|E_i|²|E_f|²⟩ at the substrate's scatterers has changed from the bare frame (F₀)
  to now (F₁): through the CNF film (6 nodes), or 0.5 nm below the surface of the silicon. F₀ needs the film before
  the first pulse: its thickness and its cellulose share are entered (Options ▸ **Dry film**); without them 200 nm
  and 70 % are assumed, and the page and the record say so. They are not taken from the bare frames: on simulated
  bare frames that also held surface scattering and scattering along the beam, the film found that way was off by
  about 30 nm. The gold on the surface counts as a layer of the height 2R̄ of the small spheres, its share of gold
  given by the amounts.
- b_s is the substrate's own change, and b the share of the bare frame that the sample cannot change (windows, slits,
  air).
- κ is one scale per incidence angle, because the footprint changes with the angle. It is free, so the absolute gold
  amounts hang on the weak effect of the gold on the fields; only their ratio is reliable while the intensity scale
  is not calibrated.
- D is blurred along α_f by a Gaussian of width σ_α (S). The bare frame was measured blurred. What it was before is
  taken as F₀w with the smooth w = I_b/S[F₀], and the factor on it as S[(b_s(1 − b)F₁ + bF₀) w]/S[F₀w]. In a CNF
  film F₀ and F₁ have narrow resonances: blurring their ratio g instead was off by 3 % (up to 18 %) in simulated
  patterns, this form by 0.01 % (up to 0.3 %; rms of a frame, median of 8 states at four angles, the film known).

Without bare frames (silicon only) the substrate is a₁ g R + a₂ g B: the rough surface
R = |1 + r_i|² |1 + r_f|² ξ_s²/(1 + (q_∥ξ_s)²)^(1+H) (after Sinha et al., 1988) and the path of the beam
B = (q_y² + (k_z,i + k_z,f)²)^(−p/2), both blurred like D. a₁ and a₂ belong to one frame; ξ_s, H and p (1–3) are shared.

**Parameters.** Each has a range and a position u in it (logarithmic where marked), and is fitted as
z = ln(u/(1 − u)). A CNF film has all 20; on silicon the five marked CNF are left out (15 parameters).

| Parameter | Range | | Parameter | Range |
|---|---|---|---|---|
| gold in small spheres | 0.001–5 nm (log) | | share on the film σ_s (CNF) | 0–1 |
| median radius, small | 3–8 nm | | depth ℓ (CNF) | 2–200 nm (log) |
| width of their sizes | 0.03–0.5 | | cellulose share c_s (CNF) | 0.45–1 |
| gold in large spheres | 0.001–5 nm (log) | | film thickness (CNF) | 150–260 nm |
| median radius, large | 8–32 nm | | water in the pores p_w (CNF) | 0–1 |
| width of their sizes | 0.03–0.5 | | water film h_w | 0.1–1500 nm (log) |
| distance / diameter | 1–4 | | change of the substrate b_s | 0.05–1.5 (log) |
| spread of the distances ω | 0.05–0.5 | | scattering on the way b | 0–0.5 |
| share in clusters c | 0–1 | | blur of the exit angle σ_α | 0.002–0.05° (log) |
| fractal dimension d_f | 1.5–2.9 | | size of the clusters ξ | 20–3000 nm (log) |

**The fit.** The variance of a cell is

```text
V = m + (f m)² + V_b,     V_b = (F E)² max(Y_b, 1)/E_b²,     f = 5 %                (13.40)
```

with F the factor on the bare frame in (13.39): counting noise, a model error and the noise of the bare frame. The
fit solves Σ (m − Y) ∂m/V + P z = 0 by damped Gauss–Newton steps with V from the current model; P = 3/π² is the
precision of the uniform prior of u in z. A first stage in ln(1 + Y), with the variance 1/(1 + Y) + 0.3², finds its
way from further away. The misfit has many minima, mainly because the films make fringes that repeat with their
thickness (and, for the CNF film, its density), so a fit

1. starts from the network's estimate and from the last fit before the state. Without either it starts from six
   typical states and the twelve best of 240 random ones (seed 1). The scales of each are solved for (non-negative
   least squares), which also gives its distance: the mean squared difference of ln(1 + Y), with the variance above;
2. works on every sixth column (never fewer rows: the resonances of the film are narrow in α_f). At the three nearest
   starts it tries 41 thicknesses of the water film (0.1–1500 nm) and adds the two deepest dips of the distance. It
   follows the nearest starts and dips: up to three of them, or six without a network's estimate and an earlier fit.
   One at a distance below 4 is also followed without the stage in ln(1 + Y), which can lose its way;
3. tries other films at the best end: 56 thicknesses of the CNF film (its 4 deepest dips), the 41 of the water film (2)
   and 20 cellulose shares (2). It follows the dips at most twice as far away as the end itself. This is repeated at
   the best end not tried yet (one of the best three), at up to eight ends, until three in a row gave no better one
   (by 1 %): only where the other parameters are nearly right does the right film stand out. On silicon there is
   only the water film;
4. follows up to two different ends on every third column (the second only while its misfit is within 1.5 of the
   first) and finishes on all columns. A descent has ended when a step gains less than 0.1 of χ² and moves no z by
   0.05.

The misfit is the value of the minimised sum (χ² and prior) per cell. Another end whose misfit is within 10 % of the
best one's and that differs by more than 0.5 in some z is reported as another solution.

**Model error and intervals.** How much the model misses beyond the noise is measured on the cells with m ≥ 25,

```text
f̂² = mean{[(Y − m)² − m − V_b]/m²}                                                 (13.41)
Σ = [Σ_cells JᵀJ/V(f = max(5 %, f̂)) + P]⁻¹,    J = ∂m/∂x                             (13.42)
```

with Σ taken over the whole vector (parameters, scales, a modelled substrate) and its parameter block used, so the
scales are integrated out. The interval is the parameter at z ± √Σ_zz. With f̂ > 10 % the values are *indications
only*. A value is drawn pale ("the data say little") when its interval covers more than 40 % of its range (the range
alone gives 72 %), and is reported at the end of the range when u < 2 % or u > 98 %. The derivatives J are finite
differences of 3 × 10⁻⁴ in z (10⁻³ for the radii and their widths). These are linearised (Wald) errors.

**The next incidence angle.** For each angle with a bare frame (without any, each angle of the first frames), a
planned frame gets its expected counts from (13.39), with the exposure of the newest frame, the pixels the first
frames at that angle see, its own κ (unknown; its value is taken from the measured frame nearest in angle), and V
with f = max(5 %, f̂). Its gain is

```text
G = ½ log₂(det Σ / det Σ′)   bits                                                  (13.43)
```

with Σ and Σ′ the covariance of the parameters without and with the planned frame: one bit halves the uncertainty of
one parameter. It is computed on every second column (counted twice) and averaged over the best fit, its other
solutions and two states drawn from Σ (seed 1). The list is sorted by this mean; the line on each bar is the range
over these states. Before there is a fit, the network's estimate and its errors are used instead. "Narrows" names up
to three parameters whose own uncertainty falls by more than 0.1 bit. The operator decides; the choice is recorded,
and GIMaP moves nothing. The gain is an expectation within the model: it says nothing about what the model leaves out.

**The network** (when one is installed). It reads every frame of the state within 0.03° of its angles (0.1°, 0.25°,
0.4° and 0.6°) that has a bare frame, at 10 keV ± 1 %. For each frame it gets three maps on the cells:
ln(1 + Y) and ln(1 + Y_b), each less ln s, the logarithm of its mean counts per valid cell and the mean training
pattern of its angle, and s itself: the pixels of the cell over the number its area in q would hold, A/(k₀p/L)²
(pixel size p, distance L). It also gets k₀ sin α_i of the network's angle and the two mean counts. A convolutional residual
network reads each frame (scaled and shifted by these numbers), attention joins the frames, and the output is a mean
and a width for every z. It was trained on simulated states of this model with fresh counting noise, detector
coverages and combinations of angles. The estimate starts the fit; where there is a fit, the fit's values are shown.
GIMaP runs the network in numpy. A network is used only when its SHA-256 matches its record and its model version,
parameter ranges and cells are those of this GIMaP.

**Checks.** The model agrees with the training tools' PyTorch model to rounding, and that model with BornAgain 24
(median deviation 1–3 × 10⁻³ in eight cases); every pixel falls into the cell the training tools use. The network's
input made from frames equals that of the training code to 2 × 10⁻⁵, and the numpy network equals the PyTorch one
(`tests/test_spray_model.py`, `tests/test_ml2d_physics.py`).

*Finding a simulated state again* (`tools/benchmarks/spray_recovery.py`): z is drawn with a spread of 0.9, the model
makes the patterns at the four angles (Pilatus 2M at 3.5 m, 3 × 10⁶ counts per frame, 20 s of the bare substrate per
angle, counting noise on both), and the fit is told the right dry film. It has found the state when its misfit is
within 2 % of the one reached from the truth itself. The table uses seeds 101 on, none of which was used to tune the search:

| Substrate and start | Found | Not found: above / below 10 % | Values of found states in their 68 % interval | Median time of a fit |
|---|---:|---:|---:|---:|
| Si, every z off by 0.3 (σ, random) | 6 of 8 | 0 / 2 | 67 % | 72 s |
| Si, no start | 5 of 6 | 0 / 1 | 84 % | 95 s |
| CNF, every z off by 0.3 (σ, random) | 10 of 12 | 0 / 2 | 83 % | 6.8 min |
| CNF, no start | 3 of 6 | 0 / 3 | 75 % | 9.8 min |

- **A wrong fit is not marked.** All eight fits that ended at a wrong state stayed below the 10 % limit, with model
  errors of 1.9–6.5 % and values up to more than 1000 σ from the truth; two of them named another solution. Found
  states have model errors of at most 1.9 %, and a real sample has a model error of its own, so this does not tell
  them apart.
- In 20 of the 24 found states every value lay within 2 σ of the truth; 79 % of all values of found states lay in
  their 68 % interval. The intervals are Wald errors, and along a bent valley they can be far too narrow:
  - A water film below about 1 nm lies along such a valley with the gold's depth profile and the thickness of the CNF
    film. On three noise draws of one dry film (0.12 nm), the fit put the water at 0.19, 0.19 and 0.53 nm, the last
    14 σ away by its interval.
  - The median radius and width of a broad population can trade against each other. On two silicon films the large
    population's median radius came out 12 % and 28 % low (16.5 nm for 18.7 nm, 16.9 nm for 23.6 nm) and its width
    larger (0.41 for 0.37, 0.46 for 0.37), at the same misfit and 60 σ away by its interval.
  - A length beyond the largest the cells resolve (2π/0.02 nm⁻¹ ≈ 310 nm) is not determined: on one CNF film the
    clusters' ξ came out 272 nm for 1380 nm (10 σ).
- **A wrong dry film is not marked either.** Told 60 % and 230 nm instead of 70 % and 200 nm, three of four CNF fits
  found the best state for that film at model errors of at most 1.1 % (the fourth ended at a wrong state, as it does
  with the right film), but only 50 % of their values lay in their interval (85 % with the right film), some up to
  14 σ away.
- The same model makes and fits the data, so this checks the fit, not the physics. The times are from a computer
  (Apple M1 Pro) that ran nothing else.

*Speed* (`tools/benchmarks/spray_run.py`, the same computer, idle): `tools/beamline_sim.py` wrote Pilatus 2M frames for
CNF, ten a second after each pulse. With a network of the released size and random weights (so only its speed means
anything), the estimate was there 0.25 s after a frame was written (median; at most 0.63 s, all within 1 s), after the 12
frames from before, which took up to 2.1 s. Four angles were ranked in 5.1 s (median; at most 5.6 s). With fits instead of
the network, a state was there after 0.12 s (at most 0.32 s) while fits of about 5.5 min ran beside it.

**What it does not do.**

- Other shapes (rods, wires), correlation between the two populations, stacked spheres and roughness of the films are
  not modelled. Nor are a ring around the specular spot or a shifted Yoneda band; where they occur they raise f̂.
- The gold amounts are relative while the intensity scale is not calibrated.
- **A fit can end at a wrong state without a warning**: of the simulated fits, 2 of 12 from a start and 3 of 6
  without one did on CNF films, 2 of 8 and 1 of 6 on silicon, all below the 10 % limit (see the checks). Enter the
  measured dry film, use frames at several angles, and compare neighbouring states and other solutions before using a
  value.
- The share b of the bare frame that the sample cannot change has the same pattern as the rest of it. On simulated bare
  frames with 40 % of scattering along the beam, whose pattern differs, the substrate's part was off by about 20 %
  (rms) however the smear was applied.
- The footprint, the coherence of the beam and beam damage are not modelled; the incidence angle is taken as the
  frame, its side file or the profile states it.

Implementation: `src/gimap/features/prediction/domain/spray/`: `grid.py` (13.33), `optics.py`, `fields.py`
((13.34), g), `pattern.py` ((13.35)–(13.38), the modelled substrate), `expected.py` (13.39), `fit.py`
((13.40)–(13.42)), `information.py` (13.43), `network.py`, `pixels.py` (pixels left out);
`src/gimap/features/prediction/domain/run.py` (states, bare frames);
`src/gimap/features/prediction/application/live_run.py` (which frames are read, fitted and ranked). Training and the
derivation: `tools/ml2d/` (`DERIVATION.md`).

### 13.5 Trainset Build (Labs)

This workspace has been removed from GIMaP; existing research files are not changed. The networks of 2D Prediction
are trained with `tools/ml2d/` (section 13.4).

### 13.6 A layered sample in 2D (scripts)

**Purpose.** The model of section 13.4 for a sample that the user describes: a stack of layers and one population of
particles in one of them. A fit to one frame gives the particles' size, shape and arrangement with intervals, from
the whole pattern instead of a cut. It is used from scripts (`layered.py`, `layered_fit.py`). The GALAXI frame of the
external data is its check (`tools/benchmarks/galaxi_2d.py`, below). Lengths are in nm, q in nm⁻¹, angles in degrees.

**The sample.** Vacuum on top, films of given δ, β and thickness, and a substrate. The particles are spheres or
spheroids of in-plane radius R and half-height εR, with log-normal radii of median R̄ and width s, cut and averaged as
in 13.4 (25 radii; s = 0: one size). They lie in one layer, the host: on the surface (in vacuum), in a film or in the
substrate. They rest on the host's lower interface or hang from its upper one, and may be raised from there by a lift
h. Every particle is taken to lie inside its layer: its scattering uses the fields of the host at its centre. The
thickness of a film and a factor on its δ and β can be fitted.

**One particle.** Equation (13.35) with the spheroid's form factor and the host as the medium:

```text
A = (Δδ − iΔβ) V [c₊ Φ(x₊) + c₋ Φ(x₋)],   x±² = q_∥²R² + (k_f ± k_i)² ε²R²,   V = 4πεR³/3        (13.44)
```

with k_i, k_f, c₊ and c₋ those of the host layer. ε = 1 is the sphere.

**The pattern.** The decoupling approximation over the sizes and a radial paracrystal of mean distance D and relative
disorder ω (13.37, with a = D; without D the particles are dilute):

```text
I = ⟨|A|²⟩ + |⟨A⟩|² (S_p − 1)                                                                          (13.45)
m = N [κ (K ∗ I)(α_f + Δα_f) + c]                                                                       (13.46)
```

N is the number of pixels of a cell, κ a scale and c a flat background per pixel. The resolution K along the exit
angle is a Gaussian core of width σ_c and, if wanted, a broader Gaussian tail of width σ_t with the share p_t. Δα_f
is a constant offset of the exit angles (an error in the direct beam's height or in α_i), applied to the fields and
to q_z.

**The fit.** For given shape parameters κ and c (both ≥ 0) follow by weighted linear least squares. The shape
parameters minimise

```text
χ² = Σ (Y − m)² / (m + (0.05 m)²)                                                                      (13.47)
```

(counting noise and a 5 % model error) by Levenberg–Marquardt in the logit of each parameter's position in its box,
with derivatives by finite differences. The fit starts from every start given and keeps the best end. The intervals
come from the curvature of χ² at the end and are widened by √(χ²/ν) where χ²/ν > 1.

**Check on a measured frame** (`tools/benchmarks/galaxi_2d.py`). The GALAXI frame of the external data (section 9.10;
λ = 0.134 nm, α_i = 0.463°) with BornAgain's sample: Si, PTFE 22.1 nm, HMDSO 18.5 nm and Ag particles resting on the
bottom of the HMDSO, with BornAgain's indices at this wavelength. The cells are rows of one pixel in α_f from 0.05° to
1.6° and logarithmic columns of |q_y| from 0.08 to 1.2 nm⁻¹ (at least two pixels wide): 13,485 cells, without the
module gaps, a disc of 12 pixels around the specular spot and the specular rod (α_f 0.40–0.53°, |q_y| < 0.12 nm⁻¹).

| Model | χ²/ν | R̄ (nm) | s | ε | D (nm) | ω |
|---|---:|---:|---:|---:|---:|---:|
| spheres | 17.1 | 1.19 | 0.72 | 1 | 69.1 | 0.20 |
| spheroids | 4.25 | 1.61 | 0.65 | 0.652 | 67.3 | 0.26 |
| spheroids, core and tail, Δα_f | 2.72 | 1.30 | 0.73 | 0.691 | 68.2 | 0.25 |
| BornAgain's particles, one size | 114.5 | 5.75 | 0 | 1 | 53.6 | 0.196 |
| the same, ε free | 43.8 | 5.75 | 0 | 0.637 | 53.6 | 0.196 |
| BornAgain's particles, s = 0.4 | 38.5 | 5.75 | 0.4 | 1 | 53.6 | 0.196 |
| the same, ε free | 18.5 | 5.75 | 0.4 | 0.555 | 53.6 | 0.196 |

With a free ε the particles come out oblate (ε 0.55–0.69) in every fit. The resolution of the third row has a core of
0.010°, a tail of 0.043° with a share of 0.52 and an offset Δα_f = −0.010°; the others have one Gaussian (0.022–0.031°).
The fitted size distributions are wide, and their large particles carry the intensity: the largest radius of the cut
distribution, R̄ e^(3s), is 11.4 and 11.6 nm in the two spheroid fits. Most of the remaining misfit lies along the Yoneda band,
which is narrower in the frame than any of these resolutions makes it.

*The whole pattern against a cut.* The spheroid fit (second row) with counting noise, two draws, was fitted again from
a grid of starts: on the whole map (8 starts) and on the Yoneda rows alone (α_f 0.169–0.192°, the rows of Analyze's
cut, 200 cells; 16 starts, the smear known).

- On the map every start ended at one solution, with every value within 2.2 σ of the truth: ε 0.6498 and 0.6497
  (true 0.6518, intervals ± 0.001), D 67.9 and 67.7 nm (true 67.3 nm, ± 0.5 nm). The next distinct end was higher by
  183 and 312 in χ².
- On the cut, ends with ε from 0.69 to 1.16 and D from 23 to 1139 nm lay within 0.4–10 in χ² of the best. On one draw
  the best end was the true solution (ε 0.685 ± 0.03, D 67.5 ± 1.9 nm); on the other it was another one (ε 1.09,
  D 135 nm), with the truth far outside its intervals.

The intensity along α_f at many q_∥ fixes the particles' height and the distance between them, which a single cut
leaves open.

**What it does not do.** One population of particles in one layer; no roughness or diffuse scattering of the
interfaces; a particle is not checked to lie inside its layer; one frame at a time; the window does not offer it.

Implementation: `src/gimap/features/prediction/domain/spray/layered.py` ((13.44)–(13.46)), `layered_fit.py` (13.47);
`tests/test_layered_sample.py` (the model of 13.4 for its own sample to 10⁻⁹, the spheroid against its volume
integral, a simulated fit).

## 14. Provenance and reproducibility

A number in a paper should be traceable to the file, frame, settings and code that produced it, in the spirit of the FAIR principles (Wilkinson et al., 2016). GIMaP writes this
information next to its exports: in JSON records, in `#` header lines of text tables, and on screen. This chapter
states what each record holds, which checksums and seeds make a run repeatable, and what the records do not yet
contain.

### 14.1 Sources of a curve on the detector

In Analyze, the **Sources** button of the detector view draws, in the colours of the plots, the pixels each
reduced curve comes from; clicking a curve shows only its pixels. The mask is rebuilt from the region the curve
records (bands of rows and columns for GISAXS cuts; χ sectors, q windows and q_∥–q_z boxes above the horizon for
GIWAXS) and the valid-pixel mask of the frame. Its pixel count equals the number of pixels counted in the curve's
bins.

Implementation: `src/gimap/features/analyze/domain/sources.py`.

### 14.2 The record `<stem>_analysis.json`

Every curve export of Analyze writes `<stem>_analysis.json` beside the curve files. It holds:

| Group | Keys |
|---|---|
| Program and source | `software` (the record name `GIMaP Analyze 1`), `software_version` (the release, for example `GIMaP v0.2.0`; section 14.5), `source_file`, `frame_index`, `frame_count`, `frame` (1-based label), `summed_frames` (file and index of each frame added) |
| Detector | `detector_name`, `frame_shape`, `measurement` (GISAXS or GIWAXS) |
| AI assistant | `assistant.provider` and `assistant.model`: the service and the model of the run, when the AI exported the curves |
| Geometry | `geometry` (pixel sizes, distance, beam centre, wavelength, α_i; `rot1_rad`, `rot2_rad`, `rot3_rad`: the detector's rotations of section 3.7; the `dropped_…` and `flat_detector_…` fields of 0.1 are `null`), `geometry_convention` (canonical pixel-corner frame, row 0 at the top, kinematic (vacuum) grazing-incidence q of a flat detector, tilted by the rotations, in Å⁻¹), `instrument_profile` (name, source, time of update; the source begins with `automatic analysis:` when Run Automatic Analysis or `tools/gimap_agent.py` chose the geometry and with `assistant:` when the AI did; records before 0.2.0 write `assistant:` for both) |
| Statistics and binning | `error_model` (`poisson`, `scaled_poisson`, `pixel_scatter` or `sigma_frame`: the model used for the frame, section 6.4; `null` without a reduction), `binning` (GIWAXS: `radial_bins`, `q_min`, `q_max`, `bin_width` and `unit` of the fixed-edge bins of every I(q), `bins_chosen`, `radial_points` (the points of I(q) after merging), `merge` (the rule of section 6.5), `chi_bin_deg` and `chi_merge`; GISAXS: one point per detector column or row, no merging) |
| Time | `created`: the UTC time the record was written (ISO 8601, for example `2026-11-01T05:52:31+00:00`) |
| Corrections | `corrections` (every setting; `flat_field`: file, path, SHA-256, normalisation mean, floor, pixels left out, shape and how it was applied, section 4.10, `null` without one), `intensity_corrections` (GIWAXS: how applied, formulas, parameters), `bad_pixels_left_out`, `drawn_mask_pixels`, `pixels_filled_from_mirror` |
| Results | `markers` (beam centre, horizon row, cut bands, Yoneda estimate, I(χ) window, peaks …), `curves` (key, title, x label, region of each curve), `messages` |
| Files | `source_files` (every file a frame was read from: module files, master and data files), `input_sha256` (every input file by name with its SHA-256: the source, its module or data files, summed frames, recorded correction files and linked PONI or calibration JSON if available), `source_layout` for NeXus/HDF5 (kind, summary, dataset path, `transformations`), `files` (the files written) |

The numbers are those of the reduction; `geometry` is the geometry that was applied.

`reproduction` names the source revision, input files and numerical settings for replay. Its reference columns keep
the original array type and bytes in little-endian order (zlib, then Base64). Replay reads the detector files,
checks their SHA-256 digests and runs the reduction with the recorded geometry and corrections. A frame of a
Batch Export keeps the recipe of every curve but reference columns only of what was written frame by frame (curve
files, NXcanSAS, curves for Fitting, fits); its tabled curves are compared through the batch's own table reference
(x and I of every frame). σ and the pixel counts of a curve that is only tabled are not written and not compared.

A manual fit record keeps the starting model, the points in fit order, their units and uncertainties, the per-point
q resolution when supplied, and the weighting used. It records how many local restarts were accepted and their
evaluation budget. A joint fit also stores the geometry of each vertical cut. Predict parameters uses the recorded
seed, options and network weights.

For a reference column `r` and a reproduced column `a`, the maximum relative difference is `max_i (|a_i − r_i| / |r_i|)`. Equal entries contribute zero, including matching infinities and paired NaNs. A nonzero value against a zero reference, or unmatched nonfinite values, give `"infinity"`. A missing column or unequal row count gives `null`. The separate `identical` test compares array types and bytes, so it distinguishes positive and negative zero. The record gives the Python, NumPy and SciPy versions used for the calculation.

For the detector, q map and cake, **Min–max** uses the extrema of all finite, unmasked intensities in
the current frame before conversion to the display precision. Log display uses only strictly positive
intensities. The other automatic rules can use a strided sample on large frames.

**Find min and max across frames…** scans the detector images with the same summation, corrections,
normalization and masks as the individual images and takes both extrema over all finite valid pixels,
without subsampling or log conversion. The range is applied to linear intensity.

**Pixel maxima and rates…** uses the same scan. For image i, M_i is the largest valid corrected pixel and
M_i / t_i its rate, with t_i the header exposure in seconds summed over the contributing frames. A rate needs a
positive exposure, an explicit unit for a NeXus exposure and no active normalization; a row without a rate gives
the reason, and then no group ranking is made. `pixel_maxima.csv` records sources, 1-based frames, settings,
extrema and rates. Its `detector_*` columns describe the input on its finite detector-valid pixels before analysis
(excluded positions, negative values, whether the image is a sum, the stored type); `analysis_valid`, `minimum` and
`maximum` use the valid pixels after analysis masks and corrections. `pixels_sha256` is a digest of the processed
image (shape, valid mask and selected values), not of the file. Analysis records mark a NeXus exposure without unit
(`exposure_unit = assumed_seconds_no_unit`) or a count of exposure entries that differs from the source frames
(`exposure_count_mismatch`); detector pictures and curve headers flag the same conditions.

For batch pictures, fixed limits of a view apply to every frame of the file list. The batch record gives the
intensity limits and, in `pictures.detector_pixels_outside_limits`, the number of valid detector pixels below and
above the range in each frame (in log display, positive intensities only).

An NXcanSAS export (`<stem>_nxcansas.h5`, NeXus definition NXcanSAS 1.1; Batch Export `nxcansas/`, the command
line `curves_nxcansas.h5`) carries the same record, with the key `curve` (key, title, x label and region of that
curve) added, as the JSON `data` of an NXnote `gimap_record` in each entry's SASprocess. Each SASentry holds one
curve against q: `Q` in 1/angstrom exactly as reduced (a horizontal cut keeps its signed q_y; the entry's `title`
says which q), `I` in `1/cm` for absolute intensity and `arbitrary` otherwise, `Idev` = statistical σ in the same
units, and `mask` (1 where Q or I is not finite). SASinstrument holds the wavelength (`incident_wavelength`,
angstrom), the sample–detector distance (`SDD`, m) and the pixel size; SASsample `pitch` (degree) is αi, the
rotation about the horizontal axis normal to the beam in NeXus axes. Curves against χ or 2θ are not written, since
Q of NXcanSAS is a momentum transfer. Fitting's fits (Save ▸ Data and Fit, an In-situ series' Fits as NXcanSAS)
write the points fitted and the model at their Q as two entries each; the SASentry attribute `gimap_role` says
`data` or `model` (NeXus allows such an extra attribute, and other readers ignore it). Opened again, such a file
offers its measured curves only (older files mark the two entries by the ends of their titles, ": the points
fitted" and ": the model").

Implementation: `src/gimap/features/analyze/application/export_record.py`, `src/gimap/features/analyze/infrastructure/adapters/csv_export.py`;
NXcanSAS: `src/gimap/shared/nxcansas.py`, `src/gimap/features/analyze/application/nxcansas_export.py`.

For batches with per-folder settings, including a single folder with a calibration choice,
`frame_conditions` in `<batch>_batch.json` lists each successful
output frame, its source file and index, detector distance in mm, applied incidence in degrees, nominal source
and the calibration path and SHA-256 when available. A folder entry overrides the frame header
and profile for that run.

For grazing incidence, `geometry_resolution.incidence_preview` is true if the reduction used 0° for
an unknown α_i. A zero supplied by the user or recorded in the header does not set this flag.
`incidence_carried_from_folder` names the folder an α_i entered by hand was entered for, when a frame of another
folder used it before it was kept there. `geometry_status` is `unverified` when the geometry comes from a
calibration with too little ring support (section 3.4).

`geometry_resolution.calibration_origin` says who picked the calibration: `opened_with_frames` (a `.poni` opened or
dropped together with the frames), `chosen` (**Load .poni…**, a chosen instrument profile or settings file, a
calibration named in the notes, on the command line or with **Choose calibration…**, a geometry entered or calibrated
by hand) or `automatic_search` (a `.poni` beside the frame, or a calibration the automatic analysis found); `null`
without a calibration. When the frame header states a detector distance more than 5 % from the calibration in use,
`header_distance_review` holds both distances (`header_mm`, `used_mm`), `percent_apart` and the decision:
`calibration kept` after **Keep Calibration** in the Geometry step, `not reviewed` otherwise. The decision holds for
the session, for frames of the same data folder with the same calibration (the `.poni` by path and SHA-256, otherwise
the instrument profile by name and source) and the same header distance; the distance used is not changed.

When two sources of a batch would give files of the same name, `source_suffixes` in `<batch>_batch.json` lists the
suffix each of them got (the shortest part of its folder path that tells them apart, or a number); every other
source keeps its name.

### 14.3 Header lines of the text tables

A provisional 0° adds `PREVIEW: incidence unknown, 0 deg assumed` to `# geometry:`, an unverified calibration
`geometry: unverified`, and an α_i carried over from another folder `alpha_i carried over from <folder> (not
confirmed)`. With refraction in the film, `# geometry:` gives `q_z refracted, alpha_c <value> deg` and, in
parentheses, where α_c came from (entered, read from a settings file, computed from a formula or a mixture).

Text tables begin with `#` lines, so that `numpy.loadtxt`, Origin and spreadsheet programs skip them. They are
UTF-8 without a byte-order mark; GIMaP's own symbols are written in ASCII (`1/A`, `deg`).

- Curve CSV `<stem>_<curve>.csv`: a title line `# GIMaP Analyze export (q in 1/A, angles in deg)`, then
  `# source:` (the path as it is), `# frame:`, `# sum of …` when frames were summed, `# files:` when the frame was read
  from several files, the record lines of section 14.10 (`# GIMaP v… (Analyze); settings and decisions in
  <stem>_analysis.json`, one `# input: <file> sha256 <digest>` per input file, `# geometry:`), `# curve:` and
  `# region:` (JSON; its `rows` and `columns` are pixel edges, the first included and the last not), with
  `# pixels:` under it counting those rows and columns with both ends included. The fit input, the q map and the cake
  carry the same record lines. Where a curve has gaps, its
  CSV and fit input add `# no points between`.
- Fit input `<stem>_fit_input.dat` (q in Å⁻¹, the curve Fitting reads): the title
  `# GIMaP Analyze fit input (q in 1/A)`, the source, frame and curve lines, `# observation:` (JSON) and
  `# columns:`. The observation says how the points were measured: `source` (`native_detector_columns` for
  GISAXS, `radial_bins` for GIWAXS or transmission), `measurement` (`giwaxs` or `transmission` for radial curves), `file_format`, `intensity_unit` (`counts_per_pixel` by default, cm⁻¹ for absolute intensity), `counting_model_valid`
  (whether σ may be taken from Poisson statistics: true for photon counts in the sense of section 6.4, without
  GIWAXS intensity corrections or a reference-peak normalisation; when false, `counting_model_why_not` gives the
  first reason), `threshold_enabled` (a value range was set), `gap_guard_px` (for a combined frame, the guard of
  each frame before combining), `summed_frames`, for GISAXS the halves a fit should take when they were chosen and
  `alpha_i_deg` (the αi the q of the cut were computed with; Fitting's In-situ series fits the frames of the
  model's αi only), `wavelength_nm`, `cut` = `horizontal` and `alpha_f_deg` (the exit angle of the band's centre row
  on the beam-centre column; Fitting takes αi, αf and λ as Model's cut geometry, and an In-situ series fits each
  frame at its own αf, section 11.17), `background_subtracted` (a background
  frame was subtracted; Fitting then starts without the beam tail, section 9.6), and for a frame of a multi-frame source `frame_index` (0-based) and `frame_count`. The file is written under a temporary name
  and renamed when complete.
- q-map and cake CSV: a title line saying what the cells hold (mean intensity per cell, blank = no pixel), the
  source and frame lines and a line naming the row and column axes.

An example with an invented file name:

```text
# GIMaP Analyze fit input (q in 1/A)
# source: D:/example/film_A_00042.cbf
# frame: 1 of 1 (index 0)
# curve: Horizontal cut I(qy)
# observation: {"counting_model_valid": true, "file_format": "cbf", "gap_guard_px": 1, "intensity_unit": "counts_per_pixel", "source": "native_detector_columns", "summed_frames": 1, "threshold_enabled": false}
# columns: qy (1/A)  I  sigma  pixels
```

Frames are counted from 1 where a person reads them and by their 0-based index in file names; the `# frame:` line
gives both. A header line names at most 12 files; the JSON record names all.

Implementation: `src/gimap/features/analyze/infrastructure/adapters/csv_export.py`.

### 14.4 Pixels left out

`bad_pixels_left_out` gives, per frame, the numbers of hot pixels, dead pixels (counting detectors only) and pixels
on defective detector lines that were excluded automatically (the rules are in section 4.4). `module_gaps_left_out` gives
the detector and the number of module-gap pixels stored as 0 that the reader left out (section 4.1). `drawn_mask_pixels` is the number of pixels of the user's mask, and `pixels_filled_from_mirror` the
number of pixels filled from the mirror image. A value `null` means that the step was off. The reproduction
recipe stores both the user mask (`mask`) and the final excluded pixels (`excluded_pixels`). Each bitmap gives its
shape and alternating run lengths in row-major order, starting with zeros. Lengths are unsigned 64-bit
little-endian integers, compressed with zlib and encoded in Base64. SHA-256 covers one byte per pixel, 0 or 1,
before compression. Replay restores the user mask and checks the final excluded pixels after preprocessing.

### 14.5 Version of the software

The release version is written in one place, `src/gimap/shared/version.py`; `SOFTWARE` is `GIMaP v` followed by that
version (`GIMaP v0.2.0` for this release). These records name the release that wrote them, under the key
`software_version` with the value `SOFTWARE` (section 14.9 lists those that do not):

| Record | Where the release is | Other key that names the program |
|---|---|---|
| Analyze `<stem>_analysis.json` (also `curves/` of a Batch Export, the AI's exports), settings file `analyze_settings.json`, series map and its tables' `.json` | `software_version` | `software`: `GIMaP Analyze 1`, the name of the record format, not the release |
| Analyze stages table `.json`; Compare `compare_series.json` / `compare_frames.json` | `software_version` | `software`: `GIMaP` |
| Batch Export and Send Series to Fitting: `<batch>_batch.json`; `README.txt` | `software_version`; the line `Written by GIMaP v…` | — |
| Analyze series exports (`#` header lines of the tables) | the line `# software_version: GIMaP v…` | `# software: GIMaP Analyze 1` |
| Fitting `<curve>_fit.json` (also after Predict), series table `series_fit.json` | `software_version` | `series_fit.json`: `software`, the same value |
| Geometry Calibration export `<image>.gimap-calibration.json` | `software_version` | — |
| XRR record, SEM `sem_analysis.json`, the first line of 2D Prediction's `run.jsonl` | `software_version` | — |
| 2D Prediction `states.csv` | the line `# Software: GIMaP v…` | — |
| Format Converter: the record of every frame (`conversion_metadata.json`, the JSON per frame, the header of a converted CBF, EDF or HDF5 frame), `conversion_report.json` | `software_version` | — |
| `tools/gimap_agent.py`: `report.json` of every frame, `summary.json`; its CSV tables (section 14.10) | `software_version`; the first `#` line `# GIMaP v… (command line)` | — |

Records written before this release have no `software_version`; their other keys are unchanged. The curve tables
of Analyze and Batch Export name only `GIMaP Analyze 1` in their `#` lines: the `_analysis.json` or batch record
beside them names the release.

### 14.6 Records of the tool windows and Labs

In an AI report, the frame number in the results status is one-based. For sums it identifies
the first frame. The count includes that frame. Changing the frame, sum, geometry or radial
binning during a run discards prior peak searches and derived tables. A new search is required.
The ring orientation calculation records its selected azimuthal integration window. Changing
that window alone leaves the radial peak search valid.

In a saved AI report with a model submission, `results.report_evidence` lists result types
marked done or partial without matching tool output (`unsupported`) and requested types with
neither an entry nor output (`missing`). Paragraphs of the narrative that cannot be matched to a result
computed in this run stay in the report, shown in grey with the note "Not checked against this run's results" (marked †).
Only when the run computed no results at all is the narrative removed from `results.report`, and
`model_text_withheld` says so.
When available, `results.gisaxs` records the GISAXS calculations to 15 significant digits.

| Tool | Record | What it holds |
|---|---|---|
| XRR Series Extractor | `<name>.json` beside `<name>_xrr.csv` (`gimap-xrr-curve-record`, version 1) | `software_version`; `center_convention`; the column definitions with units; θ first and last; `source_layout` (every file read, the reader's warnings); `series` (source, kind, pattern, angle mode, start and step or motor path, per-source units and assumptions in `angle_sources`, original readings in `motor_values`); `geometry` (distance, E, λ, pixel sizes, beam centre, direction, pixel convention, the source of each value, and the calibration used); `extraction` (radius, aggregation); `formulas` (13.1), (13.3) and (13.6) as text |
| SEM Particle Analysis | `sem_analysis.json` (schema 1); the same source, settings and comparison as one JSON `#` line at the top of `sem_particles.csv` and `sem_distribution.csv` | `software_version`; source path, SHA-256 and size; grey conversion; scale and calibration source (13.2); ROI; method and every setting; threshold and its method; radius, perimeter and centroid definitions; counts; for StarDist the library versions, Python, normalisation (13.16), scale, tiles, thresholds, model configuration, score range and the SHA-256 and size of every model file; for existing labels the SHA-256 of the label file; the comparison settings, normalisation and rebinning rules, the prediction's source and arrays; plot settings; the list of files |
| 2D Prediction | `run.jsonl` (`gimap.spray-run/1`) and `states.csv` | section 14.11 |
| Format Converter | `conversion_metadata.json` (or one JSON per frame), `conversion_report.json`, header `GIMaP_metadata` | `software_version` (in each frame's record and in the report); the reader's metadata of each frame, source, frame number, output name, shape, type and `data_mode`, plus `output_dataset` for merges and `written_dtype` and `tiff_readback` for TIFF; `pixel_values` (stored and written type, number of pixels without data, how they were written, the rule (4.1)); frames written and failed; in HDF5 the `pixel_mask` |

Implementation: `src/gimap/features/xrr/application/export_record.py`, `src/gimap/features/sem/infrastructure/exporter.py`,
`src/gimap/features/prediction/application/record.py`,
`src/gimap/features/format_converter/infrastructure/adapters/local_files.py`.

### 14.7 Checksums

In a project, `fitting.single.curve.sha256` identifies the bytes of the source file at loading,
even before the first fit. A table with several curves has one file checksum. The selected columns
are recorded separately. When a project is opened and the file's checksum differs from the recorded one, a
notice names the changed file once and the curve is read as it is now; the saved fitting range and left-out points,
which belong to the old points, are not applied, and the saved results are shown as stale. A project without a
recorded checksum loads without a notice.

Refitting from an exported single-curve record adds `parent_fit_record` to the new fit JSON.
It names the original record and the SHA-256 of its bytes at opening. If replay uses a copy of a
missing input beside the record, `comparison.json` lists its actual path and verified digest in
`relocated_inputs`.

SHA-256 digests identify files whose content matters:

- SEM: the source image, a label image and a CSV source; every StarDist model file, before and after the run
  (a change refuses the result).
- Geometry Calibration: the calibrant image (`image_sha256`).
- Desktop automatic analysis: the PONI or calibration JSON it used. Detector shape, geometry and SHA-256 come
  from one read of the file, so the digest is that of the bytes read (`poni_reference`, for either file type).
- Analyze: every input file of an export, by file name (`input_sha256` of `<stem>_analysis.json`: the source, its
  module or data files, summed frames, recorded correction files and linked PONI if available).
- Command line (`tools/gimap_agent.py`): the frame's files, the calibration file and a mask or background file
  when one was used, each with its path, size and SHA-256 (`inputs` of `report.json`); the same digests of the
  reduction inputs in the `#` lines of every CSV. A model fit includes the SHA-256 of the network's weights
  (`gisaxs.fit.method.network.sha256`; section 14.10).
- 2D Prediction: every frame it analysed, the mask, and the network, which is used only when its file has the
  SHA-256 its record gives (section 14.11).

### 14.8 Seeds and deterministic runs

Where an algorithm draws random numbers, the seed is fixed, so the same input and settings give the same result:

| Where | Seed | Use |
|---|---|---|
| Fitting, global search | 1729 | Latin-hypercube start population and differential evolution |
| Predict parameters (Fit step, 1D Predict window, the GISAXS automatic analysis) | 0 | the network's samples, the local posterior and the search of the ranges (numpy generators) |
| Fitting, manual refinement | `random_seed`, default 1729 | Latin-hypercube population and differential evolution, or Sobol candidates |
| Fitting, AI fitting profile | `random_seed`, default 123 (can be set in the AI settings) | passed to the research code in its subprocess |
| Geometry Calibration, centre estimate | 0 | random pairs of gradient pixels |
| Run Automatic Analysis, Hermans orientation factor | 0 (default) | Monte Carlo error of f |
| 2D Prediction | 1 | the random starting states of a fit, and the states drawn to rank the incidence angles (section 13.4) |
| 2D Prediction, the example run | 733 | its counting noise |

StarDist inference and the network of 2D Prediction draw no random numbers in GIMaP. The seeds are part of the code
or of the saved settings. Research run records state their seed policy; not every runtime exposes a controllable seed.

The 1D Predict request and summary also record the SHA-256 of the network's record, which names the SHA-256 of the
weights, checked when they are loaded. The request keeps the normalised options and states the seed policy:
Predict parameters uses a fixed seed (0), so a run with the same curve, settings and network on the same computer
repeats to the last digits, on any number of threads. Those digits can depend on where the arrays lie in memory:
NumPy's own complex product rounds its last digit so on arm64, and its vectorised sums can on x86-64 too. The
model's complex products and squared moduli are therefore formed from real products in a fixed order. On a cut with
nearly equal solutions (the public GALAXI cut) a remaining difference in the last digit can still change which
solution comes first; **Reproduce from Record…** then reports the fit section as different, and the solutions are
compared by their values and errors rather than bit for bit.

### 14.9 What the records do not yet contain

Keep the following information separately when you need it.

- Fitting model files and masks/cuts settings name no release. Sputter, AI assistant, command-line and 1D Predict
  run records name it (`software_version`); older records may lack it.
- 2D Prediction's record has no hash of the spray log, of the `.poni` (it holds every value of the geometry) or of
  the frames' side files (it holds the angle and monitors read from them).
- The XRR record does not name the companion NeXus file from which a CBF series took its energy.
- The SEM record holds no summary statistics, because none are computed (section 13.2).
- The uint16 modes of the Format Converter write pixels without data as 65535; outside HDF5, which marks them in
  its `pixel_mask`, they read back as valid values (section 13.3).
- Older Analyze and Fitting records may lack the inputs and settings for replay. See User Manual §12.
- `<stem>_analysis.json` gives its time of creation in UTC (`created`), as the XRR and SEM records do; 2D
  Prediction gives its times in seconds since 1970-01-01 (UTC).

### 14.10 The record of a run without the window

`tools/gimap_agent.py auto` (and `run_standard_pipeline` of its MCP server, when it is given a folder) writes one
folder per frame and a summary of the batch. The record of a frame is `report.json`; it uses the keys of the
window's records:

| Group | Keys of `report.json` |
|---|---|
| Program and time | `software_version` (the release, section 14.5); `created` (UTC, ISO 8601, to the second; one time for every report of a batch and its `summary.json`) |
| Options | `options`: every option of the command line under its own name, as it was given (`frames`: the arguments before patterns and folders were expanded; `calibration`, `mask`, `flat_field`, `incidence_deg`, `technique`, `no_fit` …; `notes` and `notes_file`), and `notes_text`: the notes the analysis read. `null` when the files were written through MCP or `call` |
| Inputs | `inputs.frame`: every file the frame was read from (module files, a master with its data files) and every frame summed with it; `inputs.calibration`: the `.poni`, calibration `.json` or image of a standard the geometry was taken from (a saved profile can supply the original PONI or calibration JSON reference recorded at load time, otherwise `null` if no file can be identified); `inputs.mask`, `inputs.background` and `inputs.flat_field`: the mask, the background and the flat-field file when one was used, else `null` (the flat field is also named among the Decisions, with the pixels it left out, section 4.10). Each file is `{"file": name, "path": the path as given, "bytes": size, "sha256": SHA-256}` |
| Mask | `mask`: `applied` (true or false), `file` (as above), `kind` (a mask image whose non-zero pixels are left out, or a GIMaP masks file with its number of drawn shapes), `masked_pixels`, and `bad_pixels_left_out` (section 14.4): the pixels found automatically are counted apart from the mask. `report.md` says the same under **Mask**, also when no mask was applied |
| Analyze's record | `analysis_record`: the record of section 14.2 for the frame as it was reduced (geometry, corrections, error model, binning, markers, `input_sha256`), without `files` |
| Structural replay | A completed run has a top-level `reproduction` recipe with the source commit, numerical environment, SHA-256 file references (including a supplied notes file), initial Analyze settings, pipeline options, phase definitions and CIF hashes, and measured and applied incidence and roll. `reproduction.settings` describes the state before the run and may contain an earlier profile. For the applied calibration check `inputs.calibration` and `geometry`. A Predict fit records the hashes of its weights and network manifest, composition choices, sampling settings and seed. |
| Results | the decisions with their reasons (`decisions`), the open questions (`needs_attention`), the steps, the peaks and rings (GIWAXS) or `gisaxs` (cuts, symmetry axis, halves, length scale, fit), `tables` and `folder` (the frame's folder, relative to the summary); in `summary.json` each frame also has `outputs` (the files written) |
| Model fit | `gisaxs.fit.method`: `name` (`Predict parameters`), `network` (`name`, for example `flow_v1`, and `sha256`: the SHA-256 of the weights file, the value the network's record names and the loader checks) and `seed` (0, section 14.8). `gisaxs.fit.solutions` holds every solution with its model, parameters, probability, χ²ᵣ (`chi2`, with `points`: `fitted`, `given`, `below_window`, `unusable`), `flags`, `warnings` and `more_warnings` (the flags as sentences: of the particles and the solution, and of background, beam tail and resolution) and `intervals` (median, 68 % and 95 % limits; the texts print the refined value with the 68 % limits); `fitted_points` repeats the points of the fit; `curve`, `points` and `q_range_inv_angstrom` say what was fitted, `data` holds the fitted points; `substrate_level` and `sphere_model` record the approximation used; `shape` (`sphere`, `vertical_cylinder`) the particle shape the person gave, when given. When both angles are known, `cut_qz` holds the vacuum `q_z_inv_nm`, `q_z_minus_inv_nm` (k(sin α_i − sin α_f), where the exit-reflected path of spheres is evaluated) and their inputs `alpha_i_deg`, `alpha_f_deg` and `wavelength_A`. Level 3 (`two paths (direct + exit-reflected)`) also records `grazing` (angles and wavelength in nm); level 4 records `substrate` (material or optical constants and any layers) and `grazing`. A record fitted at level 2 (`Born term at the cut's q_z`) used `q_z_inv_nm` alone. When the file optics cannot be used, `substrate_metadata_warning` and the Decisions entry explain why. At level 1 (`effective interface (q_z = 0)`), `cut_qz` is `null`. Section 9.13 explains the q_z·R flags |

- `gimap reproduce report.json --out check` measures the original frames again and compares the reduction columns,
  the measured angles and the structural sections of the report: for GIWAXS the assignments, orientation verdicts,
  fitted parameters and unit cells; for GISAXS the fitted solutions with their evidence probabilities or BIC
  weights. Run times and relocated file paths are not compared. `comparison.json` gives a digest per section, and
  `reproduced_report.json` holds the values.
- `summary.json` is one object: `software_version`, `created`, `options`, `arguments` (one sentence per pattern or
  folder among the arguments: how many files it stood for) and `frames`, the list of the frame reports without
  `tables`, `analysis_record` and `options`. A `summary.json` written before 0.2.0 is that list alone;
  `tools/eval_giwaxs_agent.py --from` reads both.
- Every CSV (`radial.csv`, `horizontal.csv` …, `fit_curve.csv`, `fit_solutions.csv`) is ASCII in its header (one
  spelling of the units in the column names: `qy (A^-1), I, sigma`, `q (A^-1), I, sigma, I_fit`, `chi (deg)`) and
  begins with the same `#` lines: `# GIMaP v… (command line); settings and decisions in report.json`, one
  `# input: <file> sha256 <digest>` line per input file, `# frame:` and `# geometry:` (distance, direct beam,
  wavelength, α_i, detector tilt, and α_c when q_z is refracted), then `# user mask:` when it leaves pixels out
  (`# mask traced in the frame:` when it holds only traced shadows; its pixels and share of the detector, and each
  edit after the last Clear in short: the mask image by name, a beam stop or a shadow at the edge traced in the frame,
  each q annulus with its limits, each value rule with its level, grow and shrink with their radius, invert, eraser,
  the number of regions drawn and of drawn regions restored) and `# bad pixels left out:` (hot, dead, in defective
  lines) when there are any.
  `fit_solutions.csv` then says what the table is
  and the units of its columns. One function writes these lines for the command line and for the files Analyze
  exports in the window (`export_record.provenance_lines`; there the first line reads `(Analyze)`).
  Read through all initial `#` lines. The number of input files can vary even for a single frame.
- `geometry` holds the values q was computed with, to 15 significant digits; `report.md` rounds them for reading.
  `geometry.calibration_origin` names who picked the calibration (as in section 14.2: `opened_with_frames`,
  `chosen`, `automatic_search`); `geometry.header_distance_kept` is true when the calibration was kept against the
  header's detector distance in Analyze (the run then records that decision instead of asking about the distance). For GISAXS its `beam_center_px[0]` is
  the symmetry axis the run moved the centre to. `calibration` and `tables.geometry_used` hold the calibration as
  it was read and first applied, before that refinement (`gisaxs.symmetry` has both: `initial_x_px`, `x_px`, and
  `not_applied` when the axis was too far to be used). `geometry.critical_angle_deg` is `null` when no critical
  angle was given (q is kinematic). `tables` keeps the tools' answers as the
  AI saw them (four significant digits), except `geometry_used`. Every crystallite size names its unit:
  `tables.crystallite_sizes[].size_A`, `size_err_A`, `size_nm`, `size_err_nm`, beside `peaks[].size_nm` and `peaks[].size_err_nm`.
- `report.md` has a section **Record**: the release, each input file with its SHA-256, the calibration file with
  its path and SHA-256, the instrument profile with its source (a profile a tool made from a file names the file's
  full path in brackets), the corrections and the error model. The window's **Save Report…** attaches the same keys
  (`software_version`, `created`, `inputs`, `mask`, `analysis_record`; `options` is `null` there) and writes the
  same section into its web page and Markdown.
- Each frame has its own folder, named by the frame. Frames of the same name in different folders get the nearest
  folder name that tells them apart (`<name>_<folder>`), else a number. An output folder that already holds a
  summary is refused; `--overwrite` first removes the frame folders the earlier `summary.json` lists, nothing else.
- Two runs on the same input with the same options give the same files byte for byte, except `created` and the
  durations (`seconds`) in the JSON records. For that reason an instrument profile the run made itself is recorded
  without its time of update.

Implementation: `src/gimap/app/headless_record.py`, `src/gimap/features/assistant/application/run_record.py`,
`src/gimap/app/headless_inputs.py`,
`src/gimap/shared/file_digest.py`, `src/gimap/features/assistant/application/gisaxs_export.py`.

### 14.11 The record of a spray run

With recording enabled, 2D Prediction writes a folder `2d_prediction_<date>_<time>/` for each analysis (User Manual, section 11.1). In
`run.jsonl` each line is one JSON object, written when it happens (`gimap.spray-run/1`). States are counted from 1 as
on the page; lengths are in nm, angles in degrees and times in seconds since 1970-01-01 (UTC).

| `type` | What the line holds |
|---|---|
| `run` (first line) | `software_version`, `source_commit`; the folder, the detector and the frame size, `processing_mode` (`live` or `finished`), `bare_frame_count` (the number of initial frames set aside before selecting up to 80 references); `geometry` (the name of the `.poni` or the profile, every value, the energy); `model` (family, version, substrate, the least model error and its limit, and every parameter with its range, scale and unit); `network` (name, SHA-256, energy, angles) or `null`; `settings` (with the SHA-256 of the mask, and, on a CNF film, `dry_film`: its cellulose share and thickness, and which of them were entered); the spray log and its pulses; whether the substrate was measured or modelled, and every frame it was measured with; the pixels left out at each angle, by reason |
| `state` | `frame`: file name, SHA-256, α_i and where it comes from, exposure, end of the exposure and the monitors of its side file; `frames` (every frame of the state) and their `angles_deg`; the number of the last pulse and the time since it; `excess` (the share above the substrate); with a network `network_estimate` and, in a run in progress, `latency_s` (from the end of the exposure to the estimate) |
| `fit` | the angles used; `estimate`; ln κ of each frame; `misfit`, `model_error` (13.41), `indication_only`; `start` (where the fit began); the number of other solutions; whether the substrate was modelled; its duration |
| `fit_failed` | the reason |
| `advice` | the ranked angles with their gain in bits (mean, lowest, highest) and the parameters they narrow; what it is based on (`fit` or `network`), the exposure assumed and the time it took |
| `decision` | the angle chosen, the one recommended, and when |
| `pulses` | all pulses, when the spray log has grown |
| `relocated` | final line of a partial record when the destination changed during analysis. Use the record at the new location for the full history |
| `end` | `analysis_status` (finished, stopped or failed), `interrupted_lanes` (frames, fits or angles), total frames, bare frames, frames analysed, remaining, passed over or unreadable, and the number of fits |

For reference and sample frames, `end_time` is the exposure end in Unix seconds.
`end_time_source` gives the selected clock (`file_time` for the file modification time, `timestamp`
for the header, null if unavailable). The reference list subtracts the first logged pulse from each
end, including negative offsets before that pulse. These offsets differ from time since the most
recent pulse in a sample state. If the clocks cannot be matched, the list omits the offsets.

Each state lists its
`images` by angle, newest angle first. Each group records every source frame and its SHA-256,
`exposure_source` (`metadata` or `assumed_1s`), the total `exposure_s` (null if any duration was assumed),
the duration used (`used_exposure_s`), the assumed frame count and the span between exposure ends.
In `states.csv`, `image_frame_count`, `image_exposure_s` (blank if unknown), `image_assumed_frames`
and `image_end_span_s` describe the newest angle only.

The same counts and status appear in the table header. A table saved during analysis says `in_progress`.
After substrate preparation, `frames = bare_frame_count + analysed + remaining + passed_over + not_readable`.
A frame in progress counts as remaining. A fit may be interrupted with zero frames remaining.
`processing_mode` gives the acquisition mode only (`live` while frames arrive, `finished` for a complete folder); whether the analysis finished is the status above.

If the first pulse cannot be placed between available frames, the `run` or `pulses` entry includes
`pulse_timing`. It gives the first exposure end time, the frame count and how many frames ended at or
before the first pulse. The status distinguishes missing times, no frame before or after the pulse, and
waiting for a frame in a live run. A manual bare-frame count does not shift these times.
Frames are ordered by the numbers in their file names. A frame whose end, known only to the whole second t, has the
first pulse in [t, t + 1 s) may have been sprayed and is not taken for the reference; the frames before it are. With
such frames and reference frames before them, `pulse_timing` has the status `same_second_not_bare` and
`frames_before_first_pulse` counts the reference frames. With no reference frame left the status is
`unresolved_second` and `frames_before_first_pulse` is 0; the field `bare_source` is then `manual` for a supplied
count and `unresolved` otherwise.

An estimate holds for every parameter its value, the 68 % limits, z and its σ (section 13.4), whether it is
determined (its interval covers less than 40 % of its range) and whether it is at the end of its range. `states.csv`
has one row per state: the fit's values, or the network's where it was not fitted (`source`). Its `#` lines name the
release, the folder and the substrate.

The random starts and draws have fixed seeds (section 14.8). A finished run analysed again with the same frames,
settings, network and kind of computer gives the same values, unless states were fitted on request. In a run in
progress, the frames analysed and the fits depend on the timing; `frames` says what each state was made of. The
record does not hold the frames on the cells or the model's patterns: both are computed again from the frames.

Implementation: `src/gimap/features/prediction/application/record.py`,
`src/gimap/features/prediction/application/record_keeper.py`,
`src/gimap/features/prediction/infrastructure/run_files.py`.

### 14.12 The Methods paragraph

**Copy Methods Text** (Analyze, Export step), `<stem>_methods.txt` of Export Curves, the `README.txt` of Batch Export
(first frame; with a window fitted in every frame, also the window's paragraph below, with the frames, where each
started, the failures and a constant time step) and the *Methods* section of the automatic analysis's report give one paragraph made from the frame's
record (14.2) alone. Each sentence states one item of the record, in this order: the measurement (technique, detector
and pixel size, λ with E = hc/λ, hc = 12.398 keV·Å, the distance, α_i), a detector tilt or sample roll of 0.01° or
more, a beam centre set for the analysis (by hand, by the symmetry of a cut or by Run Automatic Analysis) more than
0.05 px from the instrument profile's and different from it at 0.1 px, with both, the frames summed and the exposure, the dark and background frames and the flat field, the pixels left out
(hot, dead, defective lines, module gaps, a value range, the shadow of the beam stop traced by Find beam stop, a
shadow at the edge of the detector, and the user mask's own edits: a mask image, each q annulus with its limits, each
value rule with its level, and the number of regions drawn; the general phrase *the regions of a user-defined mask*
when an edit restores, grows, shrinks or inverts pixels; only the edits after the last Clear, which also removes a mask
image; nothing when the mask leaves no pixel out; file names are not written) with the pixels and share of the
detector the mask covered (*the user mask*, or *the mask traced in the frame* when it holds only traced shadows), and
a mirror fill, the intensity corrections
(5.1–5.4), refraction (2.6), the reduction (bins and q range of I(q), and how many bins hold measured pixels when some do not; the χ of the sectors and the χ and q range of each region,
named by these ranges and not by their names; the q box; for GISAXS the q range of each cut), for GISAXS how the
thickness and the in-plane structure of Results were read when they were (the fringe extrema, their α_f window and the
α_c or α_c range, 8.8; the ratios indexed and the structure, 8.4; the rod above every ring when one was found,
or the rings indexed in |q| with the film's α_c, 8.4; `numbers_without_model` of the record, not their values), the normalisation and its unit (4.12), the error model (14.2) and the release that wrote the record.

- An item the record does not hold gives no sentence; nothing is estimated or assumed in its place. A record with an
  incidence preview says that α_i was not known and q_z is not to be used.
- After α_i comes where it came from, when the record holds the frame's own estimate (`incidence_measurement`, 2.3)
  with a standard error and the features it rests on (the specular reflection, the sample horizon, the Yoneda band;
  the band alone, with the material whose critical angle it was read at, since the estimate holds only for it):
  an angle taken from the frame — by the automatic analysis, or entered with Review αi ▸ Use frame αi — is said as
  measured on the frame from those features, with its ±, and, when it replaced a nominal angle, with that angle;
  a nominal angle kept is followed by the frame's estimate, said to agree with it when the two lie within three
  standard errors and otherwise to differ, q_z depending on which angle is right. Without a frame estimate nothing
  is said.
- For GIWAXS the solid-angle and polarisation corrections left off are said, with their spread over the curves'
  q range when the record has it (5.1a): as a percentage below 100 %, from 100 % on as a factor 1 + s, as on the
  screen. Without α_c and with 0 < α_i < 2 α_c,max (2.6) the paragraph says that q_z is the one in vacuum. With α_c it
  says where α_c came from when the record knows (2.6): a composition and density, the crystal's composition and
  density, the Yoneda band, tabulated constants, or the program's starting value.
- After the tilt and roll comes how the geometry was calibrated, when the instrument profile holds a fitted
  calibration (`geometry_calibration`, 3.5) and the frame has its distance, wavelength, beam centre and tilt (a centre
  moved by hand afterwards is not the calibration's): the standard and the number of rings, the ring-point RMS, the
  distance with its 1σ, the 1σ of the beam centre with how it was found, σ_L/L as the most the statistical uncertainty
  of the distance adds to the relative error of a d-spacing (3.5), the tilt angles rot1 and rot2 with their 1σ when
  the tilt was fitted, the line check (the number of lines, the largest and mean |Δq/q|, 3.4) as the systematic
  uncertainty this calibration gives absolute q values and d-spacings within the q range of those lines (the sample's
  position and the peak shape add to it), and where the energy came from with the remark that it was not fitted (at
  small angles the rings fix only the product of distance and wavelength, 3.3). A manual or unverified geometry gives
  no such sentence; a fitted one without 1σ gives the standard, the rings, the line check and the energy remark only.
  Without a fitted calibration in use, a distance or beam centre that the instrument profile took from the file
  header, left as a placeholder or that was typed by hand is said so while the frame still has it: *… taken from the
  file header and not checked against a calibration standard*, *… a placeholder, not measured: the q values are not to
  be used*, or *… entered by hand, not refined on a calibration standard in GIMaP*. The wavelength of such a profile is said the
  same way while the frame still has it: *The wavelength was entered by hand.* or *… taken from the file header.* A
  value read from a .poni file gives no sentence: it comes from a calibration made elsewhere.
- File names, folders and instrument-profile names are never written, nor the calibration image's name; they remain
  in the record and in the `#` lines (14.3). The beamline and the sample are not in the record and are not said.
- Numbers have fixed digits: λ to 6 significant digits, E to 0.01 keV, the distance to 0.1 mm, angles and q to 3–4
  significant digits. The same record gives the same paragraph.
- The sentences are English templates; the Chinese paragraph uses the same templates translated, with the same
  numbers.

Implementation: `src/gimap/shared/methods_text.py`, `src/gimap/features/analyze/presentation/bindings/methods_copy.py`.

**Fitting.** **Copy Methods Text** in Fitting's Results step, and `<name>_methods.txt` of Save Curve and Parameters…,
give a Methods and a Results paragraph from the last Refine or Search of the curve on screen, built in the same way
(English templates, a fixed order, fixed digits). The Methods paragraph states the points and |q| range fitted (which
halves of a cut, and the points left out by hand), the model (each population's shape, size distribution and structure
factor with LMA or DA, 9.2–9.5; the background, beam-tail and diffuse terms that are in the model), the scattering
geometry (q_z = 0, 9.10; the Born or two-path terms; the four-term DWBA on the substrate with α_i, α_f and λ, 9.17; a
vertical cut, 9.18), the q resolution, the objective and the method (9.7, 9.8), that the errors are the 1σ errors of
(9.25), scaled by χ²_red (by the variance of ln I − ln M for a curve without point errors) and do not include the
choice of model, the values held with their values, and the links (9.15). The Results paragraph gives each
population's free values with the error rounded to two significant digits and the value to the same place, 2R of
cylinders and H = (H/R)·R of islands with its error (9.14), χ²_red (log RMSE for a curve without point errors) with
the points and the free parameters, and when the fit has a caution of 9.8 the fact it rests on (χ²_red above 10:
the model does not describe the curve within its uncertainties, so its values are not measurements and are given
without errors, in the paragraphs of Predict parameters without intervals; residuals on one side along stretches: it misses the
curve systematically; not converged: the values are provisional). What to check before quoting follows the two
paragraphs on a line of its own, outside them. A value the fit did not take (H/R at
q_z = 0) is not said; a population whose values are all held or linked says so. Scales, background and beam-tail values are not said.

- A value the curve does not determine begins with *not determined* and gives no fitted value first: a non-finite
  error, or an error above 10 times the value (`undetermined`, 9.8); a value at an end of its range (with that end);
  the length of lying cylinders longer than 2π/q_min (9.14); H when R or H/R is at an end of its range. A determined
  length beyond 2π/q_min is given with that limit and the note that the curve shows it only through its lowest
  points.
- After a complete χ² profile of a value of the same fit (9.16), the value gives the profile instead: the value with
  the interval where Δχ² crosses 1 on both sides; a one-sided limit with its confidence (1σ, 84 % one-sided, and the
  95 % one-sided limit at Δχ² = 2.71 when it crosses that too); or *not determined* with the range of the grid when
  Δχ² stays below 1. The Methods paragraph then names the profiled value. A stopped profile is not used.
- The same fit gives the same paragraphs; no file name or folder is written.

**A solution of Predict parameters.** Before any Refine, while Model holds a solution of Predict parameters
unchanged and the points are those it was searched on, **Copy Methods Text** gives that solution's paragraphs; the
report of Run Automatic Analysis on a GISAXS cut gives those of the solution it reports, after the frame's paragraph.
The points, model, geometry and resolution sentences are those above (with, at level 3, that r was fitted because no
substrate was given); then how the solution was found (9.13): a neural network (a conditional normalising flow)
trained on simulated cuts proposed the compositions and starting values (or starting values for one population of the
shape, or for the model, the user gave), each was refined by bounded least squares against the curve, minimising χ²
with the points' σ (or the σ estimated from the scatter of ln I), the network giving the starting points, not the
values; when the reported values are those of the fit with the model error added to σ, it says so; the posterior was
sampled around the best solutions by importance sampling and the solutions compared by their evidence, or, when that
sampling did not converge, by BIC, the uncertainties then being the least-squares 1σ errors (scaled by χ²_red when it
is above 1); the values held, with their values, and the links close the paragraph. The Results
paragraph gives each population's free values as the Results table does: the refined value with its 68 % interval
(the central 68 % of the posterior extended to include the refined value; approximate when the posterior had few
effective samples), or ± the least-squares error after the BIC comparison; *not determined* for a value at an end of
its range, for one whose interval spans most of its range, and for D when σnn/D is at its upper end; χ²_red with the
points and the free parameters; the fit's verdict of 9.8 (poor, systematic, or the precision of the data; not given
when σ was estimated from the curve). It says when the solution is not the most probable one, and the shares of the
other models, and of the other solutions of the same model (other values), with at least 5 % of the weight. When the
fit misses the curve, or another model or solution has at least 20 % of the weight, what to check before quoting
follows on a line of its own (choose the model; compare the two solutions). A solution without a finite χ²_red gives
no paragraphs. The network's file, its SHA-256 and the seed are in the records, not in the paragraphs.

**In-situ series.** *Save ▸ Copy Methods Text* of a series fitted in Fitting, and the head of its series report, give
the same two paragraphs for the series: the number of curves fitted, their points (and the |q| range when one was
set), the start model as above, the range of α_f when each curve was calculated at its own cut's exit angle, where each
fit started (the result of the frame before, the start values again after a failed or unconverged fit or at each
stage, or the solution Predict parameters gave for the curve, with the one closest to the frame before when that was
chosen), a second pass backward through the series, the objective, and the errors as above (for curves with and
without point errors, both); then how many fits converged with the range of χ²_red over them (of the log RMSE when no
curve has point errors), and by their number in the series the frames whose fit misses its curve (the caution of 9.8),
those with a value not determined or at an end of its range, those not converged, failed, left when the run was
stopped, or measured at another α_i. What to check before quoting follows on a line of its own when a frame's fit
misses its curve.

Implementation: `src/gimap/features/fitting/application/fit_methods.py`,
`src/gimap/features/fitting/application/series_methods.py`,
`src/gimap/features/fitting/presentation/single/methods_copy.py`.

**Fit Peaks in a Window.** **Copy Methods Text** in the dialog gives the frame's paragraph above and a second one
from the record of the last fit (7.14), built in the same way: the window and the curve, the number and shape of the
profiles (one η for a pseudo-Voigt) on a straight-line background; the halo (a Gaussian and its least FWHM, or a
measured curve scaled, not shifted) with the background kept non-negative, the definition of Xc and what it is not
corrected for, and the two sectors when they were fitted; how the sizes were made (7.8): K, the instrumental FWHM
subtracted in quadrature and whether it was measured on a calibrant, or the footprint and instrument convolved into
the fit, or neither, in which case the sentence says that the sizes are lower bounds (at grazing incidence it also says
that the footprint was not removed), only when the fit gives a size; on a cut along q_y the lateral
coherence length, and for a peak broader than 15 % of its q that its 2π/q_y is a length scale not corrected for the
form factor, typically larger than the mean centre distance (8.4); the χ and q range the curve averages; on a cut of a q box along q_z or q_∥ the box, no coherence
lengths when the cut runs more than 15° from |q|, and the largest s / w_k when a ring's slope makes them too small; the phases the peaks were assigned to with the rule of (7.42) (by |q| alone on a χ sector); and the uncertainties
(the covariance scaled by max(1, χ²ᵣ), or by the residual variance for a curve without σ; the calibration not
included). Xc is called a one-dimensional area ratio not corrected for preferred orientation, structure or
Debye–Waller factors, with the substrate's share of H said when no bare-substrate frame was subtracted; sizes made
with an instrumental width are called apparent (coherence lengths, microstrain neglected). A footprint the fit did not keep is not said. File
names (the calibrant's, the amorphous curve's) are not written.

Implementation: `src/gimap/features/analyze/application/window_methods.py`.

**Crystal orientation.** *Copy Methods Text* in **Pole Figure** with *Crystal orientation (from phase)*, and the
**Methods** section of report.md when the automatic analysis fitted it, add a paragraph from the fit records of the
phases (§7.11): for each phase, its rings with their q, the window (±max(0.75 FWHM, 2 bins) about the fitted peak,
or the band chosen on I(q)) and the local background (varying with χ where the sectors differed); the pole density
N(χ) = I(χ) sin χ in 1° bins with the polarisation correction when it was made and the exit angles used (every one
above the horizon with film optics, else those above the threshold of §7.7), and, when **Fit up to χ** was below
90°, the |χ| up to which the fit and each ring's Hermans factor used the bins and the cutoffs 5° either side at
which it was repeated, an orientation being reported as found only when it is determined with the same planes there; the film optics (δ, β from the CIF
at λ, thick-film limit, thickness or fitted depth; χ inside the film) or that they were not available; the model
(an isotropic part and up to two Gaussian mosaic populations within the width bounds, |h|, |k|, |l| ≤ 2, the
reflection weights: |F|² from the CIF, equal per reflection without atom sites, or fitted per family); the BIC
selection (χ² from the statistical errors) and the criteria for *determined* (χ²ᵣ with the floor of (7.48a), the total
share of each axis above 3σ, the split of two widths about one axis only when each share is); the Hermans factor of
the crystals (0 random, 1 perfect) and of each ring over its measured bins (−0.5 to 1); and the
uncertainties (the covariance scaled by max(1, χ²ᵣ), the background and windows taken as exact). Phases whose fit
did not run are not named; the phases for which no candidate met the criteria are named, with the remark that their
orientation is reported as not determined. The paragraph gives the method, not the results.

Implementation: `src/gimap/shared/orientation_methods.py`.

### 14.13 Checks against independent references

Each row compares a number GIMaP computes with an independent program or tabulated value; the section named gives
the details. The public frames are those of `tests/data/external/` (GALAXI GISAXS, P08 MAPbI₃ GIWAXS, Xeuss PbTe
GIWAXS, pyFAI silver behenate).

| Quantity | Reference | Data | Agreement | Section, script |
|---|---|---|---|---|
| \|q\|, 2θ, q∥ and q_z of every pixel | pyFAI 2026.9 (fiber units, sample orientation 4) | four public frames, detector tilt 0–6.06° | 10⁻¹³ Å⁻¹ | 3.7; `tools/benchmarks/pyfai_comparison.py`, `tests/test_external_reference.py` |
| q∥ and q_z of every pixel | pygid 0.2.20 | the same frames | 10⁻¹⁵ Å⁻¹, with the direct beam moved by half a pixel to pygid's pixel origin | 3.7; `tools/benchmarks/pygid_comparison.py` |
| Solid angle, polarisation factor | pyFAI 2026.9 | the same frames | solid angle 10⁻⁷ up to one constant; polarisation exactly | 3.7 |
| I(q) | pyFAI `integrate1d` (histogram, no pixel splitting) | the same frames | 10⁻⁷ on bins with the same pixels; with solid angle and polarisation a median 0.26 % on the Xeuss frame (Σ I / Σ F against the mean of I / F) | 6.1 |
| Beam centre, distance, detector tilt | pyFAI's calibration; the Xeuss `.poni` | public silver behenate and Xeuss frames | direct beam 0.193 px apart, distance 1633.473 against 1634.053 mm; rot₁ and rot₂ within 0.012° | 3.8 |
| Ring positions of a cell | LaB₆, a = 4.1569 Å | calculated | d to 10⁻⁴ Å; the calibrant lines to 10⁻⁶ Å⁻¹ | 7.10 |
| 1D GISAXS cut in the four-term DWBA | BornAgain 24; an implementation without shared code | spheres and upright cylinders on Si, σR/R = 0.2, q = 0.02–3 nm⁻¹ | largest relative deviation 3.9 × 10⁻⁴ (BornAgain), 2.7 × 10⁻⁵ (independent) | 9.2; `tools/benchmarks/cut_model_bornagain.py`, `tools/benchmarks/yoneda_truth.py` |
| Sphere radius from a measured cut | BornAgain's model of the GALAXI frame | public GALAXI frame | R = 9.4–11.5 nm from the measured cut, 8.5–10.0 nm from BornAgain's model simulated with the same counts | 9.10 |
| δ and β of a material | CXRO (Henke, Gullikson & Davis, 1993) | Si, SiO₂, Au | 1 % (δ), 2 % (β) | 9.17; `tests/test_joint_dwba.py` |
| Hemispheroids on a substrate, horizontal and vertical cuts | BornAgain 24.1 (`SpheroidalSegment`) | Si, three aspects, sizes σR/R = 0.10, a paracrystal | median deviation 2 × 10⁻⁴ to 1.7 × 10⁻³ (horizontal), largest 6 × 10⁻⁴ (vertical) | 9.4; `tools/benchmarks/hemispheroid_bornagain.py`, `tests/test_hemispheroid.py` |
| Lying cylinders on a substrate, horizontal and vertical cuts | BornAgain 24.1 (`Cylinder` turned and centred, 720 or more azimuths) | Si, three sizes, σR/R = 0.10, σL/L = 0.2, a paracrystal (DA) | median deviation 2 × 10⁻⁴ to 1.3 × 10⁻³ (horizontal), 3 × 10⁻⁴ (vertical) | 9.4; `tools/benchmarks/lying_cylinder_bornagain.py`, `tests/test_lying_cylinder.py` |
| 2D spray model | BornAgain 24 | eight cases | median deviation 1–3 × 10⁻³ | 13.4; `tests/test_spray_model.py` |

Numbers fitted to a sample (sizes, spacings, Xc, f) have no independent reference value; their methods are tested on
synthetic data of known values, and each method gives its uncertainty and the conditions under which a value is not
determined.

## 15. What GIMaP does not model

This chapter lists the limits of chapters 1 to 14 in one place. Each item appears once, under the first heading it
fits, and names the section that states it in full.

### 15.1 Scattering physics

- **Refraction and the DWBA.** Every q of Analyze, Fitting and 1D Predict is the kinematic vacuum value unless
  Analyze is given the film's critical angle (q_z of one film, section 2.6). The reflected-wave terms of the
  distorted-wave Born approximation are left out (sections 2.5, 8.6, 9.2), except in Fitting's optional two-path
  sphere or hemispheroid with a free effective reflection coefficient (section 9.10), the four-term DWBA on a known
  bare or layered substrate for a horizontal cut (section 9.17) and the vertical cut of a fit of several curves
  (section 9.18);
  these models assume smooth interfaces. The Yoneda band is located empirically (sections 6.7, 8.1). GIWAXS
  intensity corrections and orientation fits can use refracted waves in a uniform film (sections 5.4, 7.11). The Sputter island height H(t) uses the refracted wavevector transfer for fringe minima (section 12.12). The GIWAXS
  and GISAXS reports say in their *Decisions* that q is kinematic and give the q_z shift of up to about k sin α_i
  that refraction causes near or below the film's critical angle; in GISAXS the Yoneda band shifts most (sections
  7.9, 8.6).
- **Absolute intensity.** A secondary standard sets the absolute scale for its own measurement conditions; in
  grazing incidence the footprint, illuminated volume and interface effects need a sample-specific treatment
  (section 4.12). Fitting's scale Int is an empirical amplitude, since the form factors use P(0) = 1 (section 9.4).
- **Lorentz weighting.** The optional detector Jacobian applies to integrated crystalline intensities (§5.6).
- **Texture.** The analysis assumes fibre symmetry. Its systematic range varies the angular cuts, background,
  attenuation and edge fills; a population concentrated beyond the measured angles can give f outside that range
  (§§7.7, 7.11).
- **Phases.** No phase is assigned. Lamellar and hexagonal series are reported as hints (section 7.4).
- **GISAXS models.** The 1D models of a horizontal cut depend on |q_y| only: q_z at the Yoneda row and the Yoneda
  enhancement are not modelled (sections 8.6, 9.2), except in the four-term DWBA with a known substrate (section
  9.17). A vertical cut is modelled only in a fit of several curves, for spheres and upright cylinders, at one
  in-plane q, without q resolution or the specular rod (section 9.18). The empirical beam tail is added after the
  horizontal particle terms are smeared (sections 8.6, 9.2, 9.13). Fitting and Predict parameters use sizes by
  number unless a component's Sizes says otherwise (sections 8.5, 9.3). Without a given composition the automatic
  analysis lets the network choose among one or two populations of spheres and upright cylinders; random cylinders
  and three populations are fitted only when given (section 8.5).
- **Cylinder height from a joint fit.** The bare-substrate DWBA leaves out the particle layer's effective
  refractive index and assumes independent radii and heights. Dense or high-Z layers can give heights that are too
  low, and radius–height correlation can bias the height even with a good fit (section 9.18).
- **Paracrystal spread.** Results of the quick fit and 1D Predict written before 0.2.0 give σ_D/D, √(2π) ≈ 2.51
  times smaller than the relative standard deviation of the neighbour distance σnn/D (section 9.5); the
  1D Predict window gives both.

### 15.2 Instrument and geometry

- **Detector tilt and rotation.** At SAXS distances rings constrain the tilt weakly (1σ of 0.15° for rot1 and
  0.18° for rot2 on the public AgBh frame) and leave rot3 undetermined; check rot3 against the observed GISAXS rod
  and horizon (section 3.7). The initial ring search uses circles. Automatic row bands warn when the horizon
  changes by more than half a row across the image.
- **Sample orientation.** A single image measures the sample roll relative to the calibrated detector axes, so an
  error in rot3 looks like sample roll. Ring symmetry gives the inclination of the fibre axis; reading it as sample
  roll needs an independently resolved surface feature or the stated assumption that the fibre axis is the surface
  normal (section 2.3).
- **Pixels.** A pixel is represented by its centre: there is no parallax, no sensor thickness and no pixel splitting (sections 2.5, 6.1).
- **Beam.** Divergence, energy bandwidth and footprint are not modelled (section 2.5).
- **Calibration.** Wavelength and pixel sizes are inputs. Calibrant constants are fixed without a temperature
  correction, and ring radii use a 1 px grid. A good fit to the calibrant image does not show that the calibration
  belongs to the sample's measurement. `.poni` orientations 1–4 are supported (section 3.6); their signed q_y and
  q_z follow pyFAI 2026.9.0, while pyFAI 2025.3.0 gives the opposite sign of one or both transverse components for
  orientations 1, 2 and 4 (|q| agrees).
- **Instrumental broadening.** Run Automatic Analysis subtracts no broadening (instrument, footprint, divergence,
  distance, pixel size, binning, strain, paracrystalline disorder), so every automatic Scherrer size is a lower
  bound (section 7.8).

### 15.3 Statistics and uncertainties

Curve files give the statistical error of each point for a fixed absolute scale; the scale uncertainty from the
standard is in the calibration record. Data on the same scale share its error σ_A_abs of equation (4.19) (section
4.12).

- **Choice of the error model.** Poisson errors (scaled when a flat field or the GIWAXS intensity corrections are on) are used only for frames stored as integers, with no background subtracted and no mirror filling. The choice follows the stored type, not the physical meaning of the values (sections 4.1, 6.4).
- **Independence.** Pixels are taken as independent: charge sharing and correlated noise are not modelled, and no covariance between the points of a curve is computed (section 6.4).
- **Pixel scatter.** Real structure inside a bin inflates the pixel-scatter error; after mirror filling it is somewhat too small (section 6.4).
- **Maps.** q maps, the cake and the series maps carry no σ (sections 6.8, 11.1).
- **Local minima.** The joint fit of upright cylinders can end in a local minimum that depends on the starting
  height; its local error estimate holds only for that minimum (section 9.18).
- **Fitted parameters.** All parameter errors are linearised (Wald) errors, not profile intervals. χ²_red only
  inflates the GIWAXS peak errors and scales the Fitting errors in both directions (sections 7.4, 9.8). σ_f of the
  Hermans factor propagates only the bin errors (Poisson counting errors or the pixel scatter), not the background,
  the window, the geometry or the bins next to the sample horizon (section 7.7).
- **Geometry in the uncertainties.** No reported ± of a peak position, a d-spacing, a size or f contains the uncertainty of the beam centre, the distance or α_i, or the q_z shift of refraction; the GIWAXS report says so in *Decisions* (section 7.9).
- **Quantities without an uncertainty.** The symmetry centre (section 8.2), the moment width of a peak in a window (section 11.2), stage boundaries, odd-frame flags and Compare groups (section 11.11), XRR points (section 13.1).
- **Scores.** The scores of the automatic analysis and the 1D Predict window (χ²ᵣ, RMS/σ, logRMSE) are not
  probabilities, and mixture weights are not volume or mass fractions. The probabilities and intervals of Predict
  parameters hold within Fitting's model and its prior (section 9.13); its benchmarks are simulated curves of an
  independent model (BornAgain). The Sputter reliability numbers come from simulation within the hemisphere model and are exploratory (sections 12.5, 12.14).
- **SEM.** No summary statistic, distribution fit or test of agreement is computed (section 13.2).

### 15.4 Data preparation

- **Bad pixels.** Only single hot and dead pixels and scattered pixels of defective lines are found; clusters and the bad pixels of a background frame are not searched for (section 4.4).
- **Mirror filling** assumes a pattern symmetric in ±q_∥ (section 4.8).
- **Gaps.** Analyze never interpolates across gaps (sections 6.1, 11.1); Compare preserves explicit missing intensities and large gaps. Short runs of omitted rows may still be interpolated (section 11.10).
- **Reference-peak corrections.** The reference peak is taken not to move (its own expansion enters Δd/d₀), and only the distance and the flux are corrected: a change of the sample's tilt or of αi during the run is not (section 6.10).

### 15.5 Series and Sputter

- **Series.** Stages and odd frames are found in frame order, not in time; only positive intensities enter; a q bin with data in fewer than 95 % of the frames that have data in the q range is not compared; *shape only* removes the overall level; the thresholds are working choices, not derived from a noise model of the detector (section 11.11).
- **Sputter.** The values are the analysis package's (section 12.1): GIMaP neither computes nor grades them; the rate and t_0 are not measured by GISAXS, and the nominal deposit scales with the rate given; the range of usual rates is a check of the unit, not a limit (section 12.2); the real-space picture places the grains at random (section 12.3). The package's model has no metal inside a polymer film (section 12.3), and its whole-scan fit can miss the thickness fringes of a continuous film on a polymer along the exit angle where the joint solution does not take the dense film of section 12.1 (and always without a joint fit, mode Quick); the report reads the film thickness from the fringes directly. Repeated refinements at the same time between the windows can end in different local solutions; this spread is not part of the reported uncertainty (section 12.1).

### 15.6 Tool windows and Labs

- **XRR Series Extractor.** No background subtraction, no footprint, monitor, polarisation, absorption, resolution
  or refraction correction, and no θ offset (section 13.1).
- **SEM Particle Analysis.** The scale comes only from the user. The default StarDist model is not validated for SEM. The circularity of a digitised disc is about 0.90, not 1. A SEM distribution and a scattering prediction are different quantities (section 13.2).
- **Format Converter.** The uint16 modes lose the marking of pixels without data outside HDF5 (section 13.3).
- **2D Prediction.** Gold spheres only, in two populations that do not interfere with each other; relative gold amounts; no roughness of the films, no ring around the specular spot, no footprint. On cellulose films a wrong fit is not always marked, and the intervals are often too narrow (section 13.4).

### 15.7 Records

What the records do not contain is listed in section 14.9.

## References

The list follows the style of the IUCr journals: titles are given for books, proceedings and certificates, not for journal articles. An entry without a DOI has none (older books and journals) or is given with its URL. The 25 references built into the literature method of the Sputter workspace are listed in the table of section 12.15; those cited in the text are repeated here.

- Abraham, J. W., Strunskus, T., Faupel, F. & Bonitz, M. (2016). *J. Appl. Phys.* **119**, 185301. https://doi.org/10.1063/1.4948375
- Akaike, H. (1974). *IEEE Trans. Autom. Control*, **19**, 716–723. https://doi.org/10.1109/TAC.1974.1100705
- Als-Nielsen, J. & McMorrow, D. (2011). *Elements of Modern X-ray Physics*, 2nd ed. Chichester: Wiley. https://doi.org/10.1002/9781119998365
- Ashiotis, G., Deschildre, A., Nawaz, Z., Wright, J. P., Karkoulis, D., Picca, F. E. & Kieffer, J. (2015). *J. Appl. Cryst.* **48**, 510–519. https://doi.org/10.1107/S1600576715004306
- Ayer, M., Brunk, H. D., Ewing, G. M., Reid, W. T. & Silverman, E. (1955). *Ann. Math. Stat.* **26**, 641–647. https://doi.org/10.1214/aoms/1177728423
- Baker, J. L., Jimison, L. H., Mannsfeld, S., Volkman, S., Yin, S., Subramanian, V., Salleo, A., Alivisatos, A. P. & Toney, M. F. (2010). *Langmuir*, **26**, 9146–9151. https://doi.org/10.1021/la904840q
- Black, D. R., Mendenhall, M. H., Brown, C. M., Henins, A., Filliben, J. & Cline, J. P. (2020). *Powder Diffr.* **35**, 17–22. https://doi.org/10.1017/S0885715620000068
- Branch, M. A., Coleman, T. F. & Li, Y. (1999). *SIAM J. Sci. Comput.* **21**, 1–23. https://doi.org/10.1137/S1064827595289108
- Bulut, Y. et al. (2024). *Langmuir*, **40**, 22591. https://doi.org/10.1021/acs.langmuir.4c02344
- Chantler, C. T. (2000). *J. Phys. Chem. Ref. Data*, **29**, 597–1048. https://doi.org/10.1063/1.1321055
- Cromer, D. T. & Mann, J. B. (1968). *Acta Cryst.* A**24**, 321–324. https://doi.org/10.1107/S0567739468000550
- Debye, P. & Bueche, A. M. (1949). *J. Appl. Phys.* **20**, 518–525. https://doi.org/10.1063/1.1698419
- Gensch, M. et al. (2019). *ACS Appl. Mater. Interfaces*, **11**, 29416. https://doi.org/10.1021/acsami.9b08594
- Gensch, M. et al. (2021). *ACS Appl. Nano Mater.* **4**, 4245. https://doi.org/10.1021/acsanm.1c00829
- Golub, G. H. & Pereyra, V. (1973). *SIAM J. Numer. Anal.* **10**, 413–432. https://doi.org/10.1137/0710036
- Guinier, A. & Fournet, G. (1955). *Small-Angle Scattering of X-rays*. New York: Wiley.
- Hammersley, A. P. (2016). *J. Appl. Cryst.* **49**, 646–652. https://doi.org/10.1107/S1600576716000455
- Hammouda, B. (2010). *J. Appl. Cryst.* **43**, 716–719. https://doi.org/10.1107/S0021889810015773
- Henke, B. L., Gullikson, E. M. & Davis, J. C. (1993). *At. Data Nucl. Data Tables*, **54**, 181–342. https://doi.org/10.1006/adnd.1993.1013
- Hermans, P. H. & Platzek, P. (1939). *Kolloid-Z.* **88**, 68–72. https://doi.org/10.1007/BF01518890
- Hexemer, A. & Müller-Buschbaum, P. (2015). *IUCrJ*, **2**, 106–125. https://doi.org/10.1107/S2052252514024178
- Hodas, M. et al. (2017). *Phys. Rev. B*, **95**, 035424. https://doi.org/10.1103/PhysRevB.95.035424
- Hosemann, R. & Bagchi, S. N. (1962). *Direct Analysis of Diffraction by Matter*. Amsterdam: North-Holland.
- Huang, T. C., Toraya, H., Blanton, T. N. & Wu, Y. (1993). *J. Appl. Cryst.* **26**, 180–184. https://doi.org/10.1107/S0021889892009762
- Huber, P. J. (1964). *Ann. Math. Stat.* **35**, 73–101. https://doi.org/10.1214/aoms/1177703732
- Jackson, B., Scargle, J. D., Barnes, D., Arabhi, S., Alt, A., Gioumousis, P., Gwin, E., Sangtrakulcharoen, P., Tan, L. & Tsai, T. T. (2005). *IEEE Signal Process. Lett.* **12**, 105–108. https://doi.org/10.1109/LSP.2001.838216
- Jiang, Z. (2015). *J. Appl. Cryst.* **48**, 917–926. https://doi.org/10.1107/S1600576715004434
- Kahn, R., Fourme, R., Gadet, A., Janin, J., Dumas, C. & André, D. (1982). *J. Appl. Cryst.* **15**, 330–337. https://doi.org/10.1107/S0021889882012060
- Kass, R. E. & Raftery, A. E. (1995). *J. Am. Stat. Assoc.* **90**, 773–795. https://doi.org/10.1080/01621459.1995.10476572
- Knudsen, E. B., Sørensen, H. O., Wright, J. P., Goret, G. & Kieffer, J. (2013). *J. Appl. Cryst.* **46**, 537–539. https://doi.org/10.1107/S0021889813000150
- Kotlarchyk, M. & Chen, S.-H. (1983). *J. Chem. Phys.* **79**, 2461–2469. https://doi.org/10.1063/1.446055
- Könnecke, M. et al. (2015). *J. Appl. Cryst.* **48**, 301–305. https://doi.org/10.1107/S1600576714027575
- Künsch, H. R. (1989). *Ann. Stat.* **17**, 1217–1241. https://doi.org/10.1214/aos/1176347265
- Langford, J. I. & Wilson, A. J. C. (1978). *J. Appl. Cryst.* **11**, 102–113. https://doi.org/10.1107/S0021889878012844
- Lawson, C. L. & Hanson, R. J. (1974). *Solving Least Squares Problems*. Englewood Cliffs: Prentice-Hall.
- Levenberg, K. (1944). *Q. Appl. Math.* **2**, 164–168. https://doi.org/10.1090/qam/10666
- Lorensen, W. E. & Cline, H. E. (1987). *ACM SIGGRAPH Comput. Graph.* **21**(4), 163–169. https://doi.org/10.1145/37402.37422
- Maier, W. & Saupe, A. (1958). *Z. Naturforsch. A*, **13**, 564–566. https://doi.org/10.1515/zna-1958-0716
- Marquardt, D. W. (1963). *J. Soc. Ind. Appl. Math.* **11**, 431–441. https://doi.org/10.1137/0111030
- McKay, M. D., Beckman, R. J. & Conover, W. J. (1979). *Technometrics*, **21**, 239–245. https://doi.org/10.1080/00401706.1979.10489755
- Meyer, F. (1994). *Signal Process.* **38**, 113–125. https://doi.org/10.1016/0165-1684(94)90060-4
- Morháč, M., Kliman, J., Matoušek, V., Veselský, M. & Turzo, I. (1997). *Nucl. Instrum. Methods Phys. Res. A*, **401**, 113–132. https://doi.org/10.1016/S0168-9002(97)01023-1
- Morháč, M. & Matoušek, V. (2008). *Appl. Spectrosc.* **62**, 91–106. https://doi.org/10.1366/000370208783412762
- NIST (2017). *Certificate of Analysis, Standard Reference Material 674b, X-Ray Powder Diffraction Intensity Set*. Gaithersburg: National Institute of Standards and Technology. https://tsapps.nist.gov/srmext/certificates/674b.pdf
- Otsu, N. (1979). *IEEE Trans. Syst. Man Cybern.* **9**, 62–66. https://doi.org/10.1109/TSMC.1979.4310076
- Padfield, D. (2012). *IEEE Trans. Image Process.* **21**, 2706–2718. https://doi.org/10.1109/TIP.2011.2181402
- Palasantzas, G. (1993). *Phys. Rev. B*, **48**, 14472–14478. https://doi.org/10.1103/PhysRevB.48.14472
- Parratt, L. G. (1954). *Phys. Rev.* **95**, 359–369. https://doi.org/10.1103/PhysRev.95.359
- Patterson, A. L. (1939). *Phys. Rev.* **56**, 978–982. https://doi.org/10.1103/PhysRev.56.978
- Porod, G. (1951). *Kolloid-Z.* **124**, 83–114. https://doi.org/10.1007/BF01512792
- Pospelov, G., Van Herck, W., Burle, J., Carmona Loaiza, J. M., Durniak, C., Fisher, J. M., Ganeva, M., Yurov, D. & Wuttke, J. (2020). *J. Appl. Cryst.* **53**, 262–276. https://doi.org/10.1107/S1600576719016789
- Prince, E. (Ed.) (2004). *International Tables for Crystallography*, Vol. C, *Mathematical, Physical and Chemical Tables*, 3rd ed. Dordrecht: Kluwer.
- Renaud, G., Lazzari, R. & Leroy, F. (2009). *Surf. Sci. Rep.* **64**, 255–380. https://doi.org/10.1016/j.surfrep.2009.07.002
- Robertson, T., Wright, F. T. & Dykstra, R. L. (1988). *Order Restricted Statistical Inference*. Chichester: Wiley.
- Rosenfeld, Y. (1990). *Phys. Rev. A*, **42**, 5978–5989. https://doi.org/10.1103/PhysRevA.42.5978
- Ruland, W. (1961). *Acta Cryst.* **14**, 1180–1185. https://doi.org/10.1107/S0365110X61003429
- Ryan, C. G., Clayton, E., Griffin, W. L., Sie, S. H. & Cousens, D. R. (1988). *Nucl. Instrum. Methods Phys. Res. B*, **34**, 396–402. https://doi.org/10.1016/0168-583X(88)90063-8
- Savikhin, V., Steinrück, H.-G., Liang, R.-Z., Collins, B. A., Oosterhout, S. D., Beaujuge, P. M. & Toney, M. F. (2020). *J. Appl. Cryst.* **53**, 1108–1129. https://doi.org/10.1107/S1600576720005476
- Schrode, B., Pachmajer, S., Dohr, M., Röthel, C., Domke, J., Fritz, T., Resel, R. & Werzer, O. (2019). *J. Appl. Cryst.* **52**, 683–689. https://doi.org/10.1107/S1600576719004485
- Scherrer, P. (1918). *Nachr. Ges. Wiss. Göttingen Math.-Phys. Kl.* **1918**, 98–100.
- Schmidt, U., Weigert, M., Broaddus, C. & Myers, G. (2018). *Medical Image Computing and Computer Assisted Intervention – MICCAI 2018*, Lecture Notes in Computer Science, Vol. 11071, pp. 265–273. Cham: Springer. https://doi.org/10.1007/978-3-030-00934-2_30
- Schwartzkopf, M. et al. (2015). *ACS Appl. Mater. Interfaces*, **7**, 13547. https://doi.org/10.1021/acsami.5b02901
- Schwarz, G. (1978). *Ann. Stat.* **6**, 461–464. https://doi.org/10.1214/aos/1176344136
- Sen, P. K. (1968). *J. Am. Stat. Assoc.* **63**, 1379–1389. https://doi.org/10.1080/01621459.1968.10480934
- Sinha, S. K., Sirota, E. B., Garoff, S. & Stanley, H. B. (1988). *Phys. Rev. B*, **38**, 2297–2311. https://doi.org/10.1103/PhysRevB.38.2297
- Smilgies, D.-M. (2009). *J. Appl. Cryst.* **42**, 1030–1034. https://doi.org/10.1107/S0021889809040126
- Storn, R. & Price, K. (1997). *J. Glob. Optim.* **11**, 341–359. https://doi.org/10.1023/A:1008202821328
- Strobl, G. R. & Schneider, M. (1980). *J. Polym. Sci. Polym. Phys. Ed.* **18**, 1343–1359. https://doi.org/10.1002/pol.1980.180180614
- Teixeira, J. (1988). *J. Appl. Cryst.* **21**, 781–785. https://doi.org/10.1107/S0021889888000263
- Teubner, M. & Strey, R. (1987). *J. Chem. Phys.* **87**, 3195–3200. https://doi.org/10.1063/1.453006
- Theil, H. (1950). *Proc. K. Ned. Akad. Wet.* **53**, 386–392, 521–525, 1397–1412.
- Thompson, P., Cox, D. E. & Hastings, J. B. (1987). *J. Appl. Cryst.* **20**, 79–83. https://doi.org/10.1107/S0021889887087090
- Tiesinga, E., Mohr, P. J., Newell, D. B. & Taylor, B. N. (2021). *Rev. Mod. Phys.* **93**, 025010. https://doi.org/10.1103/RevModPhys.93.025010
- Toney, M. F. & Brennan, S. (1989). *Phys. Rev. B*, **39**, 7963–7966. https://doi.org/10.1103/PhysRevB.39.7963
- Virtanen, P. et al. (2020). *Nat. Methods*, **17**, 261–272. https://doi.org/10.1038/s41592-019-0686-2
- Ward, J. H. (1963). *J. Am. Stat. Assoc.* **58**, 236–244. https://doi.org/10.1080/01621459.1963.10500845
- Wilkinson, M. D. et al. (2016). *Sci. Data*, **3**, 160018. https://doi.org/10.1038/sdata.2016.18
- Williamson, G. K. & Hall, W. H. (1953). *Acta Metall.* **1**, 22–31. https://doi.org/10.1016/0001-6160(53)90006-6
- Yoneda, Y. (1963). *Phys. Rev.* **131**, 2010–2013. https://doi.org/10.1103/PhysRev.131.2010
