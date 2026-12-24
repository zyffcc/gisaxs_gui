# Changelog

What changes for someone who uses GIMaP, version by version. Developer notes are in `docs/`.

## 0.2.0 — 2026-12-17

What changed since 0.1.0 (2026-10-13). New are the **Sputter** workspace, **SEM Particle Analysis**, the
**Edit**, **Analyze** and **Fitting** menus with a fuller **Help** menu, NeXus/HDF5 files read by what they
hold, a source folder that starts with one double-click, and a reference of the methods, *Physics and
Methods*; **2D Prediction** is a new page. Some results differ from those of 0.1.0: read *Updating from 0.1.0* at
the end of this version before you update.

### Highlights

- **Run Automatic Analysis** for GIWAXS, GISAXS and SAXS frames: geometry, mask, cuts, peaks, ring orientation and
  sizes in one run. Every number comes with its unit and uncertainty, or says why it is not determined; defaults that
  could make a number wrong (an energy, αi or calibration from another experiment) become points to check.
- **GIWAXS**: phases from a CIF, a typed cell or twelve built-in common phases, with indexing and pole figures;
  ring orientation (f, with a range when the measured χ leaves it open) and the relative degree of crystallinity;
  overlapping peaks and an amorphous halo in one q window; Scherrer sizes with the broadening of the beam footprint
  removed; size and strain or disorder from a series of orders (Williamson–Hall, paracrystal).
- **GISAXS without a model**: film thickness or object height from the fringes of the vertical cut, the in-plane length
  of the horizontal cut, and the critical angle and electron density from the Yoneda band, for one frame or every frame
  of a series (Batch Export); the reflections of an
  ordered film (lamellae, cylinders, BCC or FCC spheres) drawn where refraction and the reflected wave put them.
- **Fitting of GISAXS and SAXS curves**: Predict parameters gives a starting fit (about five times faster than in
  0.1.0, and the same answer on every run), then Refine and Search; uncertainties with a report, links and
  constraints, several curves fitted together, the four-term DWBA with a known substrate and an MCMC check; notes say
  when a fit is poor and what to try next.
- **In-situ series**: the Series map with stages, odd frames and peak traces (position, d, Δd/d₀, width, area);
  temperature, potential or other logged quantities, or the penetration depth of an αi scan, as the frame axis;
  folder watching while a run is measured; Batch Export with a fit of every frame (peaks, or the orientation f of a
  ring), error bars and a report.
- **Geometry and mask**: detector tilt calibration, `.poni` in and out, the distance from a known peak, αi measured
  from the frame, the beam centre from the file header, and the beam stop found in the frame.
- **SAXS in transmission**: R_g, the Porod exponent, a characteristic length and the invariant without a model; an
  absolute scale from a standard; the peak table of powder rings.
- **Records**: every export carries its source, settings and software version; a Methods paragraph for a paper comes
  from the record, and **Reproduce from Record…** repeats an analysis.
- **Compare**: stages, odd frames and which samples or runs resemble each other, against frame or time; samples
  measured once (one curve each) overlaid and compared too.
- **New workspaces and tools**: Sputter (grain size, height and spacing of in-situ sputter series), Labs ▸ 2D
  Prediction, SEM Particle Analysis, the XRR Series Extractor, and curves as NXcanSAS for SasView.
- **Installation**: packages for Windows and macOS; **Help ▸ Check for Updates…**.

### Release preparation — Windows and macOS

- **Physics and Methods 12.4: a size–spacing exponent for the grains on Si, and four tested alternatives.** The
  interference function of a grain size R_j can be taken at the spacing D (R_j/R_m)^γ_D, between the local
  monodisperse approximation (γ_D = 1) and one spacing for all sizes (γ_D = 0), with γ_D fitted in every window. In
  whole-run fits of the Si reference scans it lowers the deviation of both metals. The analysis package has it as a
  switch, off; no shipped network uses it. One spacing for all sizes, the hard-disc
  function in the paracrystal family's whole-run fits, a share of the footprint coated at a lower rate and a substrate
  term from a separate bare-substrate scan were tested and are listed as not adopted.
- **Physics and Methods 12.4: the forward model of Sputter as a library of its components.** What every system
  shares (deviance, the measured pre-state as substrate, layer stack, optics, exit-angle smear, the assembly of the
  model image), each component with its construction, parameters and bounds and the families that switch it on, the
  components tested and not adopted, and the signals no component describes yet.
- **Sputter ▸ Analyze: the Polymer film thickness entered is now used.** The shipped networks fixed the polymer film
  themselves (Ag on PS, PSBMA, PET, PEO: 30 nm on Si; Cu: 40 nm) and ignored a thickness entered, and for Ag on PNO a
  thickness entered made the package compute the metal on Si. Now a thickness entered is the film of every term of the
  model (analysis package 549974a8), and the result's `summary.json` records the film used. With the field empty the
  results are unchanged; with the networks' own value (30 nm for Ag on PS, PSBMA, PET, PEO; 40 nm for Cu) they are
  identical to empty.
- **Sputter ▸ Analyze on porous TiO₂: the Cap share and the Film share of Quick are marked as rough.** On measured
  scans the joint fit of Refine kept the sizes of Quick but moved the cap share, and less the film share,
  far from the network's values, mostly outside the network's own 16–84 % range. Their tooltips, the manual's porous-TiO₂
  paragraph and *Known limitations* now say so and point to Refine; Auto still uses Quick for TiO₂ at 12 keV.
- **Sputter ▸ Analyze: a reminder when the deposition seems to have stopped.** Left empty, **Deposition duration** means
  metal is added until the end of the scan; when the shutter closed earlier, every window after the stop was fitted
  with too much metal and its values were wrong, with no sign of it but a poor fit. Now, when the field is empty, the
  lateral scale read from the counts stops growing and the windows after that fit at least 1.5 times worse, a line
  under the window selector says *the deposition may have stopped about … s after its start* in the warning colour
  (where the notes that the joint fit is running or did not finish now go too, instead of after the result's name,
  which squeezed the window slider), and the report begins with the same reminder (analysis package 18a99de8). Enter the duration and analyse again, or ignore it
  if the deposition went on. The reminder changes nothing in the result. With the joint fit (mode Refine, Auto on a
  polymer film) it may not appear although the deposition stopped: enter the duration whenever you know it.
- **Sputter: opening the page and switching between In situ and After Deposition.** The switch could hang the window:
  the mark of the evolution plot was redrawn from inside the plot's own repaint. It is now drawn into the picture being
  painted. Opening a result (and the Sputter page with the last result) is also faster: the real-space picture finds
  each grain's nearest neighbours first, with the same picture as before (about twice as fast on a 20-window scan,
  more on scans with many small grains).
- **Sputter ▸ Analyze, Refine and Full on a polymer film, whichever network is chosen**: the starts from the film-density
  fluctuation and from a dense film, and the no-decrease rule on the metal amount and the film thickness only, now apply
  whichever of the package's networks for Cu or Ag on a polymer film the comparison chose (before: only two of them, so a
  Cu-on-PEO scan for which the comparison chose an earlier network was refined without them) and at other energies, where the any-energy
  network runs (analysis package 26151c8e). On that scan the fit deviation fell; values of such scans change.
- **Sputter ▸ Compare…**: several results side by side, for example the same metal on a homopolymer and on a block
  copolymer. The result shown and the newest other one start ticked; more can be ticked or added from any folder and
  renamed. One small plot per quantity against the nominal deposit (or the time): the solution shown of each window
  and, as open squares, the report's model-free readings (film thickness from the fringes, grain height, optical
  density, lateral scale); a growth table with the package's descriptors and the metal amount at which each stage
  starts. **Export…** writes both tables as CSV with where every value comes from, and the plots as PNG and PDF.
  GIMaP computes none of the values (*Physics and Methods* 12.1; manual 8.1).
- **Sputter ▸ Analyze, Refine and Full for Cu and Ag on a polymer film**: the joint fit also starts every film
  window from the model's film-density fluctuation switched on and from a dense film with small grains on it, each
  refined on its own, and keeps them where the data fit them better; over the scan it keeps only the metal amount and
  the film thickness from decreasing, no longer the grain size, spacing and coverage (analysis package c1b0b817). On
  the scans it was tested on, the fit deviation fell, none grew by more than 5 %, and the thickness fringes of a
  continuous film come out; the joint fit takes several times longer. Values of these modes on polymer films change;
  Si, TiO₂ and mode Quick are unchanged (*Physics and Methods* 12.1).
- **Sputter ▸ Analyze: what the model does not describe.** On a polymer film a line under the **Real Space** views
  says that no metal inside the polymer is drawn (for Cu: the data did not resolve it; for the other metals: the
  model has none), and the report of a metal on a polymer ends with a section on what the model does not describe —
  that metal and, once the film has formed, the thickness fringes along the exit angle and whether the joint fit
  matched them (analysis package 0d3d5b47; the values of an analysis do not change). Both are in *Known limitations*.
- **Sputter ▸ Analyze: the structure at any time.** Under the window line, **Analyze This Time** analyses a time that
  is not one of the analysed windows: within seconds the joint fit interpolated there (along the logarithm of the time
  since the onset), then refined to the frames of that time. It becomes a window marked *on demand* among the others
  and stays with the result until the scan is analysed again (*Physics and Methods* 12.1). Browsing a result is
  faster: while the slider is dragged only the time, the values and the mark follow and the pictures are drawn when it
  rests; the mark of the evolution moves without drawing the plots again; a picture that is not shown is not drawn.
- **Sputter ▸ Analyze, main screen.** Drag on the measured or the model image to draw a line: below the images
  **Along the line** plots the measured and the model count rate of the cells it crosses, against q_y or the exit
  angle; the line stays from window to window and **Clear Line** removes it. The side view of **Real Space** keeps
  its size while the film grows (its height is now that of the highest metal of the whole scan; before, the view
  narrowed window by window). Once the joint fit of mode Refine starts, the live view and its steps stay in front;
  **Show the Preliminary Result** opens the preliminary result (before, it replaced the steps).
- **Predict parameters** fits four-term DWBA when the substrate, both cut angles and the wavelength are known.
  In Fitting or 1D Predict, select the material or enter δ and β. An optional film adds its thickness and optical
  constants to the reflection calculation. Automatic GISAXS analysis takes the substrate from the session or the
  sample metadata. Each level-4 solution retains the substrate and geometry.
- **Sputter ▸ Analyze: Si, polymers and Cu at any energy from 8 to 15 keV, too.** Each of these systems now also has
  an any-energy network (trained at 8–15 keV and αi 0.25–0.55°, the polymer one fine-tuned on measured scans). At the
  wavelength of the earlier network it runs beside that network and the better fit is shown; elsewhere in 8–15 keV it
  analyses the scan at its own energy, where before only the tabulated optical constants with the earlier network's
  starting solutions were used and **Auto** switched to **Refine**. Checked on simulated scans at other energies
  (closer to the true values than before) and on held-out reference scans (no scan fitted worse
  than with the previous package); not on measured scans from another energy or beamline. Outside 8–15 keV nothing
  changes. Also fixed: a Si scan away from 12 keV stopped during the import (*shadow table extraction failed*);
  it is now imported with its own wavelength. Manual chapter 13; *Physics and Methods* 12.1.
- Analyze saves indexed q maps with their visible phase and region overlays, legend and publication settings.
  The GIWAXS report opens with phase matches, ring orientations and warnings. Replacing a sample offers to
  reset its αi and visibility settings. In situ fits can export radius and spacing together against elapsed
  time and point to the first fit needing review. Both GISAXS cuts open together for a joint fit. A saved
  fit can be reopened, compared after a change and reproduced using a relocated copy of its verified input.
- **First-use workflows.** Geometry Calibration accepts wavelength, identifies pixel pitch inferred from frame size,
  shows ring-fit warnings beside the job status and saves a PONI directly. Fitting explains which halves Predict
  uses, marks bound-limited values and saves the curve and parameters together from Results. The GIWAXS examples
  include candidate CIFs. Analyze can load several at once, identifies the strongest reliable ring by fitted area
  and exports the measured peak table with its indexing and geometry.
- The manuals document the precision of an applied beam centre in Analyze, Geometry Calibration and XRR,
  and the differences observed when reproducing archived Predict parameters fits on another platform.
- **Predict parameters** flags upright cylinders that could represent spheres above fitted q₊R = 2 at levels 2–4,
  and uncertain radius intervals above 1.7 at level 3. Fit details compare the point spacing at the intensity
  maximum with the linear validation grid and flag cuts with fewer than 80 or more than 400 points.
  Joint vertical fits compare heights from two exit-angle ranges and report the dilute-layer and independent-height assumptions.
- **GIWAXS orientation** reports measured Hermans f beside its same-coverage isotropic reference f_iso. The systematic range includes empty and continued edge gaps and tests attenuation near the horizon. Reports name the scenarios at both limits and flag rings whose range is wider than 0.05. The Pole Figure tool, CSV headers and JSON records include the reference and limits.

- **Fit Several Curves Together** starts vertical cuts at twice the substrate critical angle. Set the limit to zero
  to use the full cut. The report flags likely height underestimation in dense or high-Z layers when the vertical
  reduced χ² exceeds 3. The cylinder DA now averages coherent amplitudes over the height distribution. Heights and
  radii are assumed independent.

- **Automatic GISAXS analysis** with an unknown substrate fits the Born term at the Yoneda cut's vacuum q_z, with the
  exit-reflected path of spheres, when the incidence and exit angles are known (level 3), and uses the effective
  interface at q_z = 0 otherwise (level 1). The report and JSON record identify the level used. At level 3, Predict
  flags sphere and random-cylinder radii for uncertain interval coverage above q_z·R = 1.7. **Reproduce from
  Record…** fits a record at the level it records.

- **Reproduce from Record…** in Analyze ▸ Tools and `gimap reproduce RECORD.json` rerun recorded reductions and fits.
  Records preserve mask bitmaps, input digests, geometry, fit settings and full-precision comparison values.
  The comparison reports bitwise agreement and the maximum relative difference per column (User Manual §12).
  Maps built while watching a folder can also be replayed after reopening a project that kept their row records.

- **Geometry Calibration** searches along predicted rings for weak reflections and ranks geometries by the rings present, strong peaks left unexplained and the fitted point residual. It measures each ring position from detector counts on both sides of the peak. The engine found all 300 simulated AgBh geometries (previously 213) and matched exactly three orders on all 150 three-order frames. Three-ring uncertainty accounts for centre–tilt coupling when all three pairs constrain the fit. For four to six matched rings, distance and rot2 each fell within 1σ in 56.5 % of frames. See *Physics and Methods* 3.3 for coverage of all five parameters.
- **Geometry Calibration** refines arc-derived beam centres before ring detection on transmission frames as well as grazing-incidence frames.
- **Geometry Calibration and GIWAXS orientation.** Calibration now refines the beam centre and distance with tilt fixed and reports ring-point RMS before and after refinement. Orientation reports identify weak bins excluded next to the exit-angle cut, vary that threshold in the Hermans f range, and omit model fills from undetermined pole fits. Sparse bins with measured scatter retain an uncertainty when the pooled variance fit crosses zero.
- **Analyze ▸ Mask & corrections.** Raw background and flat-field frames can use an exposure-scaled dark.
  Set the flat-field threshold, save detector gain, offset and error model in an instrument profile, and choose
  pooled scatter errors or smoothed counting errors for sparse curves. Propagated errors include flat-field
  noise and treat the measured flat mean as fixed. GIWAXS exports identify the error model for the measured
  orientation curve when it differs from the model for the radial curve.

- The README and User Manual give the command that reproduces the paper's GALAXI Yoneda cut.
  GIMaP is tested on Python 3.10 and 3.11, including that SasView's loader reads its NXcanSAS exports.
  Two Predict fits are checked against the archived numerical results. The AI assistant asks before
  sending data to a service, records the provider and model, and uses the OS credential store when available.
- **GIWAXS ring orientation** uses polarisation-corrected pixel means and an exit-angle cut. Reports give measured Hermans f with a statistical error and systematic range, fitted f and the background-dependent oriented fraction. Poor pole fits are flagged. Tilted-axis models average over azimuth. Lorentz weighting is available for peak areas, with an exclusion band around the plane of incidence. Phase assignments identify the q convention, Δq, Δd/d, ambiguous matches and unassigned peaks.

- **Fitting ▸ In-situ series.** Inspect each Predict choice, its rank and its probability in the results table,
  CSV, JSON and series report. The closest-solution rule now includes the relative radius width σ_R/R.
  An optional hidden Markov model selects a path through the series and gives each solution a smoothed probability.
  The trend shows the chosen mode's posterior median and 68% interval, with an optional least-squares marker.
- **Analyze ▸ Absolute Scale from a Standard…** fits a detector frame or reduced radial curve against water at the
  measured temperature or a user-supplied reference such as glassy carbon. Calibrated exports carry intensity in
  cm⁻¹ and record the standard, fitted range, scale and uncertainty. The instrument profile keeps the calibration.
- **Analyze ▸ Mask & corrections.** Draw circles, annuli, ellipses and freehand strokes, erase pixels, or select a
  ring about the direct beam in Å⁻¹. Preview intensity thresholds, saturation, negative pixels, mask growth,
  shrinkage and inversion. Each mask edit supports Undo and Redo. Save an ordered JSON recipe or the current
  frame's user mask as EDF, TIFF, NumPy or Fit2D with its source record. See User Manual 5.2 and Physics and
  Methods 4.5.
- **Fitting, Refine and Search.** Choose a number-weighted Gaussian, log-normal or Schulz distribution for each
  population, use per-point Gaussian resolution from text curves or NXcanSAS, and select file, relative, Poisson
  or logarithmic residuals. The fit record and report identify the settings used.
- **Detector geometry in grazing incidence.** Analyze reads and writes pyFAI detector orientations 1–4,
  displays the tilted horizon, and projects GIWAXS mirror partners onto the detector. XRR projects the
  specular spot using the detector rotations. GISAXS users can check rot3 on a measured ridge or band.
  The automatic vertical cut clears the specular rod by 15 columns where possible. Joint fitting warns
  about a vertical band on the rod, and automatic horizontal cuts warn when the horizon crosses more than half a row.

- **In-situ series.** The chained fit no longer breaks where a value reaches a bound of its range (the beam tail, the background or any other), at an undetermined value or at a poor fit — those are flagged; it breaks only at a failed or unconverged fit, a new stage or a jump of χ²ᵣ, and there Predict parameters (unchanged) restarts from its solution closest to the frame before among those at least a tenth as probable as the most probable one. A smooth series no longer gets steps from restarts (a linked two-sphere model jumped by a factor 2 in R₁ where only the beam tail's exponent had reached its bound). The table's new **Started from** column says “continued from frame n” or “restarted from Predict (why)”, with the rule that chose Predict's solution on hover; the saved table and record add `start_frame` and `predict_choice`. **Refine** and **Search** go on from their own result while χ²ᵣ falls by more than 0.1 % (at most 5 more runs, counted in the Run Log, the record and the report). **Fit New Frames in Fitting…** ticks **Watch for new curves** and starts once the model is set up; a map the watch begins includes the frame on screen when watching began; the Series map comes back with a project and after a crash; NXcanSAS files of fits mark their entries as data or model, and opened again offer the measured curves. Manual 3.9, 5.1, 6.1, 6.2, 6.5; *Physics and Methods* 9.8, 11.13, 14.2.
- **Analyze and GIWAXS.** Opening frames while others are listed no longer ends the program on a
  computer without a display (the Replace / Add to List question, and the other questions of Analyze, Batch
  Export, Sputter, Format Converter and the session, are now GIMaP's own question window). A CIF that names its
  space group without listing the operations gets them from the symbol (all 230 groups and the common settings);
  without that the phase gives positions only, says so in the Symmetry column and the report, and its assignments
  are tentative — it no longer lists forbidden reflections with wrong intensities. A phase is named after its common
  or mineral name or its data block, not its sum formula. The Results peak table has the phase, hkl and Δq of each
  peak. A pole figure whose fit ends at a bound leads with *not determined* and the Hermans f of the measured bins.
  The Normalisation, Corrections and intensity-correction sections head the Mask & corrections step, and the step
  says when the intensities are scaled. Geometry Calibration shows one RMS residual and names it (ring points with the
  tilt, ring radii without). Manual 5.2, 5.9, 4.3; *Physics and Methods* 3.4, 7.10, 7.11.
- **Predict parameters** reports least-squares values, sampled medians, interval sources, BIC weights and Monte
  Carlo errors. It flags high-q_z·R limits and departures from the validation point density. The MCMC check
  compares independently initialized ensembles and reports autocorrelation time and split R̂.

- **Calibration in the automatic analysis:** when the line positions choose another solution than the ring fit, the
  record gives the 1σ of that solution (before, the 1σ of the ring fit's first choice stood beside the chosen
  geometry), and the first choice keeps its own geometry and 1σ among the alternatives (before, its entry held the
  chosen geometry).
- **GIWAXS indexing and pole figures (Analyze ▸ Phases).** Give phases as a CIF (cell, symmetry operations, atom
  sites; |F|² from Cromer–Mann scattering factors) or a cell with its centring, at random or as a fibre texture
  ((hkl) parallel to the substrate or [uvw] along the normal): their reflections are drawn with hkl labels on the
  q map, the detector, the cake and I(q), several phases in their colours, optionally shifted for refraction in the
  film with the transmitted and reflected DWBA channels; a table lists hkl, d, q∥, qz, χ, m and |F|². Run Automatic
  Analysis assigns each ring to the nearest reflection within max(3σ, FWHM/2) (a *phase assignment* decision, the
  peak rows, a report section; `--phase FILE.cif` on the command line) and fits the pole figure of each analysed
  ring — Gaussian or Maier–Saupe about a direction plus an isotropic fraction, the missing wedge
  filled by the model — giving the oriented fraction, the FWHM and Hermans f with their errors next to the Hermans
  factor of the measured bins. The window exports the pole figure as CSV with a JSON record. Manual 5.9;
  *Physics and Methods* 7.10, 7.11.
- **In-situ series: online watching, a timeline, chained fits and a results database.** The arrow of **Watch** in
  Analyze pauses and resumes the watch, sets how long a new file must rest before it is read, adds every new frame to
  the Series map (also without Build Map or an export; only curves are kept), records every frame in
  `gimap_analysis/gimap_series.sqlite` and keeps a log of the files it skipped; **Fit New Frames in Fitting…** hands
  the exports to In-situ series. The plot under the Series map has a timeline — the χ² of every frame to the one
  before and to a reference frame, with stage boundaries, jumps and odd frames — and a click on it shows that frame.
  Fitting ▸ In-situ series can start every frame from the previous result and ask Predict parameters only where that
  chain breaks (a failed or unconverged fit, a jump of χ²ᵣ, a new stage; Predict's method is unchanged), add a backward
  pass, show a Flags column, draw the trend against time, and save the fits as NXcanSAS or into the results database.
  Compare ▸ Add ▸ **Series from a Results Database…** reads a recorded series without its frames. Manual sections 5.1, 5.6,
  6.5, 7.2, 12 and 13; *Physics and Methods* 11.12–11.14.
- **Fitting: several curves fitted together, the four-term DWBA with a known substrate, and an MCMC check.** **Fitting ▸ Fit Several Curves Together…** fits a list of curves with one χ², values shared or each curve's own, every curve with its own scale and background; **Analyze ▸ Send Both Cuts to Fitting** writes a frame's horizontal cut and its vertical cut (`<stem>_fit_input_qz.dat`, with its geometry) and lists both there. The vertical cut is computed in the four-term DWBA of spheres or upright cylinders on the substrate, point by point along αf, and holds the cylinders' height that a horizontal cut cannot see. Model's card *Grazing incidence and substrate* has a **Substrate** (Si, SiO₂, plate glass, Au from Henke's tables at 4.9–30 keV, or δ and β typed): with αi and αf the spheres of a manual fit are then in the four-term DWBA, and the line below names the level in use. Results ▸ Uncertainty and Report… has a **Posterior check (MCMC)** tab: a short ensemble MCMC run on the posterior of the solution in Model (Predict's own, or the last Refine or Search) beside the intervals it checks, with τ, R̂ and a verdict; a check only, it changes no value. The original three levels of Predict parameters retain their benchmark results. Checked against BornAgain 24.1 to 4 · 10⁻⁴ (horizontal cut) and 2 · 10⁻⁴ (vertical cut) with size distributions. Manual 6.2, 6.4, 6.6, chapter 13; *Physics and Methods* 9.17–9.19.
- **Sputter ▸ Analyze: Au and Ag on TiO₂ at any energy from 8 to 15 keV.** The TiO₂ network was retrained on images
  simulated at 8–15 keV and αi 0.25–0.55°, with optical constants that follow the energy (the earlier ones exactly at
  12 keV) and with parts of the detector cut away, so a TiO₂ scan in that range is analysed as usual at its own energy,
  Au included; before, only Au at 12 keV and Ag within 5 % of it were. It was checked
  on the reference scans at 12 keV and on simulated scans at other energies, angles and detector coverage. The earlier
  network stays the alternative at 12 keV, and the better of the two is shown. A TiO₂ scan at an αi outside
  0.25–0.55° gets a warning in the log. The package's report under **Details** now lists the model values for Si, polymer and Cu
  scans as well (before, only the direct readings). Manual chapter 13; *Physics and Methods* 12.1.
- **GISAXS cuts of your own, in q: bands, boxes, sectors and lines in any direction.** The Cuts step of a GISAXS
  frame has a **Cuts** table: the automatic Yoneda cut (the one Fitting takes) and vertical cut first, then as many
  named cuts as you add — horizontal bands (I(qy)), vertical bands (I(qz)), boxes (along qy or qz), sectors (I(qyz)
  in a direction from the direct beam) and lines in any direction with a width (I(s) along them). Add them from
  **Add ▾** or draw them on the detector image or the q map; type their position and width in q (Å⁻¹), exit angles
  (αf, 2θf) or detector pixels; rename, duplicate, remove, show or hide them. Each cut has one colour in the table,
  the plots, the detector view and the q map (where the automatic bands are now drawn too, and bands and boxes can be
  dragged). A cut averages the whole pixels whose centre q lies inside it, with the frame's error model; sectors and
  lines are binned one pixel wide. Cuts are kept in q (also in settings files, Batch Export and series), and a frame
  of another detector or geometry asks whether to **Keep Cuts** or **Remove Cuts** instead of using them silently.
  The CSV and `_analysis.json` of every cut state it in q (and αf or 2θf); those of the automatic cuts add the qz/αf
  and qy/2θf of their band edges. The automatic cuts and their numbers are unchanged; **Auto Cuts** now keeps the
  cuts you added (*Physics and Methods* 6.7).

- **Fitting keeps what it finds.** *Open Curve…* reads `.csv` curves — the command line's cuts, Analyze's curve
  tables and Fitting's own *Save ▸ Data and Fit* table — by the names of the header (q, I, σ; the q in nm⁻¹ of
  Fitting's table, not the second q in Å⁻¹), and asks for the columns (*Choose Columns*) when the header does not
  say. *Save ▸ Solutions…* (*Export Solutions…* in Results) writes every solution of Predict parameters — composition,
  probability, χ²ᵣ, flags and every value with its median and 68 %/95 % intervals — as CSV and JSON, with their
  curves and terms; *Save ▸ Data and Fit* adds them to its record, and the ± column shows half the 68 % interval of a
  Predict solution in Model. A project keeps the last fit, the solutions and the series' fitted frames (stale when
  the curve file changed). Predict shows its step (proposals, refinement, sampling of each solution), the time and
  an estimate; **Stop** keeps the solutions already sampled, marked incomplete (the numbers of a run are unchanged).
  After *Refine These Values* the results and the selector say *Refined from solution 1 (Refine)*; solutions of one
  composition are numbered (*#1*, *#2*) and show their flags. *Save Plot…* writes the plot with its residuals and
  error bars as PNG, SVG or PDF; the status line is one shortened line; Undo and Redo say what they took back.
- **Normalisation, a dark frame and the Lorentz factor in Analyze.** Mask & corrections ▸ **Normalisation** (every
  term off by default) multiplies each frame, after every other correction, by A / (t · M · T · d): the exposure time
  from the file header or typed, a monitor of the header (EDF keywords, the `Flux` of a Pilatus CBF, a NeXus
  `NXmonitor`, now read per frame) or typed, the transmission, the thickness (mm) and an absolute-scale factor; a sum
  of frames is divided by the sums of their exposure times and monitors. The section always lists the header values
  the frame offers and says by what the frame was multiplied. σ is multiplied by the same factor (photon counts stay
  Poisson, scaled); the unit of the intensity goes into the plots, the CSV column, an `# intensity:` line of every
  curve file, the fit input and the record (`normalisation`: the factor and each term with its source). A **dark
  frame** with its own scale is subtracted before the background (σ then from the pixel scatter). **Lorentz factor
  for peak areas** among the GIWAXS intensity corrections divides by GIXSGUI's L = 1/(cos αi cos αf |sin 2θf|);
  the radial curve then sums the weighted pixels. Ring orientation uses the mean intensities before this weighting. *Physics and Methods* 4.11, 4.12, 5.6 and 7.7.
- **The Analyze display.** In log display, pixels at or below 0 (a dark-subtracted frame) take the lowest colour
  instead of none, and the automatic limits come from the positive values: such frames no longer look black. In
  linear display the colour bar is drawn around the limits. The image is the widest panel, and **Panels ▾** hides
  the steps or the curves and results. Find Calibration Automatically no longer switches the right panel to Results,
  and the Results geometry says the αi in use (and the run's, when it differs). **Export Curves** names the
  curves of a cut region by the region's name.
- **Fitting: links and constraints, the uncertainty of a fit, a report, a tail that stays within the curve, and more
  models for manual fits.** In the Model step every value is one line (name, value, ±, min, max, fit and **=**), so two
  populations fit on one screen. **=** links a value to another (one σR/R or one D for two populations) or to an
  expression of others (`2*R_1`; parsed, never `eval`-ed); the card **Links and constraints** lists them, switches
  **Particles do not overlap** (D ≥ 2R) and takes inequality constraints (`D_2 >= 2*R_2 + 3`); linked values follow
  the others in every fit and get their errors by propagation; all of it is saved with the model and in the record.
  **Results ▸ Uncertainty and Report…** shows, after Refine or Search, the correlation matrix as a heat map with its
  values and the covariance errors, names the pairs with |r| > 0.9, draws the χ² profile of one value with its
  Δχ² = 1 interval, and writes a fit report (Markdown, HTML or text); the record of Save Data and Fit… gains the
  correlation matrix and covariance. The beam tail's ranges now follow the curve in Refine and Search (A ≤ 10× the
  largest intensity, w within 0.3 q_min–min(30 q_min, q_max), ν ≤ 6) — with the old ranges A ran to 10¹⁷ and more —
  and a tail at an edge or without a finite error is flagged; a series counts such frames as flagged. New for Refine
  and Search (Predict parameters is unchanged): the **Core–shell sphere** and, as **Interference**, the **2D hexagonal
  paracrystal** and **Hard spheres (Percus–Yevick)**, each checked against SasView's formulas or BornAgain
  (*Physics and Methods* 9.6, 9.14–9.16).

- **Geometry: the detector tilt is calibrated, no energy is assumed, `.poni` in and out, transmission frames.**
  Geometry Calibration fits pyFAI's rot1 and rot2 with the beam centre and the distance on points of the standard's
  rings (**Detector tilt: Refine rot1, rot2**, on with three or more rings) and saves their 1σ estimates in the
  instrument profile. On synthetic rings the tilt is found within 0.002°,
  and an untilted geometry keeps every q to 10⁻¹² (*Physics and Methods* 3.8). The calibration energy is no longer
  12 keV when the file states none: the field reads *Required*, Auto Calibration waits, and the record and profile say
  where the energy came from. Analyze's **Detector geometry** dialog has **Energy** beside the wavelength, a line saying
  where it came from (or that none is known: *Required*), and rot1, rot2, rot3. **Load .poni…** and **Export .poni…**
  (Geometry step, dialog, banner; Export Calibration… as `.poni`) read and write pyFAI PONI 2.1. A `.poni` beside the
  frames is used and named; a profile picked for frames of another size is no longer applied to another detector's
  frames (**Use “…” Anyway** in the banner); opening frames while others are listed asks **Replace** or **Add to List**,
  and frames of another detector are not added. Batch Export says where each folder's geometry comes from and stays
  off when no frame can have one. The new mode **SAXS** (SAXS/WAXS in transmission; Auto takes it for a calibrant without αi)
  gives I(q) and I(χ) round the whole ring with no horizon or Yoneda cut. The cursor readout shows q, q_y or q_∥, q_z,
  2θ, χ, αf, d and the pixel value on two lines.
- **The application around the pages: start-up, unsaved work, crashes, theme, log, command line.** A splash
  screen with the version and what is loading appears within a second (the window used to appear after 13–26 s
  with nothing on screen); Compare and Sputter are built when first opened. One GIMaP per user data folder
  (`gimap.lock`): a second start offers **Switch to It** (its files open in the running window) or **Start Anyway
  (Read-only Settings)**. Unsaved work puts `*` in the title; closing or opening another project asks **Save /
  Don't Save / Cancel**. Changed work is autosaved every 2 minutes and after each long job to `autosave/` in the
  user data folder, and after a crash the next start offers it back. A theme or font-size switch restyles the
  windows, not every widget once per ancestor: from 20 s with the window frozen to 2–3 s;
  the font-size field applies after the last click. `logs/gimap.log` (rotating; also under `pythonw.exe`) and
  `logs/crash.log` (native crashes) join `errors.log`: **Help ▸ Open Log Folder**. `python main.py FILE…`, the
  `gimap` command of `pip install -e .` and `--version`. The settings of older versions are imported once, into
  the default folder only and never a session (a `GIMAP_HOME` folder imports nothing). Also: the “Use the set-up
  of your last session?” note is not offered after a project was opened; an old note never covers a newer status
  line; a file or project that could not be opened leaves Recent; splitter positions are remembered; a window
  smaller than a page scrolls it instead of cutting it off; `F1` opens the manual at the chapter of the page shown.
- **A sphere too large for the form factor at q_z = 0 is flagged.** Predict parameters fits a cut at q_z = 0 (the
  effective interface) unless it is given the cut's angles; for spheres that holds within about 5 % of R only up to
  q_z·R ≈ 1.7 (on the four-term DWBA benchmark the median error of R is 15–29 % above it, with both angles below
  10 %). A solution fitted at q_z = 0 whose sphere or random cylinder has q_z·R above 1.7 at the cut's
  q_z = k(sin αi + sin αf) now has the flag *qzR* (*R: q_z·R is above 1.7 at the cut's q_z, … biases the radius,
  usually too small; give both angles of the cut …*), in English and Chinese. This flag applies to first-level fits
  with a measured q_z supplied for flags (*Physics and Methods* 9.13).
- **Curves as NXcanSAS (HDF5), for SasView and other NeXus programs, and back into Fitting.** Analyze's Export
  step has **Also as NXcanSAS (.h5)** (remembered; it applies to Export Curves, Save the Curves of the Plot and
  Export New Frames While Watching): `<stem>_nxcansas.h5` holds the curves against q, one SASentry each (NeXus
  definition NXcanSAS 1.1), titled with the frame, the curve and which q its Q is — a horizontal cut keeps its
  signed qy —, with Q in 1/angstrom, I, Idev = σ, the wavelength, distance, pixel size and αi, and the record of
  `_analysis.json` as a note of SASprocess; I(χ) and 2θ curves stay CSV only. Batch Export has **Each frame: its q
  curves as NXcanSAS (.h5)** (`nxcansas/<frame>_nxcansas.h5`), the command line `--curve-format csv|nxcansas|both`
  (default csv; `curves_nxcansas.h5`), and Fitting's **Save Data and Fit…** the type NXcanSAS (the points fitted and
  the model, Q in 1/nm). Fitting opens NXcanSAS `.h5` files of any program: Q in the unit the file states (1/m is
  converted), Idev as σ, the points its mask leaves out left out; a file of several curves asks which one, and
  **Import Curves…** takes all of them. SasView's reader (sasdata 0.11) opens the files GIMaP writes, with their
  titles, units, σ, wavelength, distance and αi.
- **The benchmark files of Predict parameters are the ones the paper names.** `tools/benchmarks/` now holds the
  final runs under the names of the paper's table (`posterior_recovery`, `posterior_extended`, `posterior_dwba_tp`
  / `_born` / `_eia` with `posterior_dwba_pairs.json`, `posterior_own`, `posterior_floor03`, `posterior_floor08`,
  `posterior_amplitude100`, `posterior_timing`): the summaries beside the scripts and every cut of every run in
  `tools/benchmarks/per_cut/*.json.gz`. All were made with one version of the fitting code (git tree 7e68831a,
  commits 2eb0243 and 7179b85). Results of earlier code and of the removed fit1d and V5 methods moved to
  `tools/benchmarks/history/`. *Physics and Methods* 9.13 and 10.3 (English and Chinese), the network's
  `MODEL_CARD.md` and the README of the folder quote these runs, their tables printed from the files by the new
  `tools/benchmarks/summary_tables.py`: on the 200 held-out curves the P90 of R is 10 % and 14 % (the documents
  said 17 % and 23 %, from an earlier run), the true composition is the most probable solution's in 88 % and 65 %,
  and the extended set has 600 curves. "True composition most probable" is judged on the most probable solution,
  and the documents now say so. Predict parameters itself is unchanged.
- **Fixes (fitting, command line, records).** *Fitting:* a Refine or Search that could not
  beat its start now says *did not improve on the start values* instead of *converged* and gives no errors; points
  whose σ is zero, negative or missing are left out with their number (before, one such point silently dropped
  the whole σ column while the card still said *σ from the file*); a curve with fewer points than free values
  plus one, or without an intensity above zero, is refused with the reason; a file that states no unit of q
  always says *Unit of q assumed: … (not stated in the file)*, in the card, the status line and Results; rows
  with NaN or inf are counted and said like rows that are no numbers. *Command line (`tools/gimap_agent.py
  auto`):* `--incidence-deg` outside (0°, 90°) and a `--calibration` file that does not exist end with exit code
  1 before anything is read; a calibration the search took from another folder than the frame's is an open item
  with its path (exit code 2, before: Status OK); a `.poni` that names a detector of another shape than the frame
  (a Pilatus 300K file on a Pilatus 1M frame) is not used — *the calibration does not match this frame*; a
  GISAXS symmetry axis more than 100 px from the calibrated centre is not applied, and one that cannot be found
  is an open item; a calibration with too little ring support is not used (*Unverified calibration*, exit code 2); a
  peak search whose calculation fails fails its frame (exit code 1), while a peak search left out for too few points
  and a header wavelength that differs from the calibration are notes in the report (exit code 0). *Records:* the headers of the run's CSVs are ASCII with one spelling of the units
  (`qy (A^-1), I, sigma`; before `qy (Å⁻¹)`, which numpy on a Chinese Windows could not read) — scripts that
  matched the old header need a look; `report.md` states pixel size and energy, defines the *asymmetry* of the
  symmetry axis and names the disorder σnn/D as Fitting does (before σD/D = σnn/D / √(2π), another number);
  `geometry.critical_angle_deg` is `null` when none was given; the manual says that `geometry` is what q was
  computed with and `calibration` the file as read. `--language zh` translates the section headings only: its
  help and the manual now say so.
- **Predict parameters: one χ²ᵣ per solution, every population shown, plainer notes.** A solution now has the same
  χ²ᵣ wherever it appears — the Fit page's status line, table and Fit details, the automatic analysis's table,
  report, CSV and JSON, Batch Export's table — computed over the points Predict fitted, and each place says how
  many those are (*596 of 598 points; 2 below the network's q window*); a Refine afterwards says when its χ²ᵣ is
  of other points. The reports' former χ²/N (a mean over all points) is gone: `chi2` in the saved tables and
  records is this χ²ᵣ, and its definition is in the tooltip of the symbol. With two or three populations the
  headline, the tables and the model question give every R and D in the order of the radii
  (`R = 3.06 / 6.02 nm, D = 49.4 / – nm`). Fit details and the report give the value that is in Model with its 68 %
  interval (`R 4.56 [4.56, 7.52] nm`, enough digits to tell them apart; never a median) and say when the value lies
  at the edge of its interval; probabilities are stated as relative to the compositions tried, and one composition
  tried shows none. Every quantity has one name, that of the Model table (Tail A, Tail w, Tail ν, σ_q, Scale,
  σR/R (1)), in flags, tables and reports; a term that is absent (Tail A = 0) is no longer flagged, the notes about
  background, tail and resolution follow the others in one paragraph, a free value without an error shows “–” with
  the reason, and “1 solutions” is “1 solution”. Automatic-analysis records gain `points`, `flags` and
  `more_warnings` per solution; scripts that read the old `warnings` texts or `ν_Res` names need a look.
- **Fitting reads curves the same way everywhere.** Files whose header states no unit of q are read in Å⁻¹ on the
  Fit page and in the 1D Predict window alike, and a warning next to the result names the assumed unit and how to
  change it when the q range is implausible. A curve without σ gets the same estimated relative σ in both places,
  files with a title line open in both, and negative or zero intensities are counted and reported.
- **Automatic analysis and records.** An incidence angle remembered from the last session is used only with the
  instrument profile it was set with and is never saved into a profile; for another detector GIMaP asks again and
  offers the old value. Saved reports and the CSV files exported in the window name the GIMaP version, the input
  file's SHA-256, the calibration file and instrument profile, mask and corrections; the peak table gives ± and
  marks poor fits; sizes in `report.json` carry their unit, and `.edf` standard images can be calibrated from the
  command line. The q map is no longer finer than the detector (no holes on tilted or small frames) and opens on
  the measured area; a file-header distance more than 5 % from the calibration is a point to check; a calibrant
  frame in transmission is recognised and no particles are fitted to it; a neighbouring folder's calibration made
  for another detector is not adopted.

- **Command line (`tools/gimap_agent.py auto`): frames no longer overwrite each other, and a run can be traced
  to its inputs.** Each frame has its own folder (frames of one name in different folders used to share one;
  they now get `<name>_<folder>`), linked from `summary.md`, whose open questions keep every frame's items and
  name the frames. A frame argument may be a pattern (expanded by GIMaP when the shell does not, as in
  PowerShell) or a folder (every detector image in it); an `--out` folder that holds the summary of an earlier
  run is refused unless `--overwrite` (which removes only the frame folders that summary lists). `--mask FILE`
  applies a mask as Load Masks reads it, and every report says which mask was applied or that none was.
  `report.json` now holds the UTC time, the options as given (the notes too), every input file (frame,
  calibration, mask, background) by path, size and SHA-256, Analyze's record of the frame and, for a model
  fit, the network, the SHA-256 of its weights and the seed; `summary.json` is an object (`software_version`,
  `created`, `options`, `arguments`, and the former list as `frames`); `fit_solutions.csv` starts with the `#`
  lines of the curve tables. Reports have one language (English; `--language zh`, and the program's language in
  the window) instead of headings in both. The fit is announced as taking "some seconds to a few minutes", not
  "about 25 s". Physics and Methods 14.10 describes the record; sections 2.1 and 5.2 state the solid-angle
  factor as coded, (L/|t|)³, which is cos³ 2θ only for an untilted detector. `tools/benchmarks/cut_model_checks.py`
  has `--out` and refuses to overwrite its stored summary when an optional comparison was skipped (`--force`).
- **Fitting has one network method, Predict parameters, so the choice is simple.** The Fit step offers **Predict
  parameters** (GIMaP's network, its posterior and least squares), **Refine the values in Model** and **Search the
  ranges, then refine**; an unfitted GISAXS cut gets Predict parameters. Under Predict, **Particles** is *The
  particles in Model*, *Spheres and upright cylinders (1–2)* or *Any particles (1–3)*; there is one way through
  (no *Options ▸ Predict: the solutions* any more), and without σ in the file Predict takes a relative σ from the
  scatter of the curve about its trend. On one core it takes about 5 s per curve with the composition given, about
  25 s choosing among one or two populations, 30–70 s among one to three of spheres and upright cylinders, and a few
  minutes when random cylinders are among the choice (*Any particles*: 20–30 s per least-squares fit). **The fit1d kit and the quick
  physical fit are removed:** *Predict parameters (fit1d)* with `utils/gisaxs1d_gui_kit` (about 62 MB) and the
  dependency `threadpoolctl`, *Find the particle shape (no AI)*, and the *Physical fit (numerical)* and *fit1d*
  methods of the 1D Predict window, which now has the one method (its settings: composition, q unit and sides, the
  cut's q_z, the σ of files without one). Settings and projects saved with a removed method open with Predict
  parameters (fit1d's cut qz becomes the window's **Cut qz**). The benchmark scripts that compare against fit1d run
  with a copy of the kit you give them (`tools/benchmarks/README.md`).
- **Predict parameters: intervals that hold the refined value, and a posterior that converges on measured
  cuts.** The posterior around a solution is now sampled in up to eight rounds, the later ones over all values
  together, so a spread at its bound that trades against the radius, or a bright cut the model describes only to a
  few per cent, no longer leaves the weight on a handful of samples (the *few effective samples* note and the
  comparison by BIC become rare). Every 68 %/95 % interval holds the refined value and stays inside the value's
  range: a relative spread is never given a negative limit, and a length no longer gets limits orders of magnitude
  apart. A value the curve does not see (the shape of a population whose amplitude is 0) is shown without an error
  where it had an error of 0, in Fitting's own fits as well.
- **The automatic analysis fits with Predict parameters.** Run Automatic Analysis, Batch Export's *Particle model
  of the horizontal cut*, Process with AI, `tools/gimap_agent.py` and the MCP tool `fit_horizontal_cut` fit the
  horizontal cut with Predict parameters: without a composition the network chooses among one or two populations
  of spheres and upright cylinders, with or without a paracrystal (random cylinders only when given as the
  composition). The run reports the most probable solution with its
  probability and the 68 % intervals of R, h and D (*fit intervals*); the fit table has a probability column, and
  **Save Fit Table…** writes the probability and the intervals. When another solution has a probability of 0.2 or
  more, the run asks which model you expect (**model**); a reported value at a bound of its range is a point to
  check, and χ²/N above 10 a poor fit, as before. 2π/q\* no longer starts the fit (it stays a result of its own),
  and the solutions are no longer ranked by the Huber misfit with the rule of 10 % of χ²/N. Batch Export takes
  from some seconds to a few minutes per frame and needs no start values for the particle model. On the public GALAXI example the earlier first-level fit
  reported an upright cylinder with a paracrystal next to a second upright cylinder (R = 3.17 / 6.15 nm, D = 44 / –
  nm, χ²ᵣ 1.07, probability 0.39) and asked for the model, two more solutions being about as probable: for these
  spheres, fit a sphere in Fitting (manual, section 1.3).
- **Fitting ▸ Predict parameters (new):** GIMaP's own network finds the particles of a 1D GISAXS cut and their
  values from the curve. It proposes compositions (one to three spheres, upright or random cylinders, with or
  without the paracrystal) and values; Fitting's model weighs them against the measured points, and every solution
  is refined by least squares. Each solution comes with its probability and the 68 % interval of every value
  (**Results ▸ Fit details… ▸ Posterior of this solution**, and the column **p** of the solutions). The network
  (about 13 MB, in the repository and the packages) was trained on simulated cuts of Fitting's model and runs with
  numpy; GIMaP checks it against the SHA-256 of its record. It is also the one method of the 1D Predict window and of
  the In-situ series' **Predict each frame**. With both angles of the cut in Model, spheres have the direct and the
  exit-reflected path with a free effective reflection coefficient r (the network was trained on such cuts too), so
  the waves the surface reflects are taken into account. Physics and Methods 9.13 describes it and its benchmarks: on
  fit1d's 200 held-out curves its most probable solution has the true composition in 88 % / 65 % of them (fit1d's
  own physics / with beam tail and roughness; fit1d 69 % / 30 %) and a listed solution has it in 96 % / 84 %, with
  median errors of 0.5–0.7 % in R (fit1d 0.5–1.0 %) and a 90th percentile of R of 10 % / 14 % (fit1d 7.1 % / 19 %);
  on 600 curves of one to three populations 69 % / 58 %, 90th percentile of R 28 % / 45 %. Its intervals allow
  Fitting's model an error of 5 % of the intensity at every point (the fit and χ²ᵣ keep the curve's σ), and its 68 %
  intervals hold the truth in 58–91 % of the cases on the 200 curves (fit1d's errors 26–70 %). (These are the final
  runs of `tools/benchmarks/`, printed by `summary_tables.py`.) Besides the network's most probable modes it refines three modes of its tempered weights and, for two or
  three populations, starts at their degeneracies (another R at the same D, the paracrystals of two populations
  exchanged); choosing the composition it tries the network's four most probable and the most probable of every
  number of populations. The true solution is among those listed in 93 % and 86 % of these curves. Drawn with the
  four-term DWBA on Si, spheres beyond q₊R ≈ 1.7 (R ≈ 3 nm at α_i 0.4°, 12 keV) come out 4–7 % off in R (median)
  with both angles, and the true composition of such curves is the most probable in 50–70 %; with the q_z alone
  11 % (q₊R 2.3–3.5) to 40 % off (most probable in 3–8 %). With both angles
  Predict takes about 2.4 times as long, and on a curve without a reflected wave a smaller sphere with a large |r|
  can fit as well (`posterior_recovery.py --scattering dwba --cut two_path`, Physics and Methods 9.13).
- **1D Predict: General V5 and Single RC specialist removed.** On fit1d's 200 held-out curves V5 recovered R with a
  median error of 32 % and D of 22 % (20 s per curve); Predict parameters 0.6 % and 0.0–0.1 %. Settings saved with
  a V5 method open as Predict parameters. Fitting's *AI proposal (1D Predict)* is replaced by **Predict
  parameters**. 1D Predict no longer needs TensorFlow, and `modules/Fitting_1D_Model/Workflow_v5` (about 56 MB) is
  gone from the repository and the packages.
- **Sputter: the earlier method is removed.** Predict with its PyTorch networks, the Size Trend, Literature,
  Structure Sketch and Reliability tabs, the island height from the q_z fringes and Show in Analyze are gone; GIMaP
  no longer installs PyTorch. Sputter is Analyze on the main screen; a result folder of Predict no longer opens.
- **Sputter ▸ Details** shows only what Analyze uses: Sample and geometry, Analyze options, Static Frames and More
  options (mask, sample roll, where results go), and at the right **Windows** (the solution shown, one row per time
  window, copyable), **Report** (the networks used and tried, the mode, the mask, the run time, and `REPORT.md`) and
  **Logs** (the log of each step) for the result on the main screen.
- **Sputter, deposition rate:** a unit beside the rate, **Å/s** (the default, as a quartz balance shows it) or
  **nm/s**; a rate at the sample above 1 nm/s or below 0.005 nm/s asks whether the unit is right before Analyze
  runs, and the line under the bar gives the nominal thickness reached at the last frame. A rate remembered before
  is in nm/s.
- **Sputter:** the joint fit of the whole scan (every window refined together, smooth in time) is a solution of its
  own, *Joint fit (whole scan)*, shown first when the package made one.
- **Sputter ▸ Analyze, polymer and Cu samples (mode auto / refine):** the evolution no longer jumps from window to
  window. The two networks of a kind are compared on their candidates, and the better one is fitted over the whole
  scan at once: one metal-amount factor for the scan, sizes, coverage and amount that do not decrease, smooth in
  time. Windows are no longer refined one by one, and only one network is fitted, so a 60 s scan takes about a
  quarter of the time it took before (about 20 min instead of about an hour on a small office PC).
- **Sputter ▸ Analyze:** when the joint fit of the whole scan could not finish (it is tried once more with fewer
  processes when memory runs short), the result says so in the line above the window selector, in the warning
  colour: the solutions shown are the network's, and the evolution can jump between windows.
- **Sputter ▸ Analyze, faster import and a result first:** every frame is read from disk once (three times before),
  and only the frames the analysis uses are read: the first 30 s, the last seconds and the time windows with a
  margin — on a long scan a fraction of the frames, with exactly the same values in every window. For polymer and Cu
  samples the network's result (its solutions and their time path) is on the main screen within minutes, marked as
  preliminary, while the joint fit of the whole scan runs; the joint fit replaces it when it is done.
- **Sputter, speed of an analysis:** **Details ▸ Analyze options ▸ Parallel processes** — *Automatic (N)* (the
  default, from the cores and the free memory) or a number you choose, kept for the next session and used by Static
  Frames too. The live view says how many processes run and, with a newer analysis package, how long reading the
  frames from disk takes per frame; when the disk is the slow part (a USB or network drive, or a virus scan of every
  file) it says so and suggests copying the scan folder to a local SSD. **Details ▸ Report** adds *Time per step*.
- **Sputter ▸ Analyze says what it is doing now:** one line at the top of the live view, in the job status and,
  under the preliminary result, on the main screen — for example *Reading frames: 400 of 1,200 · about 4 min left*,
  *Network cu_v4: drawing the candidates with the forward model, window 7 of 24*, *Joint fit: iteration 2 of 6 ·
  median fit deviation 11.3 · 5:40 so far, about 11 min left*. While the joint fit runs, its current solution is
  drawn dashed over the preliminary result's evolution after every iteration, until the final result replaces it.
- **Sputter: the growth laws as a prior of the joint fit.** **Details ▸ Analyze options ▸ Growth-law prior**: **Auto** (the default) keeps D and R near the growth laws of the metal on its substrate before the film forms for Ag on PS, where it was validated on held-out scans, and not for the other systems; **On** and **Off** decide for every system. Only the joint fit uses it (*Physics and Methods* 12.1 gives the terms). **Details ▸ Report** and the export's `METHODS.md` say whether it was used. An older analysis package gets **On** or **Off** as an option it does not know: keep **Auto** with it.
- **Sputter: a damaged frame no longer stops the import.** A frame file that cannot be decoded (cut short on disk, for example) is left out, and **Details ▸ Report** names it in the row of the import; before, the whole scan could not be analysed.
- **Sputter: the model split into its physical terms, and the growth process.** With a newer analysis package the
  switch beside the window selector has **Components**: the model image of the solution shown split into its terms
  (grains and islands, large clusters, film fluctuation and network, voids under the film, substrate seen through the
  metal, fluorescence, beam-path background; on porous TiO₂ the clusters in the pores and on the cap and the metal
  network in the pores), each with its share of the counts, and the shares over the scan. The evolution shows the
  stages of the growth (separate islands, coalescence, continuous film, after the deposition) as bands, and the new
  tab **Details ▸ Growth Process** lists the stages, the growth laws against the metal amount (coverage 0.5 and film
  formation at, D = D₁ h^p and R = R₁ h^q before the film, D after it, coarsening after the stop) beside the range of
  the same metal on the same substrate, and the shares of the terms per window. Results of an older package say that
  they have none of this.
- **Sputter ▸ Real Space:** a solution with a continuous base layer is drawn as a closed film: the top view is the
  metal of the layer over the whole square, with the grains as relief on it, and the line says *Continuous film …
  nm, grains on top: …*.
- **Sputter ▸ Analyze** starts up to 16 workers (two cores left free) and no more than the free memory holds after
  1.5 GB, 0.3 GB each.
- **Sputter: the continuous metal layer t_b.** A result of a newer analysis package shows the thickness of the
  continuous metal layer under the grains (0 while they are separate islands): a tile *Continuous layer t_b*, a
  dark-gold curve in the evolution (and in the joint fit's dashed overlay) and a column of **Details ▸ Windows**.
  Older results, which do not list it, show none of these.
- **Sputter ▸ Analyze, the steps as a tree:** with a newer analysis package the live view lists every step and
  sub-step like a task list (○ to come, ● at work with what happens now under it, ✓ done with what it found, ✗ failed,
  – skipped; done steps fold their sub-steps). A step marked › shows what it found: the beam centre and the pixel mask
  on the detector, the frames read, the start of the deposition, the time windows, the networks compared, the joint
  fit's iterations and solution. **Steps** beside the preliminary result's note opens them again; after the run
  **Details ▸ Steps** shows them for the result.
- **Sputter ▸ Analyze, the joint fit at work:** with a newer analysis package the line says how far an iteration
  has come, several times a minute — *Joint fit: iteration 3 of 6 · derivatives: 12 of 20 windows · 6:12 so far,
  about 9 min left* — with the time left from the pace of its windows.
- **Sputter ▸ Analyze, storage:** the frames Analyze imports go to a local folder (`%LOCALAPPDATA%\GIMaP` on Windows,
  `~/Library/Caches/GIMaP` on macOS), no longer the roaming user data folder; imports kept there by an older GIMaP are
  still used. They are limited to 5 GB together by default (the least recently used are removed first, never the one
  in use, never a result); **Details ▸ Storage** lists them with their size and last use, removes chosen ones or those
  unused for some days, and sets the limit.
- **Sputter ▸ Analyze, when nothing happens:** the clock line of the live view says how many of the analysis's
  processes are at work now (*Running for 03:12 · Processes: 16 · 14 at work now*), and a line without a count of its
  own says how long the run has been at it (*Starting network cu_p5 (the first of 2 to compare) · 0:45 so far*). When
  none of the processes has computed or read for a minute and the package has said nothing, a note across the live
  view says that it has most likely stopped on an error and will not go on, with the last line of its log, and
  **Stop Analysis**; the line at the top and the job status say *No progress for 1:10: the analysis package's
  processes are all waiting*. Before, such a run showed the same line for ever.
- **Sputter ▸ Analyze away from the networks' wavelength runs to the end.** A Cu scan away from 0.105 nm (or any scan
  away from its networks' wavelength by more than 5 %; Au away from 12 keV) is analysed with optical constants
  computed at its own energy, the networks giving only the starting solutions and **Auto** picking **Refine**; a photon
  energy outside 4–30 keV is refused when the scan is imported, with the reason. Before, such a Cu analysis waited
  without ending (manual chapter 13 says what this means for the result).

- **Checked against pyFAI:** on the four public frames, every pixel's q, 2θ, q∥ and q_z agree with pyFAI to
  10⁻¹³, and the azimuthal I(q) to 10⁻⁷ on the same pixels and bins; pyFAI's Σ I / Σ F differs from GIMaP's mean of
  I / F by up to 1.3 % on a frame close to the sample (Physics and Methods 3.7, 6.1;
  `tools/benchmarks/pyfai_comparison.py`).
- **Analyze, refraction (optional):** with the film's critical angle (**Corrections ▸ Refraction in the film,
  αc**, or `--critical-angle-deg`), q_z is the one inside the film, k(√(sin²αf − sin²αc) + √(sin²αi − sin²αc)); q∥
  does not change, pixels below αc are left out of what uses q_z, and the record, CSV headers and report say so
  (Physics and Methods 2.6). Off by default.
- **Fitting, D ≥ 2R:** a fit keeps the paracrystal's distance at or above twice the mean radius, so the particles
  do not overlap (D could fall to 1 nm before); a D at 2R is reported at its lower bound (Physics and Methods 9.6).
- **Lighter install:** `requirements.txt` is the core (Analyze, Calibration, Fitting with Predict parameters, Series, Batch
  Export, the automatic analysis, XRR, Sputter, SEM). TensorFlow (research training only),
  BornAgain and the AI clients are optional: `requirements-tensorflow.txt`, `requirements-bornagain.txt`,
  `requirements-ai.txt`, all of them `requirements-full.txt`. GIMaP starts and opens every workspace without them,
  and a feature that needs one says which file to install. `Start_GIMaP.bat` and the portable packages still set up
  everything.
- **Earlier 1D models removed:** the Keras models K1–K4 of 1D Predict (`k1_k2_k3_k4_phys`, `saved_model_K3K4`,
  22 MB) and their research code `utils/ML_Fitting_1D_GISAXS` (490 files). 1D Predict runs GIMaP's own
  network (Predict parameters). A folder of an earlier model is refused with what to use instead.
- **1D Predict, Use current curve:** the curve of Single analysis, as the page selects its points: the halves chosen,
  the fitting range (|q|) and the points left out. Before, it took every point of the halves chosen. The former
  Fitting pages, built but no longer shown, are removed.
- **Fitting, beam tail:** the term A / (1 + (|q|/w)^ν) is labelled what it is, the empirical tail of the direct
  and reflected beam (**Background and beam tail**, **Tail A / w / ν**; it was the *resolution peak*). The q
  resolution is σ_q. Keys and records are unchanged (`res_amplitude`, `res_width`, `res_exponent`).
- **Tests against pyFAI and pygid:** q, 2θ, q∥ and q_z at fixed pixels of the four public frames are checked
  against stored pyFAI and pygid values to 10⁻¹¹ Å⁻¹ in every test run, without either program installed; the P08
  ring positions are now held to 0.0025 Å⁻¹ (was 0.01).
- **Checked against pygid and BornAgain:** every pixel's q∥ and q_z agree with pygid to 10⁻¹⁵ once its pixel
  convention (pixel i at i·p, half a pixel from pyFAI's centre) is taken into account. On the public GALAXI frame,
  Fitting finds the same sphere radius and spread on the measured cut as on BornAgain's model of it simulated on that
  cut; the cut does not determine the distance D (Physics and Methods 3.7, 9.10).
- **Fitting, q resolution:** σ_q in *Background and resolution peak* (0, off, by default) convolves the particle
  terms with a Gaussian in q, so an ordered film's peak width is not read as disorder (Physics and Methods 9.2).
- **Fitting, Coupling:** a particle with Distance D has *Coupling* LMA (P·S, as before) or DA (P + |⟨F⟩|²(S − 1):
  sizes independent of positions), so the part of a size spread that the spacing does not modulate is described by
  the particles themselves instead of a further population (Physics and Methods 9.5, 9.11).
- **Command line:** every CSV of `tools/gimap_agent.py` begins with `#` lines that give the release, each input
  file with its SHA-256 and the geometry, so a curve says where it came from without `report.json` beside it.
- **Fitting, mean of both halves:** the q > 0 half gives the |q| points, as in Analyze and the Series map, so one
  cut gives one mean curve in every page (Fitting took the half with more points: a point more or less).
- **Fitting, results:** each particle's radius by number (microscopy counts particles; Fitting's spheres
  and random cylinders are weighted by intensity) and σ_nn/D, also in the exported record (`derived`). For a broad
  sphere distribution (σ_R/R above about 0.2) the radius by number is *not defined* (Physics and Methods 9.3).
- **Geometry Calibration:** the beam centre and distance have 1σ estimates in the calibration record,
  the result tooltips and the instrument profile's source. Physics and Methods 3.3 gives the estimator for each ring count.
- **Analyze, a tilted detector:** the rotations of a `.poni` (pyFAI's rot1, rot2, rot3) are part of the
  geometry. Every pixel is placed where pyFAI places it, so q, χ, the exit angle of a row, the solid angle and the
  polarisation factor are those of the tilted detector (on the Xeuss example |q| changes by up to 6.3 %; it now
  equals pyFAI's to 10⁻⁹). The tilt is a decision of the automatic analysis instead of a point to check, and the
  record has `rot1_rad` … `rot3_rad` in `geometry`. Physics and Methods, section 3.7, is rewritten.
- **Analyze, records:** `<stem>_analysis.json` lists every input file by name with its SHA-256
  (`input_sha256`: the source, its module or data files, and the frames summed with it), so a curve can be traced
  to its frames on another computer, where the folders differ.
- **Fitting, records:** the source of a curve is recorded with its file name and SHA-256.
- **Physics and Methods, section 9.12:** a record of fit1d (removed in this version) — its model and how well it
  recovered known parameters on 200 curves it had never seen, against which section 9.13 compares Predict parameters
  (the benchmark is `tools/benchmarks/fit1d_recovery.py`, with an independent forward model).
- **Fitting, spheres in grazing incidence:** a new card in Model, *Grazing incidence and substrate*. By default
  nothing changes: spheres are evaluated at q_z = 0 (the effective interface approximation, no substrate
  needed). Entering αi, αf and λ of the cut evaluates spheres as the direct plus the exit-reflected path with a
  free effective reflection coefficient |r|·e^(i·arg r); the results then show q₊R of each sphere. Physics and
  Methods has new sections 9.10 (why upright cylinders are
  exact in this approximation and spheres are not, with examples on Si and on a polymer film) and 9.11 (what each
  population of the usual three-population fit takes up).
- **Fitting:** parameter limits and fixed values are enforced by Refine and Search, including linear
  intensity/background terms; a value at the edge of its range is named, never widened by itself. Complete
  solutions can be switched as a whole from the result dropdown; components are available in the curve's
  right-click menu. Detailed diagnostics move to **Fit details…**.

- The **Sputter** workspace opens on a new **main screen**. **Analyze** (scan folder, metal, substrate and
  deposition rate in one input bar) runs a separate analysis package and shows, window by window, the measured
  image beside the model image of a solution, the solutions to choose from (the network's candidates and the
  refined one, each with its fit deviation), and the radius, height, distance, gap, size distribution width and
  coverage of the solution shown with their evolution over the scan. The solution shown first is the one a smooth
  evolution over the whole scan selects; a choice of another one is kept with the result. **Open Result…** shows a
  folder analysed before. Everything the page held before — the geometry, **Predict** with the networks that
  come with GIMaP, **More options** and the five tabs — is in the second view, **Details**, and works as before;
  the scan folder moved into the input bar, and the metal is one choice for both methods.
- Sputter main screen: **Patterns | Real Space** beside the window selector draws the solution shown in real space —
  a cut through a row of grains with the base layer under them, and the view from above — at the radius,
  distance, size distribution and height of the solution, in nm; touching grains are drawn as one piece and the
  picture says whether the grains are separate, coalescing or percolated. Results on porous TiO₂ show their own
  values (island radius, relative; island, cap and film shares; the correlation lengths of the metal in the pores),
  and Real Space draws the TiO₂ layer with the metal in its pores, the cap on the particle tops and the clusters.
  **After Deposition** (the input bar) analyses samples measured after their deposition, a whole folder of them at
  once, into series the main screen shows along the nominal thickness.
- The analysis package of Sputter ▸ Analyze and Static Frames comes with GIMaP (`utils/sputter_client`): nothing
  has to be chosen. **Choose Folder…** or `GIMAP_SPUTTER_CLIENT` still use another package; a folder named so that is
  not an analysis package (chosen once and moved since, or the wrong folder) is passed over for the one that comes
  with GIMaP, and the Analysis package line says why. It is under the MIT License (`utils/sputter_client/LICENSE`).
  Without a mask file it uses the pixel mask its network was trained with (Cu on PEO: the P03 mask of 2021; before,
  Cu on PEO failed at predict with "cache mask …, IAM_PIXMASK requires …"), and a mask file you choose is accepted
  by every network. The package also masks what the frames themselves show to be unusable - dead and hot pixels, the
  beamstop and its holder - on top of the mask (an automatic mask; the tooltip of the result's name says which mask
  the frames were read with).
- Sputter ▸ Analyze: the networks for Ag on polymers and for Cu on PEO were trained again with random extra masks
  (blocks like beamstops, lines like module gaps), so their answer hardly depends on which pixels are masked - another
  beamtime's mask or the automatic one. With 10 % more of the pattern masked, the first radius they give moves by
  3 % (polymer) and 1 % (Cu) instead of 7 % and 19 % (median over real windows). On the reference scans the best
  candidate fits as well as before or better (fit deviation 0.82 of before on average for the polymer scans, 0.94
  for the Cu scan; the first Cu candidate 1.07). The TiO2 network and the two networks of Static Frames were trained
  the same way: their candidates fit the reference frames clearly better than before (fit deviation 0.61 of before
  on 13 TiO2 scans, 0.78 on 211 static frames). The Si network is unchanged. Static Frames use the automatic mask too, so frames of another detector size are read
  instead of failing on the mask.
- Sputter: Cu is Cu. The metal list says Cu (no more "approximated with the Ag model"); Analyze reads Cu with its own
  networks, and the earlier method (Predict), whose networks are for Ag and Au, does not run for Cu and says so.
- Sputter ▸ Analyze reads scans whose first frames are empty (the X-ray shutter opened after the detector started):
  the automatic beam centre is taken from frames with counts only, where before one empty frame among those it looked
  at made it fail ("No supported specular-centre candidate"). Frames on a network drive that its sync client holds
  for a moment are read again (a few tries) instead of failing the import.
- Sputter ▸ Analyze: a new **Substrate** choice, **Polymer**, for a polymer film of another or unknown kind (a block
  copolymer, for instance): the model describes every polymer as one film layer, and which polymer it is changes the
  metal's sizes by a few percent. Cu runs on every polymer and Ag on PEO too. The Cu network was trained again with a
  second scan (Cu on a block copolymer, grown to a closed film): on that scan the network alone fits clearly better than
  before, and Analyze still runs the earlier Cu network next to it and keeps the better of the two for each scan.
- Sputter ▸ Analyze, Cu: a closed Cu film (from about 10 nm) is fitted much better. Its exit-angle fringes come from the
  whole film thickness; the model now describes the film as a dense layer under small grains, with lateral fluctuations
  through the whole film whose size spectrum is that of a continuous film, and the Cu network was trained again on
  that. On the closed-film part of the reference scan the fit deviation after refinement drops by about a quarter; the
  earlier Cu network still runs next to it, and Analyze keeps the better of the two for each scan. The other networks
  are unchanged: the new term is off for them and their results are the same as before.
- Sputter ▸ Analyze: a scan whose first frames are dark (the X-ray shutter opened after the detector started) takes its
  bare substrate and the start of the deposition from the frames after the shutter opened. Before, the dark frames
  went into the bare substrate, which made it several times too weak in every time window of such a scan.
- Sputter ▸ Analyze shows what it is doing while it runs: the main screen becomes a live view with the four steps
  (read the frames, find the solutions, write the report, draw the images), each with its state and one line of what
  it found, and, for the step at work, the detector summed with its mask and the frames read last, the count rate of
  every frame read so far, then the measured and model image of each time window as it is solved and the sizes found
  so far. A click on a step that has started shows what it found. The analysis package that comes with GIMaP sends
  what the view shows (an older package chosen in Details is followed by its steps alone); the results are the same
  as before. Between the two networks of an analysis the view keeps the last solved window instead of going blank.
  While the solutions are found, the step says what the network is doing and how far it has come — network inputs
  prepared, candidates proposed, windows solved and model images computed, windows refined, iterations of the
  whole-scan refinement — and the bar of the job status moves on inside each step. In Refine mode every window gets
  its candidates before the refinements start, so the evolution fills early (the results are the same).
- Sputter: **In Situ | After Deposition** at the left of the input bar. **After Deposition** is for samples
  measured after their deposition, which have no deposition rate and no frames from before it. **Add Samples…** takes
  a folder of samples — each folder in it with CBF frames is one sample, however deep the frames lie — or one
  sample's folder or one CBF file (zip archives are no longer opened: unpack them first). The **nominal thickness**
  (`10Au`, `6.5nm`), a HiPIMS deposition (`H10Au`) and the **bare substrate** (a folder named like the part before the
  thickness, `850` for `850_10Au`; without one the film is taken to lie on Si) are read from the folder names; what a
  name does not say is asked for in the list, not guessed. The **Sample List** at the left of the main screen groups
  the samples into series (substrate and deposition method), with a box to tick each, its thickness (double-click to
  change it) and its state; **Analyze** runs the ticked samples one after another (*Sample 3 of 12*), a failed one does
  not stop the others, and a right-click analyses one sample or one series. While a sample runs the main screen shows
  three steps live: the frames read (which are usable, which are left out and why), the solution of each frame as it
  is found with its measured and model image, and the series with every frame solved so far. Choosing a sample shows
  its series at that sample. **Export…** writes one HTML report of every series of the list, each in two parts —
  separate particles (radius, height, spacing, gap, coverage) and the connected film (thickness, density, height and
  the relief of its surface: a connected film has no separate particles) — with their tables, the stage of each
  sample as the Real Space picture names it, a figure of both parts and the fits, and a CSV of every sample. **Details ▸ Static Frames** keeps
  the results folder (one folder per series in it), the mode and the geometry; **Analyze Sample** there is gone.
- **Geometry Calibration**: the **Distance range** is a limit, not a starting point. No solution outside it is shown,
  also not after the fit of centre and distance (before, the fit could leave a custom range); when none lies in it,
  the calibration says so. An image of the standard taken at grazing incidence (AgBH on a wafer: arcs above the
  sample horizon, the specular rod, the Yoneda band) is recognised: the rod is left out of the ring search and the
  fit, a horizontal band above the beam is not taken for a ring, the rings are looked for in the half of the image the
  sample does not shadow, and the coarse beam centre is polished to the pixel first. For silver behenate the orders
  between the matched ones must all be there, so the Yoneda band is no longer taken for the first ring of a solution
  at half the distance; the best solution near a stated estimated distance is always refined. **Auto Detect**
  without an estimated distance now ranks silver behenate first on the public silver behenate image (before, a LaB₆
  solution at a much shorter distance).
  A matched ring counts in the ranking by how clearly it stands out: four orders paired with peaks of a few percent
  contrast no longer outweigh three clear rings (with NumPy 1.26 / SciPy 1.15 such a chance sequence gave 1683 mm for
  a 2200 mm grazing image); the real test frames give the same solutions as before.
- Sputter ▸ Details: a long folder of the analysis package wraps inside its column with any font (on macOS a long
  folder name widened Details).
- Sputter ▸ Analyze, limitations: the analysis package analyses only the pairs of metal and substrate it has a
  network for; its values are
  model values that were not compared with an independent measurement of the sample; with an older package a step of
  the analysis does not report progress while it works.
- Fitting's **Components** control shows additive particle, background and beam-tail/low-q contributions with
  separate visibility choices and thinner dashed/dotted lines below the total model. Toggling contributions
  preserves the current view. Automatic limits use data and total model by default; **Include components in
  auto range** explicitly resets the view to include visible contributions. Fits, residuals and numerical exports
  are unchanged; zero and negative contributions remain absent from logarithmic display.
- Fitting adds **Import Curves…** for selected TXT/DAT files and shared-q tables (`q I1 I2 …`), with column
  preview, explicit layout and q-unit choices. Existing `q I [sigma]` inputs and Analyze's `q I sigma pixels`
  exports keep their roles. Independent samples start from the same model without time continuity or odd-frame
  exclusions; ordered sequences retain the selected file/column order. Projects and exports preserve every
  curve's physical source and column mapping. Multi-file drops open the preview.
- Curve rows with an unreadable sigma now skip the whole row together, preventing later errors from shifting
  onto earlier q/I values; valid three-column data are unchanged. Missing sigma stays absent.
- Curve import limitations: interleaved `q I1 sigma1 I2 sigma2` tables are not supported; use separate
  `q I sigma` files. Headerless three-column data require an explicit layout choice. Fixed imported selections
  do not watch for new files or columns; folder mode continues to watch ordinary single-curve files.
- Project saves write Compare arrays to a unique `<name>.<generation>.compare.npz` and replace the project
  atomically only after the new arrays and temporary JSON are complete. Failed saves keep the previous pair;
  older sidecar names remain readable. Move the project with its current `compare.arrays_file`; an old array
  file can remain if another program prevents its removal.
- Compare immediately hides stale results and disables table/plot exports after a series or setting changes.
  Results return for the current settings, including immediately when the original settings are restored.
- Compare discovers folders, imports curves and restores project arrays in a background queue with progress
  and Cancel. Completed series stay; unfinished and queued series are discarded. Saving a project waits until
  imports finish or are cancelled. Read failures are shown in Compare, and imports that add nothing keep the
  existing comparison. Cancellation cannot interrupt an active directory scan or single-table read; its result
  is discarded when it returns, while separate curves stop between files.
- Fitting scans folders, checks unit headers, previews curves, reads detector cuts and watches folders in the
  background. Start waits for the initial listing; Stop cancels preparation. Stop during reading skips that
  frame's fit without recording a false failure; Pause lets the current frame finish. Completed fits stay.
- An omitted `.poni` Rot3 is reported separately from the |q| error in Analyze, automatic reports and exports.
  Every nonzero rotation is explained; above 1° it is an independent review item. This is a reminder, not an
  accuracy guarantee. Rot3 can leave |q| unchanged while affecting χ, qy/qz and in-plane/out-of-plane cuts;
  full rotation geometry remains unsupported. Original rotations and separate magnitude/direction flags are saved.
- Project reopening restores Analyze's source order, identity and original frame after missing files,
  preserving the order used for adjacent single-frame sums and series,
  including chunk-to-master frame and import-selection mapping.
- Fitting projects and sessions restore the model and the chosen method with the curve.
- Stop remains a stopped outcome during boundary refinement and queued result delivery, while retaining
  the completed numerical result; an interrupted boundary check does not claim convergence or a settled bound.
- Removed Trainset Build from navigation, menus and application startup.
- Windows help preserves the original formula spacing and inline code across Qt versions. NeXus monitoring
  reinspects recent writes and pending writers so appended frames are detected even when the file size
  and timestamp are unchanged; settled archived files retain their cached layouts.
- Windows build and source setup scripts use their own PowerShell modules when launched through PowerShell 7.
- Windows portable packages preserve empty runtime files when adding the application, so standard Windows
  extraction does not turn Python package initializers into invalid files that prevent startup.
- XRR excludes integer negative gap codes while keeping floating negative data, reads urad/µrad/μrad correctly,
  rejects unknown angle units and uses transformed NeXus header beam centres.
- Save Project restores the Sputter form and references its result folder; older projects clear that workspace.
- Fitting keeps physical **Fit a Folder of Curves…** separate from the experimental **1D Predict — Fit Many Curves…** entry; the manual explains which workflow to use.
- The Fit step's *Options* no longer repeats the 1D Predict window as a button: **Tools ▸ 1D Predict — Fit Many Curves…** opens it.
- A **Vertical cylinder** card in Model says that a horizontal cut does not show the cylinders' height and where to fit it: the vertical cut, with **Analyze ▸ Send Both Cuts to Fitting** or **Fitting ▸ Fit Several Curves Together…**.
- 1D Predict writes `AI_Fitting_Output/v5_<date>_<time>_<µs>/` in the user data folder, independent of the launch folder.
  Sputter, 1D Predict, AI assistant and command-line reports identify the GIMaP release.
- Added a macOS portable builder and checks for Windows x64, macOS Apple Silicon and Intel; release assets state the tested systems.
- The bundled research code and networks are under the MIT License; dependency licences are unchanged.


### Sputter (new workspace)

- **Sputter fits a 1280-pixel-wide window.** The scan folder's **Choose…** button and **QCM reading** were cut in
  a 1280 × 800 window (or 1920 × 1080 at 150 %); the input line now keeps its width and the Analyze button its own.
- **Sputter ▸ Analyze: Refine takes about a third less time again for Cu and Ag on polymer films** (analysis package ba1eb443; *Physics and Methods* 12.1, Partial Jacobian of the start variants). The start variants of the joint fit recompute, in most steps, only the derivatives that matter and take 20 instead of 15 evaluations. On simulated scans with a known time path the errors against the truth are those of the full Jacobian; like the fast sums, it can end single windows at another solution. `analysis.json` and the export's `METHODS.md` record the setting (`variant_jacobian`); the package's `analyze --full-jacobian` keeps the full Jacobian. Full is unchanged.
- **Sputter ▸ Analyze: Refine is several times faster for Cu and Ag on polymer films** (analysis package 5981b93a; *Physics and Methods* 12.1, Fast sums). The refinement evaluates the model's grain sums with fast sums: the Bessel functions come from a spline in the radius, and the sum over the depths is taken on a small basis of depth functions, so the sum over the sizes is done once per q instead of once per exit angle. The model is the same to rounding. Because the refinement stops after a fixed number of steps, single windows can end at another solution than with the exact sums; on 2000 simulated windows the median errors against the truth are the same, and the 90th percentile of the errors of grain radius and spacing is up to 5 % larger. `analysis.json` and the export's `METHODS.md` record the sums (`sums`); the package's `analyze --exact-sums` uses the exact sums. Si, TiO₂, Quick and Full use the exact sums.
- **Sputter ▸ Analyze: a refined value of a single time window depends on the last bits of the calculation** (User Manual, Known limitations; *Physics and Methods* 12.1). A relative change of 10⁻⁸ in one sum, another operating system or Apple silicon can end a single window at another local solution, with a change of its values about as large as the refinement's change of the network's result. Read a single window's refined value against its neighbours, the preliminary result and the model image.
- **Sputter ▸ Analyze: a retrained Cu network, and one network fewer for Ag on polymer films.** The Cu network of one wavelength (`cu_p5`) is trained again with a fixed number of fine-tuning passes on measured data, and the last pass is kept. Its GPU training runs in a deterministic mode, so the network retrains bit for bit from its seed on the same GPU type. On the measured Cu scans it fits about as well as the network it replaces, and the network comparison still shows the best of `cu_p5`, `cu_v4` and `cu_u1` for each scan. `polyag_v5` is no longer shipped: it fitted best on none of the polymer scans it was compared on, so Ag on a polymer film now compares `polyag_p3` and `polyag_u1` (one network step less).
- **Sputter ▸ Analyze gives the same numbers on different computers.** The refinement turned last-bit differences of NumPy's and OpenBLAS's processor-specific code into other solutions: the same scan analysed on two processors differed by 13 % in one window's fit deviation. The analysis package now runs in one numerical mode on 64-bit x86 processors (NumPy's AVX-512 paths off, one OpenBLAS kernel), so the same request gives the same numbers on x86-64 computers with AVX2 that run the same operating system and libraries, with any number of processes. Results on processors with AVX-512 change once; they now equal those of other processors. `analysis.json` records the mode. Known limitation: on another operating system or on Apple silicon single windows can still differ (User Manual 13; *Physics and Methods* 12.1).
- **Sputter** (sidebar, `Ctrl+5`) follows an in-situ sputter deposition from the PILATUS CBF frames of one scan,
  or a series of samples measured after their deposition. **Analyze** runs the analysis package that comes with
  GIMaP and shows, window by window, the measured image beside the model image of each solution and the grain
  radius, height, distance, gap, size distribution width and coverage with their evolution (manual chapter 8;
  Physics and Methods chapter 12). The lines above under *Release preparation* say what was added to it since.
- Each value of the geometry says where it comes from: this folder's last values, a geometry preset of the
  beamtime (**Save Geometry as Preset…**), the file header, or the values used last (*please check*).
- **A time between the windows.** **Show Window** opens a time already analysed or saved without recalculating, and
  **Refine This Time** refines an interpolated time to its frames; the top of the page shows the requested time and
  the stage of the calculation, and the refinement can be stopped there. **Export…** writes these extra times to a
  separate `on_demand.csv`; a time whose refinement was stopped is marked `incomplete` there. The nominal deposit of a window is the rate times its mean frame time after the onset, and
  the model relief above a continuous layer uses both saved heights before rounding (*Physics and Methods* 12.1).
- Click the slider track to jump to a window. Scan time and the time since deposition began are shown together when
  both are known.
- The panel says which solution is shown and points out a solution with a lower local fit deviation. Poor fits graded
  in the original report are marked next to the sizes. Without a grain height, Real Space shows only the top view, and
  the real-space sketch labels its channel share as an illustration.
- Sputter reads the report and comparison data from the result folder you opened, also when it was moved or copied;
  the folder name and a short fingerprint beside the result tell apart results of scans with the same name. The
  Report tab separates the original analysis from the solutions you select for export and shows the poor fits and
  model changes the analysis package recorded.
- When the shadow background cannot be calculated, Sputter names the step that failed and the geometry and mask
  settings to check; Details keeps the original message.
- **Compare Sputter Results…** also opens from Compare, and result folders can be dropped into it. Scans with the same
  name are told apart, and extra times left out of the comparison are listed. Missing or inconsistent deposition
  times no longer shift a scan along the time axis: a scan without a common time origin, and report readings whose
  time is ambiguous, are left out with a warning (*Physics and Methods* 12.1).

### SEM Particle Analysis (new tool window)

- **SEM Particle Analysis leaves out the measured scale bar and its label** (User Manual 9.3; *Physics and Methods*
  13.2). Objects that touch a box around the scale bar measured on the image are not counted (reason
  `at_scale_bar`); **Exclude objects at the measured scale bar and its label** turns it off. A round object the size
  of the particles elsewhere that does not touch the bar itself is kept (`kept_near_scale_bar` in the record). A label
  away from the bar still needs a region of interest.
- **Tools ▸ SEM Particle Analysis…** measures particle sizes in calibrated SEM images, or imports particle-size
  CSVs, independently of scattering prediction. The nm per pixel comes only from a value you enter or a known
  scale-bar length, never from text in the image. A local StarDist model can separate touching particles;
  existing integer labels and threshold/watershed remain available. StarDist runs in a cancellable local
  subprocess of its own Python environment (`requirements-sem-stardist.txt`), with no image upload and no
  automatic model download; model weights stay outside the source repository.
- Exports include particle radii and diameters, comparison plots, reusable instance-label TIFFs and records of
  the source, the scale, the ROI, the settings and the SHA-256 of the model files. Review the outlines and the
  image calibration before interpreting size statistics; general pretrained nuclei models are not SEM-validated.
- **2D Prediction ▸ SEM Comparison…** copies the sphere sizes of the state shown into the same window.
- Mark both ends of a horizontal scale bar on the image with **Measure horizontal scale bar…** and enter its known
  length; exports record the calibration method, the lengths and the end points (*Physics and Methods* 13.2).
- The pixel size is taken at the first click, and the scale is shown in the status bar. Clearing a calibration field
  or entering an invalid value clears the old measurements and blocks their export; a misplaced decimal separator no
  longer turns a scale of 1.5 into 15. Opening another image, or reopening one whose content changed, clears the old
  scale.
- Drop an image into the SEM window. A PNG, JPEG or BMP dropped on Start opens directly in SEM; a note at the top of
  the window says that scattering data belong in the raw detector file (TIFF, CBF, HDF5).

### Menus and Help

- **Known limitations** (manual chapter 13) are grouped by workspace: calibration and frames, Analyze, Fitting,
  Tools, Labs ▸ 2D Prediction, Sputter.
- **Help ▸ Check for Updates…** updates a source folder from GitHub and starts GIMaP again. A Git clone moves forward to its branch (it stops before changing anything when you edited a file the update changes, or when the branch has commits of its own); a folder from Code ▸ Download ZIP gets only the files that differ, each checked against GitHub's hash, and keeps the files it replaces in `updates/` of the user data folder. The dialog lists what is new first, and waits when the list of Python packages changed. The portable version and a copy installed with pip still open the releases page. GIMaP goes online only when you choose this entry (User Manual 2.4).
- The menu bar is **File, Edit, View, Analyze, Fitting, Tools, Help** (manual section 3.6):
  - **Edit ▸ Undo / Redo** (`Ctrl+Z`, `Ctrl+Y`) act on the set-up in Analyze or the model in Fitting's Single
    analysis; in Analyze the entry names what it would change (*Undo: cut regions*).
  - **Analyze**: Run / Stop Automatic Analysis, Repeat Analysis (`F5`), Export Curves (`Ctrl+E`), Batch
    Export… (`Ctrl+Shift+E`), Batch Export a Folder…, Send to Fitting, Send Series to Fitting…, Send Series to
    Compare, **Set-up Files** (settings, cuts and masks), **Figures** (Save Image…, Save q-Map Data…, Save View
    Data…) and Clear Frame List.
  - **Fitting**: Open Curve…, Fit a Folder of Curves…, Fit (`Ctrl+Return`), Stop Fit, Load / Save Model…, Save
    Data and Fit…, Save Plot…, In-situ Series ▸ Start / Stop, and 1D Predict — Fit Many Curves….
  - Every entry first shows its page, then does what the page's own button does. An entry that cannot run now is
    greyed out, and its tooltip says why (*Open a frame first.*). The keys belong to the page and act while it
    has the keyboard focus; the menu entries work from any page.
- **Help** has new entries:
  - **Physics and Methods** (the new reference, see *Documentation*);
  - **Keyboard Shortcuts…**, a table of every key of the menus and pages that you can copy;
  - **Example Data**, which copies one of the four public examples that come with GIMaP to a folder you choose
    (by default `Documents\GIMaP examples\…`) and opens its frame in Analyze;
  - **Report a Problem…**: it puts the versions of GIMaP, the system, Python, Qt, PyQt and numpy (no paths, no
    data) on the clipboard and opens a new issue on GitHub in your browser; nothing is sent until you submit it;
  - **Open Error Log Folder**;
  - **Check for Updates…**, which opens the releases page on GitHub, newest first and pre-releases included
    (GIMaP itself makes no network request);
  - **How to Cite GIMaP…** with **Copy** and **Copy BibTeX**, read from `CITATION.cff`;
  - **Third-party Notices**.
- **Help ▸ About GIMaP** also shows the licence and the versions of Python, Qt, PyQt and numpy, with **Copy**.
- **Help ▸ User Manual** and **Physics and Methods** open as a page in your browser, in the edition of the
  interface language (Third-party Notices opens the same way, in English). The Contents links now jump to
  their chapter.

### Start page, projects and number fields

- **GIMaP starts whatever is in its user data folder.** An instrument profile file or a last session that cannot
  be read is kept as `<name>.damaged-…` beside it and GIMaP starts without it; files saved by a newer version are
  neither read nor changed; a folder GIMaP cannot write runs the session in memory. A notice at the start says
  which, and what to check (User Manual 3.11). The session and the Fitting model values are saved so that a crash
  while saving leaves the previous file.
- **No calculation outlives GIMaP.** When GIMaP ends without closing its window (a crash, or ended from the Task
  Manager), the fits, series, exports and Sputter analyses it started end too instead of computing on (User Manual
  3.10). Records of a source copy whose code differs from its commit say `local_changes: true` beside the commit.
- **File ▸ Close Project** empties every page and shows the Start page; unsaved work is asked about first
  (User Manual 3.8).
- **Number fields use a decimal point under every system region** (User Manual 2.5). Under a German or French
  region some fields took `0.5` as unfinished and spin boxes showed `1,5`; every field now takes and shows `0.5`, as
  the exported files write it. A field that shows *Required*, *Optional* or *auto* now takes a number typed after a
  single click (the number replaces the word); before, the typed digits were dropped.
- **Less memory per GIMaP process.** NumPy's and SciPy's OpenBLAS reserved buffers for one thread per processor core when they loaded: on a computer with 24 cores, about 1.5 GB of committed memory in the program and in each Predict or batch worker before any computation. Together with other programs this filled the commit limit of Windows, and Predict stopped with *Unable to allocate 7.19 MiB for an array*. GIMaP now starts OpenBLAS with four threads (about 0.23 GB); a value of `OPENBLAS_NUM_THREADS` that you set is kept, and the programs that GIMaP starts keep their own settings. When the memory still runs out, the fit says so in a plain sentence, and a failed Predict is written to the log with its traceback (User Manual 6.4).
- **The mouse wheel no longer changes a value on its way.** In Analyze (αi, the frame number, units, cut
  limits), Compare, Sputter and 2D Prediction, scrolling over a number or a list scrolls the panel, as in
  Fitting; hold Alt (Option on macOS) with the field focused to change it with the wheel.
- **Curves from Start.** **Import 1D cuts…** on the GISAXS card, Open Files, the File menu and dropping `.dat` or `.csv`
  curves open the import preview, where you check columns and units before the curves go to Fitting. One independent
  curve opens directly in an empty Single analysis page; several files and time series open in Batch / In-situ
  series. Cancelling leaves the current work in place. Select detector frames separately.
- **Convert Files…** on Start opens the Format Converter.
- **Interrupted work** is restored as a copy: **File ▸ Save Project** asks for a new name, so the original project is
  not overwritten. Esc or closing the recovery question restores the work too; only **Discard** deletes it.
- **Projects** reopen with their saved geometry even when a local instrument profile has the same name, and the
  profile they bring is not used to match other frames (*Physics and Methods* 1.4). Reopening a single-curve project
  checks its curve file: when the file changed after the project was saved, Fitting says once which file changed,
  opens it without the saved range and left-out points, and marks the results stale.
  Reopening an Analyze project through a linked data folder restores the selected frame and subset.
- **Settings.** A settings file that cannot be read is kept as a backup, and GIMaP starts with the defaults. When
  settings cannot be saved, a notice says so and why, and GIMaP goes on with the settings of the session; a file it
  could not read is left as it is.
- **Number fields.** One click or a double-click selects the whole number for replacement — the incidence angle,
  energies, detector coordinates, colour limits, Fitting's parameters and q limits, and the XRR and SEM values — and
  Esc cancels the edit. Angle fields accept a decimal comma, and beamtime notes read decimal commas too (`12,75 keV` is
  12.75 keV; German `Einfallswinkel` is the incidence angle). In calibration and manual geometry, one click on a
  required energy or wavelength field starts typing.
- Fitting's number fields no longer take a dot or a comma for a thousands separator: on a system that groups thousands
  with a dot, 1.234 could be read as 1234, and elsewhere 0,463 as 463. Check manual entries in Single analysis made on
  such a system, with the saved model and its bounds. A number still
  being typed is applied or rejected before Fitting fits, saves a model, plot or table, or changes the model; an
  invalid number stops the fit until you correct or discard it, and it no longer blocks the next curve or comes back
  after Undo or Redo. A model can be saved without data.
- Scrolling over a parameter card, a ring or a bin control no longer changes it. Focus the field and hold Alt (Option
  on macOS) to change its value with the wheel.
- Over a curve plot in a panel that scrolls (the Results tab, a long step), the wheel scrolls the panel; hold Ctrl (⌘
  on macOS) or click the plot first to zoom with the wheel. A plot whose panel does not scroll zooms as before
  (User Manual 3.4).

### Analyze

- **A ring on an amorphous halo.** The background under a sharp ring on the flank of a broad peak of I(q), such as
  the π–π ring of a semicrystalline polymer on its halo, is that broad peak's shape, fitted on I(q) without the rings
  on it (also those seen only on a sector curve), times a free amplitude, plus a straight line. A straight or quadratic
  baseline passed well below the halo's flank there, and could take the halo's top for the ring; the random share of
  such a ring then came out more than twice the true one. b's error includes how the ring's tails and the halo trade
  against each other. The result names this source, and the ring's record gives the broad peak (`background_halo`);
  on a curved baseline b is now its mean over the ring's window (Physics and Methods 7.7).
- **I(χ) beside a gap on a sloping background.** A χ bin whose pixels cover only part of the ring's q window (beside
  a module gap, at the edge of the missing wedge or at the exit-angle cut) held the baseline's mean over those q, not
  b, and stood many standard errors off on a steep background. Each pixel of the window now gives up the fitted
  baseline's departure from b before it is binned. On a synthetic polymer film the π–π ring on its halo, whose
  two-direction fit was withheld for a reduced χ² of 25–35 above αc, is now fitted (below 0.5) with shares within one
  point of the true ones (Physics and Methods 7.7).
- **rDoC of a frame without a ring on the small-angle tail.** Where no line is fitted in the band, the background
  was the mean of I(q) beside it, which on the steep small-angle tail lies above the mean under the band: a frame
  without a ring gave an rDoC several errors below zero. A straight line through I(q) beside the band, or a
  parabola where I(q) curves, now gives the background with its error, and rDoC's error includes the error of the
  background, which moves every χ bin together (Physics and Methods 7.7, 7.13).
- **Fit Peaks: a peak at the window's edge, or none.** A peak whose centre stops at an edge of the window has no
  position, d, width or size (*not determined (window edge …)*), is not counted as the strongest peak, and the line
  under the table asks to move or widen the window. A peak that is not significant has no position either (*not
  determined (no significant peak; the fit ended at …)*). A width at its limit reads *not determined (limit …)*, without a ±. The saved
  table, the Batch Export tables and the record leave these values empty and say where the fit stopped; such a peak
  is not indexed and does not enter the peak positions or the calibration line check.
- **The window spread is in every ±.** Fit Peaks in a Window repeats each fit with every edge of the window moved 5 %
  of its width in or out, and combines the largest shift of each peak with the fit's error in the ± of q and d (a
  `q window spread` column gives the shift). A peak's note gives both parts when the window moves it more than the fit's
  error, and says that the window decides the position when it moves by more than 15 % of q.
- **Fit Peaks: a window that decides the width.** A poor fit (χ²ᵣ above 10, no halo) in a window that reaches more
  than 4 FWHM beyond its outer peaks is fitted again within ± 2.5 FWHM of them. When that fit is better, a peak whose
  FWHM changes there by more than 15 % has no FWHM or L from the wide window (*not determined (depends on the
  window)*); its note gives both widths, and **Narrow Window** fits again in the narrower window. The saved table says in a `#` line what the narrower window
  gave.
- **Lengths of a GISAXS frame in nm.** Fit Peaks in a Window, its batch tables and the Series trace give the length
  2π/q of a peak on a GISAXS frame in nm (**2π/q (nm)**, `2pi/q (nm)`, **Peak length 2π/q (nm)**), as the results
  give every other length there; the frames of GIWAXS and transmission keep d in Å.
- **Frames the window fit does not follow are named.** A batch fit of peaks in a window names the frames whose χ²ᵣ
  exceeds 10, at the end of the run and in a CHECK line of the README, with the advice to narrow the window around
  the peak.
- **The batch window moves with a GISAXS peak.** On GISAXS frames with one peak and no halo, Batch Export scales the
  window by the peak's q in the last frame it was fitted well in (**Move the window with the peak**, on by default),
  so the correlation peak of growing islands stays inside it as it moves inward and narrows. The table gives each
  frame's window; a peak that jumps by more than 25 % keeps the window, with a note. Try on This Frame fits a batch
  frame in the window the batch moved to for it, and says when it fits the window as set up.
- **A broad GISAXS peak gives a length scale.** For a peak broader than 15 % of its q, Fit Peaks in a Window, the
  batch table and the Methods paragraph say that 2π/q is a length scale, typically larger than the particles' mean
  centre distance, and that its width gives no size. The trend plot of one GISAXS peak shows 2π/q in nm.
- **What the Series map finds is in the README.** After a Batch Export with a live Series map, frames whose αi
  measured in the frame differs from the angle entered, a Yoneda band outside the cut held and frames odd for their
  shape or intensity are listed under CHECK in the README and in `#` lines of the tables; the frames whose χ²ᵣ
  exceeds 10 are named in the window table too.
- **A peak at the window's edge.** A peak whose centre stopped at an edge of the window has no position also when it
  overlaps another peak, and is not called the strongest.
- **I(χ) of a narrow ring.** Each 1° bin of a ring's I(χ) is corrected for where its pixels fall across the ring's
  radial profile (near the beam a bin holds a few tens of pixels, whose uneven sampling of a narrow ring scatters the
  bins by several per cent), so that a pole fit that describes a strong ring passes its χ² test. On an invented series
  of known orientation it gives the oriented fraction and the FWHM within their errors, and rDoC with the wedge it
  fills stays constant while the orientation sharpens.
- **A ring without a preferred orientation says so.** A ring whose f agrees with a random ring over the measured χ,
  whose I(χ) is flat within its errors and whose pole fit finds no oriented part (or one broader than 100°) reads *no
  preferred orientation* in Results, without the width and share such a fit gives from noise. A pole fit whose
  oriented fraction is uncertain by more than 1 (a ring of few counts, whose fit takes a spike of noise for the
  oriented part) is not determined.
- **I(χ) sampling correction can be switched off.** Mask & Corrections ▸ **Correct I(χ) for how each bin samples
  the ring** (on by default); off, each bin of I(χ) is the plain mean of its pixels.
- **A minor oriented part is named.** A ring whose f is close to that of a random ring but whose pole fit finds a
  narrow oriented part above its error reads *a minor part with these planes parallel to the substrate* (or
  perpendicular; from 20 % of the ring *an oriented part*) with its share and width, in place of *no clear preferred
  orientation*.
- **The ring row says the direction.** The Results row of a ring says whether its oriented planes lie parallel or
  perpendicular to the substrate, or at which tilt, without hovering; a ring that two directions and a random part describe
  gives their shares there in place of *width not determined*, and its peak in the peak table reads *two
  directions* in place of the sector comparison, which weighs intensity per pixel. Where the background changed around the ring, the
  tooltip gives the f a background constant in χ would give. The I(χ) window is given to four decimals in the
  region list and in Batch Export, where Run Automatic Analysis has centred it on the ring of the frame it analysed.
  The width in the row reads *orientation FWHM*, apart from the peak widths in Å⁻¹.
- **A tilted texture is not called possibly random.** A range of f that includes 0 says *a random orientation is not
  excluded* only when the pole fit resolves no oriented part; otherwise it gives that part and its χ0, with a note,
  for planes tilted 50–60° from the substrate, that such crystallites give f ≈ 0 however many are oriented. The summary
  line of rings without a phase gives the pole fit's answer beside the range, and the sector comparison points to the
  pole figures also when the two sectors are alike.
- **Pole Figure.** On the first fit of a ring the direction is chosen from its strongest measured bins, by the limits
  Run Automatic Analysis uses (along the normal below 20°, in the plane above 70°, fitted between), and **Direction**
  shows it; a tilted texture no longer starts with a failed fit along the normal. A direction you set reads *(set)*
  in the results and the report, without ±. A fit at a set
  direction that is not determined while the strongest measured bins lie more than 20° away says where they lie and
  to choose **Fitted direction**.
- **Polarisation and exports.** While **Polarisation, factor** is off, its field shows the factor a ring profile is
  divided by for the source the wavelength indicates (0 at a laboratory Kα line). An exported I(χ) CSV says in one
  line what its intensities were divided by and which pixels were left out; for an unpolarised beam it and the
  orientation Methods paragraph say that the factor is the same all around a ring. Export Curves with the automatic
  analysis report also writes the ring-orientation table `<stem>_ring_orientation.csv` (f, its range, f_iso, the pole
  fit or why it is not determined, the shares of two directions, rDoC). A report or table saved with Export
  Curves or Save Report… is readable like any other saved file.
- **The orientation batch has its Methods paragraph.** The README of Batch Export ▸ Orientation of the I(χ) ring says
  how the ring was measured in every frame: the q window, the exit-angle cut, the polarisation factor its pixels were
  divided by, the background, f with its systematic range and f_iso, the pole model and rDoC. A frame the Series map
  finds odd for its intensity alone says in its note that its rDoC does not compare (also in the table of Series ▸
  Results), the table's header names it, and the trend figure draws that rDoC hollow.
  Where the background changed around the ring and was subtracted at each χ, the background source says so with the
  range of its levels.
- **The number of fitted candidates that gave a peak.** The line under the peak table says how many of the fitted
  candidates gave a peak, as the report does.
- **Why 2π/q\* exceeds the centre distance.** The tooltip of the in-plane length says that for particles it is often
  larger than their centre distance, since a form factor that falls under a broad peak pulls its maximum inward;
  Physics and Methods 8.4 derives the shift and its limits.
- **2π/q\* reads the innermost broad maximum.** Of several broad maxima of the horizontal cut, the innermost gives
  the in-plane length (the correlation peak of particles that do not overlap lies inside the first side maximum of
  their form factor); a more significant maximum farther out is named after it with its own 2π/q, as another length
  of the sample, a maximum of the form factor or a second order. Results, the automatic analysis's report and the
  record (`outer_maximum`) say it (Physics and Methods 8.4).
- **A horizontal cut away from the frame's Yoneda band is said beside the in-plane length.** When the cut was held
  for every frame or set by hand and the frame's band lies outside it, Results says at which row and exit angle the
  band lies and that 2π/q\* is read at another exit angle; the record has `outside_horizontal_cut`.
- **Fit Peaks finds the starting peaks of each frame.** Another frame (while **Fit Peaks in a Window** is open, or
  when it is opened again on another frame) keeps the window and the settings and finds its starting peaks again: a
  peak that moved gets its starting peak where it now is, a frame without a peak in the window gets none. Without a halo, a broad maximum that fills the window (the
  correlation peak of particles on a cut along qy) gets a starting peak when it stands 5σ above the line through the
  window's ends. On a cut along qy a broad peak's note speaks of the spread of the particles' distances and of
  2π/FWHM as the length over which their positions stay correlated, not of crystallites or amorphous order. How far
  such a broad peak moves with the window is part of its ±.
- **The Measure dialog says when a band-based αi comes out low.** The αi the Yoneda band gives for each material
  comes with the note that particles pull the band's brightest row below the critical angle as they grow, so on a
  late frame of a growth these values are low; the reflected beam and the shadow edge do not depend on the band.
- **Measure from frame without a change leaves no Undo step.** A measurement that applies nothing (it agrees with the
  αi kept, or a sample roll that is not significant) no longer adds *Undo: αi measurement* and no longer marks a
  series map *Built with other settings*; a measured αi that is applied is still a step.
- **Automatic names its pick.** With **Automatic (match detector)** selected, the Instrument profile list says
  what it picked for the frame shown: *Automatic: the .poni beside the frame*, or the matched profile.
- **The geometry's tooltip above the image reads as text**: a saved calibration's source is shown one part per
  line, its time as *2026-12-23 02:14 UTC*, without the internal name of the standard; records and exports keep
  the source as stored.
- **A narrow command bar shortens Send to Fitting to *To Fitting*** (it read *Send Curve*), so the short text
  still says where the curve goes.
- **Energies are shown to five significant figures** in the Geometry step's summary and the report's
  geometry (*λ = 1.0000 Å (12.398 keV)*), as precisely as the wavelength beside them.
- **Numbers without a model follow the check of a standard's frame.** When the Geometry step finds a named standard's
  rings off its lines, R_g, the spacing and the invariant are marked to check, with a link to calibrate on this image
  (on a GISAXS frame the in-plane length, the thickness and the Yoneda band too); the Porod exponent, a slope, is not.
- **Pole Figure ▸ crystal orientation: a cutoff is checked 5° either side.** With **Fit up to χ** below 90° the fit is
  repeated with the cutoff 5° lower and higher on the same peaks. An orientation that holds there (the same planes,
  determined) says so under the verdict; one found only at this cutoff is reported as not determined, with the cutoff
  at which it fails. **Copy Methods Text** names the repeats (*Physics and Methods* 7.11). The crystal Hermans f of populations about different planes is named as of
  each population's own plane.
- **Legends under exported figures stay inside the file.** A long phase name (one with an edited cell) makes the legend
  under I(q) and under the q map take fewer columns, then two lines, then a smaller font, instead of being cut off at
  both sides.
- **Fit Peaks and d Along the Ring: Save Table starts in the export folder** (`gimap_analysis/` beside the data, or the
  folder chosen for Export), as the other saves do.
- **Save Image and Plots as One Figure: the I(q) panel keeps its height** with many phases and curves: the reflection
  strip sits under the curve and the legend under the strip, minor tick labels are 7 pt, and the q-map legend takes one
  row.
- **Rank Phases**: *Explains* reads *n of N peaks (… of their area)*, and its tooltip says the share ranks the phases
  and is not an amount of the phase. A CIF whose atom sites do not add up to its sum formula × Z is said on the line
  under the Phases buttons as it is read. The crystal-orientation CSV carries the release, the inputs, the geometry,
  the mask and **Fit up to χ** in its `#` lines.

- **A GISAXS fit with χ²ᵣ above 10, or one that did not converge, gives no number to quote anywhere.** The Results
  step carries **!** and reads *poor fit with … : its values are not measurements*; the report's posterior table and
  *fit intervals* say the same, and **Save Fit Table…** has the columns `fit_quality` and `not_determined`. Before,
  the card said *not a measurement* while the report and the table gave the values with 68 % intervals.
- **A poor fit on a given substrate names a missing layer first**: a film, an oxide or a porous layer under the
  particles that the model leaves out, or another substrate; set **Substrate (GISAXS)** to *Not known* (or take the
  substrate out of the notes), run again and compare χ²ᵣ, and see the Yoneda band row.
- **A poor or systematic GISAXS fit names the particle shape too**: particles of a shape other than the spheres
  and upright cylinders that Predict parameters tries give such a misfit; the point names dome-shaped islands, which Fitting fits as **Hemispheroid**.
- **The empty choice of Substrate (GISAXS) and Particle shape (GISAXS) says what it does**: *Not known (no substrate
  in the model)*, *Not known (the network chooses)*. The optional fields' heading asks to compare χ²ᵣ after giving
  them, instead of promising a more accurate result.
- The χ²ᵣ of the run before names its shape too (*no substrate, shape not given*); the radius error's tooltip says it
  was calibrated on fits made the same way (shape given, no substrate); the populations' shares say the rest of the
  intensity is the background, the beam tail and the diffuse scattering.
- The Methods paragraph says where the wavelength of a geometry from **Enter Geometry…** came from (*entered by hand*,
  *taken from the file header*).
- **Send to Fitting carries the substrate** that the automatic analysis fitted the frame on into Model, with the
  cut's angles; a substrate already in Model stays.
- **Send to Fitting carries the particle shape** the automatic analysis was given: a Model you have not edited
  becomes the population the run reported (with S(q) when its solution had it) and Predict parameters fits the
  particles in Model; the next curve replaces it, or one without a shape gives back what Model held. A Model you
  edited keeps its particles, and the Run Log names what the run fitted.
- **The particle shape is offered after every GISAXS fit**, beside the substrate, so that both can be given together.
- **Running again on the same frame gives the χ²ᵣ of the run before** beside the new one (with a substrate or a shape
  given, for instance), as the fit's notes ask; it had been lost when the new run cleared the earlier results.
- **The progress bar moves during the fit of a GISAXS cut**, by its stages and the composition under way, instead of
  holding one place for the minutes the fit takes.
- **A stopped run says whether it stopped before a step or during one.** A fit that Stop cuts short between its
  rounds reads *during: …*, not *before: …*, which had read as if it had never begun.
- **Frame sizes are given as width × height everywhere** (a Pilatus 1M is 981×1043 px), as detector data sheets give
  them; the Data step had given rows × columns. The geometry dialog gives the size and converts a y counted from the
  bottom edge.
- **The Yoneda band says which layer makes it.** Analyze ▸ Results compares the band's electron density with Si, SiO₂
  and glass within 2σ: below all three it names a layer on the substrate and gives that layer's δ (with its error)
  for Fitting's **Top layer ▸ Typed δ, β**, which a porous film needs; above all three it asks to check αi and the
  beam centre.
- **Clear says what it forgets.** Its tooltip names the sample settings it resets with the file list (αi, ψ, the
  film's critical angle, the background frame, the normalisation) and how to remove one file.
- **A beam centre moved by the automatic analysis** is listed for checking in the Geometry step only when it moved by
  more than a pixel.
- **A shadow at the edge of the detector.** In transmission GIMaP looks for a large dark region at the edge of the
  detector, away from the beam, in rings that are lit elsewhere (a flight tube, a window frame or a slit). When one is
  not masked, the Mask step reads *Shadow at the edge?*, says how much of the detector it covers and from which q on it
  pulls I(q) down, and offers **Preview shadow**; Run Automatic Analysis and the command line list it to check, with
  that q. Nothing is masked until you apply the preview, which the record and Methods paragraph name as the traced
  shadow (on the public silver behenate frame, its lower right corner: 3.7 % of the detector, from q = 0.627 Å⁻¹).
- **Save dialogs start in the export folder.** **Save Report…**, **Save Peak Table…** and the other saves of the
  automatic analysis start in the folder chosen last for the data, else where **Export Curves** writes; so do
  **Save As…** of the Methods text and **Save Table…** of Fit Peaks in a Window. **Load Masks…** starts in the folder
  of the masks saved or loaded last.
- **The mask in the Methods paragraph and the curve files.** Instead of *the regions of a user-defined mask*, the
  Methods paragraph names what the user mask left out: a mask image, each q annulus with its limits, each value rule
  with its level, the number of regions drawn, and the pixels and share of the detector it covered (*the mask traced
  in the frame* when it holds only a traced beam stop or edge shadow). The `#` lines of every curve file add
  `# user mask:` with each edit in short, and `# bad pixels left out:`.
- **GISAXS length scale 2π/q\*.** A weak maximum far out on the horizontal cut no longer wins over the correlation
  peak when the cut's own maximum is more significant (for example when a module gap lies under the correlation peak).
- **Beam centre moved this session.** When the beam centre in use is not the profile's (moved by hand, by Refine x
  by Symmetry or by Run Automatic Analysis), the Geometry step says so with both positions until it is saved to the
  profile or set back, and asks for a look when an automatic run moved it. The Methods paragraph gives the centre used
  and the profile's.
- **Measure from frame says when it applies ψ.** A sample roll beyond three standard errors is applied to every
  frame, as before; the line under the button and the status bar now say so and how to set it back.
- **A ψ that Run Automatic Analysis measured is said to apply to its frame only.** Under **Sample roll ψ**, the line
  reads *Applied to this frame, where Run Automatic Analysis measured it; the other frames keep the profile's ψ*; on
  another frame it says where ψ was measured and that this frame keeps the profile's. Typing ψ or **Measure from
  frame** uses it for every frame. The Batch Export dialog names the frame (*ψ 0.42° on scan_0042.cbf only*).
- **The Geometry step names only the axis of the beam centre that moved** (*Centre x 798.0 → 793.0 px (this
  session)*), so the line fits in the step list.
- **Series fits: the same poor-fit rule as a single fit.** A frame is flagged as a poor fit also when its residuals
  stay on one side along stretches of the curve (χ²ᵣ below 10), as Single analysis says for the same curve; the saved
  table adds the posterior median and 68 % interval that the trend draws next to the least-squares value and error.
- **Fitting's Methods text: the paragraphs are for the paper.** A poor or systematically missing fit is stated as a
  fact in the Results paragraph; what to check before quoting follows on a line of its own.
- **GISAXS results: D with its interval.** The distance row of Run Automatic Analysis gives its 68 % interval or the
  range over the probable models, and carries **!** when it has neither, as a number without its uncertainty is no
  answer.
- **Run Automatic Analysis after Stop.** A GISAXS or SAXS run stopped early no longer reports *0 peaks, 0 rings*;
  a particle shape or substrate given before a stop that came before the fit keeps its field.
- **In-situ series: Methods text.** **Save ▸ Copy Methods Text** gives a Methods and a Results paragraph for the
  series fitted in Fitting — the curves, the model, where each fit started, the errors, χ²ᵣ and the frames to
  doubt — and the series report begins with them.
- **GISAXS results: R with its interval.** The radius row gives its 68 % interval, as the distance row does, and
  carries **!** when it has neither an interval nor a range over the probable models. The value of a fit that does
  not describe the curve is given without that fit's interval.
- **Series tab: the trace in view.** In a window too short for the map and both plots, a trace chosen in the
  trace list is scrolled into view whole.
- **Time step: no value offered.** **Series ▸ Time Step…** and the time step of Compare start at 0. When the frames
  state an exposure time, the prompt gives it as the shortest possible step (read-out and pauses add to it).
- **Series time from the frame period.** The frames of one multi-frame file without a time stamp each (an EIGER
  master file, for example) are timed by the frame period the file states (`frame_time`: exposure plus read-out;
  one trigger in a series mode), no longer by the exposure alone, which made every rate too fast; files of one run
  at different rates each keep their own. The note under **Frame axis** and the exports say which was used. Curves
  sent to Fitting carry the start of their file + frame × period, so the files of a run line up; a sum of frames
  carries the mean time of its frames.
- **GISAXS: the Yoneda band in frames of few counts.** The band's row is taken from the median of grouped counts,
  so frames of one or two counts per pixel no longer place it several rows too high, and the cut lies on the band. A
  Series map says that a held cut misses the band only when the band's running median leaves the cut beyond its own
  error or one frame lies beyond the frame-to-frame scatter, no longer at every frame that scatters by a few rows.
- **Series: previews of long runs.** The note under the options says that **Build with every frame**, above the map,
  builds every frame after the preview.
- **Series: broad and moving peaks.** A position, d or Δd/d₀ trace of a peak wider than the 11-point window (a
  small-angle correlation peak) starts with a window of the peak's own width over its whole path through the frames,
  so the trace follows the peak; an 11-point window on its flank showed a flat position.
- **Series stages and a drifting peak.** When the strongest peak drifts steadily, the stages say *a peak drifts
  steadily through them* and name its path: their boundaries may come from that move rather than a change of course.
  A peak drifts when it moves by a width or more, or one way through the frames by a sixth of its q or more: a broad
  correlation peak of growing islands moves by less than its width while the whole curve changes with it. A peak's
  path ends where the peak fades, instead of following noise there (*Physics and Methods* 11.2).
- **Peaks in a window: peaks that do not stand out.** In the figure of a batch fit and in the Parameter trend, the
  frames in which a peak's area is below 3 times its error are drawn hollow, without their bar, so that one collapsed
  fit no longer sets the axis; Δd/d₀ is taken from the first frame in which the peak stands out, and **Fit trend**
  leaves those frames out. The fit table gives the error of d (`d err`); its **State** reads *Not significant* when
  no peak of a frame stands out, and its notes are in the interface language. **Try on This Frame** names the frame
  it fitted (last line) and is a warning when a peak carries a note.
- **Series: a batch started from the map is cut as the map was.** **Fit Peak…**, **Orientation…** and
  **Batch Export…** of the Series tab fit the curves the map shows, also after another frame is shown.
- **Parameter trend: names and files.** A peak that moves by more than a tenth is named by the span of its centres,
  d is labelled in Å, the figure gives the parameter once (on its axis), and **Save** names the figure and the table
  after the batch, in its folder.
- **A Yoneda band above any critical angle is a point to check.** When the brightest row beside the specular rod
  lies above the critical angle of any material (0.44° per Å of wavelength), most often because the beam centre's y
  was counted from the bottom edge of the image, the numbers without a model say *not a Yoneda band* and give no αc,
  and Run Automatic Analysis lists the beam centre to check. **Enter Geometry…** says that y counts from the top edge.
  The Cuts step, the Cuts card and the Batch Export dialog say the same (*Cut at the brightest row: not a Yoneda
  band*) instead of ✓. When that row is the row of the specular spot found on the frame, the numbers without a model
  say so and give the αi the spot implies against the αi in use; when the two agree, they say that the reflected beam
  outshines the band at this αi and ask to drag the yellow band down to it, without calling αi or the centre off.
- **A predicted value at a bound of its range is marked in Fitting.** After Predict parameters, the parameter table
  marks such a value with ⚠ beside its ±, and a D whose disorder σnn/D stopped at its upper bound reads *not
  determined*, with the fitted value in brackets.
- **Results of Run Automatic Analysis (GISAXS).** A population is said with its share of the intensity instead of
  its weight; a radius from a fit whose sampling did not converge is a point to check, not ✓; after **Run Again with
  These Answers**, the χ²ᵣ row also gives the χ²ᵣ of the run before on the same frame; the disorder of a distance is
  σnn/D in the window as in the report; the fit plot has a short title and labels that do not overlap.
- **αi typed and confirmed on the frame is said as set.** When the αi in use was entered and the frame's measurement
  agrees with it, the Yoneda row's tooltip and the tables say *set; the frame's measurement agrees* and give both
  values, and the undo step is named *αi measurement*.
- **Methods: a distance or beam centre entered by hand is said so.** The Methods paragraph says that it was *entered
  by hand, not refined on a calibration standard in GIMaP*; a .poni read into **Enter Geometry…** is named as the
  source of the saved profile.
- **Fitting exports.** **Save Curve and Parameters** writes `#` lines (source, model, χ²ᵣ, columns, software) above
  the table; the methods file holds the paragraph in English and then in Chinese; the methods window has **Save
  As…**.
- **Methods text of a Predict solution.** Before any Refine, **Copy Methods Text** in Fitting gives the paragraphs of
  the solution of **Predict parameters** in Model: how it was found, its values with their 68 % intervals and the
  share of the weight the other solutions keep. The report of Run Automatic Analysis on a GISAXS cut carries the same
  paragraphs for the solution it reports. *Physics and Methods* 14.12.
- **Words.** The fit levels are 第一级 … 第四级 in Chinese; the note on more than 400 fitted points and the flag of an
  unconverged sampling no longer lead with BIC; save dialogs of Run Automatic Analysis start in the export folder
  from the first save on.
- **Timeline: the χ² keeps its level in a run whose intensity grows.** In a run of 100 frames or more, the noise
  of each column is taken in blocks of consecutive frames, so the χ² of frames that differ by noise alone no
  longer starts below 1 and ends above it.
- **GISAXS numbers without a model: a peak cut off by the detector gives a bound.** When the horizontal cut falls
  from qy = 0 and rises to the end of the measured range, the in-plane length reads *2π/q\* is at most … nm*
  instead of *none*; Run Automatic Analysis and Batch Export give the same bound.
- **A distance or beam centre from the file header is said so.** Without a fitted calibration, the Geometry
  card and the Methods paragraph say that a distance or beam centre taken from the file header was *not
  checked against a calibration standard*; a placeholder is also a point to check on the Geometry step, and
  the Methods paragraph says *not measured: the q values are not to be used*.
- **A geometry saved in Analyze settles a calibration question.** When Run Automatic Analysis stopped to ask which
  calibration to use and a geometry is then entered or chosen in Analyze, the run's results expire at once: the
  requests to confirm the calibration and *Previous geometry · Run again* no longer stay until the next run.
- **Stages on a time axis.** With the frame axis in seconds (or a logged quantity), each stage also gives its
  span there, as the map and the timeline show it.
- **Series peak table: time, and no position where there is no peak.** The table of the peak in a window has the
  frame's time, and leaves the position and width blank in the frames the trace leaves out.
- **Map and Trace as Figure: the trace's label stays inside the figure.** A label that names its window as well is
  broken onto two lines and set smaller when the panel is too short for it.
- **A saved profile says where its geometry came from.** Its source names the distance and the beam centre taken from
  the file header or left as placeholders, instead of calling every value entered by hand; a batch's record repeats it.
- **Compare: short series.** The start and end states each take at most half of a series' usable frames, so they
  never share a frame. Points where a series has no data are named by their q.
- **Series timeline: series without noise.** When the frames differ only smoothly (synthetic or smoothed data), the
  timeline says that its χ² is not in units of noise: compare the shape, not the values.
- **Pole figure: the measured f.** The measured f of a ring says up to which |χ| its bins were fitted, and the f of
  the oriented part is named *f of the oriented crystals alone*.
- **Crystal orientation not determined: a next step.** The phase's row says at which χ the fit misses most and,
  near the horizon, the **Fit up to χ** to try.
- **Fit Peaks: Methods text in either language.** The arrow of **Copy Methods Text** copies the paragraph in
  English or in Chinese, and the area column gives its unit (I·Å⁻¹). At grazing incidence without an instrumental
  width, the paragraph says that the sizes are lower bounds also because the footprint broadening was not removed.
- **Batch Export of a window fit.** The README describes the window fitted in every frame (where each frame
  started, how many failed, the time step entered) and the trend figure, whose position axis is Δd/d₀ (%). The table
  and the end of the batch give the first frame in which each peak stands out (area at least 3 × its error).
- **Chinese interface.** The points to check after **Run Automatic Analysis** and the parameters of a batch trend
  (Hermans f, rDoC, shares of orientation, the peaks' areas) are in Chinese.
- **Edit Geometry: notes shown whole.** A note that wraps to a second line (in Chinese, for example) is no longer
  cut off over the Profile αi row.
- **αi review: the Yoneda band by material.** The review gives the αi the band would give for each material, and a
  bright spot on the band's own row is no longer taken as the specular beam once an αc is chosen.
- **Undo in Single analysis brings back the earlier fit.** Undoing a second fit shows the first fit's χ²ᵣ and errors
  again, not those of the fit taken back.
- **In-situ series: the start model.** After **Open Frame in Single Analysis** the Start step names the frame whose
  fit the next run starts from.
- **A profile you just saved** is no longer described as *picked from the saved profiles by detector: check it is
  this experiment's* by Run Automatic Analysis.
- **Fit Peaks: the sample's position.** Under a calibrated geometry, Fit Peaks in a Window also says how much a
  sample 1 mm nearer to or farther from the detector than the standard moves every q and d (up to 100/D % for D in
  mm), which at a short distance is often more than the calibration's line check.
- **Shape misfit explained.** The note says that with many counts a slight asymmetry is enough, as on the strong
  rings of a calibrant.
- **A pending mask preview stays** when you switch between Detector, q map and Cake, and is drawn again on Detector.
- **Calibration numbers ranked.** The Methods paragraph says that the statistical 1σ of the distance adds at most
  σ_D/D to a d-spacing's relative error and that the line check gives the calibration's systematic uncertainty of
  absolute q and d within the q range of the standard's lines;
  Fit Peaks in a Window adds that another peak shape, fit window or sample position adds to the line-check bound.
- **The bar above the image** names a profile made by Geometry Calibration with its standard and date
  (*calibrated in GIMaP with silver behenate (AgBH) on …*) instead of *its stored values (no calibration file read)*,
  and Geometry Calibration names such a profile after the detector of its frame size (*Pilatus 1M 1043×981*) when
  neither the file nor **Detector model** names one.
- **The powder run's spacing** says that it comes from fitted peaks and replaces the one Results reads off the maxima
  of the curve; the row in Results says so first and names the value it replaces.
- **Peaks with tails.** The automatic analysis fits a peak whose tails a Gaussian misses again as a pseudo-Voigt and
  keeps it when it fits clearly better; Fit details names the shape. Widths and Scherrer sizes of such peaks follow the
  half-maximum width (on silver behenate the Gaussian gave FWHM 25 % too wide). A peak still badly described is marked
  *shape misfit* (asymmetric or with a shoulder) instead of *poor fit*, and the report's last column is now *notes*.
- **One spacing for an ordered structure.** The automatic analysis names the structure from every fitted ring, weak
  high orders included, and lists the weaker rings that are not its reflections (a second phase), as a second lamellar
  series with its own d when they form one (on the public silver behenate frame, d = 4.833 nm: an impurity). The
  model-free row *Characteristic length 2π/q** then gives that spacing for the same frames, so Results shows one
  number.
- **Use as Instrument Resolution** is greyed out, with the reason, on silver behenate and on an ordered mesophase,
  whose rings are wider than the instrument's; rings that are shape misfits are left out of the resolution. The
  report says the same: only a calibrant of large crystallites (LaB₆, Si, CeO₂) gives the instrument's resolution.
- **Needs attention: None** now adds that warnings on single results (a peak, a ring) stand beside them and the
  defaults taken are under Decisions.
- **Fit Peaks in a Window.** A peak added where there is none shows where it ended without digits it does not have;
  the series line says that L₀ (integral breadths, K = 1) and the per-peak L (FWHM, K = 0.9) are compared only with
  their own kind. The old lamellar ratio hint is gone: orders of one spacing follow only the Layer period rule. The
  ± of q and d include how far each peak moves with the window's edges (neither part includes a bias from the
  peak's shape or the calibration). The note on
  the ± says that the calibration's beam centre and tilt move each ring differently, on the standard by as much as
  its line check finds. When the geometry is a calibration made in GIMaP and unchanged, a line gives that check
  (*within 0.077 % of their q* on the public silver behenate frame, with the q range of the standard's lines), also
  in the saved table and record, and says when a peak lies beyond those lines or the curve is not a full ring. That
  bound applies to absolute q and d; a shift between frames with the same geometry is not limited by it
  (*Physics and Methods* 7.14).
- **Find beam stop** traces a holder of thin wires in transmission frames, which the threshold on the 3 × 3 mean
  missed: thin dark lines that leave the stop and run towards the detector edge are added to the polygon, and the lit
  area between two wires stays unmasked. The status line and Run Automatic Analysis say how many lines were added
  (on the public silver behenate frame, both wires of the holder, one to the detector edge and the other to 20 px
  from it).
- **Geometry…** with a saved profile in use says how that profile was made (calibrated in GIMaP on a standard, with
  its rings and date, or the source it was saved with).
- **Copy Methods Text** says how many bins of I(q) hold measured pixels when some do not (behind the beam stop, in
  detector gaps or masked), so a curve with fewer points than bins is explained.
- **Compare** notes when GISAXS curves were measured at different incidence angles.
- **Transmission frames** grey out what belongs to grazing incidence, each saying why: αi, Keep entered αi, the sample
  roll, Refraction in the film with From composition, the halves of Send to Fitting, and Beam height and Sample length
  in Fit Peaks in a Window. When Auto took a frame as transmission by its rings, the status line says how to go back:
  choose GISAXS or GIWAXS, then enter αi. A footprint typed there is no longer applied to a transmission curve whose
  profile carried an αi.

- **Layer period.** When three or more peaks are the orders of one spacing, the automatic analysis reports the
  repeat distance of the stack with its error, out of plane or in plane; orders that lie at one spacing only to within
  a few percent give the range of their spacings instead. The orders are found from the spacing fitted to all of
  them, so a first order a few percent off no longer hides the series; Fit Peaks in a Window finds its orders the
  same way. A series ends before two missing orders in a row.
- **The layer period and αc.** Out of plane, D depends on the film's critical angle: when D in vacuum and D inside the
  film differ, the row gives both and is marked to check until you give αc (one computed from a crystal's density
  counts as an upper bound). Peaks near an order that were left out are named, a phase scale under To check is named
  beside D, and the Methods section of the report describes how D was found.
- **The film's αc default.** Refraction in the film ticked with the field's starting value (0.15°), neither typed nor
  computed, shows a warning, becomes a point to check in the automatic analysis and is named as such in the record
  and the Methods text, which also say where a given αc came from. The hint for αc names From composition…, a
  crystal's density and the Yoneda band.
- **Fit Peaks in a Window: widths it cannot determine.** A peak that is not significant or whose width ended at its
  limit gets no size; a peak wider than 15 % of its q is not assigned to a reflection; a gap of the curve under a peak
  is named in its note.
- **A Yoneda band at the end of the search.** When the brightest row lies at the end of the range searched (αf = 1.5°
  or the top of the frame), the model-free values say that no band lies inside instead of giving αc and a density.
- **A background above the ring.** When the background beside a ring lies above it (rDoC far below zero), the row
  gives the reason without a number, and Batch Export's note gives it for *f not determined*.
- **Film… with a CIF of uncommon elements.** When GIMaP holds no absorption factor of an element of the CIF, the
  dialog says that β is taken as δ / 100 and that this matters only above αc; the dialog grows to show the whole
  result.
- **Methods text.** A long exposure is written as 18000 s, not 1.8e+04 s; a mask that covers only pixels left out
  anyway is no longer named, and the pixels the gap guard leaves out are.
- **Review αi follows the frame.** An open Review αi shows the new comparison once αi is measured or used again; the
  report says when the shadow trace near the beam gives an angle that was not used.
- **Where αc came from.** The export record names the source of the film's critical angle (entered, computed from a
  composition or a CIF, given to the automatic analysis, or read from a settings file); the Methods text names it
  without file names, and gives a correction left off that changes the intensities by 100 % or more as a factor.
- **A .poni's own comments are shown.** Loading a `.poni` shows the comment lines its calibration program wrote
  (when, with which calibrant, from which image), and the automatic analysis gives them beside the geometry.
- **Unit Cell says what its ± leaves out.** A line under the results, and the Methods text, say that the
  uncertainties come from the peak positions alone and that a wavelength or distance error scales every length.
- **Starting peaks at one place in Fit Peaks in a Window.** Add Peak on a starting peak that is already there says
  so instead of adding a second; peaks at one place in a saved list are fitted as one, with a note.
- **No range of an f that is not determined.** A ring that does not stand above the background gets *f not
  determined* without a range of f beside it; with a background you typed, the reason says so. The crystal
  orientation panel names the plane of the crystal f, reads *not determined* while the orientation is, and says that
  the measured ring f is that of the ring's own poles.
- **A phase that matches only at another scale is named.** When a phase you gave explains no peak at its own cell,
  Run Automatic Analysis tries one common scale of every d (up to ±10 %); if its rings then explain three or more
  peaks, Results says so (*None at its own cell; … matches 3 peaks if every d is 7.0 % larger: check the distance
  first*) and Needs attention names the peaks and the chance of such a match (Physics and Methods 7.10).
- **Rank Phases corrects for the number of phases ranked.** Beside each phase's p, the table gives the chance that one
  of all the phases ranked explains as many peaks at random; a match is marked as possibly chance from that number.
- **A trial cell is named as one.** A cell changed from its CIF's in Phases ▸ Selected Phase renames the phase in
  every table, plot and report (*…, cell edited: a = 6.9 Å*), and each assigned peak also gives its Δd/d against the
  CIF's own cell.
- **EDF header beam centre.** `Center_1/2` of an EDF header is read as the centre the file states: Enter Geometry
  starts from it and **Beam centre ▸ Use File Header Centre** offers it, as for CBF and NeXus.
- **Combine Detector Positions: frames with the detector moved fill the module gaps.** Analyze ▸ Combine Detector
  Positions… puts frames of the same sample taken with the detector moved onto the grid of the frame shown: the shift
  is found from their overlap (or typed) and applied in whole pixels, and the frames are combined by their exposure
  (and monitor). Before combining, the overlap is compared: a frame of another intensity at the same dose or with
  another pattern (a moved sample, beam damage, another αi, a wrong shift) is not combined until resolved. The
  combined frame is written with its counting error and a record of its inputs and shifts, and opened with the
  calibration and αi of the frame shown. The dialog counts the pixels no frame covers and, when the gap guard widens
  the gaps beyond what the shift covers, names the guard that fills them (for this combination only); the combined
  frame is not guarded again. Its curves take their error bars from its counting error, and its exports and Methods
  text name the frames, positions, shifts, gap guard and any frame scaled to the overlap. A frame of the wrong
  intensity is given the usual causes and whether its pattern is the same; a frame taken out again is named in the
  record. The Data step gives the time measured in all, and the Cuts step where a cut of the combined frame still has
  no points. A sum or a new combination of a combined frame and a frame it holds, or of two combined frames that hold
  the same frame, is refused. User Manual 5.2, Physics and Methods 4.13.
- **The `.poni` of a frame's own name comes first.** A `.poni` beside a frame named exactly like it is taken before
  one whose name only begins like the frame's (`run_2.poni` was taken for `run.tif`).
- **The Mask step names a gap guard that is off or not 3 px**, since the setting is kept between sessions.
- **Review αi names the entered αi before a frame estimate exists**, instead of “No αi given” beside the αi in use.
- **Where a curve has no points is named.** The CSV header (`# no points between`), the fit input and
  `_analysis.json` give the measured points on either side of each gap of a curve (a module gap, a masked range, the
  missing wedge), where no rows are written; inside a gap the plot's readout names them too.
- **Error bars on the plots.** Marks (eye) ▸ **Error bars (1σ)** draws ±σ on every point of the cuts and ring curves,
  correctly on a log axis, and in **Plot as Figure…** while shown. Off at first; the choice is remembered.
- **Fit Peaks in a Window on the cuts of a q box (GIWAXS).** On Box I(qz) and Box I(q∥) the table gives the peak's qz
  or q∥, 2π/|qz| or 2π/|q∥| (the spacing of the planes measured along that axis, not d) and L along the axis, and the
  saved table, its record and the Methods text name the axis and the box. No curve of a box offers a halo; on Box I(qz)
  and Box I(q∥) no powder ring is drawn or assigned; the footprint and the instrument's width are removed only when the
  cut runs within 15° of |q|. Beyond 15° no L is given (the width of the arc of a ring across |q| is not a crystallite
  size) and the line under the table says that 2π/|qz| of an arc is d/cos χ; within 15°, a peak that a ring's slope
  across a wide box widens by 20 % of its FWHM or more has its L marked as too small, with the advice to narrow the
  box. Refraction is said on qz, not on q∥; and on Box I(qz) the line under the table says when the substrate's
  reflection can give each reflection a second peak 2 k_z,i higher. Before, these cuts were fitted as I(|q|).
  Physics and Methods 7.14, User Manual 5.4.
- **The peak table says what its curve is.** Fit Peaks in a Window ▸ Save Table… writes where the curve was cut (the χ
  and q range, folded onto |χ| or one side of the surface normal), the input files with their SHA-256, the geometry
  (αi included) and the corrections in its `#` lines and its record, and is named `<stem>_<curve>_peaks.csv` by
  default. When any L is a lower bound, a line says that its error is the bound's own, not a range the size lies in.
  The table and the Area column's tooltip give the units of area and height (the curve's intensity × Å⁻¹, and the
  intensity).
- **Fit Peaks in a Window: a peak at a typed position, and a window on the curve chosen.** Type a position in **At**
  and press **Add Peak**. Choosing a curve the window does not lie on sets the window to the whole curve and finds its
  peaks (the full ring's window kept on a box cut left no points to fit). The starting peaks are named by the curve's
  axis (qz, q∥), and a window with too few points says to move it onto the curve.
- **A peak between two reflections is said to be a possible blend.** Its q and d can lie between theirs; the note
  suggests Add Peak or a χ region to separate them.
- **The specular spot is marked.** After Measure from frame or an automatic run, the Detector view shows the
  specular-like spot found (circle) and where the αi in use puts the specular beam (cross), under Marks ▸ Specular
  spot (found and expected).
- **One peak, one name.** In Fit Peaks in a Window, reflections of one phase within δ are joined
  (*MAPbI₃ (002/110)*) as in the automatic table and the plot, so the name no longer changes with the noise in q or
  after setting αc; (+n) counts the reflections of other phases.
- **The refraction line of a χ sector names its own χ.** On a sector or region that does not reach the surface
  normal, the possible shift is that of |q| at the nearest |χ| of the cut, not of a peak along the normal.
- **αi below the film's αc is said.** With αc set and αi below it, Fit Peaks in a Window says the peaks come from the
  top few nanometres of the film.
- **A fibre tilt says what to do.** When the rings lean but the horizon does not, the roll line says that no roll was
  applied and to type the Ring symmetry angle as ψ if the fibre axis is the surface normal. Instrument FWHM's
  tooltip says where the value comes from (a calibrant frame and Use as Instrument Resolution; a .poni holds none).
- **The Methods Text window saves its paragraph.** Save As… writes it as a text file. The window of a fit's or a
  panel's paragraph no longer says that Export Curves saves it too (only the frame's paragraph is exported).
- **Box edges below zero read as ranges.** Curve titles and Methods text write “q∥ = −0.140 to −0.060 Å⁻¹”, not
  “-0.140–-0.060”.
- **No beam-stop note before αi is known (GISAXS, GIWAXS).** The check looks above the sample horizon, which αi places:
  with αi missing (0° used) it took the stop over the direct beam for one that reaches the scattering.
- **The beam centre of each detector position.** A moved frame opened alone with the beam centre of the frame it was
  combined onto, or that frame and the combined frame with a centre set by hand for a moved frame, is named in the
  Geometry step with its own beam centre and **Use This Frame's Beam Centre**. The Mask step points to Combine
  Detector Positions when module gaps leave out more than 1 % of the detector.
- **Replace keeps the sample's angles.** Opening other frames with **Replace** keeps the typed αi, ψ and the critical
  angle of the Yoneda band, as the question says; **Replace and reset** forgets them.
- **A short or refused sum says why.** *Showing 1 of 2 frames* names what ends the sum (a file in another folder, of
  another format, …). A sum refused because it would count a frame twice leaves *Current frame not analysed* (not
  “unreadable”) and **Show individual frames** to show the frame alone.
- **The film's band or the substrate's.** The electron density of a single Yoneda band is followed by those of Si,
  SiO₂ and glass at the beam's energy: a band clearly below the substrate's is the film's.
- **The cut's line in degrees follows a new αi.** After αi was typed, the line under the cut editor kept the αf of the
  angle before (a band of rows keeps its q_z, as it fixes αi + αf), so it could show the angle from the direct beam;
  it is now worked out again with every analysis.
- **Fit trend: a model through the Parameter trend of a batch fit.** Folded under the Parameter trend: a straight
  line, an exponential approach, Avrami (JMAK) or a power law fitted between Fit from and Fit to, weighted by the
  bars, drawn over the points and saved with the trend table. A straight line through Δd/d₀ against a temperature
  gives the apparent thermal expansion α along that spacing; Avrami gives n and t½ (k in the tooltip), says when the
  points put the start of growth elsewhere than t₀ with the n it then gives, and is not offered against a
  temperature. A fit the points cannot settle (no plateau, the transformation between two frames,
  τ longer than the range) gives no numbers and says what to change. User Manual 5.6, Physics and Methods 11.21.
- **Background of a frame in transmission: Auto scales by T / T_B; a curve below zero after the background is
  said.** In **SAXS** mode, **Auto** beside the background's **Scale** multiplies the dose ratio by T / T_B: the
  sample's **Transmission T** (Normalisation) over the new **Background transmission T_B** (1 for air or the empty
  beam, else the empty cell's or the buffer's). Without one of them, the Mask step asks for it; without a dose ratio
  it asks for the scale. When a curve along q lies below −3σ for 5 points in a row after the background, the Mask step
  names the q range and what to check. The curve header, the record and the Methods paragraph name T and T_B.
  Grazing incidence does not use them. User Manual 5.2, Physics and Methods 4.6.
- **Fit Peaks in a Window ▸ d Along the Ring: d along the surface normal and in the plane, for the strain of a film.**
  On the full ring of a GIWAXS frame, the selected peak is fitted again in sectors of 10° of χ, and a straight line
  of d against sin²ψ gives d⊥, d∥ and how many % larger or smaller d∥ is, with errors, plotted with the sectors.
  It says in percentage points how far 1 pixel of beam centre and 0.01° of αc and αi move the difference; when αc
  is not set and refraction could move it by more than half, the answer is a range until αc is set. The two sides
  of the beam are averaged; when they disagree a note gives the change of Beam centre x that would bring them
  together, and above 2 % the result is refused. Not determined, with the reason, when the peak shows in fewer than
  4 directions, spans too little of sin²ψ, is not linear in it, or when the incidence angle is not entered. A
  "What to report" paragraph in the manual separates (d∥ − d⊥)/d⊥ from the in-plane strain. **Save Table…** writes
  the sectors with the line and the geometry. User Manual "Peaks in a window", Physics and Methods 7.15.
- **Lattice ▸ Refine from the Frame: d₁, s and αc of an ordered film with their errors.** With the drawn spots near
  the bright ones, the Lattice window fits the first spacing d₁, the shrinkage normal to the substrate s and, if
  ticked, the film's αc to the positions of the spots on the frame (lying cylinders, BCC, FCC). It gives each value
  with its error from the scatter of the spot positions, the spacing normal to the substrate with its error and how
  much smaller it is than in the plane, how much s changes for 0.01° of αi and of a fixed αc, the T and R spots it
  rests on and their RMS distance in pixels, and draws the maxima used; **Apply** puts the values in the fields and
  moves the drawn spots, **Undo** takes them back. A start up to about 10 % off is found by a search first. It uses only the channels the frame shows (R fades where the
  substrate reflects little), and says when α_c stays fixed and how much s depends on it. A structure the spots do
  not follow, a start too far off, a row of neighbouring spots taken for the drawn ones, or a left–right offset from
  the beam centre or the sample roll fits nothing and says what to check; lying cylinders on a BCC (110) film point
  to BCC (110). The export records the refinement (`refined_from_frame`). *User Manual* 5.10, *Physics and Methods*
  8.9.
- **Phases ▸ Add Common Phase: twelve phases often met in thin films, each with its reference.** Under *Substrates
  and electrodes*: Si, Au, Ag, In₂O₃ (ITO), SnO₂ (FTO), TiO₂ (anatase) and ZnO (wurtzite); under *Perovskites and
  precursors*: PbI₂, MAPbI₃ (tetragonal), α-FAPbI₃ (cubic), δ-FAPbI₃ (hexagonal) and CsPbBr₃ (orthorhombic). Each is a
  published room-temperature structure from the Crystallography Open Database, read like a CIF; the menu's tooltip,
  **Selected Phase**, the record and the report give the publication and the entry. On the command line:
  `--phase library:mapbi3`. *Physics and Methods* 7.10 lists the twelve.
- **GISAXS frames give a thickness or height, an in-plane length and the Yoneda band without a model.** The Results
  tab of a GISAXS frame opens with three rows: the thickness or height d⊥ from evenly spaced fringes along the vertical
  cut (a film with correlated interfaces, a layer of objects of one height), one value with the film's critical angle
  and a range without it; the in-plane length 2π/q* of the horizontal cut, read as Run Automatic Analysis reads it; and
  the exit angle of the Yoneda band, read as the critical angle and the electron density when αi was measured on the
  frame from the specular reflection or the sample horizon; a brightest diffuse row at or below the sample horizon is
  said to be there, with the step to check αi and the beam centre. **Plots** shows the fringes and the line through
  them; **Save…** writes `<stem>_model_free.csv` with its record. *Physics and Methods* 8.8.
- **Lattice of an ordered film (GISAXS).** **Lattice** in the image toolbar draws where the reflections of an ordered
  film appear: lamellae parallel to or standing on the substrate, cylinders lying or standing, spheres in BCC (110) or
  FCC (111) orientation. From the first spacing d₁ (and a contraction normal to the substrate) it places each spot and
  Bragg sheet twice, scattered from the incident wave (T) and from the wave the substrate reflected (R), refracted
  with the film's αc, on the detector image, the q map and the cuts, with a table of q∥, qz and αf to copy. Positions
  only: intensities are not computed. An export records the structure drawn (User Manual 5.10; *Physics and Methods*
  8.9).
- **A project keeps the phases of Phases**: each CIF by its path and SHA-256, a common phase by its name, a typed
  cell by its values, with orientation, edited cell, shown or hidden, and the overlay settings. A CIF moved since is
  left out and a changed one read again, each with a note. Close Project and opening another project clear them.
- **Batch Export of long series needs less memory and time.** The record `<batch>_batch.json` keeps, for each frame,
  the reference columns of what the batch wrote frame by frame (curve files, NXcanSAS, curves for Fitting, fits); a
  tables-only batch compares its frames through the tables. With tables only, a 2000-frame series writes a record
  about half as large and runs about a quarter faster. The record is written as it is encoded and appears complete
  or not at all; `README.txt` is written last, so a folder that has it holds the whole batch. **Series ▸ Results:
  batch fitting** adds the rows of new frames without drawing the table again.
- **The length scale 2π/q\* of a GISAXS cut passes over the tail of the central peak** when a peak or shoulder further
  out qualifies: a feature cut off by the start of the searched range is taken only when nothing else does.
- **A broad correlation peak of a GISAXS cut is read as a broad peak, not as a shoulder.** When the cut itself has a
  maximum that the peak search does not resolve — the correlation peak of particles usually is that broad — 2π/q* is
  read at it, *at a broad peak of the cut*, marked ≈; a shoulder is a change of slope without a maximum. In the Results
  tab a resolved peak gives the ± of its position, the thickness names the αc it was read at, and the **Next:** line of
  a thickness range opens **Refraction in the film, αc**. Run Automatic Analysis and its report read the cut the same
  way. *Physics and Methods* 8.4.
- **The reference peak of In-situ corrections is fitted, not read at its highest point.** A Gaussian on a line in
  `q_ref ± Δ` gives the centre and the height above the background; the aligned distance uses the exact
  L′ = L tan 2θ_obs / tan 2θ_ref. Δd/d₀ corrected this way no longer steps with the q bins: on a synthetic heating
  series it follows the expected 0.367 % to within 0.015 %, with errors of about 0.001 %. Batch Export says whether
  the frame on screen has the reference peak and offers that frame's own peaks to click; each frame's record gives
  the reference peak's q before and after the alignment, its error, FWHM and height; a Series map of corrected frames
  says so under its title. *Physics and Methods* 6.10.
- **The frame axis of a Series map starts with the logged quantity that changes during the run** (a temperature,
  not a beam current listed first in the file); a column that only counts the clock is the axis when nothing else
  changes. *Physics and Methods* 11.15.
- **Series ▸ Fit Peak… fits the peak of a peak trace in every frame** (Batch Export ▸ Fitting ▸ Peaks in a window,
  the window and the frames of the map filled in), with the errors of its position, d and Δd/d₀. A position, d,
  Δd/d₀ or width trace starts on the strongest peak of the first frames, the one Δd/d₀ refers to, rather than where
  the last frames change most (a phase that appears late), and leaves out the frames the line under the plot names as
  having no peak in the window. Batch Export lists its greyed fit choices with what each needs first.
- **Neighbouring GIWAXS peaks whose fit windows overlap are fitted together.** Alone, the window of one ring can take
  in the flank of a resolved neighbour (perovskite and PbI₂ 0.1 Å⁻¹ apart): at high counts that gave χ²_r in the
  hundreds or thousands, a *poor fit* and errors grown by √χ²_r. Their Gaussians now share one line background;
  a note under the peak table names the peaks fitted together, and the Results draw the joint model. A joint fit
  that would spoil a good single fit, change a width by more than a factor of 2 or turn a peak into a halo is not
  kept. *Physics and Methods* 7.4.
- **A saved plot keeps the reflections of known phases** drawn on it: the dashed lines, the labels the plot shows and
  the phase names in the legend (Save Plots…, Save Upper Plot…, Save Image and Plots as One Figure…).
- **A film from its composition and density.** A formula such as `CH3NH3PbI3` or `FA0.85MA0.15PbI3` and a density
  in g/cm³ give the film's δ, β and αc at the wavelength of the frame: in Series ▸ **Film…** (penetration depth Λ of an
  αi scan), and with **From composition…** beside **Refraction in the film, αc** and under **Absorption in the film**.
  With αc alone, β = δ / 100 is assumed, which makes Λ above αc several times too large for a film of heavy elements
  (β/δ = 0.06 for MAPbI₃ at 12 keV); the dialog says so (*Physics and Methods* 9.17, 11.16).
- **Formulas with S, F, Cl, P and other light elements.** A thiophene polymer such as P3HT (`C10H14S`), fluorinated
  or chlorinated molecules and phosphates now give δ and αc: f₁ of these elements is taken as their atomic number
  (αc within 0.3 % for P3HT). Their absorption is not tabulated, so the depth of an αi scan assumes β = δ / 100 and
  says so, and **Absorption in the film** gets δ alone and asks for β.
- **The background under a ring follows the ring's line shape.** Ring orientation (f, the pole figure, rDoC) reads
  the background under a ring from a pseudo-Voigt fit to I(q) when the ring has Lorentzian tails, and from a Gaussian
  fit when it has none (whichever the corrected Akaike criterion prefers). The I(q) of this fit gives each 5° sector of
  χ one weight at every q, so a strongly textured ring keeps its line shape on the pixel grid. A Gaussian baseline
  rose under a ring with tails and took that intensity from every χ, which lowered the random share and could give f
  above 1. Results can differ from earlier versions: on the public P08 frame the oriented share of PbI₂ (001) is
  0.26 ± 0.03 instead of 0.32 ± 0.04 (*Physics and Methods* 7.7).
- **The shares of a ring with two directions come with their systematic range.** The model is refitted with the
  exit-angle cut halved and doubled and the background ± 1σ, as for the range of f; a share that these settings move by
  more than its ± is given as its range (*63–78 %*) in Results, the report, the ring table and Batch Export
  (`sys low`, `sys high`), and the result says when some of these refits did not fit. Next to the horizon the in-plane part meets the Yoneda band, which the exit-angle cut keeps
  out only in part (*Physics and Methods* 7.11).
- **The background beside a ring next to the horizon.** Sectors of χ are joined only when a side band or the window
  has too few pixels, not when one slice of a band has, so a low-q ring keeps 5° sectors next to the horizon, where a
  Yoneda band can raise the background within a few degrees.
- **The automatic minimum exit angle without a critical angle.** Below an incidence of about 0.1° per Å of wavelength,
  **Orientation minimum αf** (Automatic) is twice the critical angle of the least dense common films (0.21° at 12 keV)
  instead of twice αi; give the film's αc for the in-plane share of a ring at such an angle.
- **Film thickness and attenuation length start empty.** Under **Absorption in the film** both fields read *required*
  until they are entered, instead of starting at 100 nm and 100 µm that applied a correction nobody chose; the line
  under the fields says what the correction still waits for. **From composition…** without an absorption factor (S, F,
  Cl …) fills δ and says there that β is to be typed.
- **The window a Series trace starts on sits on the peak, not on its flank.** Where a line grows unevenly, the
  greatest change can lie on the side of a peak; the window is now centred on the peak nearby, so a peak area or a
  ratio A / B no longer depends on how far the window cuts into the flank (*Physics and Methods* 11.2). The note on
  corrections left off under **Ratio of two peak areas (A / B)** gives how much they could change the ratio between
  the two windows, instead of the largest change over the whole curve.
- **Ratio of two peak areas (A / B)**: a ratio spanning a factor of 10 or more is drawn on a log axis (**Log y**),
  with its error bars; the first window button reads **Window A…** beside **Window B…**, and both sit on their own
  row under the plot's header, whole in a narrow panel. The point under the cursor gives each value on its own line
  with the axis symbol (*Λ = 37.4 nm*), and the sentence writes depths as *1360 nm*, not *1.36e+03*. The rows of a
  map against Λ are labelled to tell them apart (2.9, 3.0, 4.9 … 1039, not 3, 3, 5).
- **αi from the file names says so everywhere**: right after **use the file names**, the note no longer says that
  the frame's name gives none while it is analysed again, and Run Automatic Analysis names the source *File name*,
  not *Image header*.
- **The mouse wheel over the Series map scrolls the panel**, as over a plot; hold Ctrl (⌘) or click the map first to
  zoom. A series named by what its file names share no longer ends in part of a number (*film_ai*, not *film_ai0*).
- **Refine with Log-normal Sizes**: when σR/R of a GISAXS solution of Run Automatic Analysis ends at its upper bound,
  this button under the fit opens the solution in Fitting with its sizes as a log-normal by number of the same mean
  and spread by number, and refines it there. Fitting reports R as the median by number, with the means beside it.
- **Geometry Calibration**: the preview's save button asks in the interface language, names the file
  `<image>_calibration_rings.png`, starts in the folder of the last file saved from the window and says where the
  file went; the next export starts there too. A profile is named after the detector chosen in **Detector model**
  when the file names none, and the frame size reads rows × columns as in Analyze. Hints under the energy and the
  pixel size keep all their lines in a narrow window. An energy, wavelength or pixel size that nothing states yet
  reads *Required* in red, here and in Analyze's geometry dialog.
- **Help ▸ User Manual, Physics and Methods and Third-party Notices** say that the page opened in the web browser,
  or, when no browser opened it, where the page is.
- **The radius of a sphere with its shape given** reads *within about 23 % (9 in 10 fits of simulated cuts like
  this)*.
- **The ring-profile polarisation option sits under Polarisation, factor** in Mask & corrections ▸ Intensity
  corrections (GIWAXS): *When off, still correct ring profiles I(χ)* (before: *Polarise ring profiles by default*,
  below the Lorentz settings). It is greyed while the frame polarisation is ticked, since the ring profiles then use
  that factor. **Orientation minimum αf** shows *Automatic* in full.
- **A shoulder of a GISAXS cut counts only where the slope of the cut flattens.** The peak search also finds a
  "shoulder" on the bend of any falling cut, about a third of a central peak's width out (194 nm on a central peak
  0.01 Å⁻¹ wide), which is no length of the sample. A shoulder is now reported only where the log-log slope flattens
  between two steeper stretches; otherwise the in-plane length reads *none: no side maximum or change of slope of the
  horizontal cut away from qy = 0*, with Send to Fitting as the next step. A resolved maximum needs an SNR of 5, as a
  shoulder does. On the public GALAXI frame the cut now gives no length scale: its feature at 55.6 nm lies on the bend
  of the central peak, and BornAgain's model of the frame shows no change of slope there, with or without
  interference. *Physics and Methods* 8.4.
- **The composition check of a CIF phase leaves out hydrogen that the sites do not list** (as in most X-ray
  structures) and says so instead of flagging a mismatch, and allows for occupancies printed with two decimals (0.17
  for 1/6). Atoms really missing from the sites are still flagged.
- **SAXS frames give R_g, the Porod exponent, a characteristic length and the invariant without a model.** In
  **SAXS** transmission mode the Results tab opens with four numbers of the full-ring I(q): the radius of gyration
  from a Guinier fit, the Porod exponent of the high-q points with what it usually means, the length 2π/q* of a
  peak of I and the long period from I·q², and the invariant over the measured q. Peaks at 1:2:3 … are read as the
  orders of a stack of layers, with d from all of them. Each number says its window and unit, or why it is not
  determined or does not apply and what to do next (an unmasked beam-stop edge, particles too large for the lowest q,
  Bragg peaks in the high-q range); a slope that still changes is given as a range. **Plots** shows the Guinier,
  log–log, I·q² and Porod (I·q⁴) views; **Save…** writes the numbers with the analysis record (User Manual 5.4; *Physics and
  Methods* 6.12).
- **Find beam stop finds a small stop.** A stop and holder covering less than 5 % of the pixels searched around the
  beam got no suggested threshold; the dark–lit split now uses an offset of 10⁻³ × their median intensity, and asks for
  at least 20 dark pixels with a wholly dark 3 × 3 window, so that noise alone suggests none (User Manual 5.2;
  *Physics and Methods* 4.5).
- **The background's Scale shows the ratio Auto applies.** With **Auto** on, **Scale** is greyed and shows the ratio
  used for the frame shown; its tooltip says that the sample's transmission is not included. Untick **Auto** to enter
  a scale (User Manual 5.2).
- **The Mask step asks about an unmasked beam stop.** With no user mask, GIMaP traces the dark area at the beam as
  **Find beam stop** does, once per folder and detector set-up; when it finds one, the step reads *Beam stop not masked?* instead
  of ✓ and offers **Preview beam stop**. Nothing is masked until you apply it (User Manual 5.2; *Physics and
  Methods* 4.5).
- **A dim far field at grazing incidence is not taken for a beam stop.** Where the scattering falls to the level of
  the sample's shadow (far out along q_y, and just above the horizon), dark runs along the rows wider than a tenth
  of the frame are left out of the shadow: GISAXS stops are discs and rods across the rows; the arm of a stop held
  from the side, a thin bar with scattering above and below it, is kept. **Cancel** under a mask preview says that
  nothing was masked (*Physics and Methods* 4.5).
- **The beam-stop check looks only on the plane of incidence at grazing incidence.** A stop holds the direct or the
  specular beam; the dim strip just above the horizon between the specular rod and a Bragg rod of an ordered film
  is no longer offered as a beam stop (*Physics and Methods* 4.5).
- **A film's thickness fringe is not taken for the specular spot.** With the reflected beam behind a stop, the
  brightest fringe on the rod at q_y = 0 no longer gives a frame estimate of αi: a maximum with neighbours of a
  similar strength at even distances is one of a series of fringes (*Physics and Methods* 2.3).
- **Saved I(q) plots: labels on their own lines, no strip for a lattice.** A reflection's label stands on its dashed
  line, so it is not read as the label of the line beside it; the reflections of the Lattice window, which have no
  intensities, are no longer repeated as sticks of one height in a strip under the curve.
- **Previous results expired names αi** when only the incidence angle was changed after the automatic analysis.
- **Lattice starts from the cut's maximum when the cut names no structure.** d₁ is then 2π/q* of that maximum, and
  nothing is drawn until you choose the structure: the window no longer shows the marks of a structure the frame
  does not name.
- **One maximum does not tell the lattice.** When no maximum of the horizontal cut stands where hexagonal order
  (√3, 2, √7 × q*) or lamellae (2, 3 × q*) have their next reflections, the in-plane length says that the cut does not
  tell the arrangement, and which of those positions a gap of the cut or its end hides.
- **Send to Fitting writes to the export folder.** Send to Fitting, Send Both Cuts and the save dialogs start in the
  folder Export writes to: `gimap_analysis` beside the data unless you chose another (User Manual 5.8).
- **Fit Peaks in a Window says when other reflections lie under a peak.** When another reflection of the phases shown
  lies within FWHM/2 of a peak, its Note and the tooltip of L say that the width may hold it, so L may be too small;
  the saved table says so too. After a fit the plot labels the reflections the peaks lie on first (User Manual 5.4;
  *Physics and Methods* 7.10).
- **The beam stop traced by Find beam stop is named as such.** The mask record marks the polygon (`origin`), and the
  Methods paragraph says *the shadow of the beam stop, traced in the frame* instead of *a user-defined mask* (User
  Manual 5.2; *Physics and Methods* 4.5, 14.12).
- **GIWAXS pole figures give the relative degree of crystallinity of a ring.** The pole-figure result, its CSV and
  the report of Run Automatic Analysis give rDoC, the integral of the ring's pole density (I − b) sin χ over χ and over
  its q band, so that a sharper peak does not read as more crystalline. Where the flat detector misses χ near the
  film normal the pole fit fills that wedge and the result says how much it filled; a filled share of 5 % or more
  gives the value from the measured χ alone beside the filled one, and without a determined fit the measured part is
  a lower bound. Divided by the same reflection's rDoC in a reference frame of
  the same film thickness, αi, exposure and corrections, it compares crystallinity, for example before and after
  annealing (User Manual 5.9; *Physics and Methods* 7.13).
- **A Methods paragraph from the record.** **Copy Methods Text** in the Export step copies a paragraph for the
  Methods section of a paper, made from the frame's record: the measurement, the frames and exposure, what was
  subtracted, divided and left out, the intensity corrections (for GIWAXS also those left off, with how much they
  would change the curves), whether q_z is corrected for refraction, how the curves were made, the normalisation,
  the uncertainties and the release. It says only what the record holds and writes no file names. Its arrow copies
  it in English or in Chinese. Export Curves writes it as `<stem>_methods.txt`, Batch Export's `README.txt` carries
  that of the first frame, and the automatic analysis's report has a *Methods* section (User Manual 5.8; *Physics and
  Methods* 14.12).
- **Fit Peaks in a Window says whether q_z is corrected for refraction in the film.** On a GIWAXS curve that can hold
  peaks along the surface normal, a line under the table reads *q_z corrected for refraction in the film (αc = …)*
  when **Refraction in the film, αc** is set; without it, at an αi below twice the critical angle of common films at
  the wavelength, it says how far refraction can make q_z too large at the lowest peak and d too small (at αi = 0.15°
  and λ = 1 Å up to 4.1 % at q = 0.43 Å⁻¹, the bound for αc up to 0.25°), with where to set αc. The in-plane sector says nothing. The saved table,
  its record and Batch Export say the same; the rule is that of Run Automatic Analysis (User Manual 5.4; *Physics and
  Methods* 2.6).
- **Fit Peaks in a Window names the reflection each peak lies on.** While the Phases window shows phases, their rings
  inside the window are drawn in each phase's colour with their (hkl), and after Fit a **Reflection** column gives the
  nearest reflection within δ = max(3σ(q), FWHM/2), the rule of Run Automatic Analysis: **?** for a phase known only
  by its positions, **(+n)** when n more lie within δ, — when none does. On a χ sector the match is by |q| only, as the
  tooltip says. The saved table and its record list the assignments (User Manual 5.4; *Physics and Methods* 7.10).
- **A sum of frames is normalised to the level of one frame with a flux monitor too.** With **Exposure t_exp** and
  a header **Monitor M** both on, the monitor is a rate (a flux, a ring current), and a sum of N frames is now divided
  by its dose Σ t·M rather than by the sum of the exposures times the sum of the monitors, which made it N times
  too low. A typed exposure time counts per frame (a sum of N frames is divided by N times it), as does a typed
  monitor used without the exposure. A monitor used without the exposure (an integrated count) is summed as before
  (User Manual 5.2; *Physics and Methods* 4.12).
- **A background frame can be scaled by each frame's exposure or monitor.** **Auto** beside the background's
  **Scale** subtracts it in proportion to each frame's dose: the ratio of the exposure times, or of the monitor chosen
  under Normalisation (times the exposure ratio when the monitor is a rate); every frame of a Series or Batch Export
  gets its own. While Scale is the untouched 1 and the headers give another ratio, the Mask step asks to look at it
  ("measured with 10 s, this frame with 30 s: Scale 1 subtracts 33 % of the background this frame holds") with a
  one-click **Use the exposure ratio**; a Series map over frames of different exposure times says so too. The scale
  used and where it came from are in the frame JSON and in a header line of every curve file; the error bars use the
  same scale. The sample's transmission is not included (User Manual 5.2; *Physics and Methods* 4.6).
- **GIWAXS says how much the intensity corrections left off would change the curves.** Solid angle and
  polarisation stay off by default. When they would change the intensities between points of the curves shown by 10 %
  or more, the Mask step says by how much (on the public P08 frame: up to 71 %), that peak positions, widths and f are
  unaffected, and offers **turn them on**, which ticks only those that are off, with the polarisation factor the
  wavelength suggests. Run Automatic Analysis gives the same as a decision, the frame JSON keeps it in
  `correction_spread`, and Series ▸ **Ratio of two peak areas (A / B)** notes that the ratio itself would change but not
  its change from frame to frame. A GISAXS frame, where the change is a few percent, says nothing (User Manual 5.2;
  *Physics and Methods* 5.1).
- **A background that changes around a GIWAXS ring is subtracted at each χ.** The level under the ring is also
  measured beside it, in q just below and above the ring window, in 5° sectors of χ. When it changes around the ring
  beyond its errors (fluorescence divided by the polarisation factor, the weaker background next to the sample
  horizon), the ring profile, f, the pole figure and rDoC subtract it at each χ, and their errors include those of the
  sector levels; sectors with a spot or the arc of another reflection beside the ring are left out. The result gives
  the lowest and highest level and the f a constant background would give. On the public P08 MAPbI₃ frame f of the
  ring at 1.00 Å⁻¹ changes from 0.142 to 0.137 and the reduced χ² of the joint orientation fit from 5.6 to 2.3 (User
  Manual 5.9; *Physics and Methods* 7.7, 7.11, 7.13).
- **Smaller things.** **Find beam stop** says that its threshold is in the frame's units; the note after an export
  names the files written (the first four, then how many more); in Geometry Calibration a calibrant of the list
  shows its cell and certificate when the pointer rests on it (User Manual 3.1, 4.3).
- **Ring orientation no longer shows a texture that the source or a tilted detector makes.** Without a polarisation
  factor of the frame, ring profiles were divided by a synchrotron's horizontal polarisation, which makes an
  isotropic ring from an unpolarised tube or metal-jet source look stronger in plane (about 20 % at 2θ = 24°). A
  wavelength within 0.2 % of a laboratory Kα line (Cr, Fe, Co, Cu, Ga, Mo, Ag, In) is now taken as an unpolarised
  source, any other as a synchrotron; ticking the frame's **Polarisation, factor** proposes the same value. On a
  tilted detector the ring profile also divides out how the pixel solid angle changes around the ring (±13 % for a
  5° and a 3° rotation at 2θ ≈ 22°); an untilted detector gives the same profiles as before. The pole-figure result
  and the report name the factor, the source they assumed and the tilt correction (User Manual 5.2; *Physics and
  Methods* 5.3, 7.7).
- **Overlapping peaks and an amorphous halo can be fitted in one q window, with the apparent crystallinity.**
  **Fit Peaks…** above the curve plot (or **Analyze ▸ Fit Peaks in a Window…**) fits several pseudo-Voigt, Gaussian
  or Lorentzian peaks with a broad Gaussian halo, or a measured amorphous curve, on a straight background. It gives
  every peak's q, d, FWHM and area with errors, the Scherrer size (a lower bound without the instrument's width) and
  Xc = C/(C + H) inside the window with its error; Xc is not determined, with the reason, when the halo cannot be
  told from the background or the peaks, and a frame without a significant peak also gives its 95 % upper bound.
  **Use in Batch Export** fits the same window in every frame, each starting from the last clean fit, and writes Xc
  and the peaks against frame; **Results: batch fitting** in Series draws them against the frame axis, also a logged
  temperature. **Find Peaks** finds maxima down to 1 % as prominent as the strongest and keeps the peaks you added;
  closed and opened again, the dialog keeps its window and peaks. The lines under the plot say that the ± are
  statistical only and, above χ²ᵣ = 10, that the scatter about the fit makes them (User Manual 5.4, 5.6, 5.7;
  *Physics and Methods* 7.14).
- **GIWAXS Scherrer sizes without the beam footprint.** The sample lit along the beam broadens every GIWAXS ring,
  often more than the crystallites do. In **Fit Peaks in a Window**, **Beam height** and/or **Sample length** make
  each peak fitted convolved with that footprint at the frame's αi, so its FWHM and L are the crystallites' own;
  L is also given for the footprint ±10 % when it moves by more than 5 %, and only as a lower bound when the
  footprint hides the peak's width (User Manual 5.4; *Physics and Methods* 7.14).
- **The horizontal GISAXS cut says when it holds the specular reflection.** With αi near the film's critical angle
  the reflected beam lies in the Yoneda band: the Cuts step and the status line say that the peak at qy = 0 includes
  it, with **Mask it**; a Series map names the frames whose cut holds it, and odd frames among them say so (User
  Manual 5.3, 5.6; *Physics and Methods* 8.7).
- **A frame that reaches atomic spacings is GIWAXS.** Auto takes a frame as GIWAXS when the detector reaches beyond
  2θ = 20° or beyond q = 1.5 Å⁻¹, so a wide-angle set-up at a short wavelength is no longer taken for GISAXS
  (User Manual 5; *Physics and Methods* 2.4).
- **The background under a ring follows I(q) where it bends.** On the steep small-angle tail under a low-q ring or
  an amorphous halo under a sharp ring, the ring's background is taken from a curved baseline when that fits I(q)
  better, so a weak ring's rDoC and f are no longer pushed by the slope of the tail (*Physics and Methods* 7.7).
- **The widths of a series of orders tell size from strain or disorder.** When Fit Peaks in a Window fits three or
  more orders of one spacing, a line under the table gives the Williamson–Hall strain or the paracrystal g with the
  coherent thickness L₀, or says that the size alone broadens them (User Manual 5.4; *Physics and Methods* 7.14).
- **A peak with saturated pixels under it says so.** Fit Peaks in a Window, its batch fit and the peak traces of
  Series say how many saturated pixels lie under a peak, or which frames have them in the window, since its height
  and area are then too small and its width too large (User Manual 5.4, 5.6; *Physics and Methods* 7.14).
- **Substrate in the GISAXS results.** When the automatic GISAXS fit did not know the substrate, Results offers an
  optional **Substrate (GISAXS)** field (Si, SiO₂, plate glass, Au); run again to fit with the four-term DWBA. The
  report says where the substrate came from (User Manual 5.5).
- **Ordered structures from peak ratios.** The numbers without a model (SAXS) and **Fit Peaks in a Window** say which
  ordered structure three or more Bragg peaks are consistent with — lamellae, hexagonally packed cylinders, BCC or
  FCC spheres, or the double gyroid — with d₁ and the lattice length (the centre-to-centre distance of cylinders,
  the cubic lattice parameter), the reflections not seen, and the other structure when two fit; random or mixed
  peaks name none. On a GISAXS frame the window can be on the horizontal cut I(qy), for in-plane order, with the
  lateral coherence length L∥. **Run Automatic Analysis** on a GISAXS frame names the structure too when the sharp
  maxima of the cut fit one, and then fits no particle model to its Bragg reflections (User Manual 5.4, 5.5;
  *Physics and Methods* 6.12, 7.14, 8.4).
- **Run Analysis keeps a frame taken for SAXS in SAXS.** When Auto takes a frame for a transmission measurement,
  Run Analysis shows its curves and the numbers without a model instead of the grazing-incidence procedure; a ring
  frame run as GISAXS says to choose SAXS for a sample measured in transmission (User Manual 5.5).
- **Analyze gives the image more room on a laptop screen.** At 1280 × 800 the command bar fits on one row
  (narrower, its long texts are shortened as far as needed, *Run Analysis* first), the line under it says in one sentence what Run Analysis does with αi, and
  the image toolbar takes two rows: the colour map is chosen in **Levels ▾**, whose button shows it as a small strip,
  and in a narrow image panel **Save ▾** and **Panels ▾** move into **⋯**. **Phases** is not shown on a GISAXS frame
  unless phases are given. The sidebar is as wide as its longest label (User Manual 3.3, 3.4, 5, 5.4, 5.9).
- **A GIWAXS peak's d gives its 2θ for Cu Kα.** Hover over d in the peak table to compare a peak with a laboratory
  diffractogram (User Manual 1.2).
- **Saved plots are one-column figures in PNG, TIFF, SVG or PDF** (User Manual 3.4). Plots saved from Compare,
  2D Prediction, a Fitting series and the GISAXS results of the automatic analysis are 8.5 cm × 6.4 cm with 7 pt tick
  labels and 8 pt axis titles, whatever the window size; PNG and TIFF at 600 dpi, SVG and PDF as vectors with text
  kept as text.
- **Analyze ▸ Results: the answer first** (User Manual 5.5). Under the outcome line and **Save Report…**, one row per answer with a mark — ✓ determined, ! to check, — not available — and its value: for GISAXS the length scale 2π/q\*, the model, R and D of each population, the fit's χ²ᵣ and αi; for GIWAXS the peaks, the phases, f and the pole fit of each analysed ring, and αi. A value the curve does not determine begins with *not determined*, the value of the fit shown after it. **To check (n)** follows, one line per point (hover for what to do), then the peak table or the fit of I(qy). Where the inputs came from, every ring in words, the cut, the checks with the q map, the geometry and the full text of the report are under **Details**, closed. **Beamtime notes (optional)** fold away until opened, and the bar above the image no longer shows the calibration file's SHA-256 (its tooltip has the path and checksum).
- **GIWAXS orientation: the reduced χ² that decides whether a pole-figure fit is determined counts a 2 % systematic error of each 1° bin** (*Physics and Methods* 7.11, (7.48a)). Flat-field, polarisation, absorption and solid-angle corrections are uncertain by about this much, which counting statistics do not contain, so bright rings were judged too strictly. On the public P08 frame at its measured incidence two of the three rings analysed automatically are now determined; the joint phase-orientation fit gives 5.57 instead of 6.63 and stays not determined. Values, ± and the choice between candidate orientations are unchanged. The JSON records both χ² values (`reduced_chi2`, `reduced_chi2_statistical`) and the factor (`relative_systematic_floor`).
- **ALS 7.3.3 frames.** The module gaps of a Pilatus that a file stores as 0 (7.3.3 EDF frames) are left out like
  gap codes; before, they counted as measured zeros (about 8 % of a Pilatus 2M). The record gives their number
  (`module_gaps_left_out`). The `.txt` side file beside each 7.3.3 image is read: `Sample Alpha Stage` gives αi frame
  by frame, and `Izero`, `I1`, `GiSAXS Beamstop Counter` and `Beam Current` are offered as monitors; the side file is
  recorded with the frame's files. *Physics and Methods* 4.1.
- **GIWAXS unit cells.** Analyze refines lattice parameters and strain from indexed peaks on one frame or across a series, with uncertainties, peak residuals and exports. A resolved fibre axis also permits a directional strain fit. The crystal-orientation report pools unresolved near-random populations with the isotropic fraction.
- **GIWAXS film absorption and crystal orientation** use refracted incident and exit waves near the sample horizon, including evanescent attenuation below the critical angle. For a frame correction, enter the optical constants at the measurement wavelength or select a film CIF. The attenuation-length option retains the large-angle geometrical correction.
- **Curves exported while αi is unknown (a preview at 0°)**: the warning stays on screen until you close it.
- **The frame list of a multi-frame file shows its frames.** For a NeXus series or a multi-frame EDF, Analyze's frame
  list was empty (one blank row); it now lists *1 · run.nxs*, *2 · run.nxs*, …. The table of cuts in Chinese no longer
  cuts off the position line of a row.

- Analyze can measure sample roll ψ from the shadow or Yoneda band and the two sides of a GIWAXS ring or a GISAXS specular rod. The applied angle sets the sample axes for cuts, pole figures and reflection overlays. Automatic analysis reports the estimates and applies a resolved roll at three standard errors. **Measure from frame** applies a measured ψ under the same condition: a smaller one is shown with *Within 3σ of 0°: not applied. Enter ψ to use it.*, the current ψ stays, and the αi measured with it uses the ψ applied. The Geometry step's field reads **Sample roll ψ (αi: in the bar above)** and holds ψ alone; **Measure from frame** sits under it.

- **Auto takes a sample measured in transmission as SAXS** when no αi is known and the frame scatters below
  the beam about as strongly as above it (at grazing incidence the sample shadows the lower half), also without
  sharp rings: particles in solution, a polymer. A frame whose detector hardly covers what lies below the beam
  does not tell; choosing **SAXS** for it is no longer called a mismatch (User Manual 5, Physics and Methods
  2.4).
- **Find beam stop** is the first tool of the Mask step. **Preview mask** traces the dark area at the beam centre with a 2 px margin (at grazing incidence above the sample horizon only) and shows the threshold it used; **Apply mask edit** adds it as one polygon, the same pixels in every frame. A dark area larger than 15 % of the detector is flagged (User Manual 5.2; *Physics and Methods* 4.5).
- The geometry summary of the Geometry step gives the pixel size and the energy beside the distance and λ (User
  Manual 4.1). The halves menu of **Send to Fitting** is headed *Curve sent: halves of the horizontal cut*; each
  choice says in its tooltip what Fitting receives, and choosing one says in the status line what is sent (User
  Manual 5.3).
- The Fit table of a GISAXS automatic analysis warns about values of the particles at a search bound; those of the
  background, the beam tail or the resolution are named in a plain line under it (User Manual 5.5).
- The Export step of the step list says where **Export Curves** writes and, once it saved the frame shown, where it
  saved it, with a tick, until the frame is analysed again (User Manual 5.8).
- **Crystal orientation** reports the mosaic width and fraction of each of up to two fibre components, including two widths about the same plane normal. It models exit transmission from the CIF composition and reports per-ring residuals. The public MAPbI₃ frame has an asymmetric horizon loss that prevents a quantitative texture assignment.

- With phases loaded, Analyze and Run Automatic Analysis fit a shared crystal fibre texture to each phase's assigned GIWAXS rings. The Pole Figure tab shows how each reflection family contributes, with mosaic width, oriented fraction, competing axes and per-ring residuals.

- **Flat field (detector response).** Mask & corrections ▸ Corrections has a **Flat field** (**Choose…**, **×**;
  off by default; GISAXS and GIWAXS): every frame is divided by a detector image of its size (CBF, TIFF, EDF,
  NeXus/HDF5) or a `.npy` array, normalised to mean 1 over the pixels it keeps; pixels where it is at or below
  0.05 are left out and counted, and one of another size is refused, never resampled. It comes right after the
  background, and with the GIWAXS intensity corrections the factor is `F = F_Ω F_P F_A F_ff`. For photon counts
  the error bars follow it (`scaled_poisson`: Var = I / F²). Batch Export, series and the folder watch use the same
  flat field; settings files keep it; the JSON record has `corrections.flat_field` (file, SHA-256, normalisation
  mean, pixels left out). `tools/gimap_agent.py auto --flat-field PATH` does the same (a missing file: exit code
  1), and every report names the flat field among its Decisions. *Physics and Methods* 4.10.
- **Opening data**: for a source of several frames, the new window **Import Frames** asks which frames to list
  (all, a range with every n-th, or frame numbers counted from 1); **Choose Frames…** changes it later, and only
  references are listed, so a stack of thousands of frames opens quickly. **Cancel Import** stops a slow import;
  a folder whose frames lie one level down (one subfolder per detector) is opened there. A source is taken off
  the list with a right click (**Remove Source from List**, **Show in Folder**, **Copy Path**) or `Delete`.
- **Watch** (beside **Clear**) watches a folder during a measurement: new frames are listed and the newest is
  shown once it is completely written; with **Export ▾ ▸ Export New Frames While Watching** each new frame is
  exported once, into `gimap_analysis/` beside the data.
- **Curves** has a **Log q** option alongside Log I. Plot selections keep their original data coordinates when
  the axis scale changes.
- **Geometry…** and **Enter Coordinates…** stay open while applying the beam centre. Coordinates show four
  decimal places; **Centre step** sets the remembered increment for arrow buttons, keys and the wheel. **Live
  Preview** refreshes the curves as the centre changes, combines rapid adjustments and preserves the curve zoom.
- **Make Left and Right Symmetric** finds the horizontal axis with a global coarse search, then refines it using
  the displayed column mean and log-distance weighting so low-q structure keeps its influence. Masked pairs stay
  fixed during refinement. Only x changes; 0.0001 px is the numerical stopping tolerance, not a measured
  uncertainty.
- **Symmetry axis on noisy cuts and with the beam near an edge.** On a noisy cut the axis found by Make Left and
  Right Symmetric and Run Automatic Analysis is no longer pulled by up to a quarter pixel towards quarter-pixel
  positions: each mirrored difference is divided by the noise its interpolation leaves. On synthetic frames with a
  known axis the error fell from 0.15 to 0.06 px (root mean square). A beam near one edge of the frame, whose far
  side runs into a long low tail, no longer makes the search fail (*Physics and Methods* 8.2). The Methods
  paragraph names a centre set for the analysis only when it differs from the profile's at the 0.1 px it gives.
- **Precision of the counts.** Frames with counts above 16,777,216 or stored as 64-bit floats are read and summed
  without rounding to single precision; integer samples outside ±2⁵³ are refused. Unsigned 32-bit TIFFs are read as
  unsigned, so counts above 2³¹ are no longer taken for negative gap codes; their largest value (0xFFFFFFFF) marks a
  missing pixel, as in NeXus files (*Physics and Methods* 4.1, 4.3).
- **Pixel maxima and rates…** lists, for each selected frame or sum, the largest valid pixel before and after the
  analysis corrections and that value per second of exposure, and saves the table as CSV with valid negative values
  and hot-pixel counts. A frame without a usable exposure time is listed with the reason. When a watched sequence
  changes, the table is cleared and offers **Scan again** (*Physics and Methods* 4.3, 14.2).
- **Sums in Data.** Sum a contiguous selection of one detector stack, or the last single-frame files of the list with
  **Sum last files…**; Data shows the raw maximum, the total exposure and the mean rate, and **Save raw sum as TIFF…**
  writes the sum with a JSON record of its sources. A saved sum reopens as a sum, with its frame count and confirmed
  exposure. **Show individual frames** resets the group size.
- **Colour limits.** **Find min and max across frames…** finds the lowest and highest valid readings of the selected
  frames or sums, applies one linear scale and jumps to the maximum. **Min–max** checks every pixel of the current
  image, including bright spots between sampled pixels. Replacing the file list releases the previous detector, q map
  and cake limits. Saved detector pictures have square pixels with their edges on whole pixel coordinates.
- **Incidence angle.** The line below the command bar shows a typed angle that is still pending (press Enter and wait
  for the curves before exporting or sending them), and says before GIWAXS peak search that curves calculated without
  a known angle are a preview. Such curves are marked as previews on screen, in the exported tables and in the record
  (*Physics and Methods* 14.2). **Keep entered αi** sits below the command bar as well as in Geometry; starting
  automatic analysis takes a valid angle typed there even without Enter. Geometry tells the angle stored with the
  instrument profile (**Profile αi**) from the one used for this frame, and moving to a frame in another folder keeps
  an entered angle but marks it as carried over until you confirm or change it. Records and the regular peak table
  keep the original angle, its source and the angle used.
- **Header checks.** Analyze, Series and Batch Export flag frames whose header wavelength or detector distance
  conflicts with the geometry used for q, including exposures inside a sum, and Analyze shows the conflict above the
  image, also when an instrument profile is reused. A header that leaves the wavelength at 1.0 Å and the distance at
  1.0 m (the values of an unset detector) is not compared (*Physics and Methods* 3.6, 11.1).
- **SAXS in transmission.** **Run Analysis** applies the selected calibration and updates the curves without asking
  for a grazing angle, and applying another calibration from Results keeps the transmission curves and settings. The
  left and right sides of the frame can be compared with one horizontal half angle; regions reach ±180° and keep their
  direction when reloaded. The full ring runs from −180° to 180°, its radial grid is set under More cut settings, the
  map outlines follow the detector azimuth and projected radius, and pointing at the whole-ring curve reads the
  nearest bin's q, mean intensity and pixel count (*Physics and Methods* 6.11).
- **The first GISAXS cut.** Entering qz or an exit angle in it selects the pixels whose centres lie in that
  interval, and Fitting shows the interval and the pixel count; use pixel units to select detector rows. **Use band for
  Fitting** copies the qz interval of an extra horizontal band to the first cut (*Physics and Methods* 6.7).
  **Set horizontal cut rows…** controls the plotted and exported horizontal curve as well as the fit input. GISAXS
  results, reports and export headers distinguish the halves used for analysis from the signed qy points of the
  horizontal CSV and fit input, which are never averaged.
- **GISAXS cuts** keep exact pixel boundaries when you type a band and label bands moved by hand. Enter the first and
  last detector rows directly with **Set horizontal cut rows…**. When the first cut is hidden or another horizontal
  curve is selected, the status line after sending or exporting names the cut that went to Fitting, without a
  question.
- **Export.** Analyze has one export command, **Export Curves** (`Ctrl+E`; the command bar, the **Analyze** menu and
  the first button of the Export step). It writes the curves with their settings and sources into `gimap_analysis/`
  beside the data without asking; the line under the button names the folder, and **Change…** there picks another
  one for the frames of the same data folder. GIMaP asks for another folder only when that one cannot be written.
  Earlier files are kept: when a name is taken, the whole set goes into a numbered subfolder.
- On a GIWAXS frame, **Send to Fitting** asks whether to go to the diffraction peaks or to send I(q) to particle
  fitting; only sending the curve writes files. After you chose **Send I(q)** once, it sends without asking for the
  rest of the session.
- Drop an Analyze settings file on Analyze to reuse its geometry; a local profile with the same name is kept. Manual
  curve exports name the source setting, and Run Analysis keeps an explicitly selected SAXS transmission mode.
- The Mask step shows how many marked pixels were already excluded and how many the user mask adds. It starts with what is left out (the summary card, **Leave out hot and dead pixels**, **Fill gaps from the mirror side (GIWAXS)**, **User mask**) and puts the intensity sections below. A mask that covers only pixels already left out says that it changes nothing, also in the step list (*Mask changes nothing*).
- When a TIFF header cannot be read, Analyze suggests checking the transfer or choosing another frame, and Export tells
  an unreadable frame apart from a cut still running or a failed settings change. While a new file is read, the old
  plots are hidden.
- Save an original detector frame directly from the image with **Save ▾ ▸ Convert original frame…**.
- **Batch Export ▸ Numbers without a model (GISAXS).** The thickness or height d⊥ from the fringes of the vertical
  cut (a range without the film's αc), the in-plane length 2π/q* and the Yoneda band's exit angle of every frame,
  each on its own cuts, in `<batch>_gisaxs_numbers.csv` with a trend plot, the frames in Series ▸ Results: batch
  fitting, and a summary per frame in the batch record. No model and no network: a growing film's d⊥(t) in seconds.
  The table has the same columns in every batch, and its header gives αi with where it came from. A frame whose
  brightest diffuse row lies below the sample horizon is marked *Check geometry*: αi or the beam centre is likely off, and
  the header, the README and the end of the batch say in how many frames; its vertical cut in Series ▸ Results shows
  the horizon, the brightest row and the film's αc. User Manual 5.7, Physics and Methods 8.8.
- **Batch Export ▸ Settings gives αi and its source.** An αi nobody typed is shown with where it came from: the
  instrument profile, the file, or measured on the frame. User Manual 5.7.
- **One table of the checks against independent references.** Physics and Methods 14.13 lists where GIMaP's pixel q,
  I(q), calibration, cut model, optical constants and spray model were compared with pyFAI, pygid, BornAgain and
  CXRO, on which data, and how closely they agree.
- **The readout gives the spacing.** Over a plot with q on its axis the readout adds d = 2π/q (2π/qz or 2π/qy along
  one direction); over a GIWAXS frame it adds the 2θ of that spacing on a laboratory diffractometer (Cu Kα), to
  compare with a powder pattern. User Manual 5 (the window of Analyze), 5.4.
- **Save Image and View as Figure keep the zoom.** The figure of the detector image, the q map or the cake shows the
  area on screen; Fit view first gives the whole frame. Save Image and Plots does the same. User Manual 5.8.
- **Xc out of plane and in plane (GIWAXS).** On the full ring, Fit Peaks in a Window also fits the out-of-plane and
  in-plane sectors with the ring's shapes, the amorphous halo as the internal standard, and gives both values. Where
  they differ, the result says that the peaks are textured and that the Xc of the full ring then follows the texture
  as well as the crystalline fraction. Batch Export ▸ Peaks in a window writes `Xc out of plane` and `Xc in plane`,
  draws them beside Xc in the trend plot and says when the texture changes across the frames. The manual says what
  to report. Physics and Methods 7.14; User Manual 5.4, 5.7.
- **The second ring of the reflected beam is named only where it can be seen (GIWAXS).** The Phase assignment
  report gives the share of the beam in the film that a silicon or glass substrate reflects at the frame's αi and
  names a second ring for each hkl, with its offset in q_z, from 1 %; below that it says none is expected.
  Physics and Methods 7.11; User Manual 5.9.
- **A ring with two directions is read as such (GIWAXS).** Crystallites with a set of planes parallel to the
  substrate and others with them perpendicular to it — edge-on and face-on crystallites of a conjugated polymer —
  give a Hermans f that averages the two and can be near 0 though no crystallite is random. Every ring is also
  fitted with two directions and a random part; when that fit describes the ring clearly better than one direction,
  Results, the reports and Phases ▸ Pole Figure give the three shares with their 1σ, and Batch Export ▸
  Orientation has `fraction parallel`, `fraction perpendicular` and `fraction random` columns and draws them in the
  trend plot. Each part holds at
  least 10 % of the crystallites or of the measured intensity: a lobe along the normal holds few crystallites for its
  intensity, so one as bright as the lobe in the plane is read too. User Manual 5.5, 5.7, 5.9; Physics and Methods
  7.11.
- **Fit Peaks in a Window names the strongest peak.** Each area is also given in % of the largest in the window,
  the strongest peak is in bold, and the saved table has an `area (% of largest)` column. User Manual 5.4.
- **After Clear, a typed αi waits to be kept.** Clear starts another data set, often another sample, and the αi
  typed for the last one was used for the next frames without a word. It now stands as **Entered before Clear ·
  Keep** beside the field and in the Geometry step until you press Enter in αi or click Keep (or type another), and
  an export meanwhile records `incidence_entered_before_clear`. User Manual 4.1.
- **Unit Cell: a change like a calibration error.** When every refined cell length differs from the reference by more
  than 2 % in the same direction, the Unit Cell tab says that a distance or wavelength error gives this and points to
  **Geometry… ▸ Distance from a known peak** before the change is read as strain.
- **Return in a field enters its value.** In **Fit Peaks in a Window** and in **Phases**, Return in a field no longer
  presses a button (it pressed **Find Peaks**, replacing the peaks, or **Add from CIF…**). In the series **Window…**,
  Return in the lower edge moves on to the upper edge, and edges in the wrong order are named. **Phases ▸ Selected
  Phase** has a **System** (cubic to triclinic): for a cubic cell, typing a sets b and c.
- **Analyze, Clear starts a new data set.** **Clear** forgets the αi typed for the frames and **Keep entered αi**, the
  sample roll, the critical angle entered for the Yoneda band, the background frame and the sample's transmission and
  thickness, and turns the intensity corrections (solid angle, polarisation, film absorption and refraction, Lorentz
  factor) off again: the next sample takes αi from its header or the instrument profile, or shows the preview at 0°
  until you enter it. A proposed polarisation factor follows the source of a new frame (0.99 at a synchrotron, 0 at a
  laboratory Kα line), with a notice; a factor you typed stays.
- **Peak areas are not amounts.** The sentence under **Ratio of two peak areas (A / B)**, the **Area** column of **Fit
  Peaks in a Window** and its CSV say that the areas of two phases' peaks are not their amounts.
- **Replace and reset forgets the Fit Peaks window.** The next sample starts Fit Peaks in a Window afresh; Replace
  keeps the window and names it among what it keeps.
- **Another detector's mask is not kept.** Replacing the frames with frames of another size takes out the masks,
  flat field and dark frame of the detector before, with a note naming them, instead of failing every frame; the
  replace question names them among the settings it keeps. A mask of the wrong size says how to clear it.
- **αi: 0 means not given.** Typing 0 or deleting the value in the αi field returns to the frame's or the profile's
  angle, as **Back to Profile αi** does; the Methods text never states an incidence angle of 0° as the measurement's.
- **A pole figure keeps the automatic results.** Opening the pole figure of one ring no longer expires the results
  of Run Automatic Analysis.
- **Unit Cell: omitting one centre compares the same model.** A subset too small to refit the q zero shift of the
  full fit is undetermined instead of giving a range beside the main value.
- **The report keeps the Unit Cell warnings.** Its refined-cell section says when every cell length changed the same
  way beyond 2 % (check the geometry first) and when the starting cell was edited away from the CIF.
- **Xc at grazing incidence names the substrate.** Without a frame of the bare substrate subtracted, a line under Xc
  says that the halo also holds the amorphous substrate's scattering; the record and table header carry it.
- **Series: a refused Time (s) says why.** Time chosen for frames without a time stamp or exposure time shows frame
  numbers and says so under the axis, pointing to a log of the run. The stages table carries the frame's time and the
  logged quantity like the other tables.
- **Fit Peaks in a Window: Remove Peak, and the plot on the window.** Remove Peak removes the peak selected in the
  table, or the one added last; a window typed fills the plot.
- **Batch Export starts by a click.** Enter in a field (Save to) no longer starts the export.
- **Series: a clock is not offered as a monitor.** Divide frames by leaves out a rising time column and a point
  counter.
- **A peak no phase explains is a point to check.** When a phase matched and a clear peak is left, To check names
  its q and d and points to Rank Phases.
- **Crystal orientation: two widths about one plane are judged by their total share.** A sharp core and broad wings
  about the same plane describe one mosaic distribution; when only one of the two shares is below three standard
  errors, the orientation and its total share are determined and that line says *share not determined*. The result
  also states each ring's q window and whether it is automatic or the I(χ) band, since the oriented share depends on
  it.
- **Rank Phases: a minor phase among the main phase's peaks.** Each phase after the first also says how many of the
  peaks the first phase leaves it explains, with their probability; a phase that could be chance among all the peaks
  but not among those left says to add the first phase and rank again. A CIF whose data block is a database number
  (`data_9009114`) is named after its formula.
- **Batch peak fits ready for a figure.** The trend plot of Peaks in a window names each peak by the phase and hkl
  Fit Peaks assigned it, gives the area its unit, shows several peaks' positions as the change of d from the first
  frame, and uses round time ticks; the README says what the plot is drawn against. A peak on two reflections of
  one phase keeps one label in every frame (*002/110*).
- **Parameter trend fits** say when χ²ᵥ is below 0.2 and which errors the numbers rest on.
- **Fit Peaks in a Window: Copy Methods Text.** Two paragraphs for a paper's Methods: how the curve was made and how
  its peaks were fitted (profiles, halo, the definition of Xc, how the sizes were made and whether they are lower
  bounds, the phases assigned, the uncertainties). A curve without point uncertainties is fitted unweighted, and its
  errors come from the scatter of the points.
- **Saved I(q) with phases: a stick pattern under the curve.** Every reflection is a stick in a strip under the
  curve, one row per phase, as high as its relative intensity; over the curve only the reflections a peak was
  measured at keep a dashed line and their label (reflections of one phase at one peak share it), and labels no
  longer print over each other. A phase without atom sites has sticks of one height.
- **Rank Phases: which peaks a phase explains.** Under the table, the selected phases with the q of the peaks each
  explains, and the peaks none of them does; the record gives `explained_q` for every phase.
- **Series: a changing beam is said.** When a beam monitor of the file headers changes by more than 10 % over the
  frames and the frames are divided by no monitor, a note names it with its range, and its link divides by it.
- **Crystal orientation: Copy Methods Text.** In **Pole Figure ▸ Crystal orientation (from phase)**, and under
  **Methods** in report.md: how the rings were integrated, the film optics, the texture model, the rule for
  *determined* and the uncertainties.
- **GISAXS: weak scattering is no beam stop.** Above the horizon, only an area about as dark as the sample's shadow
  below it is offered as the stop: the band below the Yoneda band or a dip between correlation peaks no longer is.
- **Keep entered αi: one choice in two places.** The box in the bar of the automatic analysis and the one in the
  Geometry step now follow each other both ways.
- **Series: one time axis.** With **Time Step…**, the frame axis lists the step's time columns only, also before the
  heat map is built and after the list is cleared.
- **Automatic analysis of one-frame files.** For a list of files with one frame each, *Decisions* says that the
  frame shown was analysed and how to analyse the final state (**Sum last files…**); the progress names it.
- **Automatic GISAXS: Save Plot… saves a figure for a paper.** The solution selected in the table is drawn as
  Fitting's Save Plot draws its own: the fitted points with σ, the points not fitted in grey, the fit, the residuals
  under it and the state of the fit in the title, on a q axis that starts near the fitted range; the report's picture
  is the same figure.
- **Automatic GISAXS: one verdict on a fit.** The reported solution is judged as Fitting's Results judges a fit: a
  χ²ᵣ above 10 or residuals on one side along stretches of the curve make it a poor fit (Needs attention, and the
  figure's title), while deviations within 1 % of the intensity are said as the precision of the data, with usable
  values whose ± may be too small. The overview card marks the fit quality by the same rule.
- **Automatic GISAXS: how far the size moves with the model.** When the probable models place the radius of the
  population that accounts for most of the curve differently, by more than the fit's own interval, the R row of the
  Results card (and its D row for D) and the point to check on the model give the range (*6.8–8.4 nm over the probable
  models*) with the number of models and their weight. The share of the intensity a population is given is now its
  part of the fitted curve (the mean of I_p/I over the fitted points), no longer its normalised amplitude.
- **Batch Export: the GISAXS model table says more of each fit.** Each frame's row adds the verdict Fitting would give
  (`fit`), each population's part of the fitted curve (`share`) and the 68 % intervals of R, h and D; when the most
  probable composition changes between frames, a line at the top says how often each was chosen.
- **The film's αc from a phase.** **From composition…** (Corrections ▸ Refraction in the film, and Absorption in the
  film) also takes a phase from a CIF shown in Phases: its CIF gives the composition and the density of the crystal. The dialog
  says that a porous or mixed film has a smaller αc.
- **The instrument's resolution is offered again in later sessions.** A calibrant given with **Use as Instrument
  Resolution** is kept with the date it was given; in a later session Fit Peaks in a Window offers it, while
  **Instrument FWHM** is not known, for frames of its distance, wavelength and pixel size. **Use Them** takes it;
  it is never taken by itself, since the beam size and the slits change the widths too. **Clear** forgets it.
- **Methods text for the unit cell and for d along the ring.** Unit Cell and d Along the Ring… each have **Copy
  Methods Text**: the frame's paragraph, then how the cell was refined (peaks used and left out, zero shift,
  refraction, reference cell, errors) or how d was measured along the ring (sectors, the line through the means of
  the two sides, refraction, errors), in English or Chinese.
- **One name for cylinders standing on the substrate.** Fitting, Batch Export and the 1D Predict window call them
  *Upright cylinder*, as the automatic analysis and Predict parameters do (Chinese: 竖直圆柱, as before); the columns
  of an in-situ table read `1_Upright_cylinder_R_nm` where they read `1_Vertical_cylinder_R_nm`. Files and saved
  models keep reading the earlier names.
- **Clear says the αi it clears.** The notice after **Clear** names an αi that was set and is now cleared with the
  data.
- **Time Step… reaches Fitting.** With a constant time step set in the Series tab, **Send Series to Fitting** and
  Batch Export record each frame's time in its Fitting input (`frame_time_s`, `frame_time_from`), so that Fitting's
  trend is drawn against time; a clock of the detector wins.
- **Fitting in-situ: the model's origin and the first frames.** Before Start, a model set up on a curve of another
  series is said, with how to check it on a frame of this one. A first or last frame that differs most from its
  neighbours is named but fitted (an end has only one neighbour, and a fast change starts there). The trend shown
  first is the R of the population with the largest scale, and a saved trend's title names the series without a
  path.
- **Fitting: one end of a range in the words of the fit.** A distance at its upper bound on a log scale is said at
  the end the fit's notes name; the note on DWBA intervals at large q_z·R points to the four-term DWBA only for a bare
  substrate of known material and asks to compare the two χ²ᵣ.
- **Series stages name the reflection.** With phases listed, what grows or falls most between stages names the
  reflection at that q (*q 0.9 (PbI2 001, +76 %)*), not the q alone.
- **Results: the peak cap is in view.** Under the peak table a line says how many of how many candidate peaks were
  fitted, and **Fit the 24 Most Prominent** runs the analysis again with a larger cap.
- **Find Peaks in a narrow window** finds a peak that fills much of it, and says what to do when it finds none.
  On a tall amorphous halo it no longer starts a peak on the halo's top when the fit has a halo, and without one
  it says that the maximum is as broad as a halo.
- **Series: a map built with other settings says which** (the incidence angle, the mask, a geometry from another
  profile with both names).
- **Saved files say what they hold.** The Rank Phases table names its frame; the full peak table keeps how the curve
  was made and leaves the replay recipe to the report (its header line was 0.2 MB); a finished automatic analysis
  that asks for an answer reads *COMPLETED, NEEDS INPUT*.
- **Use in Batch Export** opens Batch Export with Fitting ▸ Peaks in a window chosen. A lower-bound size reads
  "≥ 50.03 nm", without ±. The Frame axis no longer lists a greyed Time (s) beside the time of Time Step….
- **Fit Peaks: a note when χ²ᵣ is below 0.2.** The points then scatter much less than their σ, and the ± kept from σ
  are larger than the scatter alone would give.
- **An rDoC far below zero is a point to check, not "no ring".** When the background measured beside a ring lies above
  it (a low-q peak beside the specular rod), the ring's row reads *Background beside the ring above it* and says to type
  the background in Pole Figure or narrow the band.
- **Series: Time Step… for frames taken at a constant interval.** Frames without a clock of their own get the time
  (n − 1) × step as the frame axis, in seconds or minutes, used in the exports, Parameter trend and Batch Export.
- **Exported plots keep their points and error bars.** Save Plot and the trend of fitted values draw measured values as
  points with their ±1σ bars, wrap an axis title too long for the axis, and the trace under a Series map names its
  window. Phases are drawn in colours no region curve uses; the GIWAXS I(q) plot is titled *I(q): full ring and
  sectors*.
- **Fit Peaks: Remove Peak removes the peak of the selected row** (the seed nearest its fitted q). Replace clears the
  Unit Cell results of the frame before. An αi typed without the space before ° is read.
- **A ring's f as a range when one value is open.** When too little of the χ range was measured for one value, the
  ring's row in Results gives the range f lies in, as Pole Figure does, instead of *f not determined*.
- **Rank Phases.** **Phases ▸ Rank Phases…** ranks the CIFs of a folder and the twelve common phases by how well
  their powder rings explain the peaks of the frame's I(q): the share of the peak area explained times the share of the
  phase's strong rings seen, with the probability that rings at random explain as many peaks, the strong rings not
  seen and the median Δd/d. After adding the main phase, rank the peaks it leaves unexplained to find the next.
  **Add Selected** adds the chosen phases; **Save…** writes the ranking as CSV with its record. User Manual, Phases;
  *Physics and Methods* 7.10.
- **Pole figures: reflections in one ring.** When a ring holds reflections at nearly the same q (002 and 110 of
  tetragonal MAPbI₃), the pole figure says so and where their shares in the legend come from.
- **Fit Peaks in a Window: a value can be deleted.** Deleting **Beam height**, **Sample length** or **Instrument
  FWHM** leaves it out (*not given*, *not known*) instead of putting the number back.
- **Phases ▸ Pole Figure.** The pole-figure and crystal-orientation plots have a **Save** menu (image or data). A pole
  figure fitted before the frame was analysed again is removed, with a note to fit it again. **Copy Methods Text**
  states the χ cutoff when **Fit up to χ** is below 90°. Messages of the Phases window appear on that window.
- **Rank Phases: the peaks the first phase leaves.** The note gives, beside *p* over those peaks, the probability that
  one of the phases ranked after the first explains as many of them at random.
- **Save Image and Plots.** Reflection labels no longer shrink the I(q) panel to a strip, the legend lies on a light
  ground over the reflection lines, and the curves are named as on screen, in the program's language.

### NeXus / HDF5 files

- **Frames added to a stack before their pixels are written are not counted.** A detector writing as it measures can
  make its HDF5 stack longer before the frame's pixels are in the file; until they are, the frame is not counted,
  so a watched folder never hands out a frame with an empty module.
- Every NeXus/HDF5 suffix is read: `.nxs`, `.nx`, `.nx5`, `.h5`, `.hdf5`, `.hdf`, and every frame of a file. The
  content decides what a source is, a file name only proposes: one frame per file, a whole series in one file,
  one file per detector module (P03 Lambda 9M: `…_m01.nxs` … `…_m11.nxs` are a set only when they hold the same
  dataset and module shape at different module positions; they are stitched), or a master with its data files
  (Eiger). A folder lists each source once.
- Analyze's Data step says what a source is (“11 module files · 240 frames · stitched”), how its frames are
  oriented, and what is left out: a module file that is missing or holds fewer frames (the frames every module
  has are used), a data file that is missing, other image datasets in the file. Asking for a frame beyond the end
  is an error, never the last frame instead.
- **Orientation of non-Lambda files changed.** Files written by the Lambda server (P03) are read as before: the
  modules stitched by their translations, then transposed and flipped. Every other NeXus/HDF5 image is now read
  as stored, row 0 on top, like the CBF or TIFF of the same detector; before it was transposed and flipped as
  well. A geometry or a mask made on such a file before no longer fits it: check it (a square frame still matches
  its old instrument profile by size). GIMaP's own HDF5 frame exports read back unchanged; they now mark
  `/entry/data` as NXdata with `signal="data"`.
- Header values are read in their units: an exposure in ms (as the Lambda files store it) becomes seconds,
  energies in eV or keV, lengths in mm, cm or m; a value in a unit GIMaP does not know is left out rather than
  guessed. In unsigned integer data the largest value of the type means “no data” and is left out.
- Files compressed with bitshuffle or LZ4 need `hdf5plugin`, now in `requirements.txt`. A file still being
  written is read as far as it is and read again when it changes; a file another program holds is said so, and
  one that its writer on the same Windows PC holds locked is read once it is closed; a file left open by a writer
  that ended says how to read it (`h5clear -s` on a copy).
- **Exposure time.** The exposure comes from `count_time` or `exposure_time`; a frame period (`frame_time`, which
  includes the readout) is no longer used, and a short exposure array no longer repeats its first value. Missing time
  units and exposure counts that do not match the frames are flagged. Exposure-normalised results, and dark and
  flat-field scales, of files that gave only a frame period or an incomplete or multidimensional time array change:
  repeat them (*Physics and Methods* 4.12).

### Geometry and calibration

- **A frame of a calibration standard checks the geometry in use.** When the file name names a standard (AgBH, LaB₆,
  CeO₂, …), the Geometry step compares its rings with the standard's lines, whatever the geometry came from (a .poni,
  a profile or a calibration). A geometry of another set-up, which moves every ring by nearly one factor, marks the
  step *Geometry off the standard's rings* and gives the offset and the distance the rings ask for, with **Calibrate
  on this image…**; the public silver behenate frame with its test .poni reads *+3.18 %*, *1583.3 mm would be about
  1633.7 mm*.
- **A silver behenate solution at half the distance is no longer rated High.** A solution that leaves orders between
  its matched rings unseen is at most Medium, and Low at every other order, with the warning *Orders this solution
  predicts between the matched rings are missing in the image*.
- **A profile saved from a .poni is named after its detector and the file** when the frame's header names no detector
  (*Eiger2 1M 1030×1065 · run_geometry.poni* rather than *Detector 1030×1065*), so that profiles of different files no
  longer replace one another; a Pilatus frame of a known module layout takes the data-sheet name (*Pilatus 1M*) also
  when the file spells it otherwise, as Geometry Calibration names it.
- **A .poni beside the frame that is not used is named.** When a profile picked in Instrument profile comes before it,
  the Geometry step says *beamline.poni beside the frame not used (a profile is picked in Instrument profile)*.
- **Find Calibration Automatically says what it did** in the status line: the geometry kept or set, with the distance
  before.
- **Return in a field of the calibration window confirms the value** also when it reaches the field's text box
  directly, or when no field has the focus; it never starts Auto Calibration.
- **The Methods sentence of a calibrated geometry** gives the beam centre with its 1σ and the fitted tilt angles with
  theirs, in place of the total tilt without one.
- **An exported .poni names the detector model, the 1σ and the energy's source** in comments; the file keeps pyFAI's
  generic detector with the pixel sizes and frame shape, which pyFAI and other programs read as written. A .poni of a
  tilted detector from Analyze's **Export .poni…** also gives, in a comment, the distance D along the direct beam
  that GIMaP shows; the file's Distance is pyFAI's, D cos rot1 cos rot2.
- **The Geometry step shows a calibrated distance with its 1σ** (the public silver behenate frame: *1633.42 ± 0.35
  mm*) while the frame's distance, wavelength, beam centre and tilt are still those of the calibration.
- **The Methods text gives the X-ray energy to five significant figures** (*1 Å (12.398 keV)*), as precisely as the
  wavelength beside it, instead of two decimals (*12.40 keV*).
- **The detector tilt says how far each angle is from zero**: its tooltip gives rot1 and rot2 in units of their
  1σ (the public silver behenate frame: *rot1 lies 2.1σ from zero, rot2 3.8σ*), also near the 2σ limit.
- **A narrow candidate table** names the standard by its formula, so the ring count and confidence of each solution
  stay in view; the values of the selected solution wrap instead of being cut off.
- **A file Geometry Calibration cannot read** leaves the image and solution of the last read on screen, and the status
  now names them; the path bar shows that image again.
- **The geometry dialog in Chinese** shows the source of a saved profile and its standard in Chinese.
- **Find Calibration Automatically after a run keeps that run's results** when the geometry and the other inputs stay
  as the run had them; when they change, the geometry is shown alone and the peaks and phases need a new run.
- **A profile saved by Apply in the Calibration window counts as made in this session.** Run Automatic Analysis no
  longer says it was picked from the saved profiles by detector and asks to check it, as after Save to Profile.
- **Calibration window.** Return confirms the value typed in any field and never starts a calibration. File names
  with *AgBe* or *behenate* select silver behenate. Identical candidate rows are shown once. Ring residuals in the
  calibration file are measured to a fraction of a pixel (they read 0 before). The `.poni` comments name the standard
  in words and say that its distance is pyFAI's (to the point of normal incidence), which differs from GIMaP's
  distance along the beam on a tilted detector. A saved profile matched by detector reads *Saved profile*.
- **Reports** give the distance to 0.1 mm and the wavelength to five digits, and no αi for transmission. The
  saturation check names every reason it could not run, with the next step.
- **How good is the calibration in q.** Every calibration integrates its image and measures where each line of the
  standard lands: *Matched rings* shows the largest |Δq/q| (for example *5 · |Δq/q| ≤ 0.077 %*) and its tooltip each
  line. *Detector tilt* shows the two angles with their 1σ (an angle smaller than twice its 1σ is consistent with
  zero) and how much the fitted tilt changes q on the image. A calibrant far from the detector is checked in bins of
  one pixel, so narrow rings are measured too. An energy you typed is said to be unchecked by the rings: at small
  angles another energy gives another distance that fits as well (*Physics and Methods* 3.3).
- **A file that names no detector.** When a Pilatus frame size gave the pixel size, the calibration window names the
  model that frame size belongs to instead of *Model unknown*, and the geometry line of Run Automatic
  Analysis says a saved profile was picked by frame size, not by detector.
- **The profile keeps the calibration in numbers** (standard, lines, ring-point RMS, 1σ, wavelength, line check), every
  analysis record copies it, and *Copy Methods Text* states it when the frame's distance, wavelength, beam centre
  and tilt are the calibration's, without the calibration image's name: with the fitted tilt and its 1σ, and where
  the energy came from (the energy is not fitted).

- **Geometry… takes the beam centre from the file header and names what it could not find.** Without a saved
  profile, the dialog opens with the distance and the beam centre a frame's header states, and says so under the
  fields; a distance or a centre the file does not state is called a placeholder in orange (1000 mm, the middle of
  the frame), with what to do (User Manual 4.2).
- **Save Profile** on a profile matched by detector first says what would change (distance, beam centre,
  wavelength); a second click replaces it, a new name keeps both (User Manual 4.2).
  The geometry line of Run Automatic Analysis says where a matched profile came from and what to check.
- **Analyze ▸ Geometry: the sample–detector distance from a known peak** (User Manual 4.2; *Physics and Methods*
  3.9). Under **Distance from a known peak**, enter the spacing d of a reflection you know (of the film, the substrate
  or a calibrant on the sample) and press **Find Distance**: the distance that puts that peak at q = 2π/d fills the
  distance field, with the change and a ± from the fitted peak position alone. Beam centre, tilt and wavelength are
  kept. With several peaks within ±15 % you choose which one is meant: each is listed with the distance it would give,
  a change above 10 % is marked unlikely, and when only one is within 10 % it is chosen for you to confirm; a change
  above 10 % and a peak mostly out of the sample plane without a critical angle are pointed out. **Save Profile** records where the distance came from,
  and the automatic analysis marks that peak as the *calibration reference* in its peak table: its q and d are not
  measurements. Without the window, `tools/gimap_agent.py auto … --known-peak D` does the same for GIWAXS frames when
  exactly one peak within ±15 % changes the distance by at most 3 % of a calibrated distance (10 % of another;
  `--known-peak-max-change` raises the limit after a check of the peak); peaks set aside are named as a point to check.
  Otherwise the distance is kept and the report asks, listing the distance each peak would give (User Manual 10.7).
- **Measure from frame** now measures incidence αi alongside roll ψ. Analyze records the shadow, specular and available GISAXS Yoneda estimates with their uncertainties. Automatic analysis uses a resolved measurement when the nominal angle is missing; it replaces a nominal angle that differs by more than 3σ only when two features of the frame each exclude it (below). **Keep entered αi** retains the nominal value.
- **αi from the frame: one feature no longer replaces the angle you gave** (*Physics and Methods* 2.3; User Manual 4.1). The frame angle replaces an entered, noted or header αi only when two features of the frame (specular spot, shadow edge, Yoneda band) each exclude it; with one, your angle is kept, and *Needs attention* names the feature, its value and how to adopt it (exit code 2 on the command line). On the public P08 frame with 0.075° entered, the run keeps 0.075° and reports the spot's 0.501 ± 0.012°. A frame estimate that supplies a missing angle from one feature alone is listed as a point to check. A maximum confined to one pixel row (a hot pixel, a one-row streak) is no longer taken as the specular reflection.
- **Review αi** opens a comparison under the bar above the image: the reference αi and its source, the frame estimate with each feature, the angle in use and why, and **Use frame αi** (enters the frame value, rounded to 0.001°), **Keep nominal αi** and **Edit αi…**. With **Keep entered αi**, the bar says *Entered αi … kept · frame suggests …* instead of asking to review αi again. An αi typed into a question of Results is labelled *Your answer*.
- **Calibration finds a long distance with few rings on the detector.** Three Si rings in a detector corner at
  140 mm no longer lose to chance matches at a short distance: every distance scale is checked on the image. A
  solution more than 25 % from the estimated distance says so; an alternative the image supports much less than
  the best solution is Low; choosing *Custom* for **Distance range** opens its bounds (User Manual 4.3, Physics
  and Methods 3.3).
- **Si, Au, corundum (Al₂O₃) and Cr₂O₃ are calibrants of Geometry Calibration.** Choose them in **Standard**; a path
  that names one beside a word such as `powder`, `std` or `calib`, or by its certificate (`SRM640d`, `SRM676a`),
  selects it. Their lines follow from the cell and the space group (the cells of pyFAI's calibrant library). Auto
  Detect still compares AgBH, LaB₆, CeO₂ and their mixture only: the first line of Si lies 0.36 % from that of CeO₂.
  Run Automatic Analysis fits images of these standards too (User Manual 4.2, 4.3, 10.5; *Physics and Methods* 3.1).
- **Which calibration a frame gets.** A saved PONI no longer passes its geometry or incidence angle to other frames by
  detector size alone: a calibration file is used without asking for the frames of its own folder and of the folders
  where you confirmed it, which the instrument profile keeps. In another folder Analyze holds it back and offers
  **Use “…” for This Folder** above the image, and automatic analysis preselects the calibration you confirmed last,
  so one click confirms it. A restart no longer keeps a PONI selected. Automatic analysis asks before using a
  calibration found outside the frame's folder and its subfolders. A `.json` and a `.poni` of the same calibration
  count as one (the `.json` is used); when their contents differ, GIMaP reports the conflict (*Physics and Methods*
  1.4). An αi answered in Results for another folder stays, marked as carried over until you choose **Confirm αi**
  or enter another value.
- Desktop automatic analysis pauses when it finds several different local calibration files and asks which to use;
  when the notes name several, choose one, and run again to apply the choice before exporting or sending curves.
  Automatic calibration search skips JSON files that are recognisably not calibrations.
- Calibration summaries show the folder of the calibration file. Curve records include the checksum of the PONI or
  calibration JSON used, and automatic reports name the calibration file recorded in the instrument profile when it
  is unique.
- **A `.poni` opened with the frames is their calibration.** Dropped with them, or selected with them in **Open
  Data…** (the dialog now offers `.poni`), it is applied as **Load .poni…** applies it once the first frame is shown,
  and saved as their instrument profile; the automatic analysis uses it without a search. A file for another frame or
  pixel size, one without a wavelength, or several `.poni` files at once are not used, and the status line says why.
  Analyze's record (`geometry_resolution.calibration_origin`) and the automatic analysis's report
  (`geometry.calibration_origin`) say who picked the calibration (`opened_with_frames`, `chosen`, `automatic_search`),
  and the bar above the image in Results says the same (*Opened with frames · …*, *Chosen · …*, *Found
  automatically · …*) (User Manual 4.2).
- **Detector distance of the file header.** When it is more than 5 % from the calibration, the bar above the image
  reads *⚠ Check distance · …* with *Keep or change the calibration in the Geometry step.*, and the Geometry step
  explains both distances. **Keep Calibration** there settles it for the session, for frames of the same data folder
  with the same calibration file and header distance: the bar then reads *Calibration kept · Current curves … mm ·
  File header … mm (nominal)* without a warning, the automatic analysis records the decision instead of asking, and
  the export record keeps both distances with the decision (`header_distance_review`). The distance used does not
  change (User Manual 4.2; *Physics and Methods* 14.2).
- **Too little ring evidence.** When too few rings are confirmed or the arcs give too little support, Geometry
  Calibration marks the candidate Unverified: its values are shown, its rings and RMS read —, and the preview draws
  no centre or rings for it. **Apply** or an export asks once for such a candidate (default **No**), and the mark goes
  into the profile source and the exported PONI. Automatic analysis stops on a GIMaP calibration with this mark;
  Analyze skips an adjacent PONI with it. When you load it yourself, Analyze uses it without a question, the Geometry
  step says *Unverified calibration* until you replace it, and exports record `geometry_status: unverified`. Low-signal silver
  behenate calibrations made before could hide a wrong tilt behind a low point RMS: check them against several outer
  arcs (*Physics and Methods* 3.4).
- For large ring-point residuals Geometry Calibration also tries the opposite tilt directions, and a free tilt fit
  with a point RMS of 1 px or more gets a warning and is not rated High. Check tilted calibrations made before against
  several outer arcs, even when the distance looked right and the confidence was High (*Physics and Methods* 3.4,
  3.8).
- For strongly tilted silver behenate images, a bright, nearly closed ellipse can recover a missing distance candidate
  (*Physics and Methods* 3.8).
- Calibration takes rectangular pixels into account when it finds the centre and matches rings. Calibrations of images
  binned along one axis can change, especially when only a few rings matched: repeat them (*Physics and Methods* 3.2,
  3.3).
- Geometry Calibration needs both pixel sizes; a missing one no longer defaults to 172 µm. Editing the scale or the
  energy clears the old fit and disables Apply and Export until you fit again (*Physics and Methods* 3.3).
- When you edit a calibration, the solution shown follows the edit and is marked unverified; fields you did not touch
  keep their full precision, and the record keeps the original fit apart. Press Enter to confirm a manual beam centre
  or distance; edits of an imported calibration update its row, and a manual JSON export is read back to check the
  saved geometry and removed when it differs (*Physics and Methods* 3.8). Geometry exports suggest a new name instead of replacing an existing
  `.poni`.

### Automatic analysis and AI

- **The size of the refraction shift.** With kinematic q the report's *Decisions* gave the shift of q_z as up to
  about k·sin αi; next to the sample horizon it is larger. They now give about k·sin αi near or below the film's
  critical angle αc and up to k·sin αc more at the Yoneda band (for GISAXS: about k·sin αc at the Yoneda band, plus
  up to k·sin αi when αi is near or below αc).
- **A size spread at its upper bound.** The point to check no longer says the sizes spread at least that widely: it
  says the cut asks for a wider spread than the Gaussian gives, which log-normal or two sizes, or a shape that is not
  the model's, can cause, and keeps **Refine with Log-normal Sizes** as the next step.
- **Batch trends of a depth scan against αi.** When the Series map's frame axis is the frame number and the frames
  are a depth scan, the batch fit table gains an `alpha_i (deg)` column and its trend plot is drawn against αi
  rather than the file names.
- **A gap along a textured ring.** A detector gap tangent to the rings along the surface normal masks the bright
  part of a textured ring over part of its peak and makes a step in I(q). Such a peak is now a **Peak edge** point to
  check when the masked pixels change I(q) there, even if they are well under the 20 % of the ring the check took
  before; an isotropic ring under the same gap is not.
- **Peaks seen only in a sector.** In GIWAXS, Run Automatic Analysis also searches the in-plane and out-of-plane
  sector curves and adds to the peak table a clear peak there (at least 5σ) that the full ring does not show: a
  reflection lying in one direction of a textured film, such as the π–π stacking of an edge-on polymer on its
  amorphous halo. Its q, FWHM and size come from that sector, and its note says where it was seen. It is compared
  between the sectors, used for the phases and analysed as a ring, with the amorphous halo's shape as the
  background under it.
- **Ordered GISAXS films.** A weak maximum between the reflections, such as a side lobe of the cylinders' form
  factor, no longer hides the lattice: the structure is named and the maximum left out is named with it. Results
  gives the spacing of the first reflection with the lattice length (*d₁₀ = … nm, centre-to-centre distance … nm*),
  the values to quote; the length scale 2π/q\* of the strongest maximum says so. Reflections not seen are named by
  index, *20 (2 q₁₀) not seen*.
- **Rods or rings.** When the horizontal cut of a GISAXS frame names an ordered structure or has a narrow side
  maximum, Results and Run Automatic Analysis say whether it continues up the frame as a rod, above the top of every
  ring through it. The row **Rod or
  ring** reads *a rod … arranged in the plane, length from qy* (domains standing on the substrate, a layer of
  particles) or *no rod above qz = …: compare with the image*, with the length scale 2π/|q| for the case of a ring (a
  range until the film's critical angle is set). A frame too faint to show the rod leaves it not determined. The export
  records it, and the Methods paragraph says that the rod was followed.
- **Rings indexed in |q|.** When no rod continues and the maxima of the horizontal cut stand at one lattice's ratios
  in |q| = (qy² + q′z²)^½, Results and Run Automatic Analysis read them as rings of domains of every orientation:
  the lattice with d and its ± (peak positions and the spread of q′z over the cut's rows), how much d changes for an
  αc 0.01° higher, and a Methods sentence. Without the film's critical angle the lattice is only suggested, with the
  step to set it, and **In-plane length** begins with *not determined* until it is set. A run that reads rings lists
  the lattice before 2π/q\*, fits no particle model and says why in its fit section. Maxima of the vertical cut where
  it crosses those rings, and fringes whose two halves differ by more than 20 %, give no thickness.
- **The run's Methods paragraph** now says how the thickness, the ordered structure, the rod or the rings were read,
  as the exported `<stem>_methods.txt` does; without a fitted model its uncertainty line speaks of the maxima's
  positions, not of R, h and D. The count beside the run's time is that of the steps in its list.
- **Cuts editor below the film's αc.** An automatic horizontal band below the critical angle set in **Refraction in
  the film, αc** keeps its exit angle and rows in the editor, where it read *nan*.
- **Rings in Lattice.** **Lattice** offers lamellae, hexagonally packed cylinders, BCC and FCC spheres and the double
  gyroid in domains of **every orientation (rings)**: each reflection is drawn as a ring of radius |q| in the film,
  solid in T and dashed in R, with both branches ending on the Yoneda band, and marked where it crosses the cuts. On a
  frame whose rings Results indexed, the window opens on them, with their d₁ and αc, and follows them when Results
  indexes them again. Saved figures of the image, on the detector axes as on the q map, and the figure of the image
  and plots keep the drawn reflections, their legend (with αc, and T solid and R dashed for rings) and the marks on
  the cuts.
- **Rings at the film's αc set.** On the film's Yoneda band the rings are read at q′_z = K_i, where the band's maximum
  makes them, so an αc set within or above the cut's rows indexes them; an αc at which they index no lattice leaves
  them suggested at the band's exit angle, and **Rod or ring** says that the αc set does not index them. The vertical
  cut's crossings of those rings are then no false thickness. **In-plane length** gives the d₁ of rings suggested at the
  band's αc after *not determined*, as Run Automatic Analysis does, and the Methods paragraph names the αc they were
  read at. Rings that index no lattice (for example with αi entered 0.01° off) leave no ✓ on 2π/q_y or on a thickness
  from the vertical cut, which still crosses them. The Lattice window names a start taken from the frame as the source
  of its αc, and Return in one of its fields no longer closes it.
- **Rings with q′_z fitted.** With four maxima or more on the film's Yoneda band (six for a cubic lattice), the rings
  are indexed with one q′_z fitted to them, q_y,j² = Q₁² m_j/m₁ − q′_z², so that neither αi nor the film's αc enters
  d₁: on a synthetic frame of cylinders with d₁₀ = 22.0 nm, 22.009 ± 0.050 nm for αi entered 0.192°, 0.20° or 0.21°
  and any αc, where the αc read gave 22.10 ± 0.24 nm at the true αc and no lattice with αi 0.008° low. **In-plane
  length** gives the lattice marked ✓ without asking for αc, the tooltips give the fitted q′_z, the Methods paragraph
  describes the fit, and Lattice draws the rings at the film's αc (else the band's exit angle), so that rings drawn
  away from the image's show an αi or αc that is off. Three maxima are still read at the film's αc.
- **Common film materials and mixtures.** **From composition…** fills the formula and bulk density of polystyrene,
  PMMA, cellulose, Kapton, SiO₂, Si or Au, and **Mix with a second material** gives a blend or a block copolymer of
  two by volume: δ and β weighted by volume, and αc from the mixture's δ. The record and the Methods paragraph name
  both materials and their volume percentages.
- **Film αc well above the Yoneda band.** When the critical angle set in **Refraction in the film, αc** lies more than
  0.03° (and three standard errors) above every Yoneda band of the frame, the row **Yoneda band** asks to check the
  film's material and density, or the energy, and says when it is at or above αi. The warning that the field's
  starting value is used closes once a value is typed or computed. The Geometry tooltip of the Yoneda material says that it serves αi, and
  that the film's refraction is set in Mask & corrections.
- **Pixel rows of a cut in the CSV.** Under its `# region:` line, whose rows and columns are pixel edges, an exported
  cut gives `# pixels:` with the rows and columns counted as the window counts them, both ends included. `# geometry:`
  of the curve files and of the saved numbers without a model gives the film's αc with where it came from.
- **Yoneda band after an αi measured from the band alone.** The row no longer asks to check αi and the beam centre:
  with no reflected beam or horizon on the frame, its tooltip says why the band gives no critical angle. Typing αi
  after a measurement selects **Keep entered αi**, as the manual now says.
- **Thickness fringes across detector modules.** The fringes of the vertical cut are read in the stretch between
  module gaps that shows the most of them, not in the longest one, where far out they have often faded: a cut that
  gave *fewer than three fringes* now gives d⊥. When the film's αc makes no difference within the error, the
  thickness is one value, *… nm for any film αc up to …°*, not a range with equal ends.
- **A horizontal cut below the film's αc.** With **Refraction in the film, αc** set above the exit angle of the
  horizontal band, the band is described by its exit angles and its vacuum q_z, and the Methods paragraph says that it
  lies below the critical angle assumed, instead of a q_z range of zero width.
- **Lattice starts from the cut.** When the horizontal cut of a GISAXS frame names hexagonal cylinders or lamellae,
  **Analyze ▸ Lattice** opens on the standing orientation with d₁ from that cut and says so. Labels of close rods on
  the image no longer run into each other, and the labels of close lines on the cuts sit at three heights.
- **Thickness and structure in the export.** `<stem>_analysis.json` of a GISAXS frame holds the numbers of Results
  without a model (`numbers_without_model`: thickness from fringes, in-plane length and structure, Yoneda band), and
  the Methods paragraph says how the thickness and the structure were read.
- **Methods sentences.** An incidence angle estimated from the Yoneda band alone names the material whose critical
  angle it was read at, and a beam centre set for the analysis is compared with that of the instrument geometry in
  plain words. The tooltip of the Fit Peaks position explains the bracket notation, 0.02508(8) = 0.02508 ± 0.00008.
  **Export Curves** is the highlighted button of the Export step.
- **The halves of a GISAXS cut are compared where they are well measured.** Far out, at a few counts per bin, the
  two halves of a symmetric pattern differ by tens of percent from counting noise alone; they are now averaged, with
  the reason saying so, while a shadow or an absorber on either part of the cut still keeps them apart.
- **An open radius says how to settle it.** On the GISAXS result, the row of a radius the cut does not determine ends
  with the next step when no shape was given: choose the particle shape you know under Particle shape (GISAXS) and
  run again.
- **Shape misfits on a calibrant are no point to check.** On a standard's frame whose rings lie on its lines, peaks
  flagged only as shape misfits make the Peaks row read *with a shape misfit, usual on the strong rings of a
  calibrant* instead of a point to check; another flag, or rings off the lines, still asks for a look.
- **A geometry set in Analyze replaces the calibration chosen for the run.** After a run used a calibration chosen with
  Choose calibration…, applying another geometry in Analyze (a calibration, Load .poni…, another profile) withdraws
  the choice; the Results step says so, and the next run uses the geometry of Analyze.
- **Methods Text ▸ Save As… starts in the folder Export Curves writes to**, also before anything was exported, and
  confirms the file saved.
- **The rings of a calibration standard check the geometry.** A powder run of a frame whose file name names a standard
  pairs its fitted rings with the standard's lines; off by more than 0.5 %, the Results step asks for a calibration
  made on this image and gives the offset and the distance the rings ask for, and the results show a *Calibration
  standard* row and mark *Ordered structure* to check: the spacing of a standard measured with another set-up's
  geometry carries that geometry's error.
- **A question the results wait for says why under its field** (the calibration, the energy, αi …), not only in a
  tooltip.
- **A phase indexed with a cell edited from its CIF is a point to check.** *To check* gives the change
  (*a = b = c 6.462 → 6.91 Å (+6.9 %)*) and asks to check the distance and the wavelength first: they move every q the
  same way; the Phases row of the results points there instead of showing a tick. The common scale of d is worded as
  the phase's: *with every one of its d 7.0 % larger*.
- **An αi taken from the frame says so everywhere.** After **Review αi ▸ Use frame αi**, *Review αi* reads *Entered
  αi … · from the frame estimate* and names the angle it replaced; the report's *Decisions*, the Results summary and
  the Methods paragraph give the frame estimate with its ± and the features it rests on, and the nominal angle it
  replaced. Before, the record said the user had kept the nominal angle. When one feature alone suggests another αi,
  the point to check also says what to do when the logbook is not certain either.
- **The Methods paragraph says where αi came from**: measured on the frame (with the specular reflection, the sample
  horizon or the Yoneda band, and its ±), or the nominal angle with the frame's estimate agreeing or differing. The
  crystal-orientation paragraph names the phases for which no candidate met the criteria (orientation not
  determined), and the gap-guard sentence says it covers detector gaps, bad pixels and the mask.
- **A phase on one peak is named.** The **Phases** row of Results reads *… on one peak only* (≈) and the report says
  no second reflection confirms it; the tooltip names Rank Phases and what would decide it.
- **Ring rows.** A ring whose measured χ leaves f open reads *Ring q ≈ …: f between … and … — only … of the χ range
  Hermans f weighs is measured*, and the oriented share of a ring reads *… % of the ring oriented*. The summary labels a
  peak on two reflections of one phase as the peak table does (*002/110*).
- **Discard after Stop brings back the results from before the run** while Analyze's inputs are still theirs.

- **Keep entered αi settles the point at once.** After a run, ticking **Keep entered αi** takes the frame's αi off
  **To check** and off the Results step without running again; **Keep nominal αi** under *Review αi* does the same.
- **The GISAXS solutions table.** The *h* column appears only when a solution has a cylinder height: the horizontal
  cut does not fit heights. When the sampling of the posterior did not converge and the solutions are weighted by BIC,
  the column tooltip and the line under the table say that the weights count a 5 % model error on every point and χ²ᵣ
  does not, so a solution with a higher χ²ᵣ can come first. Sizes read as plain numbers (400 nm, not 4.0e+2), and the
  Model row spells out *(S, with a distance D between neighbours)*.
- **One name for where the geometry came from.** A calibration the search found in the frame's folder reads *Beside
  frame* before and after a run. Details names an instrument profile together with its calibration file, and
  *Calibration candidates* lists the candidates up to the one used, with the number of further ones not needed.
- **Fit details of a GIWAXS peak give units.** Height, area and background are in the intensity unit of I(q), the
  slope per Å⁻¹, and the area carries its error.
- **The sample-roll lines name their method** (*ψ from the horizon*, *ψ from the specular rod*, *ψ from the ring
  symmetry*), and a value within 3σ of 0° reads *Within 3σ of 0°: not applied. Enter ψ to use it.*
- **Reports** say *None* under *Needs attention* when nothing needs an answer, so a reader knows it was looked
  at.
- **"Previous results expired" says what changed, and only when it matters.** The note names the part (the frame, the
  calibration, αi, the cuts, Mask & corrections …). A q box, a χ sector or a region of your own, and a Measure from
  Frame that leaves the αi in use unchanged, no longer expire the automatic results, since the run fits the full
  rings and its own sectors.
- **A calibration beside the frame is named as such.** A `.poni` found in the frame's folder reads "Beside frame ·
  name" instead of an automatic match to check. A size cell showing "—" says in its tooltip that the run sizes only
  the rings it analyses and that Fit Peaks in a Window gives L.
- **Methods text names each region by its χ and q range.** Two regions read as "4 further χ sectors" before (their
  I(χ) curves were counted too); a q box gets its own sentence.
- **An αi the frame cannot resolve; a calibration named in brackets.** When the shadow edge or the specular spot
  gives αi within three of its errors of 0° (at a short distance one pixel spans 0.1° of exit angle), the report and
  the αi question give that value and say it is too coarse, instead of "unresolved". A calibration file named in the
  notes in brackets (*"… (day1_calibration.poni)"*) counts as named, as it does without them.
- **Growth series without a header αi.** A bump of a few per cent on a bright diffuse band was taken as the specular
  spot of a frame, and the frame was asked about an αi it was measured at all along; a candidate spot now has to
  stand six times above the noise beside it as well. The batch summary gives the next step of an open question that
  has no command-line option, for its frames only (the αi one frame measures: *Review αi ▸ Use frame αi* or
  `--incidence-deg` for that frame). The note on files of one frame each says that analysing them one by one gives
  the trend of a series in time and that `--series` takes the series in its final state. User Manual 10.7; Physics
  and Methods 2.3.
- **Upright cylinders in the automatic GISAXS analysis.** With **Particle shape: Upright cylinders** given, the doubt
  that the cylinders may stand for spheres is recorded as settled instead of asked again. The decision **height** says
  that the horizontal cut does not measure the height of upright cylinders and that **Analyze ▸ Send Both Cuts to
  Fitting** does. A 2π/q* peak that the fit describes without interference between the particles and without a
  competing model is named *a maximum of the particles' own form factor, not a spacing*. A second maximum below the
  substrate's Yoneda band is also read as an interference maximum of particles some 15 nm tall or more, in the report
  and in the Cuts step. User Manual 5.3, 5.5; Physics and Methods 6.7, 8.4, 8.5.
- **Run Automatic Analysis runs a SAXS frame as SAXS.** In **SAXS** mode, or when Auto takes a frame for transmission,
  the run asks for no αi. When the mask is empty it traces the beam stop and its holder as **Find beam stop** does and
  masks them (an unmasked stop gives a false rise or peak at the lowest q), then gives R_g, the Porod exponent, the
  characteristic length and the invariant with a report (*SAXS — R_g = …*); the command line does the same
  (`--technique saxs` forces it) and its `summary.md` tabulates these numbers per frame. The Start page's
  nanostructure card links to it with **SAXS…** (User Manual 5.5 and 10.7; *Physics and Methods* 6.12).
- **Powder rings in transmission give a peak table.** A transmission frame with three or more complete rings that are
  narrow for their radius and for the gap to the next (a powder, a calibrant, an ordered mesophase) has its peaks
  fitted on the full-ring I(q): q, d, FWHM, the range of the widths, Scherrer lower bounds, the phases given indexed,
  and the ordered structure the rings fit with its spacing from all orders (*d = … nm from 3 orders at 1:2:3*). No
  R_g or Porod exponent is given for such a frame, and Analyze ▸ Results says that its numbers without a model
  describe particles, not Bragg rings. The rings of a particle form factor are too wide to count. At wide angles
  choose **SAXS**; Auto keeps GIWAXS there (User Manual 5.4, 5.5; *Physics and Methods* 2.4, 6.13).
- **Two Yoneda bands.** When a film on a substrate shows a band at the critical angle of each, the Cuts step names
  both exit angles and moves the horizontal cut to the other band with one click (**Cut at …°**); structures inside a
  film scatter most at the film's band. The automatic report, the numbers without a model (both critical angles and
  electron densities when αi is measured on the frame) and the record name the second band. Thickness fringes and
  detector gaps do not count as a band (User Manual 5.3; *Physics and Methods* 6.7).
- **A calibrant's rings as the instrument's resolution.** **Use as Instrument Resolution** in the results of a powder
  run keeps the widths of its rings until GIMaP closes. Fit Peaks in a Window then fills **Instrument FWHM** from them,
  interpolated at its window, on frames with the same distance, wavelength and pixel size only (on others it says
  which differs), so the Scherrer sizes of a sample are no longer lower bounds; the record and CSV header name the
  calibrant (User Manual 5.4, 5.5; *Physics and Methods* 7.8).
- **A sharp ring is no longer taken for hot pixels.** A peak narrower than three bins and far above the background
  is kept as a peak when it stands out in at least 80 % of the directions measured, in GIWAXS and in transmission;
  the report says how many were kept (*Physics and Methods* 6.13, 7.4).
- **A GISAXS radius that one cut does not determine asks for the particle shape.** When the automatic GISAXS fit gives
  a radius as *not determined* (a large radius at grazing incidence, with the composition chosen by the network), the
  points to check name it with the next step: give the particle shape and run again. The **Particle shape (GISAXS)**
  field appears in Results; on the command line the run exits with code 2 and names `--shape` (User Manual 1.3, 5.5).
- **Run Automatic Analysis gives no f for a ring that is not there.** It applies the test of Results ▸ Orientation
  and Batch Export to each ring it analyses: the q you ask for, where no ring stands above the background, gives rDoC
  and the reason instead of an f (User Manual 5.9; *Physics and Methods* 7.7).
- **Results say what they mean.** The GIWAXS result summary of Run Automatic Analysis says in one sentence
  whether the in-plane and out-of-plane sectors show a preferred orientation: how many peaks are mainly out of plane
  (at least twice the intensity of the other sector), mainly in plane or in both, and a sign, a weak sign or no sign
  of texture from that; it is qualitative, and the orientation factor f of a ring gives the degree (User Manual 5.5). SEM Particle Analysis gives the
  mean radius ± the standard deviation of the particles, which is their spread, and the median (User Manual 9.3).
  Sputter ▸ Analyze shows a value the selected solution lacks as *not determined* in its tile, and a
  value without a range says so in its tooltip (User Manual 8.1). Geometry Calibration gives the 1σ of beam centre
  and distance under the result (User Manual 4.3). Compare's tooltip on the summary defines *x % apart*, and the summary says how much each series
  changed from its start to its end state (User Manual 7, Results; *Physics and Methods* 11.10). Format Converter says whether the written frames hold the source's pixel values unchanged, rounded,
  rescaled, cut or truncated; the report gives this per frame (`values`; User Manual 9.1). A measured orientation
  factor f outside −0.5…1 (net ring intensity near zero) is marked as no orientation (*Physics and Methods* 7.7),
  and the numbers of a pole fit that fails its quality criteria as *Diagnostic only, not a result* (User Manual 1.2).
- **GISAXS results of Run Automatic Analysis say what the cut does not determine: the distance of particles of
  unknown size, and the shape of large upright cylinders.**
  The D of a population whose R is not determined, and a D whose σnn/D is at its upper bound, read *not determined
  (this fit … nm)* with the reason; the model row is marked ! as tentative while a population's size is not
  determined. An upright cylinder with q_z·R above 2, which may stand for spheres of a similar radius, says so on
  its R row, and the model row is tentative. On the public GALAXI frame, repeated over α_i 0.455–0.471°, two q ranges, rebinning and four network
  seeds, the length scale 2π/q* is the same in every run; the dominant population's R and D are not determined
  (User Manual 5.5; *Physics and Methods* 8.5).
- **Run Automatic Analysis fits a GISAXS cut with the surface reflection of spheres when both angles are known.**
  With the substrate unknown, the fit adds the path that spheres scatter into after reflection at the surface, with
  a free reflection coefficient (level 3). On 200 cuts simulated with the four-term DWBA on Si, the particle shapes
  were right for 84 and every R within 15 % of the truth for 139, against 66 and 118 with the Born term alone; the fit
  takes about twice as long (a median of 69 s per cut on one core). While it runs, the progress line says what the
  fit is doing — the composition or solution under way — and shows the leading model so far; the command line
  prints a line as each stage begins (User Manual 5.5; *Physics and Methods* 8.5).
- **GIWAXS: each ring's orientation factor as a range when the measured χ range leaves it open.** When the systematic
  range of a ring's Hermans f is wider than 0.05, Results and the report give f as that range to two decimals
  (*f between 0.07 and 0.16*, marked ≈) and say when it includes 0. A pole fit that is not determined leaves f as
  measured and reads *width not determined*; both are recorded under *Decisions* with where to fit the width. A
  crystal orientation that is not determined is a check of the results with a next step for its reason. On the
  public P08 frame with two phases, 8 points to check become 2 (refraction, crystal orientation). User Manual 1.2,
  5.5, 5.9; Physics and Methods 7.7, 7.11.
- **GISAXS: give the particle shape, and the automatic analysis settles what one cut leaves open.** When the model
  or the values of a GISAXS fit are open, the Results step offers **Particle shape** (*Spheres*, *Upright
  cylinders*; `--shape` on the command line). With a shape given, the cut is fitted with one population of that shape,
  with or without a paracrystal, and *Decisions* record it. A sphere radius whose 68 % interval is too narrow at its
  q_z·R is then given to two digits *within about 23 %*, the error of such radii on simulated cuts fitted with the
  right composition, or with its own 68 % interval when that is wider. On the public GALAXI frame the dominant
  radius ranges from 5 to 52 nm over runs with αi or the cut changed slightly and the network's choice of
  composition; given *Spheres*, a run gives 5.0 nm within about 23 % (BornAgain's model: 5.75 nm). Values of the background, beam tail, resolution and diffuse term at a bound are
  listed under *Decisions*, not among the points to check, and a size spread σR/R at its upper bound points
  to the log-normal size distribution in Fitting. Each point to check says what to do next on the line under it
  (User Manual 1.2, 1.3, 5.5; *Physics and Methods* 8.5).
- **A GISAXS population with less than 1 % of the intensity is shown as negligible, without R or D.** Two solutions
  that differ only in the values of such a population (in both) are not listed under *Needs attention*; the tooltip
  of a tentative Model row says that another run may put another solution first.
- **Stop** of Run Automatic Analysis ends the geometry fit and the model fit of a GISAXS cut at their next round,
  within seconds (User Manual 5.5).
- Fitting says which radius to report: R of the table with its interval (the mean by number, or the median of a
  log-normal), beside the means by number and by intensity; after Predict parameters the column tooltips say to
  report the least-squares value with its interval (User Manual 6.2).
- A frame written by **Format Converter** (TIFF, CBF, EDF or HDF5) opens in GIMaP with the detector name, pixel
  size, energy, distance and exposure time of its source where its own header gives none (User Manual 9.1).
- **Run Automatic Analysis (GIWAXS): defaults that can make a number wrong become points to check** (User Manual
  5.5; *Physics and Methods* 5.4, 7.9). **Refraction**: without a critical angle at αi below twice the largest
  critical angle common at the wavelength (0.25° per Å), the run gives how much too large q_z can be at the lowest
  peak and asks for the film's critical angle (field in the Results tab, `--critical-angle-deg`); the results stand
  without it. **Film absorption**: without the film's absorption, f is also computed in the thick-film limit over the
  same |χ| bins; when the two limits differ by more than 2σ_f and 0.05, both are given. **Saturation**: saturated
  pixels in a peak make its height and area too small and its orientation look more isotropic; a frame without a
  known full-scale value is recorded as not checked. **Peak edge**: a detector gap, the beamstop or a mask edge across
  a peak. **Checks** and the peak table note a peak on less than 25 % of its ring. These points end the run with
  exit code 2 and the status *completed with checks*. So do the GISAXS points on the fit (a poor fit, a value at a
  bound), unless one asks for the particle shape. For a poor or unconverged fit, the R and D rows of the card begin
  with *not determined (this fit … nm)*.
- **The in-plane length of a resolved peak has its ±.** The GISAXS card, report and decisions give 2π/q* of a
  resolved side maximum with the standard error of its position, as Analyze's Results do.
- **Results say what is done and what to check.** After a complete run that asks for a check, the
  Results step reads *Done · Review αi* or *Done · Several models fit · Compare solutions*. The GIWAXS summary gives
  the orientation of the analysed rings that no phase explains (*Rings without a phase*, with the reason when it is
  not determined) and why the αi used was kept or replaced. Without αi, the horizontal GISAXS cut names the Yoneda
  band without an exit angle. The saved GISAXS report marks a value that other fits of the same model place
  elsewhere (*R (2) not determined: other fits of this model give …*). Importing a `q I sigma` file confirms the
  columns instead of warning, and a chosen export folder is shown by its last two names. The Mask step names a mask
  file in the frame's folder that is not loaded, with a **Load** link; while no user mask is loaded, the
  step list marks the Mask step with **!** and the file's name. The Analyze step panel is wide enough for every
  step's text at its narrowest, also in the Cuts step of a GISAXS frame with your own bands.
- **The GISAXS outcome line names each population.** The line of the Results step gives every radius of the reported
  solution with its population and its weight (its share of the scattered intensity), in the order of the radii; a
  population with less than 1 % of the intensity, or one the solution does not use, is left out of the line. A radius
  the curve does not determine begins with *not determined*, the value of the fit after it, and other marks say what
  limits a radius: *other fits of this model give … nm* (other solutions of the same model put the radius elsewhere)
  or *may be biased at q_z = 0*. When another model fits comparably well, it adds *Two models fit comparably well:
  treat R as tentative*. In the Results card the D of a population whose R is not determined gives no number (the
  fitted one is in the tooltip) and points to the length scale 2π/q\*, which is not necessarily the spacing; *(S)*
  after a shape (a fitted spacing D) is explained on the model row, and Fit details names the shapes as the card does
  (User Manual 5.5).
- **Export Curves can include the automatic analysis report.** After Run Automatic Analysis, the Export step offers
  **Include the automatic analysis report** (on by default): the report is written as a web page
  (`<stem>_report.html`, as **Save Report…** writes it) into the curves' folder, and the completion message names it.
  For results of another frame the box is off and says why (User Manual 5.8).
- Automatic analysis applies all three detector rotations of a GIMaP calibration JSON. Analyses with a tilted
  calibration JSON used zero tilt before: repeat them and their fits (*Physics and Methods* 3.7).
- Changing the acquisition energy keeps the calibration's precision, its tilt and the separate horizontal and vertical
  pixel sizes; results of rectangular-pixel detectors analysed at another energy before can differ (*Physics and
  Methods* 3.6). When the notes give conflicting energies and neither the header nor an answer of yours gives the
  acquisition energy, the analysis asks; editing notes that mention an energy clears the earlier answer.
- The analysis says when the reference angle may be replaced by the angle measured from the frame, and where to keep
  the entered angle. Before analysis, the Results tab shows how to obtain peaks or particle sizes and starts the same
  analysis as the command bar.
- GIWAXS results tell too few usable points and a failed search apart from a completed search with no peaks, count the
  peaks that need review and mark them beside q in the peak table; the summary lists the q positions of poor fits.
  Repeating an analysis clears the previous peak measurements, and peak-series hints list only the ratios the
  reported peaks match (*Physics and Methods* 7.3).
- **Peak tables.** A GIWAXS peak CSV opens on its own to review the full list and its geometry warnings. Fitting,
  Compare and 1D Predict refuse peak tables as intensity curves: a 1D Predict batch that included a peak table read
  peak-position uncertainties as intensities and should be run again. Both peak CSVs flag wavelength and distance
  conflicts. **Preview peak CSV without paths…** saves a copy for sharing without paths, file names, notes, phase
  names or geometry values; it flags an angle discrepancy without showing the angles. The regular peak table keeps
  its input paths, also when renamed.
- Automatic GISAXS shows how many points contributed to χ²ᵣ, and candidate tables keep the precision of the recorded
  χ²ᵣ. In the fitted-curve CSV, `used_in_fit` marks each point and `I_fit` is evaluated on the actual fit grid, with
  excluded rows as NaN (*Physics and Methods* 8.5). A warning beside the radius points out where the model or its
  interval breaks down. Results and reports name a reused instrument profile.
- **AI reports** name the frame and sum they describe. After the frame, sum or geometry changes, the old tables are
  marked out of date and the report offers a new run on the current selection. Requested calculations that are missing
  are flagged; a paragraph that cannot be matched to this run's computed results is shown in grey and marked as not
  checked against them, and when nothing was computed the AI text is not shown. Check values of reports made before
  against the computed tables before quoting them.
- The AI assistant explains which notes, full paths and results it shares. Connection checks, analysis and analysis
  with image previews are approved separately for each configured destination, and Settings can clear the saved
  approvals. After the update GIMaP asks once more for each service. If settings cannot be saved, a new approval
  applies to one request.
- **Series hints from low q only.** The lamellar and hexagonal hints of the automatic analysis start from a peak below
  0.5 Å⁻¹ (d above 12.6 Å); the orders of an atomic lattice, such as 002, 004 and 006 of a perovskite, no longer read
  as a lamellar stack.
- **Peak table: the area has its error.** The peak CSV of the automatic analysis has a `sigma_area` column, from the
  fit's covariance of height and width; tables saved earlier are still read.
- **rDoC of a ring without a ring.** A relative crystallinity below zero or within three errors (no ring above the
  background, or a background set too high) is reported as not determined, with the value and the reason, instead of
  as a lower bound.
- **GIWAXS result summary: one orientation answer per phase.** When pole figures were measured, the sentence counting
  peaks by sector no longer calls stronger out-of-plane peaks texture on its own: it points to the phases' lines. A
  phase with a determined crystal orientation gives its planes parallel to the substrate and its oriented and random
  parts in percent; one not determined says why, then gives its rings' orientation factors.
- **Rings the out-of-plane sector does not reach.** The GIWAXS result summary names the rings seen only in the
  in-plane sector because the out-of-plane sector does not reach their q on the detector: their orientation and their
  size along the surface normal (a platelet's thickness) are not in that frame, and their size is not a thickness.
- **A size of — says why.** When only some peaks of the report's peak table have a size, a note under the table says
  that the size is computed for the rings analysed and that **Fit Peaks in a Window** gives L for any peak.
- **αi below the film's critical angle.** When the αi in use lies below the αc given, *To check* lists *Incidence
  below αc*: the beam enters the film only as an evanescent wave, whose 1/e depth the item gives, so the pattern
  shows the top of the film. When the frame's own estimate lies above αc, the item says so. *Physics and Methods* 2.6.
- **Refraction with an αi kept against the frame.** When the αi kept as entered disagrees with the frame's estimate,
  the *Refraction* point says that its shift rests on the kept αi and gives the shift at the frame's αi.
- **Source of αi.** After **Use frame αi** the αi line reads *Frame estimate, entered*. Ticking **Keep entered αi**
  after a run says that the point to check on the frame's αi is answered and that the next run records it.
- **Crystal orientation in the report and the summary.** A crystal f is given only when the orientation is
  determined; a fraction on its bound reads 0 or 100 % (at its bound) and how far 1σ reaches from it, not ± across the bound; a runner-up on the same axis
  with one mosaic width says so; a ring whose hkl is ambiguous within one phase shows its orientation and that
  several reflections of this phase lie at this q, rather than an uncertain phase assignment.
- **Words.** The note on a background that changes around the ring is in the program's language; messages name the
  button **Run Automatic Analysis** as it reads; the tooltip of a Scherrer size says why it is a lower bound.

### Analyze: series

- **A ring that grows under a fading halo is one stage.** A boundary is also left out where the absolute intensities
  keep one course while the frames' overall level changes, as when a ring grows at a steady rate while a broad halo
  fades: relative to that level the ring's intensity bends, in absolute intensity it does not.
- **Stages that change with a new map are said.** When a new map of the same frames gives other stages (a Batch
  Export builds the map again with the cut it followed), a message names the stages before and now.
- **Frames that slipped together.** Three or more frames in a row whose αi, measured in each frame, lies on the same
  side of the angle entered are named together when their mean differs, with that mean and its error (*Frames 9–12
  give αi = 0.3795 ± 0.0031° together …*), also when each frame alone differs by less than 0.03°.
  The README of a Batch Export with its live map names these frames too.
- **A frame of another intensity is an odd frame.** A frame whose intensity departs from the mean of the frames
  beside it by more than a factor of 1.5 while those two agree, with the same shape (a shorter or longer exposure, an
  attenuator put in or taken out, a drop of the beam), is listed as an odd frame with its share of their intensity and
  the causes that fit a dimmer or a brighter frame, and no longer starts a stage
  (Physics and Methods 11.5, equation 11.39b). Compare uses the same test.
- **The default trace window of a GISAXS horizontal cut stays on one side of qy = 0.** Peak spacing d and the early
  peak window start where the side structure rises, past the specular rod and the beam tail, instead of spanning
  both halves of the cut.
- **The Yoneda band's move says which way and why.** The notice says whether the band moved down the detector
  (towards the horizon) or up, and names three causes: a change of the film's critical angle, of the size of the
  particles (their form factor pulls the band's brightest row below αc as they grow) or of αi. Measure from frame on
  a first and a late frame tells a change of αi apart by the reflected beam or the shadow edge, not by the band
  (Physics and Methods 11.17).
- **A constant time step is named as such.** The Frame axis items it gives read *time (min) · Δt = 150 s*, apart
  from the frames' own **Time (s)**.
- **αi measured in each frame of a series.** When αi was entered or comes from the profile, Build Map and the live map
  of a Batch Export measure αi in every grazing-incidence frame from its specular spot and shadow edge, never applying
  it, and name a frame taken at another angle with what to do (leave it out of the map and analyse it on its own), or
  say the median once when the whole series was taken at another angle. Differences below 0.03° or five errors are not
  said; the exports record each frame's estimate. A single frame whose Yoneda band lies far from the held horizontal
  cut is named too, also in a series of three to five frames. A diffuse band brightest at qy = 0 that crosses the
  specular axis is no longer taken for the specular spot (also in **Measure from frame** and the automatic analysis).
  User Manual 5.6; Physics and Methods 2.3, 11.17.
- **d and Δd/d₀ along a series, with their errors.** The Series traces **Peak spacing d (Å)** and **Spacing change
  Δd/d₀ (%)** follow the peak in the window on a map along q. The Parameter trend of a batch peak fit draws 1σ error
  bars and offers each peak's Δd/d₀ against the first fitted frame, with the errors of both; the peak table has
  `d err`, and the trend's table writes d₀ and its frame. For frames at grazing incidence a line says how far a change
  of the sample's height can move every peak, up to |Δz| / (L tan αi) for 10 µm at the frames' αi and distance, and that
  In-situ corrections (reference peak) removes it (User Manual 5.6; *Physics and Methods* 11.20).
- **Which peak lies nearer the surface.** For frames at three or more incidence angles, Series offers αi and the
  penetration depth Λ (from the film's CIF, δ and β, or αc) on the frame axis, and the trace **Ratio of two peak
  areas (A / B)** with errors from the noise of each frame. A sentence says whether A / B falls or rises with depth
  beyond its errors; the trace table gives αi, Λ, both areas, the ratio and their errors (User Manual 5.6; Physics
  and Methods 11.16).
- **A frame without beam is an odd frame.** A frame, or a run of frames, below 5 % of the series' median intensity
  and five times darker than the frames on either side — a closed shutter, a lost beam — is marked odd in Series
  and In-situ series whatever its shape (in Compare, when its shape differs too), and left out of stages and end
  states; its reason gives its share of the median. Series compares frames of different exposure times per second (User Manual 7.1; *Physics and Methods*
  11.5).
- **A beamline scan file can be the log of a run.** **Log File…** in the Series options also reads a DESY `.fio`
  file or a SPEC file (choosing the scan in a list), with its clock column, its point numbers, or — when it has as many
  points as there are frames — the order of its points; counters such as the ion chambers and the ring current are
  offered like any logged quantity (User Manual 5.6; *Physics and Methods* 11.15).
- **Every frame can be divided by a monitor of the run's log.** **Divide frames by** under the logged quantity of
  Series divides each frame by an ion chamber or the ring current of the log over its median, so that a beam that
  decays or is topped up no longer shows in the map; the frame shown and Batch Export are divided alike. Columns that
  are negative, zero at most frames or match fewer than half of the frames are refused with the reason, frames without
  beam are left out, and a monitor that already counts over the exposure is pointed out (User Manual 5.6; *Physics and Methods*
  4.12, 11.15).
- **A scan file is the run's log, not a frame.** A `.fio` or SPEC file opened or dropped with the frames becomes the
  log of the Series tab; without a log, the one beside the frames is offered there. **Normalisation ▸ Monitor M** ends
  with *From the run's log (Series)…*, which leads to **Divide frames by** (User Manual 5.2, 5.6).
- **A peak window that misses the peak in part of the run says so.** The line above the trace names the frames whose
  window holds no peak while others' does, and a window you chose is kept when the map is built again; the quantities
  of the file names are offered under **Frame axis** before the map is built (User Manual 5.6; *Physics and Methods*
  11.2).
- **A long run is previewed first.** Build Map on more than 300 rows (with Keep all) first builds about 200 of them,
  evenly spread, in seconds instead of minutes; the line above the map says so and offers **Build with every
  frame**. Stages found on a preview, the exports and a monitor of the log say that it is a preview
  (User Manual 5.6).
- **A part of the run from the Series map.** Zoomed in on some rows, the line above the map offers to build them
  with every frame or to Batch Export them; Batch Export… of the Series tab takes the frames of its Options ▸ Frames,
  and a map of a part of the list offers All frames (User Manual 5.6).
- **Quantities of the file names as the frame axis.** A Series map whose files are named by their condition
  (`film_T120C_0003.tif`, `anneal_t30min`, `cell_-0.2V`) offers that quantity under **Frame axis** without a log:
  temperature, time, potential, pressure, position, thickness, humidity or energy, written with its unit. The note
  under the axis shows one name with its value; the exports record it (User Manual 5.6; *Physics and Methods* 11.18).
- **αi from the file names.** Frames without a header angle whose names carry it (`film_ai0.12_00031.tif`) take it
  with one click on the note beside the αi field while the frame on screen is a 0° preview; every frame takes the
  angle of its own name, so runs at several angles need no typing, and the records name the source. Only tagged
  numbers between 0 and 5° count (User Manual 4.1; *Physics and Methods* 4.1).
- **A GISAXS map says when the Yoneda band moved during the run.** After Build Map the status line names the frames
  whose Yoneda band lies outside the horizontal cut held for the series, with the choice to find the cut again in
  every frame or to keep one exit angle, and tells when the band moved two detector rows and 0.01° or more, which
  means that the film's critical angle or αi changed; the exports record the move (User Manual 5.6; *Physics and
  Methods* 11.17).
- **Pin frames to compare their curves.** On the Series tab, **Pin** keeps a frame's curve on the plot beside the
  frame picked (up to 8), named by its value on the frame axis; **Offset Curves** stacks them, and Export ▾ ▸ **Shown
  Curves as Figure… / as Table…** writes them as one figure or one table (User Manual 5.6). A frame of the map is
  picked by its number too: the number after **Map frame** is a box to type in or step through.
- **q maps of several frames side by side.** Series ▸ Export ▾ ▸ **Shown Frames as q Maps…** draws the q maps of the
  frames pinned and picked in one figure, on the same q limits and one colour scale, with a record of the frames,
  the scale and the settings (User Manual 5.6).
- **Orientation from the Series tab.** On an I(q) or I(χ) map of GIWAXS frames, **Orientation…** next to **Batch
  Export…** opens it with the orientation of the I(χ) ring chosen: f and rDoC in every frame (User Manual 5.6).
- **A peak followed in a series says how to follow it.** While a peak trace uses the default window (where the last
  frames change most), a line under the plot says how to set a window over a peak that moves (User Manual 5.6).
- **A logged temperature, potential or humidity can be the frame axis of a series.** In the Series options,
  **Log File…** reads a CSV log of the run (ISO times, seconds or frame numbers, and columns of numbers) and offers
  its quantities under **Frame axis**. Each frame takes the value interpolated at its time, never extrapolated nor
  bridged over a pause of the logger; the line beside the button says how many frames got a value, and a clock offset
  corrects a log written by another computer. A ramp becomes the axis of the map and of the trace; a heating and
  cooling cycle keeps the map in time order and draws the trace against the temperature with arrows in the direction
  of the run. The trace and peak tables add the value as a column. **Export ▸ Map and Trace as Figure…** writes one
  figure with the run along x, the map above and the trace below on the same x, events as dashed lines and pauses
  left blank (User Manual 5.6, 12; *Physics and Methods* 11.15).
- **Analyze ▸ Series: the peak window** (User Manual 5.6). The first 11-point window is centred on the strongest q
  of the last frames near the q that changes most, with background on both sides; while it is shown, a peak trace's
  title says so, and the status line says to set a window over the whole path of a peak that moves. A window you
  chose is kept when the map is built again, as after Batch Export. The trace's tooltip says that these values carry no uncertainty and points to Batch
  Export ▸ Fit ▸ Peaks for fitted positions with errors. The cut line names where its rows came from: the Yoneda band
  of the frame, or just above the sample horizon when no band was found.
- **Folder watches keep up with long runs.** Analyze's folder watch measures the frames already in its folder from
  one listing of the folder (with their 7.3.3 side files) instead of asking the file system three times for each
  frame, and names them in the folder resolved once: on a test computer a look at a folder of 20 000 EDF frames went
  from 23 s to under 1 s, and starting the watch from 51 s to about 3 s. A growing Series map of more than 1 000 rows is put together in the background and then shown (at most once
  a second, as before, and less often the longer putting it together takes): with 20 000 rows the window is busy for
  about 0.15 s per redraw instead of 2.7 s. The frame axis ticks the rows in view: a tick for every one of 20 000 rows
  cost 0.6 s at every redraw, zoom and pan. Rows reduced alike now hold their x once: a map of 50 000 rows of
  1 000 points takes about 1.3 GB instead of 1.8 GB. What is found, read and drawn is unchanged.
- **A watch keeps up with ten frames a second for a whole run.** Tested with Analyze's watch and its live Series map
  on synthetic ALS 7.3.3 frames (Pilatus 2M, EDF) written at 10 Hz for 30 minutes:
  - A watch reduces a few new frames at a time (2 to 4 by the processor cores, fewer when free memory is short); the
    others wait in line, in order. Starting every frame at once used all the memory left within half a minute (frames
    failed: "Unable to allocate …"), after which the map stopped growing until the detector paused, and the window
    stopped answering for seconds.
  - Frames of a million pixels and more are reduced in worker processes at below-normal priority, as Batch Export's
    are. Reduced in GIMaP's own threads, they took turns at the interpreter with the window, the looks at the folder
    and the map, and a run slowed down as these grew: from about 5 frames a second at the start to under 2 after
    15 minutes on a busy computer.
  - Hot and dead pixels of a sparse counting frame (a short exposure) are searched from its bright pixels: a 0.1 s
    Pilatus 2M frame in about 30 ms instead of 230 ms, the same pixels found. A frame now takes about 0.13 s instead
    of 0.42 s.
  - With thousands of frames listed, the .poni beside a frame is no longer looked for by listing the whole folder for
    every frame (0.22 s of each frame at 18 000 frames), and what a look at the folder works out is kept, or worked
    out for the new frames alone: a look at 18 000 frames takes the window about 0.3 s instead of several seconds.
    A folder that keeps changing is looked at again only after as long as the look before took.
  - While a watch is on, the frame on screen is analysed one at a time: a new analysis waits for the one under way,
    and the newest frame that arrived meanwhile is analysed next. Each look that found new frames had started an
    analysis of the newest (1.5–3 s for a 2-megapixel frame on a busy computer) while the ones before went on unseen;
    with a look every second, several ran at once and the frame shown was put off again and again.
  - A live Series map grows from the map drawn before: only the rows that arrived are stacked and made into the
    picture, the same map value for value as one stacked whole. A redraw at 20 000 rows takes about 0.1 s instead of
    1 s. The mean of the halves of a cut is worked out about 14 times faster for rows of one geometry (0.08 ms
    instead of 1.1 ms a row), the same values. The time stamps of a row are read once, when it arrives: they had
    been read again for all the rows at every redraw, and past about 60 000 frames with a file time each (1.7 hours
    at 10 frames a second) no longer fitted in the cache of the stamps read before, so that a redraw spent
    0.25 s at 100 000 rows on the times alone, and longer with every row more; now 3 ms. The times are the same.
  - Before every redraw the window also put the rows in the order of the frame list, split them by incidence
    angle, copied the frame numbers and picked the ticks of the frame axis, each from all the rows: about 0.8 s of
    the window at 50 000 rows. It now adds the rows that arrived to the order and the split made before (while they
    are new frames numbered after the others), and the ticks are picked from all the rows at once and named only
    where they are drawn (with all 50 000 rows in view, 0.6 ms instead of 56 ms, at every zoom and pan too): the
    window's own work came to about 0.15 s, most of it drawing. The rows, their order, angle and ticks are the
    same.
  - A picture of more than 4 million cells (a long Series map; a detector frame of more than 4 megapixels) is given
    to the image a part at a time: the part in view and as much again around it. pyqtgraph coloured the whole
    picture at every new picture and every zoom step, however little was in view: zoomed in on 1 000 rows of a map
    of 50 000 rows of 1 000 points, 0.45 s each time (a live map: every redraw), now about 15 ms. What is drawn is
    the same, pixel for pixel; the limits, the colour bar's histogram and Fit view still take the whole picture.
  - A look of Analyze's folder watch adds to what it made before instead of making it again for every frame listed:
    the Data rows of the new sources are added (not every row listed again), the frame numbers of a list that grew
    at its end are those before and the new ones, the frames listed are counted for the new sources alone, and the
    rows of the listed sources are kept. With 50 000 frames in the folder a look took the window about 1.2 s, now
    about 0.02 s (`tools/benchmarks/live_scale.py`); the rows, numbers and frames found are the same. Starting the watch on such a folder took 4.5 s, now 2.9 s, and its first look no longer groups every
    listed frame to find an unfinished sum when there is no Sum (3.2 s → 0.25 s). The Data list counts its rows in
    Qt: the list lays out all its rows whenever rows are added and asks for the row count twice per row, which
    from Python took 49 ms at 50 000 rows at every look (now about 2 ms; what a row shows, and that no row can be
    edited, are as before). The look itself, on the watch's own thread, marks the files not as they were reported;
    the window passes by the others (one loop over all of them: 18 ms at 50 000 files, 0.23 s at 500 000; now
    under 0.1 ms), and finds, reports and remembers what looking at each one gives (also for looks applied out of
    order or begun before another was applied).
  - A `.poni` put beside the frames is used from the next frame read. The `.poni` files of a folder were listed
    again only when the folder's modification time changed, which Windows does not always do at once when a file
    is added (in a test, half the time): a `.poni` dropped into a quiet folder could go unseen. A folder of few
    entries is now listed at every frame (well under a millisecond), one of thousands at most every ten times its
    listing took.
  - The stages of a growing map are looked for one map at a time; the map shown when a search ends is searched next.
    Every redraw had started one more search (10–30 s for a few thousand frames on a busy computer): while a watch
    caught up after the detector stopped, a dozen ran at once, the window waited for them, and the memory grew by
    gigabytes.
- **Watching a folder reacts at once.** The folder is looked at as soon as the system reports a change (and still
  every 2 s), and an EDF frame as long as its header announces, with its side file, is read at the first look
  instead of after two looks of the same size.
- **Time of fast frames, and events of the run.** The `Date` of an EDF header is read as the frame's time stamp. For
  frames faster than its whole seconds, the Series map takes the files' modification times when they agree with the
  stamps. **Events File…** in the Series options marks spray pulses or other events from a CSV log on the map, also
  while the log grows; the exports list them. *Physics and Methods* 11.1.
- **Series map of a run at several incidence angles.** A map holds one αi, by default that of most frames; the
  **αi** list shows another angle's map or all frames, and the exports say which angle the map holds. A map whose
  frames have different exposure times without the exposure in the normalisation says so and offers to divide by
  the exposure time of the file header. *Physics and Methods* 11.1.
- A frame bar (“Frame [4] of 12”) above the steps for a source of several frames.
- **One cut for the whole series.** While the cut is automatic, every frame of a Series map, a Batch Export, a
  Send Series to Fitting and a watched folder's export is cut where the frame on screen is (GISAXS: the Yoneda
  rows and the beam-centre column; GIWAXS: the ring of I(χ)). *Find the cut again in every frame* (Series ▸
  Options, and the Batch Export dialog) turns this off. The sum that Run Automatic Analysis sets is no longer used
  for series work.
- **Series map**: drawn at the true x, without bridging gaps (the exports keep the measured x); the frame axis
  counts real frame numbers from 1 (the frame in its file for one multi-frame file) or time (time stamps, or
  frame × exposure); a frame range under *Options*; for the GISAXS horizontal cut a choice of halves (± / + / − /
  |x| / mean); a title that says the curve, the frames and the cut; **Wide**. Exports are named
  `<series>_<curve>[_<halves>]_…` with a JSON record of the settings; the frame picked is saved under the name
  Batch Export gives that frame.
- **Watch** follows a source that grows: a file or a set of module files written frame by frame is listed at
  once, and each look (every 2 s) takes the frames it already held at the look before. A set of module files is
  exported once it is whole: at once when it has as many module files as another set of the folder, otherwise
  after about 10 s unchanged; a set with fewer module files is exported as it is after about 30 s. F5 and the
  watch read a frame again when its files changed; a master and its data files are one row; a source taken off
  the list comes back when it grows.
- Series puts summing and sampling together and shows how many groups sampling keeps. Removing a source clears a
  summed map, so it cannot be exported with outdated groups, and CSV headers tell rows from exposures, the sampling step and
  the background frame subtracted, or that none was (*Physics and Methods* 11.1).
- When identical header time stamps leave the time scale unknown, the map uses the frame order and says so beside the
  frame axis (*Physics and Methods* 11.1).
- Click a row of the map to see its curve; dragging the vertical band still changes the q window. The selected row and
  the detector frame displayed are named together above the map; you can show that frame directly, see when a trace
  uses a fixed window, and return to the selected single frame after Batch Export.
- Double-click to replace a peak window edge, and see how many frames have a value and why a window is empty. Peak
  tables and traces record the usable point counts and the background calculation; the compact trace menu also
  offers export.
- **Batch-fit trends name their peak.** The **Parameter trend** of a window fit names each peak by its fitted centre
  (*peak 2 (q ≈ 1.000 Å⁻¹) area*) and gives the area's unit. The **Peak area** trace of the Series map and its CSV say
  that a window's area is smaller than a fitted one: the window cuts the tails (about 80 % of a Gaussian's area for a
  window twice its FWHM wide, 97 % for three times).

### Batch Export and Send Series to Fitting

- **Every table of all frames says where it came from.** The `<batch>_<curve>_frames` tables and the fit tables
  carry the GIMaP version and the batch record's name, the calibration and other files besides the frames with their
  SHA-256, the first frame's geometry, mask and intensity lines, and the quantities in which frames differ.
- **The folder chosen in Export is where Batch Export and Send Series to Fitting start**, instead of `gimap_analysis/`
  beside the data.
- **README names the calibration file and the Yoneda band's move.** Its geometry line names the `.poni` the first
  frame used; with **Numbers without a model** it says whether the Yoneda band moved along the frames by more than 3
  times its error, from which exit angle to which.
- **The geometry lines of the Batch dialog are grey when there is nothing to check.** *Geometry from … beside them*
  and *as the frame on screen* are shown muted; a folder whose frames may find no geometry stays with the warnings.
- **Long y labels of the trend figures wrap** onto two lines instead of being cut off at a short panel's ends.
- **A trial window fit of a late frame follows the batch's peak.** **Try on This Frame** with **Peaks in a window**
  starts a frame that a batch of the same window fitted from the values the batch started it with, so it gives the
  batch's answer instead of locking onto another peak near the window's own values; for other frames it says that it
  started from the window's own values.
- **Model fits are counted at their real length.** With **Particle model of the horizontal cut**, the estimate before
  the start counts about 3 min per frame when the network chooses the composition and about 1 min for one model, or
  what the last fit of that model took in a batch of this session, and says which. While a frame is fitted, the panel
  reads *Fitting frame 2 of 3: … (1:05) …* instead of *Writing …*.
- **The README says which settings differ between frames.** When the sample roll, αi, beam centre, distance or
  wavelength is not the same in every frame, the Methods heading says so and a *Not the same in every frame* line
  lists the values with the frames they belong to; the batch record adds `frame_geometry`.
- **A trend of a few frames names them.** With at most 12 frames on the frame axis, the trend plot writes each
  frame's name under its tick.
- **One geometry, named once.** The Settings line names the calibration file an instrument profile was read from
  (*profile “…” · from lab_geometry.poni*), and the README points to per-frame `_analysis.json` files only when they
  were written.
- **The particle model of a batch is the model of Fitting, and poor fits are said.** Each frame's horizontal cut is
  fitted with its own αi, wavelength and exit angle, as Send to Fitting gives them, so a batch gives the same sizes as
  Fitting for the same cut. Frames whose fit is poor, a systematic misfit or not converged are counted at the end of
  the batch, in `README.txt` and in the table; the trend plot draws them as hollow points and gives R, D and h their
  68 % intervals as bars (User Manual 5.7; *Physics and Methods* 8.5).
- **Batch Export gives the orientation of a ring in every GIWAXS frame.** **Orientation of the I(χ) ring** fits the
  ring of the I(χ) window in every frame with the model of the Pole Figure: the measured Hermans f with its error and
  systematic range, f_iso, rDoC and the pole model, against frame or against the logged quantity of the Series map. A
  frame whose ring does not stand above its background keeps rDoC near 0 and gives no f, and the table says when
  rDoC cannot be compared between frames of other exposure or αi (User Manual 5.7; *Physics and Methods* 11.19).
- **A batch fit follows the frame axis of the Series map.** While **Frame axis** shows a temperature in the file
  names, a logged quantity or the time, the table of a batch fit has it as a column and its plot is drawn against
  it; the **Parameter trend** of *Results: batch fitting* saves as a figure or a table (User Manual 5.6, 5.7).
- **Batch Export waits for αi.** While the GISAXS or GIWAXS frame on screen is a 0° preview, Batch Export and Send
  Series to Fitting say that αi is missing and put the cursor in the αi field; the dialog opens once the angle is
  entered. `README.txt` of a batch gives the geometry of the first frame with αi and where it came from, and the
  end of a batch says how many of the files in `curves/` are the frames' settings records (User Manual 5.7).
- File names keep the 0-based frame index (`_frame0003`); headers, labels and titles say the frame from 1
  (“frame 4 of 12”). A set of module files is named by its scan, without `_m01`. Every curve file says in `#`
  lines which frame, which sum and which files it comes from.
- The dialog checks the folder before anything is reduced, names the cut every frame gets (and waits while the
  frame on screen is read again without the automatic analysis' sum), and asks before it writes over an earlier
  export of the same data: **Replace**, **Keep Both in a New Subfolder** or **Cancel**. Enter answers Replace
  only when this export writes again every kind of file Replace would remove; otherwise Keep Both, and the
  question names what Replace would remove.
- GISAXS: **Halves of the cut** — the mean of both halves, the q > 0 half or the q < 0 half — for the model fit;
  the curve for Fitting still holds both halves and names the choice. The model table has the columns `halves`
  and `points`; a frame without counts or without points on the chosen half is listed with its reason, and a
  batch whose model fits failed no longer ends as a success.
- **Send Series to Fitting** writes into a folder of its own, `<name>_fitting/`, beside any Batch Export of the
  same data.
- Tables of all frames: frames whose points differ only slightly are matched row by row; grids that really
  differ are interpolated, never across a gap. `<name>_batch.json` lists every file written, the cut of every
  frame and every failed frame with its reason.
- **Several folders.** Batch Export keeps the incidence angles of different folders apart: an αi entered by hand is
  offered for each folder to check, each folder uses its own local calibration, and the completion panel shows the
  settings applied; sums stop at folder boundaries. When a folder holds several different PONI files, Batch Export
  asks which one to use; copies of one calibration count as one. Multi-folder batches made
  before could mix sums, copy an angle from another experiment, or use a PONI chosen by file name for a single frame:
  check them against the measurement log and export them again (*Physics and Methods* 1.4, 4.3, 14.2).
- Identically named frames from different folders stay apart: only the names that clash get the shortest part of
  their folder path that tells them apart (else a number), and `source_suffixes` in the batch record lists them. A failed summary stops the automatic handoff to Fitting.
- Batch Export can save detector pictures and converted frames before calibration, lists the data types written for
  converted frames, and offers the fixed colour limits of the selected images; with fixed limits the batch record
  counts, for each detector picture, the pixels outside the displayed range.

### Fitting

- **Particles inside the top layer.** **Cut geometry and substrate…** has **Particles**: *On the top surface* (as
  before), *Spread through the top layer* or *All at one depth in the top layer* (with the depth of their centres).
  Particles inside a layer (nanoparticles in a polymer film, pores in an oxide, block-copolymer domains) are then
  computed with the four waves of the layer's own field, refraction and absorption included, and averaged over their
  depth when spread; **Thicker than the beam reaches** stands for a semi-infinite layer. In the DA particles interfere
  with those at their own depth. On synthetic cuts the surface model put the radius of such spheres 9–21 % too small
  (5 nm) and up to 67 % off (8 nm) above the layer's critical angle. Spheres and upright cylinders on horizontal cuts;
  sizes that do not fit in the layer are left out and Methods says so. Predict parameters keeps the best solutions of
  every composition and refines them inside the layer (compared by BIC, least-squares intervals); Refine and Search
  keep a sphere small enough to fit. **Cut geometry and substrate…** is reachable under every method, and Model and the
  Fit step say where the particles are. Checked against BornAgain 24.1 to 0.6 % (horizontal cut) and 0.06 % (vertical
  cut). Manual 6.4, 13.3; *Physics and Methods* 9.21.
- **After a poor fit, the other coupling in one click.** With S(q) on and sizes that spread (σR/R ≥ 0.05), the line
  under a poor fit offers **Refine with DA** (or **Refine with LMA**): the two couplings differ by tens of per cent
  near and below the interference peak, and which one a sample follows is not known beforehand. After the refinement, the
  result line gives the χ²ᵣ of the first coupling; **Undo** returns to that fit, and the first coupling is not offered
  back. After **Search the ranges** the line no longer suggests it. The button of the next step stays in Results.
- **Predict says what it adds to your model.** When the model you set up held the beam tail or the diffuse term at 0,
  the status line and the Run Log say that Predict's solution fits it and how to fit without it.
- **Methods in the words of a paper.** Constraints read *D ≥ 2·R* (not the expression typed in Model), a fitted q
  resolution is said to be fitted, and particles on a coated substrate lie on its top surface.
- **A layer thicker than the beam reaches, also under particles on its surface.** **Cut geometry and substrate…**
  offers the tick box for particles on the top surface too; the layer then takes the substrate's place. The dialog
  shows the substrate, the layer material and the unit of the beam chosen before; its beam field stays empty until a
  wavelength is entered or comes with the curve, and Return moves to the next field instead of closing it. The Fit
  step, Methods and the report name the layer (*Polystyrene (PS)*).
- **After a poor fit on a coated substrate, the particles inside the layer in one click.** With the particles on the
  top surface of a top layer (or of a layer thicker than the beam reaches), the line under a poor fit offers **Place
  Them Inside the Layer and Refine** and then gives the χ²ᵣ on the surface; **Undo** returns to it. A peak the model
  misses without S(q) is now named before Predict parameters is suggested.
- **A layer of the material table follows the energy.** A top layer or a thick layer chosen from the table keeps its
  name (*300 nm SiO₂ / Si*) and takes its δ and β from the table at the cut's wavelength, also after the energy changes
  in Model or with another curve; Methods says that they are the bulk values.
- **Solutions refined inside the layer read as least-squares solutions.** Their selector entry, Fit details and the
  ± tooltip give a BIC weight and least-squares intervals, with no posterior sample count.
- **Fit report:** the model names the cut geometry, the substrate and the layer the particles are in; its warnings use
  the parameter names of Model, and the diffuse term is no longer called the beam tail.
- **Fitting, smaller fixes:** a χ² profile interval keeps the digits its width needs (3.9962–3.9996, not 4–4); a value
  typed in Model loses the last fit's *at a bound* flag; the Results table no longer cuts the parameter names to
  one letter; while Predict runs, the axes follow the curve rather than a Model far from it; a loosely determined
  background or resolution term is no longer advised to be fixed from TEM.
- **A peak lost with S(q) on is named.** When a fit with S(q) washed the interference peak out (σnn/D 0.5 or more,
  or the distance at a bound), the line under the poor fit names the peak and **Start Distance from the Peak and
  Refine** starts the distance from it again (*Physics and Methods* 9.8).
- **The substrate does not change the fit of upright cylinders, and the texts say so.** An upright cylinder's form
  factor separates into a q_y and a q_z factor, so along a horizontal cut every scattering path changes only its
  scale: the substrate and the reflection coefficient do not change its fit (with **DA** and a height spread they
  change its coherent share). For such a model the Methods say so instead of naming the reflected beam, the fit report leaves out the line on spheres, and the automatic analysis no longer suggests
  running again without the substrate after a poor fit. The cut note of the Fit step reads *spheres: two paths,
  reflection fitted*.
- **A beam tail wider than the first point is named.** When the fitted tail's width w is above the first fitted
  point and the tail gives more than 10 % of the model at twice that q, Results and the fit report say so: such a
  tail can take up scattering of the particles (a spread of sizes, large clusters) and leave wrong values with a
  good χ²ᵣ. Fix Tail w at the first point or below, Refine and compare (*Physics and Methods* 9.6).
- **The island height of a poor fit is not determined** (χ²ᵣ above 10, or not converged): Fitting and **Fit Several
  Curves Together** give it as *not determined (poor fit)* with the fitted value in brackets, without ±.
- **The table of every frame of a series starts with `#` lines**: the frames and their folder, the frames whose fit
  is poor, what the errors are, the record beside it and the GIMaP version.
- **The trend of a series**: a red ring marks the frames whose plotted value is in doubt (a poor fit, not converged,
  or this value not determined), no longer every frame with a flag on another value; **Radius and spacing (nm)**
  draws one R and one D curve in every stage; a series sent from Analyze is named by its series in titles; lists of
  frames give runs (*frames 4–12*).
- **A poor fit's Methods paragraph gives its values without errors** and says why: with χ²ᵣ above 10 they are not
  measurements.
- After a poor fit of a solution from Analyze (**Show in Fitting**, **Refine with Log-normal Sizes**), the next step is
  Predict parameters on this curve with the model as it is: Analyze's search can end in another fit. It had asked
  for particle shapes the solution already has.
- The Uncertainty dialog says that ± can be the two sides of the interval (+ / −) when the value lies far from its
  middle. The size law Predict parameters uses is named *Gaussian, by number (as Predict computes it)*: the same
  distribution as *Gaussian, by number*.
- **Polymer films and Kapton in the material table.** Kapton (polyimide) joins Si, SiO₂, plate glass and Au as a
  substrate (Fitting ▸ **Substrate**, **Cut geometry and substrate…**, **Fit Several Curves Together**, Run Automatic
  Analysis ▸ **Substrate (GISAXS)**, `--substrate kapton`); polystyrene, PMMA and cellulose, at bulk density, are
  offered as **Top layer ▸ Layer material** and as the **Yoneda critical angle** material in Analyze
  (`--yoneda-material`), with δ and β at the beam's energy (4.9–30 keV). A polymer named as the substrate in the notes
  asks for the wafer under the film instead of fitting the film as a half-space. Physics and Methods 9.17 lists the
  compositions, densities and δ, β.
- **Two-population answers are checked by a second search.** When the most probable solution of **Predict
  parameters** has two or more populations, its composition is searched a second time from other proposals of the
  network. A radius or distance that a solution of that search, fitting about as well, places more than 25 % away
  and outside the reported 95 % interval reads *not determined* with both values, in Fitting (Results, Fit details,
  the Methods paragraph) and in the automatic analysis (the Results card, Needs attention), rather than one of the two
  with a narrow interval that holds only for the minimum found (which one depends on the network's random draws). On synthetic two-population cuts it flagged 5 of the 8 wrong answers; the search adds
  roughly 10–60 % to such a run (Physics and Methods 9.13).
- **A lopsided interval gives both sides.** After Predict parameters, a value far from the middle of its 68 % interval
  (the interval includes the least-squares value, so it can be one end) shows *+1.03 / −0.00* in the ± column instead
  of half the interval's width, which read as an error the same on both sides.
- **A radius given with the error such radii have is given so everywhere.** With the particle shape given at level 3,
  a radius whose 68 % interval is not calibrated at its q_z·R reads *within about 23 %* in Fit details and in the
  report's Methods paragraph, posterior table and *fit intervals*, as on the Results card, instead of a ± or an
  interval from the fit (a wider 68 % interval is given instead, as on the card).
- **A value the curve does not determine reads *not determined* everywhere.** The automatic analysis's report
  (*fit intervals*, the posterior table, the solutions table and summaries), the Results step's solutions table, its
  tooltips and Fit details now follow the Results card: a value at a bound, spread over its range or placed elsewhere
  by the second search, and the D of a population whose R is not determined, give no interval or median, and their
  fitted value has three digits (an interval spanning the whole range had rounded it to one). Fitting's Results
  table, Fit details and the Methods paragraph say the same of such a D (*the radius of these particles is not
  determined*), and Fit details say a D without neighbour order (σnn/D at its upper limit) not determined too.
- **Predict parameters no longer shows a solution stuck in a poorer minimum.** Each start is fitted with the counting
  errors, then with the 5 % model error. When the second fit describes the counts better than the first, the
  counting-error fit is repeated from it, so the values and χ²ᵣ shown come from the better minimum (a solution had
  been listed at χ²ᵣ 4.7 whose model-error fit gave 1.6).
- **The first solution is named by how the solutions are ordered.** After **Predict parameters**, the Fit step and the
  status line call it *most probable* (or *highest BIC weight*), not *best*. When a later solution has a lower χ²ᵣ,
  the status line names it and says why it ranks lower: the probability counts a model error and the range of values
  around a solution that fit the curve, χ²ᵣ only its best point with the counting errors.
- **The diffuse term as a Debye–Bueche (DAB) term.** With Diffuse H held at 1 the diffuse term has the form
  (1 + q²ξ²)⁻² of a random two-phase structure (polymer blends, bulk heterojunctions, porous films); the manual says how
  to use it, and the Methods text names the term by this form.
- **The cut geometry stays the measured one.** A solution of the automatic analysis shown in Fitting (**Show in
  Fitting**, **Refine with Log-normal Sizes**) keeps the αi, αf and λ recorded with the cut, and so does a saved
  report. When Model's angles or wavelength differ from the open curve's record, the line under **Particles** says so
  in colour (User Manual 6.4).
- **Figures and trends say what they show.** Save Plot's title names the line and the model (*Fitted model: upright
  cylinder + 1D paracrystal*) with χ²ᵣ under it; the model is drawn over the points and the shaded fitting range is
  in the legend. The in-situ trend is drawn in minutes for runs of 10 min or more, rings poor, unconverged and flagged
  frames, and a saved trend is titled *Sphere: R (nm) · sample*. A flagged frame's tooltip names its values as the
  Model step does and says when only background terms are flagged.
- **A top layer of a known material.** Under Top layer in Cut geometry and substrate, **Layer material** takes
  δ and β of SiO₂, Si, plate glass or Au from the material table at the beam's wavelength — a thermally oxidised Si
  wafer is Si with an SiO₂ layer of its thickness — or leaves them to be typed.
- **What the ± leave out.** The Methods paragraph adds that the errors do not include the choice of model; with more
  than 400 points, Predict parameters suggests narrowing the Fitting range.
- **D without neighbour order is not determined.** When σnn/D of a component ends at the upper limit of its range,
  the structure factor has no peak: Results gives that component's D as *not determined (value nm)* with ⚠ and what
  to do; the saved report and Copy Methods Text say so too (Physics and Methods 9.5).
- **Hemispheroids: islands on the substrate, with their height.** A new particle family in the Model step for Refine
  and Search: base radius R, its size distribution, and **H/R**, the same for every size (1 a hemisphere, below 1
  flatter), on every level of *Grazing incidence and substrate* and in the vertical cut of Fit Several Curves
  Together. Without the cut's angles a hemispheroid scatters like a sphere of the same radius, so the fit keeps H/R at
  its value; with the angles and a known substrate one horizontal cut at the Yoneda angle gives it (on simulated cuts
  H/R to ±0.003–0.02 and R to 0.1 %); Refine and Fit Several Curves Together also start from the best of eight
  compared values of H/R, so flat islands are found from the default of 1. A note under the card says when H/R is left
  out, trades off against a free reflection coefficient or is fitted, and links to the card of the angles, *Grazing
  incidence and substrate*. Results and the joint fit give the island height H = (H/R)·R in nm, its ± from R and H/R
  with their correlation. Low, narrow islands leave H/R open on one cut, which its error shows. A broad log-normal
  size distribution takes about a second per evaluation. Checked against BornAgain 24.1 (median deviation 2 × 10⁻⁴ to
  1.7 × 10⁻³). User Manual 6.2; *Physics and Methods* 9.4, 9.10, 9.14.
- **Lying cylinders: rods and wires flat on the substrate.** A new particle family in the Model step for Refine and
  Search, for nanorods, nanowires or block-copolymer cylinders lying in the film plane at a random azimuth: radius R,
  its size distribution, and the number-mean length **L** with a spread σL/L held at 0.2 (rods of one length give sharp
  features real samples do not show), on every level of *Grazing incidence and substrate* and in the vertical cut.
  Refine compares eight starting lengths from 1.5 R to 200 R, before and again after a first refinement, so the length
  is found from the default; on simulated curves L comes back within 1 % for rods up to 50 nm long when the curve starts
  at q = 0.1 nm⁻¹. A curve shows L only from about q = 2π/L up: in the results table longer rods read *not determined
  (longer than ~2π/q_min)*, an L beyond 2π/q_min gets a caution, and a short L the curve leaves loose says to enter a
  length known from microscopy. A determined L says that it assumes the σL/L held (another spread can change L twofold)
  and, when the curve reaches low enough q, suggests fitting the spread. Switching a cylinder card with a height to a
  lying cylinder starts L at that height; the tooltips of the three cylinders say how each is oriented. One evaluation
  takes 5–45 ms for most size distributions and about 1 s for a broad log-normal one. Checked against BornAgain 24.1
  (median deviation 2 × 10⁻⁴ to 1.3 × 10⁻³). Hemispheroids compare their starting H/R twice in the same way. User
  Manual 6.2; *Physics and Methods* 9.4, 9.10, 9.14, 9.18.
- **χ² profile: the limit to report.** When Δχ² crosses 1 on one side only, the profile gives a lower or upper limit
  with units and what to report (for example “> 340 nm”, 1σ, 84 % one-sided) and the 95 % one-sided limit, instead
  of an open interval next to the best value, and *not determined* when it crosses on neither side; a lying
  cylinder's *not determined* length in the results table then gives that limit. Grid fits that did not converge are
  drawn hollow and listed, the values at a bound near the crossings are named, and the view leaves out points above
  Δχ² = 10 so the crossing stays visible. The quality line's tooltip defines log RMSE, and cylinders get a line with
  their thickness 2R. User Manual 6.2; *Physics and Methods* 9.16.
- **Fitting, a peak the model misses.** After a poor fit in which no particle has S(q) on, when the curve has an
  interference peak the model misses, the line under the quality names its position and **Turn On S(q) and Refine**
  turns S(q) on, starts the distance from the peak and refines. For particles that Predict parameters does not propose
  (core–shell spheres, hemispheroids, lying cylinders) the advice does not offer it. User Manual 6.2; *Physics and
  Methods* 9.8.
- **The height of upright cylinders in Fit Several Curves Together.** When Model has no height, *Refine* scans
  starting heights from 2 to 100 nm, refines from the three best and keeps the fit with the lowest χ²ᵣ. A single
  start could end at a neighbouring fringe of the vertical cut, a few nanometres off, with a poor vertical fit; the
  scan takes a few seconds. After a Refine whose vertical cut fits poorly, **Needs attention** asks for *Search the
  ranges, then refine*, which tells a neighbouring fringe from the model's limits, and it names a value at a bound
  as the parameter table does, with its curve. User Manual 6.6; Physics and Methods 9.18.
- **Fitting starts without the beam tail when Analyze subtracted a background frame.** The background frame holds the
  beam's tail, so a free tail only sat at zero and traded with the scale. The fit input records the subtraction, and
  a curve opened with the starting model has the tail off (Tail A = 0; A, w and ν fixed) and a Background that may
  go below zero, as the constant left after a subtraction can; the status line says both, the next curve without a
  subtraction gets them back, and Predict parameters' solutions keep them (User Manual 6.2; *Physics and Methods* 9.6).
- **Very precise data are not called a misfit for deviations under 1 %.** A fit whose deviations beyond the noise are
  about 1 % of the intensity or less, stretches on average and single points each, is no longer marked *Poor fit* or
  *the model misses the curve systematically*, whatever χ²ᵣ; a note says how far the model departs from the curve there
  and that the errors treat these deviations as noise. A narrow misfit such as a missed peak is still marked. After Predict
  parameters has run on a curve, a poor fit no longer offers it again (User Manual 6.2; *Physics and Methods* 9.8).
- **A term held off adds no free values.** With Tail A or Diffuse A fixed at 0, the term's width and exponent are not
  fitted or counted. A free amplitude at 0, or Background at 0, says what that means and what to do instead of
  *widen the range* (User Manual 6.2; *Physics and Methods* 9.6).
- **Transmission curves in Fitting.** A transmission I(q) no longer shows Model ▸ Grazing incidence and substrate while
  Model holds no angles or substrate. The Start page's nanostructure card reads *GISAXS · SAXS*, and the automatic
  report names a traced beam stop as such (User Manual 3.2, 6.2).
- **Predict parameters gives the same solutions in every run on Apple silicon.** On a Mac with Apple silicon the
  last digits of the model could change from one run to the next, and on a cut with nearly equal solutions (the
  GALAXI frame) the run could then lead with another model. The same cut, settings and network now give the same
  solutions in every run, as on Windows (*Physics and Methods* 14.8).
- **A GISAXS cut sent to Fitting keeps its angles.** **Send to Fitting** records the exit angle of the horizontal cut
  with its incidence angle and wavelength, and Fitting puts the three into Model when the cut opens: Predict
  parameters then fits spheres with the surface reflection, as Run Automatic Analysis does, without typing the
  angles. On the GALAXI frame one sphere population fits with χ²ᵣ 1.27 instead of 23. The line under **Particles**
  names the angles and the model they give; a curve opened later without recorded angles returns Model to its earlier
  values, unless you entered them (User Manual 6.4; *Physics and Methods* 9.10).
- **A prediction is drawn over the points it fitted.** When Predict parameters leaves points below its network's q
  window, they are grey and without the model, and the residuals start at the first point fitted: an extrapolated
  model no longer rises at q → 0 or squeezes the residual panel.
- **Clearer Fitting notes and reports.** Warnings of the diffuse term name the diffuse term (not the beam tail). For
  a Gaussian size distribution wider than σR/R = 0.25, which is cut at R = 0, Results says that R is its centre and
  that its mean by number is larger. The fit report of a Predict parameters solution gives the points the prediction
  fitted beside the curve's count, and the intervals of |r| and arg r include their value in Model. The Uncertainty
  window says where the ± of a prediction comes from. The notes on a radius at high q_z·R and on a value at the edge
  of its posterior say what to do, and the αi line before a run names the features that can replace the angle
  (User Manual 6.2, 6.4).
- **Clearer next steps.** After a poor fit, Fitting names the next step and offers **Predict Parameters** when the
  fit used another method (User Manual 6.2, Results). When a frame's header distance differs from the calibration,
  the point to check says that q uses the calibration's distance, that a header often holds only the nominal motor
  distance and that **Keep Calibration** settles it (User Manual 4.2). The tooltip of **Calibrate…** points to
  **Distance from a known peak** when no standard was measured. XRR Series Extractor warns when the file records
  angles but θ still comes from Theta start and step (User Manual 9.2). **Save Profile** in the Geometry window says
  in the window that the profile was saved and is in use. In Geometry Calibration, Close reads **Close Without
  Applying** while the result shown has not been applied (User Manual 4.3). The Export menu names each plot by its
  title. A poor fit suggests Predict Parameters only while it has not run on the curve. **Keep Calibration** updates the
  line under the command bar at once, and saves from the Results step are said in the status line. A geometry
  window stays in front after **Export .poni…**. A saved project counts as saved for an In-situ series' fits. Geometry
  Calibration opened with **Calibrate…** starts from Analyze's wavelength when the frame states no energy, in the
  warning colour and recorded as its source; its **Standard** tooltip points to **Distance from a known peak**.
- **Fitting ▸ In-situ series: time from plain curve headers** (User Manual 6.5). A text curve whose header states
  when its frame was measured, with a unit (`# time 80 s`, `# t = 1.5 min`), can be plotted against **Time (s)**.
- **Fitting ▸ Results: the particles' values first** (User Manual 6.2). Background, beam tail, diffuse scattering and resolution fold under **Background and resolution (n)**; **Copy Table** still copies every row.
- **Fitting: a new particle starts without S(q)** (User Manual 6.2). Turn S(q) on where the curve shows an interference peak; **Predict parameters** decides by itself. A solution sent from Analyze or chosen in Results keeps its own S(q) (before, the S(q) switch of the model in the window replaced it, and the curve could differ from the solution's).
- **Predict parameters on another computer** (User Manual, Known limitations): on a cut with several solutions of nearly the same probability, another processor, operating system or NumPy/SciPy build can change which solution comes first and whether the compositions are compared by evidence or by BIC; on Apple silicon the last digits can also change from one run to the next. The benchmark audit of drawn cuts (`tools/benchmarks/check_case_overlap.py`) compares the drawn numbers to 9 significant digits, so a draw repeated on Linux, whose exp differs in the last bits, counts as the same draw.
- **Predict parameters is about five times faster and shows what it does.** Its least-squares fits, its searches of the ranges and the likelihoods of the network's samples now run in worker processes, as many as it has threads (fewer when the computer's memory is short). On threads they had mostly waited for each other: an evaluation of the model is many small steps that only one thread at a time can take. The model also keeps each population's smeared term while only other values change. The numbers are the same as before: on a 794-point GISAXS cut Predict took 48 s instead of 262 s and gave the same solution to the last digit. While it runs, the plot shows the network's first guess, then the fit just refined (grey, dashed) and the best so far (green), each with its χ²ᵣ (User Manual 6.4).
- **Fitting ▸ Rank Incidence Angles…** scores candidate incidence angles with the fit in Single analysis: the
  information an exposure at each angle adds (Fisher information with a model-error floor, the footprint and, optionally,
  particles buried in a film), the relative error each parameter could reach, and a record of the angle chosen in
  `angle_decisions.jsonl`. *Physics and Methods* 9.20.
- **An In-situ series fits the frames of one incidence angle.** Analyze names the αi of a GISAXS cut in its fit
  input (`alpha_i_deg` in the `# observation:` line). Fitting's In-situ series fits the frames at the αi of Single
  analysis' model; a frame at another angle is listed as *at another αi* with the reason, not fitted, and neither
  breaks nor feeds the chain (before, a run that switched angles was fitted with one αi and chained across them).
  Curves without an αi and models with αi 0 are fitted as before. User Manual 6.5.
- **An In-situ series fits every frame at the exit angle of its own cut.** With **Find the cut again in every frame**
  the horizontal cut follows a Yoneda band that moves as the film forms, and each frame's αf differs from that of the
  model set up on one frame; fitted at the model's αf, a band that moved by 0.02° could give a radius a third too small
  with an equally good fit. Each frame now takes the αf its fit input names (detector frames cut in Fitting too); the
  log says so at the first frame that differs, the table gains an `alpha_f_deg` column and the record gives each
  frame's αf. A held cut and a free αf are fitted as before. User Manual 6.5; *Physics and Methods* 11.17.
- **Predict parameters** describes the rise at low q with two physical terms: the beam tail, with the exponent 2 of the Lorentzian wings of the resolution function, and a new **diffuse term** A_d (1 + (|q|/w)²)^−(1+H), the diffuse scattering of a rough interface (w = 1/ξ with ξ the correlation length, H the Hurst exponent). The low-q rise of a rough film is no longer taken up by a very large particle population. Model has the term too (Diffuse A, w, H), off in a new model. The proposal network was retrained for it (encoding 6). *Physics and Methods* 9.2 and 9.13.
- **Predict parameters** runs on several threads: half the logical processors, at most 12 (`GIMAP_PREDICT_THREADS` sets another number). The results are the same as on one thread. Sizes *Gaussian, by intensity*, which have no tables, gain most: on a cut of several hundred points the network's step went from about 6 to about 1 minute per composition.

- The joint-fit height benchmark records which vertical χ² and height-range warnings appear for each BornAgain case and Poisson draw. The vertical χ² warning points to *Physics and Methods* §9.18 for the measured height biases.

- The Search baseline can use the same first-set or fresh curves as Predict and replay their archived predecessors. `tools/benchmarks/table3_sources.py` checks the rows of the paper's validation table against the benchmark records and a copy of the table you supply; `--revision` selects an earlier edition of the table.

- Chained in-situ fits also retry a frame with **Predict parameters** when χ²ᵣ rises gradually above 2 and exceeds three times its value at the start of the current chain. The fit kept at that frame sets the new reference.

- Automatic GISAXS analysis asks you to choose a particle model only when another composition has a probability or BIC weight of at least 0.2. Another solution of the same model is compared with the reported one when the curve does not strongly reject it: its BIC at its own optimum is at most 6 above, or its weight is at least e⁻³ ≈ 0.05 of the reported solution's and its BIC at most 10 above. With few effective posterior samples a solution that fits as well can get only a small share, so a share below 0.2 no longer hides it. The run reports agreement within their 68 % intervals or names the values under *Needs attention* (**values**); on the public GALAXI frame one run names a sphere radius of 33.2 nm beside the reported 25.0 nm (*Physics and Methods* 8.5; User Manual 5.5).
- **Predict parameters** pools all starts when estimating a composition's evidence. The BIC fallback compares the best fit of each composition with the model-error floor included. Refinement and sampling use the same resolution, shape bounds and substrate model, including the level-3 reflection disk and the finite Born transfer for random cylinders at levels 2 and 4.

- The public P08 replay example now reproduces the zero-roll analysis with the revised PbI₂ CIF. Its resolved MAPbI₃ reflections (202 and 404) constrain only one combination of lattice parameters, so the report withholds the tetragonal cell.
- The recovery benchmarks can generate an independent 300-cut set, audit reused draws, and report composition reliability separately for evidence and BIC. They also provide whole-cut coverage intervals, a grid-independent simulated beam tail, and a row-by-row check of the archived validation table.
- Automatic-analysis reports can be replayed from the original frames through GIWAXS phase assignment, orientation and cell refinement, or GISAXS Predict fitting. Averaging signed cuts now accounts for the variance of interpolated bins. Wheel installations include the illustrated manuals and the calibration detector catalogue.
- GIWAXS cell fits recheck reflection positions, exclude unresolved multiplets and report sensitivity to peak selection and film refraction. Phase reports compare the expanded CIF sites with the formula and Z. Orientation fits use film pole angles and pool unresolved broad fractions. Automatic roll requires surface evidence or an explicit fibre-normal assumption, and incidence reports identify the dominant feature. Calibration benchmarks score all five returned parameters.

- A CBF frame still opens when a neighbouring scan folder disappears during the search for beam energy.

- Reports and result labels round estimates to the decimal place of their two-significant-digit uncertainty. Unit-cell and population tables use compact notation such as `8.9335(22) Å`.
- **A fit that misses the curve along stretches of it needs attention.** With σ from the file, a fit whose residuals
  stay about σ or more on one side along stretches of the curve is marked like a poor fit (*the model misses the
  curve systematically*), whatever its χ²ᵣ; the solution of **Predict parameters** in Model is checked the same way
  and its heading reads *Needs attention* (User Manual 6.2; *Physics and Methods* 9.8).
- **Solutions of Predict parameters belong to their substrate and angles.** When an edit or Undo changes the substrate
  or the angles in Model after a search, Results says that the solutions were found with the ones before, and a
  Refine no longer names one of them as its start. Changing the substrate after Predict says that Fit now refines on
  it and offers **Predict Parameters** to search again (User Manual 6.2).
- Saves of Single analysis propose `<curve>_fit_2…` (and so on) when the folder already has the files of that name,
  so a second fit of a curve is not offered the first one's files.
- **Fit details put the answer first.** The values with their 68 % intervals, the median of the probable values
  and the remarks come first; the sampling statistics (effective sample size, log evidence and its bootstrap error,
  point spacing) follow last under *Sampling details* (User Manual 6.4).
- The ± column of Results says what it is: **± 68 %** (half the 68 % interval of Predict parameters) or **± 1σ** (the
  least-squares error of a fit); after Predict parameters the notes say which radius to report, as after a fit.
- **One forward model.** Fitting computes its curves with one implementation of a 1D cut (Physics and Methods 9.2),
  checked against fit1d's, 1D Predict's, an independent model and BornAgain. What you see:
  - Each particle card has **Sizes**: *Gaussian, by number* (the default for a new particle: the mean and spread of
    the particle count, as a microscope counts), *Log-normal, by number* (new, for broad distributions), or
    *Gaussian, by intensity* (what Fitting used before). Results give every particle's sizes by number and by
    intensity.
  - The spacing disorder is **σnn/D**, the relative standard deviation of the distance between neighbours,
    √(2π) ≈ 2.51 times the former σD/D. Default 0.25.
  - Every family's form factor is 1 at q = 0, so a vertical cylinder's **Scale** is in the same units as a sphere's.
  - The size and orientation averages converge at large q: the former fixed rules were off by up to 67 % (spheres
    of 20 nm with σR/R = 0.4 at q = 3 nm⁻¹) and 55 % (random cylinders) at high q.
  - A model saved before opens with the sizes it had, its σD/D converted to σnn/D and a vertical cylinder's scale
    converted; its curve changes only where the former rules were off.
  - Sizes by number come from small tables of the exact averages (about 1 ms per evaluation, as fast as before).
    Where no table applies the converged averages cost time: **Search the ranges** with *Gaussian, by intensity* takes
    tens of seconds, with a random cylinder up to minutes (*Known limitations* in the manual).

- **Single analysis** has one **Method** drop-down — **Predict parameters**, **Refine the values in Model**, **Search
  the ranges, then refine** — and the button carries the method's name. An unfitted GISAXS cut gets Predict
  parameters, with a line that says why.
- **Results** says what to do next (**Refine These Values**, **Fit Again**, **Fit Every Curve in This
  Folder…**). A value that stops at the edge of a Model range stays within that limit and is named in *Fit
  details*. Select values and press **Fix**, **Let It Fit** or **Range…**: the next **Fit Again** uses them.
- **In-situ series**: **Predict each frame** as a method (Predict parameters on every frame, then refined),
  preferring, of solutions about as probable, the one that continues the previous frame; **Fit Every Curve in This Folder…** in Single analysis starts it on the curve's
  folder. **Files** may also name detector frames (CBF, TIFF, EDF, NeXus), which are cut as Analyze cuts the
  frame it has set up, in memory only (**Take Analyze's Set-up**).
- **Curve files.** Fitting and Compare take the intensity from the column named as such, so a `q sigma I` table is read
  correctly, and a line of text that mentions q and I is not taken for column names; fits of files in this order could use the second column as intensity and should be repeated. A file whose
  later blocks change the column order, or state a different q unit, is refused in Fitting, 1D Predict and Compare:
  split such scans or convert q to one unit in a copy (*Physics and Methods* 9.1).
- **Import Curves** shows the q unit beside each file and asks for the unit of unmarked curves, also inside NXcanSAS
  files; independent samples can be imported after you skip the files that fail the preview, while a time series
  needs a complete selection. Opening or dropping a single curve without a unit asks once for its folder (Cancel keeps
  the previous curve); later files of that folder open in the unit chosen, and **Import Curves…** preselects it
  (*Physics and Methods* 9.1). When the column names are not recognised, a file of two or three columns is read by
  position as q, I and σ and the preview says so; with more columns, or a third column that cannot be σ, you choose
  the columns. Fitting tells a transmission I(q) from a GIWAXS one and marks radial curves
  without a recorded measurement type as of unknown geometry.
- Single-curve fits that converge with χ²ᵣ above 10, with the file's σ, are flagged as poor in Results, the report and
  the JSON record (*Physics and Methods* 9.8). After you choose a prediction, **Restore fit and errors** brings back
  the previous fit and its uncertainties without fitting again; scrolling through the results keeps the refined
  solution selected.
- **χ² profile.** Save a complete profile as a graph, a table of the grid fits and a record of the model, selection and
  interval, which states the χ² profiled (the total, not reduced), the residuals and whether σ weights them, N and p; the profile tab shows the allowed grid size and warns about bounds or incomplete fits. Changing the
  curve, fit, parameter or grid clears the profile and its interval, and a profile stopped half-way gives no interval.
  Posterior checks clear when the data or the fit changes, and a saved check names the curve, model and selected
  points. A beam tail near zero gets a warning that the fit errors can depend on its shape (*Physics and Methods*
  9.16).
- Single analysis tells curves with the same file name apart by their folder and names the curve whose fitted model is
  the starting point; a dashed line shows the starting model. Exported plots label trial models and out-of-date fits,
  and the title names the intensity column of a mapped table: keep the table and its JSON together to keep the model
  state and the column selection. A project keeps its saved beam-tail width.
- **Cut geometry and substrate** shows the recorded GISAXS geometry above the model settings; you can copy the
  incidence angle and wavelength and check the exit angle before applying.
- **Several curves fitted together.** Drop curve files directly into a joint fit; selecting a curve updates its plot
  and geometry together, also when file names repeat. Analyze horizontal cuts use the incidence angle and wavelength
  recorded with them; a cut without a recorded exit angle uses the model geometry of the page, and the result and the
  export record say so. Changing curves or geometry clears the old fit and disables saving until you fit again.
  Individual horizontal cuts that agree poorly are flagged even when the overall χ²ᵣ looks low, and a vertical cut
  that needs attention gets a warning beside the sizes, in saved records and in reports; the spacing D appears beside
  the radius when fitted. The errors of separate curve scales are estimated more accurately (*Physics and Methods*
  9.18). Local refinement can stop at a wrong cylinder height: check both vertical ranges and compare with Search
  before using the height.
- **Reproduce from Record…** lists the changes of the numerical environment since the record was made.
- Batch / In-situ series flags unreadable selections before fitting, and Start is disabled when every selected import
  failed. When a folder has no matching curves, Fitting shows how to select files or change the file pattern.
  Nonzero ends of a very wide fit interval stay visible.
- The plot of a curve read in Å⁻¹ says so in its title (*q read in Å⁻¹, shown in nm⁻¹*), in Single analysis and in
  the series preview (User Manual 6.2).
- The tooltip of **S(q)** in a particle card says when to use it: on when the particles are dense or the curve shows
  an interference peak, off for a dilute sample (it is on in a new card).
- **Fitting, Copy Methods Text.** The Results step copies two paragraphs for a paper from the last Refine or Search:
  how the curve was fitted (points and q range, model, size distribution and structure factor, scattering geometry, q
  resolution, weighting and method, the values held and the links) and what the fit gave (each population's values
  with 1σ errors, 2R of cylinders, H of islands, χ²ᵣ and the fit's caution). A value the curve does not determine
  reads *not determined*, with the χ² profile's limit when one was run; no file name is written. In English or
  Chinese; Save Curve and Parameters… writes the same text beside the table as `<name>_methods.txt`. User Manual 6.2;
  *Physics and Methods* 14.12.

### Fitting: the halves of the cut

- **In-situ series** has its own **Halves of the cut**: the mean of both halves, the q > 0 half or the q < 0
  half — never both together. It starts on what Analyze sent the curves with, else on the halves of Single
  analysis, else on the mean, and says where its value comes from. A frame without points on the chosen half
  fails with “No points on the q > 0 half” (or q < 0); it is never fitted on the other half instead.
- Its results table has one row per frame with **Points** and **Halves**; the saved table adds `points` and
  `halves_used`, and the JSON record (`gimap_series_fit_v2`) the halves and where they came from, every frame's
  state and reason, and the poor fits (χ²ᵣ above 10).
- A second Start, other curves or opening a project ask before results that are not saved are dropped
  (**Save**, **Discard**, **Cancel**).
- **Single analysis** keeps its four choices. *Predict parameters* cannot fit both halves on |q|: it switches to
  the mean of both halves and says so. A mean never interpolates across a gap of the other half. The model fit of
  Batch Export and of the automatic analysis takes a cut of any length (more than 1000 points are merged).
- A GIWAXS I(q) sent to Fitting gets a note: Fitting's models are particle form factors, not peaks.
- Opening or dropping a signed curve keeps the selected half while you confirm its unit, and Refine shows which half
  was fitted.

### Compare and stages

- **Compare takes samples of one curve each.** **Add ▸ Samples (One Curve per File)…** (or a single curve file dropped
  on the page, or several files of one name dropped from folders of their own) adds each file as a sample, named after
  the file (with its folder where names repeat). Samples are compared with each other and with series:
  how far every two are apart and, from three on, the groups. With samples only, the page shows their curves over the
  whole side and hides what samples do not have (Start and end, the change and paths plots, the stages); Save All
  writes the table of every sample, the curves plot and a README. The summary gives the q range compared and says when
  little of a curve lies in it, when a background was subtracted from some curves only and when the intensity units
  differ. **Offset Curves** draws the curves apart (× 10 each), keeping the measured values in copied and saved data.
  The series entries of **Add** are named *Series from Analyze*, *Series from a Folder…*, *Series from Curve Files…*
  and *Series from a Results Database…* (User Manual 7.2; Physics and Methods 11.10).
- **Compare's exports give the range compared.** The `#` lines of the tables and the Save All README state the q
  range compared (and the range asked for); a table of samples says it holds samples and leaves out the start and end
  lines. With samples only, the plot is saved as `compare_curves.png` (**Save Curves Plot**). The y axis of the
  curves gives the intensity unit when every curve file states the same one.
- **Plot legends stand where the curves are not.** A curve plot puts its legend in the corner with the fewest points
  (also in saved figures); a legend you drag stays where you put it.
- **Compare says whether a series changed suddenly.** Results names the two frames of a sudden step and its share of
  the change (*A changed suddenly between frames 25 and 26: 85 % of its overall change*), or says *no sudden step*;
  a step counts only when it stands out from the noise, from the series' other steps and from its overall change.
  The series table and its record carry it. The main changes are named as such (*Main change 1 (47 % of the
  variation)*), the start-to-end sentence says what its percentages are, and **Save All…** writes both tables, the
  plots and a README into one new folder (User Manual 7.2; Physics and Methods 11.8).
- **Compare plots against time.** The change plot has a **Time (s)** axis: the time stamps of the frames where the
  series carries them (a map from Analyze, a results database), else seconds per frame entered once for that series.
  The frame table and the record carry the time and where it came from, and a project keeps it (User Manual 7.2).
- **Gaps.** Compare no longer interpolates across missing intensities or large gaps: it lists the positions left out
  and stops when a sample has no usable data in the selected range. Comparisons made before across detector gaps can
  differ: import the source curves again (*Physics and Methods* 11.10).
- **Units of q.** Compare reads the q unit from commented column names such as `# q (nm^-1) I` and says when it
  converts. Compare asks once for the unit of curve files that state none and compares them as Å⁻¹ until you
  choose (a note on the page says so, and the record says the unit was assumed); a project saved without the unit
  takes it from the file header when it can and otherwise asks once. Series in nm⁻¹ compared before were taken as Å⁻¹: import
  them again (*Physics and Methods* 11.10).
- **Empty frames.** Compare and the stages flag consecutive empty frames and keep their rows in exported tables; end
  states use the last valid frames, also when acquisition ends with blank curves (*Physics and Methods* 11.4). Blank
  frames no longer count against the 95 % coverage of a q point, so a series with many blank frames can be compared;
  without blank frames nothing changes.
- Series and Compare ignore single-precision rounding, also of an Analyze batch table, when they look for odd frames;
  a change of the exposure alone could raise a false warning for an unchanged curve shape (*Physics and Methods*
  11.5).
- **Reopening a project** loads every series. When a curve file changed after the project was saved, Compare says once
  which one; a missing or unreadable file keeps its frame number and is left out, and the other frames and series load
  as before.
- Compare shows which frames make up the start and the end; both tables record the frames used, and the series CSV
  also gives the pairwise differences at the start. Each state averages a fifth of a series' usable frames (at least
  one, at most **Start and end**), so a short series is compared at its start and its end, not by its two halves;
  start and end differences of short series can differ from those of earlier versions (*Physics and Methods* 11.10).
- **Compare's 90 % frame waits for a moving peak.** While a series' strongest peak still moves, *90 % done* reads
  *not yet* (its tooltip says why), and under the stages of a series whose peak drifts steadily a line gives the
  peak's path, as the Series tab does. The group column and the CSV's `group` are filled only for three or more
  series.
- **Analyze's command bar on a narrow window** keeps ‹ › and the frame position, at the start of the second row. Differences
  below 1 % show three decimals, and values below 0.001 % are labelled as such.
- The results and exports state that the percentage differences weight every point equally. When clustering finds no
  clear groups, Compare says so. **Export Results** saves tables and plots, **File ▸ Save Project As…** a project
  copy.
- The end plot zooms to the comparison range on the original intensity scale, and saved end plots record that range
  and the contributing frame numbers. Compare keeps the entered range when its first usable point lies inside it.
- Compare reads curve files that mix separators; write a missing intensity as `nan`.
- A series with a single stage is described by its curve shape; Analyze and Fitting explain when there are too few
  frames for two stages and why the intensity can still vary.
- **Series stages: steady changes and the 90 % frame.** A stage boundary is kept only where the intensity itself
  changes course: an intensity that grows or falls at one steady rate bends in log I, and that bend no longer makes a
  stage (*One stage: a steady change, without a jump, a delayed start or a change of pace by 1.5 times or more*). A
  change of pace, a delayed start, a step or a second process that starts while the first runs on keeps its boundary,
  also on a weak peak beside strong ones. The 90 % frame is given only once the change has levelled off; before, the
  text says the change still goes on at the last frame. In short series the end state is now taken from the last fifth
  of the frames, not from the last ten.

### 2D Prediction

- **2D Prediction** counts, in a finished run, the fits still to come in its status line, and at the end says
  which states were fitted (the last state before each pulse) and that the others keep the network's estimate
  (User Manual 11.1).
- **2D Prediction: wide size distributions are averaged correctly, and every sphere lies inside its layer** (*Physics and Methods* 13.4, The deposit). The log-normal radii are cut at ±3 widths and averaged over 25 radii instead of 7; with 7, the mean intensity of a size width of 0.4–0.5 was off by a quarter to a third. A sphere larger than the water film lies on top of it, and a sphere in the cellulose film lies inside the film. A fit takes about twice as long. The model is now version 4: networks trained for version 3 are not accepted; train them again with `tools/ml2d/`.
- **2D fits of a layered sample, from scripts** (*Physics and Methods* 13.6). Spheres or spheroids in any layer of a stack you describe (films with δ, β and thickness), fitted on the whole pattern of one frame with intervals; the resolution along the exit angle can have a tail, and the exit angles an offset. On the public GALAXI frame the whole pattern fixes the particles' aspect ratio and distance, which the Yoneda cut leaves open (`tools/benchmarks/galaxi_2d.py`). The window does not offer it.
- **2D Prediction is a new page: it analyses a spray run while it is measured, or afterwards.** Choose the folder of
  a run (gold spheres sprayed onto silicon or a cellulose film) and the analysis starts by itself. GIMaP finds the
  geometry (the `.poni` in the folder or a saved profile), every frame's incidence angle (header or ALS 7.3.3 side
  file), the pulses (spray log) and the frames of the bare substrate, and says what is missing.
  - Every state (the newest frame, with the frames at the same and other angles close in time) is fitted with one
    model of the pattern on both sides and at all angles. Each value has its 68 % interval; a value the data say
    little about, another solution and a model that misses the frames by more than 10 % are marked. The measured
    pattern, the model and the residual are shown, and the course of any value over the run.
  - On a cellulose film, enter the dry film's thickness and cellulose share as measured: the change of the film's own
    scattering is computed from them. Without them 200 nm and 70 % are assumed, and the page says so.
  - The incidence angles are ranked by how many bits a further frame there would add. Your choice is recorded; GIMaP
    moves nothing.
  - A trained network, when one is installed, gives an estimate of each new frame before the fit. None comes with
    GIMaP at present; the fits work without one.
  - Each analysis writes a record (`run.jsonl`, with versions, checksums, settings, every fit, ranking and choice) and a
    table (`states.csv`). **Try the Example Run** makes and analyses a simulated run; **SEM Comparison…** takes a
    state's sphere sizes.
  - The earlier page is removed, with its modules (`modules/`), **Import model…**, the folder batch and the trend and
    heatmap windows. GIMaP no longer uses TensorFlow on any page. Model folders of your own are not touched.
    **File ▸ Labs Parameters** is now **File ▸ Fitting Parameters** (it keeps Fitting's options and model), and the
    status bar of the Labs pages is gone.
  - User Manual 11.1, *Physics and Methods* 13.4 and 14.11; `tools/benchmarks/spray_recovery.py` and `spray_run.py`
    repeat the checks.
- Click the bare-substrate count to list the exposures used at each angle and when each ended relative to the first
  spray pulse. Frames are ordered by the numbers in their file names. The frames that ended before the first pulse are
  the reference; a frame whose end is known only to the whole second of the first pulse counts as a sample frame. When
  no reference frame is left, the substrate is modelled on silicon and the page says that the network's first estimate
  is skipped; on a cellulose film the analysis waits for a count of bare frames. When the first pulse cannot be placed
  between frames, 2D Prediction warns.
- When the first pulse is logged ahead of the images, the reference count is checked again as frames arrive. Live runs
  analysed before with a pulse log that started first can have a wrong bare-substrate count: analyse their complete
  folder again (*Physics and Methods* 13.4).
- Missing exposure times are marked as assumed. For a recently copied run, **Run as Finished** analyses
  up to 300 sample frames without waiting for new ones, and skipped frames are shown beside the total.
- Each state opens at its newest angle; after you choose another angle, the image angle can differ from the scattering
  point. Saving a pattern holds the selected state while new frames arrive, and the saved pattern names its angle and
  source frames.
- **Stop** marks the record and the table as partial, with the remaining frames and interrupted fits. The Save menu
  copies the record without recalculating; changing the record folder keeps the fit running and copies the record so
  far; and if recording fails, you can choose a writable folder to recover the record and the final table.
- The CSV notes that model intervals can be too narrow even when the fit error is small.

### Command line and tool windows

- **Format Converter** reads every NeXus/HDF5 suffix and lists a set of module files once, stitched and named by
  its scan; the metadata in a CBF header is written as ASCII JSON. Its default data type is now called **Keep
  the stored data type** (it was *Preserve / use loader data type*); see *Fixed* for what it writes.
- **Format Converter**: **Merge into one HDF5 file** is now an output format beside the per-frame formats, and changing
  the data type clears **Keep the stored data type** with a warning of possible loss. In the default mode it checks the
  written TIFF's type and pixels and can reopen a single output, and it keeps earlier reports and metadata when you
  reuse an output folder. TIFF output writes whole numbers, a floating-point sum of counts included, in an integer
  type that holds them (32-bit when needed) and other data as 32-bit floats; whole numbers that no 32-bit integer type
  holds and values beyond the 32-bit float range are written as 64-bit floats, and the completion message says so.
  Batch Export's converted frames and **Save raw sum as TIFF…** follow the same rule. Conversions made before of counts above 16,777,216 or of unsigned 32-bit TIFFs could
  round counts or turn them negative: convert them again from the source (*Physics and Methods* 13.3).
- **XRR Series Extractor**: **Folder…** chooses the folder of a series; a series of NeXus files that hold one
  frame each is read; the JSON record lists every file read (`source_layout`).
- **XRR Series Extractor** lists the motor paths and units of the first NeXus file to choose the sample angle θ, and
  the record keeps the original readings and flags missing units. Frames are no longer rounded to single precision:
  extract XRR curves with more than 16,777,216 counts per pixel again (*Physics and Methods* 13.1). Log plots leave
  gaps at zero and negative intensities, which stay in the table and CSV. Changing an extraction input clears the
  previous curve and disables export.
- **Geometry Calibration**: a multi-frame file is calibrated on one frame or on the sum of all frames; importing
  a calibration made on summed frames reads that sum and selects its standard.
- `tools/gimap_agent.py auto`: a set of module files is analysed once, in a folder named by its scan; `--series`
  takes files that hold one frame each as one series; a source with a part missing is an open item of its
  report. The default sum of a series is now the last fifth of its frames, at most 10, and the last frame alone
  below ten frames (was: the last 10 frames). Run Automatic Analysis in the window sums the same frames.

### Exported text

- Text files are UTF-8 without a byte-order mark. GIMaP's own symbols are written in ASCII (`1/A`, `deg`,
  `2theta`, `alpha_i`, `sigma`, `+/-`); file and frame names and paths are kept as they are. A script should read
  them with `encoding="utf-8"`.
- Curve tables can begin with more `#` lines (a preview note, the calibration file); read all leading `#` lines.
- The GISAXS Methods paragraph says *q_z was calculated in the vacuum approximation, without a refraction
  correction* (particles on a bare substrate need none); the GIWAXS one still names refraction in the film.

### Installation and updating

- **A source folder starts with one double-click.** `Start_GIMaP.bat` in a clone or a Download ZIP of the
  repository sets up a private environment in `.gimap` of the folder at its first start: uv (pinned version,
  checked against its SHA-256), Python 3.10 and the packages of `requirements.txt` (about 2 GB), with a progress
  bar over the steps; 3–20 minutes depending on the
  connection. Later starts are immediate; when an update changes a list of packages, the next start adds what
  is missing. When installing the packages fails (for example for lack of memory), it tries again one package at
  a time. Nothing outside the folder is changed. After the folder is moved, delete `.gimap` (or run
  `tools\setup_source_env.ps1 -Reinstall`). A venv or conda environment you made yourself is never used by it;
  start GIMaP from one with `python main.py`.
- **`Update_GIMaP.bat`** runs `tools\update_source.ps1` (git clones only). The script now says when the list of
  packages changed (`requirements.txt`): nothing to do with `Start_GIMaP.bat`, and
  for an environment you set up yourself it prints the `python -m pip install -r` line for each. In a folder
  without `.git` (a portable version, a Download ZIP) it says what to do instead and changes nothing.
- **The Windows package** comes as one ZIP, or, above 1900 MiB, as parts with an installer,
  `00_Download_and_Install_GIMaP-<version>.bat`, that downloads them, checks each one's SHA-256, joins and
  extracts them (`Install_GIMaP_parts.bat` joins parts you downloaded yourself, without checking them). The release page has
  `SHA256SUMS.txt` with the checksum of every file to download. The package holds `licenses\`: the licence files of
  everything in `runtime\`, with GIMaP's `LICENSE` and `THIRD_PARTY_NOTICES.md`. Its Python environment holds
  Python 3.10 and only the packages of `requirements.txt`.
- **The first start needs little memory.** The preparation of the portable folder (`tools\portable_unpack.py`)
  reads only the files that need it; when it does not succeed, the folder is no longer marked as prepared, GIMaP
  is not started and the window says what to do.
- **A folder path with non-English letters** (such as a localised “Downloads”) stops `Start_GIMaP.bat` with a
  message: Qt cannot load its plugins from such a path. `GIMAP_ALLOW_NON_ASCII=1` skips the check.
- **“No Qt platform plugin could be initialized”** no longer stops GIMaP when `QT_PLUGIN_PATH` points at another
  program's Qt or a Qt plugin path is missing: `main.py` points Qt at the plugins of the PyQt5 it runs with. An
  Anaconda Python that was not activated works too.
- `.bat` and `.cmd` files end their lines with CRLF in every checkout.
- A wheel installation also includes the Sputter analysis package.

### Documentation

- Help documents open as offline reading pages with a fixed, expandable chapter outline, full-text
  section search and a current-section marker. The reader supports English and Chinese, narrow windows,
  light/dark browser appearance and light-colour printing; links between documents still open the named section.
- Formula and command blocks retain their line breaks, indentation and fixed-width alignment, including
  equation numbers. Long lines scroll inside the block. Inline code is preserved in paragraphs, tables and
  links. Previously Qt's HTML export could flatten these blocks into ordinary paragraphs and drop code fonts.
- The **User Manual** is rewritten along the work: a quick start on the public example data, then installation,
  the window, geometry and calibration, Analyze, Fitting, Compare, **Sputter** (chapter 8, a chapter of its own,
  in the order of the page), the tool windows (including SEM Particle Analysis), the AI assistant, Labs, a table
  of every output file, the known limitations in one chapter (13) and troubleshooting (14). The chapters after
  Compare moved up by one. It has screenshots and a Chinese edition, `docs/User_Manual_zh.md`; **Help ▸ User
  Manual** (`F1`) opens the edition of the interface language.
- How GIMaP computes what it shows (formulas, thresholds, error models, their limits) is in a separate
  reference, `docs/Physics_Manual.md` (Chinese: `docs/Physics_Manual_zh.md`), opened by **Help ▸ Physics and
  Methods**. The manual says what to do and what you get, and names the section of the reference where a method
  matters; its last chapter says what GIMaP does not model.
- `THIRD_PARTY_NOTICES.md` (**Help ▸ Third-party Notices**) lists what GIMaP and its Windows package contain
  that is not GIMaP's own work, with the licences. `CITATION.cff` gives the reference to cite (**Help ▸ How to
  Cite GIMaP…**).
- `README.md` is shorter: what GIMaP does, how to install it, a quick start, and where the documents are.

### Fewer small texts on screen

- **Fewer buttons in Analyze and Fitting.** The ψ button left the Analyze command bar: ψ is set in the Geometry step,
  whose line names a roll in use. **Open Curve…** takes several files at once and opens them as a batch, and
  **Import Curves…** moved into its arrow menu (it stays in the **Fitting** menu and the series command bar).
  Results no longer has **Fit Again**: the command bar's button, named after the method, runs it again (User Manual
  4.1, 6.1, 6.2).
- What is needed every time stays on screen: the state
  of each step, results, failures, missing or guessed values, where a value comes from, and what an AI run sends.
  How to use a control, why a default is what it is, and the description of a section are now the tooltip of
  that control or of the section's title (the pointer shows a question mark there). A result is written once per
  screen, not in the step list, the status line and the results box at once.
- A step in the step list keeps its line to one row, cut with “…” when longer; the whole line is its tooltip.
- The value readout under the image is empty while the cursor is not over the image. An idle job shows only
  **IDLE**, without “Ready”.
- Texts that warn are shown as warnings (⚠, warning colour): a fit value at a bound of its range, a curve file
  without σ, the warnings of a solution in Geometry Calibration, guessed values in XRR Series Extractor, the
  flat-field energy in Sputter, and 1D Predict's “the candidates are a starting point”.
- Compare's saved JSON records now hold, for every series, the stages' changes shown in the tooltip of *Odd
  frames and stages of every series* (`stage_details`: from which stage to which, the q that grew and fell most,
  in percent).

### Names and labels

- The model fits of Analyze show **χ²/N** where they showed χ²: Run Automatic Analysis (GISAXS) and its saved report and fit
  table, the model rows of Batch Export, the fit results of Analyze's series, and a solution that Analyze sent to
  Fitting (**Show in Fitting**). χ²/N is the mean squared σ-normalised residual without a degrees-of-freedom
  correction; Fitting's own χ²ᵣ is unchanged. The `chi2` column of the model-table CSV keeps its name, and a `#`
  line says what it holds.
- Run Automatic Analysis (GISAXS) said it chose the fit with the lowest χ². It reports the most probable solution
  of Predict parameters; `report.md`, the fit table's tooltip, `fit_solutions.csv` and the manual say so.
- The orientation factor is spelled **Hermans** f (after P. H. Hermans), not “Herman's”, in the automatic
  analysis, its reports and the manual. The keys of exported records (`herman`, `herman_err`) are unchanged.
- A saved AI report is titled *AI report – `<frame>`*, whichever provider ran it (the footer names the model).
- In the Chinese interface, *paracrystal* is 次晶 (it was 准晶, which means quasicrystal).
- Labs texts and identifiers no longer name where a model or method came from by a person's name: the tooltip of
  Trainset's physical background and the Trainset simulation engine (now `bornagain`; a
  project saved with the former name still loads and is saved under the new one, and form-factor grids cached
  under the former name are still found).

### Fixed

- **A film reflection on the specular axis is not the reflected beam.** In GIWAXS the reflection of edge-on layers
  along the surface normal (the (100) of a lamellar polymer) sits where the reflected beam would; a peak there whose
  ring goes on around the detector no longer gives the incidence angle.
- **Below the critical angle the Methods text says what the beam does.** At αi below the film's αc the refraction
  sentence says that the incident wave is evanescent in the film, with its 1/e intensity depth, and adds no q_z.
- **Smaller fixes of Run Automatic Analysis.** Cancelling the save dialog, or saving elsewhere, leaves no empty
  `gimap_analysis` folder. The αi read from a file name is labelled *File name*, not *Image header*. The report says
  whether the header's αi agrees in words (*the same within the tolerance*, *different (check the log)*, *not
  compared*). The Series ▸ Film line says whether the film came from a CIF or composition or was typed. After a halo
  is chosen in Fit Peaks in a Window the hint asks to find peaks again. A measured f outside −0.5 to 1 says that the
  background subtracted exceeds the ring at some χ.
- **The ratio of two peak areas starts on two peaks.** In a Series map, window A starts on the most prominent peak
  of the mean curve and window B on the next one, each three widths of its peak wide, so the background line under it
  runs beside the peak; before, window A could start between two peaks, or narrower than its peak. A window that
  holds no peak in any frame is said under the plot instead of a conclusion about depth.
- **Batch Export says which angles it used and what it drew.** While the file names give the frames different angles,
  the settings line gives their range instead of the angle of the frame on screen. In the trend figure of a fit
  (`<batch>_window_fits.png` and the others) each series keeps one colour in every panel, and a panel names its series.
- **Smaller fixes in the window.** After a run with a calibration you chose, the Geometry step no longer reads
  *Previous geometry · Run again*. The Geometry step of a SAXS frame gives no αi. Hints no longer show command-line
  options such as `--calibration`, and the progress and notes of the crystal-orientation fit are translated.
- **Clearer in a few places.** The peak table without paths is saved in the export folder, not beside the data. A CIF
  phase shows the lattice letter of its space group under Centring, greyed, and its symmetry text has a line of its
  own. With peaks or oscillations in the Porod range, the next step names the particle fit. **Show** on the message
  after **Copy Methods Text** opens the paragraph copied. **Keep entered αi** no longer marks the results as expired
  when the αi used stays the same. Undo names the *q window of the I(χ) ring*.
- **A value larger than its error is no longer shown as zero.** A nonzero value whose error exceeds it keeps two
  significant digits (`3.0e+2 ± 1.1e+4`, not `0.0e+4`) in every result table and report. In Fitting ▸ Results, a
  Predict value the curve says little about (its 68 % interval spans most of its allowed range) has ⚠ beside its ±,
  and the tooltip gives the interval and what to do next (User Manual 6.2, 12).
- **GIMaP closes cleanly.** Closing it no longer ends, now and then, in a crash report of the system ("quit
  unexpectedly" on macOS).
- **Fixes.** Run Automatic Analysis leaves I(χ) on the ring its report leads with, not the last one fitted; Try on
  This Frame in Batch Export fits the ring on screen; the Series trace window nobody chose is found on the whole map
  when a batch ends; a q typed for the ring in Cuts takes effect without Enter; a calibration given for another
  detector is named in the report also when the search then stops on an unverified one; **Window…** of the Series
  trace is offered for the mean intensity too; the notice that a chosen mode does not suit the frames comes once,
  not for every file of a folder.
- **Linux (from source):** the interface uses Ubuntu's font, Ubuntu Sans (else Liberation Sans or Arimo), where it
  is installed, instead of DejaVu Sans, which is about 13 % wider: the panels fit as on Windows and macOS. A
  calibration file named in the notes in other letter cases (`GEOMETRY.PONI` for `geometry.poni`) is found there
  too, as on Windows and macOS. Also fixed on every system: a wrapped line of Fitting ▸ In-situ series's
  list of frames could lose its last letters at the right edge; Analyze's command bar could misjudge by a pixel or two
  when to use its shorter texts; the value fields of XRR's geometry did not line up when a tag's longest word was
  wider than half the row.
- Analyze said “1 frames imported”; the tooltip of the file name in Analyze's command bar stayed at “reading…”
  after the file was read; the Export step said that everything is written next to the data, although Batch
  Export and saved images go where you choose (each button's tooltip now says where it writes). Sputter asked to
  enter a Sample roll, although an empty roll is used as 0: it now says *0 assumed — please check*.
- **Odd frames** (Analyze ▸ Series, Fitting ▸ In-situ series, Compare): a frame that differs from its neighbours
  in only a few points — such as a few hot detector columns in one frame — is now marked odd ("probably the
  detector"), even when it is too small to show over the whole curve. Before, such a frame could become a stage
  of its own and enter Compare's end state. Two or three such frames in a row, or two at either end of a series,
  are each found; real changes of the sample, however sudden, are still not odd.
- **The unit of q of a curve file.** Single analysis, In-situ series and 1D Predict read a curve file in the unit
  of q its header states. Analyze's `_fit_input.dat` (q in Å⁻¹) used to be read by 1D Predict in its unit
  setting, nm⁻¹ by default, so q was ten times too small; In-situ series read every file in the unit of Single
  analysis' curve. The setting is now **q unit of files without one in their header** and applies only to those
  files (In-situ series takes it at Start). The windows say each file's unit and where it came from; a file whose
  header states both units is neither opened nor fitted. The records (`curve.q_unit_from`, `per_frame.q_unit`,
  `q_unit_from`, `q_units` in `request.json` and `fitting_run_summary.json`) and projects (`unit_setting`) name
  it. A project saved before opens with the unit it saved, unless the file's header states another one: the
  stated unit is then used, and the project's notes say so.
- Analyze, GIWAXS with **Fill gaps from the mirror side**: the error bars came from counting statistics,
  although a filled pixel repeats photons measured on the other side, so σ was too small. They now come from the
  scatter of the pixels, as the manual said — in the curves, the peak fits of Batch Export and the fit-input
  record (`counting_model_valid`). A GISAXS frame, which mirror filling does not change, keeps Poisson σ and
  `counting_model_valid: true`.
- Analyze, GIWAXS: a bin whose pixels all hold 0 counts got σ = 0, which makes a weighted fit (Fitting, the peak
  fits) divide by zero or give that point infinite weight. Such a bin now gets the error of one count,
  σ = √max(Σ, 1)/n, as a line of a GISAXS cut always did (after the intensity corrections: of one count at the
  bin's mean factor). Without intensity corrections every other bin keeps its σ.
- **Export records name the release that wrote them**: `software_version` (for example `GIMaP v0.2.0`) in the
  records of Analyze (`_analysis.json`, the settings file, the series and stages records), Batch Export and Send
  Series to Fitting (`<batch>_batch.json`, and `README.txt` says *Written by GIMaP v…*), Fitting
  (`<curve>_fit.json`, `series_fit.json`), Compare, the XRR Series Extractor, SEM Particle Analysis, 2D Prediction
  and the Format Converter, as Geometry Calibration's export already did. Analyze's records gave only
  `GIMaP Analyze 1`, the name of their format, which they keep as `software`; no other key changed.
- **Format Converter** and **Batch Export ▸ Converted detector frames** wrote every frame as the reader's 32-bit
  float without the reader's mask. A Pilatus CBF (or TIFF) converted to HDF5, TIFF, EDF or NumPy then read back as
  a floating-point frame: its gap codes (−1, −2; about 2·10⁵ pixels of a Pilatus 1M) counted as data in Analyze,
  and the frame was no longer counts; a NeXus frame converted to CBF held 0, a valid count, in the gaps between
  its modules. A frame is now written in the type its file stores, with the gap codes as stored; pixels the
  reader set aside are −1 (NaN in float frames, the largest value in unsigned HDF5 frames), and HDF5 files mark
  every pixel without data in the NeXus `pixel_mask`. A converted frame reads back with the same pixels without
  data, the same values and the same type — except a floating-point frame written as CBF, which holds integers:
  its fractional parts are cut and its negative values read back as gap codes, and the record counts them
  (`negative_data_read_as_gap_codes`, `values_truncated`, `pixels_read_back_without_data`; the Format
  Converter's CBF warning says so). The uint16 choices take their range from the pixels with data and
  write 65535 on the others. Each frame's metadata says what was done (`pixel_values`); the CBF reader now
  records `stored_dtype`.
- Peak fits with a Gaussian or Lorentzian profile no longer fit η (it is exactly 0 or 1): they converge, with
  tens of model evaluations instead of thousands.
- Fitting's AI proposal and 1D Predict found no model when GIMaP was started from another folder than its own
  (`main.py` double-clicked, an IDE, a shortcut): the models, and relative folders in the settings, are now
  looked up in the program folder.
- A Trainset Build simulation with BornAgain 24.1 ended with an access violation (exit code 0xC0000005) in an
  environment installed with pip or uv, such as the one `Start_GIMaP.bat` sets up: the job worker no longer loads
  PyQt5.
- GIMaP could crash after a long session, when memory was cleaned up in the middle of drawing a window.
- macOS: Batch Export with pictures ended the program (worker threads now have a 16 MB stack).
- Send to Compare opened a Compare page that stayed at “Comparing …”.
- Fitting ▸ In-situ series: refilling the results table of a long series froze the window.
- Saved pictures of square or tall frames no longer cut off the y-axis label; the colour bar is as tall as the
  frame.
- Trainset's `.h5` reference image is the detector image, not its pixel mask.
- Fitting: the tooltip of a particle's scale said the form factor is 1 at q = 0; that holds for spheres and
  random cylinders, while a vertical cylinder's is 10⁻⁶·⟨R⁴⟩/4 (R in nm). The tooltip and the manual say so.
- Fitting: a hidden window-wide **Ctrl+Alt+M** debug key is gone; on German and Polish keyboards it caught
  AltGr+M (µ).
- **The automatic calibration search** (Find Calibration Automatically, Run Automatic Analysis,
  `tools/gimap_agent.py`, the AI's `find_calibration_files`) ranked the ready calibration files (`.poni`, GIMaP
  `.json`) by file time alone. In folders copied side by side — the examples of **Help ▸ Example Data**, a
  download, a clone — the times say nothing: the GALAXI GISAXS frame took the LaB₆ `.poni` of the P08 example
  beside it and was analysed as GIWAXS. Calibration files are now ranked by folder first (the frame's folder, its
  subfolders, the parent folder, sibling folders, then further up), then by time. A calibration named in the
  notes still comes first, and the pixel-size and frame-size checks are unchanged; section 1.3 of the manual no
  longer needs the calibration named in the notes.
- Run Automatic Analysis (GISAXS): the decision *beam centre* gave the new column rounded to four significant
  digits but written to 0.01 px (*x 597.10 → 597.30 px (+0.16 px)* while 597.26 px was applied), and
  `report.md`'s symmetry axis said 597.3 px. Both now give the centre applied, to 0.01 px, as the Results tab.
- Compare's save dialogs proposed a bare file name when no series came from a folder (only series sent from
  Analyze), so a table or a picture went to the folder GIMaP was started from. They now start in the home folder;
  a remembered folder that is gone is passed over.
- In a git clone, a model registered by Trainset Build (`modules/generated_<project>/`, whose `module.yaml` holds
  the full path of the weights on this computer) showed as a new file to commit; git now ignores these folders.
- The manual, the README and this changelog named 1D Predict's run folder `AI_Fitting_Output/v5_<date>_<time>/`;
  it is `v5_<date>_<time>_<µs>/` (the microseconds keep two runs started in the same second apart).

Found in development copies of 0.2.0, and fixed before this release (for those who ran one):

- `Start_GIMaP.bat` closed its window at once in a folder whose path holds a “)”, such as
  `gisaxs_gui-main (1)\gisaxs_gui-main` (a ZIP downloaded twice); and it closed silently when PowerShell could not
  start for lack of memory. Both now keep the window open with what to do.
- **Help ▸ User Manual** showed nothing after the first placeholder in angle brackets (from section 5.8 on); every
  such text is now shown as written.
- A link from one Help document to another (the User Manual to a section of Physics and Methods, and back) opened
  the raw Markdown file. It now opens the other document's page at that section.
- The Chinese tooltip of the **Sputter** entry in the sidebar was in English.
- The screenshots of both manuals still showed 0.1.0 (four menus, no Sputter in the sidebar). They are taken again
  with this version, in English and Chinese, on the public example data, the example frames in `TestSAXSdata/` or
  synthetic data, and three are new: the Sputter workspace (chapter 8) and the Analyze and Help menus (section 3.6).
- Frames stored as big-endian floating point (`>f4`, as h5py and fabio report it for HDF5/NeXus and EDF) were read
  like integer counts: their negative values were dropped as detector gap codes, and Analyze gave them Poisson
  errors and the counting-detector dead-pixel test. They now keep their negative values as data, in Analyze, the
  Format Converter and Batch Export.
- Batch Export: the README of a model-fit batch called the chi2 column of `<batch>_model_fits.csv` a reduced chi2.
  It is χ²/N (the mean squared σ-normalised residual, no degrees-of-freedom correction), as the table's header
  and the manual say; the README now says so and no longer promises error columns.
- A Format Converter container read one numbered frame on its own (`/entry/data/image_000003`) with the
  `pixel_mask` row of the first frame; it now takes the frame's own row.
- **File ▸ Fitting Parameters ▸ Load…** (was *Labs Parameters*) also replaces Fitting's model (Single analysis) with the one in the file, which
  the tooltips and section 3.6 of the manual did not say. They now do.
- The README described only the installer of a split package (a package under 1900 MiB is one ZIP), left PyTorch
  out of the first start of a source folder, and said that **Stop** keeps the best values for every Fit method (only
  *Refine* and *Search* do). The agent playbook's MCP example used a developer computer's paths; it now uses
  placeholders.
- The release build packed a folder without `CITATION.cff`, the Physics manuals or new screenshots when git did
  not track them (Help then said "not found" or cited without authors). It now stops, as for program files, and
  also when a conda package of the environment is not from conda-forge (the notices say they all are).
  `SHA256SUMS.txt` of a split package lists the parts and the installers, not the joined ZIP, which is not
  uploaded. The release documents say which licences the licence collector checks (GPL-3.0, LGPL-3.0; other GPL
  and LGPL versions are listed for a check by hand).
- **A tilted detector is no longer passed off as "Status: OK".** GIMaP's geometry is a flat detector perpendicular
  to the beam; the tilt of a `.poni` was folded into the beam centre and the distance and then dropped with only a
  note, so the public Xeuss frame (6.06° tilt), whose |q| is off by up to 6.3 % far from the beam, got "Status:
  OK" and exit code 0. The instrument profile now keeps the tilt, and Analyze compares |q| of the tilted geometry
  with that of the flat geometry made from the same `.poni` on each frame's valid pixels, so the estimate is what
  the tilt alone costs: a beam centre moved afterwards (the GISAXS symmetry axis, a centre set by hand) is no part
  of it (AgBh example: 0.08 %, where the moved centre would read 4.1 %), and the report's lines and `report.json`
  give the same number. Above 1° of tilt or 0.5 % in |q| the automatic analysis (Results
  and `report.md`) lists **Detector tilt** under *Needs attention* with the tilt and the error
  (`tools/gimap_agent.py` exits with 2), and Analyze's status line and Geometry step say it too; below that a
  *Decisions* line gives the error (P08: 0.31°, 0.2 %). `<stem>_analysis.json` records `dropped_tilt_deg`,
  `dropped_rotations_deg` and `flat_detector_q_error_max` / `_rms` in `geometry`, `report.json` in
  `geometry.flat_detector` (Physics and Methods, section 3.7). Its `geometry_convention` now says "kinematic
  (vacuum) grazing-incidence q of a flat detector perpendicular to the beam" instead of "exact".
- `<stem>_analysis.json` did not say when it was written, how σ was computed or how the curves were binned. It now
  has `created` (UTC, ISO 8601), `error_model` (`poisson`, `pixel_scatter` or `scaled_poisson`, as the reduction
  decided) and `binning` (GIWAXS: number, q range and width of the radial bins, the points kept and the merge rule;
  GISAXS: one point per detector column or row); every earlier key is kept.
- A geometry chosen by Run Automatic Analysis or `tools/gimap_agent.py` was saved with the source
  `assistant: <file>`, as if the AI had chosen it; it is now `automatic analysis: <file>` (`assistant:` stays for
  Process with AI, and profiles saved earlier keep their label).
- Run Automatic Analysis, `tools/gimap_agent.py` and the tool `run_standard_pipeline`: an αi typed into Analyze's
  command bar (or set by `set_incidence_angle`) before the run was used by the analysis, yet *Needs attention* said
  "Neither the options, the notes nor an instrument profile give αi, so 0° is used" and the command line exited with
  2. The run now takes that αi (*Decisions*: "from Analyze's command bar") and asks nothing; an αi from the options
  or the notes that differs from it replaces it there, so the αi reported is the αi used.
- GIWAXS automatic analysis: the peak search fits at most 12 candidates, the most prominent, and the report said
  only "12 peak(s)" although more had qualified (on the public P08 frame 115 candidates; fitting all gives 32 peaks,
  among them q = 3.585 Å⁻¹ at SNR 33). *Decisions* now says "N candidate peaks found; the 12 most prominent were
  fitted", the peak search record gives `candidates`, `max_peaks` and `truncated`, and the series hints are titled as
  taken from the fitted peaks only. `tools/gimap_agent.py auto --max-peaks N` and `max_peaks` of `find_peaks` and
  `run_standard_pipeline` fit more (default 12).
- GIWAXS ring orientation: the texture sentence compared |f| with 0.1, although a partly measured random ring does
  not give f = 0. It now compares f with f_iso: "along the surface normal" or "in the sample plane" is named only when
  |f − f_iso| ≥ max(0.1, 3σ_f) (a ring whose I(χ) maximum lies between 20° and 70° is called tilted from that maximum
  alone, without the margin), and a maximum that f contradicts is no longer called an orientation. The sentence "weak
  or no preferred orientation (f = …)" is now "no clear preferred orientation (f − f_iso = …, within ±…)". Every ring
  gives f ± σ_f, f_iso and f − f_iso, and says when leaving out the bins next to the sample horizon (|χ| ≥ 85°)
  changes f − f_iso by more than 0.01 and 3σ_f, and whether the verdict would change; *Decisions* names the texture
  rule and those rings. On the public P08 frame the ring at 1.989 Å⁻¹ is now "oriented along the surface normal"
  (f − f_iso = +0.105) and all three rings are named, with shifts of 17–27 σ_f.
- GIWAXS automatic analysis: a peak within 1.5 widths of the end of the data (flag `at_edge`, shape possibly cut off)
  counted as reliable. It could be one of "the strongest reliable peaks" analysed as a ring, get a Scherrer size and
  complete a series hint, while the Results tab called it "at the end of the data: check" and `report.md` printed the
  raw flag. It is now left out of the rings, the sizes and the series hints (*Decisions*: "not analysed: … (at the
  end of the data)"), the peak table says "at the end of the data: check" (and "overlaps a neighbouring peak",
  "narrower than 3 bins …" for the other flags), the summary marks it `*` and the Results tab does not count it as
  reliable. A ring with fewer than 10 χ bins gave coverage 0 and the unmeasured range 0–90°; they are now those of
  the bins it has.
- GIWAXS and GISAXS reports: numbers were rounded twice or to a precision of their own. A Scherrer size of 29.348 nm
  was 29.35 in the record and "≥ 29.4" in the table, next to "L ≥ 29.3 nm" in the steps: the record now keeps the
  printed values unrounded and each is rounded once. f had fewer decimals than its σ_f ("f = 0.139 ± 0.0027"), the
  note on f_iso read "would give f = -0.00", and a ring line left f_iso out when it was within 0.005 of 0: f, f_iso
  and f − f_iso now have the decimals of σ_f and a Unicode minus, and every ring line gives f_iso. The beam centre was shown as
  "(545.458310126973, 1826.94747674757) px" in the Results tab and "(545.5, 1827)" in `report.md`; both now give it
  to 0.01 px, like the cuts (the `report.json` blocks keep four significant figures). Table columns had varying decimals ("1.9" next to "1.900", "R 8.6 nm" next to
  "R 9.44"); each column now has one. The peak search record said `bins` for the number of I(q) points searched: it
  is now `points`, with the reduction's `radial_bins`.
- Analyze Export: the frame's `<stem>_analysis.json` listed the curves in `files` but not the
  `<stem>_fit_input.dat` written by the same export; it lists every file now.
- The GIWAXS report did not say what its numbers are. *Decisions* now always says that q is kinematic (no refraction
  correction), with the q_z shift of up to about k·sin αi that refraction can cause near or below the film's critical
  angle (0.0119 Å⁻¹ on the public P08 frame), and that the uncertainties are statistical only, from Poisson counting
  statistics or — for floating-point, background-subtracted and mirror-filled frames — the pixel scatter, without
  the geometry. Fit details said the peaks were "weighted by the Poisson error of each bin" also when the errors were
  the pixel scatter; it now names the error model, which `get_status` gives as `error_model`. The GISAXS report
  said nothing of the kind either: its *Decisions* now say the same in their own words — refraction mostly shifts
  q_z, that of the Yoneda band most, by an amount of the order of k·sin αi (0.0379 Å⁻¹ on the public GALAXI frame),
  while q_y and 2π/q* barely change — and that the σ of the cuts, by which χ²/N is normalised, are statistical only;
  the intervals of R, h and D are the posterior of Predict parameters given those σ.
- GISAXS automatic analysis: 2π/q* of a peak or shoulder of the horizontal cut was reported as the in-plane
  spacing D, although a form factor or the beam tail makes a shoulder too (on BornAgain simulations of the GALAXI
  model, 73.9 nm for a true 53.6 nm, and a shoulder at 60.6 nm without any interference). Every report, table
  header, *Decisions* line, command-line summary and AI tool description now calls it *a length scale, not
  necessarily the particle spacing; check it with a model fit* (report section **Length scale 2π/q\***, decision
  `length scale`, batch column `2π/q* (nm)`); the numbers and the record keys (`spacing`, `distance_nm`) are
  unchanged. The model question names the solutions whose D is within 15 % of 2π/q*, no longer "the observed
  spacing".
- GISAXS automatic analysis: the solution reported was the first-ranked one even with a value at a search bound
  (on the public GALAXI frame a random cylinder with D at its 500 nm bound), and nothing said so. The fit now names
  each value that ended on a bound (`at_bounds`), and when the reported (most probable) solution has one, *Needs
  attention* says so. The amplitudes, the background and the beam-tail amplitude are solved non-negative and are not
  counted: one at 0 is a *fit caveat* of the *Decisions* (*background BG at 0, the non-negativity limit*). The fit
  table of the Results tab marks a value at a bound ⚠, names them by rank under the table (*1: D at its upper bound,
  …*) and selects the reported solution; `report.md`
  marks it *(chosen)* and gives the values at a bound in the note column, `fit_solutions.csv` has `at_bounds` and
  `chosen` columns, the fit record `chosen`, and `fit_curve.csv` the reported solution's curve (Physics and Methods,
  section 8.5).
- GISAXS automatic analysis: *Needs attention* gave D = 48.4 nm where the fit table said 48.3 nm, from the tool's
  answer rounded to four significant digits and rounded again. Every number is now formatted once from the fit
  record.
- GISAXS automatic analysis: a reported fit far from its curve passed without a word (the public AgBh SAXS frame,
  Bragg rings of a calibrant, gave a sphere with χ²/N = 472). A converged reported solution with χ²/N above 10 — the
  limit of Fitting's poor fits — is now a point to check (**Fit**, exit code 2): its R and D are not measurements.

### New known limitations

Chapter 13 of the manual is the complete list for this version. These are the ones added since 0.1.0: the
limitations of the new features, and ones found or written down since. The limitations listed for 0.1.0 still
hold.

- **Sputter reads folders of CBF frames only.** For NeXus series use Analyze's Series map and Fitting's In-situ
  series.
- **Sputter draws and reports no metal inside a polymer film**: the model has none; for Cu on polymer films two forms
  were tested and the data did not resolve either (Ag not tested). GISAXS here cannot tell: use a depth-resolved
  measurement.
- **Sputter can still miss the thickness fringes of a continuous film on a polymer** (horizontal stripes along the
  exit angle) where the joint solution does not take a dense film, and always in mode Quick. Take the film thickness
  from the fringes (the report does) and read the model's base layer there as its closest description.
- **Sputter keeps every result folder**, and the frames its analysis package read (`sputter_client/`), in the user
  data folder unless you chose another place; nothing removes them, and **File ▸ Save Project** holds its parameters
  and result-folder reference.
- **NeXus/HDF5 files not written by the Lambda server are now read as stored**: a geometry or mask made on such a
  file with 0.1.0 no longer fits it. Check the beam centre and masks; calibrate again if needed.
- **An instrument profile is matched by detector name and frame size only**, and a `.poni` or `.json`
  calibration is applied without checking its pixel size or frame size; this adds to 0.1.0's limitation of the
  automatic search, which can find the calibration of another experiment. Check the distance in **Geometry**.
- **Auto Detect of Geometry Calibration compares silver behenate, LaB₆, CeO₂ and a LaB₆ + CeO₂ mixture only.** Si,
  Au, corundum (Al₂O₃) and Cr₂O₃ are fitted when you choose them: the 111 line of Si lies 0.4 % from a line of CeO₂,
  close enough for the wrong standard to match equally well.
- **Analyze's normalisation divides the frame after the background and dark frame are subtracted** in the frame's
  own units. **Auto** beside the background's **Scale** takes the ratio of the exposure times or monitors of each
  frame; the sample's **Dark scale** is typed. Transmission and thickness are typed, not measured.
- **XRR intensities are raw**: no monitor normalisation, footprint, background or resolution correction, and no
  θ offset. Angle units and signed-integer gap codes are checked before extraction.
- **Format Converter does not read EDF** (use Batch Export ▸ Converted detector frames), and its uint16 modes
  mark pixels without data only in HDF5: in a TIFF or CBF such a pixel holds 65535 and reads back as a valid
  value.
- **SEM sizes depend on the segmentation**, and the default StarDist weights are trained on cell nuclei, not
  SEM. The scale is never read from the image.
- **2D Prediction: a fit can be wrong without a warning.** In simulated tests 2 of 12 fits on cellulose films with a
  start close to the truth ended at a wrong state, and 2 of 8 on silicon, all below the 10 % limit (*Physics and
  Methods* 13.4). An interval can be far too narrow for a water film below about 1 nm and for the median radius and
  width of a broad size distribution. Use frames at several angles and compare neighbouring states, the residual and other solutions. It
  also needs the dry film as measured: 200 nm and 70 % are assumed without it (the page says so), and a wrong film
  makes wrong values without a warning.
- **2D Prediction models gold spheres only and has been checked with simulated data only**, not against an independent
  measurement. Rods, wires and stacked layers are not in the model; the gold amounts are relative while the
  intensity scale is not calibrated. It reads folders of CBF, EDF and TIFF frames, not NeXus/HDF5 series.
- **2D Prediction comes without a trained network**: the first fit of a run searches and takes longer.

- **Predict parameters knows Fitting's model only** (for example, a known substrate with four-term DWBA or
  an unknown substrate with a fitted effective reflection coefficient). It was checked on simulated curves of an independent model and on
  BornAgain simulations, not on measured curves of known particles; physics outside the model can give a
  composition a probability it does not deserve. Judge every solution by its residuals.
- **The model fit of the automatic analysis chooses the particles from the curve alone** (Predict parameters among
  one or two populations of spheres and upright cylinders). On the public GALAXI frame of Ag spheres the earlier first-level fit reported two
  upright cylinders. 2π/q* is a length scale, not the particle spacing: on BornAgain simulations it was within 10 % of
  the true distance in 1 of 10 cuts with interference. Choose the model from what you know of the sample and confirm
  it in Fitting.
- Cancel/Stop records a request immediately but cannot forcibly interrupt a directory scan or single-file read.
  Unfinished Compare imports are discarded, or a Fitting frame is not fitted, when the active read returns.
- Older Analyze and Fitting records may lack a reproduction recipe.
  Sputter, 1D Predict, AI and CLI records now identify the software version; Predict parameters uses a fixed seed.

- **API keys saved without an OS credential store** are kept in plain text in the user data folder
  (`claude_api_key.txt`, `assistant_provider_keys.json`). On a shared computer, use the provider's
  environment variable or **Remove** the saved key after use.
- **Powder rings leave rot3 undetermined and constrain the detector tilt weakly at SAXS distances.** Use a
  wide-angle standard for rot1 and rot2, and check rot3 against a GISAXS ridge and the horizon in **Geometry ▸
  Check rot3**: a small |q| error does not guarantee accurate χ, qy/qz or directional cuts.
- **Run Automatic Analysis (GIWAXS) fits at most 12 candidate peaks**; the window has no setting for more. Use
  `tools/gimap_agent.py auto --max-peaks N`, or `find_peaks` with `max_peaks`, for the full list.
- **The GIWAXS and GISAXS q are kinematic unless the film's critical angle is given** (**Corrections ▸ Refraction
  in the film, αc**, off by default): near or below it a peak's q_z can be off by up to about k·sin αi (in GISAXS
  the Yoneda band's most, by an amount of that order). No ± or σ of the report contains it or the uncertainty of the
  geometry.
- **Hermans f leaves out the pixels below a minimum exit angle** (twice the film's critical angle, else twice αi)
  and corrects the film's absorption near the horizon only when its optical constants or CIF are given; f weighs
  the bins next to the horizon most, and the report says when f depends on them.

### Updating from 0.1.0

- **Instrument profiles made from a tilted `.poni`** are read with the tilt in their geometry: results of such
  frames change (|q| by up to 6.3 % on the Xeuss example, less near the beam).
- **What is kept.** Settings, instrument profiles, recent files, the model of Fitting and saved API keys are in
  the user data folder (`%APPDATA%\GIMaP` on Windows, or the folder `GIMAP_HOME` names), as in 0.1.0, so the new
  version finds them. Projects (`.gimap`) of 0.1.0 open.
- **Portable version:** extract the new package into a new folder (manual, section 2.4) and delete the old one
  when you no longer need it; `Update_GIMaP.bat` cannot update a portable folder.
- **Source checkout:** double-click `Update_GIMaP.bat`, or run `powershell -ExecutionPolicy Bypass -File
  tools\update_source.ps1`. `requirements.txt` gained `hdf5plugin`. With `Start_GIMaP.bat` there is nothing to do;
  in an environment you set up yourself, run `python -m pip install -r requirements.txt`.
- **2D Prediction no longer runs TensorFlow modules** (see above). The modules that came with 0.1.0 are removed
  from `modules/`. In a source checkout, a module you edited (0.1.0 wrote the folder of an imported model into its
  `module.yaml`) is an edit of yours: the update script says so, and when it does not fit the new version, the edit
  waits in the stash and the script ends with exit code 2. When it was your only edit, delete that copy with
  `git stash drop`.
- **The sidebar has a page more**: Sputter is `Ctrl+5`, and 2D Prediction moved to `Ctrl+6`.
- **Results that can differ from those of 0.1.0** (each is described above):
  - Fitting's curves of large or broadly distributed particles at high q (the size and orientation averages now
    converge), and its spacing disorder, now σnn/D = √(2π)·σD/D. New particles have sizes by number.
  - 1D Predict on Analyze's `_fit_input.dat`: 0.1.0 read q ten times too small. Run such fits again.
  - GIWAXS curves with **Fill gaps from the mirror side**: the error bars come from the scatter of the pixels
    (those of 0.1.0 were too small), and so do the errors of fits made on them.
  - NeXus/HDF5 frames not written by the Lambda server are no longer transposed and flipped.
  - A series is cut where the frame on screen is, unless *Find the cut again in every frame* is on.
  - The automatic analysis of a series sums the last fifth of its frames (at most 10) instead of the last 10.
  - Stages and odd frames: a frame that differs in only a few points is odd, not a stage.
  - Frames converted by the Format Converter or Batch Export keep their stored type and gap codes.
- **Scripts that read GIMaP's exports**: text files are UTF-8 without a byte-order mark and use ASCII symbols
  (*Exported text*); Send Series to Fitting writes into `<name>_fitting/`; 2D Prediction writes `run.jsonl` and
  `states.csv` instead of its earlier exports.

## 0.1.0 — 2026-10-13 (pre-release)

The first version since 0.0.2 (2026-07-16). Most of the program is new. The detector work, the
fitting and the comparison of series each have their own workspace, three pages of 0.0.2 are gone
(see *Removed and replaced*), and the settings moved out of the program folder (see *Updating from
0.0.2*).

### Analyze (new workspace)

- One workspace for GISAXS and GIWAXS. Open CBF, TIFF, EDF or NeXus frames or a whole folder
  (multi-module NeXus series are stitched) and the reduced curves appear without further clicks.
  The steps on the left — Data, Geometry, Mask & corrections, Cuts, Results, Export — each show
  their state and one line of what they found.
- **Geometry** is kept as an *instrument profile* of the detector (matched by detector name and
  frame size), so it is set once: **Find Calibration Automatically**, **Enter Geometry** or
  **Calibrate…**. q is exact for grazing incidence, in Å⁻¹; the beam centre is the direct beam.
  A frame whose detector reaches beyond 2θ = 20° is reduced as GIWAXS, otherwise as GISAXS; the
  mode can be forced.
- **Masks and corrections**: detector gaps, and isolated hot and dead pixels found in every frame,
  are left out automatically (the step and the export record say how many); rectangles and
  polygons drawn on the image, mask files, a gap guard, a valid intensity range, a background
  frame, and for GIWAXS filling gaps from the mirror side. The GIWAXS intensity corrections (solid
  angle, polarisation, film absorption) are off by default; when on, the errors are propagated and
  the record says what was applied.
- **Cuts**: GISAXS — the horizontal cut at the Yoneda band and the vertical cut at the beam-centre
  column. GIWAXS — I(q), in-plane and out-of-plane sectors, I(χ) of a ring, the q map and the cake;
  your own cuts by clicking a peak (**Ring**, **Sector**, **Spot**), by typing centre ± half width,
  or by drawing on the cake; cut sets can be saved and loaded.
- **Sources** shows on the image where every curve comes from. Curves with a signed x can be shown
  as both halves, one half, or folded onto |x|.
- **Series**: **Build Map** reduces every frame of a list, a folder or a multi-frame NeXus file and
  shows a curve as a map against frame and q, with the curve of a frame, the intensity or a peak
  (position, FWHM, area, height) in a q window against frame, and export of the map and the tables.
- **Batch Export**: one dialog from raw frames to a folder — tables per curve, per-frame curves,
  the input for Fitting, q maps and cakes (CSV, TXT or DAT), pictures (PNG, TIFF, SVG, PDF),
  converted detector frames (TIFF, EDF, NumPy, HDF5) and optional fitting of every frame. Several
  frames are reduced at once in low-priority processes (Gentle / Balanced / Fast), with progress,
  **Pause** and **Stop**; the folder gets a `README.txt` and a JSON record of the settings.
- **Export**: every curve file is written with a `<name>_analysis.json` record (source, geometry,
  corrections, pixels left out); the set-up of Analyze can be saved to a settings file and loaded
  for the next data (**Save Settings…** / **Load Settings…**).
- **Undo / Redo** of every change of the set-up, colour limits that stay where you put them
  (**Levels**), a switch for every kind of mark on the images (**Marks**), and box zoom on every
  image and plot.
- **Send to Fitting** opens the horizontal cut in Fitting; **Send Series to Fitting…** exports every
  frame and opens the series there.

### Fitting (new page)

- Four steps — **Curve → Model → Fit → Results** — laid out like Analyze, with the curve, the
  model, its terms and the residuals on the right.
- **Model**: one card per particle (sphere, random cylinder, vertical cylinder) with an optional
  distance D, a background and a resolution peak; every value can be fitted or fixed and has a
  range. Size spreads are relative everywhere (σR/R, σh/h, σD/D).
- **Fit**: one button, four methods — **Refine the current values**, **Search the ranges, then
  refine**, **Find the particle shape (no AI)** and **AI proposal (1D Predict)** — with progress
  and **Stop** (the best values so far are kept).
- **Results**: χ²ᵣ, every value ± its 1σ error, and warnings when a value stopped at a bound, when
  values are strongly correlated or when χ²ᵣ is well above 1. **Save** writes the data and fit
  (CSV with a JSON record), the plot and the model.
- Points can be left out of the fit by clicking them on the plot (**Exclude**); the model has
  **Undo / Redo**; the fitting range is dragged on the plot.
- **In-situ series**: every curve of a folder fitted with the model of Single analysis, each frame
  starting from the previous result or from the same model, with **Pause** and **Stop**, a table
  and a trend plot of every value with its error, and new curves picked up while a measurement
  runs (**Watch for new curves**).
- Fitting works in nm⁻¹ and says so; the curve files Analyze writes (`<name>_fit_input.dat`) are in
  Å⁻¹ and carry where the curve came from.

### Compare and stages (new, replaces Classification)

- **Stages**: once a Series map is built, Analyze marks where the curves change course (stages)
  and which frames do not belong (odd frames), says what grows or falls between stages, and can
  leave the odd frames out of Batch Export. Fitting's In-situ series uses the same stages.
- **Compare**: several series or samples side by side — from Analyze's Series map, a folder of
  curve files, or curve files — with how far each has changed, their paths through the main
  changes, their end states, groups of similar series and a table of how different they are.
  Tables and plots can be saved. No labels and no AI are needed.

### Automatic analysis and AI (new)

- **Run Automatic Analysis** needs no AI. GIWAXS: geometry, the last frames of a series summed,
  peaks with positions, widths and their errors, in-plane against out-of-plane, the orientation of
  the strongest reliable rings and crystallite sizes. GISAXS: the horizontal cut at the Yoneda
  band, the beam-centre column from the symmetry of the cut, the halves, the in-plane distance
  2π/q* and a numerical fit of I(qy). Every default decision is listed with its reason, questions
  only you can answer become fields, and the result can be saved as a report.
- **Process with AI…** / **Ask AI…** (optional): an AI works on the open frame with the same tools
  while you watch. Its changes to the set-up come back as cards to preview, apply or undo, and
  follow-up questions can be asked. It runs on your Claude plan through a local Claude Code (no
  API key), on the Claude API, or on another provider with an OpenAI-compatible API (DeepSeek,
  Qwen, OpenAI, a local model …).

### Tools (new windows in the Tools menu)

- **Geometry Calibration**: beam centre and detector distance from an image of a standard (NXS,
  CBF, TIFF or EDF), with the fitted rings drawn over the image, manual refinement, and export and
  import of the result. **Apply** saves the geometry as the instrument profile Analyze uses. The
  window shows and accepts the beam centre in the same pixel coordinates as Analyze (the centre of
  the first pixel is at 0.5), so a centre can be compared or copied between the two as it is. The
  exported record names the GIMaP version that wrote it.
- **Format Converter**: NXS, CBF and TIFF frames to TIFF, CBF, HDF5 or NumPy, with frame selection,
  a preview and a report; **Convert Current File…** starts it with the file shown.
- **XRR Series Extractor**: an XRR curve from a detector angle series (NXS modules or CBF files),
  with a CSV and a JSON record of every value that determines qz. The window shows and accepts
  the direct-beam centre in the pixel coordinates of Analyze and Geometry Calibration; the
  exported CSV and JSON record count pixel centres from 0 (0.5 px lower), and the record says so
  (`center_convention`).
- **1D Predict — Fit Many Curves…**: the experimental neural model for a list of curve files. It
  replaces the AI-assisted fitting of 0.0.2; each run writes its own folder
  `AI_Fitting_Output/v5_<date>_<time>_<µs>/`. The model and its trained weights come with the portable
  version and with the Git repository, so 1D Predict also runs from a source checkout.
- **Settings**: appearance, defaults of Analyze, the user data folder and the AI set-up.

### Labs

- **2D Prediction** (was *GIMaP Predict*): a three-step page — import data, import model, predict.
  A prediction runs in the background and can be stopped; results are exported with a JSON record
  of the module, the model and the preprocessing. Input is CBF only.
- **Trainset Build** (was not implemented in 0.0.2): five steps from the design of a simulated
  GISAXS data set to a local run and its results. Submission to the Maxwell cluster is disabled.

### Interface

- A **Start** page: drop data or open it, pick a recent file, or choose what you want to know.
- **Projects** (`.gimap`): File ▸ Save Project keeps a sample as it was left — Analyze, Fitting,
  the In-situ series and Compare — and reopens it; data are referenced by path.
- Detector frames, folders and projects can be dropped anywhere on the window; curve files on the
  Fitting page.
- English or Chinese (View ▸ Language), a light and a dark theme, adjustable font size; the
  interface follows the display scaling of Windows.
- The recent data are remembered, and the set-up of the last session is offered (never applied
  without asking).
- Long jobs show progress and can be stopped; closing GIMaP while something runs asks first.
- An unexpected error no longer closes the program: a window says what happened and the error is
  written to `logs/errors.log` in the user data folder.
- Help ▸ User Manual (`F1`) opens the manual in your browser.

### Command line and agents (new)

- `tools/gimap_agent.py auto <frames> --notes "…" --out <folder>` runs the automatic analysis
  (GIWAXS or GISAXS) without the window and writes a report with every decision and its reason;
  the exit code says whether something needs an answer (`2`) or a frame failed (`1`).
- `status`, `find-calibration`, `tools` and `call` run single tools; `mcp` serves them to agents
  such as Codex or Claude Code. Nothing is written next to the data.
- `docs/agents/giwaxs-playbook.md` and `gisaxs-playbook.md` say what the automatic procedure
  decides by default and where that may not fit a question.
- `tools/eval_giwaxs_agent.py` checks the automatic procedure (`baseline`) or an agent's written
  report (`report`) against a GIWAXS case: a JSON file you write for a measurement you know well.
  Cases are read from `docs/agents/eval/local/`, a folder Git ignores, so a case on your own data
  stays on your computer; the repository ships none. Reports saved by Windows tools are read
  (UTF-8 with a byte order mark, UTF-16). When there is no case, or a case or a report cannot be
  used — another encoding, an empty report, a malformed case — the tool says why in one sentence
  and ends with exit code `2`.

### Removed and replaced

| In 0.0.2 | In 0.1.0 |
|---|---|
| Cut & Fitting page | **Analyze** for the detector image, the geometry and the cut; **Fitting** for the curve |
| WAXS / GIWAXS page | Analyze, GIWAXS mode |
| Classification page | Stages in Analyze ▸ Series, and **Compare** |
| AI-assisted fitting, results in `AI_Fitting_Output/current_prediction` | 1D Predict, results in `AI_Fitting_Output/v5_<date>_<time>_<µs>/` |
| GIMaP Predict page | Labs ▸ 2D Prediction |

The packages `umap-learn`, `scikit-learn` and `tqdm` are no longer needed. `pyqtgraph` is new and
required; `anthropic` and `openai` (Process with AI) and `psutil` (Batch Export) are new and optional.

### Fixed before the release

These were found while 0.1.0 was checked; they matter to those who ran a development copy.

- A geometry saved after the beam centre had been moved — typed in the geometry dialog,
  calibrated, or found automatically — is now the one that is used. Before, the centre set
  earlier in the session silently stayed in force.
- Opening a project replaces what Fitting holds as well: a project without a Fitting curve or an
  In-situ series no longer keeps those of the previous sample, and Save Project no longer writes
  them into the opened project.
- Run Automatic Analysis with no frame open now says “Open a frame first.” instead of leaving a
  warning on the first frame opened afterwards.
- A plain confirmation note of one page no longer stays over the buttons of the page you switch
  to; warnings and notes with a button stay.
- Geometry Calibration showed the beam centre half a pixel lower in x and y than Analyze showed
  for the same profile. Both now use the same pixel coordinates. The geometry that is saved did
  not change: profiles saved before are still right. An exported calibration file keeps its
  numbers too (its centres count pixel centres from 0) and now says which convention they use.
- Geometry Calibration no longer fills **Estimated distance** with a distance nobody measured.
  Before, a new installation put the built-in 2000 mm into the field when an image was opened,
  and the search prefers solutions near that value: on a silver behenate image taken at about
  1630 mm, with silver behenate chosen, a solution near 1830 mm came first. Now the field is
  filled only with the distance the image file states, or else with the distance of a
  calibration applied before; with neither it shows *Optional* and the search gets no estimate.
  A distance the field cannot show (more than 100 m) is no longer turned into 100000.00 mm.
  Settings carried over from an earlier copy can lack the record of their last **Apply**: the
  field then shows *Optional* until **Apply** is pressed once in this version.
- XRR Series Extractor showed and took the direct-beam centre half a pixel lower in x and y than
  Analyze and Geometry Calibration (it counted pixel centres from 0). Its centre fields, **Pick
  direct-beam center**, the marks on the preview and the ROI x / ROI y columns now use the pixel
  coordinates of the other two, so a centre is copied between the three as it is. A centre you
  typed by hand in an earlier copy is typed 0.5 px larger in x and y now to name the same point;
  the centre taken from the last calibration needs nothing. A centre picked with the mouse is
  now the point clicked: before, the extraction used a point half a pixel to the right of and
  below it, which mattered for a ROI of one or a few pixels. The exported CSV and JSON record
  keep their numbers (pixel centres counted from 0); the record now says which convention they
  use.
- Fitting starts a new user with a neutral model. Before, a source checkout started with the
  values left by an earlier fit.
- A vertical cylinder taken over from a solution selected in the 1D Predict window is saved with
  its own values. Before, `model_parameters.json` in the user data folder — and a file written
  with **File ▸ Labs Parameters ▸ Save As…** — kept the radius and distance that were there and
  gained a second block named `vertical cylinder`. The Fitting pages showed the right values,
  and spheres and random cylinders were saved correctly. A file with the extra block still
  loads: `vertical_cylinder` is the block that is used, and the extra one leaves the file the
  next time a value of a vertical cylinder is saved.
- 1D Predict runs from a source checkout: the trained weights are in the Git repository now.
- Automatic analysis and the command line use a calibration the notes name by its file name
  alone (`calibration LaB6_take2.poni`): the file of that name in the folder of the frame, or in
  a folder the notes name. Before, only a full path counted as named, and such a file was left
  to the automatic search, which could prefer the calibration of a neighbouring data set.

### Known limitations

- **Fitting did not read `.csv` curves** (0.2.0 reads them), although Analyze exports its curves as CSV. Use
  **Send to Fitting**, or open the `<name>_fit_input.dat` that Analyze writes; `.dat` and `.txt`
  files with columns `q I [σ]` open too.
- **Geometry Calibration** ranked a wrong solution first on the public silver behenate frame. This affected
  **Auto Detect** with an empty distance field and a run with the standard selected and a 2000 mm estimate.
  Version 0.2.0 resolves both cases on this frame (User Manual 4.3).
- **Trainset Build (Labs) is not fully translated**: in the Chinese interface many texts of its
  steps are still English. 2D Prediction has a few such texts too.
- After the interface language is switched in the middle of a session, a few texts keep the old
  language until the next run or restart (for example the outcome line of a finished automatic
  analysis).
- **A calibration found by the automatic search may belong to another experiment.** The search
  looks in the folders around the frame, up to three levels up, and ranks ready calibration
  files by how close in time they were written to the frame. In a folder that was copied or
  downloaded in one go the file times say nothing. The report names the file it used and where
  it was found; check that it is the calibration of your measurement, or name it in the notes or
  give it yourself.
- **XRR Series Extractor can place a beam centre from a NeXus file header wrongly.** It takes the
  two numbers of the header as column and row of the frame it shows, without the turn (transpose
  and flip) the frame gets when it is loaded; Analyze applies that turn to the same header. Such a
  centre is marked *from file*, and it replaces the centre of the last calibration. Check on the
  preview that the cross lies on the direct beam, or use **Pick direct-beam center**. CBF series
  are not affected: their headers are not used for the centre.
- Quitting GIMaP during a Batch Export keeps the files of the frames already done, but the batch
  tables, `README.txt` and the JSON record of the batch are not written. **Stop** writes them.
- 1D Predict writes its run folders into the folder GIMaP was started from (for the portable
  version, the program folder); they are not removed automatically.
- Windows is the platform GIMaP is developed and tested on. TensorFlow runs on the CPU; a GPU
  set-up is not configured.

### Updating from 0.0.2

- From 0.1.0 on, the settings, the instrument profiles, the recent files and the fitting model
  parameters are kept in one user data folder outside the program (`%APPDATA%\GIMaP` on Windows),
  so later updates keep them.
- Settings found in the program's own `config/` folder (a source checkout updated in place) are
  imported once and left untouched. A new portable folder starts with the defaults: the settings
  of a portable 0.0.2 are not carried over.
- Geometry is now an instrument profile in Analyze: calibrate or enter it once for each detector.
- When you run from source, install the requirements again (`python -m pip install -r
  requirements.txt`): the list of packages changed.

**Updating a source checkout.** The history of `main` on GitHub was rewritten on 2026-10-13. A
clone last updated before that day can hold commits that are no longer on GitHub; `git pull`
then stops with an error or tries to merge the old history with the new one. Do not merge, and do not
push from such a clone. Move it to the new `main` instead:

- Once, for a checkout that does not have the script yet: `git fetch origin`, then
  `git reset --hard origin/main` (with `main` checked out). This discards your edits of tracked
  files, and commits you made yourself are no longer on the branch: run `git stash` (edits) or
  `git branch my-work` (commits) first if you want to keep them, and do not merge or push that
  branch afterwards. Files Git does not track (data, results) and your settings in
  `%APPDATA%\GIMaP` stay; only a file of your own at a place where the new version has one — such
  as weight files of 1D Predict copied in by hand — is replaced by the file of the new version.
  One edit you did not make yourself is `config/model_parameters.json`, where 0.0.2 kept the
  model of Fitting: do not bring it back with `git stash pop`, which would put conflict markers
  into the file (`README.md` says what to do instead).
- Then, and from now on: `powershell -ExecutionPolicy Bypass -File tools\update_source.ps1`, run
  in the folder of the checkout. Run it once right after the two commands: on Windows they leave
  some model files of 1D Predict with the line endings of the older checkout, and 1D Predict
  does not start until the script has written them again. For later updates the script keeps the
  state you had as a branch `backup/…` when the history was rewritten, puts your edits of
  tracked files aside and back on top of the new version, leaves files Git does not track alone,
  and says what it did and how to go back; `-DryRun` only reports. `README.md` has the details.
- This update downloads more than earlier ones: the weights of 1D Predict (about 56 MB) are part
  of the repository now.
