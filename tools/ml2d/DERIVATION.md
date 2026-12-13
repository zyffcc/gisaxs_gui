# A 2D network for in situ spray GISAXS at ALS 7.3.3: the derivation

Status: draft of 2026-11-27, written before any code of `tools/ml2d/`. Every choice below is either derived here,
taken from a conclusion of an earlier project (named), or marked **open**. Nothing in this file comes from measured
data of a sample.

**Implemented and checked (2026-11-27).**

| Part | Code | Check |
|---|---|---|
| Optics at 10 keV (§3) | `physics/optics.py` | GIMaP's and the Sputter package's tables agree for Au, Si (0.5 %) |
| Parratt fields (§4.2) | `physics/stack.py` | Fresnel, Airy, continuity of E and E′, energy: 10⁻¹⁵ (`tests/test_ml2d_physics.py`) |
| Form factors, complex q (§5) | `physics/shapes.py` | 2J₁(x)/x and Φ(x) against SciPy: 5 × 10⁻⁶, 7 × 10⁻¹⁴ |
| Four-channel DWBA (§4.4) | `physics/dwba.py`, `physics/ensembles.py` | BornAgain 24, 8 cases (spheres on Si, on and in CNF at 0.1° and 0.4°, rods at 0° and 30°, a 3 µm Ag wire): median deviation 1–3 × 10⁻³ (`checks/`) |
| Long-wire limit (5.2) | `ensembles.wires` | dense orientation average of 5 µm cylinders: within 1 % at 5 of 6 points, 3.7 % at one |
| Interference functions (§5.4) | `ensembles.py` | the Sputter package's paracrystal and hard discs: 10⁻¹⁶, 3 × 10⁻⁶ |
| Family "spheres" (§7: A, B) | `families.py` (loop reference), `render.py` (vectorised, differentiable) | equal to 10⁻¹⁵, gradients equal to finite differences to 4 × 10⁻⁷ |
| Family "spheres", version 2 | + a share c of the surface particles in mass-fractal clusters (§5.4: c, d_f, ξ), wider size widths, the horizon (α_f ≲ 0.03°) masked in training | a first fit to a measured spray frame: clusters lowered the misfit clearly, stacked particles and a wider exit-angle smear did not; 20 parameters on CNF, 15 on Si |
| Family "spheres", version 3 | version 2 with wider boxes: small-population width to 0.5, the large population from 8 nm (was 18) with width to 0.5, exit-angle smear to 0.05° | fits to the ends of the cycles of a measured spray run: with the version-2 boxes the large population sat at its lower edge (and on some cycles the size width and the smear at theirs); with these boxes the fits stay inside, with a second, larger population (aggregates). The misfit barely changes: the reason is that the training boxes must hold the measured states |
| Family "spheres", version 4 | version 3 with the sizes and the positions of version 4: log-normal radii cut at ±3 widths on 25 nodes (x = −3, −2.75, …, 3 in ln(R/R̄)/s, normal-density weights, trapezoidal) instead of 7 Gauss–Hermite nodes; a sphere's water weight σ((h_w − 2R̄)/1 nm) σ((h_w − 2R)/1 nm), so a sphere the water film does not cover is on top of it; a sphere in the CNF film between R below its surface and R above its bottom, radius by radius (`physics/ensembles.size_nodes`, `depth_nodes`) | the intensity of a wide distribution comes from its large spheres (∝ R⁶ at small q): with 7 nodes the mean was off by 24 % at s = 0.4 and 33 % at s = 0.5; denser nodes over the whole Gaussian took the fields of a layer far outside it (water and CNF channels growing by orders of magnitude). The vectorised renderer equals the loop reference to 10⁻¹², GIMaP's numpy model the renderer to 10⁻⁷ (`tests/data/spray_model_reference.json`) |
| Fisher bounds (§8) | `fisher.py` | result below |
| Shards, network, training, evaluation | `simulate.py`, `network.py`, `train.py`, `evaluate.py`, `maxwell/` | end-to-end on CPU; shards on Maxwell GPUs (0.3 s per state and four angles on a V100) |
| Refinement (§7, Output) | `refine.py` | in test |
| Whole pixels per cell (§2) | `train.py` (`Batches.coverage`, `inputs_of`): for the drawn distance a cell holds ⌊a⌋ or ⌈a⌉ pixels (a = its area in q over a pixel's), so cells narrower than a pixel (|q_y| ≲ 0.07 nm⁻¹ at 3.5 m) hold one pixel or none, as on a detector; the input is the logref less the log of the cell's pixels over its ideal share, which is the third channel | GIMaP's `prepare` gives the same input to 2 × 10⁻⁵; GIMaP's q maps put every pixel of a 7.3.3-like Pilatus 2M in the same cell as the training tools |
| Network for GIMaP (no PyTorch) | `release.py` (`best.pt` → `.npz` + record with SHA-256); GIMaP's `features/prediction/domain/spray/network.py` | equal to the PyTorch network to 6 × 10⁻⁸ (relative); 0.13 s for one frame, 0.4 s for four on a desktop CPU |

Convention found while checking: a water film of even 0.1 nm moves the reflected wave enough to change |A|² by a few
per cent at interference minima, so the water film is always in the stack (at least 0.1 nm, adsorbed water) and
particles are blended between "in the film" and "on top" with σ((h_w − 2R̄)/1 nm) — no switch anywhere in the model
(version 4: times σ((h_w − 2R)/1 nm) radius by radius, so no sphere is taken in a film that does not cover it).
BornAgain 24 places a particle with its bottom on the *bottom* interface of its layer (found by comparison;
`checks/bornagain_cases.py` says how).

## 0. Why the old network cannot be used

The 2D network that GIMaP's 2D Prediction runs (Zhai et al., Photon Science 2026) maps a 256 × 256 crop of one P03
Pilatus geometry (λ = 0.1045 nm, α_i = 0.4°, distance 2565 mm, a fixed crop of a fixed beam centre) to a 30 × 30
distribution of spheroid radius and height, trained on BornAgain patterns of Au spheroids on bare Si; a second network
gives a structure factor (D, σ, Debye–Waller) on the same crop. At 7.3.3 every one of these is different:

| | old network | 7.3.3 spray campaign |
|---|---|---|
| energy, detector, crop | 11.87 keV, one P03 crop in pixels | 10 keV, Pilatus 2M at an unknown distance and beam centre |
| incidence | 0.4° only | 0.1°, 0.25°, 0.4°, 0.6° (below and above the critical angles) |
| substrate | bare Si, its scattering in the model | Si, or a 200 nm cellulose nanofibril (CNF) film on Si |
| objects | spheroids on the surface | Au spheres (10, 50 nm), Au rods (⌀10 × 50 nm) and Ag nanowires lying in plane; particles on and in the porous CNF |
| process | static | 0.2 s spray pulses of an aqueous dispersion, 15 s drying, 20 pulses; wet film, swelling, aggregation |
| frames | long exposures | 10–100 ms during spraying, 1 s while drying |

So the geometry representation, the optics, the objects, the substrate and the noise level all change; only the
idea — a network trained on simulated patterns, refined by the forward model — stays.

## 1. Conclusions taken from earlier projects

From the Sputter project (`iampred`; Physics and Methods 12.4, the component library):

1. **The substrate is not modelled; the measured pre-state is.** The frames before the first pulse at the same angle
   and position give the bare rate I_pre; the model changes it only by what the deposit changes in the fields.
2. **An energy- and distance-free image grid.** The frame is read on cells of exit wavevector k_{z,f} = k₀ sin α_f and
   q_y, the network is told k₀ and k₀ sin α_i, and parts of the grid are cut away at random during training (other
   distances, detector sizes, beamstops).
3. **Poisson deviance with a model-error floor** f = 5 % per cell (eq. 12.3 there) is the distance between model and
   counts.
4. **The network proposes; the forward model decides.** Reported values come from refinement with the forward model,
   never from the network alone.
5. **A component enters only by the library's rule**: candidate written down → switch off by default → compared with
   BornAgain → tested on reference scans with criteria fixed before the runs → in use only in a family whose network
   was trained with it.
6. Depth inside a polymer film was not resolved above the critical angles: only exit angles below the film's
   critical angle carry depth information, and they are shaped as much by the top layer's optics.

From the Paper C network study (GISAXS_Bayes_Prior, 68 networks on Maxwell) and the feasibility report:

7. **Input:** log counts, minus each frame's exposure offset, minus the mean training pattern ("logref").
8. **Loss:** Gaussian likelihood with a diagonal covariance (amortised posterior). Not mean-squared error (it drops the
   weakest parameter); full covariance over-reports widths at long exposure.
9. **Training length matters more than size:** 120k–360k steps at peak learning rate 3 × 10⁻⁴, gradient clipping,
   non-finite steps skipped, best validation checkpoint kept; ~2.5–5 M parameters are enough.
10. **Data:** fresh Poisson noise at every step, exposure log-uniform over four decades; more distinct noise-free
    patterns while the train–validation loss gap is several nats (P = 10 needed > 15 000 patterns).
11. **Convolutional stem** for parameters read from fringe positions (sizes); ViT patches lose them.
12. **Check against the Cramér–Rao bound:** photon efficiency η and floor f_net on simulated frames; the network is good
    enough when f_net ≪ the forward model's error on real data (≈ 5–10 %).
13. **The bare frame on the same intensity scale is worth more than a hundred deposit photons** for the substrate; the
    substrate is not an additive component (cross terms ~100 % at low q_y); the specular rod's position must be known
    to a fraction of a pixel or the columns next to it left out.

## 2. Geometry and the input grid

Beam along x, z normal to the surface, y in the surface across the beam. k₀ = 2π/λ; at 10 keV λ = 0.123984 nm and
k₀ = 50.677 nm⁻¹. For an exit direction (α_f, 2θ_f):

    q_x = k₀ (cos α_f cos 2θ_f − cos α_i),  q_y = k₀ cos α_f sin 2θ_f,  k_{z,f} = k₀ sin α_f,  k_{z,i} = k₀ sin α_i   (2.1)

Detector pixels are mapped with GIMaP's pixel convention (`shared/geometry/conventions.py`, pixel centres at j + 0.5,
i + 0.5) and the calibrated distance, beam centre and α_i of the frame. **Cells:** both detector halves separately
(±q_y), |q_y| on 128 logarithmic cells from 0.02 to 2.5 nm⁻¹ per half (2π/q from 2.5 µm to 2.5 nm), k_{z,f} on 96 cells
from 0 to 1.6 nm⁻¹ (α_f to 1.8°), 0.004 nm⁻¹ wide below 0.25 nm⁻¹ (the critical exit angles of CNF, water and Si lie
at k_z = 0.09–0.16 nm⁻¹) and logarithmic above. A cell holds the counts Y and the exposure E (valid pixels × seconds);
the model is a rate μ per pixel and second, compared as m = μE. Cells without valid pixels have E = 0 and are masked.
Columns within max(0.02 nm⁻¹, 3 px) of the specular rod are left out (conclusion 13).

Why q_x is kept: for long wires the selection rule of section 5.3 is set by q·u = q_x cos φ + q_y sin φ; q_x ≈
−k₀[(α_f² − α_i²) + (2θ_f)²]/2 is second order but is kept exactly in the form factors (q_∥ = (q_x, q_y)).

## 3. Optics at 10 keV

δ = r_e λ² n f₁/(2π), β = r_e λ² n f₂/(2π) with the tabulated f₁, f₂ (GIMaP `shared/xray_scattering`; Ag from the
Sputter package's table, which passes its self-test). α_c = √(2δ). Intensity 1/e depth z_e = 1/(2 Im k_z),
k_z = k₀ √(sin²α − 2δ + 2iβ):

| material (density g/cm³) | δ | β | α_c (°) | z_e at α = 0.1° / 0.25° / 0.4° / 0.6° (nm) |
|---|---|---|---|---|
| Au (19.32) | 2.97e-5 | 2.09e-6 | 0.442 | 1 / 2 / 3 / 34 |
| Ag (10.49) | 1.90e-5 | 1.18e-6 | 0.353 | 2 / 2 / 28 / 71 |
| Si (2.329) | 4.89e-6 | 7.4e-8 | 0.179 | 4 / 406 / 833 / 1334 |
| SiO₂ (2.20) | 4.60e-6 | 3.9e-8 | 0.174 | 4 / 796 / 1596 / 2544 |
| cellulose, dense (1.50) | 3.31e-6 | 5.4e-9 | 0.147 | 5 / 6400 / 11800 / 18500 |
| CNF film, 30 % pores (1.05) | 2.32e-6 | 3.8e-9 | 0.123 | 8 / 9900 / 17300 / 26700 |
| CNF film, 50 % pores (0.75) | 1.66e-6 | 2.7e-9 | 0.104 | 19 / 14500 / 24600 / 37600 |
| water (0.997) | 2.31e-6 | 4.8e-9 | 0.123 | 8 / 7700 / 13500 / 20900 |

Consequences, derived from the table:

- **0.1° is below every critical angle** (just below that of a 50 %-porous CNF film): the field reaches only 5–20 nm
  into CNF or water. It sees the top of the film, and the depth it sees changes by a factor 2–4 with the film's
  porosity and water content. δ_CNF is therefore a parameter of every frame on CNF, fixed by the CNF's own Yoneda band
  in the bare frame (conclusion 1, 13), not a constant.
- **0.25°, 0.4°, 0.6° are above the critical angles of CNF, water and Si**: the incident field reaches the whole
  200 nm film and the Si below. Depth inside the film is then seen only by exit angles below α_c(CNF) (conclusion 6)
  and by the phases of the four DWBA channels.
- **0.4° is just below α_c(Au) = 0.44°.** Once the deposit forms a dense Au layer its effective optics are no longer a
  small perturbation: the deposit enters the layer stack (section 4.3), as the Sputter project found for sputtered Au
  (feasibility report: the bare-Si reference fails once the deposit changes the optics).

## 4. Layer stack, fields and the DWBA

### 4.1 Stack

From the top: vacuum | [water film h_w, wet stage] | [deposit effective layer, section 4.3] | [CNF film t_f, δ_f]
| SiO₂ (1–2 nm) | Si. Sharp interfaces in the fields (as in iampred); roughness enters as diffuse scattering
(section 6), not as Névot–Croce factors.

### 4.2 Fields (Parratt)

In layer j, k_{z,j}(α) = k₀ √(sin²α − 2δ_j + 2iβ_j), Im ≥ 0. Parratt's recursion from the substrate up gives the
reflected and transmitted amplitudes R_j(α), T_j(α) at the top of each layer (T₀ = 1 in vacuum); the total field at a
height z inside layer j (z_j the top of layer j, z ≤ z_j) is

    E_j(α, z) = T_j(α) e^{−i k_{z,j} (z − z_j)} + R_j(α) e^{+i k_{z,j} (z − z_j)}.                    (4.1)

The exit field uses the same functions at α_f (reciprocity).

### 4.3 The deposit in the stack

A deposit of volume per area h (nm of compact metal) occupying a layer of thickness t_d (≈ the mean particle
height) has the effective decrement δ_d = (h/t_d) δ_M + (1 − h/t_d) δ_host (Maxwell-Garnett to first order; host =
vacuum, water or CNF). It changes R and T of the whole stack, so the bare frame is multiplied by the field ratio
(section 6.1) and the particles scatter in the changed fields. At low coverage it is a small correction; near
α_c(Au) it is not (section 3).

### 4.4 DWBA of a particle at height z₀

For a particle with Born form factor F(q_∥, q_z) (origin at its centre) in layer j at height z₀, the scattered
amplitude is the sum of four channels (incident down/up × exit down/up):

    A = Σ_{a,b ∈ ±} c_a(α_i, z₀) c_b(α_f, z₀) F(q_∥, a k_{z,j}(α_i) + b k_{z,j}(α_f)) Δ(δ_p − δ_j)      (4.2)

with c_+ = T_j e^{−i k_z (z₀−z_j)}, c_− = R_j e^{+i k_z (z₀−z_j)} at the respective angle, q_z taken with the layer's
complex k_z (iampred's q_z-corrected channels, which passed the comparison with BornAgain on porous TiO₂), and the
contrast δ_p − δ_j of the particle against its host (vacuum on top, water when wet, CNF inside the film).
For a particle on the bare surface (layer 0 = vacuum) this is the usual four-term DWBA with T = 1, R = r(α).

### 4.5 Depth distribution

Particles that infiltrate the CNF are distributed in height with density p(z): a share s₀ on the top surface and
1 − s₀ inside, p_in(z) ∝ exp((z − z_f)/ℓ) for z_f − t_f ≤ z ≤ z_f (penetration length ℓ). Different depths add
incoherently (positions uncorrelated in z):

    I = ∫ dz p(z) ⟨|A(z)|²⟩_size,shape · S(q_∥)                                                     (4.3)

evaluated on 8 Gauss–Legendre nodes in the film plus the surface node. The infiltration questions of the proposal
are (s₀, ℓ); section 8 states what each incidence angle can resolve.

## 5. Objects (the component library of this campaign)

Each component: object, construction, parameters with bounds. Status of all: *candidate* (rule 5 of section 1).

### 5.1 Spheres (Au, nominal diameters 10 and 50 nm)

F(q) = V Φ(qR), Φ(x) = 3(sin x − x cos x)/x³, q = |q| with the channel's complex q_z. Radii log-normal around R̄
with width s (number weighted); two populations (small, large) for the mixtures, each with its amount h_k.
Bounds: R̄_small 2–9 nm, R̄_large 15–35 nm, s 0.03–0.3, h_k 0–20 nm (compact Au per area).
Mixtures: local monodisperse approximation (segregated domains) or decoupling (mixed); the choice is a switch, both
are candidates (an earlier spray study found the decoupling approximation biased for dense layers).

### 5.2 Rods (Au, ⌀10 × 50 nm, lying)

A cylinder of radius a and length L with in-plane axis u = (cos φ, sin φ, 0):

    F(q) = π a² L · [2 J₁(q_⊥ a)/(q_⊥ a)] · sinc(q_u L/2),   q_u = q·u,  q_⊥² = q_∥² + q_z² − q_u²       (5.1)

averaged over a and L (log-normal, width s) and over the in-plane orientation density p(φ) (von Mises about ψ with
concentration κ; ψ is the spray direction relative to the beam). With q_∥ almost along y (q_x ≈ −q_y²/(2k₀)),
q_u ≈ q_∥ sin(φ − φ_q + π/2): only rods within Δφ ≈ 2π/(q_∥ L) of the beam direction contribute at q_∥ ≫ 2π/L
(0.13 nm⁻¹ for L = 50 nm), while all orientations contribute at q_∥ ≲ 2π/L. **The q_∥ dependence therefore carries
p(φ) smoothed to an angular resolution 2π/(q_∥ L) about the beam direction, and only its even part** (both detector
halves select φ ≈ 0 to first order in q_∥/k₀; the ±q_y halves are equal whatever ψ is).
Bounds: a 3–8 nm, L 30–80 nm, s 0.05–0.3, κ 0–20, h_rod 0–20 nm.

### 5.3 Nanowires (Ag, lying, length ≫ 2π/q_min)

For L → ∞, sinc²(q_u L/2) → (2π/L) δ(q_u), and the orientation average of (5.1) becomes

    ⟨|F|²⟩_φ = (π a²)² L · 2π [2J₁(q a)/(q a)]² · [p(φ*) + p(φ* + π)] / q_∥,   φ* ≈ 0 (along the beam)   (5.2)

per wire, q = |q| in the channel. With h_w = n π a² L the wires' volume per area, the intensity is
∝ h_w · π a² · 2π p₂(0) · [2J₁(qa)/(qa)]²/q_∥, p₂(0) = p(0) + p(π). **A single pattern measures the product
h_w p₂(0) — the amount times the density of wires along the beam — and the diameter, not the amount and the
orientation separately.** For an isotropic deposit p₂(0) = 1/π and the amount follows. Orientation needs either the
amount from elsewhere (spray dose, a rod/sphere internal standard, the end-of-run AFM) or frames at another sample
azimuth (**open**: whether the setup can rotate the sample about its normal).
Bounds: a 10–40 nm (diameter 20–80 nm), s 0.05–0.2, log of h_w p₂(0).

### 5.4 Interference

- Dilute deposit (first pulses): S = 1.
- Local order: 2D paracrystal of spacing D and disorder ω = σ_D/D (as iampred), or 2D hard discs (Percus–Yevick) of
  coverage c; switch.
- Aggregates from drying: mass-fractal clusters of building block R̄, fractal dimension d_f 1.5–2.8 and cluster size
  ξ 50–2000 nm (Teixeira's S(q)); share of particles in clusters.
- Wires: no positional interference (S = 1); wire bundles are an **open** component.

### 5.5 The wet stage

During a pulse and the first seconds of drying a water film h_w,film (0–2000 nm, decaying) covers the deposit: it
enters the stack (section 4.1) and the particles' contrast becomes δ_p − δ_water. The CNF swells (t_f and δ_f change,
pores fill with water: δ_f moves towards δ_water). These are nuisance parameters of every frame with a time prior
from the pulse schedule (section 9).

## 6. What is not a particle

### 6.1 The bare frame (substrate, CNF, beam path)

Following conclusion 1, the network and the refinement get the bare frame I_pre at the same angle (summed reference
frames before the first pulse). A deposit frame is

    μ = c_fac · g(q) · I_pre + Σ_components I_k + B                                                 (6.1)

with g = |T_dep(α_i)|² |T_dep(α_f)|² / (|T_bare(α_i)|² |T_bare(α_f)|²) the field ratio of the stack with and without the
deposit layer and wet film (sections 4.3, 5.5), c_fac the beam-profile ratio (1 unless measured), and B the share of
the bare rate the deposit does not change (beam path). There is no fluorescence term at 10 keV: Au L₃ lies at
11.92 keV and Ag K at 25.5 keV, and the Ag L lines (≈ 3 keV) that 10 keV does excite fall below the Pilatus energy
threshold (half the beam energy by default). The CNF scattering and the substrate roughness are in I_pre as measured.

### 6.2 Simulated bare frames for training

No 7.3.3 CNF frame exists yet, so training needs a simulated I_pre: the CNF film as a porous two-phase medium
(Debye–Bueche, correlation length a_c 2–50 nm) plus fibril cross-sections (cylinders of radius 1.5–3 nm, random in
plane) in the DWBA of the film, roughness diffuse scattering of its top and of the Si interface
(C(q) = A ξ²/(1 + q²ξ²)^{1+H} times the field products), and the beam-path background measured below the horizon in
a real frame (power law in distance from the direct beam, as in the Bayes-prior report). When cycle 1 records bare
CNF frames, they replace or augment these (the proposal's "establish the CNF background contribution").

### 6.3 Detector and noise

Counts Y ~ Poisson(μ E T_frame), the frame exposure T log-uniform over 10 ms–10 s (conclusion 10); an overall
intensity scale (flux × solid angle × efficiency) is a nuisance removed by the logref input and refitted in the
refinement; exit-angle smear σ_α (Gaussian, 0–0.05°) for beam divergence, footprint and pixel size; Pilatus 2M
module gaps and the beamstop masked; random rectangular cut-aways of the grid (conclusion 2).

## 7. The network

**Families.** One network per sprayed system, as in iampred: (A) Au spheres on Si, (B) Au spheres on CNF (one size
and the 1:1 mixture), (C) Au spheres + rods on CNF, (D) Ag nanowires on CNF, (E) Au/Ag composites. The experiment
knows what was sprayed; a family has 8–16 parameters, not the union of all.

**Input.** For the frame to analyse: logref of its rate on the grid of section 2 (conclusion 7), the logref of the
bare frame at the same angle, and the mask; and, for depth (section 8), the latest frame at each other angle with its
own bare frame. Metadata: k₀, k₀ sin α_i of each frame, exposure, the time since the last pulse. Architecture: a
convolutional stem and residual stages (ResNet/ConvNeXt, 3–5 M parameters; conclusion 11) per frame, and
cross-attention from the analysed frame's tokens to the other frames' tokens and the metadata (the proposal's
cross-attention; a single-frame network is the ablation).

**Output.** A diagonal Gaussian over the family's parameters in a bounded, transformed space (logit of the box
position; conclusion 8), and for families with a discrete choice (LMA or DA, paracrystal or hard discs) a categorical
head. Reported values come from the refinement (conclusion 4).

**Training.** Noise-free component images are simulated in shards (like `tools/ml1d`); every batch draws the
amounts, the background share, the exposure, the Poisson counts and the cut-aways anew, so the number of distinct
patterns is the number of shards' parameter points (≥ 3000 per parameter, i.e. 30k–50k per family, more while the
train–validation gap is several nats; conclusion 10). 120k–360k steps, AdamW, peak learning rate 3 × 10⁻⁴,
gradient clipping, non-finite steps skipped, best validation checkpoint (conclusion 9).

**Checks.** η and f_net per parameter against the Cramér–Rao bound of the forward model (conclusion 12); 90 %
interval coverage on held-out simulations (the proposal's criterion); the refinement's deviance on simulations with a
5 % model error.

## 8. Identifiability before training

Before the first network is trained, the Fisher information of every family is computed with the differentiable
forward model at the four incidence angles, single frames and angle sets, at the expected counts of 10 ms, 100 ms and
1 s frames. It answers, per parameter: is it resolved by one frame, by the angle set, or not at all; which products
(like h_w p₂(0) of section 5.3) are identifiable instead; and it fixes the outputs of each family. Expected from the
derivation, to be checked: sizes and amounts from one frame; (s₀, ℓ) of the depth distribution only from frames at
0.1° and ≥ 0.25° together with δ_CNF from the bare frame; orientation of wires only as h_w p₂(0); rods' κ from the
q_∥ dependence about the beam direction.

**Result for family B (spheres on CNF; `fisher.py`, 2026-11-27).** 10⁶ counts per frame, f = 5 %, each parameter
profiled over the 16 others, at three deposit stages (0.02, 0.3 and 3 nm of Au with 10 %, 35 % and 50 % inside the
film). Errors as a share of each parameter's prior range:

- With the four angles together every parameter is resolved: sizes, widths, spacing and disorder to ≤ 0.7 %, the
  amounts to ≤ 0.07 %, the surface share to ≤ 0.2 %, the penetration length ℓ to 0.4–2.2 % (log range).
- **0.1° alone is the weakest frame**, not the most depth-sensitive one: in the evanescent wave the deposit signal is
  small; the surface share is 1.4–11 % and ℓ 1.4–63 % (unresolved early); the beam-path share is not separable.
- **0.25° carries the most depth information of the single angles** (ℓ 1.1–5.6 %): above every film's α_c the
  direct and reflected channels interfere differently at each depth. The expectation of the first paragraph (depth
  from 0.1°) is therefore replaced by: depth from 0.25° and from the angle set.
- The penetration length is the hardest quantity early on (when little has infiltrated): 63 % from 0.1°, 2.2 % from
  all four angles.
These are bounds for a model that is right to 5 % per cell; a systematic model error can shift values by more than
these widths (Paper C's coupling-model warning).

**The amounts need an absolute intensity scale.** The numbers above assumed the counts' absolute scale known. The bare
frame is measured in counts and the deposit computed in cross-section units, so one instrument constant κ stands
between them; with κ free (or one unknown constant for the whole experiment — the same, since the bare frame's own
factor and beam share are free anyway; or a free scale per frame), the amounts h are fixed only through what the
deposit does to the optics (the field ratio g, the Au inside the film). At 10⁶ counts per frame, four angles:

| state | h with the scale known | h with κ unknown | h at 0.4° alone, κ unknown |
|---|---|---|---|
| early (0.02 nm Au) | 0.6 % | ≈ 70 % (a factor 2) | not determined (300 %) |
| middle (0.3 nm) | 0.3 % | 3.4 % | 8.8 % |
| late (3 nm) | 0.2 % | 1.3 % | 4.6 % |

Sizes, size widths, spacing, the surface share and the penetration length do not change (to three digits). So the
early amounts — the first pulses, where the kinetics start — need an absolute intensity calibration at the beamline
(a direct-beam frame through calibrated attenuators with the monitor, or a glassy-carbon standard at the sample
position), or the spray dose (concentration × volume per pulse) as a known amount; without either, early amounts are
relative (h κ), later ones absolute through the optics (**open**: what 7.3.3 can provide). With the continuous water
film (§ Status) the film's solid share is correlated with a thin water film's thickness (both set the top layer's
optics): 10–30 % of its range in every mode.

## 9. Time

Frames of one run are not independent: the deposit only grows with the pulses (amounts non-decreasing between
pulses), the water film rises at a pulse and decays during drying. The first networks analyse one time point (with
the latest frame at each angle); a joint fit over the run with these constraints follows the network, as in iampred's
joint fit (section 12.1 there). A temporal network (the proposal's preceding frames) is a later family, trained on
simulated trajectories.

## 10. Open points (need the user, the beamline or data)

- 7.3.3 geometry and files: distance, beam centre, the side-file fields (Chenhui's example files); until then the grid
  of section 2 is geometry-free and training cut-aways cover 1.5–4.5 m.
- Spray direction relative to the beam (ψ of 5.2) and whether the sample can be rotated about its normal (5.3).
- Ag nanowire diameter and length of the batch; the rods' aspect ratio of the batch; the CNF porosity.
- Whether an internal standard (a known amount) is available for the wires' amount–orientation product.
- Absolute intensity calibration at 7.3.3 (attenuated direct beam with the monitor, or glassy carbon): without it the
  amounts of the first pulses are known only up to one instrument constant (§8).
- **Bare frames at the measuring spot.** Eq. 6.1 needs, at every incidence angle, frames of the substrate at the spot
  the beam will see during spraying, taken before the first pulse (static, long enough). A frame of another spot or
  another sample cannot stand in for it.
- **The model against measured spray frames** (fits to the ends of every cycle of an unpublished spray run, kept out of
  the repository; the frames were taken at another energy and angle than 7.3.3's, so they test the model family, not
  the network): mass-fractal clusters (version 2) are needed in every cycle and clearly lower the model error beyond
  counting noise, but it stays well above the 5 % floor, also in the cells where the deposit dominates. Open:
  - With more deposit the fitted particles grow and the clusters open up: in late cycles the small population reaches
    its upper radius and d_f its lower edge (version 3 keeps those edges; the next version should move them).
  - The residual map shows a ring around the specular spot, at about the neighbour distance of touching particles.
    Candidate "s3dc" (3D aggregates: each DWBA channel's structure factor at √(q_∥² + (w q_z,ch)²), channel-weighted;
    w = 0 is the family; `render.py`) was fitted from the family's solutions: the fits set w to nearly zero and the
    misfit did not change — **not adopted**. The ring is not that kind of 3D order; next candidates: the form factor of
    non-spherical aggregates or a wider size distribution of the second population, and a contact peak in the
    clusters' structure factor (the Teixeira function has none).
  - The modelled bare Si (no bare frame at the measuring spot in that run) carries a large part of the misfit where
    the substrate dominates — another reason for measured bare frames.
- **The floored deviance is a local distance.** It costs at most 2/f² per cell where the model lies far above the
  counts, so far from a fit it rewards overshooting; `refine.py` starts with least squares in ln(counts + 1).
