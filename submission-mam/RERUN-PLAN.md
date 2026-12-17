# Corrected benchmark plan — November 2, 2026

Purpose: establish whether corrected physical priors improve sparse strain reconstruction under a reproducible, fair evaluation. Retain the submitted arXiv results as the historical benchmark; do not overwrite them or claim that a rerun alone establishes state-of-the-art performance.

## Inputs and decisions

The three strain arrays are all finite 180 × 400 float64 arrays; their hashes are recorded in `review-2026-11-02/rerun-data-audit.json`. They match the transferred data. Do not substitute `strainmap_data.npy`: it is a differently shaped legacy array containing nonfinite/extreme values.

Required before interpreting a physical benchmark: confirm from the original strain-export code whether the third channel is tensor shear epsilon_xy or engineering shear gamma_xy = 2 epsilon_xy. Resolve this consistently in Hooke's law, compatibility, orientation, and diagnostics. Array values alone cannot determine that convention. Confirm spatial calibration and axis orientation as well. If the convention cannot be recovered, label convention-sensitivity runs explicitly; do not select the convention by whichever gives a better test score.

The current sandbox reports CPU only (PyTorch 2.5.1, Python 3.10.15); this does not establish the Mac's hardware capabilities outside this environment. Choose local pilot or GPU execution before launching the complete study. No full training has been launched.

## Corrections and analytical checks before training

1. Represent the three physical strain components; derive principal orientation from them rather than fit it as an independent measurement. Do not call principal orientation lattice rotation.
2. Restore component units before computing physics residuals. Estimate data normalization only from retained fitting observations, not the full reference image or validation/test pixels.
3. Use physical coordinate derivatives with the correct x/y length factors for the rectangular scan. Do not treat independently normalized axes as equal physical lengths.
4. Use the confirmed shear convention consistently: tensor shear implies sigma_xy = 2 mu epsilon_xy and the compatibility cross term −2 d_xy epsilon_xy. Engineering shear implies sigma_xy = mu gamma_xy and cross term −d_xy gamma_xy.
5. Check gradients on analytic constant, affine, quadratic, and compatible displacement-derived fields; include a non-square coordinate domain and unequal output scales. Compare autograd with closed-form residuals. Apply identical diagnostic operators to every reconstruction method.
6. For adaptive collocation, record the number of actual refinement events and points. Include a uniform/random-growth control with matched collocation evaluations so increased compute is not mistaken for a refinement benefit.
7. Log best-validation epoch, final epoch, frozen normalization constants, ramp weights, and checkpoint restoration. Early stopping may validly prevent refinement; report that outcome instead of forcing a favorable result.

## Pilot before committing the full budget

Use 1%, 5%, and 10% sampling on one fixed acquired mask per fraction. Compare an equal-capacity data-only coordinate network, compatibility-only penalty, equilibrium-plus-compatibility with uniform points, and the same loss with adaptive refinement. Include simple interpolation as a sanity baseline.

Evaluate validation error and residuals; inspect reconstructed maps for collapse and oversmoothing. Tune architecture/physics weights only with validation observations from the acquired set, keeping an equal tuning budget across methods. Do not choose hyperparameters using unobserved reference pixels. Freeze the protocol before the final benchmark and estimate runtime from the pilot.

## Repeated-mask benchmark

Start with the six published fractions (1%, 5%, 10%, 25%, 50%, 75%), five independent acquisition-mask seeds, and three optimization seeds per neural method. Four neural methods would require 360 fits before additional controls or uncertainty variants. This is a proposed starting design, not a power calculation; increase repetitions if uncertainty is too large for the claimed differences.

Use the same acquired masks and fitting/validation splits across methods. Keep the acquired/validation/gradient-fitting counts separate. Treat mask realization as the primary paired replicate and optimization seeds as nested replicates; do not count all seeds as independent acquisitions. Report paired differences and uncertainty intervals across masks.

Primary endpoint: error at unacquired pixels for each of the three strain components, with clear units. Secondary endpoints: full-grid error, common-operator mechanical residuals, training/inference time and compute budget. A noisy dense reference is a reference measurement, not noise-free ground truth. Include spatial-block holdouts as a separate robustness experiment if claiming transfer across gaps.

Compare against the original compressed-sensing and Gaussian-process implementations with documented parameter selection and the same observation sets. Disclose any GP subsampling cap; either provide equal-data scalable comparisons or label capped runs transparently. Review current task-specific literature before calling the comparator set complete or using a state-of-the-art claim.

Run uncertainty variants only after validating the deterministic pipeline. Measure held-out calibration/coverage as well as error correlation. Adaptive-acquisition benefits require a separate simulated acquisition experiment or prospective measurement; post hoc uncertainty maps do not demonstrate dose reduction.

## Evidence stronger than another run of the same map

An independent experimental specimen or acquisition would support generalization. Analytic/synthetic fields with known displacement, physical residuals, and controlled noise help separate model correctness from specimen-specific bias, but do not replace independent experimental validation. Preserve negative results: a data-only model may outperform a mismatched isotropic prior, especially at high sampling fractions.

## Artifacts and manuscript update

Use a new run directory, never the existing `outputs/sota_adaptive-2/`. Save exact source revision, full configuration, environment/package versions, device, data hashes, masks/splits, seeds, training histories, best checkpoints, physical units, and per-run metrics. Produce tables and publication figures from these saved artifacts rather than hand-entered values. Store a machine-readable run index and regenerate the manuscript numbers from it.

After results are frozen: update the arXiv-to-journal changes summary, replace every affected table/figure/caption, resolve missing supplementary figures, and assess whether claims should be strengthened or narrowed. Improved methodological validity is the objective; higher numerical scores are not guaranteed.
