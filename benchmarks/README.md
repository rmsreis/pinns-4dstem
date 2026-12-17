# Isolated corrected pilot

Run with the existing pinns Python environment from the repository root:

```sh
/opt/anaconda3/envs/pinns/bin/python benchmarks/strain_pilot.py --self-test
/opt/anaconda3/envs/pinns/bin/python benchmarks/strain_pilot.py --out outputs/NEW-UNIQUE-RUN --device mps
/opt/anaconda3/envs/pinns/bin/python benchmarks/summarize_pilot.py outputs/NEW-UNIQUE-RUN
```

The default is a data-only pilot at 1%, 5%, and 10% acquisition with one mask/initialization seed. Existing output directories are rejected. The physical modes require an explicit `--shear tensor` or `--shear engineering`, chosen from verified export metadata, not test error. The current experimental data convention has not been established.

This pilot supports uniform collocation for compatibility-only and combined physics. Adaptive refinement, matched-compute controls, repeated masks, conventional baselines, and uncertainty variants remain future benchmark work; no state-of-the-art claim follows from this pilot. See `submission-mam/RERUN-PLAN.md`.

Physical derivatives account for rectangular spatial lengths and output normalization. Stress residuals are normalized by E/(1-nu²). Analytic tests use CPU float64 and cover both conventions. Input arrays and source are hashed; exact splits, fitting-only normalization, histories, best checkpoints, predictions, and metrics are saved. Use unacquired-pixel error as the pilot endpoint. Noisy dense data are reference measurements, not noise-free ground truth.
