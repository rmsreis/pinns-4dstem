# Comparison with arXiv:2608.01601v1

Source: https://arxiv.org/src/2608.01601v1 downloaded 2026-11-01. Public preprint: https://arxiv.org/abs/2608.01601v1 (submitted August 3, 2026).

- Current paper/main.tex is text-identical to the submitted main-to-arxiv.tex.
- Current paper/reference.bib is byte-identical to the submitted bibliography.
- Six of seven submitted figures are byte-identical to the current files: fig2_sampling.png, fig4_pred_exx.png, fig5_error_heatmaps.png, fig6_metrics.png, fig7_uq_exx.png, fig_siren_schematic.png.
- fig1_raw_data.png differs. ArXiv: 2560 × 1766 pixels, four strain/angle panels with scale bars. Current: 4434 × 2634 pixels, six panels including valid mask and strain magnitude, without visible scale bars. This is a presentation/content difference; equality of underlying numeric arrays was not established from image inspection.
- The unchanged caption describes six panels and a 300 nm scale bar. It does not fully match either figure version: arXiv lacks the mask/magnitude panels; current lacks the scale bar. Resolve this before journal submission.
- Both compared source files contain supplementary tables and omit supplementary Figures S1–S6. Those six figures belong to a different local revision, not the submitted arXiv source.

Conclusion: the current manuscript preserves the submitted arXiv text, bibliography, and six of seven figures. It is not an exact asset copy because the raw-data figure differs. No new scientific-result revision was identified by the source-text comparison. The journal draft is a separate formatting derivative and must be checked after editing.

Full source difference file: arxiv-comparison.diff (empty because the manuscript texts match). Downloaded source retained in arxiv-v1/ for reproducibility; this is reference material and should not be included in journal uploads.
