# INVALIDATED — do not use

These lists were derived from `spectral_cutoff` **v1**, which measured a single 30 s
window and therefore mis-scored quiet/filtered passages (ambient, intros, breakdowns)
as lossy encoding. Superseded by the v2 max-over-6-windows measurement.

They were NOT regenerated on v2, deliberately. Their only purpose was to select a
quality-matched / quality-gated subset, and that approach was rejected by Kim
(2026-08-21): PQ rates ambient 2-3 regardless of file fidelity, so gating on it
discards good music, and beatless tracks must stay in the corpus because the control
heads train on them. Closed as not relevant 2026-08-23.

If you want the corpus-fidelity signal, use the v2 TIER FRACTIONS as a mixing weight
(down-weight the more-compressed corpus, keep every track eligible) -- see A12. Do not
rebuild these lists.

  stats/goa_archive_quality_v2/quality.jsonl   bigset  n=23232  A 28.4%
  stats/goa_old_quality_v2/quality.jsonl       old-goa n=3978   A 86.0%
