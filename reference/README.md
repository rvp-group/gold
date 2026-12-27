# Reference

What `tools/make_tables.py` compares with, the values of Fig. 5, and the few third-party lists that GOLD rows of
the paper need.
Nothing here is code of another method.

| File | Content | Size |
|---|---|---|
| `paper/cells.csv` | every GOLD number of Tables I-XVIII, 561 numbers (Tables VIII-XVIII are in the appendix of the paper): `printed` as in the paper, `value` at full precision (the mean over the sequences of the four-decimal per-sequence values the tables were made from; in the per-sequence tables of the appendix, the per-sequence value itself). Keys `(table, row, column)` as in `gold/evaluation/tables.py`. | 24 kB |
| `paper/sequence_metrics.csv` | per-sequence metrics (AUC, R100, maximum F1, R@1, R@5, R@25) of the runs behind Tables II, III, V and VIII-XVIII, four decimals, in the format of `results/metrics.csv` | 49 kB |
| `paper/inter_session.csv`, `paper/real_tilts.csv`, `paper/pose.csv` | the GOLD rows of Tables II (inter-session), IV and VII in the format of the corresponding `results/` files (pose: per sequence, and pooled over Newer College) | 2 kB |
| `paper/fig_invariance.csv` | the values plotted in Fig. 5 (35 scans x 9 perturbations), in the format of `results/figures/fig_invariance.csv` written by `tools/figure_invariance.py` | 20 kB |
| `bevplace/recognized_queries.csv` | per Table VII setting, the queries whose top-1 is a revisit for BEVPlace++ with our augmentation, re-ranked as in the paper (at 90 degrees leveled with the ground-truth vertical), protocol of Sec. IV-A. Table VII compares the registrations on the queries both methods recognize. | 131 kB |
| `bevplace/shortlists/<dataset>/<sequence>/<mode>/predictions.npz` | the candidate lists of BEVPlace++ with our augmentation (global descriptor, 50 candidates per query, its own order and distances) that "ours on BEVPlace++'s shortlist" of Table V(a) verifies, for the cells printed in the paper: upright Newer College, Oxford forests, HeLiPR; 90 degrees Newer College and KITTI 00 | 8.1 MB |

The paper's numbers for GOLD are those of one complete run of the released code on the paper's workstation, except the
row `verifier_plain` of Table V(a), which comes from a later run of that variant. Another run reproduces them up to
the non-determinism of GPU computations: which cells can move, and by how much, is in
[docs/REPRODUCE.md](../docs/REPRODUCE.md#repeatability). The run-spread row of Table V(a) is the spread of `gold`,
`seed_a` and `seed_b` ([Table V](../docs/REPRODUCE.md#table-v-ablation)).
