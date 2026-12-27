# Reproducing the paper

This page reproduces the numbers the paper reports for GOLD (Tables I to VII, and Tables VIII to XVIII in the
appendix of the paper) and Figs. 1 and 5 from the released weights, up to the repeatability described under
[Repeatability](#repeatability). The other methods' rows of the tables, Table V(c) (the baselines without and with
our augmentation) and Figs. 2 to 4 (diagrams of the method) are not part of it. Training the weights is described in
[TRAINING.md](TRAINING.md).

All commands run in the container ([INSTALL.md](INSTALL.md)), from the root of the repository. The datasets must be
prepared first ([DATASETS.md](DATASETS.md)).

## What is needed for which goal

| Goal | Weights | Teacher's weights (`utonia.pth`) | Data |
|---|---|---|---|
| Run GOLD, reproduce Tables I to IV, V(b), VI to XVIII and every row of V(a) but one | `weights/` (released) | no | the datasets of the table, below |
| Row "teacher + NetVLAD" of Table V(a) | `weights/ablation/teacher_netvlad_head.pt` | yes | as Table V |
| Figs. 1 and 5 | `weights/gold_student.pt`, `weights/gold_head.pt` | yes | sequences listed under [Figures](#figures-1-and-5) |
| Train the weights | (written by the training) | yes | KITTI 02 to 10 with the OverlapNet training pairs and the SemanticKITTI poses |

The teacher's weights are Utonia's, downloaded from its authors ([INSTALL.md](INSTALL.md#the-teachers-weights-utonia));
GOLD's inference never uses the teacher. The KITTI training files (OverlapNet's training pairs, SemanticKITTI's poses,
sequences 02 to 10) are needed only for training; the evaluation on KITTI uses sequence 00, its calibration and
poses, and OverlapTransformer's loop ground truth ([DATASETS.md](DATASETS.md#kitti)).

Data per table: Table I describes all six datasets (with fewer prepared, it lists those); Table II needs Newer
College, the Oxford forests, HeLiPR, YUTO MMS and KITTI 00; Table III all six; Table IV Newer College, the Oxford
forests and HeLiPR; Table V Newer College, the Oxford forests, HeLiPR and KITTI 00; Table VI KITTI 00 and HeLiPR
Town03 VLP-16; Table VII Newer College, HeLiPR Town03 VLP-16 and KITTI 00; in the appendix, Tables VIII and XII all
six, Tables IX to XI those of Table II, and each of Tables XIII to XVIII its own dataset.

## Running the reproduction

`scripts/reproduce.sh` chains the tools of `tools/` for one or more targets:

```bash
docker/run.sh scripts/reproduce.sh quick                 # Newer College stairs, about five minutes
docker/run.sh scripts/reproduce.sh table2                # one table
docker/run.sh scripts/reproduce.sh all                   # everything, about half a day
docker/run.sh scripts/reproduce.sh --dry-run all         # print the commands only
docker/run.sh scripts/reproduce.sh --help                # targets and options
```

The targets are `quick`, `table1` to `table7`, `appendix` (Tables VIII to XVIII), `figures`, `tables` (Tables I to V
and VII to XVIII, every run of the paper) and `all` (everything). `table5`, `tables`, `figures` and `all` need the
teacher's weights, which the row "teacher + NetVLAD" of Table V(a) and the figures run
([INSTALL.md](INSTALL.md#the-teachers-weights-utonia)). For each target the script

1. makes the runs the target needs with `tools/run_place_recognition.py`, one process per variant and sequence (the
   map of a sequence is built once, and its memory is released before the next sequence), and, for Table II,
   `tools/run_inter_session.py`. The input features of a sequence are computed and cached on first use
   (`$GOLD_WORK/cache/input_features/`);
2. derives the ranking keys of Table V(b) from GOLD's verifier scores (`tools/derive_rankings.py`);
3. scores the runs (`tools/evaluate.py`), the real tilts (`tools/evaluate_real_tilts.py`) and the pose accuracy
   (`tools/evaluate_pose.py`);
4. measures the cost (`tools/measure_cost.py`) and draws the figures (`tools/figure_teaser.py`,
   `tools/figure_invariance.py`), for the targets that include them;
5. prints the comparison with the paper (`tools/make_tables.py`, or `scripts/compare_sequences.py` for `quick`).

Every tool skips what is finished, so the same command resumes after an interruption, and a second target reuses the
runs of the first. Pointed at a work root where everything is finished, the script runs nothing and only rebuilds
the tables. `--rescore` scores every run again, which is needed after a run was repeated by hand with a tool's
`--force`. The script writes a log of every call to `$GOLD_WORK/logs/reproduce_<date>_<time>.log` and, when a step
fails, names the step and the log. For a run of many hours, start it so that it survives the terminal and does not
wait for input from it, for example `nohup docker/run.sh scripts/reproduce.sh all < /dev/null > reproduce.out 2>&1 &`.

The tools can also be called directly; each explains itself with `--help`. The complete set of runs is

```bash
docker/run.sh python tools/run_place_recognition.py --variant all   # 92 runs of GOLD, 14 of each of the ten variants
docker/run.sh python tools/run_inter_session.py                     # Table II inter-session, three modes
docker/run.sh bash -c "python tools/derive_rankings.py && python tools/evaluate.py && \
    python tools/evaluate_real_tilts.py && python tools/evaluate_pose.py && python tools/make_tables.py"
```

and `python tools/run_place_recognition.py --list` (with the same selection options) prints which runs are done;
it marks the runs of Table VII with "(50 candidates registered)". `python tools/run_inter_session.py --list` does
the same for the inter-session runs.

### Outputs

Under the work root `$GOLD_WORK` (default `<repository>/work`, `/work` in the container):

| Path | Content | Written by |
|---|---|---|
| `runs/<variant>/<dataset>/<sequence>/<mode>/predictions.npz` | ranked candidates of every query | `run_place_recognition.py`, `run_inter_session.py`, `derive_rankings.py` |
| `runs/<variant>/<dataset>/<sequence>/<mode>/verification.npz` | the verifier's scores and registrations of the verified candidates | the same, for the variants that verify |
| `results/metrics.csv` | AUC, R100, maximum F1, R@1, R@5, R@25 per run | `evaluate.py` |
| `results/inter_session.csv` | R@1 of the inter-session runs | `evaluate.py` |
| `results/datasets.csv` | scans, queries and revisits per sequence (Table I; the revisits also in Tables XIII to XVIII) | `evaluate.py` |
| `results/real_tilts.csv` | Table IV per dataset and tilt third | `evaluate_real_tilts.py` |
| `results/pose.csv` | Table VII per setting and sequence | `evaluate_pose.py` |
| `results/cost.json`, `results/cost/` | Table VI and the detail of each measurement | `measure_cost.py` |
| `results/tables.md`, `results/tables.csv` | every GOLD number of the paper next to the paper's value | `make_tables.py` |
| `results/figures/` | `fig_teaser.{npz,pdf}`, `fig_invariance.{csv,pdf}` | `figure_teaser.py`, `figure_invariance.py` |

Runs are named by variant (`gold` is the method; the ablation variants are listed under Table V), dataset and
sequence as in the data root, and mode: `upright` (the scans as recorded), `tilt30` and `tilt90` (queries rotated by
30 or 90 degrees about a random horizontal axis, the database as recorded), and for NTU VIRAL, whose runs are named
by flight, `hh`, `vv` and `hv` (sensor of the database, then of the queries: horizontal or vertical). The
inter-session runs are `runs/gold/helipr/inter_session/<mode>/`.

### Reading the comparison

`tools/make_tables.py` prints `results/tables.md`: for each table, the number of cells equal to the paper (OK),
different (DIFF) and missing (MISSING, a run or measurement that is not there yet), then one line per cell with the
row (the variant, or for Table I the dataset), the column (`<dataset>:<mode>:<metric>`), the value computed from the
work root and the value printed in the paper. Values are compared as printed: a cell is the plain mean, over the
sequences of a dataset, of the per-sequence values with four decimals, rounded as in the paper (recalls to three
decimals, AUC, R100 and the maximum F1 in percent to one decimal); in the per-sequence tables of the appendix, it is
the per-sequence value itself ([Tables VIII to XVIII](#tables-viii-to-xviii-appendix)). The last line sums up the 561
numbers. Which cells may differ, and by how much, is said under [Repeatability](#repeatability).
`scripts/compare_sequences.py` shows the per-sequence values of `results/metrics.csv` next to those of the paper's
runs (`reference/paper/sequence_metrics.csv`), with `--variant`, `--dataset`, `--sequence` and `--mode` to select
runs.

## The tables

Run times are those measured on the paper's workstation (Intel Core i9-14900KF, NVIDIA RTX 5090 32 GB, see
[INSTALL.md](INSTALL.md#tested-hardware-and-software)), partly while the GPU also served other jobs, including the
input features of the sequences involved; [Run times](#run-times) gives them per part.

### Quick check: Newer College stairs

GOLD on the Newer College sequence stairs, upright and tilted by 90 degrees: two of the runs behind Tables II to V.

- Command: `scripts/reproduce.sh quick`. Data: Newer College stairs. Time: about five minutes (input features,
  map, the two runs, scoring).
- Output: the two runs, `results/metrics.csv`; printed: R@1, R@25, AUC and R100 of both runs next to the paper's
  runs. Expected: equal at four decimals, or within the tolerance given under [Repeatability](#repeatability).

### Table I, evaluation data

Per dataset: sequences, scans, queries scored in the precision-recall sweep and queries with a revisit, under the
protocol of Sec. IV-A.

- Command: `scripts/reproduce.sh table1`; it needs no GPU (`GOLD_GPUS= docker/run.sh ...` starts the container
  without one). Time: about a minute once the data are prepared.
- Output: `results/datasets.csv`. Comparison: rows are datasets; every cell is expected to be equal.

### Table II, R@1 under tilt

GOLD's R@1 with upright queries and queries tilted by 30 and 90 degrees (database as recorded) on Newer College, the
Oxford forests, HeLiPR, YUTO MMS (as recorded) and KITTI 00, and in the HeLiPR inter-session test (Town03 VLP-16
queries against the map of Town01 VLP-16).

- Command: `scripts/reproduce.sh table2`. Time: about 3.5 hours (HeLiPR 1.8 h, KITTI 00 37 min, YUTO MMS 25 min,
  inter-session 23 min, Newer College 10 min, Oxford forests 8 min).
- Output: the runs of `gold` in the three modes, `runs/gold/helipr/inter_session/`, `results/metrics.csv`,
  `results/inter_session.csv`. Comparison: row `gold`, columns `<dataset>:<mode>:r1`; `inter_session:<mode>:r1`.

### Table III, upright AUC and R100

GOLD's AUC and R100 (percent) with upright queries on Newer College, the Oxford forests, HeLiPR, YUTO MMS as recorded
and leveled with the known mount, KITTI 00, and NTU VIRAL with the horizontal or vertical sensor for the database and
the queries (hh, vv, hv).

- Command: `scripts/reproduce.sh table3`. Time: about 3 hours (NTU VIRAL 1.7 h, all 18 flights).
- Output: the upright runs of `gold`, the NTU VIRAL runs, `results/metrics.csv`. Comparison: row `gold`, columns
  `<dataset>:<mode>:auc` and `:r100`; `yuto_mms_leveled` is the leveled YUTO MMS.

### Table IV, real tilts

GOLD's upright R@1 in thirds of the queries split by the ground-truth tilt between a query and its nearest revisit,
on Newer College, the Oxford forests and HeLiPR, with the median tilt and the share of opposite-direction revisits
of each third and the largest tilt of each dataset.

- Command: `scripts/reproduce.sh table4`. Time: about 45 minutes.
- Output: `results/real_tilts.csv`. Comparison: rows `median_tilt`, `opposite_percent`, `gold` and `max_tilt`,
  columns `<dataset>:<third>`; the tilts come from the ground truth alone and are expected to be equal.

### Table V, ablation

(a) The variants of Sec. IV-B and (b) the ranking keys, on the columns of the table: upright AUC and R@1 on Newer
College, the Oxford forests and HeLiPR, R@1 at 90 degrees on Newer College and KITTI 00.

| Row of the paper | Variant | Weights |
|---|---|---|
| teacher + NetVLAD | `teacher_netvlad` | teacher, `ablation/teacher_netvlad_head.pt` |
| no distillation | `no_distillation` | `ablation/no_distillation.pt` |
| no sensor masks | `no_sensor_augmentation` | `ablation/no_sensor_augmentation_{student,head}.pt` |
| NetVLAD only | `netvlad_only` | GOLD's |
| + verifier, MLP features | `verifier_plain` | GOLD's, `ablation/plain_feature_vocabulary.pt` |
| + shell-context matching | `shell_matching_plain_list` | GOLD's, `ablation/plain_feature_vocabulary.pt` |
| shell-context second list = ours | `gold` | GOLD's |
| ours without the second list | `no_second_list` | GOLD's |
| ours on BEVPlace++'s shortlist | `bevplace_shortlist` | GOLD's, BEVPlace++'s lists in `reference/bevplace/shortlists/` |
| run spread | `gold`, `seed_a`, `seed_b` | GOLD's, `ablation/seed_{a,b}_*.pt` |
| (b) mutual-match count, spectral lambda, lambda vis^2 | `ranking_mutual_matches`, `ranking_spectral`, `ranking_spectral_visibility` | derived from `gold` |
| (b) shortlist ceiling, R@25 | R@25 of `gold` | GOLD's |

The rows "+ verifier, MLP features" and "+ shell-context matching" build the same shortlist and verify it with the
method's settings (`gold/pipeline/variants.py`): one registration per candidate, the ranking key lambda x overlap x
vis^2 and the confidence 1 / (1 + lambda). They differ in the matched descriptors only: `verifier_plain` matches the
MLP features of the keypoints (the code calls them plain local features), `shell_matching_plain_list` their
shell-context descriptors. The second list of both comes from a vocabulary of 256 words on MLP features averaged in
0.5 m cells (`ablation/plain_feature_vocabulary.pt`; the method's vocabulary has 1024 words on shell-context
descriptors).

The run spread compares the method with two more runs of the whole chain (student, head, shell PCA, vocabulary).
These two runs differ from the method's student in two ways, not one: their random seed, and an extra augmentation,
a random offset of the voxel grid by up to one voxel along each axis (`--voxel-shift`), which the method's student was
trained without ([TRAINING.md](TRAINING.md)). Their spread therefore bounds the run-to-run variation of the recipe
with and without this offset, not of a fixed recipe. The row is the largest minus the smallest value of three
variants, by default `gold`, `seed_a` and `seed_b` (`tools/make_tables.py --seed-variants`).

The row moves a little from one run to the next, with the three runs it is computed from: on Newer College at 90
degrees it is .006 in the paper's run and was .007 with another run of the four sequences.

- Command: `scripts/reproduce.sh table5`. Needs the teacher's weights for `teacher_netvlad`. Time: about 7.8 hours
  (the ten variants 6.6 h, of which `teacher_netvlad` 1.4 h and `no_second_list` 1.1 h; GOLD's runs of these columns
  about 1 h).
- Output: the runs of the eleven variants, `runs/ranking_*/` (derived, no GPU), `results/metrics.csv`. Comparison:
  table V(a) rows by variant name and `seed_spread`, table V(b) rows `ranking_*`, `gold` and `shortlist_ceiling`.

### Table VI, cost

The median time per query against the full map of KITTI 00 (4,541 scans), split into description, retrieval and
verification, and against the map of HeLiPR Town03 VLP-16, for GOLD and for its global descriptor alone, with the
peak GPU memory and the storage per scan of the map on KITTI 00.

- Command: `scripts/reproduce.sh table6`, which calls `python tools/measure_cost.py`. Keep the GPU free of other
  jobs while it runs. The tool sets the paper's thread settings itself: 8 threads for OpenMP, MKL and OpenBLAS and 8
  PyTorch threads (every other result of the paper used one thread, the default of `docker/run.sh`); `--threads`
  changes them, and the output then says it is not the paper's protocol. The paper's measurement ran in a container
  limited to 28 logical CPUs and 36 GB with nothing else running
  (`GOLD_DOCKER_ARGS="--memory=36g --cpuset-cpus=<28 CPUs>"`). Time: about 10 minutes. When the runs of GOLD on
  KITTI 00 and HeLiPR Town03 upright exist, the tool also sends the timed queries through the timed path against
  their database of the evaluation and prints how many candidate lists and top candidates are those of the runs
  (the top candidate of a query without a revisit often changes from one process to the next, see
  [Repeatability](#repeatability)).
- Output: `results/cost.json` and `results/cost/<measurement>.json` (every stage of every query, the machine state).
  Comparison: rows `gold` and `gold_global_only`. The storage is equal everywhere. Timings depend on the machine
  and its load, and move by a millisecond or two from one measurement to the next, so a cell printed without
  decimals can differ by one. On the paper's workstation, the paper's measurement gave 148.9 ms per query on KITTI
  00 (description 98.0, retrieval 1.9, verification 47.0) and 84.5 ms on HeLiPR Town03, and a second measurement
  149.6 (97.5, 1.9, 47.2) and 82.9. For the global descriptor alone they gave 92.2 and 91.9 ms on KITTI 00, and
  34.1 and 33.6 ms on HeLiPR Town03. The GPU memory was the same in both measurements.

### Table VII, pose accuracy

The median translation and rotation errors of the verifier's registration and its success rate (under 1 m and 5
degrees) on the queries that both GOLD and BEVPlace++ recognize (BEVPlace++'s are read from
`reference/bevplace/recognized_queries.csv`): Newer College upright (four sequences pooled), HeLiPR Town03 upright and
KITTI 00 upright with planar errors, KITTI 00 at 90 degrees with 6-DoF errors.

- Command: `scripts/reproduce.sh table7`. Time: about 45 minutes.
- The runs Table VII is scored from (GOLD upright on the four Newer College sequences and on HeLiPR Town03, and on
  KITTI 00 upright and at 90 degrees) register the whole candidate list (50), as the paper's pose runs did; every
  other run registers the 25 it ranks, and only the first 25 are ranked by their scores, in every run. The reason:
  the protocol's removal of too recent candidates can make the first admissible candidate of a query one beyond the
  25 verified ones (long stops), and Table VII scores the registration of that candidate.
- Output: `results/pose.csv` (per sequence and pooled). Comparison: rows `gold`, columns `<setting>:<value>` with
  `queries` (n), `translation`, `rotation`, `success`.

### Tables VIII to XVIII, appendix

The tables of the appendix of the paper give more metrics of GOLD's runs of Tables II and III, and their values per
sequence. They need no other run, and not the HeLiPR inter-session test.

| Table | Content |
|---|---|
| VIII | maximum F1 (percent) with upright queries, in the nine settings of Table III |
| IX | leveling from the scan alone: R@1, AUC and R100 in the three modes, on the five datasets of Table II |
| X, XI | AUC (X) and R100 (XI), in percent, in the three modes on the five datasets of Table II |
| XII | R@1, R@5 and R@25 with upright queries, in the nine settings of Table III |
| XIII to XVI | per sequence of Newer College, the Oxford forests, HeLiPR and YUTO MMS: upright AUC, R100 and R@1, and R@1 at 30 and 90 degrees; for YUTO MMS also the upright AUC, R100 and R@1 of the two leveled sequences |
| XVII, XVIII | per flight of NTU VIRAL, in the three sensor pairings: AUC (XVII) and R@1 (XVIII) |

Table IX compares GOLD with BEVPlace++ (with our augmentation, re-ranked as in the paper) on the scans as recorded and
on scans leveled in two ways, as in Table II and with a ground plane fitted to each scan; only GOLD's row is computed
here, and it repeats the R@1 of Table II and the AUC and R100 of Tables X and XI. The per-sequence tables (XIII to
XVIII) print the per-sequence values of `results/metrics.csv` without averaging, and in their row `revisits` the
queries with a revisit of each sequence (flight) from `results/datasets.csv`, the counts of Table I per sequence.

- Command: `scripts/reproduce.sh appendix`: the runs of `table2` without the inter-session test, and those of
  `table3`, which share the upright runs. Time: about 5 hours (HeLiPR 1.8 h, NTU VIRAL 1.7 h, YUTO MMS 37 min,
  KITTI 00 37 min, Newer College 10 min, Oxford forests 8 min).
- Output: the 92 within-session runs of `gold`, `results/metrics.csv`, `results/datasets.csv`. Comparison: row
  `gold`, columns `<dataset>:<mode>:<metric>` in Tables VIII to XII (metrics `f1`, `r1`, `r5`, `r25`, `auc`, `r100`;
  `yuto_mms_leveled` as in Table III) and `<sequence>:<mode>:<metric>` in Tables XIII to XVIII, where a sequence of
  NTU VIRAL is a flight and `B_leveled` and `C_leveled` are the leveled YUTO MMS sequences; row `revisits`, columns
  `<sequence>`.

## Figures 1 and 5

- **Fig. 1**, the teaser: one HeLiPR scan (Town01, OS2-128, frame 2500) upright and tilted by 90 degrees, colored
  by the features of the teacher and of the student. `scripts/reproduce.sh figures` runs it with Fig. 5, or
  `python tools/figure_teaser.py` alone: about 30 seconds on the GPU. Data: HeLiPR `town01_os2`. Output:
  `results/figures/fig_teaser.npz` (the colors) and `fig_teaser.pdf`.
- **Fig. 5**, features under rotation: the per-point cosine between the features of 35 scans and of copies tilted
  by 15 to 180 degrees or shifted by half a voxel, for the teacher and the student, and the cosine of the student's
  global descriptors. `python tools/figure_invariance.py`: about 2.5 minutes on the GPU. Data: HeLiPR `town01_os2`
  and `town03_vlp16`, Newer College `stairs` and `maths_easy`, the Oxford forests `evo` and `wytham`, NTU VIRAL
  `eee_01_horizontal`. Output: `results/figures/fig_invariance.csv` (one row per scan and perturbation) and
  `fig_invariance.pdf`; the tool also prints the mean curves. The values plotted in the paper are in
  `reference/paper/fig_invariance.csv`, in the same format: a re-run on the paper's workstation differed from
  them by at most 0.0003 per scan and value, and by at most 0.00002 in the plotted means.

Both need the teacher's weights and no input-feature cache; once their data file is complete, only the figure is
drawn again (`--force` recomputes, `--png` writes a preview).

## Evaluation protocol in detail

The conventions of the evaluation code that the numbers depend on, as the code implements them
(`gold/datasets/registry.py`, `gold/evaluation/`, `gold/retrieval/shortlist.py`, `gold/pipeline/cost.py`).

**Queries and ground truth**

- The database of query `i` holds the scans `j < i - gap` of its sequence, with a frame gap of 33 scans on Newer
  College, HeLiPR, NTU VIRAL and YUTO MMS, 8 on the Oxford forests and 100 on KITTI 00. The queries are the scans
  from `gap + 1` on; the last scan of a sequence is never scored as a query.
- A revisit of a query is a database scan closer than 4 m (strictly) whose arc length to the query along the
  ground-truth trajectory exceeds the recent distance of the sequence: 10 m on Newer College stairs and
  underground_easy, 20 m on cloister, 30 m on maths_easy, 15 m on every other sequence. A query without a revisit
  but with a database scan within 4 m (necessarily a too recent one) leaves the precision-recall sweep.
- KITTI 00: the revisits are the loops of the loop file
  `kitti/loop_gt/loop_gt_seq00_0.3overlap_inactive.npz` of the data root, and the precision-recall sweep and Table
  VII start at query 150.
- YUTO MMS: a revisit must also have a heading (direction of horizontal motion) within 60 degrees of the query's; a
  query that loses all its revisits this way leaves the precision-recall sweep.
- NTU VIRAL: both sensors of a flight use the ground truth of its horizontal sequence (paired frames).
- Tilted queries: the scan is rotated about its sensor origin, about a horizontal axis whose azimuth is drawn from
  `np.random.default_rng(i)` for query `i`; the database is as recorded.
- Inter-session (Table II): every Town03 VLP-16 scan queries all Town01 VLP-16 scans; the queries with a Town01 scan
  closer than 5 m are scored (R@1), and no candidate is too recent.

**Candidate lists**

- Every query has a list of 50 candidates (fewer while its database is smaller). With two lists (GOLD and the
  variants that keep a second list), the first 25 entries of the global-descriptor list and of the second list are
  interleaved, global first and duplicates dropped, and the result is filled from the global-descriptor ranking up
  to 50. The first 25 candidates are verified and ranked by the verifier's key, lambda x overlap x vis^2 (ties to
  the smaller global distance), with the confidence value 1 / (1 + lambda); candidates 26 to 50 follow in list
  order with the confidence value 10 + their global distance. A smaller confidence value means a more confident
  candidate.
- `no_second_list`: the list is the global-descriptor ranking, the first 25 verified. `bevplace_shortlist`:
  BEVPlace++'s 50 candidates in its order, with its distances in place of the global distance, the first 25
  verified. The rows without a verifier (`netvlad_only`, `no_sensor_augmentation`, `no_distillation`,
  `teacher_netvlad`): the 50 nearest database scans in descriptor space, the L2 distance as the confidence value.
- The verifier registers the first 25 candidates, except in the runs Table VII is scored from, which register all 50
  ([Table VII](#table-vii-pose-accuracy)); the ranking is the same.
- Too recent candidates (arc length to the query below the recent distance) are removed after the verification and
  the ranking, from the whole list: the top-1 of a query is its first remaining candidate, an unverified one (26 to
  50) when all 25 verified candidates are too recent. A query with no candidate left is never accepted.

**Metrics**

- The precision-recall sweep runs over each method's own confidence values. The thresholds are the distinct
  confidence values of the top-1 candidates and one below all of them; at a threshold, a query is accepted when the
  confidence value of its top-1 is at most the threshold. An accepted query is a true positive when its top-1 is a
  revisit and a false positive otherwise: an accepted wrong top-1 of a query with a revisit counts as a false
  positive only, not also as a false negative. A false negative is a rejected query with a revisit. Precision is 1 as
  long as no false positive is accepted, in particular before any query is accepted; recall is 1 when there is no
  false negative.
- AUC: the trapezoid rule over recall (points of equal recall in threshold order), in percent. R100: the largest
  recall at precision 1, in percent. Maximum F1: the largest harmonic mean of precision and recall over the
  thresholds of the sweep, in percent.
- R@N, for N = 1, 5 and 25: the share of the queries with a revisit that have one among their first N candidates
  left after the removal of the too recent ones; a query whose only revisit is the first scan of its sequence
  (scan 0) is not counted. R@25, the shortlist ceiling of Table V(b), can therefore count unverified candidates
  (26 to 50).
- A cell of Tables II, III, V and VIII to XII is the plain mean, over the sequences of its dataset (the flights of
  NTU VIRAL), of the per-sequence values written with four decimals (`results/metrics.csv`), printed with three
  decimals (recalls) or one (AUC, R100, maximum F1); Tables XIII to XVIII print the per-sequence values themselves.

**Table VI** (`gold/pipeline/cost.py`)

- 220 upright queries evenly spaced over the sequence, one at a time; the first 20 warm up and are not recorded.
- A timed query searches the whole map except the scans within the frame gap of it on either side
  (`|i - j| <= gap`).
- The time of a query is the sum of its stages; the table gives the median over the 200 recorded queries. GPU memory
  is the peak of `torch.cuda.max_memory_allocated` with the map resident; storage is the mean number of bytes the map
  holds per scan, divided by 1024.

**Table VII**: a query counts as recognized when its top-1, after the removal of the too recent candidates, is a
revisit (from the first query of the sweep on); the table compares the registrations on the queries that both GOLD
and BEVPlace++ recognize (`reference/bevplace/recognized_queries.csv`). Upright, the errors are planar (horizontal
translation, yaw), at 90 degrees 6-DoF; a query succeeds under 1 m and 5 degrees; a recognized query that was not
registered is a failure without an error in the medians.

**Training of the global-descriptor heads** ([TRAINING.md](TRAINING.md)): from the second epoch on, up to half of
the negatives of an anchor are mined among the 10 scans of its sequence nearest to it in descriptor space that lie
25 m or more away from it.

## Repeatability

GOLD's computations on the GPU are not bit-reproducible from one process to the next, so a re-run reproduces most
numbers exactly and some within a small tolerance. Two causes: some GPU operations add numbers in an order that is
not fixed (the shell-context descriptors and the words of the second list), which changes a verifier score by a
rounding step now and then; and the sparse-convolution library times its equivalent kernels at their first use in a
process and keeps the fastest, so two processes can compute the student's features with different kernels, which
round differently (differences of about 1e-3 in the global descriptors and distances). Within one process the choice
is fixed.

The paper's numbers for GOLD come from one complete run of the released code on the paper's workstation: every run
behind the tables, one process per sequence, as `scripts/reproduce.sh` starts them. One row is the exception: the
numbers of "+ verifier, MLP features" in Table V(a) (`verifier_plain`) come from a later run of that variant on the
same workstation. The table says what to expect from another run, and what we measured by comparing the paper's run
with a second complete run of GOLD, `teacher_netvlad` and `no_second_list` (made on the same workstation before the
code was cleaned up for release, with the same weights and the same computations) and with repeated runs of single
sequences and variants. Where two values are given, the first is the paper's. The tables of the appendix come from
the same runs as Tables II and III, so their cells move with the per-sequence values below; the table gives no
measurement of the maximum F1 or of R@5, and the printed cells it lists are those of Tables I to VII.

| Results | Expected from a re-run | Measured |
|---|---|---|
| Newer College, Oxford forests (Tables II to V, VII and the appendix) | equal on most sequences; small changes on a sequence whose process chose other kernels | two complete runs of the 18 runs: R@1 equal in 16, R@25 in 17, R100 in 15, AUC within 0.11. They differed on Newer College cloister, whose two processes chose different kernels: R@1 .967 and .965 at 30 and 90 degrees in the paper's run, .969 in the other, and R100 higher by up to 1.6 in the paper's run. Printed cells that differed, all on Newer College: Table II .921 and .922 (30 degrees), .934 and .935 (90 degrees, also printed in Tables V(a) and V(b)); Table III R100 73.2 and 72.9; Table IV .921 and .924 (middle third), .925 and .921 (highest third); Table V(b) .931 and .932 (spectral score with visibility, 90 degrees); Table VII equal. Oxford forests: every printed cell equal. A third run of the 18: R@1 equal to the paper's run in 17 (cloister at 90 degrees .969), R@25 in 17, R100 in 15, AUC within 0.10. In repeated runs of single sequences, the registrations of a few queries moved with the verifier scores: on Newer College stairs the median rotation error was 1.436 degrees in the paper's run and 1.427 in another, with the same queries, translation error and success rate |
| KITTI 00 | one of two outcomes for every cell, depending on the process | the two outcomes: upright R@1 .957 and .958, AUC 92.5 and 92.6, R100 84.2 and 84.3, and Table VII 864 queries with success .931 and 865 with .928; at 30 degrees R@1 .963 and .962 (AUC 92.35 and 92.25); at 90 degrees R@1 .958 and .960 (AUC 92.48 and 92.52, R100 equal), Table VII 867 queries and 868, and the same column of Tables V(a) and V(b) moves with it (V(b): .957 and .959, .951 and .950). Upright and at 90 degrees, both outcomes came up in repeated runs of the released code |
| HeLiPR | equal, or one of two outcomes as on KITTI 00 | two complete runs of the 9 runs: R@1 equal in 6 (Town01 VLP-16 at 30 and 90 degrees and Town01 OS2 at 90 degrees differed by .0005 to .0017), AUC within 0.12 (within 0.003 on Town03), R100 equal except on Town01 VLP-16 (by up to 0.28). Printed cells that differed: Table II .867 and .868 (90 degrees), Table IV .991 and .992 (lowest third), .706 and .705 (highest third), Table V(b) shortlist ceiling .888 and .887; Table VII and the inter-session test (three modes) equal. In a repeated run of Town03 upright with other kernels: R@1 equal, AUC 81.32 and 81.31, R100 49.05 and 48.88, and Table VII 1816 HeLiPR queries and 1818 (errors and success rate as printed) |
| NTU VIRAL (Table III and the appendix) | differs in every process; single flights are short and move more than the printed means | two complete runs of the 18 flights in three modes: per flight, R@1 equal in 32 of the 54 runs and otherwise within about .007 (hh), .016 (vv) and .020 (hv); AUC within about 1.1 (hh), 0.9 (vv) and 2.9 (hv); R100 equal in 35 runs and otherwise within about 1.8, except eee_02 vv (20.9 in the paper's run, 41.5 in the other: the R100 of a flight is set by its most confident wrong match). Printed cells, means over the flights: hh AUC and hv R100 equal; hh R100 60.6 and 60.7, vv AUC 69.9 and 69.8, vv R100 18.5 and 19.6, hv AUC 20.1 and 19.8 |
| YUTO MMS (Tables II, III and the appendix) | equal, or small changes as on Newer College | two complete runs of the 8 runs: B and C equal in R@1, R@25 and R100 in the three modes (AUC within 0.02), B leveled equal; C leveled R@1 .896 and .899, R100 65.4 and 65.8. Printed cells: equal, except Table III leveled R100, 66.8 and 67.0 |
| Table V(a): `netvlad_only`, `no_sensor_augmentation`, `no_distillation`, `verifier_plain`, `shell_matching_plain_list`, `bevplace_shortlist`, `seed_a`, `seed_b` | some rows move more than the method's, most of all on the sequences with few queries (Oxford wytham has 54 queries with a revisit: one of them is .009 of the printed R@1 of the Oxford forests) | a second run of `verifier_plain`, all 14 runs: R@1 equal in 12 (Oxford wytham .667 and .704, two of its 54 queries; Newer College cloister at 90 degrees .965 and .963, one of its 489), AUC equal in 11 and otherwise within 1.4 (wytham 40.6 and 39.2), R100 equal except on cloister (by up to 3.9). Printed cells: equal, except the Oxford forests, AUC 59.7 and 59.0 and R@1 .775 and .793. A second run of the other seven variants on Newer College: equal R@1 on every sequence for `netvlad_only`, `bevplace_shortlist`, `seed_a` and `seed_b`; for the other three, differences per sequence of up to .05 in R@1 (`no_distillation` on maths_easy upright, 2 of its 40 queries) and 0.9 in AUC, and of up to .012 in the printed R@1 |
| Table V(a): `teacher_netvlad` | small differences (the teacher's kernels are also chosen per process) | two complete runs of the 14 runs: R@1 equal in 12 (Newer College cloister at 90 degrees .051 and .049, HeLiPR Town01 OS2 .506 and .502), AUC within 0.22. Printed cells: equal, except HeLiPR (AUC 29.8 and 29.7, R@1 .387 and .386) and Newer College at 90 degrees (.157 and .156). In another run of Newer College: per sequence, R@1 by up to .008 and AUC by up to 0.27 |
| Table V(a): `no_second_list` | as the method's rows | two complete runs of the 14 runs: R@1 equal in 12 (HeLiPR Town01 OS2 .903 and .905, KITTI 00 at 90 degrees .933 and .934), AUC within 0.05. Printed cells: equal, except KITTI 00 at 90 degrees, .933 and .934. A second run on Newer College: equal on every sequence |
| Table V(a), run spread | moves with the three runs it is computed from | Newer College at 90 degrees: .006 and, with another run of the four sequences, .007 |

To check a single run, `scripts/compare_sequences.py` shows its values next to those of the paper's run.

## Run times

Measured on the paper's workstation in the complete run the paper's numbers come from (everything behind the tables,
one process per sequence as `scripts/reproduce.sh` starts them), and for `verifier_plain` in its later run: 12.8 hours
of computation. A run computes the input features of its sequence on first use (about 18 minutes for all the sequences
together, cached afterwards) and builds its map. Other jobs used the GPU during a large part of GOLD's runs, not
during the variants'; GOLD's runs on Newer College and the Oxford forests, the most affected (41 and 23 minutes), were
timed again on a free GPU.

| Part | Runs | Time |
|---|---|---|
| GOLD, Newer College | 4 sequences x 3 modes | 10 min |
| GOLD, Oxford forests | 2 x 3 | 8 min |
| GOLD, HeLiPR | 3 x 3 | 1.8 h |
| GOLD, YUTO MMS | 2 x 3, and the 2 leveled sequences upright | 37 min |
| GOLD, KITTI 00 | 3 | 37 min |
| GOLD, NTU VIRAL | 18 flights x 3 | 1.7 h |
| GOLD, HeLiPR inter-session | 3 | 23 min |
| `no_second_list` | 14 | 1.1 h |
| `verifier_plain`, `shell_matching_plain_list`, `bevplace_shortlist`, `seed_a`, `seed_b` | 14 each | 40 to 42 min each |
| `netvlad_only`, `no_sensor_augmentation`, `no_distillation` | 14 each | 12 to 16 min each |
| `teacher_netvlad` | 14 | 1.4 h |
| ranking keys, scoring, tables (CPU) | - | about a minute |
| Table VI | 2 measurements | about 10 min |
| Figs. 1 and 5 | - | 30 s and 2.5 min |

The seven runs behind Table VII (Newer College upright, HeLiPR Town03 upright, KITTI 00 upright and at 90 degrees)
register 50 candidates per query instead of 25, which takes about 1.7 times as long as verifying 25; the times above
include it. Every run of the paper (`tables`) took 12.8 hours with these times: GOLD 6.1 hours, with the GPU
shared, and the ten variants 6.6 hours. `all` adds about a quarter of an hour. Memory: the paper's runs used
containers capped at 36 GB of RAM; on the GPU, a HeLiPR map takes about 10 GiB, and `nvidia-smi` showed 28.5 GB for
the inter-session process and 31 GB for the HeLiPR run of Table VII, PyTorch's cache included. Disk: the cached input
features of every sequence the tables use take about 43 GiB under `$GOLD_WORK/cache/input_features/` (Newer College
stairs 0.4 GiB); the runs take less than 2 GB.