# Architecture

## Shape of the system

```mermaid
graph TD
    D[data/user_profiles_for_ads.csv<br/>1000 profiles] -->|scripts/bake_datasets.py| J[web/src/datasets.json<br/>standardised matrices]
    B[make_blobs control<br/>900 records, 3 real groups] --> J
    J --> W[web/src/worker.js<br/>coordinating Web Worker]
    W --> T[web/src/task-worker.js<br/>up to 4 workers]
    T --> C[web/src/cluster.js and methods.js<br/>the four tests]
    C --> U[React client on Firebase Hosting]
    P[analysis/validity.py<br/>reference implementation] -.->|scripts/verify_cluster.mjs| C
    CSV[a visitor's own CSV] --> V[web/src/csv-worker.js<br/>parse, standardise, sample]
    V --> W
```

No server. The dashed edge is what makes that safe.

## The method

**k-means** with k-means++ seeding, written out rather than imported, because
the browser has to run the identical algorithm.

**Silhouette** on a subsample of 400 points. It is quadratic in the number of
points and a few hundred estimate the mean closely enough for a yes or no.

**The null** shuffles each column independently. Every marginal distribution
is preserved exactly and only the joint structure is destroyed, which is the
thing clustering claims to find. A null that resampled from a Gaussian would
test something weaker: whether the data is Gaussian, not whether its columns
relate to each other.

**The verdict** is a max-statistic permutation test. Scoring seven values of k
and reporting the best is seven chances to clear a threshold. Each shuffled
copy is therefore scored at every k and only its best kept, so the null is the
distribution of the best silhouette obtainable by searching over k, and the
comparison needs no multiplicity correction afterwards.

This matters practically: a Bonferroni correction would demand p <= 0.05/7 =
0.007, and with 30 shuffles the smallest attainable p is 1/31 = 0.032. No
dataset could ever have passed.

## Decisions

**An empirical p, not a z-score.** The null's standard deviation is itself
estimated from a few dozen draws, and dividing by it turns ordinary noise into
impressive-looking sigmas. An early version of this page reported 2.2 standard
deviations for data whose permutation p was 0.19. Counting how often the null
beat the real data assumes nothing about the null's shape.

**30 shuffles.** The floor on p is 1/(R+1), so R sets the strongest claim
available: 30 gives 0.032, just inside a conventional threshold. More would be
better and slower. On a bundled dataset the page finished all four tests about
two seconds after loading, in Chromium on an 8 GB laptop.

**A control dataset ships with the page.** A test that only ever answers "no"
is indistinguishable from a broken test. `make_blobs` with three centres and
heavy overlap is run through the identical code in front of the reader.

**Standardisation, always.** Distances are meaningless across columns with
different units, and k-means is a distance method.

**Workers.** 30 shuffles at 7 values of k is 217 clusterings and 217
silhouettes. On the main thread the page would freeze, so reading an upload and
running the tests both happen off it.

The tests split into pieces that do not depend on one another (one shuffle, one
k, one algorithm), which a coordinating worker shares among up to four more:
two on a phone or a machine reporting 4 GB or less, and always one core fewer
than the machine has. Shuffle number r starts from the generator state a single
thread would have reached, so the numbers are identical however the work is
divided; `web/src/pool.test.mjs` checks that. Where a worker cannot start
workers, or one fails to load or dies, the unfinished tasks run one after
another instead.

**Speed without changing results.** With many columns, nearly all the time goes
into distances. The distances between the silhouette's sampled points are
computed once per dataset rather than once per k, and a distance, a Ward merge
cost or a mixture component is abandoned as soon as it can no longer win. Each
shortcut drops only work whose result would be discarded.

## Reading an upload

Numbers may carry thousands separators in western (1,234,567) or Indian
(12,34,567) grouping. A column with decimal commas or dots for thousands is
listed with the reason it is left out when at least one cell in twenty is
written that way, or any other cell could be read either way, because reading
it cell by cell would change its values; below that the odd row is dropped and
counted. A column of currency, percent or other symbols is listed with its
reason too, rather than hidden. Columns that look like labels (row numbers,
ids, postcodes, phone numbers) and columns with other text among their numbers start unticked. The rules are
in `web/src/csv.js`, with cases for each in `web/src/csv.test.mjs`.

A file picked while another is still being read replaces it, and the CSV worker
keeps the rows of whichever one the page shows.

## The other three tests

**Gap statistic** (Tibshirani, Walther and Hastie, 2001) compares log
within-cluster dispersion against the same quantity on data drawn uniformly
from the bounding box. The reference has no clusters by construction but keeps
the data's extent, so this asks whether the clusters are tighter than spread
alone would give. The selection rule takes the smallest k whose gap is within
one standard error of the next k's, rather than the maximum, which
over-selects.

**Bootstrap stability** resamples with replacement, clusters the resample, and
measures agreement with the original labelling on shared points via the
adjusted Rand index. Real groups survive having members removed and
duplicated; a partition of noise is redrawn somewhere else each time. It
assumes nothing about a null distribution, which is what makes it independent
evidence rather than a second permutation test.

**Three algorithms** because k-means assumes round, equal-sized groups. A
Gaussian mixture with diagonal covariances allows different widths per axis, so
it can hold elongated groups that k-means splits. Ward linkage builds groups by
merging rather than by distance to a centre, so it can find structure k-means
cannot. If only one of them finds something, that something is probably its
assumption, and the page says so.

The Gaussian mixture uses diagonal rather than full covariances. A full
covariance needs a matrix inverse per component per iteration, which is a lot
of linear algebra to reimplement identically in two languages for a question
that does not turn on it. The assumption is stated rather than hidden.

## The original dashboard

`app/`, `training/` and `models/` are the Streamlit dashboard this project
started as, with the four segment names it assigned. They are kept as the thing
the page examines, are not part of the live page, and `requirements.txt` does
not cover them.

## What this does not do

It does not say which clustering algorithm to use, and it does not rescue a
dataset that has no structure. It answers one question: whether the groups a
clustering returned are more than a partition of noise.

Running three algorithms addresses, but does not eliminate, the dependence on
any one of their assumptions. All three are still centroid or variance based,
so a dataset with genuinely non-convex structure, rings or spirals, could fail
every test here and still contain groups. The honest statement remains "these
methods found nothing beyond chance", not "this data has no structure".

The other three tests take smaller samples of the same shuffle. The gap
statistic runs on 1,000 rows: it is linear in them, and its choice of k moves
most with sampling. The algorithms and stability tests run on 500, since Ward
linkage is quadratic and both repeat many times over. The permutation test is
linear in the rows but clusters them 217 times, so above 2,000 rows it runs on a
seeded sample of 2,000. Each smaller sample is drawn from within the larger.
Neither built-in dataset has more than 1,000 rows, so their permutation test and
gap statistic use every row.

A sample can answer differently, and the page says how far it did. In
`scripts/compare_sampled.py` the permutation test agreed in all three sets
large enough to be sampled. Over five datasets the gap statistic chose the same
k, the best stability score moved by up to 0.07 and each algorithm's best
silhouette by up to 0.03, but on one of them k-means peaked at a different k.
`scripts/compare_gap.py` puts the gap statistic to 22 generated sets, where its
sample chose the same k as all rows in 17.

## Verification

`scripts/verify_parity.py` requires the browser implementation to reproduce the
Python reference in `analysis/`. It runs the reference on both bundled datasets
and on a generated one with 100 columns, wide enough to reach the shortcuts
above, with the page's settings (k from 2 to 8, 30 shuffles, 10 gap draws, 6 bootstrap
draws), writes the results to a temporary directory and has two Node scripts
compare them. Both languages draw from one mulberry32 generator, so the random
sequences match and the results can be compared as numbers rather than as
distributions. Cluster sizes and the chosen k must be identical.

| Script | Numbers compared | Worst relative difference |
| --- | ---: | ---: |
| `verify_cluster.mjs`, permutation test | 93 | 1.5e-15 |
| `verify_methods.mjs`, gap, stability, three algorithms | 170 | 1.1e-13 |
