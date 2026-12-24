# Are These Clusters Real?

**[Live](https://are-these-clusters-real.web.app)** · a cluster validity test
that runs in the browser.

This began as a user segmentation dashboard. It clustered a thousand
ad-audience profiles into four groups, named them Power Users, Premium
Engagers, Digital Natives and Casual Browsers, and reported on their
behaviour. The groups turned out no better than shuffled data.

## What was wrong

**The names were assigned by cluster index.** k-means numbers its clusters
arbitrarily, so `0: "Digital Natives"` attached a behavioural claim to
whichever cluster happened to come out first. Nothing checked the names
against what the clusters did.

**Checked, the four segments are indistinguishable:**

| Segment | hrs/day | CTR | conversion | likes |
| --- | ---: | ---: | ---: | ---: |
| Power Users | 2.81 | 0.129 | 0.048 | 4,949 |
| Premium Engagers | 2.73 | 0.131 | 0.053 | 4,829 |
| Digital Natives | 2.75 | 0.126 | 0.050 | 4,986 |
| Casual Browsers | 2.75 | 0.122 | 0.049 | 5,071 |

The Power Users spend three minutes a day longer online than the Casual
Browsers. The Premium Engagers have the fewest likes.

**The elbow curve was computed and ignored.** The training script evaluates
inertia for k from 1 to 10 and then sets `optimal_k = 4` without consulting
it. Inertia falls smoothly the whole way; there is no elbow.

**The data cannot support segments.** Every categorical field is close to
uniform, the largest correlation between any two behavioural columns is 0.08,
and click-through rate does not differ by age, gender, income or education
(all p > 0.38). The columns were generated independently, so there is no joint
structure to find.

## Four tests, not one

Any single validity measure rests on an assumption. These four rest on
different ones, so agreement between them means considerably more than any of
them alone, and disagreement says which assumption is carrying the result.

| Test | What it asks | Ad audience | Control |
| --- | --- | --- | --- |
| Permutation | Does it beat data with the relationships shuffled out? | p = 0.19 | **p = 0.032** |
| Gap statistic | Are the clusters tighter than uniform spread gives? | selects k = 2, the degenerate minimum | **selects k = 3** |
| Bootstrap stability | Does the same partition come back after resampling? | ARI 0.19, not reproducible | **ARI 1.00** (Ward linkage, at k = 2 and, at 0.998, at k = 3) |
| Three algorithms | Do k-means, a Gaussian mixture and Ward linkage agree? | peak at k = 6, 2 and 7 | **all peak at k = 3** |

All four agree on the answer in both directions. For the ad audience there is
nothing; for the control, constructed to contain three groups, the gap
statistic and all three algorithms pick three, and stability is as high at two
groups as at three.

The algorithms disagreeing with each other is itself evidence: k-means assumes
round equal-sized groups, a Gaussian mixture allows different widths per axis,
and Ward builds by merging. When only one of them finds something, that
something is usually its assumption.

## The permutation test

k-means always returns clusters. Given uniform noise it returns tidy ones.
The question is whether they are more than a partition of a featureless cloud,
and the way to answer it is to compare against a null that has no structure by
construction.

Each column is shuffled independently. Every column keeps its own
distribution exactly; only the relationships between columns are destroyed,
which is precisely what clustering claims to find. If the real data scores no
better than that, there is nothing there.

Searching over seven values of k is seven chances to clear a threshold, so the
comparison uses a **max-statistic permutation test**: each shuffled copy is
scored at every k and only its best is kept, building the null distribution of
"the best silhouette obtainable by searching over k". No correction is needed
afterwards, and none would be possible, since with R shuffles the smallest
attainable p is 1/(R+1).

The control exists because a test that only ever says "no" is
indistinguishable from a broken test. Both run in the page, on the same code.

## No server

The whole assessment is arithmetic, so it runs client side in Web Workers,
with nothing leaving the browser: 30 shuffles at each of 7 values of k, then
the other three tests, with a progress bar. You can upload your own CSV, up to
20 MB, and it is never transmitted anywhere. A file with 1,000 columns near that
limit took about 32 seconds in Chromium on an 8 GB laptop, and about 52 with
the two workers a phone gets (same laptop, not a phone).

`analysis/validity.py` and `analysis/methods.py` are the reference
implementations; `web/src/cluster.js` and `web/src/methods.js` are the ports.
They share one small deterministic generator, so they draw the same random
numbers. `python scripts/verify_parity.py` runs the Python reference on both
bundled datasets with the page's own settings and on one wider
generated one, and compares 263 numbers with the
JavaScript; the worst relative difference is 1.1e-13, which is floating point
rounding.

That discipline caught a real difference: the Python gap statistic filled its
uniform reference column by column and the JavaScript filled it row by row,
consuming the same random stream in different orders. Statistically both were
fine and the two would have disagreed forever.

## Large uploads are sampled

Above 2,000 rows the permutation test runs on a seeded sample of 2,000. The gap
statistic runs on 1,000 rows above that size, and the algorithms and stability
tests on 500 above that, which includes both bundled datasets. A sample can
answer differently, and `scripts/compare_sampled.py` measures how far. On three
generated sets of 10,000 rows the permutation test chose the same k and reached
the same answer on the sample as on all rows. The other tests, compared on
those and on the two bundled datasets, chose the same gap k every time, but on
the set with three clear groups k-means peaked at 2 on the sample and 3 on all
rows. Five sets are few for a choice as sensitive as the gap statistic's:
`scripts/compare_gap.py` runs it over 22 and finds the same k in 17. The page
says this next to the sampled results.

## Running it

```bash
pip install -r requirements.txt

python scripts/bake_datasets.py      # prepare the bundled datasets
python scripts/verify_parity.py      # JS against the Python reference
python scripts/compare_sampled.py    # sampled tests against the same on all rows
python scripts/compare_gap.py        # the gap statistic's k over 22 generated sets

cd web && npm install && npm test && npm run dev
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for the method and the decisions behind
it.

## License

The code is [MIT](LICENSE). The bundled datasets were made by others and stay under their own terms.
