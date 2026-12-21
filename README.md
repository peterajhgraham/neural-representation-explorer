# neural-representation-explorer

Can you tell what an animal is doing from its neurons alone, without being told
what to look for?

This is a small, complete version of that experiment. Sixty simulated neurons
live through four states, the labels are hidden, and an algorithm that has never
heard of the states tries to find them again. It gets **99.3%** of moments right.

![Neural activity projected to 2D, colored by the states K-means found](results/manifolds.png)

<sub>Every point is the whole population at one instant. Colors are what the algorithm found, not what it was told.</sub>

## The experiment

**1. Make some brain activity.** Rest, Explore, Active and Groom each belong to
their own group of fifteen neurons, which fire five to nine times faster while
that state lasts. The spikes themselves are random, so one neuron at one instant
says almost nothing.

![Spike raster with the true state above it](results/spike_raster.png)

**2. Smooth it.** A spike is all or nothing. A Gaussian window (σ = 10 bins,
about 100 ms) turns each spike train into a firing rate.

**3. Forget the answers.** K-means receives the sixty firing rates and one
instruction: find four groups.

**4. Draw a map.** PCA and UMAP flatten sixty dimensions into the two you see
above. They are only for looking. The clustering happens in all sixty.

**5. Compare with the truth.** K-means numbers its groups arbitrarily, so each
one is first paired with the state it overlaps most. Only then does it get a name.

## What it shows

The clustering is the easy part. The smoothing does the work:

| What K-means sees | Agreement with the true states |
|---|---|
| Raw spikes | 0.50 |
| Firing rates, squeezed into 2 dimensions | 0.92 |
| Firing rates, all 60 neurons | **0.98** |

<sub>Agreement is the adjusted Rand index: 1 is a perfect match, 0 is chance.</sub>

Two dimensions out of sixty keep most of the answer. That is the **neural
manifold hypothesis** in miniature: a large population, a simple shape inside it.

The simulated states are also well separated by design, so read 0.98 as proof
that the method works, not as a forecast for real recordings.

## Run it

```bash
pip install -r requirements.txt
python run_pipeline.py              # figures and numbers land in results/
python -m unittest discover tests   # checks the table above
```

All the figures are in [`results/RESULTS.md`](results/RESULTS.md).

## Try a real brain

```bash
python run_pipeline.py --mode real
python run_pipeline.py --mode real --dandiset 000409
```

This streams a public recording from the [DANDI Archive](https://dandiarchive.org/)
and sends it down the same path. Nobody knows the true states of a real brain, so
the groups are called Cluster 1 to 4 and there is no score.

## The code

| Step | File |
|---|---|
| Simulate | [`src/simulate_spikes.py`](src/simulate_spikes.py) |
| Smooth | [`src/compute_features.py`](src/compute_features.py) |
| Cluster and match | [`src/clustering.py`](src/clustering.py) |
| Map to 2D | [`src/dimensionality.py`](src/dimensionality.py) |
| Load a real recording | [`loaders/nwb_loader.py`](loaders/nwb_loader.py) |

Prefer to go step by step? Open
[`notebooks/explore_representations.ipynb`](notebooks/explore_representations.ipynb).

## Further reading

- Cunningham & Yu (2014). *Dimensionality reduction for large-scale neural recordings.* Nature Neuroscience.
- Churchland et al. (2012). *Neural population dynamics during reaching.* Nature.
- Gallego et al. (2017). *Neural manifolds for the control of movement.* Neuron.
- McInnes et al. (2018). *UMAP.* arXiv:1802.03426.
