# Pipeline Results

> Auto-generated on 2026-12-22

## Parameters

| Parameter | Value |
|-----------|-------|
| Neurons | 60 |
| Timesteps | 2000 |
| Smoothing σ | 10 |
| Clusters (k) | 4 |

## Metrics

| Metric | Value |
|--------|-------|
| Adjusted Rand index vs. true states | **0.9793** |
| Timesteps matched to the true state | 99.3% |
| Silhouette score | 0.5329 |
| PCA dims → 90% variance | 13 |
| Mean state dwell | 153.8 timesteps |

## Cluster Distribution

| State | Found by K-means | True size |
|-------|------------------|-----------|
| Rest | 775 | 775 |
| Explore | 402 | 406 |
| Active | 769 | 767 |
| Groom | 54 | 52 |

## Neural Manifolds

![Manifolds](manifolds.png)

## Neural Trajectory

![Trajectory](trajectory.png)

## Spike Raster

![Spike Raster](spike_raster.png)

## Population Firing Rates

![Firing Rates](firing_rates.png)

## State Transition Matrix

![Transitions](transitions.png)

## PCA Explained Variance

![PCA Variance](pca_variance.png)
