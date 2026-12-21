"""Cluster population-state vectors into discrete behavioral states."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics.cluster import contingency_matrix


def cluster_states(features, k=4):
    """K-Means clustering of population-state vectors.

    Why K-Means, and why k = 4?
    ---------------------------
    K-Means is the simplest unsupervised method that returns hard cluster
    labels - a good baseline before reaching for HDBSCAN, Gaussian mixtures,
    or HMMs. The intuition for using it here: if behavioral states form
    well-separated clouds in firing-rate space (the neural manifold
    hypothesis), then minimizing within-cluster variance should recover
    those states without any temporal modeling.

    k = 4 mirrors the number of simulated behavioral states (Rest, Explore,
    Active, Groom). Biologically, k is a hyperparameter that should be
    chosen by the experimenter to match the behavioral coarseness of
    interest, or by a model-selection criterion (silhouette, BIC, gap
    statistic) when ground truth is unavailable.

    Parameters
    ----------
    features : ndarray (n_timesteps, n_neurons)
        Smoothed firing-rate vectors. Note that we cluster in the
        *original* high-D space rather than in the 2-D embedding - UMAP
        warps distances nonlinearly, so clustering its output would
        confound geometric distortion with population state.
    k : int
        Number of clusters / latent behavioral states.

    Returns
    -------
    cluster_labels : ndarray (n_timesteps,), int
        Cluster index in [0, k) for each timestep.
    """
    # n_init=10 restarts to avoid a bad local optimum from a single random
    # initialization. random_state=42 makes the assignment reproducible
    # across runs (cluster *indices* are arbitrary, but the partition is
    # deterministic).
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    return model.fit_predict(features)


def match_clusters_to_states(labels, state_labels):
    """Renumber clusters so each carries the index of the state it overlaps most.

    K-Means numbers its clusters arbitrarily: cluster 0 is just "a" cluster, not
    state 0. Before a cluster can be given a state's name, the two numberings
    have to be reconciled. This picks the one-to-one pairing that maximizes the
    number of timesteps on which cluster and true state agree (the Hungarian
    algorithm). It only renames clusters; which timesteps belong together is
    still decided by K-Means alone, without labels.

    Parameters
    ----------
    labels : ndarray (n_timesteps,), int
        Cluster index per timestep.
    state_labels : ndarray (n_timesteps,), int
        Ground-truth state index per timestep.

    Returns
    -------
    ndarray (n_timesteps,), int
        ``labels`` renumbered to line up with ``state_labels``.
    """
    n = int(max(labels.max(), state_labels.max())) + 1
    # Appending every index once keeps the table square even if one never occurs.
    every = np.arange(n)
    overlap = contingency_matrix(np.append(state_labels, every), np.append(labels, every))
    states, clusters = linear_sum_assignment(overlap, maximize=True)
    renumber = np.empty(n, dtype=int)
    renumber[clusters] = states
    return renumber[labels]
