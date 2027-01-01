//! Agglomerative clustering of voice embeddings (complete linkage on cosine distance), as
//! sherpa-onnx's `FastClustering`, which its Rust interface does not offer.

use kodama::{linkage, Method};

pub fn normalized(vectors: &[Vec<f32>]) -> Vec<Vec<f64>> {
    vectors
        .iter()
        .map(|v| {
            let norm = v.iter().map(|x| *x as f64 * *x as f64).sum::<f64>().sqrt().max(1e-12);
            v.iter().map(|x| *x as f64 / norm).collect()
        })
        .collect()
}

pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    1.0 - a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>()
}

/// A label 0, 1, ... for each of the unit vectors, `k` different ones, numbered in order of
/// first appearance.
pub fn cluster(x: &[Vec<f64>], k: usize) -> Vec<usize> {
    let n = x.len();
    if n < 2 {
        return vec![0; n];
    }
    let mut distances = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        distances.extend((i + 1..n).map(|j| distance(&x[i], &x[j])));
    }
    let tree = linkage(&mut distances, n, Method::Complete);
    // Step i joins two clusters into the one numbered n + i
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    for (i, step) in tree.steps().iter().take(n.saturating_sub(k.max(1))).enumerate() {
        parent[step.cluster1] = n + i;
        parent[step.cluster2] = n + i;
    }
    let mut roots = Vec::new();
    (0..n)
        .map(|mut i| {
            while parent[i] != i {
                i = parent[i];
            }
            roots.iter().position(|r| *r == i).unwrap_or_else(|| {
                roots.push(i);
                roots.len() - 1
            })
        })
        .collect()
}

/// Mean cosine silhouette of the labels: how well the clusters are separated, at most 1.
pub fn silhouette(x: &[Vec<f64>], labels: &[usize]) -> f64 {
    let k = labels.iter().max().map_or(0, |m| m + 1);
    if k < 2 {
        return -1.0;
    }
    let mut counts = vec![0.0; k];
    labels.iter().for_each(|l| counts[*l] += 1.0);
    let mut total = 0.0;
    for (i, own) in labels.iter().enumerate() {
        if counts[*own] < 2.0 {
            continue;
        }
        let mut sums = vec![0.0; k];
        for (j, label) in labels.iter().enumerate() {
            sums[*label] += distance(&x[i], &x[j]);
        }
        let a = sums[*own] / (counts[*own] - 1.0);
        let b = (0..k).filter(|c| c != own && counts[*c] > 0.0).map(|c| sums[c] / counts[c]).fold(f64::INFINITY, f64::min);
        total += (b - a) / a.max(b).max(1e-9);
    }
    total / labels.len() as f64
}

/// Scores this close to the best count as a tie; the larger number of clusters wins it.
const TOLERANCE: f64 = 0.02;

/// Clusters with the number of clusters in 2..=k_max that separates best.
pub fn cluster_best(x: &[Vec<f64>], k_max: usize) -> Vec<usize> {
    let scored: Vec<(f64, Vec<usize>)> = (2..=k_max.min(x.len() / 4).max(2))
        .map(|k| {
            let labels = cluster(x, k);
            (silhouette(x, &labels), labels)
        })
        .collect();
    let best = scored.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
    scored.into_iter().rev().find(|s| s.0 >= best - TOLERANCE).map(|s| s.1).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn voices() -> Vec<Vec<f64>> {
        let at = |angle: f32| vec![angle.cos(), angle.sin()];
        normalized(&[at(0.0), at(1.5), at(0.1), at(3.0), at(1.6), at(2.9), at(0.05), at(1.55), at(3.05), at(0.02), at(1.52), at(2.95)])
    }

    #[test]
    fn labels_follow_first_appearance() {
        assert_eq!(cluster(&voices(), 3), [0, 1, 0, 2, 1, 2, 0, 1, 2, 0, 1, 2]);
        assert_eq!(cluster(&voices(), 1), [0; 12]);
        assert_eq!(cluster(&voices()[..1], 4), [0]);
    }

    #[test]
    fn the_best_number_of_clusters_is_found() {
        assert_eq!(cluster_best(&voices(), 6), cluster(&voices(), 3));
        assert!(silhouette(&voices(), &cluster(&voices(), 3)) > 0.9);
    }
}
