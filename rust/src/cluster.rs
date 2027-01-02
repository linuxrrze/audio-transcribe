//! Agglomerative clustering of voice embeddings (complete linkage on cosine distance), as
//! sherpa-onnx's `FastClustering`, which its Rust interface does not offer.

use kodama::{linkage, Dendrogram, Method};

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

/// The unit vectors, joined step by step.
fn tree(x: &[Vec<f64>], method: Method) -> Dendrogram<f64> {
    let n = x.len();
    let mut distances = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        distances.extend((i + 1..n).map(|j| distance(&x[i], &x[j])));
    }
    linkage(&mut distances, n, method)
}

/// The labels when `k` groups are left, numbered in order of first appearance.
fn cut(tree: &Dendrogram<f64>, k: usize) -> Vec<usize> {
    let n = tree.observations();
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

/// A label 0, 1, ... for each of the unit vectors, `k` different ones, numbered in order of
/// first appearance.
pub fn cluster(x: &[Vec<f64>], k: usize) -> Vec<usize> {
    if x.len() < 2 {
        return vec![0; x.len()];
    }
    cut(&tree(x, Method::Complete), k)
}

/// Groups with less of the speech than this are odd sounds (laughter, two at once), not people.
const CRUMB: f64 = 0.03;
/// Groups closer than this (mean cosine distance) are one voice and not taken apart.
const SAME_VOICE: f64 = 0.35;

/// Like `cluster`, but crumbs do not count towards `k`: with a fixed number of groups, each
/// of them makes two people share one. They join the voice they are most similar to.
/// There are fewer than `k` groups if that would need to take a voice apart.
/// `seconds` is how long each vector's speech is.
pub fn cluster_voices(x: &[Vec<f64>], seconds: &[f64], k: usize) -> Vec<usize> {
    let n = x.len();
    if n < 2 {
        return vec![0; n];
    }
    let tree = tree(x, Method::Average);
    let most = n - tree.steps().iter().filter(|s| s.dissimilarity < SAME_VOICE).count();
    let least = CRUMB * seconds.iter().sum::<f64>();
    let (mut labels, mut voices) = (Vec::new(), Vec::new());
    for groups in k.min(n)..=most.max(k).min(n) {
        let found = cut(&tree, groups);
        let mut speech = vec![0.0; groups];
        found.iter().zip(seconds).for_each(|(l, s)| speech[*l] += s);
        let large: Vec<usize> = (0..groups).filter(|l| speech[*l] >= least).collect();
        if labels.is_empty() || large.len() > voices.len() {
            (labels, voices) = (found, large);
        }
        if voices.len() >= k {
            break;
        }
    }
    if voices.is_empty() {
        return labels;
    }
    // Crumbs to the nearest voice first, then everything, until nothing changes
    let mut means = means(x, seconds, &labels, &voices);
    for (v, label) in x.iter().zip(&mut labels) {
        *label = voices.iter().position(|l| l == label).unwrap_or_else(|| nearest(v, &means));
    }
    for _ in 0..10 {
        let all: Vec<usize> = (0..means.len()).collect();
        means = self::means(x, seconds, &labels, &all);
        let new: Vec<usize> = x.iter().map(|v| nearest(v, &means)).collect();
        if new == labels {
            break;
        }
        labels = new;
    }
    labels
}

/// The unit mean vector of each of the groups, weighted by seconds; zero for an empty one.
fn means(x: &[Vec<f64>], seconds: &[f64], labels: &[usize], groups: &[usize]) -> Vec<Vec<f64>> {
    let mean = |group: &usize| {
        let mut sum = vec![0.0; x[0].len()];
        for ((v, s), _) in x.iter().zip(seconds).zip(labels).filter(|(_, l)| *l == group) {
            sum.iter_mut().zip(v).for_each(|(a, b)| *a += b * s);
        }
        let norm = sum.iter().map(|a| a * a).sum::<f64>().sqrt().max(1e-12);
        sum.iter().map(|a| a / norm).collect()
    };
    groups.iter().map(mean).collect()
}

fn nearest(v: &[f64], means: &[Vec<f64>]) -> usize {
    (0..means.len()).min_by(|a, b| distance(v, &means[*a]).total_cmp(&distance(v, &means[*b]))).unwrap_or(0)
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

    /// Two people, and one sound unlike both.
    #[test]
    fn a_crumb_does_not_make_two_people_share_a_label() {
        let at = |angle: f32| vec![angle.cos(), angle.sin()];
        let x = normalized(&[at(0.0), at(1.0), at(0.1), at(1.1), at(3.0), at(0.05), at(1.05)]);
        let seconds = [10.0, 10.0, 10.0, 10.0, 0.7, 10.0, 10.0];
        assert_eq!(cluster(&x, 2), [0, 0, 0, 0, 1, 0, 0]);
        assert_eq!(cluster_voices(&x, &seconds, 2), [0, 1, 0, 1, 1, 0, 1]);
        // More than there are: a voice is not taken apart
        let mut labels = cluster_voices(&x[..4], &seconds[..4], 2);
        assert_eq!(labels, [0, 1, 0, 1]);
        labels = cluster_voices(&x, &seconds, 3);
        assert_eq!(labels, [0, 1, 0, 1, 1, 0, 1]);
        assert_eq!(cluster_voices(&x[..1], &seconds[..1], 3), [0]);
        assert!(cluster_voices(&[], &[], 3).is_empty());
    }

    #[test]
    fn the_best_number_of_clusters_is_found() {
        assert_eq!(cluster_best(&voices(), 6), cluster(&voices(), 3));
        assert!(silhouette(&voices(), &cluster(&voices(), 3)) > 0.9);
    }
}
