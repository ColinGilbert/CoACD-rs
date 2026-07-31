//! Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search.
//!
//! # References
//!
//! - [Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search](https://colin97.github.io/CoACD/) by Xinyue Wei, Minghua Liu, Zhan Ling, Hao Su

#![warn(missing_docs)]

pub mod clip;
pub mod cost;
pub mod hausdorff;
pub mod mcts;
pub mod mesh;
pub mod parameters;
pub mod point_cloud;
pub mod probe;

pub(crate) mod collections;
pub(crate) mod hashable_partial_eq;
pub(crate) mod math;

pub use math::{Plane, PlaneSide};
pub use obvhs::aabb::Aabb;
use rand::{
    SeedableRng,
    distr::{Distribution, Uniform},
    rngs::StdRng,
};
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};

use crate::{mesh::IndexedMesh, parameters::CoacdParaneters};

/// Returns the pair of hulls the entry at `index` of a pairwise matrix belongs to.
///
/// Only the top half of such a matrix is kept, so entry `index` sits in the row after the
/// largest triangular number that fits within it, and at the remainder along that row.
#[inline]
fn pair_from_matrix_index(index: usize) -> (usize, usize) {
    // Nearest triangle number index
    let row = ((8.0 * index as f32 + 1.0).sqrt() as usize - 1) >> 1;
    // Nearest triangle number from index
    let sum = (row * (row + 1)) >> 1;
    // Modular arithmetic to find the other triangle index
    (row + 1, index - sum)
}

/// The [CoACD](crate::Coacd) convex decomposition algorithm.
pub struct Coacd {
    /// Parameters for tuning the decomposition process.
    pub parameters: CoacdParaneters,
}

impl Coacd {
    /// Merges convex hulls based on the concavity metric until the concavity threshold or the maximum number of convex hulls is reached.
    ///
    /// Returns the maximum concavity of the merged hulls.
    #[inline]
    pub fn merge_convex_hulls(
        &self,
        meshes: &[IndexedMesh],
        hulls: &mut Vec<IndexedMesh>,
        threshold: f32,
    ) -> f32 {
        let num_hulls = hulls.len();
        let mut h = 0.0f32;

        if num_hulls > 1 {
            let bound = ((num_hulls - 1) * num_hulls) >> 1;

            // Only keep the top half of the matrices.
            let mut cost_matrix = vec![f32::INFINITY; bound];
            let mut precost_matrix = vec![0.0; bound];

            // Which pairs are close enough to be worth considering for a merge.
            let mut merge_candidates = vec![false; bound];

            cost_matrix
                .par_iter_mut()
                .zip(merge_candidates.par_iter_mut())
                .enumerate()
                .for_each(|(i, (cost, merge_candidates))| {
                    let (p1, p2) = pair_from_matrix_index(i);

                    let hull1 = &hulls[p1];
                    let hull2 = &hulls[p2];

                    let distance = hull1.distance_to_mesh(hull2);
                    if distance < threshold {
                        *merge_candidates = true;

                        let merged_mesh = hull1.merged_with(hull2);
                        let merged_hull = merged_mesh.compute_convex_hull().unwrap();

                        *cost = cost::compute_concavity_hulls(
                            hull1,
                            hull2,
                            &merged_hull,
                            self.parameters.seed,
                            self.parameters.resolution,
                            self.parameters.rv_k,
                        );
                    }
                });

            // Determine which hulls are reached by the merge candidates,
            // so unnecessary concavity computations can be skipped.
            let mut reached = vec![false; hulls.len()];
            for (i, _) in merge_candidates
                .iter()
                .enumerate()
                .filter(|(_, close)| **close)
            {
                let (p1, p2) = pair_from_matrix_index(i);
                reached[p1] = true;
                reached[p2] = true;
            }

            // Compute the concavity metric for each reached hull.
            let precosts: Vec<f32> = hulls
                .par_iter()
                .zip(meshes.par_iter())
                .zip(reached.par_iter())
                .map(|((hull, mesh), &reached)| {
                    if !reached {
                        return 0.0;
                    }
                            cost::compute_concavity(
                        mesh,
                        hull,
                                self.parameters.seed,
                                // TODDO: This should probably not be hardcoded.
                                3000,
                                self.parameters.rv_k,
                    )
                })
                .collect();

            // Update the precost matrix with the maximum concavity of the two hulls in each pair.
            for (i, precost) in precost_matrix.iter_mut().enumerate() {
                if merge_candidates[i] {
                    let (p1, p2) = pair_from_matrix_index(i);
                    *precost = precosts[p1].max(precosts[p2]);
                    }
            }

            let mut cost_size = hulls.len();

            while let Some((min_cost_i, &min_cost)) = cost_matrix
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            {
                if let Some(max_hulls) = self.parameters.max_convex_hulls {
                    // Stop merging if the maximum number of hulls is reached and the minimum cost is above the threshold.
                    if hulls.len() as u32 <= max_hulls
                        && min_cost > self.parameters.concavity_threshold
                    {
                        break;
                    }
                    // Avoid merging parts that have already used up the threshold.
                    if hulls.len() as u32 <= max_hulls
                        && min_cost
                            > (self.parameters.concavity_threshold - precost_matrix[min_cost_i])
                                .max(0.01)
                    {
                        cost_matrix[min_cost_i] = f32::INFINITY;
                        continue;
                    }
                } else {
                    // Stop merging if the minimum cost is above the threshold.
                    if min_cost > self.parameters.concavity_threshold {
                        break;
                    }
                    // Avoid merging parts that have already used up the threshold.
                    if min_cost
                        > (self.parameters.concavity_threshold - precost_matrix[min_cost_i])
                            .max(0.01)
                    {
                        cost_matrix[min_cost_i] = f32::INFINITY;
                        continue;
                    }
                }

                h = h.max(min_cost);

                // Find the indices of the two hulls to merge.
                let index = ((((1 + 8 * min_cost_i) as f32).sqrt() as i32 - 1) >> 1) as usize;
                let p1 = index + 1;
                let p2 = min_cost_i - ((index * (index + 1)) >> 1);

                debug_assert!(p1 < cost_size);
                debug_assert!(p2 < cost_size);

                // Construct a new hull from the lowest cost row and column.
                let merged_mesh = hulls[p1].merged_with(&hulls[p2]);
                let merged_hull = merged_mesh.compute_convex_hull().unwrap();
                hulls[p2] = merged_hull;
                hulls.swap_remove(p1);

                cost_size -= 1;

                // Update the cost matrix.
                let hull2 = &hulls[p2];
                let mut row_index = (p2 * p2.wrapping_sub(1)) >> 1;

                // Update the costs for the affected rows.
                for i in 0..p2 {
                    let hull_i = &hulls[i];
                    let distance = hull2.distance_to_mesh(hull_i);
                    if distance < threshold {
                        let merged_mesh = hull2.merged_with(hull_i);
                        let merged_hull = merged_mesh.compute_convex_hull().unwrap();
                        cost_matrix[row_index] = cost::compute_concavity_hulls(
                            hull2,
                            hull_i,
                            &merged_hull,
                            self.parameters.seed,
                            self.parameters.resolution,
                            self.parameters.rv_k,
                        );
                        precost_matrix[row_index] =
                            f32::max(precost_matrix[p2] + min_cost, precost_matrix[i]);
                    } else {
                        cost_matrix[row_index] = f32::INFINITY;
                    }
                    row_index += 1;
                }

                row_index += p2;

                // Update the costs for the affected columns.
                for i in (p2 + 1)..cost_size {
                    let hull_i = &hulls[i];
                    let distance = hull2.distance_to_mesh(hull_i);
                    if distance < threshold {
                        let merged_mesh = hull2.merged_with(hull_i);
                        let merged_hull = merged_mesh.compute_convex_hull().unwrap();
                        cost_matrix[row_index] = cost::compute_concavity_hulls(
                            hull2,
                            hull_i,
                            &merged_hull,
                            self.parameters.seed,
                            self.parameters.resolution,
                            self.parameters.rv_k,
                        );
                        precost_matrix[row_index] =
                            f32::max(precost_matrix[p2] + min_cost, precost_matrix[i]);
                    } else {
                        cost_matrix[row_index] = f32::INFINITY;
                    }
                    row_index += i;
                }

                // Remove the row and column corresponding to the merged hull.
                let remove_index = ((cost_size - 1) * cost_size) >> 1;
                if p1 < cost_size {
                    row_index = (index * p1) >> 1;
                    let mut top_row = remove_index;
                    for i in 0..p1 {
                        if i != p2 {
                            cost_matrix[row_index] = cost_matrix[top_row];
                            precost_matrix[row_index] = precost_matrix[top_row];
                        }
                        row_index += 1;
                        top_row += 1;
                    }

                    row_index += p1;
                    top_row += 1;

                    for i in (p1 + 1)..cost_size {
                        cost_matrix[row_index] = cost_matrix[top_row];
                        precost_matrix[row_index] = precost_matrix[top_row];
                        row_index += i;
                        top_row += 1;
                    }
                }

                // Remove the last row and column.
                cost_matrix.truncate(remove_index);
                precost_matrix.truncate(remove_index);
            }
        }

        h
    }

    /// Simplifies each convex hull to have at most `max_vertices` vertices.
    ///
    /// This is a hard limit for limiting the number of vertices in the hulls,
    /// which can be important for performance reasons or to meet hull size constraints
    /// in physics engines. Note that decimating hulls too aggressively can degrade
    /// the shapes of the hulls or even leave gaps between them.
    ///
    /// `max_vertices` is clamped to at least `4`. Hulls that are already small enough
    /// are left untouched.
    pub fn decimate_convex_hulls(&self, hulls: &mut [IndexedMesh], max_vertices: u32) {
        let max_vertices = max_vertices.max(4);

        hulls.par_iter_mut().for_each(|hull| {
            // Decimation rebuilds the hull from the points it leaves behind, so aiming at the limit
            // normally lands under it, but just in case, we aim lower if needed.
            let mut target = max_vertices;
            while hull.vertices.len() > max_vertices as usize && target >= 4 {
                hull.decimate_convex_hull(target);
                target /= 2;
            }
        });
    }

    /// Grows each pair of convex hulls that share a face through that face by `margin`,
    /// making them overlap slightly instead of resting exactly against each other.
    ///
    /// See [`IndexedMesh::extrude_convex_hull`] for details.
    pub fn extrude_convex_hulls(&self, hulls: &mut [IndexedMesh], margin: f32) {
        /// The distance below which two hulls are considered to be touching.
        const TOUCHING_DISTANCE: f32 = 1e-4;

        for i in 0..hulls.len() {
            for j in (i + 1)..hulls.len() {
                // Extruding moves vertices, so each pair is tested against the current
                // state of both hulls, not the one they had before earlier extrusions.
                let (before, after) = hulls.split_at_mut(j);
                let (hull1, hull2) = (&mut before[i], &mut after[0]);

                if hull1.distance_to_mesh(hull2) >= TOUCHING_DISTANCE {
                    continue;
                }

                // Only hulls that meet along a shared face are extruded, and only
                // along the normal of that face.
                if let Some(plane) = hull1.find_convex_separating_face_plane(hull2) {
                    hull1.extrude_convex_hull(&plane, margin);
                    hull2.extrude_convex_hull(&plane, margin);
                }
            }
        }
    }

    /// Decomposes a mesh into approximately convex parts using the CoACD algorithm.
    ///
    /// Returns a vector of convex hulls representing the decomposed parts.
    pub fn decompose(&self, mesh: &IndexedMesh) -> Vec<IndexedMesh> {
        let mut mesh = mesh.clone();

        mesh.merge_duplicate_vertices();

        // Normalize the mesh to improve numerical stability.
        let original_aabb = point_cloud::normalize_point_cloud(&mut mesh.vertices);

        // Align the mesh with its principal axes if PCA is enabled.
        // TODO: This doesn't really work?
        let mut pca = self
            .parameters
            .pca
            .then(|| point_cloud::Pca::try_from_points(&mesh.vertices, 1e-6).ok())
            .flatten();
        if let Some(pca) = &mut pca {
            pca.apply_transform(&mut mesh.vertices);
        }

        // Decompose each connected component independently. The tree search could separate
        // disjoint parts on its own, but only by spending iterations on cuts we can determine
        // directly from the mesh connectivity.
        //
        // Note that this happens after normalization so that all components share the same
        // scale, and the concavity threshold retains its meaning relative to the whole input.
        // TODO: It could be more accurate to normalize each component separately.
        //       Combined with a "real-world" concavity threshold, this could also
        //       produce scale-independent results.
        let mut input_parts = if self.parameters.split_connected_components {
            mesh.split_connected_components()
        } else {
            vec![mesh]
        };
        let mut hull_parts: Vec<IndexedMesh> = vec![];
        let mut mesh_parts: Vec<IndexedMesh> = vec![];

        while !input_parts.is_empty() {
            let results = core::mem::take(&mut input_parts)
                .into_par_iter()
                .map(|part| {
                    // Compute the convex hull.
                    let hull = part.compute_convex_hull().unwrap();

                    let mut rng = StdRng::seed_from_u64(self.parameters.seed);
                    let seed_dist = Uniform::<u64>::new(0, 1000).unwrap();
                    // Compute the concavity.
                    let concavity = cost::compute_concavity(
                        &part,
                        &hull,
                        // TODO: Random seed per part?
                        seed_dist.sample(&mut rng),
                        self.parameters.resolution,
                        self.parameters.rv_k,
                    );

                    if concavity > self.parameters.concavity_threshold {
                        // Find cutting plane using MCTS.
                        let mut tree =
                            mcts::MonteCarloTree::new(part.clone(), &self.parameters, &mut rng);

                        if let Some(best_plane) = tree.search(&self.parameters, &mut rng) {
                            // Split the part using the best plane.
                            let clip_result =
                                clip::clip(&part, &best_plane).expect("Failed to clip mesh");

                            // Add the resulting parts to the temporary list if they are non-empty.
                            let mut temp = vec![];
                            if !clip_result.positive_mesh.indices.is_empty() {
                                temp.push(clip_result.positive_mesh);
                            }
                            if !clip_result.negative_mesh.indices.is_empty() {
                                temp.push(clip_result.negative_mesh);
                            }
                            (Some(temp), vec![], vec![])
                        } else {
                            // If no plane was found, add the part to the output as is.
                            (None, vec![hull], vec![part])
                        }
                    } else {
                        // Part is sufficiently convex, add to output.
                        (None, vec![hull], vec![part])
                    }
                })
                .collect::<Vec<_>>();

            for (new_parts, new_hulls, new_meshes) in results {
                if let Some(new_parts) = new_parts {
                    input_parts.extend(new_parts);
                }
                hull_parts.extend(new_hulls);
                mesh_parts.extend(new_meshes);
            }
        }

        if self.parameters.merge_convex_hulls {
            // TODO: Don't hardcode the threshold here.
            self.merge_convex_hulls(&mesh_parts, &mut hull_parts, 0.01);
        }

        // If the hulls are still too complex, decimate them to the vertex budget.
        if let Some(max_vertices) = self.parameters.max_hull_vertices {
            self.decimate_convex_hulls(&mut hull_parts, max_vertices);
        }

        // Extrude the hulls through their shared faces so that they overlap slightly,
        if let Some(margin) = self.parameters.extrude_margin {
            self.extrude_convex_hulls(&mut hull_parts, margin);
        }

        // Recover the original scale and position of the hulls.
        for hull in &mut hull_parts {
            // Revert the PCA transformation if applied.
            if let Some(pca) = &mut pca {
                pca.revert_transform(&mut hull.vertices);
            }
            point_cloud::recover_point_cloud(&mut hull.vertices, &original_aabb);
        }

        hull_parts
    }
}
