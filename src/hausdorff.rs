//! [Hausdorff distances] between two meshes.
//!
//! The Hausdorff distance is a measure of how far two subsets of a metric space are from each other.
//! In this context, the two subsets are the surfaces of two 3D meshes.
//!
//! [Hausdorff distances]: https://en.wikipedia.org/wiki/Hausdorff_distance

use core::time::Duration;

use glam::Vec3A;
use obvhs::{
    BvhBuildParams,
    aabb::Aabb,
    bvh2::{Bvh2, builder::build_bvh2_from_tris, node::Bvh2Node},
    triangle::Triangle,
};

use crate::mesh::IndexedMesh;

/// Preset used for BVH builds.
const BUILD_PARAMS: BvhBuildParams = BvhBuildParams::fast_build();

/// The squared distance below which a sample is considered to lie on the surface.
const DISTANCE_TOLERANCE_SQ: f32 = 1e-14;

/// A [bounding volume hierarchy] over the triangles of a mesh, for finding the distance from a
/// point to the closest of them.
///
/// [bounding volume hierarchy]: https://en.wikipedia.org/wiki/Bounding_volume_hierarchy
pub struct MeshBvh {
    bvh: Bvh2,
    /// The triangles of the mesh in the order of the corresponding BVH.
    ///
    /// Stored for contiguous access during traversal.
    triangles: Vec<Triangle>,
}

impl MeshBvh {
    /// Builds a hierarchy over the triangles of `mesh`.
    pub fn new(mesh: &IndexedMesh) -> Self {
        let triangles: Vec<Triangle> = mesh.triangles().collect();

        if triangles.is_empty() {
            return Self {
                bvh: Bvh2::default(),
                triangles,
            };
        }

        let bvh = build_bvh2_from_tris(&triangles, BUILD_PARAMS, &mut Duration::default());
        let ordered = bvh
            .primitive_indices
            .iter()
            .map(|&index| triangles[index as usize])
            .collect();

        Self {
            bvh,
            triangles: ordered,
        }
    }

    /// Returns the squared distance from `point` to the closest triangle, but only if it is
    /// greater than `min_distance_sq`, otherwise returns `None`.
    fn closest_distance_squared(
        &self,
        point: Vec3A,
        min_distance_sq: f32,
        stack: &mut Vec<(u32, f32)>,
    ) -> Option<f32> {
        if self.bvh.nodes.is_empty() {
            return None;
        }

        // The closest triangle found so far.
        let mut closest_sq = f32::INFINITY;
        stack.clear();

        let root_node = &self.bvh.nodes[0];
        if root_node.is_leaf() {
            return self
                .test_leaf(root_node, point, min_distance_sq, &mut closest_sq)
                .then(|| {
                    (closest_sq > min_distance_sq && closest_sq.is_finite()).then_some(closest_sq)
                })
                .flatten();
        }
        let mut current_node_index = root_node.first_index;

        loop {
            let right_index = current_node_index as usize + 1;
            assert!(right_index < self.bvh.nodes.len());
            // SAFETY: the assert above ensures the indices are in bounds.
            let mut near = unsafe { self.bvh.nodes.get_unchecked(current_node_index as usize) };
            let mut far = unsafe { self.bvh.nodes.get_unchecked(right_index) };

            let mut near_distance_sq = distance_squared_to_aabb(point, near.aabb());
            let mut far_distance_sq = distance_squared_to_aabb(point, far.aabb());

            if near_distance_sq > far_distance_sq {
                core::mem::swap(&mut near_distance_sq, &mut far_distance_sq);
                core::mem::swap(&mut near, &mut far);
            }

            let descend_near = if near_distance_sq < closest_sq {
                if near.is_leaf() {
                    if !self.test_leaf(near, point, min_distance_sq, &mut closest_sq) {
                        return None;
                    }
                    false
                } else {
                    true
                }
            } else {
                false
            };

            let descend_far = if far_distance_sq < closest_sq {
                if far.is_leaf() {
                    if !self.test_leaf(far, point, min_distance_sq, &mut closest_sq) {
                        return None;
                    }
                    false
                } else {
                    true
                }
            } else {
                false
            };

            match (descend_near, descend_far) {
                (true, true) => {
                    current_node_index = near.first_index;
                    stack.push((far.first_index, far_distance_sq));
                }
                (true, false) => current_node_index = near.first_index,
                (false, true) => current_node_index = far.first_index,
                (false, false) => loop {
                    let Some((next, distance_sq)) = stack.pop() else {
                        return (closest_sq > min_distance_sq && closest_sq.is_finite())
                            .then_some(closest_sq);
                    };
                    if distance_sq < closest_sq {
                        current_node_index = next;
                        break;
                    }
                },
            }
        }
    }

    /// Projects `point` onto each triangle of the leaf `node`, lowering `closest_sq`
    /// to the nearest of them.
    ///
    /// Returns `false` if any of the projections is within `min_distance_sq`.
    #[inline(always)]
    fn test_leaf(
        &self,
        node: &Bvh2Node,
        point: Vec3A,
        min_distance_sq: f32,
        closest_sq: &mut f32,
    ) -> bool {
        let first = node.first_index as usize;
        for triangle in &self.triangles[first..first + node.prim_count as usize] {
            let projection =
                crate::math::project_on_triangle_3d(triangle.v0, triangle.v1, triangle.v2, point);
            let distance_sq = point.distance_squared(projection);

            if distance_sq <= min_distance_sq {
                return false;
            }

            *closest_sq = closest_sq.min(distance_sq);
        }
        true
    }

    /// Returns the squared distance from the furthest of `samples` to the surface of the mesh,
    /// or `max_distance_sq` if none of them is further than that.
    ///
    /// This is the one-sided Hausdorff distance from the sampled surface to this one, squared.
    fn furthest_sample_distance_squared(
        &self,
        samples: &[[f32; 3]],
        mut max_distance_sq: f32,
    ) -> f32 {
        let mut stack = Vec::with_capacity(64);

        for sample in samples {
            let min_distance_sq = max_distance_sq.max(DISTANCE_TOLERANCE_SQ);
            if let Some(distance_sq) = self.closest_distance_squared(
                Vec3A::from_array(*sample),
                min_distance_sq,
                &mut stack,
            ) {
                max_distance_sq = distance_sq;
            }
        }

        max_distance_sq
    }
}

/// The squared distance from `point` to the closest point of `aabb`.
#[inline(always)]
fn distance_squared_to_aabb(point: Vec3A, aabb: &Aabb) -> f32 {
    (aabb.min - point)
        .max(point - aabb.max)
        .max(Vec3A::ZERO)
        .length_squared()
}

/// Computes the [Hausdorff distance] between two meshes from points
/// sampled over their surfaces.
///
/// Each sample is measured against the surface of the other mesh,
/// and the largest such distance is returned.
///
/// See the [module-level documentation](crate::hausdorff) for more details.
///
/// [Hausdorff distance]: https://en.wikipedia.org/wiki/Hausdorff_distance
pub fn face_hausdorff_distance(
    mesh1: &IndexedMesh,
    mesh2: &IndexedMesh,
    samples1: &[[f32; 3]],
    samples2: &[[f32; 3]],
) -> f32 {
    let bvh1 = MeshBvh::new(mesh1);
    let bvh2 = MeshBvh::new(mesh2);

    // The squared maximum of the minimum distances.
    let max_distance_sq = bvh1.furthest_sample_distance_squared(samples2, 0.0);
    let max_distance_sq = bvh2.furthest_sample_distance_squared(samples1, max_distance_sq);

    // TODO: Can we return the squared distance instead?
    max_distance_sq.sqrt()
}
