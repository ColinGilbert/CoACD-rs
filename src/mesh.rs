//! Indexed 3D triangle mesh.

use glam::Vec3A;
use hashbrown::hash_map::Entry;
use kiddo::{ImmutableKdTree, SquaredEuclidean};
use obvhs::{aabb::Aabb, triangle::Triangle};
use quickhull::ConvexHull3dError;
use rand::{RngExt, SeedableRng, distr::Uniform, rngs::StdRng};

use crate::{Plane, PlaneSide, collections::HashMap, hashable_partial_eq::HashablePartialEq, math};

/// A 3D triangle mesh represented by vertices and indices.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IndexedMesh {
    /// The vertices of the mesh.
    pub vertices: Vec<Vec3A>,
    /// The indices of the mesh.
    pub indices: Vec<[u32; 3]>,
}

impl IndexedMesh {
    /// Clears the mesh data.
    #[inline]
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// Returns `true` if the mesh has no vertices or no indices.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }

    /// Returns an iterator over the triangles of the mesh in the order of the index buffer.
    #[inline]
    pub fn triangles(&self) -> impl Iterator<Item = Triangle> {
        self.indices.iter().map(|tri| Triangle {
            v0: self.vertices[tri[0] as usize],
            v1: self.vertices[tri[1] as usize],
            v2: self.vertices[tri[2] as usize],
        })
    }

    /// Computes the axis-aligned bounding box (AABB) of the mesh.
    #[inline]
    pub fn compute_aabb(&self) -> Aabb {
        Aabb::from_points(&self.vertices)
    }

    /// Computes the convex hull of the mesh.
    #[inline]
    pub fn compute_convex_hull(&self) -> Result<IndexedMesh, ConvexHull3dError> {
        if self.vertices.len() < 4 {
            return Ok(IndexedMesh::default());
        }
        quickhull::ConvexTriangleMesh::try_from_points(&self.vertices, None).map(|hull| {
            let (vertices, indices) = hull.into_parts();
            IndexedMesh { vertices, indices }
        })
    }

    /// Merges this mesh with another mesh, returning a new mesh.
    ///
    /// The vertices and indices of the other mesh are appended to this mesh.
    /// The indices of the other mesh are offset by the number of vertices in this mesh.
    #[inline]
    pub fn merged_with(&self, other: &IndexedMesh) -> IndexedMesh {
        let mut merged = self.clone();
        let base_index = merged.vertices.len() as u32;
        merged.vertices.extend_from_slice(&other.vertices);
        merged.indices.extend(other.indices.iter().map(|tri| {
            [
                tri[0] + base_index,
                tri[1] + base_index,
                tri[2] + base_index,
            ]
        }));
        merged
    }

    /// Merges all duplicate vertices and adjusts the index buffer accordingly.
    pub fn merge_duplicate_vertices(&mut self) {
        let mut vtx_to_id = HashMap::default();
        let mut new_vertices = Vec::with_capacity(self.vertices.len());
        let mut new_indices = Vec::with_capacity(self.indices.len());

        fn resolve_coord_id(
            coord: &Vec3A,
            vtx_to_id: &mut HashMap<HashablePartialEq<Vec3A>, u32>,
            new_vertices: &mut Vec<Vec3A>,
        ) -> u32 {
            let key = HashablePartialEq::new(*coord);
            let id = match vtx_to_id.entry(key) {
                Entry::Occupied(entry) => entry.into_mut(),
                Entry::Vacant(entry) => entry.insert(new_vertices.len() as u32),
            };

            if *id == new_vertices.len() as u32 {
                new_vertices.push(*coord);
            }

            *id
        }

        for [t0, t1, t2] in self.indices.iter().copied() {
            let va = resolve_coord_id(
                &self.vertices[t0 as usize],
                &mut vtx_to_id,
                &mut new_vertices,
            );
            let vb = resolve_coord_id(
                &self.vertices[t1 as usize],
                &mut vtx_to_id,
                &mut new_vertices,
            );
            let vc = resolve_coord_id(
                &self.vertices[t2 as usize],
                &mut vtx_to_id,
                &mut new_vertices,
            );
            new_indices.push([va, vb, vc]);
        }

        new_vertices.shrink_to_fit();

        self.vertices = new_vertices;
        self.indices = new_indices;
    }

    /// Splits the mesh into its connected components, returning one mesh per component.
    ///
    /// Two triangles belong to the same component if they share a vertex *index*.
    /// Call [`merge_duplicate_vertices`](Self::merge_duplicate_vertices) first if the mesh
    /// may contain duplicated vertex positions.
    ///
    /// Vertices that are not referenced by any triangle are discarded.
    /// If the mesh is [empty](Self::is_empty), an empty vector is returned.
    pub fn split_connected_components(&self) -> Vec<IndexedMesh> {
        if self.is_empty() {
            return Vec::new();
        }

        // Union-find over vertex indices, with path halving.
        fn find(parent: &mut [u32], mut index: u32) -> u32 {
            while parent[index as usize] != index {
                parent[index as usize] = parent[parent[index as usize] as usize];
                index = parent[index as usize];
            }
            index
        }

        fn union(parent: &mut [u32], a: u32, b: u32) {
            let (root_a, root_b) = (find(parent, a), find(parent, b));
            if root_a != root_b {
                parent[root_b as usize] = root_a;
            }
        }

        let mut parent: Vec<u32> = (0..self.vertices.len() as u32).collect();

        for [t0, t1, t2] in self.indices.iter().copied() {
            union(&mut parent, t0, t1);
            union(&mut parent, t0, t2);
        }

        // Gather the triangles of each component, remapping vertex indices.
        // Each vertex belongs to exactly one component.
        let mut component_of_root = HashMap::<u32, usize>::default();
        let mut components: Vec<IndexedMesh> = Vec::new();
        let mut vertex_map = vec![u32::MAX; self.vertices.len()];

        for triangle in self.indices.iter().copied() {
            let root = find(&mut parent, triangle[0]);
            let component_index = *component_of_root.entry(root).or_insert_with(|| {
                components.push(IndexedMesh::default());
                components.len() - 1
            });
            let component = &mut components[component_index];

            let mut new_triangle = [0; 3];
            for (i, vertex_index) in triangle.iter().copied().enumerate() {
                let mapped = &mut vertex_map[vertex_index as usize];
                if *mapped == u32::MAX {
                    *mapped = component.vertices.len() as u32;
                    component
                        .vertices
                        .push(self.vertices[vertex_index as usize]);
                }
                new_triangle[i] = *mapped;
            }
            component.indices.push(new_triangle);
        }

        components
    }

    /// Computes the surface area of the mesh.
    #[inline]
    pub fn surface_area(&self) -> f32 {
        self.indices
            .iter()
            .map(|tri| {
                let v0 = self.vertices[tri[0] as usize];
                let v1 = self.vertices[tri[1] as usize];
                let v2 = self.vertices[tri[2] as usize];
                math::triangle_area(v0, v1, v2)
            })
            .sum()
    }

    /// Computes the signed volume of the mesh.
    ///
    /// Returns a positive value if the mesh is oriented counter-clockwise,
    /// and a negative value if it is oriented clockwise.
    #[inline]
    pub fn signed_volume(&self) -> f32 {
        // Compute the signed volume of the mesh using the divergence theorem.
        self.indices
            .iter()
            .map(|tri| {
                let v0 = self.vertices[tri[0] as usize];
                let v1 = self.vertices[tri[1] as usize];
                let v2 = self.vertices[tri[2] as usize];
                math::tetrahedron_signed_volume(v0, v1, v2)
            })
            .sum()
    }

    /// Finds a separating plane between this convex mesh and another convex mesh, if one exists.
    /// Only the faces of `self` are considered as potential separating planes.
    ///
    /// A separating plane is a plane that divides the space into two half-spaces,
    /// such that all vertices of this mesh are on one side of the plane,
    /// and all vertices of the other mesh are on the opposite side.
    pub fn find_convex_separating_face_plane(&self, other: &IndexedMesh) -> Option<Plane> {
        let mut plane_found = false;

        // Vertices shared by two adjacent hulls lie exactly on the separating plane in exact
        // arithmetic, but their computed signed distance is only accurate to a few ulps.
        // Scale the tolerance by how far the geometry actually reaches from the origin.
        let aabb = self.compute_aabb();
        let extent = aabb.max.abs().max(aabb.min.abs()).max_element().max(1.0);
        let epsilon = extent * f32::EPSILON * 32.0;

        // Check all triangles in `self` as potential separating planes.
        // TODO: Should we pick the mesh with fewer faces to iterate over?
        for tri in &self.indices {
            let v0 = self.vertices[tri[0] as usize];
            let v1 = self.vertices[tri[1] as usize];
            let v2 = self.vertices[tri[2] as usize];
            let normal = math::triangle_normal(v0, v1, v2);
            let plane = Plane::from_point_and_normal(v0, normal);

            // Find the side of the first vertex in `self` that is not on the plane.
            let mut side1 = PlaneSide::OnPlane;
            for v in self.vertices.iter().copied() {
                let side = plane.side(v, epsilon);
                if side != PlaneSide::OnPlane {
                    side1 = side;
                    plane_found = true;
                    break;
                }
            }

            // Check if all vertices in `other` are on the opposite side of the plane.
            for v in other.vertices.iter().copied() {
                let side = plane.side(v, epsilon);
                if !plane_found || side == side1 {
                    plane_found = false;
                    break;
                }
            }

            // If all vertices in `other` are on the opposite side of the plane,
            // we have found a separating plane.
            if plane_found {
                return Some(plane);
            }
        }

        None
    }

    /// Simplifies this convex hull until it has at most `max_vertices` vertices.
    ///
    /// The shortest edge is repeatedly collapsed, replacing its two endpoints with their
    /// midpoint, until few enough vertices remain. The hull is then recomputed from the
    /// surviving points, so the result stays convex, but it is neither contained in nor
    /// guaranteed to contain the original hull.
    ///
    /// `max_vertices` is clamped to at least `4`. Meshes that are already small enough
    /// are left untouched.
    ///
    /// Note that this assumes the mesh is a convex hull, with each edge shared by
    /// exactly two triangles.
    pub fn decimate_convex_hull(&mut self, max_vertices: u32) {
        // A convex hull needs at least a tetrahedron's worth of vertices.
        let max_vertices = (max_vertices as usize).max(4);

        if self.vertices.len() <= max_vertices {
            return;
        }

        // Collapsing an edge appends the midpoint, so the point list only grows.
        // The removed endpoints are masked out instead.
        let mut points = self.vertices.clone();
        let mut removed = vec![false; points.len()];

        // Collect all edges of the mesh, with their squared lengths as costs.
        // Edges are treated as undirected, with the larger index first.
        let mut edges: Vec<(f32, [u32; 2])> = Vec::with_capacity(self.indices.len() * 3 / 2);
        for tri in &self.indices {
            for j in 0..3 {
                let (a, b) = (tri[j], tri[(j + 1) % 3]);
                if a > b {
                    let cost = points[a as usize].distance_squared(points[b as usize]);
                    edges.push((cost, [a, b]));
                }
            }
        }

        // Each collapse removes two points and adds one.
        let mut vertex_count = points.len();

        while vertex_count > max_vertices {
            // Find the cheapest remaining edge, breaking ties by index for determinism.
            let Some((min_index, &(_, edge))) = edges
                .iter()
                .enumerate()
                .filter(|(_, (cost, _))| cost.is_finite())
                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)))
            else {
                // Every edge has been collapsed already.
                break;
            };

            let [a, b] = edge;
            let midpoint = 0.5 * (points[a as usize] + points[b as usize]);

            // Remove the endpoints and add the midpoint.
            removed[a as usize] = true;
            removed[b as usize] = true;
            points.push(midpoint);
            removed.push(false);

            let new_index = points.len() as u32 - 1;
            vertex_count -= 1;

            // Collapsed edges are marked with an infinite cost.
            edges[min_index].0 = f32::INFINITY;

            // Reconnect the edges of both endpoints to the midpoint and update their costs.
            for (cost, [first, second]) in &mut edges {
                if [*first, *second] == edge {
                    // A duplicate of the edge that was just collapsed.
                    *cost = f32::INFINITY;
                } else if *first == a || *first == b {
                    *first = new_index;
                    *cost = midpoint.distance_squared(points[*second as usize]);
                } else if *second == a || *second == b {
                    *second = *first;
                    *first = new_index;
                    *cost = midpoint.distance_squared(points[*second as usize]);
                }
            }
        }

        // Rebuild the hull from the surviving points.
        let surviving = IndexedMesh {
            vertices: points
                .into_iter()
                .zip(removed)
                .filter_map(|(point, removed)| (!removed).then_some(point))
                .collect(),
            indices: Vec::new(),
        };

        if let Ok(hull) = surviving.compute_convex_hull()
            && !hull.is_empty()
        {
            *self = hull;
        }
    }

    /// Grows this convex hull by moving the vertices that lie on `plane` a distance of
    /// `margin` away from it, along the plane normal.
    ///
    /// This is used to make hulls that share a face overlap slightly instead of being
    /// flush against each other, which helps avoid objects getting wedged between them
    /// in physics simulations. See [Stuck Inside] by Erin Catto.
    ///
    /// Note that this assumes the mesh is a convex hull. The hull is recomputed afterwards,
    /// as moving a vertex out of a face can leave the old triangulation non-convex.
    ///
    /// [Stuck Inside]: https://box2d.org/posts/2020/04/stuck-inside/
    pub fn extrude_convex_hull(&mut self, plane: &Plane, margin: f32) {
        // Vertices produced by clipping against the plane lie on it up to rounding,
        // so the tolerance only has to cover a few ulps of the hull's own extent.
        let aabb = self.compute_aabb();
        let epsilon = 1e-4 * aabb.diagonal().max_element();

        // A convex hull lies entirely on one side of any plane through one of its faces,
        // so the majority side tells us which way is inwards.
        let inward: i32 = self
            .vertices
            .iter()
            .map(|&v| plane.side(v, epsilon) as i32)
            .sum();
        let sign = if inward > 0 { 1.0 } else { -1.0 };
        let offset = -sign * margin * plane.normal();

        for vertex in &mut self.vertices {
            if plane.side(*vertex, epsilon) == PlaneSide::OnPlane {
                *vertex += offset;
            }
        }

        if let Ok(hull) = self.compute_convex_hull()
            && !hull.is_empty()
        {
            *self = hull;
        }
    }

    /// Samples points from the surface of the mesh.
    ///
    /// The sampling uses a low-discrepancy [`r2_sequence`] to ensure even coverage of the mesh surface.
    ///
    /// # Parameters
    ///
    /// - `seed`: Seed for the random number generator to ensure reproducibility.
    /// - `resolution`: Approximate number of points to sample from the mesh surface.
    /// - `base`: Base surface area used to adjust the number of samples based on the mesh's surface area.
    ///   If `base` is 0, the number of samples is not adjusted.
    /// - `min_samples`: Minimum number of samples to generate, regardless of surface area.
    /// - `plane`: Optional plane to exclude triangles that lie exactly on the plane.
    /// - `samples`: Output vector to store the sampled points.
    /// - `tri_indices`: Output vector to store the indices of the triangles from which the points were sampled.
    #[expect(clippy::too_many_arguments)]
    pub fn sample_boundary(
        &self,
        seed: u64,
        mut resolution: u32,
        base: f32,
        min_samples: u32,
        plane: Option<Plane>,
        samples: &mut Vec<[f32; 3]>,
        tri_indices: &mut Vec<usize>,
    ) {
        debug_assert_eq!(samples.len(), tri_indices.len());

        if resolution == 0 {
            return;
        }
        let surface_area = self.surface_area();

        if base != 0.0 {
            // Adjust the resolution based on the surface area to maintain a consistent density of samples.
            resolution = ((resolution as f32 * (surface_area / base)) as u32).max(min_samples);
        }

        // Seeded from `seed`, so sampling is deterministic for a given seed.
        let mut rng = StdRng::seed_from_u64(seed);
        let offset_dist = Uniform::<f32>::new(0.0, 1.0).unwrap();

        for (i, tri) in self.indices.iter().enumerate() {
            let v0 = self.vertices[tri[0] as usize];
            let v1 = self.vertices[tri[1] as usize];
            let v2 = self.vertices[tri[2] as usize];

            // Skip triangles that lie exactly on the plane (if provided).
            if plane.is_some_and(|p| {
                p.side(v0, 1e-3) == PlaneSide::OnPlane
                    && p.side(v1, 1e-3) == PlaneSide::OnPlane
                    && p.side(v2, 1e-3) == PlaneSide::OnPlane
            }) {
                continue;
            }

            let area = math::triangle_area(v0, v1, v2);

            // Determine the number of samples for this triangle based on its area.
            let num_samples = if self.indices.len() as u32 > resolution {
                u32::max(
                    (i as u32).is_multiple_of(self.indices.len() as u32 / resolution) as u32,
                    (resolution as f32 * area / surface_area) as u32,
                )
            } else {
                u32::max(
                    (i % 2 == 0) as u32,
                    (resolution as f32 * area / surface_area) as u32,
                )
            };

            // A per-triangle starting offset into the R2 sequence. This must be fractional,
            // as the sequence is taken modulo 1, so an integer offset would cancel out entirely.
            let offset = rng.sample(offset_dist);

            for k in 0..num_samples {
                // Here, the C++ implementation uses quasirandom i4_sobol samples for even coverage,
                // and uniform random samples for every third sample to add some noise.
                //
                // We deviate from that by using a low-discrepancy R2 sequence for all samples.
                // This gives us even coverage with minimal noise or artifacts, while being
                // much simpler and faster to compute.
                let [a, b] = r2_sequence(k, offset);

                // Barycentric coordinates
                let sqrt_a = a.sqrt();
                let p = (1.0 - sqrt_a) * v0 + (sqrt_a * (1.0 - b)) * v1 + (sqrt_a * b) * v2;

                samples.push(p.to_array());
                tri_indices.push(i);
            }
        }
    }

    /// Computes the minimum distance from the points of this mesh to another mesh.
    #[inline]
    pub fn distance_to_mesh(&self, mesh: &IndexedMesh) -> f32 {
        let points1: Vec<[f32; 3]> = self.vertices.iter().map(|v| v.to_array()).collect();
        let points2: Vec<[f32; 3]> = mesh.vertices.iter().map(|v| v.to_array()).collect();

        let tree2: ImmutableKdTree<f32, 3> = ImmutableKdTree::new_from_slice(&points2);

        // The squared minimum of the minimum distances.
        let mut min_dist_sq = f32::INFINITY;

        // For each point in `self`, compute the minimum distance to `mesh`.
        for &p in &points1 {
            let nearest = tree2.nearest_one::<SquaredEuclidean>(&p);
            min_dist_sq = min_dist_sq.min(nearest.distance);
        }

        min_dist_sq.sqrt()
    }
}

/// R2 sequence in 2D, as described in "The Unreasonable Effectiveness of Quasirandom Sequences"
/// https://extremelearning.com.au/unreasonable-effectiveness-of-quasirandom-sequences/
///
/// `offset` is the starting point of the sequence, and must be in `[0, 1)`.
fn r2_sequence(n: u32, offset: f32) -> [f32; 2] {
    // Inverse of the plastic constant.
    const FRAC_1_PLASTIC: f32 = 0.754_877_7;
    /// Square of the inverse of the plastic constant.
    const FRAC_1_PLASTIC_SQUARED: f32 = 0.569_840_3;
    debug_assert!((0.0..1.0).contains(&offset));
    [
        (offset + FRAC_1_PLASTIC * n as f32).fract(),
        (offset + FRAC_1_PLASTIC_SQUARED * n as f32).fract(),
    ]
}
