//! Cheap evaluation of a candidate cutting plane.
//!
//! The tree search in [`mcts`](crate::mcts) spends most of its time computing
//! concavity costs of meshes for candidate planes. This can be done using [`clip`](crate::clip),
//! but for only the concavity cost, we can skip most of the expensive work and "probe" the cut,
//! calculating the volumes and vertices of the two pieces without actually building them as meshes.

use glam::Vec3A;

use crate::{Plane, PlaneSide, clip::ON_PLANE_EPSILON, collections::HashSet, mesh::IndexedMesh};

/// The minimum number of points that a convex hull can be built from.
const MIN_HULL_POINTS: usize = 4;

/// The fraction of the total volume that the smaller side of a cut must hold
/// for the cut to be worth scoring.
///
/// [`clip`](crate::clip) filters grazing planes out by producing an empty piece for them.
/// The probe never builds the pieces, so it has to recognise them by what they would enclose.
const MIN_SIDE_VOLUME_FRACTION: f32 = 1e-3;

/// The vertices and volume of one side of a mesh cut by a plane.
#[derive(Clone, Debug, Default)]
pub struct CutSide {
    /// The volume enclosed by this side.
    pub volume: f32,
    /// The points this side's convex hull is built from. This includes the vertices
    /// lying on this side of the plane, together with the points where the plane
    /// crosses the edges between the two sides.
    ///
    /// A vertex lying in the plane is given to both sides.
    pub points: Vec<Vec3A>,
}

impl CutSide {
    /// Returns `true` if this side holds too few points to enclose anything.
    #[inline]
    pub fn is_degenerate(&self) -> bool {
        self.points.len() < MIN_HULL_POINTS
    }

    /// Computes the volume of this side's convex hull.
    ///
    /// Returns `None` if the points do not span a volume a hull can be built from.
    #[inline]
    pub fn hull_volume(&self) -> Option<f32> {
        if self.is_degenerate() {
            return None;
        }
        let hull_volume = convex_hull(&self.points)?.signed_volume();
        (hull_volume.is_finite() && hull_volume > 0.0).then_some(hull_volume)
    }

    /// Computes this side's `r_v` concavity cost, scaled by `k`.
    ///
    /// Returns `None` if the points do not span a volume a hull can be built from.
    #[inline]
    pub fn cost(&self, k: f32) -> Option<f32> {
        Some(k * crate::cost::compute_rv_from_volumes(self.volume, self.hull_volume()?))
    }
}

/// The two sides of a mesh cut by a plane, with their volumes and hull points.
#[derive(Clone, Debug, Default)]
pub struct CutProbe {
    /// The side in front of the plane.
    pub positive: CutSide,
    /// The side behind the plane.
    pub negative: CutSide,
}

impl CutProbe {
    /// Returns `true` if this cut is not worth ranking, because the points of either side
    /// do not span a volume a hull can be built from, or one side is too thin.
    #[inline]
    pub fn is_degenerate(&self) -> bool {
        if self.positive.is_degenerate() || self.negative.is_degenerate() {
            return true;
        }
        let total = self.positive.volume + self.negative.volume;
        let thinner = self.positive.volume.min(self.negative.volume);
        total <= 0.0 || thinner < MIN_SIDE_VOLUME_FRACTION * total
    }

    /// Computes the `r_v` concavity cost of each side, scaled by `k`.
    ///
    /// Returns `None` if the points of either side do not span a volume a hull can be built from.
    #[inline]
    pub fn costs(&self, k: f32) -> Option<(f32, f32)> {
        if self.is_degenerate() {
            return None;
        }
        Some((self.positive.cost(k)?, self.negative.cost(k)?))
    }
}

/// Computes the convex hull of `points`.
fn convex_hull(points: &[Vec3A]) -> Option<IndexedMesh> {
    let hull = quickhull::ConvexTriangleMesh::try_from_points(points, None).ok()?;
    let (vertices, indices) = hull.into_parts();
    Some(IndexedMesh { vertices, indices })
}

/// Computes the `r_v` cost of the worse of the two pieces `plane` would cut `mesh` into.
///
/// Returns `None` for a plane that does not properly separate the mesh.
#[inline]
pub fn probe_cut_cost(mesh: &IndexedMesh, plane: &Plane, k: f32) -> Option<f32> {
    let (positive, negative) = probe_cut(mesh, plane).costs(k)?;
    Some(positive.max(negative))
}

/// Cuts `mesh` with `plane` and reports the volume and hull points of each side,
/// without building either side as a mesh.
///
/// See the [module-level documentation](crate::probe) for how this differs from [`clip`](crate::clip).
pub fn probe_cut(mesh: &IndexedMesh, plane: &Plane) -> CutProbe {
    let normal = plane.normal();

    // The origin the volumes are measured from.
    // By placing the origin on the cutting plane, the cap that closes the pieces
    // contributes zero volume, so we can skip building it and save a lot of work.
    let origin = -plane.d() * normal / normal.length_squared().max(f32::MIN_POSITIVE);

    // How far each vertex lies from the plane.
    let distances: Vec<f32> = mesh
        .vertices
        .iter()
        .map(|&v| normal.dot(v) + plane.d())
        .collect();

    let mut probe = CutProbe::default();

    // Which side each vertex ends up on.
    let mut in_positive = vec![false; mesh.vertices.len()];
    let mut in_negative = vec![false; mesh.vertices.len()];

    // The edges the plane has been found to cross.
    let mut crossed = HashSet::<[u32; 2]>::default();

    // The polygon a single triangle is cut down to. Either side of a plane cut
    // leaves at most four corners.
    let mut polygon: [Vec3A; 4] = [Vec3A::ZERO; 4];

    for tri in &mesh.indices {
        let index = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
        let v = [
            mesh.vertices[index[0]],
            mesh.vertices[index[1]],
            mesh.vertices[index[2]],
        ];
        let d = [
            distances[index[0]],
            distances[index[1]],
            distances[index[2]],
        ];

        // A triangle lying entirely on the plane encloses nothing on either side,
        // and belongs to whichever piece it faces.
        if d.iter().all(|d| d.abs() <= ON_PLANE_EPSILON) {
            let side = if plane.cut_side(v[0], v[1], v[2]) == PlaneSide::Back {
                &mut in_negative
            } else {
                &mut in_positive
            };
            for &i in &index {
                side[i] = true;
            }
            continue;
        }

        // Clip the triangle, and add the volume of the polygon that remains on each side.
        let len = clip_triangle(&v, &d, true, &mut polygon);
        if len >= 3 {
            probe.positive.volume += enclosed_volume(&polygon[..len], origin);
            for i in 0..3 {
                if d[i] >= -ON_PLANE_EPSILON {
                    in_positive[index[i]] = true;
                }
            }
        }
        let len = clip_triangle(&v, &d, false, &mut polygon);
        if len >= 3 {
            probe.negative.volume += enclosed_volume(&polygon[..len], origin);
            for i in 0..3 {
                if d[i] <= ON_PLANE_EPSILON {
                    in_negative[index[i]] = true;
                }
            }
        }

        // Record the points where the plane crosses the triangle's edges.
        // Each edge is crossed at most once, and the crossing belongs to both sides.
        for i in 0..3 {
            let j = (i + 1) % 3;
            if (d[i] > ON_PLANE_EPSILON && d[j] < -ON_PLANE_EPSILON)
                || (d[i] < -ON_PLANE_EPSILON && d[j] > ON_PLANE_EPSILON)
            {
                let edge = if tri[i] < tri[j] {
                    [tri[i], tri[j]]
                } else {
                    [tri[j], tri[i]]
                };
                if crossed.insert(edge) {
                    let crossing = v[i] + (d[i] / (d[i] - d[j])) * (v[j] - v[i]);
                    probe.positive.points.push(crossing);
                    probe.negative.points.push(crossing);
                }
            }
        }
    }

    // Add the vertices that lie on each side of the plane to that side's hull points.
    for (i, &vertex) in mesh.vertices.iter().enumerate() {
        if in_positive[i] {
            probe.positive.points.push(vertex);
        }
        if in_negative[i] {
            probe.negative.points.push(vertex);
        }
    }

    probe
}

/// Computes the volume that `polygon` encloses, measured from `origin`.
#[inline]
fn enclosed_volume(polygon: &[Vec3A], origin: Vec3A) -> f32 {
    let Some(&first) = polygon.first() else {
        return 0.0;
    };
    let a = first - origin;

    let mut volume = 0.0;
    for corner in polygon.windows(2).skip(1) {
        let b = corner[0] - origin;
        let c = corner[1] - origin;
        volume += a.dot(b.cross(c)) / 6.0;
    }
    volume
}

/// Clips the triangle `v`, whose vertices lie at signed distances `d` from the plane,
/// writing the corners of the polygon left on the requested side into `out`,
/// and returning how many corners were written.
///
/// A vertex on the plane belongs to both sides, so a triangle that only touches the plane
/// will be returned as a triangle on both sides.
#[inline]
fn clip_triangle(v: &[Vec3A; 3], d: &[f32; 3], front: bool, out: &mut [Vec3A; 4]) -> usize {
    let sign = if front { 1.0 } else { -1.0 };
    let mut len = 0;

    for i in 0..3 {
        let j = (i + 1) % 3;
        let (di, dj) = (sign * d[i], sign * d[j]);

        if di >= -ON_PLANE_EPSILON {
            out[len] = v[i];
            len += 1;
        }

        // Only an edge that properly crosses the plane contributes a crossing.
        if (di > ON_PLANE_EPSILON && dj < -ON_PLANE_EPSILON)
            || (di < -ON_PLANE_EPSILON && dj > ON_PLANE_EPSILON)
        {
            out[len] = v[i] + (di / (di - dj)) * (v[j] - v[i]);
            len += 1;
        }
    }

    len
}
