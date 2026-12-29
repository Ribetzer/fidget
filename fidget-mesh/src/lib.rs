//! Octree construction and meshing
//!
//! This module implements
//! [Manifold Dual Contouring](https://people.engr.tamu.edu/schaefer/research/dualsimp_tvcg.pdf),
//! to generate a triangle mesh from an implicit surface (or anything
//! implementing [`Shape`](fidget_core::shape::Shape)).
//!
//! The resulting meshes should be
//! - Manifold
//! - Watertight
//! - Preserving sharp features (corners / edges)
//!
//! However, they may contain self-intersections, and are not guaranteed to
//! catch thin features (below the sampling grid resolution).
//!
//! The resulting [`Mesh`] objects can be written out as STL files.
//!
//! Here's a full example, meshing a sphere:
//!
//! ```
//! use fidget_core::{
//!     context::Tree,
//!     vm::VmShape
//! };
//! use fidget_mesh::{Octree, Settings};
//!
//! let radius_squared = Tree::x().square()
//!     + Tree::y().square()
//!     + Tree::z().square();
//! let tree: Tree = radius_squared.sqrt() - 0.6;
//! let shape = VmShape::from(tree);
//! let bound_shape = shape.try_into().expect("no extra vars");
//! let settings = Settings {
//!     depth: 4,
//!     ..Default::default()
//! };
//! let o = Octree::build(&bound_shape, &settings).unwrap();
//! let mesh = o.walk_dual();
//!
//! // Open a file to write, e.g.
//! // let mut f = std::fs::File::create("out.stl")?;
//! # let mut f = vec![];
//! mesh.write_stl(&mut f)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
#![warn(missing_docs)]

mod builder;
mod cell;
mod codegen;
mod dc;
mod frame;
mod octree;
mod output;
mod qef;

use fidget_core::render::{CancelToken, ThreadPool};

#[doc(hidden)]
pub mod types;

// Re-export the main Octree type as public
pub use octree::Octree;

////////////////////////////////////////////////////////////////////////////////

/// An indexed 3D mesh
#[derive(Default, Debug)]
pub struct Mesh {
    /// Triangles, as indexes into [`self.vertices`](Self::vertices)
    pub triangles: Vec<nalgebra::Vector3<usize>>,
    /// Vertex positions
    pub vertices: Vec<nalgebra::Vector3<f32>>,
}

impl Mesh {
    /// Builds a new mesh
    pub fn new() -> Self {
        Self::default()
    }
}

/// Settings when building an octree and mesh
pub struct Settings<'a> {
    /// Depth to recurse in the octree
    pub depth: u8,

    /// Viewport to provide a world-to-model transform
    pub world_to_model: nalgebra::Matrix4<f32>,

    /// Thread pool to use for rendering
    ///
    /// If this is `None`, then rendering is done in a single thread; otherwise,
    /// the provided pool is used.
    pub threads: Option<&'a ThreadPool>,

    /// Token to cancel rendering
    pub cancel: CancelToken,

    /// Absolute tolerance for adaptive cell collapse, as an RMS distance in
    /// octree units (the `[-1, +1]` cube, so scale by the model half-extent to
    /// express it in model units).
    ///
    /// A cell collapses when the merged QEF fits its intersections to within
    /// this RMS distance, in addition to the existing relative test. **Zero
    /// disables it**, which reproduces the previous behaviour exactly.
    /// **Below zero, no cell collapses at all**: the mesh is as fine
    /// everywhere, and that of a part of a flat face still covers it. It is one
    /// to measure by: its vertices are on the edges and corners of the shape,
    /// a cell or two outside their own cell though that may be.
    ///
    /// WHY THIS EXISTS. Ju et al. 2002 §4 and Manifold Dual Contouring §V both
    /// specify simplification against an absolute error threshold; the relative
    /// test here has no such knob, and it degenerates. `QuadraticErrorSolver::
    /// solve` floors its residual at `1e-6`, and `LeafHermiteData::merge` takes
    /// the *minimum* residual over the eight children as the reference. Any
    /// child that fits perfectly is therefore pinned at the floor, and the
    /// comparison becomes an absolute threshold of `2e-6` — arrived at by
    /// accident and around a thousand times tighter than any geometric need.
    ///
    /// That is invisible for a smooth field, whose child residuals sit above the
    /// floor naturally. It bites hard for a field that fits exactly: measured on
    /// an exact polyhedral SDF, 86% of collapse rejections had the reference
    /// pinned at the floor while the merged fit was ~3 microns RMS, and adaptive
    /// simplification was effectively disabled (triangle count scaling at 4x per
    /// octree level instead of ~2.4x).
    pub qef_tolerance: f32,
}

impl Default for Settings<'_> {
    fn default() -> Self {
        Self {
            depth: 3,
            world_to_model: nalgebra::Matrix4::identity(),
            threads: Some(&ThreadPool::Global),
            cancel: CancelToken::new(),
            // Off by default, so this field is purely additive: an existing
            // caller gets byte-identical output.
            qef_tolerance: 0.0,
        }
    }
}
