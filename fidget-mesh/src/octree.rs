//! An octree data structure and implementation of Manifold Dual Contouring

use super::{
    Mesh, Settings,
    builder::MeshBuilder,
    cell::{Cell, CellIndex, CellVertex, Leaf},
    codegen::CELL_TO_VERT_TO_EDGES,
    frame::Frame,
    qef::QuadraticErrorSolver,
    types::{Axis, CellMask, Corner, Edge},
};
use fidget_core::{
    eval::Function,
    render::{RenderHandle, RenderHints, ThreadPool},
    shape::{
        BoundShape, Shape, ShapeBulkEval, ShapeBulkEvalError, ShapeTracingEval,
        ShapeTracingEvalError, ShapeVars,
    },
    types::Grad,
};
use std::collections::VecDeque;

/// Octree storing occupancy and vertex positions for Manifold Dual Contouring
#[derive(Debug)]
pub struct Octree {
    pub(crate) root: Cell<3>,
    pub(crate) cells: Vec<[Cell<3>; 8]>,

    /// Cell vertices, given as positions within the cell
    ///
    /// This is indexed by cell leaf index; the exact shape depends heavily on
    /// the number of intersections and vertices within each leaf.
    pub(crate) verts: Vec<CellVertex<3>>,

    /// `Settings::qef_tolerance`, carried here because `try_collapse` hangs off
    /// `Octree` rather than off the builder that holds the settings. Zero
    /// disables the absolute test, and less than zero every collapse.
    pub(crate) qef_tol: f32,
}

impl Octree {
    /// Builds an octree with the root marked as invalid
    pub(crate) fn new() -> Self {
        Octree {
            root: Cell::Invalid,
            cells: vec![],
            verts: vec![],
            qef_tol: 0.0,
        }
    }

    /// Builds an octree to the given depth
    ///
    /// The shape is evaluated on the region specified by `settings.bounds`.
    ///
    /// Returns `None` if processing is cancelled by the
    /// [`CancelToken`](fidget_core::render::CancelToken) in [`Settings`].
    pub fn build<F: Function + RenderHints + Clone>(
        b: &BoundShape<F, f32>,
        settings: &Settings,
    ) -> Option<Self> {
        let mut out = Self::build_inner(b, settings)?;

        // Apply the transform from [-1, +1] back to model space
        if settings.world_to_model != nalgebra::Matrix4::identity() {
            for v in &mut out.verts {
                let p: nalgebra::Point3<f32> = v.pos.into();
                let q = settings.world_to_model.transform_point(&p);
                v.pos = q.coords;
            }
        }
        Some(out)
    }

    /// Performs the inner work of evaluation
    ///
    /// # Panics
    /// If `shape` and `vars` are not compatible
    fn build_inner<F: Function + RenderHints + Clone>(
        b: &BoundShape<F, f32>,
        settings: &Settings,
    ) -> Option<Self> {
        let shape = b.shape();
        let vars = b.vars();
        if let Some(threads) = settings.threads {
            Self::build_inner_mt(shape, settings, vars, threads)
        } else {
            let mut eval = RenderHandle::new(shape.clone());
            let mut out = OctreeBuilder::new(settings, vars, eval.clone());
            let mut hermite = LeafHermiteData::default();
            if out.recurse(&mut eval, CellIndex::default(), &mut hermite) {
                Some(out.octree)
            } else {
                None
            }
        }
    }

    /// Multithreaded constructor
    fn build_inner_mt<F: Function + RenderHints + Clone>(
        shape: &Shape<F>,
        settings: &Settings,
        vars: &ShapeVars<f32>,
        threads: &ThreadPool,
    ) -> Option<Self> {
        let mut root = Octree::new();
        root.qef_tol = settings.qef_tolerance;
        let mut todo = VecDeque::new();
        todo.push_back(CellIndex::<3>::default());
        let mut fixup = vec![];
        let mut hermites = vec![];

        // We want a number of tasks that's significantly larger than our thread
        // count, so that we can fully saturate all cores even if tasks take
        // different amounts of time.
        let target_count = (8usize.pow(u32::from(settings.depth)))
            .min(threads.thread_count() * 10);
        while todo.len() < target_count {
            let next = todo.pop_front().unwrap();

            // Reserve new cells for the 8x children
            let index = root.cells.len();
            root.cells.push([Cell::Invalid; 8]);
            hermites.push([LeafHermiteData::default(); 8]);
            for i in Corner::<3>::iter() {
                let cell = next.child(index, i);
                todo.push_back(cell);
            }
            fixup.push((next, index));
        }

        use rayon::prelude::*;

        struct Output {
            cell: CellIndex<3>,
            octree: Octree,
            hermite: LeafHermiteData,
        }
        let mut rh = RenderHandle::new(shape.clone());
        let _ = rh.i_tape(&mut vec![]); // pre-populate interval tape
        let out = threads.run(|| {
            todo.par_iter()
                .map_init(
                    || {
                        let whole = rh.clone();
                        (OctreeBuilder::new(settings, vars, whole), rh.clone())
                    },
                    |(builder, eval), cell| {
                        let mut hermite = LeafHermiteData::default();
                        // Patch our cell so that it builds at index 0
                        let local_cell = CellIndex {
                            index: None,
                            ..*cell
                        };
                        if !builder.recurse(eval, local_cell, &mut hermite) {
                            return None;
                        }
                        // The next task of this builder's has the same tolerance
                        let octree = std::mem::replace(
                            &mut builder.octree,
                            Octree {
                                qef_tol: settings.qef_tolerance,
                                ..Octree::new()
                            },
                        );
                        Some(Output {
                            octree,
                            cell: *cell,
                            hermite,
                        })
                    },
                )
                .collect::<Option<Vec<_>>>()
        })?;

        // Copy hermite data into arrays, and compute cumulative offsets
        let mut cell_offsets = vec![root.cells.len()];
        let mut vert_offsets = vec![0];
        for o in &out {
            let (i, j) = o.cell.index.unwrap();
            hermites[i][j as usize] = o.hermite;
            let c = cell_offsets.last().unwrap() + o.octree.cells.len();
            cell_offsets.push(c);
            let v = vert_offsets.last().unwrap() + o.octree.verts.len();
            vert_offsets.push(v);
        }
        root.cells.reserve(*cell_offsets.last().unwrap());
        root.verts.reserve(*vert_offsets.last().unwrap());

        for (i, o) in out.into_iter().enumerate() {
            assert_eq!(cell_offsets[i], root.cells.len());
            assert_eq!(vert_offsets[i], root.verts.len());
            let remap_cell = |c| match c {
                Cell::Leaf(Leaf { mask, index }) => Cell::Leaf(Leaf {
                    mask,
                    index: index + vert_offsets[i],
                }),
                Cell::Branch { index } => Cell::Branch {
                    index: index + cell_offsets[i],
                },
                Cell::Full | Cell::Empty => c,
                Cell::Invalid => panic!(),
            };
            root.cells.extend(
                o.octree.cells.into_iter().map(|cs| cs.map(remap_cell)),
            );
            root.verts.extend(o.octree.verts);
            root[o.cell] = remap_cell(o.octree.root);
        }

        // Walk back up the tree, merging cells as we go
        for (cell, index) in fixup.into_iter().rev() {
            let h = hermites[index];
            root[cell] = root.check_done(
                cell,
                index,
                h,
                cell.index
                    .map(|(i, j)| &mut hermites[i][j as usize])
                    .unwrap_or(&mut LeafHermiteData::default()),
            );
        }
        Some(root)
    }

    /// Recursively walks the dual of the octree, building a mesh
    pub fn walk_dual(&self) -> Mesh {
        let mut mesh = MeshBuilder::default();

        mesh.cell(self, CellIndex::default());
        mesh.take()
    }

    pub(crate) fn is_leaf(&self, cell: CellIndex<3>) -> bool {
        match self[cell] {
            Cell::Leaf(..) | Cell::Full | Cell::Empty => true,
            Cell::Branch { .. } => false,
            Cell::Invalid => panic!(),
        }
    }

    /// Looks up the given child of a cell.
    ///
    /// If the cell is a leaf node, returns that cell instead.
    ///
    /// # Panics
    /// If the cell is [`Invalid`](Cell::Invalid)
    pub(crate) fn child<C: Into<Corner<3>>>(
        &self,
        cell: CellIndex<3>,
        child: C,
    ) -> CellIndex<3> {
        let child = child.into();

        match self[cell] {
            Cell::Leaf { .. } | Cell::Full | Cell::Empty => cell,
            Cell::Branch { index } => cell.child(index, child),
            Cell::Invalid => panic!(),
        }
    }

    /// Checks the set of 8 children starting at the given index for completion
    ///
    /// If all are empty or full, then pro-actively collapses the cells (freeing
    /// them if they're at the tail end of the array).
    fn check_done(
        &mut self,
        cell: CellIndex<3>,
        index: usize,
        hermite_data: [LeafHermiteData; 8],
        hermite: &mut LeafHermiteData, // output
    ) -> Cell<3> {
        // Check out the children
        let mut full_count = 0;
        let mut empty_count = 0;
        for cell in &self.cells[index] {
            match cell {
                Cell::Invalid => {
                    panic!("found invalid cell during meshing")
                }
                Cell::Full => {
                    full_count += 1;
                }
                Cell::Empty => {
                    empty_count += 1;
                }
                Cell::Branch { .. } => return Cell::Branch { index },
                Cell::Leaf(Leaf { .. }) => (),
            }
        }

        // If all of the branches are empty or full, then we're going to
        // record an Empty or Full cell in the parent and don't need the
        // 8x children.  Drop them by resizing the array
        let out = if full_count == 8 {
            Cell::Full
        } else if empty_count == 8 {
            Cell::Empty
        } else if let Some(leaf) =
            self.try_collapse(cell, index, hermite_data, hermite)
        {
            Cell::Leaf(leaf)
        } else {
            Cell::Branch { index }
        };

        // If we can collapse the cell, then we'll be recording an Empty / Full
        // / Leaf cell in the parent and don't need the 8x children.
        //
        // We can drop them if they happen to be at the tail end of the
        // octree; otherwise, we'll satisfy ourselves with setting them to
        // invalid.  We will always be at the tail end of the octree during
        // single-threaded evaluation, it's only during merging octrees from
        // multiple threads that we'd have cells midway through the array.
        if !matches!(out, Cell::Branch { .. }) {
            if index == self.cells.len() - 1 {
                self.cells.resize(index, [Cell::Invalid; 8]);
            } else {
                self.cells[index] = [Cell::Invalid; 8];
            }
        }
        out
    }

    /// Try to collapse the given cell
    ///
    /// Writes to `self.verts` and returns the leaf if successful; otherwise
    /// returns `None`.
    fn try_collapse(
        &mut self,
        cell: CellIndex<3>,
        index: usize,
        hermite_data: [LeafHermiteData; 8],
        hermite: &mut LeafHermiteData, // output
    ) -> Option<Leaf<3>> {
        if self.qef_tol < 0.0 {
            return None;
        }
        let mask = self.collapsible(index)?;
        *hermite = LeafHermiteData::merge(hermite_data)?;

        // Empty / full cells should never be produced here.  The
        // only way to get an empty / full cell is for all eight
        // corners to be empty / full; if that was the case, then
        // either:
        //
        // - The interior vertices match, in which case this should
        //   have been collapsed into a single empty / full cell
        // - The interior vertices *do not* match, in which case the
        //   cell should not be marked as collapsible.
        let (pos, new_err) = hermite.solve();

        // Absolute tolerance, as Ju et al. 2002 §4 and Manifold Dual Contouring
        // §V specify. `new_err` is a SUM of squared plane distances, so divide
        // by the intersection count to get a mean square and compare against an
        // RMS distance — otherwise the threshold would silently tighten as cells
        // accumulate more intersections toward the root.
        //
        // Strictly permissive: it can only accept collapses the relative test
        // rejected, and `qef_tol == 0` reproduces the old behaviour exactly.
        // See `Settings::qef_tolerance` for why the relative test alone
        // degenerates on a field that fits perfectly.
        let within_tol = if self.qef_tol > 0.0 {
            let n = hermite.intersection_count().max(1.0);
            new_err <= self.qef_tol * self.qef_tol * n
        } else {
            false
        };

        if (new_err >= hermite.qef_err * 2.0 && !within_tol)
            || !cell.bounds.contains(pos)
        {
            // NOTE: no mass-point fallback on the containment failure, and
            // deliberately NOT symmetric with `leaf`. There the alternative to
            // the mass point is a wild unconstrained vertex; here it is simply
            // not collapsing, which is always safe. Measured, falling back cost
            // worst-case accuracy 0.79mm -> 1.11mm on a chamfered cube in
            // exchange for halving triangle count. Refusing is correct.
            return None;
        }
        // Record the newly-collapsed leaf
        hermite.qef_err = new_err;

        let index = self.verts.len();
        self.verts.push(pos);

        // Install cell intersections, of which there must only
        // be one (since we only collapse manifold cells)
        let edges = &CELL_TO_VERT_TO_EDGES[mask.index()];
        debug_assert_eq!(edges.len(), 1);
        for e in edges[0] {
            let i = hermite.intersections[e.to_undirected().index()];
            self.verts.push(CellVertex { pos: i.pos.xyz() });
        }

        Some(Leaf { mask, index })
    }

    /// Checks whether the set of 8 cells beginning at `root` can be collapsed.
    ///
    /// Only topology is checked, based on the three predicates from "Dual
    /// Contouring of Hermite Data" (Ju et al, 2002), §4.1
    pub(crate) fn collapsible(&self, root: usize) -> Option<CellMask<3>> {
        // Copy cells to a local variable for simplicity
        let cells = self.cells[root];

        let mut mask = 0;
        for (i, &c) in cells.iter().enumerate() {
            let b = match c {
                Cell::Leaf(Leaf { mask, .. }) => {
                    if CELL_TO_VERT_TO_EDGES[mask.index()].len() > 1 {
                        return None;
                    }
                    (mask.index() & (1 << i) != 0) as u8
                }
                Cell::Empty => 0,
                Cell::Full => 1,
                Cell::Branch { .. } => return None,
                Cell::Invalid => panic!(),
            };
            mask |= b << i;
        }

        use super::frame::{XYZ, YZX, ZXY};
        for (t, u, v) in [XYZ::frame(), YZX::frame(), ZXY::frame()] {
            //  - The sign in the middle of a coarse edge must agree with the
            //    sign of at least one of the edge’s two endpoints.
            for i in 0..4 {
                let a = (u * ((i & 1) != 0)) | (v * ((i & 2) != 0));
                let b = a | t;
                let center = cells[a.index()].corner(b);

                if [a, b]
                    .iter()
                    .all(|v| ((mask & (1 << v.index())) != 0) != center)
                {
                    return None;
                }
            }

            //  - The sign in the middle of a coarse face must agree with the
            //    sign of at least one of the face’s four corners.
            for i in 0..2 {
                let a: Corner<3> = (t * (i & 1 == 0)).into();
                let b = a | u;
                let c = a | v;
                let d = a | u | v;

                let center = cells[a.index()].corner(d);

                if [a, b, c, d]
                    .iter()
                    .all(|v| ((mask & (1 << v.index())) != 0) != center)
                {
                    return None;
                }
            }
            //  - The sign in the middle of a coarse cube must agree with the
            //    sign of at least one of the cube’s eight corners.
            for _i in 0..1 {
                // Doing this in the t,u,v loop isn't strictly necessary, but it
                // preserves the structure nicely.
                let center = cells[0].corner(t | u | v);
                if (0..8).all(|v| ((mask & (1 << v)) != 0) != center) {
                    return None;
                }
            }
        }

        // The outer cell must not be empty or full at this point; if it was
        // empty or full and the other conditions had been met, then it should
        // have been collapsed already.
        debug_assert_ne!(mask, 255);
        debug_assert_ne!(mask, 0);

        // TODO: this check may not be necessary, because we're doing *manifold*
        // dual contouring; the collapsed cell can have multiple vertices.
        if CELL_TO_VERT_TO_EDGES[mask as usize].len() == 1 {
            Some(CellMask::new(mask))
        } else {
            None
        }
    }
}

impl std::ops::Index<CellIndex<3>> for Octree {
    type Output = Cell<3>;

    fn index(&self, i: CellIndex<3>) -> &Self::Output {
        match i.index {
            None => &self.root,
            Some((i, j)) => &self.cells[i][j as usize],
        }
    }
}

impl std::ops::IndexMut<CellIndex<3>> for Octree {
    fn index_mut(&mut self, i: CellIndex<3>) -> &mut Self::Output {
        match i.index {
            None => &mut self.root,
            Some((i, j)) => &mut self.cells[i][j as usize],
        }
    }
}

/// Data structure for an under-construction octree
pub(crate) struct OctreeBuilder<'a, F: Function + RenderHints> {
    /// In-construction octree
    pub(crate) octree: Octree,

    // Values stolen from settings
    cancel: fidget_core::render::CancelToken,
    world_to_model: Option<&'a nalgebra::Matrix4<f32>>,
    max_depth: u8,
    vars: &'a ShapeVars<f32>,

    /// The shape unsimplified, to be read outside the cell at hand
    whole: RenderHandle<F>,

    eval_float_slice: ShapeBulkEval<F::FloatSliceEval>,
    eval_interval: ShapeTracingEval<F::IntervalEval>,
    eval_grad_slice: ShapeBulkEval<F::GradSliceEval>,

    tape_storage: Vec<F::TapeStorage>,
    shape_storage: Vec<F::Storage>,
    workspace: F::Workspace,
}

impl<'a, F: Function + RenderHints> OctreeBuilder<'a, F> {
    /// Builds a new octree builder, which allocates data for 8 root cells
    pub(crate) fn new(
        settings: &'a Settings,
        vars: &'a ShapeVars<f32>,
        whole: RenderHandle<F>,
    ) -> Self {
        let world_to_model =
            if settings.world_to_model == nalgebra::Matrix4::identity() {
                None
            } else {
                Some(&settings.world_to_model)
            };
        Self {
            octree: Octree {
                qef_tol: settings.qef_tolerance,
                ..Octree::new()
            },

            cancel: settings.cancel.clone(),
            max_depth: settings.depth,
            world_to_model,
            whole,
            vars,

            eval_float_slice: Shape::<F>::new_float_slice_eval(),
            eval_grad_slice: Shape::<F>::new_grad_slice_eval(),
            eval_interval: Shape::<F>::new_interval_eval(),
            tape_storage: vec![],
            shape_storage: vec![],
            workspace: Default::default(),
        }
    }

    /// Recurse down the octree, building the given cell
    ///
    /// Writes to `self.o.cells[cell]`, which must be reserved
    ///
    /// If a leaf is written, then `hermite` is populated
    ///
    /// Returns `true` if recursion completed normally, or `false` if it was
    /// cancelled.
    #[must_use]
    fn recurse(
        &mut self,
        eval: &mut RenderHandle<F>,
        cell: CellIndex<3>,
        hermite: &mut LeafHermiteData,
    ) -> bool {
        if self.cancel.is_cancelled() {
            return false;
        }
        let (i, r) = match self.eval_interval.eval_raw(
            eval.i_tape(&mut self.tape_storage),
            cell.bounds[crate::types::X],
            cell.bounds[crate::types::Y],
            cell.bounds[crate::types::Z],
            self.world_to_model,
            self.vars,
        ) {
            Ok(v) => v,
            Err(ShapeTracingEvalError::MissingVar(..)) => unreachable!(),
        };
        self.octree[cell] = if i.upper() < 0.0 {
            Cell::Full
        } else if i.lower() > 0.0 {
            Cell::Empty
        } else {
            let sub_tape = if F::simplify_tree_during_meshing(cell.depth) {
                if let Some(trace) = r.as_ref() {
                    eval.simplify(
                        trace,
                        &mut self.workspace,
                        &mut self.shape_storage,
                        &mut self.tape_storage,
                    )
                } else {
                    eval
                }
            } else {
                eval
            };
            if cell.depth == self.max_depth as usize {
                self.leaf(sub_tape, cell, hermite)
            } else {
                // Reserve new cells for the 8x children
                let index = self.octree.cells.len();
                self.octree.cells.push([Cell::Invalid; 8]);
                let mut hermite_child = [LeafHermiteData::default(); 8];
                for i in Corner::<3>::iter() {
                    let cell = cell.child(index, i);
                    if !self.recurse(
                        sub_tape,
                        cell,
                        &mut hermite_child[i.index()],
                    ) {
                        return false;
                    }
                }

                // Figure out whether the children can be collapsed
                self.octree.check_done(cell, index, hermite_child, hermite)
            }
        };
        true
    }

    /// Evaluates the given leaf
    ///
    /// Writes the leaf vertex to `self.o.verts`, hermite data to
    /// `self.hermite`, and the leaf data to `self.leafs`.  Does **not** write
    /// anything to `self.o.cells`; the cell is returned instead.
    fn leaf(
        &mut self,
        eval: &mut RenderHandle<F>,
        cell: CellIndex<3>,
        hermite_cell: &mut LeafHermiteData,
    ) -> Cell<3> {
        let mut xs = [0.0; 8];
        let mut ys = [0.0; 8];
        let mut zs = [0.0; 8];
        for i in Corner::<3>::iter() {
            let [x, y, z] = cell.corner(i);
            xs[i.index()] = x;
            ys[i.index()] = y;
            zs[i.index()] = z;
        }

        let out = match self.eval_float_slice.eval_raw(
            eval.f_tape(&mut self.tape_storage),
            &xs,
            &ys,
            &zs,
            self.world_to_model,
            ShapeBulkEval::<F::FloatSliceEval>::var_value(self.vars),
        ) {
            Ok(v) => v,
            Err(
                ShapeBulkEvalError::MissingVar(..)
                | ShapeBulkEvalError::MismatchedVarSlices { .. },
            ) => unreachable!(),
        };
        debug_assert_eq!(out.len(), 8);
        let corners: [f32; 8] = std::array::from_fn(|i| out[i]);

        // Build a mask of active corners, which determines cell
        // topology / vertex count / active edges / etc.
        let mask = corners
            .iter()
            .enumerate()
            .filter(|(_i, v)| **v < 0.0)
            .fold(0, |acc, (i, _v)| acc | (1 << i));

        // Early exit if the cell is completely empty or full
        if mask == 0 {
            return Cell::Empty;
        } else if mask == 255 {
            return Cell::Full;
        }

        let mask = CellMask::new(mask);

        // Start and endpoints in 3D space for intersection searches
        let mut start = [nalgebra::Vector3::zeros(); 12];
        let mut end = [nalgebra::Vector3::zeros(); 12];
        let mut search = [EdgeSearch::default(); 12];
        let mut edge_count = 0;

        // Convert from the corner mask to start and end-points in 3D space,
        // relative to the cell bounds (i.e. as a `Matrix3<u16>`).
        for vs in CELL_TO_VERT_TO_EDGES[mask.index()].iter() {
            for e in *vs {
                // Find the axis that's being used by this edge
                let axis = e.start().index() ^ e.end().index();
                debug_assert_eq!(axis.count_ones(), 1);
                debug_assert!(axis < 8);

                // Pick a position closer to the filled side
                let (a, b) = if e.end().index() & axis != 0 {
                    (0, u16::MAX)
                } else {
                    (u16::MAX, 0)
                };

                // Convert the intersection to a 3D position
                let mut v = nalgebra::Vector3::zeros();
                let i = (axis.trailing_zeros() + 1) % 3;
                let j = (axis.trailing_zeros() + 2) % 3;
                v[i as usize] = if e.start() & Axis::new(1 << i) {
                    u16::MAX
                } else {
                    0
                };
                v[j as usize] = if e.start() & Axis::new(1 << j) {
                    u16::MAX
                } else {
                    0
                };

                v[axis.trailing_zeros() as usize] = a;
                start[edge_count] = v;
                v[axis.trailing_zeros() as usize] = b;
                end[edge_count] = v;
                search[edge_count] = EdgeSearch::new(
                    corners[e.start().index()],
                    corners[e.end().index()],
                );
                edge_count += 1;
            }
        }
        // Slice off the unused sections of the arrays
        let start = &start[..edge_count]; // always inside
        let end = &end[..edge_count]; // always outside
        let search = &mut search[..edge_count];

        // A step of `u16::MAX` along edge `i`, from its inside end
        let along = |i: usize, t: u16| {
            start[i].zip_map(&end[i], |a: u16, b: u16| {
                if a == b {
                    a
                } else if b > a {
                    t
                } else {
                    u16::MAX - t
                }
            })
        };

        // Find the crossing on every edge, one point on each per round
        let mut xs = [0.0; 12];
        let mut ys = [0.0; 12];
        let mut zs = [0.0; 12];
        loop {
            let mut asked = arrayvec::ArrayVec::<(usize, u16), 12>::new();
            for (i, s) in search.iter().enumerate() {
                if let Some(t) = s.next() {
                    let pos = cell.pos(along(i, t));
                    let n = asked.len();
                    (xs[n], ys[n], zs[n]) = (pos.x, pos.y, pos.z);
                    asked.push((i, t));
                }
            }
            let n = asked.len();
            if n == 0 {
                break;
            }
            let out = match self.eval_float_slice.eval_raw(
                eval.f_tape(&mut self.tape_storage),
                &xs[..n],
                &ys[..n],
                &zs[..n],
                self.world_to_model,
                ShapeBulkEval::<F::FloatSliceEval>::var_value(self.vars),
            ) {
                Ok(v) => v,
                Err(
                    ShapeBulkEvalError::MissingVar(..)
                    | ShapeBulkEvalError::MismatchedVarSlices { .. },
                ) => unreachable!(),
            };
            for (&(i, t), &v) in asked.iter().zip(out) {
                search[i].found(t, v);
            }
        }

        let intersections: arrayvec::ArrayVec<nalgebra::Vector3<u16>, 12> =
            (0..edge_count).map(|i| along(i, search[i].at())).collect();

        let xs = &mut [Grad::from(0.0); 12][..intersections.len()];
        let ys = &mut [Grad::from(0.0); 12][..intersections.len()];
        let zs = &mut [Grad::from(0.0); 12][..intersections.len()];

        for (i, xyz) in intersections.iter().enumerate() {
            let pos = cell.pos(*xyz);
            xs[i] = Grad::new(pos.x, 1.0, 0.0, 0.0);
            ys[i] = Grad::new(pos.y, 0.0, 1.0, 0.0);
            zs[i] = Grad::new(pos.z, 0.0, 0.0, 1.0);
        }

        // TODO: special case for cells with multiple gradients ("features")
        let grads = match self.eval_grad_slice.eval_raw(
            eval.g_tape(&mut self.tape_storage),
            xs,
            ys,
            zs,
            self.world_to_model,
            ShapeBulkEval::<F::GradSliceEval>::var_value(self.vars),
        ) {
            Ok(v) => v,
            Err(
                ShapeBulkEvalError::MissingVar(..)
                | ShapeBulkEvalError::MismatchedVarSlices { .. },
            ) => unreachable!(),
        };
        let grads: arrayvec::ArrayVec<Grad, 12> =
            grads.iter().copied().collect();

        let mut verts: arrayvec::ArrayVec<_, 4> = arrayvec::ArrayVec::new();
        let mut i = 0;
        let mut moved = false;
        for vs in CELL_TO_VERT_TO_EDGES[mask.index()].iter() {
            let mut force_point = None;
            let mut qef = QuadraticErrorSolver::new();
            for e in vs.iter() {
                let pos = nalgebra::Vector3::new(xs[i].v, ys[i].v, zs[i].v);
                let grad: nalgebra::Vector4<f32> = grads[i].into();

                // If a point has invalid gradients, then it's _probably_ on a
                // sharp feature in the mesh, so we should just snap to that
                // point specifically.  This means we don't solve the QEF, and
                // instead mark it as invalid.
                if grad.iter().any(|f| f.is_nan()) {
                    force_point = Some(pos);
                    hermite_cell.qef_err = QEF_ERR_INVALID;
                    break;
                }
                qef.add_intersection(pos, grad);

                // Record this intersection in the Hermite data for the leaf
                let edge_index = e.to_undirected().index();
                hermite_cell.intersections[edge_index] = LeafIntersection {
                    pos: nalgebra::Vector4::new(pos.x, pos.y, pos.z, 1.0),
                    grad,
                };

                i += 1;
            }

            if let Some(pos) = force_point {
                verts.push(CellVertex { pos });
            } else {
                // A vertex belongs in its cell, or not far out of it. The QEF is
                // near-singular where the surface in the cell is nearly flat, and
                // its minimum may then be anywhere: 15 cells off, measured on an
                // exact polyhedral SDF. But an edge or a corner that clips the
                // cell, with crossings of each of its faces on the cell's edges,
                // truly is outside it, and that is where the vertex should be
                // (`test_cone_vert`). Ju et al. 2002 and Schaefer, Ju and Warren
                // 2007 leave such a vertex out there or pull it into the cell,
                // which takes the edge off the shape.
                //
                // The shape itself tells the two apart: the one is on it and the
                // other is not. So where the vertex is far out, it is found again
                // from fewer planes, which leaves it on the edge but not at a
                // corner, or on the face but not at an edge, and last of all as the
                // mass point, the middle of the crossings; and the one the shape's
                // field is nearest to zero at is taken. Clamping each axis
                // instead would take it off the surface.
                let over = |pos: &CellVertex<3>| {
                    (0..3).fold(0.0f32, |m, a| {
                        let b = cell.bounds.bounds[a];
                        let w = (b.upper() - b.lower()).max(f32::MIN_POSITIVE);
                        let p = pos.pos[a];
                        m.max((b.lower() - p).max(p - b.upper()) / w)
                    })
                };
                let (mut pos, err, mut rank) = qef.solve_from(3);
                let unasked = if self.octree.qef_tol < 0.0 {
                    MAX_EDGE_OVERSHOOT
                } else {
                    MAX_VERT_OVERSHOOT
                };
                if over(&pos) > unasked {
                    let mp = qef.mass_point();
                    let mut at = arrayvec::ArrayVec::<_, 4>::new();
                    at.push(CellVertex {
                        pos: mp.xyz() / mp.w,
                    });
                    while rank > 0 {
                        if over(&pos) <= MAX_EDGE_OVERSHOOT {
                            at.push(pos);
                        }
                        (pos, _, rank) = qef.solve_from(rank - 1);
                    }
                    let at_axis = |a: usize| at.iter().map(move |v| v.pos[a]);
                    let [xs, ys, zs] = [0, 1, 2].map(|a| {
                        at_axis(a).collect::<arrayvec::ArrayVec<f32, 4>>()
                    });
                    let off = match self.eval_float_slice.eval_raw(
                        self.whole.f_tape(&mut self.tape_storage),
                        &xs,
                        &ys,
                        &zs,
                        self.world_to_model,
                        ShapeBulkEval::<F::FloatSliceEval>::var_value(
                            self.vars,
                        ),
                    ) {
                        Ok(v) => v,
                        Err(
                            ShapeBulkEvalError::MissingVar(..)
                            | ShapeBulkEvalError::MismatchedVarSlices { .. },
                        ) => unreachable!(),
                    };
                    let nearest = (0..at.len())
                        .min_by(|&i, &j| off[i].abs().total_cmp(&off[j].abs()))
                        .unwrap();
                    pos = at[nearest];
                }
                if self.octree.qef_tol >= 0.0 {
                    let ways: arrayvec::ArrayVec<_, 12> = vs
                        .iter()
                        .map(|e| {
                            let i = e.to_undirected().index();
                            hermite_cell.intersections[i].grad.xyz()
                        })
                        .collect();
                    let sum: nalgebra::Vector3<f32> =
                        ways.iter().map(|g| g.normalize()).sum();
                    let turns = ways.iter().any(|g| {
                        g.dot(&sum) < NEARLY_FLAT * g.norm() * sum.norm()
                    });
                    if turns {
                        let g = ways.iter().map(|g| g.norm()).sum::<f32>()
                            / ways.len() as f32;
                        let on = self.onto_shape(pos, &cell, g, &ways);
                        // Not onto another part of it, by the next cell's
                        let far = over(&pos).max(MAX_VERT_OVERSHOOT);
                        if on.pos != pos.pos && over(&on) <= far {
                            moved = true;
                            pos = on;
                        }
                    }
                }
                verts.push(pos);

                // We overwrite the error here, because it's only used when
                // collapsing cells, which only occurs if there's a single
                // vertex; last-error-wins works fine in that case.
                hermite_cell.qef_err = err;
                // The planes of a cell merged from this one would meet where
                // these do, off the shape.
                if moved {
                    hermite_cell.qef_err = QEF_ERR_INVALID;
                }
            }
        }

        let index = self.octree.verts.len();
        self.octree.verts.extend(verts);
        self.octree.verts.extend(
            intersections
                .into_iter()
                .map(|pos| CellVertex { pos: cell.pos(pos) }),
        );

        Cell::Leaf(Leaf { mask, index })
    }

    /// Moves a leaf's vertex onto the shape where it is well off it
    ///
    /// Two faces of a cell may be the sides of a ridge whose flat top is too
    /// narrow for a corner of the grid to be in it. Their planes meet above the
    /// top, and so that is where their QEF has its vertex. The shape's field
    /// says how far off it is and which way. A vertex on an edge reads zero and
    /// stays, as does one a little off a curve ([`MAX_VERT_OFF`]).
    ///
    /// `slope` is how fast the field grows at the crossings, and `ways` which
    /// way at each: a place that faces against them all is another part's,
    /// across a gap. (Against their sum will not do: of a blade's two sides
    /// one may have most of the crossings.)
    fn onto_shape(
        &mut self,
        mut pos: CellVertex<3>,
        cell: &CellIndex<3>,
        slope: f32,
        ways: &[nalgebra::Vector3<f32>],
    ) -> CellVertex<3> {
        let w = (0..3).fold(f32::INFINITY, |w, a| {
            let b = cell.bounds.bounds[a];
            w.min(b.upper() - b.lower())
        });
        let Ok(off) = self.eval_float_slice.eval_raw(
            self.whole.f_tape(&mut self.tape_storage),
            &[pos.pos.x],
            &[pos.pos.y],
            &[pos.pos.z],
            self.world_to_model,
            ShapeBulkEval::<F::FloatSliceEval>::var_value(self.vars),
        ) else {
            unreachable!()
        };
        if !(off[0].abs() > MAX_VERT_OFF * w * slope) {
            return pos;
        }
        let mut best = (off[0].abs(), pos);
        // Four steps, and where the last led
        for _ in 0..5 {
            let p = pos.pos;
            let Ok(out) = self.eval_grad_slice.eval_raw(
                self.whole.g_tape(&mut self.tape_storage),
                &[Grad::new(p.x, 1.0, 0.0, 0.0)],
                &[Grad::new(p.y, 0.0, 1.0, 0.0)],
                &[Grad::new(p.z, 0.0, 0.0, 1.0)],
                self.world_to_model,
                ShapeBulkEval::<F::GradSliceEval>::var_value(self.vars),
            ) else {
                unreachable!()
            };
            let d: nalgebra::Vector4<f32> = out[0].into();
            let faces = ways.iter().any(|g| d.xyz().dot(g) > 0.0);
            if d.w.abs() < best.0 && faces {
                best = (d.w.abs(), pos);
            }
            let g = d.xyz();
            let step = g * (-d.w / g.norm_squared());
            // No gradient, or a field that is far from a distance here.
            if !(step.norm() <= MAX_EDGE_OVERSHOOT * w) {
                break;
            }
            if step.norm() < 1e-3 * w {
                break;
            }
            pos.pos += step;
        }
        best.1
    }
}

////////////////////////////////////////////////////////////////////////////////

#[derive(Copy, Clone, Default, Debug)]
struct LeafIntersection {
    /// Intersection position is xyz; w is 1 if the intersection is present
    pos: nalgebra::Vector4<f32>,
    /// Gradient is xyz; w is the distance field value at this point
    grad: nalgebra::Vector4<f32>,
}

impl From<LeafIntersection> for QuadraticErrorSolver {
    fn from(i: LeafIntersection) -> Self {
        let mut qef = QuadraticErrorSolver::default();
        if i.pos.w != 0.0 {
            qef.add_intersection(i.pos.xyz(), i.grad);
        }
        qef
    }
}

#[derive(Copy, Clone, Debug)]
pub(crate) struct LeafHermiteData {
    intersections: [LeafIntersection; 12],
    face_qefs: [QuadraticErrorSolver; 6],
    center_qef: QuadraticErrorSolver,

    /// Error found when solving this QEF (if positive), or a special value
    qef_err: f32,
}

/// This QEF is not populated
const QEF_ERR_EMPTY: f32 = -1.0;

/// How far outside its own cell a leaf vertex may land unasked, in cell widths.
///
/// The cone of `test_cone_vert` has its tip 0.2 out; the solves this guards
/// against are 15 out. A mesh to measure by (`Settings::qef_tolerance` below
/// zero) has its vertices as far as `MAX_EDGE_OVERSHOOT` unasked: over a sharp
/// hump it does better to be above the shape than under it.
const MAX_VERT_OVERSHOOT: f32 = 0.5;

/// And where the shape's field says that it is on an edge.
///
/// An edge that clips a cell, with a crossing of each of its faces inside, is up
/// to 0.5 of a cell past it in 2D where the faces are square to each other, more
/// in 3D, and more again for a sharper edge: `0.5 / tan(angle / 2)`.
const MAX_EDGE_OVERSHOOT: f32 = 2.0;

/// How far off the shape a leaf's vertex may be, in cell widths, before it is
/// moved onto it.
///
/// Over a curve of radius `r` the QEF has its vertex about `w^2 / 8r` out, for
/// a cell of `w`, and there it does better than on it: the triangles between
/// cut as far under the curve. This is that of a curve of 1.25 cells.
const MAX_VERT_OFF: f32 = 0.1;

/// The cosine between a leaf's crossings' directions and their mean past which
/// its vertex can be no further off than that: two planes that meet over half a
/// cell, each turned by 12 degrees from the line between, are 0.1 of it apart
/// there.
const NEARLY_FLAT: f32 = 0.978;

/// This QEF is known to be invalid and should be disregarded
const QEF_ERR_INVALID: f32 = -2.0;

impl Default for LeafHermiteData {
    fn default() -> Self {
        Self {
            intersections: Default::default(),
            face_qefs: Default::default(),
            center_qef: Default::default(),
            qef_err: QEF_ERR_EMPTY,
        }
    }
}

impl LeafHermiteData {
    /// Merges an octree subdivision of leaf hermite data
    ///
    /// Returns `None` if any of the leafs have invalid QEFs (typically due to
    /// NANs in normal computation).
    fn merge(leafs: [LeafHermiteData; 8]) -> Option<Self> {
        let mut out = Self::default();
        use super::types::{X, Y, Z};

        if leafs.iter().any(|v| v.qef_err == QEF_ERR_INVALID) {
            return None;
        }

        // Accumulate intersections along edges
        for t in [X, Y, Z] {
            let u = t.next();
            let v = u.next();
            for edge in 0..4 {
                let mut start = Corner::<3>::new(0);
                if edge & 1 != 0 {
                    start = start | u;
                }
                if edge & 2 != 0 {
                    start = start | v;
                }
                let end = start | t;

                // Canonical edge as a value in the 0-12 range
                let edge = Edge::new((t.index() * 4 + edge) as u8);

                // One or the other leaf has an intersection
                let a = leafs[start.index()].intersections[edge.index()];
                let b = leafs[end.index()].intersections[edge.index()];
                match (a.pos.w > 0.0, b.pos.w > 0.0) {
                    (true, false) => out.intersections[edge.index()] = a,
                    (false, true) => out.intersections[edge.index()] = b,
                    (false, false) => (),
                    (true, true) => panic!("duplicate intersection"),
                }
            }
        }

        // Accumulate face QEFs along edges
        for t in [X, Y, Z] {
            let u = t.next();
            let v = u.next();
            for face in 0..2 {
                let a = if face == 1 {
                    t.into()
                } else {
                    Corner::<3>::new(0)
                };
                let b = a | u;
                let c = a | v;
                let d = a | u | v;
                let f = t.index() * 2 + face;
                for q in [a, b, c, d] {
                    out.face_qefs[f] += leafs[q.index()].face_qefs[f];
                }
                // Edges oriented along the u axis on this face. An edge's index
                // has the side it is on along the next axis, then along the
                // one after: here v, where it is at the middle, then t.
                let edge_index_u = u.index() * 4 + face * 2 + 1;
                out.face_qefs[f] +=
                    leafs[a.index()].intersections[edge_index_u].into();
                out.face_qefs[f] +=
                    leafs[b.index()].intersections[edge_index_u].into();

                // Edges oriented along the v axis: on a side of t, then at the
                // middle of u
                let edge_index_v = v.index() * 4 + face + 2;
                out.face_qefs[f] +=
                    leafs[a.index()].intersections[edge_index_v].into();
                out.face_qefs[f] +=
                    leafs[c.index()].intersections[edge_index_v].into();
            }
        }

        // Accumulate center QEFs
        for t in [X, Y, Z] {
            let u = t.next();
            let v = u.next();

            // Accumulate the four inner face QEFs
            let a = Corner::<3>::new(0);
            let b = a | u;
            let c = a | v;
            let d = a | u | v;
            for q in [a, b, c, d] {
                out.center_qef += leafs[q.index()].face_qefs[t.index() * 2 + 1];
            }

            // Edges oriented along the u axis
            out.center_qef +=
                leafs[a.index()].intersections[u.index() * 4 + 3].into();
            out.center_qef +=
                leafs[b.index()].intersections[u.index() * 4 + 3].into();

            // We skip edges oriented on the v axis, because they'll be counted
            // by one of the other iterations through the loop
        }
        for leaf in leafs {
            out.center_qef += leaf.center_qef;
        }

        // Accumulate minimum QEF error among valid child QEFs
        out.qef_err = f32::INFINITY;
        for e in leafs.iter().map(|q| q.qef_err).filter(|&e| e >= 0.0) {
            out.qef_err = out.qef_err.min(e);
        }

        Some(out)
    }

    /// Solves the combined QEF
    pub fn solve(&self) -> (CellVertex<3>, f32) {
        let mut qef = self.center_qef;
        for &i in &self.intersections {
            qef += i.into();
        }
        for &f in &self.face_qefs {
            qef += f;
        }
        qef.solve()
    }

    /// How many intersections the merged QEF was accumulated from.
    ///
    /// `solve`'s error is a SUM over these, so a caller comparing it against an
    /// RMS distance needs the count. Read from the mass point's homogeneous
    /// weight, which `add_intersection` increments by one per intersection.
    fn intersection_count(&self) -> f32 {
        let mut n = self.center_qef.mass_point().w;
        for &i in &self.intersections {
            if i.pos.w != 0.0 {
                n += 1.0;
            }
        }
        for &f in &self.face_qefs {
            n += f.mass_point().w;
        }
        n
    }
}

////////////////////////////////////////////////////////////////////////////////

/// The search for where a field crosses zero along a cell's edge, in
/// `1 / u16::MAX` of it from the edge's inside end
///
/// This is regula falsi with Anderson and Björck's weights (1973, "A new high
/// order method of regula falsi type for computing a root of an equation").
/// Each point asked for is where the line through the two ends crosses. When
/// two in a row fall on one side, the end they left behind is taken for nearer
/// to zero than it is, by as much as the last of them showed the line to be
/// out, so that the next falls past the crossing and both ends close in.
///
/// That holds at a crease too, which most crossings of a solid's face are: a
/// distance whose root is guarded, `√(d² + ε²) − ε`, is next to flat just
/// outside the face. A linear field takes two points, a smooth one four or
/// five, and such a face five to eight.
///
/// The two ends keep the sides they were found on, and are never asked about
/// again: a field that reads a point on the surface a hair differently a second
/// time cannot break the bracket.
#[derive(Copy, Clone, Debug, Default)]
struct EdgeSearch {
    /// Farthest point known inside, and nearest known outside
    a: u16,
    b: u16,
    /// The field there, or less where the end has been left behind
    fa: f32,
    fb: f32,
    /// Whether the last point asked for was inside
    last: Option<bool>,
    /// How many points have been asked for
    asked: u32,
}

impl EdgeSearch {
    /// Points taken off the line, before what is left is halved at each: a
    /// field that is all but a step takes these and 16 more
    const LINES: u32 = 14;

    fn new(fa: f32, fb: f32) -> Self {
        Self {
            a: 0,
            b: u16::MAX,
            fa,
            fb,
            ..Default::default()
        }
    }

    /// The next point to ask about, or `None` when the ends are neighbours
    fn next(&self) -> Option<u16> {
        if self.b - self.a <= 1 {
            return None;
        }
        let (a, b) = (f64::from(self.a), f64::from(self.b));
        let (fa, fb) = (f64::from(self.fa), f64::from(self.fb));
        let line = (fb * a - fa * b) / (fb - fa);
        // There is no line from an end with no finite value
        let t = if self.asked < Self::LINES && line.is_finite() {
            line
        } else {
            0.5 * (a + b)
        };
        Some((t.round() as u16).clamp(self.a + 1, self.b - 1))
    }

    /// Takes the field's value at the point asked for
    fn found(&mut self, t: u16, v: f32) {
        self.asked += 1;
        let inside = v < 0.0;
        let (end, was, left) = if inside {
            (&mut self.a, &mut self.fa, &mut self.fb)
        } else {
            (&mut self.b, &mut self.fb, &mut self.fa)
        };
        if self.last.replace(inside) == Some(inside) {
            let weight = 1.0 - v / *was;
            *left *= if weight > 0.0 { weight } else { 0.5 };
        }
        (*end, *was) = (t, v);
    }

    /// The crossing, once the ends are neighbours
    fn at(&self) -> u16 {
        ((u32::from(self.a) + u32::from(self.b)) / 2) as u16
    }
}

#[cfg(test)]
mod test {
    use super::*;

    /// Every bracket closes on a crossing, in a few points along a smooth field
    /// or a guarded distance, and in a bounded number whatever the field
    #[test]
    fn test_edge_search() {
        let run = |f: &dyn Fn(f64) -> f64| {
            let read = |t: u16| f(f64::from(t) / f64::from(u16::MAX)) as f32;
            let mut s = EdgeSearch::new(read(0), read(u16::MAX));
            assert!(s.fa < 0.0 && !(s.fb < 0.0));
            while let Some(t) = s.next() {
                assert!(s.a < t && t < s.b);
                s.found(t, read(t));
                assert!(s.asked <= EdgeSearch::LINES + 16, "{s:?}");
            }
            assert_eq!(s.b - s.a, 1);
            assert!(read(s.a) < 0.0 && !(read(s.b) < 0.0), "{s:?}");
            s.asked
        };
        let (mut plane, mut round, mut guarded) = (0, vec![], vec![]);
        for i in 0..200 {
            let r = (f64::from(i) + 0.5) / 200.0;
            plane = plane.max(run(&|t| t - r));
            // A sphere's surface, half a cell to ten cells round
            for radius in [0.5, 1.0, 10.0] {
                let to = |t: f64| (t - r + radius).hypot(0.1 * radius);
                round.push(run(&|t| to(t) - to(r)));
            }
            // A face whose distance is guarded on one side of it or the other,
            // by a fourteen-thousandth to a three-thousandth of the cell
            for guard in [7e-5, 3.6e-4] {
                let flat = |d: f64| d.hypot(guard) - guard;
                guarded.push(run(&|t| if t > r { flat(t - r) } else { t - r }));
                guarded
                    .push(run(&|t| if t < r { -flat(r - t) } else { t - r }));
            }
            // A crease, a step, a flat run up to the surface, an end that is
            // not a number and one that is infinite: slower, never wrong
            run(&|t| (t - r).max(20.0 * (t - r)));
            run(&|t| if t < r { -1e-6 } else { 1e6 });
            run(&|t| (t - r).powi(9));
            run(&|t| if t > 0.999 { f64::NAN } else { t - r });
            run(&|t| if t > 0.999 { f64::INFINITY } else { t - r });
            run(&|t| if t < 0.001 { f64::NEG_INFINITY } else { t - r });
        }
        let mean =
            |n: &[u32]| f64::from(n.iter().sum::<u32>()) / n.len() as f64;
        let most = |n: &[u32]| n.iter().copied().max();
        assert!(plane <= 3, "{plane} points along a linear field");
        assert!(mean(&round) < 4.0 && most(&round) <= Some(5));
        assert!(mean(&guarded) < 6.0 && most(&guarded) <= Some(10));
    }
    use crate::types::{Edge, X, Y, Z};
    use fidget_core::{
        context::{Context, Tree},
        render::ThreadPool,
        shape::EzShape,
        var::Var,
        vm::{VmFunction, VmShape},
    };
    use std::collections::BTreeMap;

    fn depth0_single_thread() -> Settings<'static> {
        Settings {
            depth: 0,
            threads: None,
            ..Default::default()
        }
    }

    fn depth1_single_thread() -> Settings<'static> {
        Settings {
            depth: 1,
            threads: None,
            ..Default::default()
        }
    }

    /// Converts a [`Tree`] with no extra variables to a [`BoundShape`]
    ///
    /// # Panics
    /// If the tree uses variables
    fn tree_to_shape(t: Tree) -> BoundShape<'static, VmFunction, f32> {
        VmShape::from(t).try_into().expect("no variables allowed")
    }

    fn sphere(center: [f32; 3], radius: f32) -> Tree {
        let (x, y, z) = Tree::axes();
        ((x - center[0]).square()
            + (y - center[1]).square()
            + (z - center[2]).square())
        .sqrt()
            - radius
    }

    fn cube(bx: [f32; 2], by: [f32; 2], bz: [f32; 2]) -> Tree {
        let (x, y, z) = Tree::axes();
        let x_bounds = (bx[0] - x.clone()).max(x - bx[1]);
        let y_bounds = (by[0] - y.clone()).max(y - by[1]);
        let z_bounds = (bz[0] - z.clone()).max(z - bz[1]);
        x_bounds.max(y_bounds).max(z_bounds)
    }

    #[test]
    fn test_cube_edge() {
        const EPSILON: f32 = 1e-3;
        let f = 2.0;
        let shape = tree_to_shape(cube([-f, f], [-f, 0.3], [-f, 0.6]));
        // This should be a cube with a single edge running through the root
        // node of the octree, with an edge vertex at [0, 0.3, 0.6]
        let octree = Octree::build(&shape, &depth0_single_thread()).unwrap();
        assert_eq!(octree.verts.len(), 5);
        let v = octree.verts[0].pos;
        let expected = nalgebra::Vector3::new(0.0, 0.3, 0.6);
        assert!(
            (v - expected).norm() < EPSILON,
            "bad edge vertex {v:?}; expected {expected:?}"
        );
    }

    fn cone(
        corner: nalgebra::Vector3<f32>,
        tip: nalgebra::Vector3<f32>,
        radius: f32,
    ) -> Tree {
        let dir = tip - corner;
        let length = dir.norm();
        let dir = dir.normalize();

        let corner = corner.map(Tree::constant);
        let dir = dir.map(Tree::constant);

        let (x, y, z) = Tree::axes();
        let point = nalgebra::Vector3::new(x, y, z);
        let offset = point.clone() - corner.clone();

        // a is the distance along the corner-tip direction
        let a = offset.x.clone() * dir.x.clone()
            + offset.y.clone() * dir.y.clone()
            + offset.z.clone() * dir.z.clone();

        // Position of the nearest point on the corner-tip axis
        let a_pos = corner + dir * a.clone();

        // b is the orthogonal distance
        let offset = point - a_pos;
        let b = (offset.x.clone().square()
            + offset.y.clone().square()
            + offset.z.clone().square())
        .sqrt();

        b - radius * (1.0 - a / length)
    }

    #[test]
    fn test_mesh_basic() {
        let shape = tree_to_shape(sphere([0.0; 3], 0.2));

        // If we only build a depth-0 octree, then it's a leaf without any
        // vertices (since all the corners are empty)
        let octree = Octree::build(&shape, &depth0_single_thread()).unwrap();
        assert!(octree.cells.is_empty()); // root only
        assert_eq!(Cell::Empty, octree.root);
        assert!(octree.verts.is_empty());

        let empty_mesh = octree.walk_dual();
        assert!(empty_mesh.vertices.is_empty());
        assert!(empty_mesh.triangles.is_empty());

        // Now, at depth-1, each cell should be a Leaf with one vertex
        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        assert_eq!(octree.cells.len(), 1); // one fanout of 8 cells
        assert_eq!(Cell::Branch { index: 0 }, octree.root);

        // Each of the 6 edges is counted 4 times and each cell has 1 vertex
        assert_eq!(octree.verts.len(), 6 * 4 + 8, "incorrect vertex count");

        // Each cell is a leaf with 4 vertices (3 edges, 1 center)
        for o in octree.cells[0].iter() {
            let Cell::Leaf(Leaf { index, mask }) = *o else {
                panic!()
            };
            assert_eq!(mask.count_ones(), 1);
            assert_eq!(index % 4, 0);
        }

        let sphere_mesh = octree.walk_dual();
        assert!(sphere_mesh.vertices.len() > 1);
        assert!(!sphere_mesh.triangles.is_empty());
    }

    #[test]
    fn test_sphere_verts() {
        let shape = tree_to_shape(sphere([0.0; 3], 0.2));

        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        let sphere_mesh = octree.walk_dual();

        let mut edge_count = 0;
        for v in &sphere_mesh.vertices {
            // Edge vertices should be found via binary search and therefore
            // should be close to the true crossing point
            let x_edge = v.x != 0.0;
            let y_edge = v.y != 0.0;
            let z_edge = v.z != 0.0;
            let edge_sum = x_edge as u8 + y_edge as u8 + z_edge as u8;
            assert!(edge_sum == 1 || edge_sum == 3);
            if edge_sum == 1 {
                assert!(
                    (v.norm() - 0.2).abs() < 2.0 / u16::MAX as f32,
                    "edge vertex {v:?} is not at radius 0.2"
                );
                edge_count += 1;
            } else {
                // The sphere looks like a box at this sampling depth, since the
                // edge intersections are all axis-aligned: their planes meet at
                // [±0.2, ±0.2, ±0.2], which is well off it, so each is moved
                // onto it, the nearest way
                let r = 0.2 / 3f32.sqrt();
                assert!(
                    (v.abs() - nalgebra::Vector3::new(r, r, r)).norm()
                        < 2.0 / 65535.0,
                    "cell vertex {v:?} is not at expected position"
                );
            }
        }
        assert_eq!(edge_count, 6);
    }

    #[test]
    fn test_sphere_manifold() {
        let shape = tree_to_shape(sphere([0.0; 3], 0.85));

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 5,
                threads,
                ..Default::default()
            };
            let octree = Octree::build(&shape, &settings).unwrap();
            let sphere_mesh = octree.walk_dual();

            check_for_vertex_dupes(&sphere_mesh).unwrap();
            check_for_edge_matching(&sphere_mesh).unwrap();
        }
    }

    #[test]
    fn test_cube_verts() {
        let shape = tree_to_shape(cube([-0.1, 0.6], [-0.2, 0.75], [-0.3, 0.4]));

        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        let mesh = octree.walk_dual();
        const EPSILON: f32 = 2.0 / u16::MAX as f32;
        assert!(!mesh.vertices.is_empty());
        for v in &mesh.vertices {
            // Edge vertices should be found via binary search and therefore
            // should be close to the true crossing point
            let x_edge = v.x != 0.0;
            let y_edge = v.y != 0.0;
            let z_edge = v.z != 0.0;
            let edge_sum = x_edge as u8 + y_edge as u8 + z_edge as u8;
            assert!(edge_sum == 1 || edge_sum == 3);

            if edge_sum == 1 {
                assert!(
                    (x_edge
                        && ((v.x - -0.1).abs() < EPSILON
                            || (v.x - 0.6).abs() < EPSILON))
                        || (y_edge
                            && ((v.y - -0.2).abs() < EPSILON
                                || (v.y - 0.75).abs() < EPSILON))
                        || (z_edge
                            && ((v.z - -0.3).abs() < EPSILON
                                || (v.z - 0.4).abs() < EPSILON)),
                    "bad edge position {v:?}"
                );
            } else {
                assert!(
                    ((v.x - -0.1).abs() < EPSILON
                        || (v.x - 0.6).abs() < EPSILON)
                        && ((v.y - -0.2).abs() < EPSILON
                            || (v.y - 0.75).abs() < EPSILON)
                        && ((v.z - -0.3).abs() < EPSILON
                            || (v.z - 0.4).abs() < EPSILON),
                    "bad vertex position {v:?}"
                );
            }
        }
    }

    #[test]
    fn test_plane_center() {
        const EPSILON: f32 = 1e-3;
        for dx in [0.0, 0.25, -0.25, 2.0, -2.0] {
            for dy in [0.0, 0.25, -0.25, 2.0, -2.0] {
                for offset in [0.0, -0.2, 0.2] {
                    let (x, y, z) = Tree::axes();
                    let f = x * dx + y * dy + z + offset;
                    let shape = tree_to_shape(f);
                    let octree =
                        Octree::build(&shape, &depth0_single_thread()).unwrap();

                    assert!(octree.cells.is_empty()); // root only
                    let pos = octree.verts[0].pos;
                    let mut mass_point = nalgebra::Vector3::zeros();
                    for v in &octree.verts[1..] {
                        mass_point += v.pos;
                    }
                    mass_point /= (octree.verts.len() - 1) as f32;
                    assert!(
                        (pos - mass_point).norm() < EPSILON,
                        "bad vertex position at dx: {dx}, dy: {dy}, \
                         offset: {offset} => {pos:?} != {mass_point:?}"
                    );
                    let mut eval = VmShape::new_point_eval();
                    let tape = shape.shape().ez_point_tape();
                    for v in &octree.verts {
                        let v = v.pos;
                        let (r, _) = eval.eval(&tape, v.x, v.y, v.z).unwrap();
                        assert!(r.abs() < EPSILON, "bad value at {v:?}: {r}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_cone_vert() {
        // Test both in-cell and out-of-cell cone vertices
        for tip in [
            nalgebra::Vector3::new(0.2, 0.3, 0.4),
            nalgebra::Vector3::new(1.2, 1.3, 1.4),
        ] {
            let corner = nalgebra::Vector3::new(-1.0, -1.0, -1.0);
            let shape = tree_to_shape(cone(corner, tip, 0.1));

            let mut eval = VmShape::new_point_eval();
            let tape = shape.shape().ez_point_tape();
            let (v, _) = eval.eval(&tape, tip.x, tip.y, tip.z).unwrap();
            assert!(v.abs() < 1e-6, "bad tip value: {v}");
            let (v, _) =
                eval.eval(&tape, corner.x, corner.y, corner.z).unwrap();
            assert!(v < 0.0, "bad corner value: {v}");

            let octree =
                Octree::build(&shape, &depth0_single_thread()).unwrap();
            assert!(octree.cells.is_empty()); // root only
            assert_eq!(octree.verts.len(), 4);

            let pos = octree.verts[0].pos;
            assert!(
                (pos - tip).norm() < 1e-3,
                "bad vertex position: expected {tip:?}, got {pos:?}"
            );
        }
    }

    fn test_mesh_manifold_inner(threads: Option<&ThreadPool>, mask: u8) {
        let mut shape = vec![];
        for j in Corner::<3>::iter() {
            if mask & (1 << j.index()) != 0 {
                shape.push(sphere(
                    [
                        if j & X { 0.5 } else { 0.0 },
                        if j & Y { 0.5 } else { 0.0 },
                        if j & Z { 0.5 } else { 0.0 },
                    ],
                    0.1,
                ));
            }
        }
        let Some(start) = shape.pop() else { return };
        let shape = shape.into_iter().fold(start, |acc, s| acc.min(s));

        // Now, we have our shape, which is 0-8 spheres placed at the
        // corners of the cell spanning [0, 0.25]
        let shape = tree_to_shape(shape);
        let settings = Settings {
            depth: 2,
            threads,
            ..Default::default()
        };
        let octree = Octree::build(&shape, &settings).unwrap();

        let mesh = octree.walk_dual();
        if mask != 0 && mask != 255 {
            assert!(!mesh.vertices.is_empty());
            assert!(!mesh.triangles.is_empty());
        }

        if let Err(e) = check_for_vertex_dupes(&mesh) {
            panic!("mask {mask:08b} has {e}");
        }
        if let Err(e) = check_for_edge_matching(&mesh) {
            panic!("mask {mask:08b} has {e}");
        }
    }

    #[test]
    fn test_mesh_manifold_single_thread() {
        for mask in 0..=255 {
            test_mesh_manifold_inner(None, mask)
        }
    }

    #[test]
    fn test_mesh_manifold_multi_thread() {
        for mask in 0..=255 {
            test_mesh_manifold_inner(Some(&ThreadPool::Global), mask)
        }
    }

    #[test]
    fn test_collapsible() {
        let shape = tree_to_shape(sphere([0.0; 3], 0.1));
        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        assert!(octree.collapsible(0).is_none());

        // If we have a single corner sphere, then the builder will collapse the
        // branch for us, leaving just a leaf.  (Were it larger beside a cell, its
        // vertex would be moved onto it, and its cell would not be merged.)
        let shape = tree_to_shape(sphere([-1.0; 3], 0.01));
        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        assert!(matches!(octree.root, Cell::Leaf { .. }));

        // Test with a single thread and a deeper tree, which should still work
        let octree = Octree::build(
            &shape,
            &Settings {
                depth: 4,
                threads: None,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(octree.root, Cell::Leaf { .. }),
            "root should be a leaf, not {:?}",
            octree.root
        );

        // This should also work with multiple threads!
        let octree = Octree::build(
            &shape,
            &Settings {
                depth: 4,
                threads: Some(&ThreadPool::Global),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            matches!(octree.root, Cell::Leaf { .. }),
            "root should be a leaf, not {:?}",
            octree.root
        );

        let shape = tree_to_shape(sphere([-1.0, 0.0, 1.0], 0.1));
        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        assert!(octree.collapsible(0).is_none());

        let a = sphere([-1.0; 3], 0.1);
        let b = sphere([1.0; 3], 0.1);
        let shape = tree_to_shape(a.min(b));
        let octree = Octree::build(&shape, &depth1_single_thread()).unwrap();
        assert!(octree.collapsible(0).is_none());
    }

    #[test]
    fn test_empty_collapse() {
        // Make a very smol sphere that won't be sampled
        let shape = tree_to_shape(sphere([0.1; 3], 0.05));

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 1,
                threads,
                ..Default::default()
            };
            let octree = Octree::build(&shape, &settings).unwrap();
            assert_eq!(
                octree.root,
                Cell::Empty,
                "failed to collapse octree with threads: {:?}",
                threads.map(|t| t.thread_count())
            );
        }
    }

    #[test]
    fn test_negative_tolerance_never_collapses() {
        // A plane fits perfectly, so its cells merge into a single leaf, which
        // has no edge inside the region to make a triangle around.
        let shape = tree_to_shape(Tree::z() - 0.1);

        for threads in [None, Some(&ThreadPool::Global)] {
            // Four triangles around each of the edges inside, by its crossing
            for (qef_tolerance, triangles) in [(0.0, 0), (-1.0, 7 * 7 * 4)] {
                let settings = Settings {
                    depth: 3,
                    threads,
                    qef_tolerance,
                    ..Default::default()
                };
                let octree = Octree::build(&shape, &settings).unwrap();
                assert_eq!(octree.walk_dual().triangles.len(), triangles);
            }
        }
    }

    #[test]
    fn test_vertices_are_on_the_edges() {
        // A box turned about, whose field is exact on its faces: a vertex by an
        // edge or a corner is on it, though that is past the vertex's cell.
        for (a, b) in (1..20).map(|k| (0.37 * k as f32, 0.61 * k as f32)) {
            let (x, y, z) = Tree::axes();
            let (u, v) = (
                x.clone() * a.cos() + y.clone() * a.sin(),
                y * a.cos() - x * a.sin(),
            );
            let (v, w) = (
                v.clone() * b.cos() + z.clone() * b.sin(),
                z * b.cos() - v * b.sin(),
            );
            let field = (u.abs() - 0.6).max(v.abs() - 0.5).max(w.abs() - 0.4);
            // Whether flat cells are merged or none are
            for qef_tolerance in [0.0, -1.0] {
                let off = furthest_vertex(field.clone(), 5, qef_tolerance);
                assert!(off < 1e-5, "{off} off, turned by {a} and {b}");
            }
        }
    }

    #[test]
    fn test_vertex_of_a_saddle_is_near_it() {
        // The planes of its crossings meet anywhere, or nowhere near it.
        for i in 0..400 {
            let t = |k: f32| (i as f32 * k).fract() - 0.5;
            let (x, y, z) = Tree::axes();
            let field = z
                - x.clone() * y.clone() * (1.5 + t(0.618))
                - x * t(0.414)
                - y.square() * t(0.732)
                - t(0.236);
            let off = {
                let shape = tree_to_shape(field.clone());
                let octree =
                    Octree::build(&shape, &depth0_single_thread()).unwrap();
                let mut eval = VmShape::new_point_eval();
                let vm = VmShape::from(field);
                let tape = vm.point_tape(Default::default());
                let p = octree.verts[0].pos;
                eval.eval(&tape, p.x, p.y, p.z).unwrap().0.abs()
            };
            // 0.47 if it were left where they meet, in a cell 2 wide
            assert!(off < 0.3, "{off} off in saddle {i}");
        }
    }

    #[test]
    fn test_ridge_keeps_its_narrow_top() {
        // A ridge of 60 degrees with a flat top 0.6 of a cell wide, turned about:
        // between two corners of the grid its sides meet 0.5 of a cell up.
        for (a, b) in (1..20).map(|k| (0.37 * k as f32, 0.61 * k as f32)) {
            let (x, y, z) = Tree::axes();
            let (u, v) = (
                x.clone() * a.cos() + y.clone() * a.sin(),
                y * a.cos() - x * a.sin(),
            );
            let (v, w) = (
                v.clone() * b.cos() + z.clone() * b.sin(),
                z * b.cos() - v * b.sin(),
            );
            let (sin, cos) = 30f32.to_radians().sin_cos();
            let (cell, up) = (1.0 / 8.0, 0.35);
            let side =
                v.abs() * cos + (w.clone() - up) * sin - 0.3 * cell * cos;
            let field =
                side.max(w.clone() - up).max(-w - 0.4).max(u.abs() - 0.6);
            let off = furthest_vertex(field, 4, 0.0);
            assert!(
                off < 0.11 * cell,
                "{} of a cell off, turned by {a} and {b}",
                off / cell
            );
        }
    }

    #[test]
    fn test_ridge_is_not_moved_over_a_gap() {
        // One cell, 2 wide, with a ridge whose sides of 60 degrees meet 1.04
        // above its flat top, and 0.56 under a roof.
        let (_, y, z) = Tree::axes();
        let (sin, cos) = (0.5, 0.75f32.sqrt());
        let side = y.abs() * cos + z.clone() * sin - (cos - 0.45);
        let top = -0.9 + 0.4 * 3f32.sqrt();
        let field =
            |roof: f32| side.clone().max(z.clone() - top).min(roof - z.clone());
        let vertex = |roof: f32| {
            let shape = tree_to_shape(field(roof));
            let octree =
                Octree::build(&shape, &depth0_single_thread()).unwrap();
            octree.verts[0].pos
        };
        // On the top where there is no roof, and with one never on that.
        assert!((vertex(9.0).z - top).abs() < 1e-4, "{}", vertex(9.0));
        assert!(vertex(top + 1.6).z < 1.0, "{}", vertex(top + 1.6));
    }

    /// How far from zero the field is at any vertex of its mesh
    fn furthest_vertex(field: Tree, depth: u8, qef_tolerance: f32) -> f32 {
        let shape = tree_to_shape(field.clone());
        let settings = Settings {
            depth,
            qef_tolerance,
            ..Default::default()
        };
        let mesh = Octree::build(&shape, &settings).unwrap().walk_dual();
        assert!(!mesh.vertices.is_empty());
        let mut eval = VmShape::new_point_eval();
        let vm = VmShape::from(field);
        let tape = vm.point_tape(Default::default());
        mesh.vertices
            .iter()
            .map(|p| eval.eval(&tape, p.x, p.y, p.z).unwrap().0.abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_colonnade_manifold() {
        const COLONNADE: &str = include_str!("../../models/colonnade.vm");
        let (ctx, root) = Context::from_text(COLONNADE.as_bytes()).unwrap();
        let tape = VmShape::new(&ctx, root).unwrap();
        let shape = tape.try_into().unwrap();

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 5,
                threads,
                ..Default::default()
            };
            let octree = Octree::build(&shape, &settings).unwrap();
            let mesh = octree.walk_dual();
            // Note: the model has duplicate vertices!
            if let Err(e) = check_for_edge_matching(&mesh) {
                panic!(
                    "colonnade model has {e} with threads: {:?}",
                    threads.map(|t| t.thread_count())
                );
            }
        }
    }

    #[test]
    fn colonnade_bounds() {
        const COLONNADE: &str = include_str!("../../models/colonnade.vm");
        let (ctx, root) = Context::from_text(COLONNADE.as_bytes()).unwrap();
        let tape = VmShape::new(&ctx, root).unwrap();
        let shape = tape.try_into().unwrap();

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 8,
                threads,
                ..Default::default()
            };
            let octree = Octree::build(&shape, &settings).unwrap();
            let mesh = octree.walk_dual();
            for v in mesh.vertices.iter() {
                assert!(
                    v.x < 1.0
                        && v.x > -1.0
                        && v.y < 1.0
                        && v.y > -1.0
                        && v.z < 1.0
                        && v.z > -0.5,
                    "invalid vertex {v:?} with threads {:?}",
                    threads.map(|t| t.thread_count())
                );
            }
        }
    }

    #[test]
    fn bear_bounds() {
        const COLONNADE: &str = include_str!("../../models/bear.vm");
        let (ctx, root) = Context::from_text(COLONNADE.as_bytes()).unwrap();
        let tape = VmShape::new(&ctx, root).unwrap();
        let shape = tape.try_into().unwrap();

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 5,
                threads,
                ..Default::default()
            };
            let octree = Octree::build(&shape, &settings).unwrap();
            let mesh = octree.walk_dual();
            for v in mesh.vertices.iter() {
                assert!(
                    v.x < 1.0
                        && v.x > -0.75
                        && v.y < 1.0
                        && v.y > -0.75
                        && v.z < 0.75
                        && v.z > -0.75,
                    "invalid vertex {v:?} with threads {:?}",
                    threads.map(|t| t.thread_count())
                );
            }
        }
    }

    fn check_for_vertex_dupes(mesh: &Mesh) -> Result<(), String> {
        let mut verts = mesh.vertices.clone();
        verts.sort_by_key(|k| (k.x.to_bits(), k.y.to_bits(), k.z.to_bits()));
        for i in 1..verts.len() {
            if verts[i - 1] == verts[i] {
                return Err(format!("duplicate vertices at {}", verts[i]));
            }
        }
        Ok(())
    }

    fn check_for_edge_matching(mesh: &Mesh) -> Result<(), String> {
        let mut edges: BTreeMap<_, usize> = BTreeMap::new();
        for t in &mesh.triangles {
            for edge in [(t.x, t.y), (t.y, t.z), (t.z, t.x)] {
                if t.x == t.y || t.y == t.z || t.x == t.z {
                    return Err("triangle with duplicate edges".to_string());
                }
                *edges.entry(edge).or_default() += 1;
            }
        }
        for (&(a, b), &i) in &edges {
            if i != 1 {
                return Err(format!(
                    "duplicate edge ({a}, {b}) between {:?} {:?}",
                    mesh.vertices[a], mesh.vertices[b]
                ));
            }
            if !edges.contains_key(&(b, a)) {
                return Err("unpaired edges".to_owned());
            }
        }
        Ok(())
    }

    #[test]
    fn test_qef_merging() {
        let mut hermite = LeafHermiteData::default();

        // Add a dummy intersection with a non-zero normal; we'll be counting
        // mass points to check that the merging went smoothly
        let grad = nalgebra::Vector4::new(1.0, 0.0, 0.0, 0.0);
        let pos = nalgebra::Vector4::new(0.0, 0.0, 0.0, 1.0);
        hermite.intersections.fill(LeafIntersection { pos, grad });

        // Ensure that only one of the two sub-edges per edge contains an
        // intersection, because that's checked for in `LeafHermiteData::merge`
        let mut hermites = [hermite; 8];
        for i in 0..12 {
            let e = Edge::new(i);
            let (_start, end) = e.corners();
            hermites[end.index()].intersections[i as usize] =
                LeafIntersection::default();
        }

        let merged = LeafHermiteData::merge(hermites).unwrap();
        for i in merged.intersections {
            assert_eq!(i.grad, grad);
            assert_eq!(i.pos, pos);
        }
        // Each face in the merged cell should include the accumulation of four
        // edges from lower cells (but nothing more, because lower cells didn't
        // have face QEFs populated)
        for (i, f) in merged.face_qefs.iter().enumerate() {
            assert_eq!(
                f.mass_point().w,
                4.0,
                "bad accumulated QEF on face {i}"
            );
        }
        assert_eq!(
            merged.center_qef.mass_point().w,
            6.0,
            "bad accumulated QEF in center"
        );
    }

    /// The eight leafs of a cell of two have 54 edges between them, and a
    /// crossing of any one is in the cell's own QEF, once.
    #[test]
    fn test_qef_merging_reads_every_edge_once() {
        let mut edges = 0;
        for axis in 0..3 {
            for (i, j, k) in (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .flat_map(|(i, j)| (0..2).map(move |k| (i, j, k)))
            {
                // Where it is, in leafs: along the axis, then the two after it
                let mut at = [0; 3];
                at[axis] = k;
                at[(axis + 1) % 3] = i;
                at[(axis + 2) % 3] = j;
                let mut pos = nalgebra::Vector4::from_element(1.0);
                for n in 0..3 {
                    pos[n] = at[n] as f32;
                }
                pos[axis] += 0.25;
                let grad = nalgebra::Vector4::new(0.0, 0.6, 0.8, 0.0);

                // Each of the leafs about it has it, as a build gives it to them
                let mut leafs = [LeafHermiteData::default(); 8];
                for (n, leaf) in leafs.iter_mut().enumerate() {
                    let side = |m: usize| at[m] as i32 - ((n >> m) & 1) as i32;
                    let (u, v) = (side((axis + 1) % 3), side((axis + 2) % 3));
                    if side(axis) == 0
                        && (0..2).contains(&u)
                        && (0..2).contains(&v)
                    {
                        leaf.intersections[axis * 4 + (u + 2 * v) as usize] =
                            LeafIntersection { pos, grad };
                    }
                }
                let merged = LeafHermiteData::merge(leafs).unwrap();
                assert_eq!(
                    merged.intersection_count(),
                    1.0,
                    "the edge at {at:?} along {axis}"
                );
                edges += 1;
            }
        }
        assert_eq!(edges, 54);
    }

    /// And what has been gathered in a leaf's face or middle is in it once too,
    /// whether the face is one of the cell's or between two leafs.
    #[test]
    fn test_qef_merging_reads_every_face_once() {
        let one: QuadraticErrorSolver = LeafIntersection {
            pos: nalgebra::Vector4::new(0.3, 0.4, 0.5, 1.0),
            grad: nalgebra::Vector4::new(0.0, 0.6, 0.8, 0.0),
        }
        .into();
        for n in 0..8 {
            let mut leafs = [LeafHermiteData::default(); 8];
            leafs[n].center_qef = one;
            let merged = LeafHermiteData::merge(leafs).unwrap();
            assert_eq!(merged.intersection_count(), 1.0, "the middle of {n}");
            for axis in 0..3 {
                for side in 0..2 {
                    let mut leafs = [LeafHermiteData::default(); 8];
                    leafs[n].face_qefs[axis * 2 + side] = one;
                    // The leaf on the face's other side has it as well
                    if (n >> axis) & 1 != side {
                        leafs[n ^ (1 << axis)].face_qefs[axis * 2 + 1 - side] =
                            one;
                    }
                    let merged = LeafHermiteData::merge(leafs).unwrap();
                    assert_eq!(
                        merged.intersection_count(),
                        1.0,
                        "side {side} of {n} along {axis}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_qef_near_planar() {
        let shape = tree_to_shape(sphere([0.0; 3], 0.75));

        let settings = Settings {
            depth: 4,
            ..Default::default()
        };

        let octree = Octree::build(&shape, &settings).unwrap().walk_dual();
        for v in octree.vertices.iter() {
            let n = v.norm();
            assert!(n > 0.7 && n < 0.8, "invalid vertex at {v:?}: {n}");
        }
    }

    #[test]
    fn test_mesh_vars() {
        let (x, y, z) = Tree::axes();
        let v = Var::new();
        let c = Tree::from(v);
        let sphere = (x.square() + y.square() + z.square()).sqrt() - c;
        let shape = VmShape::from(sphere);

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 4,
                threads,
                ..Default::default()
            };

            for r in [0.5, 0.75] {
                let mut vars = ShapeVars::new();
                vars.insert(v.index().unwrap(), r);
                let shape = shape.bind(&vars).unwrap();
                let octree =
                    Octree::build(&shape, &settings).unwrap().walk_dual();
                for v in octree.vertices.iter() {
                    let n = v.norm();
                    assert!(
                        n > r - 0.05 && n < r + 0.05,
                        "invalid vertex at {v:?}: {n} != {r} with threads {:?}",
                        threads.map(|t| t.thread_count())
                    );
                }
            }
        }
    }

    #[test]
    fn test_octree_cancel() {
        let (x, y, z) = Tree::axes();
        let sphere = (x.square() + y.square() + z.square()).sqrt() - 1.0;
        let shape = tree_to_shape(sphere);

        for threads in [None, Some(&ThreadPool::Global)] {
            let settings = Settings {
                depth: 4,
                threads,
                ..Default::default()
            };
            let c = settings.cancel.clone();
            c.cancel();

            assert!(Octree::build(&shape, &settings).is_none());
        }
    }
}
