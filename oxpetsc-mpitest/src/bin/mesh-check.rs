//! Checks reading Gmsh meshes of triangles, tetrahedra, quadrilaterals, and hexahedra on several
//! processes: process 0 holds the mesh, and every process
//! gets the dimension and the groups. Then checks distribution: each cell and vertex has one
//! owner, ghost cells touch owned vertices, and ghost vertices match their owners'. With face
//! rings, ghost cells have their owners' numbers and no process cut is within two faces of an
//! owned cell. Run it with any number of processes.

use oxpetsc::{CellType, Env, ErrorKind, Layout, Mesh, ReduceOp, Result, Sf};

/// Checks the copy of `whole` distributed with two face rings of ghost cells.
fn check_face_rings(whole: Mesh) -> Result<()> {
    let world = whole.comm().clone();
    let ncells = world.all_reduce(whole.num_cells() as u64, ReduceOp::Sum)?;
    let mesh = whole.distribute_faces(2)?;
    let owned = mesh.num_owned_cells();
    assert_eq!(world.all_reduce(owned as u64, ReduceOp::Sum)?, ncells);
    assert_eq!(mesh.cell_layout().global_size() as u64, ncells);
    // Ghost cells' first vertex coordinates come from their owners.
    let d = mesh.dim();
    let first = |c: usize| mesh.vertex(mesh.cell(c)[0] as usize).to_vec();
    let mine: Vec<f64> = (0..owned).flat_map(first).collect();
    let roots = Layout::from_local(&world, owned * d)?;
    let ghosts: Vec<i64> = mesh
        .ghost_cells()
        .iter()
        .flat_map(|&g| (0..d as i64).map(move |k| g * d as i64 + k))
        .collect();
    let mut got = vec![0.0; ghosts.len()];
    Sf::from_global_indices(&roots, &ghosts)?.bcast(&mine, &mut got)?;
    let want: Vec<f64> = (owned..mesh.num_cells()).flat_map(first).collect();
    assert_eq!(got, want);
    // The faces of owned cells and their neighbors with one cell lie on the unit box's sides.
    let faces = mesh.faces();
    let on_side = |f: usize| {
        (0..d).any(|k| {
            [0.0, 1.0].iter().any(|&s| {
                faces
                    .vertices(f)
                    .iter()
                    .all(|&v| (mesh.vertex(v as usize)[k] - s).abs() < 1e-12)
            })
        })
    };
    for c in 0..owned {
        for &f in faces.of_cell(c) {
            match faces.cells(f) {
                (_, None) => assert!(on_side(f)),
                (a, Some(b)) => {
                    let n = if a == c { b } else { a };
                    for &g in faces.of_cell(n) {
                        assert!(faces.cells(g).1.is_some() || on_side(g));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Checks the distributed copy of `whole`.
fn check_distribution(whole: Mesh, facets: &str) -> Result<()> {
    let world = whole.comm().clone();
    let sum = |n: usize| world.all_reduce(n as u64, ReduceOp::Sum);
    let (ncells, nvert) = (sum(whole.num_cells())?, sum(whole.num_vertices())?);
    let mesh = whole.distribute()?;
    assert_eq!(sum(mesh.num_owned_cells())?, ncells);
    assert_eq!(sum(mesh.num_owned_vertices())?, nvert);
    assert_eq!(mesh.vertex_layout().global_size() as u64, nvert);
    let owned_v = mesh.num_owned_vertices();
    for c in mesh.num_owned_cells()..mesh.num_cells() {
        assert!(mesh.cell(c).iter().any(|&v| (v as usize) < owned_v));
    }
    let measure: f64 = (0..mesh.num_owned_cells())
        .map(|c| mesh.cell_measure(c))
        .sum();
    assert!((world.all_reduce(measure, ReduceOp::Sum)? - 1.0).abs() < 1e-13);
    // Ghost coordinates come from their owners.
    let d = mesh.dim();
    let roots = Layout::from_local(&world, owned_v * d)?;
    let ghosts: Vec<i64> = (owned_v..mesh.num_vertices())
        .flat_map(|v| (0..d as i64).map(move |k| (v, k)))
        .map(|(v, k)| mesh.global_vertex(v) * d as i64 + k)
        .collect();
    let mut got = vec![0.0; ghosts.len()];
    let sf = Sf::from_global_indices(&roots, &ghosts)?;
    sf.bcast(&mesh.coordinates()[..owned_v * d], &mut got)?;
    assert_eq!(got, mesh.coordinates()[owned_v * d..]);
    // A facet is counted by the owner of its vertex with the lowest global number.
    let group = mesh.group(facets).expect("the group exists");
    let length: f64 = group
        .entities()
        .filter(|s| {
            let low = s.iter().min_by_key(|&&v| mesh.global_vertex(v as usize));
            (*low.unwrap() as usize) < owned_v
        })
        .map(|s| mesh.entity_measure(s))
        .sum();
    assert!((world.all_reduce(length, ReduceOp::Sum)? - 1.0).abs() < 1e-13);
    if world.size() > 1 {
        let again = mesh.distribute().unwrap_err();
        assert_eq!(again.kind(), ErrorKind::Unsupported);
    }
    Ok(())
}

fn main() -> Result<()> {
    let env = Env::init()?;
    let world = env.world();
    let (rank, size) = (world.rank(), world.size());
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../oxpetsc-dm/meshes");
    for (file, cell_type, groups) in [
        (
            "square-4.1-bin.msh",
            CellType::Triangle,
            ["bottom", "walls", "domain"],
        ),
        (
            "cube-2.2-ascii.msh",
            CellType::Tetrahedron,
            ["bottom", "sides", "solid"],
        ),
        (
            "square-quad.msh",
            CellType::Quadrilateral,
            ["bottom", "left", "domain"],
        ),
        (
            "cube-hex.msh",
            CellType::Hexahedron,
            ["bottom", "sides", "solid"],
        ),
    ] {
        let mesh = Mesh::read_gmsh(world, format!("{dir}/{file}"))?;
        assert_eq!(mesh.cell_type(), cell_type);
        assert_eq!((mesh.num_cells() > 0), (rank == 0), "{file} on rank {rank}");
        for name in groups {
            let g = mesh
                .group(name)
                .unwrap_or_else(|| panic!("{name} on rank {rank}"));
            assert_eq!(g.members().is_empty(), rank != 0);
        }
        // The tags agree across processes.
        let tags: i64 = mesh
            .groups()
            .iter()
            .map(|g| g.tag() as i64 * (g.dim() as i64 + 1))
            .sum();
        assert_eq!(world.all_reduce(tags, ReduceOp::Max)?, tags);
        check_face_rings(mesh.clone())?;
        check_distribution(mesh, "bottom")?;
    }
    // A missing file fails on every process.
    let err = Mesh::read_gmsh(world, format!("{dir}/missing.msh")).unwrap_err();
    let expected = if rank == 0 {
        ErrorKind::Io
    } else {
        ErrorKind::Remote
    };
    assert_eq!(err.kind(), expected);
    if rank == 0 {
        println!("mesh-check: ok on {size} processes");
    }
    Ok(())
}
