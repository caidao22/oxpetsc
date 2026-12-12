//! Checks reading Gmsh meshes on several processes: process 0 holds the mesh, and every process
//! gets the dimension and the groups. Run it with any number of processes.

use oxpetsc::{CellType, Env, ErrorKind, Mesh, ReduceOp, Result};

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
