//! A writer for VTK unstructured grid files (`.vtu`), which ParaView reads.

use crate::mesh::{CellType, Mesh};
use oxpetsc_core::{Result, bail, ensure};
use std::fmt::Write as _;
use std::path::Path;

/// Where the values of a [`VtuField`] live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Location {
    /// One value per vertex.
    Vertices,
    /// One value per cell.
    Cells,
}

/// A field to write with [`Mesh::write_vtu`]: `components` values per vertex or per cell.
#[derive(Clone, Copy, Debug)]
pub struct VtuField<'a> {
    /// The name ParaView shows.
    pub name: &'a str,
    /// Where the values live.
    pub location: Location,
    /// Values per vertex or cell: 1 for a scalar, the dimension for a vector.
    pub components: usize,
    /// The values, entity by entity.
    pub values: &'a [f64],
}

fn vtk_type(cell_type: CellType) -> u8 {
    match cell_type {
        CellType::Point => 1,
        CellType::Segment => 3,
        CellType::Triangle => 5,
        CellType::Tetrahedron => 10,
        CellType::Quadrilateral => 9,
        CellType::Hexahedron => 12,
    }
}

fn data_array(
    out: &mut String,
    name: &str,
    ty: &str,
    components: usize,
    values: impl Iterator<Item = String>,
) {
    let _ = writeln!(
        out,
        "<DataArray type=\"{ty}\" Name=\"{name}\" NumberOfComponents=\"{components}\" format=\"ascii\">"
    );
    for v in values {
        out.push_str(&v);
        out.push(' ');
    }
    out.push_str("\n</DataArray>\n");
}

#[track_caller]
pub(crate) fn write(mesh: &Mesh, path: &Path, fields: &[VtuField<'_>]) -> Result<()> {
    let (nv, nc, dim) = (mesh.num_vertices(), mesh.num_cells(), mesh.dim());
    for f in fields {
        let n = match f.location {
            Location::Vertices => nv,
            Location::Cells => nc,
        };
        ensure!(
            f.components > 0 && f.values.len() == n * f.components,
            ArgWrong,
            "field {} has {} values, not {} entities times {} components",
            f.name,
            f.values.len(),
            n,
            f.components
        );
    }
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\"?>\n");
    out.push_str(
        "<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n",
    );
    let _ = writeln!(
        out,
        "<UnstructuredGrid>\n<Piece NumberOfPoints=\"{nv}\" NumberOfCells=\"{nc}\">"
    );
    out.push_str("<Points>\n");
    // VTK points have three coordinates.
    let points = (0..nv)
        .flat_map(|v| (0..3).map(move |k| (v, k)))
        .map(|(v, k)| {
            if k < dim {
                format!("{}", mesh.vertex(v)[k])
            } else {
                "0".to_string()
            }
        });
    data_array(&mut out, "Points", "Float64", 3, points);
    out.push_str("</Points>\n<Cells>\n");
    let per = mesh.cell_type().vertices();
    data_array(
        &mut out,
        "connectivity",
        "Int64",
        1,
        mesh.cells().iter().map(|v| v.to_string()),
    );
    data_array(
        &mut out,
        "offsets",
        "Int64",
        1,
        (1..=nc).map(|c| (c * per).to_string()),
    );
    let ty = vtk_type(mesh.cell_type());
    data_array(
        &mut out,
        "types",
        "UInt8",
        1,
        (0..nc).map(|_| ty.to_string()),
    );
    out.push_str("</Cells>\n");
    for (location, tag) in [
        (Location::Vertices, "PointData"),
        (Location::Cells, "CellData"),
    ] {
        let _ = writeln!(out, "<{tag}>");
        for f in fields.iter().filter(|f| f.location == location) {
            data_array(
                &mut out,
                f.name,
                "Float64",
                f.components,
                f.values.iter().map(|v| format!("{v}")),
            );
        }
        let _ = writeln!(out, "</{tag}>");
    }
    out.push_str("</Piece>\n</UnstructuredGrid>\n</VTKFile>\n");
    if let Err(e) = std::fs::write(path, out) {
        bail!(Io, "cannot write {}: {e}", path.display());
    }
    Ok(())
}
