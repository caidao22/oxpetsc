// Unit cube of hexahedra (tetrahedra split into four, so cells are not parallelepipeds) with
// named faces, for oxpetsc's hexahedron tests.
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};
MeshSize{ PointsOf{ Volume{1}; } } = 1;
Mesh.SubdivisionAlgorithm = 2;
Physical Surface("left", 1) = {1};
Physical Surface("right", 2) = {2};
Physical Surface("bottom", 31) = {5};
Physical Surface("sides", 32) = {1, 2, 3, 4, 6};
Physical Volume("solid", 41) = {1};
