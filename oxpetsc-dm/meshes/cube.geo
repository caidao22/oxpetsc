// Unit cube of tetrahedra with named faces, for oxpetsc's Gmsh reader tests.
SetFactory("OpenCASCADE");
Box(1) = {0, 0, 0, 1, 1, 1};
MeshSize{ PointsOf{ Volume{1}; } } = 0.5;
Physical Surface("bottom", 31) = {5};
Physical Surface("sides", 32) = {1, 2, 3, 4, 6};
Physical Volume("solid", 41) = {1};
