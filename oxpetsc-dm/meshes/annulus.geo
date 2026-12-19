// Annulus of triangles, radii 1 and 3, for finite volume tests (ex11's wall tags 100 and 101).
lc = 0.2;
Point(1) = {0, 0, 0, lc};
Point(2) = {1, 0, 0, lc}; Point(3) = {0, 1, 0, lc}; Point(4) = {-1, 0, 0, lc}; Point(5) = {0, -1, 0, lc};
Point(6) = {3, 0, 0, lc}; Point(7) = {0, 3, 0, lc}; Point(8) = {-3, 0, 0, lc}; Point(9) = {0, -3, 0, lc};
Circle(1) = {2, 1, 3}; Circle(2) = {3, 1, 4}; Circle(3) = {4, 1, 5}; Circle(4) = {5, 1, 2};
Circle(5) = {6, 1, 7}; Circle(6) = {7, 1, 8}; Circle(7) = {8, 1, 9}; Circle(8) = {9, 1, 6};
Curve Loop(1) = {5, 6, 7, 8};
Curve Loop(2) = {1, 2, 3, 4};
Plane Surface(1) = {1, 2};
Physical Curve("outer", 100) = {5, 6, 7, 8};
Physical Curve("inner", 101) = {1, 2, 3, 4};
Physical Surface("domain", 21) = {1};
