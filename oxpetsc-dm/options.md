# Options

Structured grid (DMDA):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-da_grid_x` | `int` | `4` | number of grid points in x |
| `-da_grid_y` | `int` | `4` | number of grid points in y |
| `-da_grid_z` | `int` | `4` | number of grid points in z |
| `-da_processors_x` | `int` | `decide` | number of processes in x |
| `-da_processors_y` | `int` | `decide` | number of processes in y |
| `-da_processors_z` | `int` | `decide` | number of processes in z |
| `-da_stencil_type` | `(star\|box)` | `star` | stencil shape |
| `-da_stencil_width` | `int` | `1` | stencil width |
| `-da_refine` | `int` | `0` | number of times to refine the grid |
| `-da_refine_x` | `int` | `2` | refinement factor in x |
| `-da_refine_y` | `int` | `2` | refinement factor in y |
| `-da_refine_z` | `int` | `2` | refinement factor in z |

Unstructured mesh (DMPlex):

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-dm_refine` | `int` | `0` | number of times to refine the mesh |
| `-dm_refine_hierarchy` | `int` | `0` | number of refinements whose coarser meshes are kept |
