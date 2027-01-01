# Options

Finite element spaces:

| Option | Values | Default | Description |
| --- | --- | --- | --- |
| `-fe_reorder` | `(rcm\|none)` | `rcm` | order of the owned nodes |
| `-fe_device_assembly` | `(atomic\|colors)` | `atomic` | GPU assembly: atomic adds, or colors for the same sums on every run |
