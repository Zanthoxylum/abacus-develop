# Finite-q symmetry in PW DFPT

Each phonon wavevector q has its own set of response pairs (k, k+q).
The irreducible ground-state mesh alone cannot determine this set.
For a nonmagnetic insulator with norm-conserving pseudopotentials, the
following rules apply to a uniform Monkhorst-Pack mesh.

| `symmetry` | Operations considered at finite q |
| --- | --- |
| `-1` | Keep all k points. An explicit list also retains its ordering and weights. |
| `0` | Identity and time reversal, when 2q is a reciprocal vector. |
| `1` | Spatial operations and their time-reversed partners, each tested at the requested q. |

For a spatial operation with reciprocal action K, the unitary member
requires qK = q + G. Its antiunitary partner requires −qK = q + G.
G is an integer reciprocal vector in fractional coordinates. A rotation
combined with time reversal may therefore preserve a generic q even when
time reversal alone does not.

The solver uses the same operations for k-pair selection, joint projection
of the 3N displacement densities and completion of both indices of the
force-constant matrix. Antiunitary members conjugate the coefficients.
The spatial rotation acts on displacement directions. Fractional translations
and Bloch phases are retained, so a finite-q matrix may remain complex.

## Reading the response count

For a C1 cell with an unshifted 3×1×1 k mesh and q = (½, 0, 0), the log
reports `2/3 k pairs` in modes 0 and 1. Gamma represents itself and the
other representative accounts for the two opposite k points. Their
quadrature weights are 1/3 and 2/3. Changing q to (⅛, 0, 0) gives
`3/3 k pairs` even if the ground-state list still contains two points.

The log also gives the unitary and antiunitary operation counts.
If the mesh, FFT grid or active harmonic support is incompatible with the
selected operations, the solver reports the reason and uses the full list.
These checks apply at each requested q independently. Gamma uses the
ground-state basis and ordering.

## Equivalent points on a q mesh

A q star groups different q points related by symmetry. For an automatic
`dfpt_qmesh`, PW DFPT keeps every point in mesh order. It solves the first
member of each star and reconstructs the matrices of its partners.

- `symmetry -1` solves every q independently.
- `symmetry 0` can map q to −q by time reversal.
- `symmetry 1` also uses the spatial operations of the crystal.

For example, with `symmetry 0` and `dfpt_qmesh 3 1 1`, a compatible grid
gives `2/3 q points solved`. The driver solves Gamma and (⅓, 0, 0) and
reconstructs (⅔, 0, 0) by complex conjugation. All three spectra and,
when requested, all three dynamical matrix files are written. The number
of k pairs at each solved q is determined separately.

A `dfpt_qfile` takes precedence and each listed q is solved in file order.
For an automatic mesh, the driver also solves every q if the operations
do not preserve the q mesh, full k mesh or FFT grid, or if the response
harmonics cannot be guaranteed to fit the grid. The log gives the reason.
A failed representative stops the calculation. Reconstructed points have
no separate response iterations or wavefunctions.
