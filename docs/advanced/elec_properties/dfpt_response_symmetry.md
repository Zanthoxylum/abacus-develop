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
For both q and k, each fractional difference from the nearest integer
must be at most `1e-8` in magnitude. This geometric test leaves the
physical q supplied by the user unchanged. Near a symmetry line, some
rotations may pass individually while their product fails. In that case
the solver uses all k pairs with unit multiplicity and skips projection.
The same fallback applies to ambiguous k images and incompatible FFT
grids or harmonic support. The log reports the reason.
These checks apply at each requested q independently. Gamma uses the
ground-state basis and ordering.
