# PW DFPT symmetry

The response implementation currently supports single-rank, nonmagnetic,
insulating NC-pseudopotential calculations. It rejects an unconverged GS SCF
endpoint and an occupied/empty degeneracy or inversion, including a degenerate
multiplet cut by fixed integer occupations. The gap floor is 1e-10 Ry when
computed empty bands are available; a band set containing only occupied
states remains supported. The symmetry-reduced response
solver described here is activated at Gamma for `symmetry 1` with a
nontrivial analyzed point group (`nrotk > 1`). Time-reversal-only and trivial
space-group paths remain separate validation work; use `symmetry -1` as their
full-mesh reference. For non-Gamma calculations, use
the per-q response paths described below.

## Finite-q response

All finite-q calculations use the complete response FFT basis on the existing
real-space grid. The ground-state density sphere can omit shifted harmonics.
Both k and k+q states are diagonalized in the final effective potential with
the same NSCF tolerance, `min(1e-10, 0.1 * dfpt_lin_conv_thr)`. Both spectra
must pass the insulating-gap check before any displacement is solved.
This can change previous finite-q results for `symmetry -1`.

- On a uniform Monkhorst-Pack mesh the displacements share one response
  history. With `symmetry 0`, time reversal can reduce the k list when
  2q is a reciprocal lattice vector. With `symmetry 1`, spatial operations
  and their time-reversed partners can also preserve q. Incompatible k
  meshes, FFT grids or harmonic support trigger a full-list fallback.
  With `symmetry -1` all pairs are retained.
- An explicit `symmetry -1` list retains its original k coordinates, order
  and weights. Each displacement converges separately. An IBZ list alone
  cannot supply the original mesh required for `symmetry 0` or `1`.

The driver restores the ground-state basis, wavefunctions, occupations and
energies after each finite q, including a failed response. Gamma continues
to use the original ground-state projectors.

## Reconstruction between q points

For automatic meshes, `dfpt_qstar.cpp` checks the q, k and FFT grids
before selecting representatives. The driver keeps the full q list.
Each target references an earlier, converged representative. Both
matrix indices transform with atom images, Cartesian rotations and
the translation phases at the target q. Antiunitary maps also conjugate
the matrix. The driver starts from the raw force constants and runs
the usual finalization at the target. Publication checks the source
convergence and each target's own matrix and spectrum. Explicit q
lists and `symmetry -1` retain independent solves.

## Gamma response

The ground-state IBZ k weights count complete stars, but a Cartesian
perturbation breaks the symmetry of each representative response. Multiplying
that response by its star weight alone does not reconstruct the full mesh.

`dfpt_pw_orbit.cpp` solves all 3N Cartesian displacements together, or all three
electric-field directions together. Each self-consistent iteration:

1. Solves the Sternheimer equations in the current screening potentials.
2. Accumulates the representative responses with the existing IBZ weights.
3. Projects the entire density vector using atom images, Cartesian direction
   mixing, reciprocal-grid rotations and fractional-translation phases.
4. Builds the next screening potentials from the projected densities, selecting
   the correct displacement's NLCC core response for each potential.
5. Mixes the joint vector and checks its relative input/output residual.

The joint solver respects `dfpt_mix_type`, `dfpt_mix_beta`, `dfpt_conv_thr` and
`dfpt_max_iter`. An unconverged joint response stops the calculation instead of
being marked converged. The existing full-mesh solver and Gamma ground-state
wavefunction ordering are retained.

The response wavefunctions stay in the ground-state band gauge. Physical
bilinear contractions sum over occupied bands before completing the k stars;
independent phases and unitary rotations inside equally occupied degenerate
subspaces therefore cancel. Averaging individual response wavefunctions from
different k points would require an additional band-gauge transformation.

After electronic and ionic matrix assembly, `reconstruct_gamma_matrix`
completes the weighted Gamma matrix as

```
M_full = Re[ sum_g U_g M_IBZ U_g^T / number_of_operations ].
```

`U_g` acts on both the atom and Cartesian direction of each matrix index.
The real part includes the conjugate time-reversal partners in this
nonmagnetic Gamma setting. The operation restores the full star sum only
when the preceding SCF potential is correct; it cannot repair an incorrect
or unconverged response. This completion precedes the raw matrix snapshot,
ASR and LO-TO correction. Dielectric and Born contractions use the same
projected responses and their existing tensor completion.

## Coordinate conventions

With lattice vectors in rows of `A`, the symmetry module stores direct
fractional operations as `x' = x S + t`. A Cartesian column displacement
transforms with `(A^-1 S A)^T`; a row of Fourier Miller indices transforms
with `S^-T`. These matrices must not be interchanged on a skew lattice.
The atom image, direction matrix, reciprocal rotation and translation must
all represent the same forward operation. Fourier translation phases use
the signed, unwrapped reciprocal image before FFT modulo indexing.

## Verification

For NSCF residual targets below 1e-8, candidate directions are normalized
before the linear-dependence test. An absolute cutoff would otherwise
discard valid small residuals and prevent a tight solve from converging.
The existing 1e-5 requests retain their previous arithmetic. A 200-dimensional
analytic-spectrum test checks a 1e-12 target without a full-space Ritz solve.

`dfpt_symm_q` maps signed Miller rows as
`G' = s*G*S^-T + (s*q*S^-T-q)`. The sign is +1 for a spatial operation
and -1 for its time-reversed partner. The latter conjugates the input
coefficients before the spatial action on densities and bilinears.
The active harmonic support must be closed under every selected operation.
Missing harmonics trigger a complete response list without modulo aliasing.
Analytic tests cover boundary-q
Gaussian derivatives, fractional translations modulo a lattice vector,
hexagonal K with complex cell phases, and complex matrix cross blocks.

`dfpt_pw_mesh` obtains both k and k+q states from the same per-q NSCF
pipeline. It uses a complete FFT response basis on the existing real grid;
the analytic GGA kernel accepts that basis explicitly while retaining its
GS kernel fields. Gamma continues to use the original GS basis and band
ordering. The `si_q_unitary` regression at the Si L point compares the
four representative response pairs with an independent eight-pair solve
using `symmetry 0`. In `sic_q_tr`, pure time reversal reduces three
finite-q pairs to two. The reference uses the complete `symmetry -1` list.
Analytic GGA requires Libxc. The existing amplitude
finite-difference fallback supports LDA.

Each finite-q NSCF solve retains up to the requested ground-state band
count within the actual basis capacity. All occupied states must fit.
Only computed bands enter the insulating gap check over both k and k+q.
A failed NSCF solve or invalid spectrum stops the calculation through
the same response report used by the Gamma solver.

## Error reporting and output generation

`DFPT_PW::run_report()` returns the first failed solve and its diagnostic
before any dependent response or matrix assembly. The ESolver checks this
result and verifies the data before publication. For a known failure it
asks the active session to mark the run as `Failed`, then reports the
reason through the standard two-argument `ModuleBase::WARNING_QUIT`
(exit status 1). Direct callers of `DFPT_PW::run()` retain the same
fatal behavior on a failed solve.

`DFPT_RunSession` stages the matrices and writes `Complete` last. It
reports I/O errors to the caller and never terminates the process.
Recording `Failed` is best effort. A direct exit elsewhere or an I/O
failure can leave `Running` or `Verified`. Only a successful invocation
with a matching `run_id` and `Complete` qualifies its listed products.

### Governance Exception

Generation directories, product ownership and the status file are local
to DFPT, their only current consumer. If another module needs the same
protocol, move the shared bookkeeping to the OUT.* write layer to avoid
duplicating it. Process termination stays with the existing ABACUS API.
