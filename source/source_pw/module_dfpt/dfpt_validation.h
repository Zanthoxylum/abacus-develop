#ifndef DFPT_VALIDATION_H
#define DFPT_VALIDATION_H

#include "source_base/matrix.h"
#include "source_base/vector3.h"

#include <complex>
#include <string>
#include <vector>

namespace ModuleDFPT
{

class DFPT_Pool;

enum class BandPartner
{
    screening,
    displacement
};

struct BandFailure
{
    int ib;
    const char *reason;
    int rank;
};

/// Agree on the occupied subspace before a rank can skip a k point.
BandFailure check_projector(
    const DFPT_Pool &pool,
    const ModuleBase::matrix &wg,
    int ik,
    int nbands,
    int projectors);

/// Check occupied response pairs before any rank consumes the first band of this k point.
/// Screened solves enter after check_projector. Displacements check their own mask.
/// The band count is replicated. Each occupied band needs both entries
/// at the local k+q width, including zero, and a nonempty basis across the pool.
BandFailure check_dv_pair(
    const DFPT_Pool &pool,
    const ModuleBase::matrix &wg,
    int ik,
    int nbands,
    const std::vector<std::vector<std::complex<double>>> &bare_g,
    const std::vector<std::vector<std::complex<double>>> &partner_g,
    BandPartner partner,
    int npw_kq);

/// A response calculation requires a converged ground-state SCF endpoint.
void validate_scf_convergence(bool converged);

/// Test the physical phonon wavevector in fractional reciprocal coordinates.
/// Do not fold reciprocal translations or apply this tolerance in Cartesian units.
inline bool is_gamma_q(const ModuleBase::Vector3<double> &q_fractional)
{
    const double gamma_norm2 = 1.0e-20; // dimensionless squared fractional norm
    return q_fractional.norm2() < gamma_norm2;
}

/// Reject fractional occupations and an occupied/empty degeneracy or
/// inversion. Eigenvalues use Ry. A fully occupied supplied band set is
/// allowed: its conduction complement can contain uncomputed PW states.
void validate_insulating_occupations(const ModuleBase::matrix &weights, const ModuleBase::matrix &eigenvalues);

/// Retain requested bands up to the actual basis capacity, including all
/// occupied states. Empty eigenstates are useful but are not mandatory.
/// Return zero if the occupied manifold does not fit.
int response_band_count(int requested, int occupied, int capacity);

/// Return an empty string for a valid joint k and k+q spectrum.
/// Each row contains only computed bands; no padded eigenvalues are used.
std::string response_spectrum_error(const std::vector<std::vector<double>> &spectra, int occupied);

/// Guard for callers without the original full uniform mesh. Such an IBZ
/// list cannot seed a per-q response list or a genuine full-mesh fallback.
void validate_response_symmetry(const ModuleBase::Vector3<double> &q_fractional, bool ibz_requested);

} // namespace ModuleDFPT
#endif // DFPT_VALIDATION_H
