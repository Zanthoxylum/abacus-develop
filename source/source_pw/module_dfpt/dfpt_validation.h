#ifndef DFPT_VALIDATION_H
#define DFPT_VALIDATION_H

#include "source_base/matrix.h"
#include "source_base/vector3.h"

namespace ModuleDFPT
{

/// A response calculation requires a converged ground-state SCF endpoint.
void validate_scf_convergence(bool converged);

/// Test the physical phonon wavevector in fractional reciprocal coordinates.
/// Do not fold reciprocal translations or apply this tolerance in Cartesian units.
inline bool is_gamma_q(const ModuleBase::Vector3<double> &q_fractional)
{
    constexpr double gamma_norm2 = 1.0e-20; // dimensionless squared fractional norm
    return q_fractional.norm2() < gamma_norm2;
}

/// Reject fractional occupations and an occupied/empty degeneracy or
/// inversion. Eigenvalues use Ry. A fully occupied supplied band set is
/// allowed: its conduction complement can contain uncomputed PW states.
void validate_insulating_occupations(const ModuleBase::matrix &weights, const ModuleBase::matrix &eigenvalues);

/// Non-Gamma response requires a full k mesh until per-q list reduction
/// and small-group response phases are activated together.
void validate_response_symmetry(const ModuleBase::Vector3<double> &q_fractional, bool ibz_requested);

} // namespace ModuleDFPT
#endif // DFPT_VALIDATION_H
