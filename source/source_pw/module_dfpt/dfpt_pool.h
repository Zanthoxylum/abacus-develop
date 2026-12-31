#ifndef DFPT_POOL_H
#define DFPT_POOL_H

#ifdef __MPI
#include "source_base/parallel_cell.h"
#endif
#include <complex>
#include <string>
#include <vector>

namespace ModulePW
{
class PW_Basis;
class PW_Basis_K;
} // namespace ModulePW

namespace ModuleDFPT
{

#ifdef __MPI
/// All world ranks must enter these checks, including ranks missing a PW basis.
std::string pw_pool_error(
    const ModulePW::PW_Basis_K *wfc,
    const ModulePW::PW_Basis *rho,
    int nbands,
    int nat);
std::string first_pw_error(const std::string &local_error);
#endif

/// Reductions over the G shards of one PW basis. The session must establish
/// the same valid pool on all participants before binding the basis.
class DFPT_Pool
{
  public:
    /// Local operations for analytic problems without a distributed basis.
    DFPT_Pool() = default;
    explicit DFPT_Pool(const ModulePW::PW_Basis &basis);

    int rank() const;
    int size() const;
    bool any(bool failed) const;
    int max(int count) const;
    double max(double scale) const;

    void sum(double &dot) const;
    void sum(std::complex<double> &overlap) const;

    /// The operator checks replicated dimensions before its first reduction.
    /// All ranks supply the same number of coefficients in the same order.
    /// A nonzero count requires a valid buffer. Counts are nonnegative.
    void sum(double *coeffs, int count) const;
    void sum(std::vector<std::complex<double>> &overlaps) const;

  private:
#ifdef __MPI
    ModuleBase::CommunicationDomain pool_;
#endif
};

} // namespace ModuleDFPT

#endif // DFPT_POOL_H
