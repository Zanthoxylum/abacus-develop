#ifndef DFPT_POOL_H
#define DFPT_POOL_H

#ifdef __MPI
#include "source_base/parallel_cell.h"
#endif
#include <complex>
#include <cstddef>
#include <vector>

namespace ModulePW
{
class PW_Basis;
}

namespace ModuleDFPT
{

/// Reductions over the G shards of one PW basis. The session must establish
/// the same valid pool on all participants before binding the basis.
class DFPT_Pool
{
  public:
    /// Local operations for analytic problems without a distributed basis.
    DFPT_Pool() = default;
    explicit DFPT_Pool(const ModulePW::PW_Basis &basis);

    /// Total plane waves, or -1 for a negative shard or a count outside the int range.
    int pw_count(int npw_local) const;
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
    void sum(std::complex<double> *coeffs, std::size_t count) const;
    void sum(std::vector<std::complex<double>> &overlaps) const;

  private:
#ifdef __MPI
    ModuleBase::CommunicationDomain pool_;
#endif
};

} // namespace ModuleDFPT

#endif // DFPT_POOL_H
