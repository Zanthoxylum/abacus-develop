#include "dfpt_pool.h"

#include "source_base/tool_quit.h"
#include "source_basis/module_pw/pw_basis.h"
#include <algorithm>
#include <limits>

namespace ModuleDFPT
{

namespace
{
const int complex_parts = 2;
}

DFPT_Pool::DFPT_Pool(const ModulePW::PW_Basis &basis)
{
#ifdef __MPI
    if (basis.pool_world == MPI_COMM_NULL)
    {
        ModuleBase::WARNING_QUIT("DFPT_Pool", "Missing PW pool communicator.");
    }
    pool_.initialize(basis.pool_world);
#else
    (void)basis;
#endif
}

int DFPT_Pool::rank() const
{
#ifdef __MPI
    return pool_.rank();
#else
    return 0;
#endif
}

int DFPT_Pool::size() const
{
#ifdef __MPI
    return pool_.size();
#else
    return 1;
#endif
}

int DFPT_Pool::first_rank(bool failed) const
{
    const int ranks = size();
    const int candidate = failed ? -rank() : -ranks;
    const int first = -max(candidate);
    return first == ranks ? -1 : first;
}

bool DFPT_Pool::any(bool failed) const
{
    const int failure = failed ? 1 : 0;
    return max(failure) != 0;
}

int DFPT_Pool::max(int count) const
{
#ifdef __MPI
    if (pool_.size() > 1)
    {
        return pool_.max(count);
    }
#endif
    return count;
}

double DFPT_Pool::max(double scale) const
{
#ifdef __MPI
    if (pool_.size() > 1)
    {
        return pool_.max(scale);
    }
#endif
    return scale;
}

void DFPT_Pool::sum(int *counts, int count) const
{
#ifdef __MPI
    if (pool_.size() > 1)
    {
        pool_.sum(counts, count);
    }
#else
    (void)counts;
    (void)count;
#endif
}

void DFPT_Pool::sum(double *coeffs, int count) const
{
#ifdef __MPI
    if (pool_.size() > 1)
    {
        pool_.sum(coeffs, count);
    }
#else
    (void)coeffs;
    (void)count;
#endif
}

void DFPT_Pool::sum(double &dot) const
{
    const int scalar = 1;
    sum(&dot, scalar);
}

void DFPT_Pool::sum(std::complex<double> &overlap) const
{
    double *parts = reinterpret_cast<double *>(&overlap);
    sum(parts, complex_parts);
}

void DFPT_Pool::sum(std::vector<std::complex<double>> &overlaps) const
{
    std::complex<double> *coeffs = overlaps.data();
    const std::size_t count = overlaps.size();
    sum(coeffs, count);
}

void DFPT_Pool::sum(std::complex<double> *coeffs, std::size_t count) const
{
    // C++11 guarantees interleaved real and imaginary parts. Bound the
    // number of complex entries before converting to the domain's int count.
    const std::size_t block_limit = std::numeric_limits<int>::max() / complex_parts;
    std::size_t offset = 0;
    while (offset < count)
    {
        const std::size_t remaining = count - offset;
        const std::size_t block = std::min(remaining, block_limit);
        const int nreal = static_cast<int>(block) * complex_parts;
        double *parts = reinterpret_cast<double *>(&coeffs[offset]);
        sum(parts, nreal);
        offset += block;
    }
}

} // namespace ModuleDFPT
