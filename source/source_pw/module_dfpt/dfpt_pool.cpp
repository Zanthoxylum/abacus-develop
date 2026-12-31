#include "dfpt_pool.h"

#include "source_base/parallel_comm.h"
#include "source_base/parallel_common.h"
#include "source_base/tool_quit.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"
#include <algorithm>
#include <limits>

namespace ModuleDFPT
{

namespace
{
const int complex_parts = 2;
}

#ifdef __MPI
// Only the world is trusted before the FFT communicators have been checked.
// A root contribution also distinguishes a world handle from its pool duplicate.
std::string pw_pool_error(
    const ModulePW::PW_Basis_K *wfc,
    const ModulePW::PW_Basis *rho,
    int nbands,
    int nat)
{
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int ranks = world.size();
    const int rank = world.rank();
    const int nk = wfc ? wfc->nks : 0;
    const bool use_world = wfc && wfc->pool_world == world.communicator();
    const int fields = 4;
    int root[fields] = {};
    if (rank == 0)
    {
        root[0] = use_world;
        root[1] = nk;
        root[2] = nbands;
        root[3] = nat;
    }
    world.sum(root, fields);
    if (!wfc || !rho)
    {
        return "Missing wavefunction or charge basis";
    }
    const MPI_Comm expected = root[0] ? world.communicator() : POOL_WORLD;
    if (expected == MPI_Comm() || expected == MPI_COMM_NULL || wfc->pool_world != expected ||
        rho->pool_world != expected)
    {
        return "Inconsistent PW pool communicator";
    }
    const DFPT_Pool pool(*rho);
    const bool wfc_pool = wfc->poolnproc == ranks && wfc->poolrank == rank;
    const bool rho_pool = rho->poolnproc == ranks && rho->poolrank == rank;
    if (!wfc_pool || !rho_pool || pool.size() != ranks || pool.rank() != rank)
    {
        return "Parallel PW DFPT requires one pool without band splitting";
    }
    const bool positive = nk > 0 && nbands > 0 && nat > 0;
    if (!positive || nk != root[1] || nbands != root[2] || nat != root[3])
    {
        return "Inconsistent PW k-point, band or atom counts";
    }
    return {};
}

// Select a single reporter. Gather only its diagnostic, never all rank logs.
std::string first_pw_error(const std::string &local_error)
{
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int ranks = world.size();
    if (ranks == 1)
    {
        return local_error;
    }
    const int candidate = local_error.empty() ? -ranks : -world.rank();
    const int first_rank = -world.max(candidate);
    if (first_rank == ranks)
    {
        return {};
    }
    const int max_chars = 4096;
    std::string detail;
    if (world.rank() == first_rank)
    {
        std::string suffix;
        if (first_rank > 0)
        {
            suffix = " world_rank=" + std::to_string(first_rank);
        }
        const std::size_t available = max_chars - suffix.size();
        detail = local_error.substr(0, available) + suffix;
    }
    std::string reason = world.gather_text(detail, max_chars);
    Parallel_Common::bcast_string(reason);
    return reason;
}
#endif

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
    // C++11 guarantees interleaved real and imaginary parts. Bound the
    // number of complex entries before converting to the domain's int count.
    const std::size_t block_limit = std::numeric_limits<int>::max() / complex_parts;
    std::size_t offset = 0;
    while (offset < overlaps.size())
    {
        const std::size_t remaining = overlaps.size() - offset;
        const std::size_t block = std::min(remaining, block_limit);
        const int count = static_cast<int>(block) * complex_parts;
        double *parts = reinterpret_cast<double *>(&overlaps[offset]);
        sum(parts, count);
        offset += block;
    }
}

} // namespace ModuleDFPT
