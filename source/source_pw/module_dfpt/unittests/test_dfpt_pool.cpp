#include "source_pw/module_dfpt/dfpt_pool.h"

#include "source_base/parallel_cell.h"
#include "source_basis/module_pw/pw_basis.h"
#include <cstdlib>
#include <gtest/gtest.h>
#include <string>

namespace
{
using ModuleDFPT::DFPT_Pool;

TEST(DFPTPool, AnalyticOperatorStaysLocal)
{
    const DFPT_Pool local;
    const std::complex<double> local_dot(-0.75, 0.5);
    std::complex<double> overlap = local_dot;
    local.sum(overlap);
    EXPECT_EQ(overlap, local_dot);
    const int local_rank = local.rank();
    const int local_size = local.size();
    EXPECT_EQ(local_rank, 0);
    EXPECT_EQ(local_size, 1);
    const bool failed = false;
    const bool any_failure = local.any(failed);
    EXPECT_FALSE(any_failure);
}

TEST(DFPTPool, SumComplexOverlapsOnUnequalShards)
{
    ModulePW::PW_Basis basis;
#ifdef __MPI
    const ModuleBase::CommunicationDomain pw_group = ModuleBase::world_comm_domain();
    const int ranks = pw_group.size();
    const int rank = pw_group.rank();
    basis.initmpi(ranks, rank, pw_group.communicator());
    const char *requested = std::getenv("DFPT_TEST_RANKS");
    if (requested != nullptr)
    {
        const std::string actual = std::to_string(basis.poolnproc);
        EXPECT_EQ(actual, requested) << "DFPT_TEST_RANKS must match the MPI pool size";
    }
#endif
    const DFPT_Pool pool(basis);
    const int shard = pool.rank();
    const int pool_size = pool.size();
    EXPECT_EQ(shard, basis.poolrank);
    EXPECT_EQ(pool_size, basis.poolnproc);
    // A three-mode field with coefficients 1-i, 2-2i, 3-3i. Ranks with
    // no modes still take part in each scalar and array reduction.
    const int modes = 3;
    const int channels = 2;
    std::vector<std::complex<double>> overlaps(channels);
    std::complex<double> overlap;
    double norm2 = 0.0;
    for (int ig = basis.poolrank; ig < modes; ig += basis.poolnproc)
    {
        const double amplitude = ig + 1;
        const std::complex<double> psi_g(amplitude, -amplitude);
        overlap += psi_g;
        overlaps[0] += psi_g;
        overlaps[1] += std::conj(psi_g) * amplitude;
        norm2 += std::norm(psi_g);
    }
    pool.sum(overlap);
    pool.sum(overlaps);
    pool.sum(norm2);
    const std::complex<double> sum_psi(6.0, -6.0);
    const std::complex<double> weighted(14.0, 14.0);
    EXPECT_EQ(overlap, sum_psi);
    EXPECT_EQ(overlaps[0], sum_psi);
    EXPECT_EQ(overlaps[1], weighted);
    EXPECT_DOUBLE_EQ(norm2, 28.0);
    std::vector<std::complex<double>> no_channels;
    pool.sum(no_channels);
    EXPECT_TRUE(no_channels.empty());

    const int last_rank = basis.poolnproc - 1;
    const bool failed = basis.poolrank == last_rank;
    const double scale = basis.poolrank + 0.5;
    const double max_scale = last_rank + 0.5;
    const bool any_failure = pool.any(failed);
    const int highest_rank = pool.max(basis.poolrank);
    const double pool_scale = pool.max(scale);
    EXPECT_TRUE(any_failure);
    EXPECT_EQ(highest_rank, last_rank);
    EXPECT_DOUBLE_EQ(pool_scale, max_scale);
}

#ifdef __MPI
TEST(DFPTPool, FirstError)
{
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int last_rank = world.size() - 1;
    const std::string no_error;
    const std::string accepted = ModuleDFPT::first_pw_error(no_error);
    EXPECT_TRUE(accepted.empty());
    const std::string reason = "Missing ground-state wavefunctions";
    const std::string local_error = world.rank() == last_rank ? reason : no_error;
    const std::string failure = ModuleDFPT::first_pw_error(local_error);
    EXPECT_EQ(failure.find(reason), 0u);
    const std::string peer_error = world.rank() == 0 ? reason : "Missing ground-state occupations";
    const std::string first = ModuleDFPT::first_pw_error(peer_error);
    EXPECT_EQ(first, reason);
}
#endif
} // namespace
