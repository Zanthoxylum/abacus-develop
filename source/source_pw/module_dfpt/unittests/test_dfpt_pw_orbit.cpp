#include "source_base/parallel_cell.h"
#include "source_pw/module_dfpt/dfpt_pw_impl.h"

#include <gtest/gtest.h>
#include <limits>

namespace ModuleDFPT
{
namespace
{
// On one rank, Gx precedes Gy in the local array but follows it in FFT order.
// With more ranks the two harmonics live on different shards, others are empty.
std::vector<int> two_harmonics(ModulePW::PW_Basis &rho)
{
#ifdef __MPI
    const ModuleBase::CommunicationDomain pool = ModuleBase::world_comm_domain();
    const int ranks = pool.size();
    const int rank = pool.rank();
    const MPI_Comm world = pool.communicator();
    rho.initmpi(ranks, rank, world);
#endif
    rho.nx = 3;
    rho.fftnx = rho.nx;
    rho.ny = 3;
    rho.fftny = rho.ny;
    rho.nz = 1;
    rho.fftnz = rho.nz;
    rho.fftnxyz = 9;
    rho.npwtot = 2;
    const int absent = -1;
    std::vector<int> local_g(rho.fftnxyz, absent);
    rho.npw = 0;
    if (rho.poolrank == 0)
    {
        local_g[3] = rho.npw;
        ++rho.npw;
    }
    if (rho.poolnproc == 1 || rho.poolrank == 1)
    {
        local_g[1] = rho.npw;
        ++rho.npw;
    }
    return local_g;
}

TEST(DFPTOrbit, ExchangesAtomsAndAxesWithTranslationPhase)
{
    ModulePW::PW_Basis rho;
    const std::vector<int> local_g = two_harmonics(rho);
    OrbitGrid grid;
    ASSERT_TRUE(grid.index_g(rho, local_g));
    ModeOpImage identity;
    identity.image_atom = {0, 1};
    ModeOpImage mirror;
    mirror.image_atom = {1, 0};
    mirror.kg = ModuleBase::Matrix3(0, 1, 0, 1, 0, 0, 0, 0, 1);
    mirror.rot_cart = mirror.kg;
    mirror.gtrans_frac = ModuleBase::Vector3<double>(0.75, 0.25, 0.0);
    const std::vector<ModeOpImage> ops{identity, mirror};
    const int modes = 6;
    const std::vector<std::complex<double>> zero_g(rho.npw);
    std::vector<std::vector<std::complex<double>>> drho_g(modes, zero_g);
    std::vector<std::vector<std::complex<double>>> expected(modes, zero_g);
    const int gx = local_g[3];
    const int gy = local_g[1];
    if (gx >= 0)
    {
        drho_g[0][gx] = {2.0, 4.0};
        expected[0][gx] = {1.0, 2.0};
    }
    if (gy >= 0)
    {
        // Gx on atom 0 maps to Gy on atom 1 with phase -i and weight 1/2.
        expected[4][gy] = {2.0, -1.0};
    }
    std::vector<std::vector<std::complex<double>>> projected;
    ASSERT_TRUE(grid.project(rho, ops, drho_g, projected));
    ASSERT_EQ(projected.size(), expected.size());
    const double tolerance = 1.0e-13;
    for (int mode = 0; mode < modes; ++mode)
    {
        ASSERT_EQ(projected[mode].size(), expected[mode].size());
        for (int ig = 0; ig < rho.npw; ++ig)
        {
            const double error = std::abs(projected[mode][ig] - expected[mode][ig]);
            EXPECT_LT(error, tolerance);
        }
    }
}

TEST(DFPTOrbit, RejectsBrokenShardAndRebuilds)
{
    ModulePW::PW_Basis rho;
    const std::vector<int> local_g = two_harmonics(rho);
    OrbitGrid grid;
    ASSERT_TRUE(grid.index_g(rho, local_g));
    ModeOpImage identity;
    identity.image_atom = {0};
    const std::vector<ModeOpImage> ops{identity};
    const std::vector<std::complex<double>> zero_g(rho.npw);
    const int fields = 3;
    std::vector<std::vector<std::complex<double>>> drho_g(fields, zero_g);
    std::vector<std::vector<std::complex<double>>> projected;
    const int gy = local_g[1];
    if (gy >= 0)
    {
        drho_g.back().pop_back();
    }
    EXPECT_FALSE(grid.project(rho, ops, drho_g, projected));
    drho_g.back() = zero_g;
    if (gy >= 0)
    {
        drho_g.back()[gy] = std::numeric_limits<double>::infinity();
    }
    EXPECT_FALSE(grid.project(rho, ops, drho_g, projected));
    drho_g.back() = zero_g;
    std::vector<int> broken = local_g;
    if (local_g[3] >= 0)
    {
        broken[1] = local_g[3];
    }
    EXPECT_FALSE(grid.index_g(rho, broken));
    EXPECT_FALSE(grid.project(rho, ops, drho_g, projected));
    broken[1] = -1;
    EXPECT_FALSE(grid.index_g(rho, broken));
    ASSERT_TRUE(grid.index_g(rho, local_g));
    EXPECT_TRUE(grid.project(rho, ops, drho_g, projected));
    EXPECT_EQ(projected, drho_g);
    // Reusing the same allocation for a different FFT shape invalidates the map.
    rho.nx = 1;
    rho.fftnx = rho.nx;
    rho.nz = 3;
    rho.fftnz = rho.nz;
    EXPECT_FALSE(grid.project(rho, ops, drho_g, projected));
}
} // namespace
} // namespace ModuleDFPT
