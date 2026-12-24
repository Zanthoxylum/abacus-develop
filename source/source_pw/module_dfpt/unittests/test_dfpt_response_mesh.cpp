#include "dfpt_test_tool.h"
#include "source_cell/module_symmetry/symmetry.h"
#include "source_pw/module_dfpt/dfpt_response_mesh.h"
#include "source_pw/module_dfpt/dfpt_symm.h"

#include "gtest/gtest.h"

#include <complex>
#include <vector>

namespace
{
const bool spatial_only = false;
const bool with_tr = true;
ModuleDFPT::QResponseGeometry c4_geometry()
{
    ModuleDFPT::QResponseGeometry q_geometry;
    q_geometry.lattice = ModuleBase::Matrix3();
    q_geometry.q = {0, 0, 0.5};
    q_geometry.positions = {{0, 0, 0}};
    q_geometry.fft_grid[0] = 8;
    q_geometry.fft_grid[1] = 8;
    q_geometry.fft_grid[2] = 8;
    q_geometry.valence_response_cutoff = 4;
    // C4 alone gives one fixed point and two four-point orbits per k_z plane.
    const int ngen = 1;
    ModuleBase::Matrix3 c4z[ngen] = {{0, -1, 0, 1, 0, 0, 0, 0, 1}};
    ModuleSymmetry::Symmetry c4;
    c4.matrigen(c4z, ngen, c4.gmatrix, c4.nrotk);
    const int nat = 1;
    const std::vector<int> fixed_origin{0};
    const std::vector<std::vector<int>> atom_images(c4.nrotk, fixed_origin);
    q_geometry.space_group =
        ModuleDFPT::build_mode_images(q_geometry.lattice, c4.gmatrix, c4.gtrans, atom_images, c4.nrotk, nat);
    const int k_side = 3;
    q_geometry.full_mesh = dfpt_test::gamma_mesh(k_side, k_side, k_side);
    for (int x = -4; x <= 4; ++x)
    {
        for (int y = -4; y <= 4; ++y)
        {
            for (int z = -4; z <= 4; ++z)
            {
                q_geometry.rho_millers.emplace_back(x, y, z);
            }
        }
    }
    return q_geometry;
}
} // namespace

TEST(DFPTResponseMesh, UsesTheSameLittleGroupForListAndProjection)
{
    const ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    const ModuleDFPT::QResponsePlan kq_orbits = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    EXPECT_TRUE(kq_orbits.fallback_reason.empty());
    EXPECT_EQ(kq_orbits.full_mesh_size, 27);
    EXPECT_EQ(kq_orbits.ops.size(), 4u);
    EXPECT_EQ(kq_orbits.pairs.size(), 9u);
    int nk_in_orbits = 0;
    for (const ModuleDFPT::KQPair &pair : kq_orbits.pairs)
    {
        nk_in_orbits += pair.orbit_size;
    }
    EXPECT_EQ(nk_in_orbits, 27);
    ASSERT_FALSE(kq_orbits.rho_g_indices.empty());
    const int nmodes = 3;
    const size_t ng_rho = q_geometry.rho_millers.size();
    const std::vector<std::complex<double>> zero_g(ng_rho);
    std::vector<std::vector<std::complex<double>>> drho_g(nmodes, zero_g);
    for (size_t ig = 0; ig < kq_orbits.rho_g_indices.size(); ++ig)
    {
        const int ig_rho = kq_orbits.rho_g_indices[ig];
        const double real_part = ig + 0.5;
        const double imag_part = ig - 0.25;
        drho_g[0][ig_rho] = std::complex<double>(real_part, imag_part);
    }
    std::vector<std::vector<std::complex<double>>> sym_drho_g;
    std::vector<std::vector<std::complex<double>>> resym_drho_g;
    ModuleDFPT::project_q_response(drho_g, kq_orbits, sym_drho_g);
    ModuleDFPT::project_q_response(sym_drho_g, kq_orbits, resym_drho_g);
    for (int mode = 0; mode < nmodes; ++mode)
    {
        for (size_t ig = 0; ig < ng_rho; ++ig)
        {
            const std::complex<double> diff_g = sym_drho_g[mode][ig] - resym_drho_g[mode][ig];
            const double proj_error = std::abs(diff_g);
            EXPECT_NEAR(proj_error, 0, 1e-12);
        }
    }
}

TEST(DFPTResponseMesh, MissingRhoSupportChoosesActualFullList)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.rho_millers.clear();
    const ModuleDFPT::QResponsePlan kq_orbits = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    EXPECT_FALSE(kq_orbits.fallback_reason.empty());
    EXPECT_TRUE(kq_orbits.ops.empty());
    EXPECT_TRUE(kq_orbits.rho_g_indices.empty());
    ASSERT_EQ(kq_orbits.pairs.size(), q_geometry.full_mesh.size());
    for (size_t k = 0; k < kq_orbits.pairs.size(); ++k)
    {
        EXPECT_EQ(kq_orbits.pairs[k].orbit_size, 1);
        EXPECT_DOUBLE_EQ(kq_orbits.pairs[k].k_frac.x, q_geometry.full_mesh[k].x);
        EXPECT_DOUBLE_EQ(kq_orbits.pairs[k].k_frac.y, q_geometry.full_mesh[k].y);
        EXPECT_DOUBLE_EQ(kq_orbits.pairs[k].k_frac.z, q_geometry.full_mesh[k].z);
    }
}

TEST(DFPTResponseMesh, IncompatibleFftOrKMeshChoosesFullList)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.fft_grid[0] = 10;
    const ModuleDFPT::QResponsePlan bad_fft_grid = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    EXPECT_TRUE(bad_fft_grid.ops.empty());
    EXPECT_EQ(bad_fft_grid.pairs.size(), 27u);
    q_geometry = c4_geometry();
    q_geometry.full_mesh.pop_back();
    const ModuleDFPT::QResponsePlan open_k_mesh = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    EXPECT_TRUE(open_k_mesh.ops.empty());
    EXPECT_EQ(open_k_mesh.pairs.size(), 26u);
}

TEST(DFPTResponseMesh, GenericQDoesNotImplicitlyReduceWithTimeReversal)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.q = ModuleBase::Vector3<double>(0.173, 0.277, 0.311);
    const ModuleDFPT::QResponsePlan kq_orbits = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    EXPECT_EQ(kq_orbits.pairs.size(), 27u);
    EXPECT_TRUE(kq_orbits.ops.empty());
    const std::vector<std::vector<std::complex<double>>> drho_g = {{{1, 2}}, {{3, 4}}, {{5, 6}}};
    std::vector<std::vector<std::complex<double>>> sym_drho_g;
    ModuleDFPT::project_q_response(drho_g, kq_orbits, sym_drho_g);
    EXPECT_EQ(drho_g, sym_drho_g);
}

TEST(DFPTResponseMesh, PureTimeReversalUsesFourteenOfTwentySevenPairs)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.space_group.resize(1); // C1: no spatial reduction is available.
    const ModuleDFPT::QResponsePlan spatial_orbits = ModuleDFPT::make_q_response_plan(q_geometry, spatial_only);
    const ModuleDFPT::QResponsePlan tr_orbits = ModuleDFPT::make_q_response_plan(q_geometry, with_tr);
    EXPECT_EQ(spatial_orbits.pairs.size(), 27u);
    EXPECT_TRUE(spatial_orbits.ops.empty());
    ASSERT_EQ(tr_orbits.ops.size(), 2u);
    EXPECT_FALSE(tr_orbits.ops[0].conjugate);
    EXPECT_TRUE(tr_orbits.ops[1].conjugate);
    EXPECT_EQ(tr_orbits.pairs.size(), 14u);
    int k_pair_count = 0;
    int self_pairs = 0;
    for (const ModuleDFPT::KQPair &pair : tr_orbits.pairs)
    {
        k_pair_count += pair.orbit_size;
        self_pairs += pair.orbit_size == 1;
        EXPECT_LE(pair.orbit_size, 2);
    }
    EXPECT_EQ(k_pair_count, 27);
    EXPECT_EQ(self_pairs, 1);
    q_geometry.q = ModuleBase::Vector3<double>(0.173, 0.117, 0.071);
    const ModuleDFPT::QResponsePlan generic_orbits = ModuleDFPT::make_q_response_plan(q_geometry, with_tr);
    EXPECT_EQ(generic_orbits.pairs.size(), 27u);
    EXPECT_TRUE(generic_orbits.ops.empty()); // Pure TR cannot keep this q fixed.
}

TEST(DFPTResponseMesh, TimeReversalSelfPairsAreNotDoubled)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.space_group.resize(1);
    q_geometry.full_mesh.clear();
    for (int x = 0; x < 2; ++x)
    {
        for (int y = 0; y < 2; ++y)
        {
            for (int z = 0; z < 2; ++z)
            {
                const double kx = 0.5 * x;
                const double ky = 0.5 * y;
                const double kz = 0.5 * z;
                const ModuleBase::Vector3<double> point(kx, ky, kz);
                q_geometry.full_mesh.push_back(point);
            }
        }
    }
    const ModuleDFPT::QResponsePlan kq_orbits = ModuleDFPT::make_q_response_plan(q_geometry, with_tr);
    ASSERT_EQ(kq_orbits.ops.size(), 2u);
    ASSERT_EQ(kq_orbits.pairs.size(), 8u);
    for (const ModuleDFPT::KQPair &pair : kq_orbits.pairs)
    {
        EXPECT_EQ(pair.orbit_size, 1);
    }
}

TEST(DFPTResponseMesh, MissingAntiunitaryKImageChoosesTheCompleteList)
{
    ModuleDFPT::QResponseGeometry q_geometry = c4_geometry();
    q_geometry.space_group.resize(1);
    q_geometry.full_mesh[1].z += 0.01;
    const ModuleDFPT::QResponsePlan kq_orbits = ModuleDFPT::make_q_response_plan(q_geometry, with_tr);
    EXPECT_TRUE(kq_orbits.ops.empty());
    EXPECT_EQ(kq_orbits.pairs.size(), q_geometry.full_mesh.size());
    EXPECT_FALSE(kq_orbits.fallback_reason.empty());
}
