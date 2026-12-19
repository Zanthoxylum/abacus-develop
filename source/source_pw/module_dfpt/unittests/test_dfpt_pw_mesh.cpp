#include "dfpt_test_tool.h"
#include "source_pw/module_dfpt/dfpt_pw_impl.h"

namespace ModuleDFPT
{
DFPT_PW::ResponseResult DFPTResponseTest::run_finite_q()
{
    // Make the incoming GS energy distinguishable from the rebuilt k spectrum.
    const double initial_energy = energies_(0, 0) - 0.25;
    impl().eig_(0, 0) = initial_energy;
    const DFPT_PW::ResponseResult result = impl().run_non_gamma(1);
    EXPECT_EQ(impl().pw_rho_, &rho_);
    EXPECT_EQ(impl().pw_wfc_, &wfc_);
    EXPECT_EQ(impl().eig_(0, 0), initial_energy);
    EXPECT_EQ(impl().wg_(0, 0), weights_(0, 0));
    EXPECT_EQ(impl().gs_psi_(0, 0, 0), states_(0, 0, 0));
    return result;
}

TEST_F(DFPTResponseTest, FiniteQConvergesWithAdequateBudgets)
{
    const DFPT_PW::ResponseResult result = run_finite_q();
    ASSERT_TRUE(result.ok) << result.message;
    const std::vector<double> residuals = data().get_residuals(1, 0);
    ASSERT_FALSE(residuals.empty());
    EXPECT_LT(residuals.back(), 1e-6);
    EXPECT_TRUE(data().get_converged(1, 0));
    ASSERT_FALSE(data().get_dpsi_disp(0, 0).empty());
    EXPECT_EQ(data().get_dpsi_disp(0, 2).at(0).at(0), data().get_dpsi(1, 0, 0));
}

TEST_F(DFPTResponseTest, FiniteQRejectsMissingIncomingStates)
{
    wfc_.npwk[0] = 0;
    const DFPT_PW::ResponseResult result = run_finite_q();
    expect_failure(result, "stage=nscf leg=k q_index=1 k_index=0");
    EXPECT_TRUE(data().get_phon_freq(1).empty());
}

TEST_F(DFPTResponseTest, FiniteQRejectsMissingShiftedStates)
{
    // Keep the stored k basis intact but exclude every G at the nonzero q.
    wfc_.gk_ecut = 0.0;
    const DFPT_PW::ResponseResult result = run_finite_q();
    expect_failure(result, "stage=nscf leg=kq q_index=1 k_index=0");
    EXPECT_TRUE(data().get_phon_freq(1).empty());
}

TEST_F(DFPTResponseTest, FiniteQRejectsInnerFailure)
{
    driver_.set_lin_max_iter(1);
    const DFPT_PW::ResponseResult result = run_finite_q();
    expect_failure(result, "stage=displacement_inner q_index=1");
    EXPECT_TRUE(data().get_dpsi_disp(0, 0).empty());
    EXPECT_TRUE(data().get_vsc_r(0, 0).empty());
}

TEST_F(DFPTResponseTest, FiniteQRejectsOuterBudgetExhaustion)
{
    driver_.set_max_iter(1);
    const DFPT_PW::ResponseResult result = run_finite_q();
    expect_failure(result, "stage=displacement q_index=1");
    EXPECT_TRUE(data().get_dpsi_disp(0, 0).empty());
    EXPECT_TRUE(data().get_vsc_r(0, 0).empty());
}

void DFPTResponseTest::prepare_time_reversal_mesh(double q)
{
    ModuleSymmetry::Symmetry::symm_flag = 0;
    cell_.atoms[0].taud.resize(1);
    impl().qlist_.kvec_d[1] = ModuleBase::Vector3<double>(q, 0, 0);
    impl().full_kmesh_fractional_ = {{0, 0, 0}, {1.0 / 3.0, 0, 0}, {2.0 / 3.0, 0, 0}};
}

TEST_F(DFPTResponseTest, TimeReversalSolvesOnlyTwoPairsAtTheBoundary)
{
    prepare_time_reversal_mesh(0.5);
    const DFPT_PW::ResponseResult result = run_finite_q();
    ASSERT_TRUE(result.ok) << result.message;
    for (int dir = 0; dir < 3; ++dir)
    {
        EXPECT_EQ(data().get_dpsi_disp(0, dir).size(), 2u);
    }
}

TEST_F(DFPTResponseTest, TimeReversalKeepsAllPairsAtGenericQ)
{
    prepare_time_reversal_mesh(0.125);
    const DFPT_PW::ResponseResult result = run_finite_q();
    ASSERT_TRUE(result.ok) << result.message;
    for (int dir = 0; dir < 3; ++dir)
    {
        EXPECT_EQ(data().get_dpsi_disp(0, dir).size(), 3u);
    }
}
} // namespace ModuleDFPT
