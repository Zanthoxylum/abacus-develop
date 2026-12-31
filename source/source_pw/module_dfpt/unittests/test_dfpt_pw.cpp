#include "dfpt_test_tool.h"
#include "source_base/complexmatrix.h"
#include "source_base/matrix.h"
#include "source_pw/module_dfpt/dfpt_pw_data.h"

#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace ModuleDFPT
{
TEST_F(DFPTResponseTest, CompleteFiniteResultsPassPublicationQualification)
{
    seed_q_results();
    EXPECT_TRUE(driver_.verify_response_qualification().ok);
}

TEST_F(DFPTResponseTest, UnverifiedResponseCannotBePublished)
{
    seed_q_results();
    data().set_converged(0, 0, false);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Unverified DFPT response");
}

TEST_F(DFPTResponseTest, MissingFrequencyCannotBePublished)
{
    seed_q_results();
    data().set_phon_freq(0, {0.0, 1.0});
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "complete phonon spectrum");
}

TEST_F(DFPTResponseTest, NonfiniteRawMatrixCannotBePublished)
{
    seed_q_results();
    ModuleBase::ComplexMatrix matrix = data().get_dynmat_raw(0);
    matrix(0, 1) = std::numeric_limits<double>::quiet_NaN();
    data().set_dynmat_raw(0, matrix);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Nonfinite raw DFPT matrix");
}

TEST_F(DFPTResponseTest, RequestedPolarProductsCannotBeMissing)
{
    seed_q_results();
    driver_.set_compute_q0(true);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing verified dielectric");
}

TEST_F(DFPTResponseTest, MissingSecondRawMatrixCannotBePublished)
{
    seed_q_results();
    data().set_dynmat_raw(1, ModuleBase::ComplexMatrix(2, 2));
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing complete raw DFPT matrix");
}

TEST_F(DFPTResponseTest, RejectedBlockCannotContributeToQualifiedRetry)
{
    const int gamma = 0;
    DFPT_PW_Data &responses = data();
    const DFPT_PW::ResponseResult clean_run = driver_.run_report();
    ASSERT_TRUE(clean_run.ok) << clean_run.message;
    const DFPT_PW::ResponseResult clean_check = driver_.verify_response_qualification();
    ASSERT_TRUE(clean_check.ok) << clean_check.message;
    const ModuleBase::ComplexMatrix clean_dyn = responses.get_dynmat_raw(gamma);

    // Leave a displacement pending, then reject the same q either inside
    // the solver or before the q loop. Both retries must start clean.
    const int solve_budget = responses.get_max_iter();
    const int one_step = 1;
    const std::vector<double> k_rr = xc_kernel_.k_rr;
    ASSERT_FALSE(k_rr.empty());
    for (const bool short_kernel : {false, true})
    {
        const DFPT_PW::ResponseResult pending = run_gamma_disp();
        ASSERT_TRUE(pending.ok) << pending.message;
        if (short_kernel)
        {
            xc_kernel_.k_rr.pop_back();
        }
        else
        {
            driver_.set_max_iter(one_step);
        }
        const DFPT_PW::ResponseResult rejected = driver_.run_report();
        const std::string reason = short_kernel ? "Invalid DFPT XC fields" : "stage=displacement q_index=0";
        expect_failure(rejected, reason);
        const DFPT_PW::ResponseResult failed_check = driver_.verify_response_qualification();
        EXPECT_FALSE(failed_check.ok);

        xc_kernel_.k_rr = k_rr;
        driver_.set_max_iter(solve_budget);
        const DFPT_PW::ResponseResult retry = driver_.run_report();
        ASSERT_TRUE(retry.ok) << retry.message;
        const DFPT_PW::ResponseResult retry_check = driver_.verify_response_qualification();
        ASSERT_TRUE(retry_check.ok) << retry_check.message;
        const ModuleBase::ComplexMatrix retry_dyn = responses.get_dynmat_raw(gamma);
        const int modes = 3 * cell_.nat;
        ASSERT_EQ(clean_dyn.nr, modes);
        ASSERT_EQ(clean_dyn.nc, modes);
        ASSERT_EQ(retry_dyn.nr, modes);
        ASSERT_EQ(retry_dyn.nc, modes);
        const double dyn_tol = 1.0e-12; // Ry / (bohr^2 amu), before ASR
        for (int row = 0; row < modes; ++row)
        {
            for (int col = 0; col < modes; ++col)
            {
                const std::complex<double> dyn_diff = retry_dyn(row, col) - clean_dyn(row, col);
                const double abs_diff = std::abs(dyn_diff);
                EXPECT_LT(abs_diff, dyn_tol) << row << ", " << col;
            }
        }
    }
}

TEST_F(DFPTResponseTest, DielectricAloneCannotQualifyPolarProducts)
{
    seed_q_results();
    driver_.set_compute_q0(true);
    data().set_dielectric(ModuleBase::matrix(3, 3));
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing verified Born");
}

TEST_F(DFPTResponseTest, LotoRequiresTheCompleteCorrectedSpectrum)
{
    seed_q_results();
    driver_.set_compute_q0(true);
    data().set_dielectric(ModuleBase::matrix(3, 3));
    data().set_born(0, ModuleBase::matrix(3, 3));
    data().set_loto(true);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "LO-TO publication requires");
    data().set_phon_freq_loto({0.0, 1.0, 2.0});
    EXPECT_TRUE(driver_.verify_response_qualification().ok);
}

class DFPTInputTest : public DFPTResponseTest
{
  protected:
    std::vector<double> veff_r;
    DFPT_PW_InitContext gs_ctx{};

    void SetUp() override
    {
        DFPTResponseTest::SetUp();
        veff_r.resize(rho_.nrxx);
        gs_ctx.ucell = &cell_;
        gs_ctx.psi = &states_;
        gs_ctx.pw_rho = &rho_;
        gs_ctx.pw_wfc = &wfc_;
        gs_ctx.sf = &structure_;
        gs_ctx.veff_r = &veff_r;
        gs_ctx.wg = &weights_;
        gs_ctx.eig = &energies_;
        gs_ctx.nelec = 2.0;
        gs_ctx.ecutwfc = dfpt_test::ecutwfc;
    }

    void expect_rejected(const DFPT_PW_InitContext &case_ctx, const char *diagnostic)
    {
        EXPECT_EXIT(
            {
                std::streambuf *error_stream = std::cerr.rdbuf();
                std::cout.rdbuf(error_stream);
                DFPT_PW driver;
                driver.init(case_ctx);
            },
            ::testing::ExitedWithCode(1), diagnostic);
    }
};

TEST_F(DFPTInputTest, RequiredObjectsMustExistBeforeCopying)
{
    DFPT_PW_InitContext case_ctx = gs_ctx;
    case_ctx.ucell = nullptr;
    expect_rejected(case_ctx, "ucell");
    case_ctx = gs_ctx;
    case_ctx.psi = nullptr;
    expect_rejected(case_ctx, "psi");
    case_ctx = gs_ctx;
    case_ctx.veff_r = nullptr;
    expect_rejected(case_ctx, "veff_r");
    case_ctx = gs_ctx;
    case_ctx.wg = nullptr;
    expect_rejected(case_ctx, "wg");
    case_ctx = gs_ctx;
    case_ctx.eig = nullptr;
    expect_rejected(case_ctx, "eig");
    case_ctx = gs_ctx;
    UnitCell empty_cell;
    case_ctx.ucell = &empty_cell;
    expect_rejected(case_ctx, "unit cell");
}

TEST_F(DFPTInputTest, MissingBasisOrStructureFactorCannotSelectTheSkeleton)
{
    DFPT_PW_InitContext case_ctx = gs_ctx;
    case_ctx.sf = nullptr;
    expect_rejected(case_ctx, "sf");
    case_ctx = gs_ctx;
    case_ctx.pw_wfc = nullptr;
    expect_rejected(case_ctx, "pw_wfc");
    case_ctx = gs_ctx;
    case_ctx.pw_rho = nullptr;
    expect_rejected(case_ctx, "pw_rho");
    case_ctx.pw_wfc = nullptr;
    case_ctx.sf = nullptr;
    expect_rejected(case_ctx, "pw_rho");
}

TEST_F(DFPTInputTest, GroundStateMustCoverTheWavefunctionBasis)
{
    const int nk = states_.get_nk();
    const int nbands = states_.get_nbands();
    const int extra_k = nk + 1;
    const int short_basis = wfc_.npwk_max - 1;
    const int short_bands = nbands - 1;
    ASSERT_GT(short_basis, 0);
    ASSERT_GT(short_bands, 0);

    DFPT_PW_InitContext case_ctx = gs_ctx;
    psi::Psi<std::complex<double>> bad_psi;
    case_ctx.psi = &bad_psi;
    expect_rejected(case_ctx, "wavefunction");
    bad_psi.resize(extra_k, nbands, wfc_.npwk_max);
    expect_rejected(case_ctx, "wavefunction");
    bad_psi.resize(nk, nbands, short_basis);
    expect_rejected(case_ctx, "wavefunction");

    case_ctx = gs_ctx;
    ModuleBase::matrix short_eig(nk, short_bands);
    case_ctx.eig = &short_eig;
    expect_rejected(case_ctx, "eigenvalues");
    ModuleBase::matrix extra_k_eig(extra_k, nbands);
    case_ctx.eig = &extra_k_eig;
    expect_rejected(case_ctx, "eigenvalues");

    case_ctx = gs_ctx;
    ModuleBase::matrix empty_wg;
    case_ctx.wg = &empty_wg;
    expect_rejected(case_ctx, "occupations");

    const int gamma_k = 0;
    const int npw_gamma = wfc_.npwk[gamma_k];
    wfc_.npwk[gamma_k] = -1;
    expect_rejected(gs_ctx, "plane-wave count");
    wfc_.npwk[gamma_k] = wfc_.npwk_max + 1;
    expect_rejected(gs_ctx, "plane-wave count");

    // Local storage validation alone permits an empty k sphere.
    wfc_.npwk[gamma_k] = 0;
    DFPT_PW empty_sphere;
    empty_sphere.init(gs_ctx);
    EXPECT_EQ(empty_sphere.get_nq(), 1);
    wfc_.npwk[gamma_k] = npw_gamma;
}

TEST_F(DFPTInputTest, PotentialsUseTheLocalChargeGrid)
{
    DFPT_PW driver;
    driver.init(gs_ctx);
    const int nq = driver.get_nq();
    EXPECT_EQ(nq, 1);

    DFPT_PW_InitContext case_ctx = gs_ctx;
    std::vector<double> vxc_r;
    case_ctx.vxc_r = &vxc_r;
    DFPT_PW empty_vxc;
    empty_vxc.init(case_ctx);
    const int nq_empty_vxc = empty_vxc.get_nq();
    EXPECT_EQ(nq_empty_vxc, 1);

    const double vxc_ry = 1.0;
    vxc_r.push_back(vxc_ry);
    expect_rejected(case_ctx, "vxc_r");
    veff_r.pop_back();
    expect_rejected(gs_ctx, "veff_r");
}
} // namespace ModuleDFPT
