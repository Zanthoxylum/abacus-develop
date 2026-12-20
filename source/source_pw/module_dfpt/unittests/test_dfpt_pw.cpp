#include "dfpt_response_fixture.h"

namespace ModuleDFPT
{
TEST_F(DFPTResponseTest, CompleteFiniteResultsPassPublicationQualification)
{
    set_complete_results();
    EXPECT_TRUE(driver_.verify_response_qualification().ok);
}

TEST_F(DFPTResponseTest, UnverifiedResponseCannotBePublished)
{
    set_complete_results();
    data().set_converged(0, 0, false);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Unverified DFPT response");
}

TEST_F(DFPTResponseTest, MissingFrequencyCannotBePublished)
{
    set_complete_results();
    data().set_phon_freq(0, {0.0, 1.0});
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "complete phonon spectrum");
}

TEST_F(DFPTResponseTest, NonfiniteRawMatrixCannotBePublished)
{
    set_complete_results();
    ModuleBase::ComplexMatrix matrix = data().get_dynmat_raw(0);
    matrix(0, 1) = std::numeric_limits<double>::quiet_NaN();
    data().set_dynmat_raw(0, matrix);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Nonfinite raw DFPT matrix");
}

TEST_F(DFPTResponseTest, RequestedPolarProductsCannotBeMissing)
{
    set_complete_results();
    driver_.set_compute_q0(true);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing verified dielectric");
}

TEST_F(DFPTResponseTest, MissingSecondRawMatrixCannotBePublished)
{
    set_complete_results();
    data().set_dynmat_raw(1, ModuleBase::ComplexMatrix(2, 2));
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing complete raw DFPT matrix");
}

TEST_F(DFPTResponseTest, RejectedBlockCannotContributeToQualifiedRetry)
{
    constexpr int gamma = 0;
    DFPT_PW_Data &responses = data();
    const double solve_thr = responses.get_conv_thr();
    const DFPT_PW::ResponseResult clean_run = driver_.run_report();
    ASSERT_TRUE(clean_run.ok) << clean_run.message;
    const DFPT_PW::ResponseResult clean_check = driver_.verify_response_qualification();
    ASSERT_TRUE(clean_check.ok) << clean_check.message;
    const ModuleBase::ComplexMatrix clean_dyn = responses.get_dynmat_raw(gamma);

    // Let the columns converge but reject their electronic rows at the
    // final q check. A looser solve distinguishes these rows from the retry.
    constexpr double trial_thr = 1.0e-2;
    constexpr double reject_thr = 0.0;
    driver_.set_conv_thr(trial_thr);
    responses.set_conv_thr(reject_thr);
    const DFPT_PW::ResponseResult rejected = driver_.run_report();
    expect_failure(rejected, "Unverified DFPT response source at q_index=0");
    const DFPT_PW::ResponseResult failed_check = driver_.verify_response_qualification();
    EXPECT_FALSE(failed_check.ok);

    driver_.set_conv_thr(solve_thr);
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
    constexpr double dyn_tol = 1.0e-12; // Ry / (bohr^2 amu), before ASR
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

TEST_F(DFPTResponseTest, DielectricAloneCannotQualifyPolarProducts)
{
    set_complete_results();
    driver_.set_compute_q0(true);
    data().set_dielectric(ModuleBase::matrix(3, 3));
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "Missing verified Born");
}

TEST_F(DFPTResponseTest, LotoRequiresTheCompleteCorrectedSpectrum)
{
    set_complete_results();
    driver_.set_compute_q0(true);
    data().set_dielectric(ModuleBase::matrix(3, 3));
    data().set_born(0, ModuleBase::matrix(3, 3));
    data().set_loto(true);
    const DFPT_PW::ResponseResult result = driver_.verify_response_qualification();
    expect_failure(result, "LO-TO publication requires");
    data().set_phon_freq_loto({0.0, 1.0, 2.0});
    EXPECT_TRUE(driver_.verify_response_qualification().ok);
}
} // namespace ModuleDFPT
