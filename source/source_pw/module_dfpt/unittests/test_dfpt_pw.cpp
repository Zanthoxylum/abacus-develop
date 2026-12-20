#include "dfpt_response_fixture.h"

#include <iostream>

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

class DFPTInputTest : public DFPTResponseTest
{
  protected:
    std::vector<double> local_potential;
    DFPT_PW_InitContext complete{};

    void SetUp() override
    {
        DFPTResponseTest::SetUp();
        local_potential.resize(rho_.nrxx);
        complete = {false, &cell_, &states_, &rho_, &wfc_, &structure_, &local_potential, &weights_, &energies_,
            nullptr, 2.0, dfpt_test::ecutwfc, nullptr, 0, nullptr};
    }

    void expect_rejected(const DFPT_PW_InitContext &input, const char *reason)
    {
        EXPECT_EXIT(
            {
                std::cout.rdbuf(std::cerr.rdbuf());
                DFPT_PW driver;
                driver.init(input);
            },
            ::testing::ExitedWithCode(1), reason);
    }
};

TEST_F(DFPTInputTest, RequiredObjectsMustExistBeforeCopying)
{
    DFPT_PW_InitContext input = complete;
    input.ucell = nullptr;
    expect_rejected(input, "ucell");
    input = complete;
    input.psi = nullptr;
    expect_rejected(input, "psi");
    input = complete;
    input.veff_r = nullptr;
    expect_rejected(input, "veff_r");
    input = complete;
    input.wg = nullptr;
    expect_rejected(input, "wg");
    input = complete;
    input.eig = nullptr;
    expect_rejected(input, "eig");
    input = complete;
    UnitCell empty;
    input.ucell = &empty;
    expect_rejected(input, "unit cell");
}

TEST_F(DFPTInputTest, MissingBasisOrStructureFactorCannotSelectTheSkeleton)
{
    DFPT_PW_InitContext input = complete;
    input.sf = nullptr;
    expect_rejected(input, "sf");
    input = complete;
    input.pw_wfc = nullptr;
    expect_rejected(input, "pw_wfc");
    input = complete;
    input.pw_rho = nullptr;
    expect_rejected(input, "pw_rho");
    input.pw_wfc = nullptr;
    input.sf = nullptr;
    expect_rejected(input, "pw_rho");
}

TEST_F(DFPTInputTest, GroundStateMustCoverTheWavefunctionBasis)
{
    DFPT_PW_InitContext input = complete;
    psi::Psi<std::complex<double>> other;
    input.psi = &other;
    expect_rejected(input, "wavefunction");
    other.resize(2, 2, wfc_.npwk_max);
    expect_rejected(input, "wavefunction");
    const int short_basis = wfc_.npwk_max - 1;
    ASSERT_GT(short_basis, 0);
    other.resize(1, 2, short_basis);
    expect_rejected(input, "wavefunction");

    input = complete;
    ModuleBase::matrix wrong(1, 1);
    input.wg = &wrong;
    input.eig = &wrong;
    expect_rejected(input, "occupations");
    input = complete;
    ModuleBase::matrix empty;
    input.wg = &empty;
    expect_rejected(input, "occupations");
}

TEST_F(DFPTInputTest, PotentialsUseTheLocalChargeGrid)
{
    DFPT_PW_InitContext input = complete;
    DFPT_PW driver;
    driver.init(input);
    EXPECT_EQ(driver.get_nq(), 1);
    std::vector<double> field;
    input.vxc_r = &field;
    DFPT_PW without_core;
    without_core.init(input);
    EXPECT_EQ(without_core.get_nq(), 1);
    field.push_back(1.0);
    expect_rejected(input, "vxc_r");
    input = complete;
    local_potential.pop_back();
    expect_rejected(input, "veff_r");
}
} // namespace ModuleDFPT
