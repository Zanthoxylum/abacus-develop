#include "dfpt_test_tool.h"
#include "source_pw/module_dfpt/dfpt_pw_impl.h"

#include <limits>

namespace ModuleDFPT
{
TEST_F(DFPTResponseTest, MixingControls)
{
    const int gamma = 0;
    const int atom = 0;
    const int axis = 0;
    const double invalid = std::numeric_limits<double>::quiet_NaN();
    driver_.set_conv_thr(invalid);
    DFPT_PW::Impl &solver = impl();
    const DFPT_PW::ResponseResult failed = solver.solve_displacement(gamma, atom, axis);
    expect_failure(failed, "mixing controls");
    const std::vector<std::complex<double>> cached = data().get_vsc_r(atom, axis);
    EXPECT_TRUE(cached.empty());
}

TEST_F(DFPTResponseTest, ScreeningSeed)
{
    const int gamma = 0;
    const int atom = 0;
    const int axis = 0;
    const std::string scheme = "v_sc_broyden";
    driver_.set_mix_type(scheme);
    DFPT_PW::Impl &solver = impl();
    std::vector<std::complex<double>> seed(rho_.nrxx);
    seed.front() = std::numeric_limits<double>::infinity();
    const DFPT_PW::ResponseResult failed = solver.solve_displacement(gamma, atom, axis, seed);
    expect_failure(failed, "potential seed");
    seed.front() = 1.0;
    seed.pop_back();
    const DFPT_PW::ResponseResult restarted = solver.solve_displacement(gamma, atom, axis, seed);
    ASSERT_TRUE(restarted.ok) << restarted.message;
    const std::vector<std::complex<double>> from_zero = data().get_vsc_r(atom, axis);
    ASSERT_FALSE(from_zero.empty());
    const DFPT_PW::ResponseResult clean = solver.solve_displacement(gamma, atom, axis);
    ASSERT_TRUE(clean.ok) << clean.message;
    const std::vector<std::complex<double>> reference = data().get_vsc_r(atom, axis);
    EXPECT_EQ(from_zero, reference);
}
} // namespace ModuleDFPT
