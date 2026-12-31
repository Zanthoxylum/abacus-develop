#include "source_pw/module_dfpt/dfpt_mixing.h"

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace
{
using ModuleDFPT::DFPT_Mixing;
using ModuleDFPT::DFPT_Pool;

TEST(DFPTMixing, UnmixedDefect)
{
    const DFPT_Pool pool;
    const int modes = 2;
    const std::vector<std::complex<double>> zero(modes);
    const std::vector<std::complex<double>> seed = {{1.0, 0.0}, {0.0, 2.0}};
    std::vector<std::complex<double>> response = {{2.0, 0.0}, {0.0, 1.0}};
    const double relative = DFPT_Mixing::defect(pool, seed, response, modes);
    const double expected = std::sqrt(0.4);
    EXPECT_DOUBLE_EQ(relative, expected);
    const double vanished = DFPT_Mixing::defect(pool, seed, zero, modes);
    const double exact = DFPT_Mixing::defect(pool, zero, zero, modes);
    EXPECT_EQ(vanished, 1.0);
    EXPECT_EQ(exact, 0.0);
    response.pop_back();
    const double missing = DFPT_Mixing::defect(pool, seed, response, modes);
    EXPECT_TRUE(std::isinf(missing));
    response.resize(modes);
    response.front() = std::numeric_limits<double>::quiet_NaN();
    const double invalid = DFPT_Mixing::defect(pool, seed, response, modes);
    EXPECT_TRUE(std::isinf(invalid));
}

TEST(DFPTMixing, ComplexHistory)
{
    const DFPT_Pool pool;
    const int depth = 2;
    const double beta = 0.5;
    DFPT_Mixing cycle(depth, beta);
    const int modes = 2;
    std::vector<std::complex<double>> seed(modes);
    const std::vector<std::complex<double>> first = {{2.0, 0.0}, {0.0, 4.0}};
    const bool started = cycle.broyden(pool, seed, first, seed);
    ASSERT_TRUE(started);
    const std::vector<std::complex<double>> half = {{1.0, 0.0}, {0.0, 2.0}};
    EXPECT_EQ(seed, half);

    // F1 - F2 = (1, 5i), with Gram entry 26 and projection -4.
    const std::vector<std::complex<double>> second = {{2.0, 0.0}, {0.0, 1.0}};
    const bool fitted = cycle.broyden(pool, seed, second, seed);
    ASSERT_TRUE(fitted);
    const double tol = 2.0e-12;
    const double mode_x_real = 37.0 / 26.0;
    const double mode_y_imag = 41.0 / 26.0;
    const std::complex<double> mode_x(mode_x_real, 0.0);
    const std::complex<double> mode_y(0.0, mode_y_imag);
    const std::complex<double> err_dx = seed[0] - mode_x;
    const std::complex<double> err_dy = seed[1] - mode_y;
    const double err_x = std::abs(err_dx);
    const double err_y = std::abs(err_dy);
    EXPECT_LT(err_x, tol);
    EXPECT_LT(err_y, tol);

    // F3 = (1, 0) has coefficients 1 and 5 in the two residual differences.
    const std::complex<double> drive_x = mode_x + 1.0;
    const std::vector<std::complex<double>> third = {drive_x, mode_y};
    const bool two_steps = cycle.broyden(pool, seed, third, seed);
    ASSERT_TRUE(two_steps);
    const double final_x_real = 59.0 / 13.0;
    const double final_y_imag = 19.0 / 13.0;
    const std::complex<double> final_x(final_x_real, 0.0);
    const std::complex<double> final_y(0.0, final_y_imag);
    const std::complex<double> last_dx = seed[0] - final_x;
    const std::complex<double> last_dy = seed[1] - final_y;
    const double last_x = std::abs(last_dx);
    const double last_y = std::abs(last_dy);
    EXPECT_LT(last_x, tol);
    EXPECT_LT(last_y, tol);
}

TEST(DFPTMixing, EmptyShard)
{
    const DFPT_Pool pool;
    const int depth = 1;
    const double beta = 0.25;
    DFPT_Mixing cycle(depth, beta);
    const std::vector<std::complex<double>> empty;
    std::vector<std::complex<double>> mixed;
    const bool started = cycle.broyden(pool, empty, empty, mixed);
    ASSERT_TRUE(started);
    EXPECT_EQ(mixed, empty);
    const std::vector<std::complex<double>> one_mode = {{1.0, -1.0}};
    const bool stale = cycle.broyden(pool, one_mode, one_mode, mixed);
    EXPECT_FALSE(stale);
    EXPECT_EQ(mixed, empty);
    const bool retried = cycle.broyden(pool, empty, empty, mixed);
    EXPECT_TRUE(retried);
    EXPECT_EQ(mixed, empty);
}

TEST(DFPTMixing, GramOverflow)
{
    const DFPT_Pool pool;
    const int depth = 2;
    const double beta = 0.5;
    DFPT_Mixing cycle(depth, beta);
    const int modes = 1;
    const std::vector<std::complex<double>> zero(modes);
    // Each residual has a finite norm squared. Their difference does not.
    const double amplitude = 6.9e153;
    const std::vector<std::complex<double>> first = {amplitude};
    const std::vector<std::complex<double>> second = {-amplitude};
    std::vector<std::complex<double>> mixed;
    const bool started = cycle.broyden(pool, zero, first, mixed);
    ASSERT_TRUE(started);
    const std::vector<std::complex<double>> saved = mixed;
    const bool rejected = !cycle.broyden(pool, zero, second, mixed);
    EXPECT_TRUE(rejected);
    EXPECT_EQ(mixed, saved);
    const bool fresh = cycle.broyden(pool, zero, first, mixed);
    EXPECT_TRUE(fresh);
    EXPECT_EQ(mixed, saved);
}
} // namespace
