#include "source_base/constants.h"
#include "source_base/parallel_cell.h"
#include "source_basis/module_pw/pw_basis_big.h"
#include "source_basis/module_pw/pw_basis_k_big.h"
#include "source_cell/unitcell.h"
#include "source_pw/module_dfpt/dfpt_hamilt_shift.h"
#include "source_pw/module_dfpt/dfpt_stern.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{

const double wave_cutoff = 4.125; // Ry, with a cubic cell of side 2 pi bohr
const double charge_cutoff = 4 * wave_cutoff;
const double tolerance = 2.0e-12;
const int single_rank = 1;
const int one_owner = 1;
const int one_k = 1;
const int two_k = 2;
const int one_plane = 1;
const int even_nz = 12;
const int uneven_nz = 9;
const double v_mean = 0.7; // Potential components in Ry
const double v_cos = 0.6;
const double v_sin = 0.4;
const ModuleBase::Vector3<double> shifted_k(0.25, -0.125, 0.375);
// Independent normalized Fourier coefficient (v_cos - i v_sin) / 2 in Ry.
const std::complex<double> v_mode(0.3, -0.2);
const ModuleBase::Vector3<double> gamma;
const ModuleBase::Vector3<double> g_mode(-1, 1, -1);

int signed_index(int i, int n) { return i > n / 2 ? i - n : i; }

// Count every signed Miller index on the full FFT grid, including the
// complement of the cutoff sphere. With lat0 = 2 pi, G is integral.
void check_sphere(
    const ModuleBase::CommunicationDomain &pool,
    const ModulePW::PW_Basis &grid,
    const std::vector<ModuleBase::Vector3<double>> &vectors,
    const ModuleBase::Vector3<double> &k,
    double cutoff)
{
    std::vector<int> owners(grid.nxyz);
    for (const ModuleBase::Vector3<double> &g : vectors)
    {
        const int x = (static_cast<int>(g.x) + grid.nx) % grid.nx;
        const int y = (static_cast<int>(g.y) + grid.ny) % grid.ny;
        const int z = (static_cast<int>(g.z) + grid.nz) % grid.nz;
        const int index = (x * grid.ny + y) * grid.nz + z;
        const bool valid = index >= 0 && index < grid.nxyz;
        if (valid)
        {
            ++owners[index];
        }
        const int gx = signed_index(x, grid.nx);
        const int gy = signed_index(y, grid.ny);
        const int gz = signed_index(z, grid.nz);
        EXPECT_EQ(g.x, gx);
        EXPECT_EQ(g.y, gy);
        EXPECT_EQ(g.z, gz);
    }
    pool.sum(owners.data(), grid.nxyz);
    for (int i = 0; i < grid.nxyz; ++i)
    {
        const int xy = i / grid.nz;
        const int ix = xy / grid.ny;
        const int iy = xy % grid.ny;
        const int iz = i % grid.nz;
        const int gx = signed_index(ix, grid.nx);
        const int gy = signed_index(iy, grid.ny);
        const int gz = signed_index(iz, grid.nz);
        const ModuleBase::Vector3<double> g(gx, gy, gz);
        const ModuleBase::Vector3<double> gk = g + k;
        const int expected = gk.norm2() <= cutoff ? 1 : 0;
        EXPECT_EQ(owners[i], expected) << "cell " << i;
    }
}

void check_field(const std::vector<std::complex<double>> &actual, const std::vector<std::complex<double>> &expected)
{
    const size_t n = expected.size();
    for (size_t i = 0; i < n; ++i)
    {
        const std::complex<double> delta = actual[i] - expected[i];
        const double error = std::abs(delta);
        EXPECT_LE(error, tolerance) << "local index " << i;
    }
}

// The two Fourier coefficients are also the exact normalized forward
// transform. No electronic Bloch phase enters the periodic part.
std::vector<std::complex<double>> coefficients(
    const std::vector<ModuleBase::Vector3<double>> &vectors, std::complex<double> constant,
    std::complex<double> harmonic)
{
    std::vector<std::complex<double>> field_g;
    for (const ModuleBase::Vector3<double> &g : vectors)
    {
        const std::complex<double> mean = g == gamma ? constant : std::complex<double>();
        const std::complex<double> amplitude = g == g_mode ? harmonic : mean;
        field_g.push_back(amplitude);
    }
    return field_g;
}

std::vector<std::complex<double>> local_phase(const ModulePW::PW_Basis &grid)
{
    const double unit_modulus = 1.0;
    std::vector<std::complex<double>> phase(grid.nrxx);
    for (int i = 0; i < grid.nrxx; ++i)
    {
        const int xy = i / grid.nplane;
        const double x = static_cast<double>(xy / grid.ny) / grid.nx;
        const double y = static_cast<double>(xy % grid.ny) / grid.ny;
        const double z = static_cast<double>(grid.startz_current + i % grid.nplane) / grid.nz;
        const ModuleBase::Vector3<double> r(x, y, z);
        const double angle = ModuleBase::TWO_PI * (g_mode * r);
        phase[i] = std::polar(unit_modulus, angle);
    }
    return phase;
}

void check_pw_fft(
    const ModuleBase::CommunicationDomain &pool,
    ModulePW::PW_Basis &rho,
    ModulePW::PW_Basis_K &wfc,
    const ModuleDFPT::DFPT_HamiltShift &op,
    int ik,
    const std::vector<ModuleBase::Vector3<double>> &density_g,
    const std::vector<std::complex<double>> &phase,
    std::complex<double> constant)
{
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const std::vector<ModuleBase::Vector3<double>> &wave_g = basis.get_gcar_all();
    const std::complex<double> harmonic(0.25, 0.5);
    const std::vector<std::complex<double>> charge = coefficients(density_g, constant, harmonic);
    const std::vector<std::complex<double>> wave = coefficients(wave_g, constant, harmonic);
    const int local_modes = static_cast<int>(std::count(wave.begin(), wave.end(), harmonic));
    const int mode_owners = pool.sum(local_modes);
    EXPECT_EQ(mode_owners, one_owner);

    std::vector<std::complex<double>> reference(rho.nrxx);
    for (int i = 0; i < rho.nrxx; ++i)
    {
        reference[i] = constant + harmonic * phase[i];
    }
    std::vector<std::complex<double>> field_r(rho.nrxx);
    std::vector<std::complex<double>> charge_out(rho.npw);
    const size_t npw = wave.size();
    std::vector<std::complex<double>> wave_out(npw);
    rho.recip2real(charge.data(), field_r.data());
    check_field(field_r, reference);
    rho.real2recip(field_r.data(), charge_out.data());
    check_field(charge_out, charge);
    wfc.recip2real(wave.data(), field_r.data(), ik);
    check_field(field_r, reference);
    wfc.real2recip(field_r.data(), wave_out.data(), ik);
    check_field(wave_out, wave);
    rho.real2recip(reference.data(), charge_out.data());
    check_field(charge_out, charge);
    wfc.real2recip(reference.data(), wave_out.data(), ik);
    check_field(wave_out, wave);

    const std::complex<double> cross = std::conj(harmonic) * v_mode * constant;
    const double exact_v = v_mean * (std::norm(constant) + std::norm(harmonic)) + 2.0 * cross.real();
    double v_expect = op.debug_v_wfc(wave);
    const int scalar_count = 1;
    pool.sum(&v_expect, scalar_count);
    EXPECT_NEAR(v_expect, exact_v, tolerance);
    if (constant == std::complex<double>())
    {
        // The harmonic must reach the owner of G=0 even on an all-zero local input.
        op.apply(wave.data(), wave_out.data());
        const std::complex<double> v_minus = std::conj(v_mode);
        for (size_t ig = 0; ig < npw; ++ig)
        {
            if (wave_g[ig] == gamma)
            {
                const std::complex<double> delta = wave_out[ig] - v_minus * harmonic;
                const double error = std::abs(delta);
                EXPECT_LE(error, tolerance);
            }
        }
    }
}

// An independent dense wave truncated to the k sphere.
std::complex<double> psi_mode(const ModuleBase::Vector3<double> &g, const ModuleBase::Vector3<double> &k)
{
    const ModuleBase::Vector3<double> gk = g + k;
    if (gk.norm2() > wave_cutoff)
    {
        return std::complex<double>();
    }
    const ModuleBase::Vector3<double> phase_step(1.0, 1.7, 2.3);
    const double angle = g * phase_step;
    const double twice = 2.0 * angle;
    const double psi_re = 0.12 * std::sin(angle);
    const double psi_im = 0.17 * std::cos(twice);
    return std::complex<double>(psi_re, psi_im);
}

std::vector<std::complex<double>> shifted_psi(
    const ModuleDFPT::DFPT_HamiltShift &op, const std::vector<std::complex<double>> &psi_g)
{
    std::vector<std::complex<double>> hpsi_g(psi_g.size());
    op.apply(psi_g.data(), hpsi_g.data());
    return hpsi_g;
}

// Analytic convolution includes G +/- g_mode across rank boundaries.
void check_hpsi(ModuleDFPT::DFPT_HamiltShift &op, const ModuleBase::Vector3<double> &k)
{
    const double shift_ry = 0.37;
    const std::complex<double> v_minus = std::conj(v_mode);
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const int npw = op.dimension();
    std::vector<std::complex<double>> psi_g(npw);
    std::vector<std::complex<double>> exact_hpsi(npw);
    for (int ig = 0; ig < npw; ++ig)
    {
        const ModuleBase::Vector3<double> g = basis.get_gcar(ig);
        const ModuleBase::Vector3<double> gk = g + k;
        const ModuleBase::Vector3<double> minus = g - g_mode;
        const ModuleBase::Vector3<double> plus = g + g_mode;
        psi_g[ig] = psi_mode(g, k);
        exact_hpsi[ig] =
            (gk.norm2() - shift_ry + v_mean) * psi_g[ig] + v_mode * psi_mode(minus, k) + v_minus * psi_mode(plus, k);
    }
    op.set_shift(shift_ry);
    const std::vector<std::complex<double>> hpsi_g = shifted_psi(op, psi_g);
    check_field(hpsi_g, exact_hpsi);
}

bool failed_in_pool(const ModuleBase::CommunicationDomain &pool)
{
    const int failed = testing::Test::HasFailure();
    return pool.max(failed) != 0;
}

// In this Gamma sphere, the five |G|^2 shells contain 1, 6, 12, 8 and 6 modes.
// With zero potential and a -1 Ry shift the eigenvalues are 1, 2, 3, 4 and 5 Ry.
void check_cg_step(const UnitCell &cell, ModulePW::PW_Basis &rho, ModulePW::PW_Basis_K &wfc)
{
    using ModuleDFPT::DFPT_Stern;
    const std::vector<double> zero_v(rho.nrxx);
    ModuleDFPT::DFPT_HamiltShift op(cell, &rho, &wfc, zero_v, nullptr);
    const int ik = 0;
    const double shift_ry = -1.0;
    op.set_context(gamma, ik);
    op.set_shift(shift_ry);
    const int one_step = 1;
    const std::complex<double> drive(1.0, -0.5);
    const std::vector<std::complex<double>> rhs(op.dimension(), drive);
    const std::vector<std::vector<std::complex<double>>> no_occ;
    const DFPT_Stern solver(wfc);
    std::vector<std::complex<double>> dpsi;
    const DFPT_Stern::Result cg = solver.solve_report(op, no_occ, rhs, one_step, tolerance, dpsi);

    // The first step length is the inverse of the mean eigenvalue over all G.
    const double modes = 33.0;
    const double sum_e = 111.0;
    const double sum_e2 = 411.0;
    const double alpha = modes / sum_e;
    const double rel_r2 = alpha * alpha * sum_e2 / modes - 1.0;
    const double rel_residual = std::sqrt(rel_r2);
    const std::complex<double> step = alpha * drive;
    const std::vector<std::complex<double>> expected(rhs.size(), step);
    EXPECT_EQ(cg.status, DFPT_Stern::Status::IterationLimit);
    EXPECT_EQ(cg.iterations, one_step);
    EXPECT_TRUE(cg.residual_available);
    EXPECT_NEAR(cg.residual, rel_residual, tolerance);
    ASSERT_EQ(dpsi.size(), expected.size());
    check_field(dpsi, expected);
}

void init_fft(
    const ModuleBase::CommunicationDomain &pool,
    ModulePW::PW_Basis &rho,
    ModulePW::PW_Basis_K &wfc,
    const ModuleBase::Matrix3 &cell,
    int grid_xy,
    int nz,
    int nk,
    const ModuleBase::Vector3<double> *kpoints)
{
    const bool gamma_only = false;
    const int ranks = pool.size();
    const int rank = pool.rank();
    rho.initmpi(ranks, rank, pool.communicator());
    rho.initgrids(ModuleBase::TWO_PI, cell, grid_xy, grid_xy, nz);
    rho.initparameters(gamma_only, charge_cutoff);
    rho.setuptransform();
    rho.collect_local_pw();
    wfc.initmpi(ranks, rank, pool.communicator());
    wfc.initgrids(ModuleBase::TWO_PI, cell, rho.nx, rho.ny, rho.nz);
    wfc.initparameters(gamma_only, wave_cutoff, nk, kpoints);
    wfc.setuptransform();
    wfc.collect_local_pw();
}

void check_pw_slabs(int nz, int nk, int block_z)
{
    const ModuleBase::CommunicationDomain pool = ModuleBase::world_comm_domain();
    const int ranks = pool.size();
    const int rank = pool.rank();
    SCOPED_TRACE(rank);
    const char *requested = std::getenv("DFPT_TEST_RANKS");
    if (requested != nullptr)
    {
        const std::string actual = std::to_string(ranks);
        EXPECT_EQ(actual, requested) << "DFPT_TEST_RANKS must match the MPI pool size";
    }
    const bool wrong_pool = failed_in_pool(pool);
    ASSERT_FALSE(wrong_pool);

    const int grid_xy = 10;
    const int block_xy = 1;
    const ModuleBase::Matrix3 cell;
    ModulePW::PW_Basis_Big rho("cpu", "double");
    ModulePW::PW_Basis_K_Big wfc("cpu", "double");
    rho.setbxyz(block_xy, block_xy, block_z);
    wfc.setbxyz(block_xy, block_xy, block_z);
    const ModuleBase::Vector3<double> kpoints[] = {gamma, shifted_k};
    init_fft(pool, rho, wfc, cell, grid_xy, nz, nk, kpoints);

    EXPECT_DOUBLE_EQ(rho.ggecut, charge_cutoff);
    EXPECT_DOUBLE_EQ(wfc.gk_ecut, wave_cutoff);
    EXPECT_EQ(rho.nz, nz);
    EXPECT_EQ(wfc.nx, rho.nx);
    EXPECT_EQ(wfc.ny, rho.ny);
    EXPECT_EQ(wfc.nz, rho.nz);
    EXPECT_EQ(wfc.startz_current, rho.startz_current);
    EXPECT_EQ(wfc.nplane, rho.nplane);
    EXPECT_EQ(wfc.nrxx, rho.nrxx);
    const int is_empty = rho.nplane == 0;
    const int empty_ranks = pool.sum(is_empty);
    const int blocks = nz / block_z;
    const int expected_empty = ranks > blocks ? ranks - blocks : 0;
    EXPECT_EQ(empty_ranks, expected_empty);
    const int points = rho.nplane * rho.nx * rho.ny;
    EXPECT_EQ(rho.nrxx, points);
    EXPECT_GT(rho.npw, 0);
    const int end = rho.startz_current + rho.nplane;
    EXPECT_GE(rho.startz_current, 0);
    EXPECT_LE(end, nz);
    const bool bad_slabs = failed_in_pool(pool);
    ASSERT_FALSE(bad_slabs);
    std::vector<int> planes(nz);
    int *plane_counts = planes.data();
    int *first_plane = plane_counts + rho.startz_current;
    std::fill_n(first_plane, rho.nplane, one_owner);
    pool.sum(plane_counts, nz);
    for (const int count : planes)
    {
        EXPECT_EQ(count, one_owner);
    }

    ModuleBase::Vector3<double> *const density_end = rho.gcar + rho.npw;
    const std::vector<ModuleBase::Vector3<double>> density_g(rho.gcar, density_end);
    check_sphere(pool, rho, density_g, gamma, charge_cutoff);
    const std::vector<std::complex<double>> phase = local_phase(rho);
    std::vector<double> potential(rho.nrxx);
    for (int i = 0; i < rho.nrxx; ++i)
    {
        potential[i] = v_mean + v_cos * phase[i].real() + v_sin * phase[i].imag();
    }
    UnitCell empty;
    empty.tpiba2 = 1.0;
    check_cg_step(empty, rho, wfc);
    ModuleDFPT::DFPT_HamiltShift op(empty, &rho, &wfc, potential, nullptr);
    for (int ik = 0; ik < nk; ++ik)
    {
        SCOPED_TRACE(ik);
        op.set_context(gamma, ik);
        const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
        const int npw = op.dimension();
        EXPECT_EQ(npw, wfc.npwk[ik]);
        EXPECT_GT(npw, 0);
        const bool bad_sphere = failed_in_pool(pool);
        ASSERT_FALSE(bad_sphere);
        const std::vector<ModuleBase::Vector3<double>> &wave_g = basis.get_gcar_all();
        check_sphere(pool, wfc, wave_g, kpoints[ik], wave_cutoff);
        int remote_g = 0;
        for (int ig = 0; ig < npw; ++ig)
        {
            const ModuleBase::Vector3<double> g = basis.get_gcar(ig);
            const ModuleBase::Vector3<double> wave_vec = wfc.getgcar(ik, ig);
            EXPECT_EQ(g, wave_vec);
            const ModuleBase::Vector3<double> gk = g + kpoints[ik];
            const double kinetic = basis.get_gk2(ig);
            const double expected = gk.norm2();
            EXPECT_DOUBLE_EQ(kinetic, expected);
            const int ix = (static_cast<int>(g.x) + rho.nx) % rho.nx;
            const int iy = (static_cast<int>(g.y) + rho.ny) % rho.ny;
            const int rho_owner = rho.fftixy2ip[ix * rho.fftny + iy];
            EXPECT_GE(rho_owner, 0);
            EXPECT_LT(rho_owner, ranks);
            const int irho = basis.get_ig_rho(ig);
            if (rho_owner != rank)
            {
                EXPECT_EQ(irho, -1);
                ++remote_g;
            }
            else
            {
                const bool local_g = irho >= 0 && irho < rho.npw;
                EXPECT_TRUE(local_g);
                if (local_g)
                {
                    EXPECT_EQ(g, rho.gcar[irho]);
                }
            }
        }
        // Each k point must exercise the change of G ownership on these distributed grids.
        const int n_remote_g = pool.sum(remote_g);
        const bool remote_expected = ranks > single_rank;
        const bool has_remote_g = n_remote_g > 0;
        EXPECT_EQ(has_remote_g, remote_expected) << n_remote_g;
        const bool bad_owners = failed_in_pool(pool);
        ASSERT_FALSE(bad_owners);
        check_hpsi(op, kpoints[ik]);
        const std::complex<double> zero;
        check_pw_fft(pool, rho, wfc, op, ik, density_g, phase, zero);
        const std::complex<double> offset(0.75, -0.5);
        check_pw_fft(pool, rho, wfc, op, ik, density_g, phase, offset);

        const ModuleBase::Vector3<double> q_cart(0.375, -0.25, 0.25);
        const ModuleBase::Vector3<double> kq_cart = kpoints[ik] + q_cart;
        op.set_context(q_cart, ik);
        const std::vector<ModuleBase::Vector3<double>> &shifted_g = basis.get_gcar_all();
        check_sphere(pool, rho, shifted_g, kq_cart, wave_cutoff);
        check_hpsi(op, kq_cart);
    }
}

TEST(DFPTHamiltShift, SmallFiniteQUsesShiftedKineticEnergyInObliqueCell)
{
    const ModuleBase::CommunicationDomain pool = ModuleBase::world_comm_domain();
    const int grid_n = 16;
    const int ik = 0;
    const ModuleBase::Matrix3 cell(1, 0, 0.25, 0, 1, 0, 0, 0, 1.5);
    ModulePW::PW_Basis rho;
    ModulePW::PW_Basis_K wfc;
    init_fft(pool, rho, wfc, cell, grid_n, grid_n, one_k, &shifted_k);
    UnitCell empty;
    empty.tpiba2 = 1.0;
    const std::vector<double> potential(rho.nrxx, v_mean);
    ModuleDFPT::DFPT_HamiltShift op(empty, &rho, &wfc, potential, nullptr);
    const ModuleBase::Vector3<double> q_frac(0, 0, 1e-8);
    const ModuleBase::Vector3<double> q_cart = q_frac * rho.G;
    const ModuleBase::Vector3<double> kq_cart = shifted_k * rho.G + q_cart;
    const int capacity = op.try_context(q_cart, ik);
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const int npw = op.dimension();
    const int pool_npw = pool.sum(npw);
    EXPECT_EQ(capacity, pool_npw);
    ASSERT_GT(pool_npw, 0);
    const ModuleBase::Vector3<double> kq = basis.get_kplusq();
    EXPECT_EQ(kq, kq_cart);
    const std::complex<double> psi_amp(0.5, -0.25);
    const std::vector<std::complex<double>> psi_g(npw, psi_amp);
    const double v_expect = op.debug_v_wfc(psi_g);
    const double exact_v = npw * v_mean * std::norm(psi_amp);
    EXPECT_NEAR(v_expect, exact_v, tolerance);
    const std::vector<std::complex<double>> hpsi_g = shifted_psi(op, psi_g);
    for (int ig = 0; ig < npw; ++ig)
    {
        const ModuleBase::Vector3<double> gkq = basis.get_gcar(ig) + kq_cart;
        const double kinetic = basis.get_gk2(ig);
        const double exact_kin = gkq.norm2();
        EXPECT_DOUBLE_EQ(kinetic, exact_kin);
        const std::complex<double> delta = hpsi_g[ig] - (exact_kin + v_mean) * psi_amp;
        const double error = std::abs(delta);
        EXPECT_LE(error, tolerance);
    }
}

TEST(DFPTHamiltShift, GammaOnEvenSlabs) { check_pw_slabs(even_nz, one_k, one_plane); }

TEST(DFPTHamiltShift, GammaWithNonzeroElectronicKOnUnevenSlabs) { check_pw_slabs(uneven_nz, two_k, one_plane); }

TEST(DFPTHamiltShift, ThreeBlocksLeaveOneRealSpaceSlabEmptyOnFourRanks)
{
    const int block_z = 3;
    check_pw_slabs(uneven_nz, two_k, block_z);
}
} // namespace
