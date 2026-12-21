#include "source_base/constants.h"
#include "source_base/parallel_cell.h"
#include "source_base/parallel_global.h"
#include "source_basis/module_pw/pw_basis_big.h"
#include "source_basis/module_pw/pw_basis_k_big.h"
#include "source_cell/unitcell.h"
#include "source_pw/module_dfpt/dfpt_hamilt_shift.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{
using Complex = std::complex<double>;
using Vector = ModuleBase::Vector3<double>;
using Field = std::vector<Complex>;
using Domain = ModuleBase::CommunicationDomain;

constexpr double wave_cutoff = 4.125; // Ry, with a cubic cell of side 2 pi bohr
constexpr double charge_cutoff = 4 * wave_cutoff;
constexpr double tolerance = 2.0e-12;
constexpr int single_rank = 1;
constexpr int one_owner = 1;
constexpr int one_k = 1;
constexpr int two_k = 2;
constexpr int one_plane = 1;
constexpr int even_nz = 12;
constexpr int uneven_nz = 9;
constexpr double v_mean = 0.7; // Potential components in Ry
constexpr double v_cos = 0.6;
constexpr double v_sin = 0.4;
const Vector shifted_k(0.25, -0.125, 0.375);
// Independent normalized Fourier coefficient (v_cos - i v_sin) / 2 in Ry.
const Complex v_mode(0.3, -0.2);
const Vector gamma;
const Vector g_mode(-1, 1, -1);

int signed_index(int i, int n) { return i > n / 2 ? i - n : i; }

// Count every signed Miller index on the full FFT grid, including the
// complement of the cutoff sphere. With lat0 = 2 pi, G is integral.
void check_sphere(
    const Domain &pool,
    const ModulePW::PW_Basis &grid,
    const std::vector<Vector> &vectors,
    const Vector &k,
    double cutoff)
{
    std::vector<int> owners(grid.nxyz);
    for (const Vector &g : vectors)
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
    int *counts = owners.data();
    pool.sum(counts, grid.nxyz);
    for (int i = 0; i < grid.nxyz; ++i)
    {
        const int xy = i / grid.nz;
        const int ix = xy / grid.ny;
        const int iy = xy % grid.ny;
        const int iz = i % grid.nz;
        const int gx = signed_index(ix, grid.nx);
        const int gy = signed_index(iy, grid.ny);
        const int gz = signed_index(iz, grid.nz);
        const Vector g(gx, gy, gz);
        const Vector gk = g + k;
        const int expected = gk.norm2() <= cutoff ? 1 : 0;
        EXPECT_EQ(owners[i], expected) << "cell " << i;
    }
}

void check_field(const Field &actual, const Field &expected)
{
    const size_t n = expected.size();
    for (size_t i = 0; i < n; ++i)
    {
        const Complex delta = actual[i] - expected[i];
        const double error = std::abs(delta);
        EXPECT_LE(error, tolerance) << "local index " << i;
    }
}

// The two Fourier coefficients are also the exact normalized forward
// transform. No electronic Bloch phase enters the periodic part.
Field coefficients(const std::vector<Vector> &vectors, Complex constant, Complex harmonic)
{
    Field field_g;
    for (const Vector &g : vectors)
    {
        const Complex mean = g == gamma ? constant : Complex();
        const Complex amplitude = g == g_mode ? harmonic : mean;
        field_g.push_back(amplitude);
    }
    return field_g;
}

Field local_phase(const ModulePW::PW_Basis &grid)
{
    constexpr double unit_modulus = 1.0;
    Field phase(grid.nrxx);
    for (int i = 0; i < grid.nrxx; ++i)
    {
        const int xy = i / grid.nplane;
        const double x = static_cast<double>(xy / grid.ny) / grid.nx;
        const double y = static_cast<double>(xy % grid.ny) / grid.ny;
        const double z = static_cast<double>(grid.startz_current + i % grid.nplane) / grid.nz;
        const Vector r(x, y, z);
        const double angle = ModuleBase::TWO_PI * (g_mode * r);
        phase[i] = std::polar(unit_modulus, angle);
    }
    return phase;
}

void check_pw_fft(
    const Domain &pool,
    ModulePW::PW_Basis &rho,
    ModulePW::PW_Basis_K &wfc,
    const ModuleDFPT::DFPT_HamiltShift &op,
    int ik,
    const std::vector<Vector> &density_g,
    const Field &phase,
    Complex constant)
{
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const std::vector<Vector> &wave_g = basis.get_gcar_all();
    const Complex harmonic(0.25, 0.5);
    const Field charge = coefficients(density_g, constant, harmonic);
    const Field wave = coefficients(wave_g, constant, harmonic);
    const Field::const_iterator first = wave.begin();
    const Field::const_iterator last = wave.end();
    const int local_modes = static_cast<int>(std::count(first, last, harmonic));
    const int mode_owners = pool.sum(local_modes);
    EXPECT_EQ(mode_owners, one_owner);

    Field reference(rho.nrxx);
    for (int i = 0; i < rho.nrxx; ++i)
    {
        reference[i] = constant + harmonic * phase[i];
    }
    Field values(rho.nrxx);
    Field charge_out(rho.npw);
    const size_t npw = wave.size();
    Field wave_out(npw);
    const Complex *rho_g = charge.data();
    const Complex *psi_g = wave.data();
    Complex *real_grid = values.data();
    Complex *exact_grid = reference.data();
    Complex *rho_back = charge_out.data();
    Complex *psi_back = wave_out.data();
    rho.recip2real(rho_g, real_grid);
    check_field(values, reference);
    rho.real2recip(real_grid, rho_back);
    check_field(charge_out, charge);
    wfc.recip2real(psi_g, real_grid, ik);
    check_field(values, reference);
    wfc.real2recip(real_grid, psi_back, ik);
    check_field(wave_out, wave);
    rho.real2recip(exact_grid, rho_back);
    check_field(charge_out, charge);
    wfc.real2recip(exact_grid, psi_back, ik);
    check_field(wave_out, wave);

    const Complex cross = std::conj(harmonic) * v_mode * constant;
    const double exact_v = v_mean * (std::norm(constant) + std::norm(harmonic)) + 2.0 * cross.real();
    double v_expect = op.debug_v_wfc(wave);
    constexpr int scalar_count = 1;
    pool.sum(&v_expect, scalar_count);
    EXPECT_NEAR(v_expect, exact_v, tolerance);
    if (constant == Complex())
    {
        // The harmonic must reach the owner of G=0 even on an all-zero local input.
        op.apply(psi_g, psi_back);
        const Complex v_minus = std::conj(v_mode);
        for (size_t ig = 0; ig < npw; ++ig)
        {
            if (wave_g[ig] == gamma)
            {
                const Complex delta = wave_out[ig] - v_minus * harmonic;
                const double error = std::abs(delta);
                EXPECT_LE(error, tolerance);
            }
        }
    }
}

// An independent dense wave truncated to the k sphere.
Complex psi_mode(const Vector &g, const Vector &k)
{
    const Vector gk = g + k;
    if (gk.norm2() > wave_cutoff)
    {
        return Complex();
    }
    const Vector phase_step(1.0, 1.7, 2.3);
    const double angle = g * phase_step;
    const double twice = 2.0 * angle;
    const double psi_re = 0.12 * std::sin(angle);
    const double psi_im = 0.17 * std::cos(twice);
    return Complex(psi_re, psi_im);
}

Field shifted_psi(const ModuleDFPT::DFPT_HamiltShift &op, const Field &psi_g)
{
    Field hpsi_g = psi_g;
    const Complex *psi_ptr = psi_g.data();
    Complex *hpsi_ptr = hpsi_g.data();
    op.apply(psi_ptr, hpsi_ptr);
    return hpsi_g;
}

// Analytic convolution includes G +/- g_mode across rank boundaries.
void check_hpsi(ModuleDFPT::DFPT_HamiltShift &op, const Vector &k)
{
    constexpr double shift_ry = 0.37;
    const Complex v_minus = std::conj(v_mode);
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const int npw = op.dimension();
    Field psi_g(npw);
    Field exact_hpsi(npw);
    for (int ig = 0; ig < npw; ++ig)
    {
        const Vector g = basis.get_gcar(ig);
        const Vector gk = g + k;
        const Vector minus = g - g_mode;
        const Vector plus = g + g_mode;
        psi_g[ig] = psi_mode(g, k);
        exact_hpsi[ig] =
            (gk.norm2() - shift_ry + v_mean) * psi_g[ig] + v_mode * psi_mode(minus, k) + v_minus * psi_mode(plus, k);
    }
    op.set_shift(shift_ry);
    const Field hpsi_g = shifted_psi(op, psi_g);
    check_field(hpsi_g, exact_hpsi);
}

bool failed_in_pool(const Domain &pool)
{
    const int failed = testing::Test::HasFailure();
    return pool.max(failed) != 0;
}

void init_fft(
    const Domain &pool,
    ModulePW::PW_Basis &rho,
    ModulePW::PW_Basis_K &wfc,
    const ModuleBase::Matrix3 &cell,
    int grid_xy,
    int nz,
    int nk,
    const Vector *kpoints)
{
    constexpr bool gamma_only = false;
    const int ranks = pool.size();
    const int rank = pool.rank();
    rho.initmpi(ranks, rank, POOL_WORLD);
    rho.initgrids(ModuleBase::TWO_PI, cell, grid_xy, grid_xy, nz);
    rho.initparameters(gamma_only, charge_cutoff);
    rho.setuptransform();
    rho.collect_local_pw();
    wfc.initmpi(ranks, rank, POOL_WORLD);
    wfc.initgrids(ModuleBase::TWO_PI, cell, rho.nx, rho.ny, rho.nz);
    wfc.initparameters(gamma_only, wave_cutoff, nk, kpoints);
    wfc.setuptransform();
    wfc.collect_local_pw();
}

void check_pw_slabs(int nz, int nk, int block_z)
{
    Domain pool;
    pool.initialize(POOL_WORLD);
    const int ranks = pool.size();
    const int rank = pool.rank();
    SCOPED_TRACE(rank);
    const Domain world = ModuleBase::world_comm_domain();
    const int world_size = world.size();
    EXPECT_EQ(ranks, world_size);
    const char *requested = std::getenv("DFPT_TEST_RANKS");
    if (requested != nullptr)
    {
        const std::string actual = std::to_string(ranks);
        EXPECT_EQ(actual, requested) << "DFPT_TEST_RANKS must match the MPI pool size";
    }
    const bool wrong_pool = failed_in_pool(pool);
    ASSERT_FALSE(wrong_pool);

    constexpr int grid_xy = 10;
    constexpr int block_xy = 1;
    const ModuleBase::Matrix3 cell;
    ModulePW::PW_Basis_Big density("cpu", "double");
    ModulePW::PW_Basis_K_Big wfc("cpu", "double");
    density.setbxyz(block_xy, block_xy, block_z);
    wfc.setbxyz(block_xy, block_xy, block_z);
    ModulePW::PW_Basis &rho = density;
    const Vector kpoints[] = {gamma, shifted_k};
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

    Vector *const density_end = rho.gcar + rho.npw;
    const std::vector<Vector> density_g(rho.gcar, density_end);
    check_sphere(pool, rho, density_g, gamma, charge_cutoff);
    const Field phase = local_phase(rho);
    std::vector<double> potential(rho.nrxx);
    for (int i = 0; i < rho.nrxx; ++i)
    {
        potential[i] = v_mean + v_cos * phase[i].real() + v_sin * phase[i].imag();
    }
    UnitCell empty;
    empty.nat = 0;
    empty.ntype = 0;
    empty.tpiba2 = 1.0;
    ModuleDFPT::DFPT_HamiltShift op(empty, &rho, &wfc, potential, nullptr);
    int remote = 0;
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
        const std::vector<Vector> &wave_g = basis.get_gcar_all();
        check_sphere(pool, wfc, wave_g, kpoints[ik], wave_cutoff);
        for (int ig = 0; ig < npw; ++ig)
        {
            const Vector g = basis.get_gcar(ig);
            const Vector wave_vec = wfc.getgcar(ik, ig);
            EXPECT_EQ(g, wave_vec);
            const Vector gk = g + kpoints[ik];
            const double kinetic = basis.get_gk2(ig);
            const double expected = gk.norm2();
            EXPECT_DOUBLE_EQ(kinetic, expected);
            const int irho = basis.get_ig_rho(ig);
            const bool local = irho >= 0 && irho < rho.npw;
            if (local)
            {
                EXPECT_EQ(g, rho.gcar[irho]);
            }
            else
            {
                EXPECT_EQ(irho, -1);
                const int ix = (static_cast<int>(g.x) + rho.nx) % rho.nx;
                const int iy = (static_cast<int>(g.y) + rho.ny) % rho.ny;
                const int owner = rho.fftixy2ip[ix * rho.fftny + iy];
                EXPECT_GE(owner, 0);
                EXPECT_LT(owner, ranks);
                EXPECT_NE(owner, rank);
                ++remote;
            }
        }
        const bool bad_owners = failed_in_pool(pool);
        ASSERT_FALSE(bad_owners);
        check_hpsi(op, kpoints[ik]);
        const Complex zero;
        check_pw_fft(pool, rho, wfc, op, ik, density_g, phase, zero);
        const Complex offset(0.75, -0.5);
        check_pw_fft(pool, rho, wfc, op, ik, density_g, phase, offset);
    }
    // The scheduled multi-rank meshes must exercise cross-rank G ownership.
    const int n_remote_g = pool.sum(remote);
    if (ranks == single_rank)
    {
        EXPECT_EQ(n_remote_g, 0);
    }
    else if (requested != nullptr)
    {
        EXPECT_GT(n_remote_g, 0);
    }
}

TEST(DFPTHamiltShift, SmallFiniteQUsesShiftedKineticEnergyInObliqueCell)
{
    Domain pool;
    pool.initialize(POOL_WORLD);
    if (pool.size() != single_rank)
    {
        GTEST_SKIP() << "The finite-q sphere uses a single-rank charge FFT.";
    }
    constexpr int grid_n = 16;
    constexpr int ik = 0;
    const ModuleBase::Matrix3 cell(1, 0, 0.25, 0, 1, 0, 0, 0, 1.5);
    ModulePW::PW_Basis rho;
    ModulePW::PW_Basis_K wfc;
    init_fft(pool, rho, wfc, cell, grid_n, grid_n, one_k, &shifted_k);
    UnitCell empty;
    empty.nat = 0;
    empty.ntype = 0;
    empty.tpiba2 = 1.0;
    const std::vector<double> potential(rho.nrxx, v_mean);
    ModuleDFPT::DFPT_HamiltShift op(empty, &rho, &wfc, potential, nullptr);
    const Vector q_frac(0, 0, 1e-8);
    const Vector q_cart = q_frac * rho.G;
    const Vector kq_cart = shifted_k * rho.G + q_cart;
    op.set_context(q_cart, ik);
    const ModuleDFPT::DFPT_KQ_Basis &basis = op.basis();
    const int npw = op.dimension();
    ASSERT_GT(npw, 0);
    const Vector kq = basis.get_kplusq();
    EXPECT_EQ(kq, kq_cart);
    const Complex psi_amp(0.5, -0.25);
    const Field psi_g(npw, psi_amp);
    const Field hpsi_g = shifted_psi(op, psi_g);
    for (int ig = 0; ig < npw; ++ig)
    {
        const Vector gkq = basis.get_gcar(ig) + kq_cart;
        const double kinetic = basis.get_gk2(ig);
        const double exact_kin = gkq.norm2();
        EXPECT_DOUBLE_EQ(kinetic, exact_kin);
        const Complex delta = hpsi_g[ig] - (exact_kin + v_mean) * psi_amp;
        const double error = std::abs(delta);
        EXPECT_LE(error, tolerance);
    }
}

TEST(DFPTHamiltShift, GammaOnEvenSlabs) { check_pw_slabs(even_nz, one_k, one_plane); }

TEST(DFPTHamiltShift, GammaWithNonzeroElectronicKOnUnevenSlabs) { check_pw_slabs(uneven_nz, two_k, one_plane); }

TEST(DFPTHamiltShift, ThreeBlocksLeaveOneRealSpaceSlabEmptyOnFourRanks)
{
    constexpr int block_z = 3;
    check_pw_slabs(uneven_nz, two_k, block_z);
}
} // namespace

int main(int argc, char **argv)
{
    int ranks = 1;
    int rank = 0;
    int threads = 1;
    Parallel_Global::read_pal_param(argc, argv, ranks, threads, rank);
    int group_size = 1;
    int group_rank = 0;
    int group = 0;
    int pool_size = 1;
    int pool_rank = 0;
    int pool = 0;
    constexpr int bndpar = 1;
    constexpr int kpar = 1;
    Parallel_Global::init_pools(ranks, rank, bndpar, kpar, group_size, group_rank, group, pool_size, pool_rank, pool);
    GRID_WORLD = MPI_COMM_NULL;
    DIAG_WORLD = MPI_COMM_NULL;
    testing::InitGoogleTest(&argc, argv);
    const int result = RUN_ALL_TESTS();
    Parallel_Global::finalize_mpi();
    return result;
}
