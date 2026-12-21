// Electronic force constants for prescribed displacement responses.

#include "dfpt_test_tool.h"
#include "source_base/complexmatrix.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"
#include "source_cell/qlist.h"
#include "source_cell/stru_fac.h"
#include "source_cell/unitcell.h"
#include "source_psi/psi.h"
#include "source_pw/module_dfpt/dfpt_kq_basis.h"
#include "source_pw/module_dfpt/dfpt_pert.h"
#include "source_pw/module_dfpt/dfpt_phon.h"
#include "source_pw/module_dfpt/dfpt_pw_data.h"
#include "source_pw/module_dfpt/dfpt_rho.h"

#include "gmock/gmock.h"
#include "gtest/gtest.h"

#include <cmath>
#include <complex>
#include <string>
#include <vector>

class DFPTPhonElecTest : public ::testing::Test
{
  protected:
    ModuleBase::Matrix3 latvec_;
    UnitCell ucell_;
    ModulePW::PW_Basis pw_rho_;
    ModulePW::PW_Basis_K pw_wfc_;
    ModuleCell::QList qlist_;
    ModuleDFPT::DFPT_PW_Data data_;
    ModuleBase::Vector3<double> q_cart_;
    Structure_Factor sf_;
    ModuleDFPT::DFPT_Pert pert_;
    ModuleDFPT::DFPT_Phon phon_;
    std::string row_error_;
    const std::vector<std::complex<double>> no_core_;
    static constexpr int first_q = 0;
    static constexpr int first_k = 0;
    static constexpr int first_atom = 0;
    static constexpr int x_dir = 0;
    static constexpr int y_dir = 1;

    // default (k, q) of this file: q is generic and k = -q so k+q = 0
    const ModuleBase::Vector3<double> k_d_{-0.13, 0.0, -0.07};
    const ModuleBase::Vector3<double> q_d_{0.13, 0.0, 0.07};

    void SetUp() override
    {
        dfpt_test::setup_cell(ucell_, latvec_);
        SetupPhon(k_d_, q_d_);
    }

    void TearDown() override
    {
        delete[] ucell_.atoms;
        ucell_.atoms = nullptr;
    }

    void SetupPhon(const ModuleBase::Vector3<double> &k_d, const ModuleBase::Vector3<double> &q_d)
    {
        dfpt_test::setup_bases(pw_rho_, pw_wfc_, qlist_, data_, ucell_, k_d, q_d, 2, q_cart_);
        pert_.init(ucell_, &pw_rho_, &pw_wfc_, sf_);
        phon_.init(ucell_, &pw_rho_, &pert_);
    }

    // band 0 occupied with wg = 2, band 1 unoccupied
    static ModuleBase::matrix MakeOccWeights()
    {
        ModuleBase::matrix wg(1, 2, true);
        wg(0, 0) = 2.0;
        wg(0, 1) = 0.0;
        return wg;
    }

    // Occupied band at G = 0, all other coefficients zero.
    psi::Psi<std::complex<double>> MakeSinglePlaneWavePsi(const ModuleBase::Vector3<double> &k_d)
    {
        const int npwk = pw_wfc_.npwk[0];
        psi::Psi<std::complex<double>> psi(1, 2, npwk, npwk, true);
        psi.zero_out();
        const ModuleBase::Vector3<double> k_cart = k_d * ucell_.G;
        for (int ig = 0; ig < npwk; ++ig)
        {
            const ModuleBase::Vector3<double> gk = pw_wfc_.getgpluskcar(0, ig);
            if (std::abs(gk.x - k_cart.x) < 1e-10 && std::abs(gk.y - k_cart.y) < 1e-10 &&
                std::abs(gk.z - k_cart.z) < 1e-10)
            {
                psi(0, 0, ig) = std::complex<double>(1.0, 0.0);
                break;
            }
        }
        return psi;
    }

    // Coulomb matrix element at G_out - G_in + q.
    std::complex<double> analytic_cross(
        const ModuleDFPT::DFPT_KQ_Basis &kq,
        const std::vector<std::complex<double>> &psi_coef,
        const std::vector<ModuleBase::Vector3<double>> &psi_gcart,
        const std::vector<std::complex<double>> &dpsi_inj,
        int adir) const
    {
        // tau of the fixture cell's atom 0 (lat0-cartesian units)
        const ModuleBase::Vector3<double> tau(1.1, 2.3, 0.7);
        std::complex<double> cross(0.0, 0.0);
        for (int igl = 0; igl < kq.get_npwk(); ++igl)
        {
            const ModuleBase::Vector3<double> gpp = kq.get_gpluskq(igl);
            for (size_t ic = 0; ic < psi_coef.size(); ++ic)
            {
                // dfpt_test::analytic_dvloc returns 0 at w = 0 (dVloc drop)
                cross += psi_coef[ic] * std::conj(dpsi_inj[igl]) *
                         dfpt_test::analytic_dvloc(ucell_, tau, adir, gpp - psi_gcart[ic] + q_cart_);
            }
        }
        return cross;
    }

    // The diagonal gets twice the real part. A single plane wave probes
    // only the vanishing G = 0 component of the local second derivative.
    void check_pw_row(
        int dir,
        const ModuleDFPT::DFPT_KQ_Basis &kq,
        const ModuleBase::matrix &wg,
        const std::vector<std::complex<double>> &dpsi_g) const
    {
        const std::vector<ModuleBase::Vector3<double>> g_zero{ModuleBase::Vector3<double>()};
        const std::vector<std::complex<double>> psi_g{1.0};
        const ModuleBase::ComplexMatrix &dyn = phon_.dynmat_accum();
        for (int col = 0; col < 3; ++col)
        {
            std::complex<double> expected = wg(0, 0) * analytic_cross(kq, psi_g, g_zero, dpsi_g, col);
            if (col == dir)
            {
                expected = 2.0 * expected.real();
            }
            expected /= ucell_.atoms[first_atom].mass;
            const double tolerance = 1.0e-7 * (1.0 + std::abs(expected));
            const double abs_error = std::abs(dyn(dir, col) - expected);
            EXPECT_NEAR(abs_error, 0.0, tolerance)
                << "column " << col << " got " << dyn(dir, col) << " expected " << expected;
        }
    }
};

TEST_F(DFPTPhonElecTest, EqualOccupationSubspaceRotationPreservesTheBilinear)
{
    const int npwk = pw_wfc_.npwk[0];
    psi::Psi<std::complex<double>> states(1, 2, npwk, npwk, true);
    ModuleBase::matrix weights(1, 2);
    weights(0, 0) = 1.0;
    weights(0, 1) = 1.0;
    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    std::vector<std::vector<std::complex<double>>> responses(2);
    for (int band = 0; band < 2; ++band)
    {
        for (int ig = 0; ig < npwk; ++ig)
        {
            const double real_argument = 0.31 * ig + band;
            const double imaginary_argument = 0.17 * ig - band;
            const double real_part = std::sin(real_argument);
            const double imaginary_part = std::cos(imaginary_argument);
            states(0, band, ig) = std::complex<double>(real_part, imaginary_part);
        }
        responses[band].resize(kq.get_npwk());
        for (int ig = 0; ig < kq.get_npwk(); ++ig)
        {
            const double real_argument = 0.13 * ig + band;
            const double imaginary_argument = 0.37 * ig - band;
            const double real_part = std::cos(real_argument);
            const double imaginary_part = std::sin(imaginary_argument);
            responses[band][ig] = std::complex<double>(real_part, imaginary_part);
        }
    }
    data_.set_dpsi_disp(first_atom, y_dir, {responses});
    phon_.accumulate_electron(first_q, first_atom, y_dir, states, weights, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;
    const ModuleBase::ComplexMatrix reference = phon_.dynmat_accum();
    const psi::Psi<std::complex<double>> original = states;
    const double inverse_root_two = 1.0 / std::sqrt(2.0);
    const std::complex<double> imaginary(0.0, 1.0);
    for (int ig = 0; ig < npwk; ++ig)
    {
        states(0, 0, ig) = inverse_root_two * (original(0, 0, ig) + imaginary * original(0, 1, ig));
        states(0, 1, ig) = inverse_root_two * (imaginary * original(0, 0, ig) + original(0, 1, ig));
    }
    std::vector<std::vector<std::complex<double>>> rotated_dpsi = responses;
    for (int band = 0; band < 2; ++band)
    {
        std::vector<std::complex<double>> &rotated = rotated_dpsi[band];
        for (size_t ig = 0; ig < rotated.size(); ++ig)
        {
            rotated[ig] = band == 0 ? inverse_root_two * (responses[0][ig] + imaginary * responses[1][ig])
                                    : inverse_root_two * (imaginary * responses[0][ig] + responses[1][ig]);
        }
    }
    data_.set_dpsi_disp(first_atom, y_dir, {rotated_dpsi});
    ModuleDFPT::DFPT_Phon rotated_phon;
    rotated_phon.init(ucell_, &pw_rho_, &pert_);
    rotated_phon.accumulate_electron(first_q, first_atom, y_dir, states, weights, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;
    double scale = 0.0;
    double error = 0.0;
    for (int row = 0; row < 3; ++row)
    {
        for (int column = 0; column < 3; ++column)
        {
            scale += std::norm(reference(row, column));
            const std::complex<double> difference = rotated_phon.dynmat_accum()(row, column) - reference(row, column);
            error += std::norm(difference);
        }
    }
    ASSERT_GT(scale, 1.0e-12);
    EXPECT_LT(error / scale, 1.0e-24);
}

TEST_F(DFPTPhonElecTest, AccumulateElectronAnalyticContraction)
{
    // psi: band 0 = single plane wave at G'=0 (c=1, occupied, wg=2),
    // band 1 unoccupied. k = -q so the k+q basis vectors are plain G''.
    psi::Psi<std::complex<double>> psi = MakeSinglePlaneWavePsi(k_d_);
    ModuleBase::matrix wg = MakeOccWeights();

    // inject a known dpsi for displacement (atom 0, dir=1) on the k+q basis
    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    std::vector<std::complex<double>> dpsi_inj(kq.get_npwk(), std::complex<double>(0.0, 0.0));
    dpsi_inj[0] = std::complex<double>(0.3, 0.1);
    if (kq.get_npwk() > 1)
    {
        dpsi_inj[1] = std::complex<double>(-0.2, 0.05);
    }
    constexpr int occupied = 0;
    constexpr int unoccupied = 1;
    const int npw_kq = kq.get_npwk();
    const std::vector<std::complex<double>> prev_dpsi(npw_kq, {-0.4, 0.2});
    data_.set_dpsi(first_q, first_k, occupied, prev_dpsi);
    const std::vector<std::vector<std::vector<std::complex<double>>>> saved_dpsi{{dpsi_inj}};
    data_.set_dpsi_disp(first_atom, y_dir, saved_dpsi);
    phon_.accumulate_electron(first_q, first_atom, y_dir, psi, wg, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;

    check_pw_row(y_dir, kq, wg, dpsi_inj);

    EXPECT_EQ(data_.get_dpsi(first_q, first_k, occupied), prev_dpsi);
    EXPECT_TRUE(data_.get_dpsi(first_q, first_k, unoccupied).empty());
    EXPECT_EQ(data_.get_dpsi_disp(first_atom, y_dir), saved_dpsi);
}

TEST_F(DFPTPhonElecTest, AccumulateElectronGenericQ)
{
    // Probe the x row at generic q with a different complex response.
    psi::Psi<std::complex<double>> psi = MakeSinglePlaneWavePsi(k_d_);
    ModuleBase::matrix wg = MakeOccWeights();

    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    std::vector<std::complex<double>> dpsi_inj(kq.get_npwk(), std::complex<double>(0.0, 0.0));
    dpsi_inj[0] = std::complex<double>(0.25, -0.15);
    if (kq.get_npwk() > 2)
    {
        dpsi_inj[2] = std::complex<double>(0.4, 0.2);
    }
    data_.set_dpsi_disp(first_atom, x_dir, {{dpsi_inj}});
    phon_.accumulate_electron(first_q, first_atom, x_dir, psi, wg, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;

    check_pw_row(x_dir, kq, wg, dpsi_inj);
}

TEST_F(DFPTPhonElecTest, AccumulateElectronD2CommensurateQ)
{
    // The mixed (+q,-q) derivative uses the integer-G kernel at every q.
    const ModuleBase::Vector3<double> k_d(-0.5, 0.0, 0.0);
    const ModuleBase::Vector3<double> q_d(0.5, 0.0, 0.0);
    SetupPhon(k_d, q_d);

    const int npwk = pw_wfc_.npwk[0];
    psi::Psi<std::complex<double>> psi(1, 2, npwk, npwk, true);
    psi.zero_out();
    const ModuleBase::Vector3<double> k_cart = k_d * ucell_.G;
    // three plane-wave components of psi at G' = 0, (0,1,0), (0,0,1) (all
    // inside the ecutwfc ball at this k): the d2 expectation lives on the
    // pairwise differences of |psi|^2 (the G=0 diagonal difference hits the
    // w=0 skip of the kernel); the (0,-1,1) difference makes the mixed
    // component K_{2,1} nonzero as well
    const std::vector<ModuleBase::Vector3<double>> gfrac = {ModuleBase::Vector3<double>(0.0, 0.0, 0.0),
        ModuleBase::Vector3<double>(0.0, 1.0, 0.0), ModuleBase::Vector3<double>(0.0, 0.0, 1.0)};
    const std::vector<std::complex<double>> ccoef = {
        std::complex<double>(1.0, 0.0), std::complex<double>(0.6, -0.3), std::complex<double>(-0.4, 0.25)};
    const size_t ncomp = gfrac.size();
    std::vector<ModuleBase::Vector3<double>> gcart(ncomp);
    std::vector<int> ig_of(ncomp, -1);
    for (size_t ic = 0; ic < ncomp; ++ic)
    {
        gcart[ic] = gfrac[ic] * ucell_.G;
    }
    for (int ig = 0; ig < npwk; ++ig)
    {
        const ModuleBase::Vector3<double> gprim = pw_wfc_.getgpluskcar(0, ig) - k_cart;
        for (size_t ic = 0; ic < ncomp; ++ic)
        {
            if (std::abs(gprim.x - gcart[ic].x) < 1e-10 && std::abs(gprim.y - gcart[ic].y) < 1e-10 &&
                std::abs(gprim.z - gcart[ic].z) < 1e-10)
            {
                ig_of[ic] = ig;
            }
        }
    }
    for (size_t ic = 0; ic < ncomp; ++ic)
    {
        ASSERT_GE(ig_of[ic], 0);
        psi(0, 0, ig_of[ic]) = ccoef[ic];
    }
    const ModuleBase::matrix wg = MakeOccWeights();

    // injected dpsi on the k+q = 0 ball (arbitrary coefficients)
    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    std::vector<std::complex<double>> dpsi_inj(kq.get_npwk(), std::complex<double>(0.0, 0.0));
    dpsi_inj[0] = std::complex<double>(0.3, 0.1);
    if (kq.get_npwk() > 1)
    {
        dpsi_inj[1] = std::complex<double>(-0.2, 0.05);
    }
    data_.set_dpsi_disp(first_atom, y_dir, {{dpsi_inj}});
    phon_.accumulate_electron(first_q, first_atom, y_dir, psi, wg, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;

    for (int adir = 0; adir < 3; ++adir)
    {
        std::complex<double> expect = wg(0, 0) * analytic_cross(kq, ccoef, gcart, dpsi_inj, adir);
        if (adir == 1)
        {
            expect = 2.0 * expect.real();
        }
        // Upper-triangle columns (adir 1 and 2) receive wg * <psi|K_{adir,1}|psi>. The |u|^2
        // harmonic at G'_j - G'_i probes the kernel at the NEGATIVE
        // harmonic, so the closed form runs over K(G'_i - G'_j) with
        // coefficient c_i* c_j (K(-g) = conj K(g), K(0) = 0); the diagonal
        // column adds it once (real), the off-diagonal once
        if (adir >= 1)
        {
            std::complex<double> d2elem(0.0, 0.0);
            for (size_t i = 0; i < ncomp; ++i)
            {
                for (size_t j = 0; j < ncomp; ++j)
                {
                    const ModuleBase::Vector3<double> g = gcart[i] - gcart[j];
                    const double g2 = g * g;
                    if (g2 < 1.0e-12)
                    {
                        continue;
                    }
                    const ModuleBase::Vector3<double> tau(1.1, 2.3, 0.7);
                    const double arg = -ModuleBase::TWO_PI * (g * tau);
                    const std::complex<double> kterm =
                        -(ucell_.tpiba * g[adir]) * (ucell_.tpiba * g[1]) *
                        dfpt_test::vloc_coulomb(ucell_.atoms[0].ncpp.zv, ucell_.omega, g2 * ucell_.tpiba2) *
                        std::complex<double>(std::cos(arg), std::sin(arg));
                    d2elem += std::conj(ccoef[i]) * ccoef[j] * kterm;
                }
            }
            expect += wg(0, 0) * d2elem;
        }
        expect /= ucell_.atoms[0].mass;
        EXPECT_NEAR(std::abs(phon_.dynmat_accum()(1, adir) - expect), 0.0, 1.0e-7 * (1.0 + std::abs(expect)))
            << "adir " << adir << " got " << phon_.dynmat_accum()(1, adir) << " expect " << expect;
    }
}

// One-sided core terms require the conjugate partner and a factor of 1/2.
TEST_F(DFPTPhonElecTest, NlccDirectTermsFillSemantics)
{
    dfpt_test::make_nlcc_two_atom_cell(ucell_);
    SetupPhon(k_d_, q_d_);

    ModuleDFPT::DFPT_Rho rho;
    rho.init({1, pw_rho_.nrxx, &pw_rho_, &pw_wfc_, ucell_.G, std::string("rho_plain"), 0.4, 1.0, 8});
    phon_.set_rho(&rho);

    const int nrxx = pw_rho_.nrxx;
    // Distinct complex XC fields for each displacement.
    std::vector<std::vector<std::complex<double>>> table(6);
    for (int slot = 0; slot < 6; ++slot)
    {
        const double re = 0.1 + 0.05 * slot;
        const double im = 0.02 * slot - 0.05;
        table[slot].assign(nrxx, std::complex<double>(re, im));
    }
    phon_.set_dvxc_core_table(&table);

    // Zero the diagonal term to isolate the kernel.
    const std::vector<double> vxc_zero(nrxx, 0.0);
    phon_.set_vxc_r(&vxc_zero);

    psi::Psi<std::complex<double>> psi = MakeSinglePlaneWavePsi(k_d_);
    ModuleBase::matrix wg = MakeOccWeights();
    // A full zero solution isolates the core term without dropping an occupied band.
    constexpr int core_atom = 1;
    ModuleDFPT::DFPT_KQ_Basis response_basis;
    response_basis.init(&pw_wfc_, &pw_rho_, q_cart_, first_k);
    const int npw_kq = response_basis.get_npwk();
    const std::vector<std::complex<double>> zero_dpsi(npw_kq);
    data_.set_dpsi_disp(core_atom, x_dir, {{zero_dpsi}});
    data_.set_dpsi_disp(core_atom, y_dir, {{zero_dpsi}});
    phon_.accumulate_electron(first_q, core_atom, x_dir, psi, wg, data_, table[3], row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;

    const ModuleBase::ComplexMatrix &m = phon_.dynmat_accum();
    // The coreless column contributes only through the adjoint term.
    const double fac = ucell_.omega / nrxx;
    std::vector<std::complex<double>> drhoc_g;
    rho.compute_drhoc_g(ucell_, 1, 0, q_cart_, drhoc_g);
    ASSERT_EQ(static_cast<int>(drhoc_g.size()), pw_rho_.npw);
    std::vector<std::complex<double>> drhoc_r(nrxx);
    pw_rho_.recip2real(drhoc_g.data(), drhoc_r.data());
    const double m0 = std::sqrt(ucell_.atoms[0].mass);
    const double m1 = std::sqrt(ucell_.atoms[1].mass);
    for (int j = 0; j < 3; ++j)
    {
        std::complex<double> x_ba(0.0, 0.0);
        for (int ir = 0; ir < nrxx; ++ir)
        {
            x_ba += std::conj(table[j][ir]) * drhoc_r[ir];
        }
        x_ba *= fac;
        const std::complex<double> expect = 0.5 * std::conj(x_ba) / (m0 * m1);
        EXPECT_NEAR(std::abs(m(3, j) - expect), 0.0, 1.0e-10 * (1.0 + std::abs(expect)))
            << "j=" << j << " got " << m(3, j) << " expect " << expect;
    }

    phon_.accumulate_electron(first_q, core_atom, y_dir, psi, wg, data_, table[4], row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;
    const std::complex<double> e34 = m(3, 4);
    const std::complex<double> e43 = m(4, 3);
    EXPECT_NEAR(e43.real(), e34.real(), 1.0e-12);
    EXPECT_NEAR(e43.imag(), -e34.imag(), 1.0e-12);
}

TEST_F(DFPTPhonElecTest, RequiresOnlyOccupiedResponsesAtEveryK)
{
    constexpr int nk = 2;
    constexpr int nbands = 2;
    constexpr int occupied = 0;
    constexpr int first_g = 0;
    constexpr int second_k = 1;
    constexpr bool gamma_only = false;
    constexpr int fft_mode = 0;
    const ModuleBase::Vector3<double> k_points[nk] = {k_d_, {}};
    ModulePW::PW_Basis_K wfc_basis;
    wfc_basis.initgrids(ucell_.lat0, latvec_, pw_rho_.nx, pw_rho_.ny, pw_rho_.nz);
    wfc_basis.initparameters(gamma_only, dfpt_test::ecutwfc, nk, k_points);
    wfc_basis.fft_bundle.initfftmode(fft_mode);
    wfc_basis.setuptransform();
    wfc_basis.collect_local_pw();
    pert_.init(ucell_, &pw_rho_, &wfc_basis, sf_);
    constexpr int nspin = 1;
    data_.init(&qlist_, nk, nbands, wfc_basis.npwk_max, pw_rho_.nrxx, nspin, ucell_.nat, nullptr);
    psi::Psi<std::complex<double>> psi_g;
    psi_g.resize(nk, nbands, wfc_basis.npwk_max);
    psi_g.zero_out();
    ModuleBase::matrix wg(nk, nbands);
    wg.zero_out();
    std::vector<std::vector<std::vector<std::complex<double>>>> dpsi_disp(nk);
    for (int ik = 0; ik < nk; ++ik)
    {
        wg(ik, occupied) = 1.0;
        psi_g(ik, occupied, first_g) = 1.0;
        ModuleDFPT::DFPT_KQ_Basis response_basis;
        response_basis.init(&wfc_basis, &pw_rho_, q_cart_, ik);
        const int npw_kq = response_basis.get_npwk();
        ASSERT_GT(npw_kq, 1);
        dpsi_disp[ik].emplace_back(npw_kq);
        data_.set_dpsi(first_q, ik, occupied, dpsi_disp[ik][occupied]);
    }
    // Working slots from another column cannot replace a missing displacement.
    phon_.accumulate_electron(first_q, first_atom, x_dir, psi_g, wg, data_, no_core_, row_error_);
    EXPECT_THAT(row_error_, testing::HasSubstr("k list"));
    data_.set_dpsi_disp(first_atom, x_dir, dpsi_disp);
    phon_.accumulate_electron(first_q, first_atom, x_dir, psi_g, wg, data_, no_core_, row_error_);
    ASSERT_TRUE(row_error_.empty()) << row_error_;
    const std::vector<std::complex<double>> prev_dpsi = dpsi_disp[second_k][occupied];
    dpsi_disp[second_k][occupied].pop_back();
    data_.set_dpsi_disp(first_atom, x_dir, dpsi_disp);
    phon_.accumulate_electron(first_q, first_atom, x_dir, psi_g, wg, data_, no_core_, row_error_);
    EXPECT_THAT(row_error_, testing::HasSubstr("k_index=1 band_index=0"));
    EXPECT_EQ(data_.get_dpsi(first_q, second_k, occupied), prev_dpsi);
    dpsi_disp[second_k].clear();
    data_.set_dpsi_disp(first_atom, x_dir, dpsi_disp);
    phon_.accumulate_electron(first_q, first_atom, x_dir, psi_g, wg, data_, no_core_, row_error_);
    EXPECT_THAT(row_error_, testing::HasSubstr("k_index=1 band_index=0"));
    EXPECT_EQ(data_.get_dpsi(first_q, second_k, occupied), prev_dpsi);
}
