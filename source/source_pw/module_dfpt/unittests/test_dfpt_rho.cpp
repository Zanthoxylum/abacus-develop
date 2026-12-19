// Serial unit tests of the DFPT_Rho response kernels (dfpt_rho.cpp):
// compute_drho against a brute-force G-space double sum and the
// real-space manifest 2 Re[e^{iqr} u* du] direct sums, the Gamma charge
// conservation (the Delta = -q harmonic drop), the q-shifted Hartree
// closed form, and the nlcc core-response localization/phase regression.

#include "gtest/gtest.h"

#include "dfpt_test_tool.h"
#include "source_base/constants.h"
#include "source_base/matrix.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"
#include "source_cell/qlist.h"
#include "source_cell/unitcell.h"
#include "source_psi/psi.h"
#include "source_pw/module_dfpt/dfpt_kq_basis.h"
#include "source_pw/module_dfpt/dfpt_pw_data.h"
#include "source_pw/module_dfpt/dfpt_rho.h"

#include <cmath>
#include <complex>
#include <vector>

namespace
{

// deterministic test RNG (file-local; the sequence is seeded once and
// stepped by every consumer in this translation unit)
unsigned g_seed = 20260815u;

double test_rand()
{
    g_seed = g_seed * 1664525u + 1013904223u;
    return ((g_seed >> 8) & 0xffffff) / 16777216.0 * 2.0 - 1.0;
}

std::complex<double> crand() { return std::complex<double>(test_rand(), test_rand()); }

} // namespace

// per-file self-contained fixture (gtest style): owns its objects and
// calls the dfpt_test free-function utilities
class DFPTRhoSerialTest : public ::testing::Test
{
  protected:
    ModuleBase::Matrix3 latvec_;
    UnitCell ucell_;
    ModulePW::PW_Basis pw_rho_;
    ModulePW::PW_Basis_K pw_wfc_;
    ModuleCell::QList qlist_;
    ModuleDFPT::DFPT_PW_Data data_;
    ModuleBase::Vector3<double> q_cart_;
    ModuleDFPT::DFPT_Rho rho_;

    static const int nbands_ = 2;

    // default (k, q) of this file: q is generic and k = -q so k+q = 0
    const ModuleBase::Vector3<double> k_d_{-0.13, 0.0, -0.07};
    const ModuleBase::Vector3<double> q_d_{0.13, 0.0, 0.07};

    void SetUp() override
    {
        dfpt_test::setup_cell(ucell_, latvec_);
        SetupRho(k_d_, q_d_);
    }

    void TearDown() override
    {
        delete[] ucell_.atoms;
        ucell_.atoms = nullptr;
    }

    // (re)initialize the bases and the plain rho mixer for a given (k, q)
    void SetupRho(const ModuleBase::Vector3<double> &k_d, const ModuleBase::Vector3<double> &q_d)
    {
        dfpt_test::setup_bases(pw_rho_, pw_wfc_, qlist_, data_, ucell_, k_d, q_d, nbands_, q_cart_);
        rho_.init({1, pw_rho_.nrxx, &pw_rho_, &pw_wfc_, ucell_.G, std::string("rho_plain"), 0.4, 0.0});
    }

    static ModuleBase::Vector3<double> MinimumImage(ModuleBase::Vector3<double> displacement)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            displacement[axis] -= std::round(displacement[axis]);
        }
        return displacement;
    }

    // Unwrap each FFT point about the core site before averaging |drhoc(r)|^2.
    void CheckCoreLocalization(
        const std::vector<std::complex<double>> &coefficients, const ModuleBase::Vector3<double> &site,
        double distance2_limit)
    {
        ASSERT_EQ(static_cast<int>(coefficients.size()), pw_rho_.npw);
        std::vector<std::complex<double>> field(pw_rho_.nrxx);
        pw_rho_.recip2real(coefficients.data(), field.data());
        ModuleBase::Vector3<double> offset;
        double total = 0.0;
        for (int ir = 0; ir < pw_rho_.nrxx; ++ir)
        {
            const int iz = ir % pw_rho_.nz;
            const int iy = (ir / pw_rho_.nz) % pw_rho_.ny;
            const int ix = ir / (pw_rho_.nz * pw_rho_.ny);
            const double fx = static_cast<double>(ix) / pw_rho_.nx;
            const double fy = static_cast<double>(iy) / pw_rho_.ny;
            const double fz = static_cast<double>(iz) / pw_rho_.nz;
            const ModuleBase::Vector3<double> delta = ModuleBase::Vector3<double>(fx, fy, fz) - site;
            const double weight = std::norm(field[ir]);
            offset += weight * MinimumImage(delta);
            total += weight;
        }
        ASSERT_GT(total, 0.0);
        const ModuleBase::Vector3<double> center = site + offset / total;
        const ModuleBase::Vector3<double> to_site = center - site;
        const ModuleBase::Vector3<double> to_mirror = center + site;
        const double site_distance2 = MinimumImage(to_site).norm2();
        const double mirror_distance2 = MinimumImage(to_mirror).norm2();
        EXPECT_LT(site_distance2, distance2_limit);
        EXPECT_GT(mirror_distance2, 25.0 * site_distance2);
    }

    void FillRandomStates(
        psi::Psi<std::complex<double>> &psi, std::vector<std::vector<std::vector<std::complex<double>>>> &dpsi)
    {
        psi::Psi<std::complex<double>> p(1, nbands_, pw_wfc_.npwk_max, pw_wfc_.npwk[0], true);
        ModuleDFPT::DFPT_KQ_Basis kq;
        kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
        dpsi.assign(1, std::vector<std::vector<std::complex<double>>>(nbands_));
        for (int ib = 0; ib < nbands_; ++ib)
        {
            for (int igl = 0; igl < pw_wfc_.npwk[0]; ++igl)
            {
                p(0, ib, igl) = crand();
            }
            dpsi[0][ib].assign(kq.get_npwk(), std::complex<double>(0.0, 0.0));
            for (int igl = 0; igl < kq.get_npwk(); ++igl)
            {
                dpsi[0][ib][igl] = crand();
            }
            data_.set_dpsi(0, 0, ib, dpsi[0][ib]);
        }
        psi = p;
    }
};

TEST_F(DFPTRhoSerialTest, EqualOccupationSubspaceRotationPreservesTheDensity)
{
    // Rotate both occupied legs by a complex unitary matrix. Independent
    // per-band phases are a weaker test: they cannot detect a loss of the
    // cross-band cancellations required in a degenerate occupied space.
    psi::Psi<std::complex<double>> states;
    std::vector<std::vector<std::vector<std::complex<double>>>> responses;
    FillRandomStates(states, responses);
    ModuleBase::matrix weights(1, nbands_);
    weights(0, 0) = 1.0;
    weights(0, 1) = 1.0;
    rho_.compute_drho(states, weights, 0, data_);
    const std::vector<std::complex<double>> reference = data_.get_drho_g(0, 0);
    const psi::Psi<std::complex<double>> original = states;
    const double inverse_root_two = 1.0 / std::sqrt(2.0);
    const std::complex<double> imaginary(0.0, 1.0);
    for (int ig = 0; ig < pw_wfc_.npwk[0]; ++ig)
    {
        states(0, 0, ig) = inverse_root_two * (original(0, 0, ig) + imaginary * original(0, 1, ig));
        states(0, 1, ig) = inverse_root_two * (imaginary * original(0, 0, ig) + original(0, 1, ig));
    }
    for (int band = 0; band < nbands_; ++band)
    {
        std::vector<std::complex<double>> rotated(responses[0][band].size());
        for (size_t ig = 0; ig < rotated.size(); ++ig)
        {
            rotated[ig] = band == 0 ? inverse_root_two * (responses[0][0][ig] + imaginary * responses[0][1][ig])
                                    : inverse_root_two * (imaginary * responses[0][0][ig] + responses[0][1][ig]);
        }
        data_.set_dpsi(0, 0, band, rotated);
    }
    rho_.compute_drho(states, weights, 0, data_);
    const std::vector<std::complex<double>> actual = data_.get_drho_g(0, 0);
    ASSERT_EQ(actual.size(), reference.size());
    double scale = 0.0;
    double error = 0.0;
    for (size_t ig = 0; ig < actual.size(); ++ig)
    {
        scale += std::norm(reference[ig]);
        const std::complex<double> difference = actual[ig] - reference[ig];
        error += std::norm(difference);
    }
    ASSERT_GT(scale, 1.0e-12);
    EXPECT_LT(error / scale, 1.0e-25);
}

TEST_F(DFPTRhoSerialTest, ComputeDrhoMatchesBruteForceGSpace)
{
    psi::Psi<std::complex<double>> psi;
    std::vector<std::vector<std::vector<std::complex<double>>>> dpsi;
    FillRandomStates(psi, dpsi);
    ModuleBase::matrix wg(1, nbands_);
    wg(0, 0) = 1.0;
    wg(0, 1) = 0.0; // unoccupied: must not contribute

    rho_.compute_drho(psi, wg, 0, data_);
    const std::vector<std::complex<double>> drho_g = data_.get_drho_g(0, 0);
    ASSERT_EQ(drho_g.size(), static_cast<size_t>(pw_rho_.npw));

    // enumerate the occupied-band coefficient list G -> c (PW_Basis_K::gcar
    // is per-k: entry igl pairs with psi(0,0,igl)) and the k+q list
    std::vector<ModuleBase::Vector3<double>> glist;
    std::vector<std::complex<double>> clist;
    for (int igl = 0; igl < pw_wfc_.npwk[0]; ++igl)
    {
        glist.push_back(pw_wfc_.gcar[igl]);
        clist.push_back(psi(0, 0, igl));
    }
    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    const std::vector<std::complex<double>> dvec = data_.get_dpsi(0, 0, 0);

    double err2 = 0.0;
    double ref2 = 0.0;
    for (int ig = 0; ig < pw_rho_.npw; ++ig)
    {
        // rho-grid ig -> cartesian Delta through the stick/cell position
        const int isz = pw_rho_.ig2isz[ig];
        const int iz = isz % pw_rho_.nz;
        const int is = isz / pw_rho_.nz;
        const int ixy = pw_rho_.is2fftixy[is];
        const int ix = ixy / pw_rho_.fftny;
        const int iy = ixy % pw_rho_.fftny;
        const int mx = (ix <= pw_rho_.nx / 2) ? ix : ix - pw_rho_.nx;
        const int my = (iy <= pw_rho_.ny / 2) ? iy : iy - pw_rho_.ny;
        const int mz = (iz <= pw_rho_.nz / 2) ? iz : iz - pw_rho_.nz;
        const ModuleBase::Vector3<double> delta = ModuleBase::Vector3<double>(mx, my, mz) * ucell_.G;
        // A_Delta = (2 w / omega) * sum_G c*_G d_{G+Delta}: the spin factor
        // 2 sits in the band weight w1 = 2 w / omega (the QE incdrhoscf
        // convention, a915352cd), brute-forced over the lists
        std::complex<double> aref(0.0, 0.0);
        for (int jgl = 0; jgl < kq.get_npwk(); ++jgl)
        {
            const ModuleBase::Vector3<double> gq = kq.get_gcar(jgl);
            for (size_t j = 0; j < glist.size(); ++j)
            {
                if (std::abs(glist[j].x - (gq.x - delta.x)) < 1.0e-6 &&
                    std::abs(glist[j].y - (gq.y - delta.y)) < 1.0e-6 &&
                    std::abs(glist[j].z - (gq.z - delta.z)) < 1.0e-6)
                {
                    aref += std::conj(clist[j]) * dvec[jgl];
                    break;
                }
            }
        }
        aref *= 2.0 * wg(0, 0) / pw_rho_.omega;
        err2 += std::norm(drho_g[ig] - aref);
        ref2 += std::norm(aref);
    }
    EXPECT_LT(std::sqrt(err2 / ref2), 1.0e-10);
}

TEST_F(DFPTRhoSerialTest, ComputeDrhoRealSpaceMatchesDirectSum)
{
    psi::Psi<std::complex<double>> psi;
    std::vector<std::vector<std::vector<std::complex<double>>>> dpsi;
    FillRandomStates(psi, dpsi);
    ModuleBase::matrix wg(1, nbands_);
    wg(0, 0) = 1.0;
    wg(0, 1) = 0.0;

    rho_.compute_drho(psi, wg, 0, data_);
    const std::vector<double> drho_r = data_.get_drho_r(0, 0);
    ASSERT_EQ(drho_r.size(), static_cast<size_t>(pw_rho_.nrxx));

    // direct real-space sums u(r) = sum c_G e^{i 2pi G.r} at sample points;
    // PW_Basis_K::gcar is a per-k array indexed by ik*npwk_max + igl, so for
    // k=0 the entry igl pairs directly with the coefficient psi(0,0,igl)
    std::vector<ModuleBase::Vector3<double>> glist;
    std::vector<std::complex<double>> clist;
    for (int igl = 0; igl < pw_wfc_.npwk[0]; ++igl)
    {
        glist.push_back(pw_wfc_.gcar[igl]);
        clist.push_back(psi(0, 0, igl));
    }
    ModuleDFPT::DFPT_KQ_Basis kq;
    kq.init(&pw_wfc_, &pw_rho_, q_cart_, 0);
    std::vector<ModuleBase::Vector3<double>> dgl;
    std::vector<std::complex<double>> dcl;
    for (int jgl = 0; jgl < kq.get_npwk(); ++jgl)
    {
        dgl.push_back(kq.get_gcar(jgl));
        dcl.push_back(data_.get_dpsi(0, 0, 0)[jgl]);
    }

    const int samples[5][3] = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}, {2, 1, 1}};
    // cartesian grid point: r = (fx,fy,fz) . latvec (row-vector convention)
    for (int s = 0; s < 5; ++s)
    {
        const int ix = samples[s][0] % pw_rho_.nx;
        const int iy = samples[s][1] % pw_rho_.ny;
        const int iz = samples[s][2] % pw_rho_.nz;
        const double fx = static_cast<double>(ix) / pw_rho_.nx;
        const double fy = static_cast<double>(iy) / pw_rho_.ny;
        const double fz = static_cast<double>(iz) / pw_rho_.nz;
        const ModuleBase::Vector3<double> r_cart = ModuleBase::Vector3<double>(fx, fy, fz) * latvec_;
        std::complex<double> u(0.0, 0.0);
        for (size_t j = 0; j < glist.size(); ++j)
        {
            const double ph = ModuleBase::TWO_PI * (glist[j] * r_cart);
            u += clist[j] * std::complex<double>(std::cos(ph), std::sin(ph));
        }
        std::complex<double> du(0.0, 0.0);
        for (size_t j = 0; j < dgl.size(); ++j)
        {
            const double ph = ModuleBase::TWO_PI * (dgl[j] * r_cart);
            du += dcl[j] * std::complex<double>(std::cos(ph), std::sin(ph));
        }
        const double phq = ModuleBase::TWO_PI * (q_d_.x * fx + q_d_.y * fy + q_d_.z * fz);
        const std::complex<double> eq(std::cos(phq), std::sin(phq));
        // manifest density 2 Re[e^{iqr} A(r)] with A carrying the band
        // weight w1 = 2 w / omega (spin factor 2, a915352cd): the outer 2
        // Re and the inner 2 w / omega combine to 4 w / omega
        const double ref = 4.0 * (wg(0, 0) / pw_rho_.omega) * (std::conj(u) * du * eq).real();
        const int ir = (ix * pw_rho_.ny + iy) * pw_rho_.nz + iz;
        EXPECT_NEAR(drho_r[ir], ref, 1.0e-9);
    }
}

TEST_F(DFPTRhoSerialTest, ChargeConservationAtGamma)
{
    const ModuleBase::Vector3<double> gamma;
    SetupRho(gamma, gamma);
    psi::Psi<std::complex<double>> psi;
    std::vector<std::vector<std::vector<std::complex<double>>>> responses;
    FillRandomStates(psi, responses);
    ModuleBase::matrix wg(1, nbands_);
    wg(0, 0) = 2.0;
    wg(0, 1) = 0.0;

    rho_.compute_drho(psi, wg, 0, data_);
    const std::vector<std::complex<double>> drho_g = data_.get_drho_g(0, 0);
    ASSERT_EQ(drho_g.size(), static_cast<size_t>(pw_rho_.npw));
    for (int ig = 0; ig < pw_rho_.npw; ++ig)
    {
        if (pw_rho_.gcar[ig].norm() < 1.0e-10)
        {
            EXPECT_EQ(drho_g[ig], std::complex<double>(0.0, 0.0));
        }
    }
    // the manifest density integrates (grid-sums) to zero
    const std::vector<double> drho_r = data_.get_drho_r(0, 0);
    double sum = 0.0;
    double absmax = 0.0;
    for (int ir = 0; ir < pw_rho_.nrxx; ++ir)
    {
        sum += drho_r[ir];
        absmax = std::max(absmax, std::abs(drho_r[ir]));
    }
    EXPECT_LT(std::abs(sum) / (absmax * pw_rho_.nrxx), 1.0e-12);
}

TEST_F(DFPTRhoSerialTest, VHartreeQClosedFormAndZeroMode)
{
    // single-G amplitude: dv_ha_g[ig] = e2 4 pi / (tpiba2 |G+q|^2) drho_g[ig]
    int ig_star = 0;
    while (ig_star < pw_rho_.npw && (pw_rho_.gcar[ig_star] + q_cart_).norm2() <= 1.0e-4)
    {
        ++ig_star;
    }
    ASSERT_LT(ig_star, pw_rho_.npw);

    std::vector<std::complex<double>> drho_g(pw_rho_.npw, std::complex<double>(0.0, 0.0));
    drho_g[ig_star] = std::complex<double>(0.3, -0.7);
    std::vector<std::complex<double>> dv;
    rho_.v_hartree_q(q_cart_, drho_g, dv);
    ASSERT_EQ(dv.size(), static_cast<size_t>(pw_rho_.npw));
    const ModuleBase::Vector3<double> w = pw_rho_.gcar[ig_star] + q_cart_;
    const std::complex<double> expect =
        ModuleBase::e2 * ModuleBase::FOUR_PI / (pw_rho_.tpiba2 * (w * w)) * drho_g[ig_star];
    for (int ig = 0; ig < pw_rho_.npw; ++ig)
    {
        if (ig == ig_star)
        {
            EXPECT_NEAR(dv[ig].real(), expect.real(), 1.0e-10);
            EXPECT_NEAR(dv[ig].imag(), expect.imag(), 1.0e-10);
        }
        else
        {
            EXPECT_EQ(dv[ig], std::complex<double>(0.0, 0.0));
        }
    }

    // |G+q| = 0 (ig = -q) is skipped like v_hartree skips ig_gge0
    const ModuleBase::Vector3<double> q_minus = pw_rho_.gcar[ig_star] * (-1.0);
    std::vector<std::complex<double>> dv0;
    rho_.v_hartree_q(q_minus, drho_g, dv0);
    EXPECT_EQ(dv0[ig_star], std::complex<double>(0.0, 0.0));

    // a wrong-size drho clears the output instead of aliasing it
    std::vector<std::complex<double>> short_input(3, std::complex<double>(1.0, 1.0));
    rho_.v_hartree_q(q_cart_, short_input, dv0);
    EXPECT_TRUE(dv0.empty());
}

TEST_F(DFPTRhoSerialTest, DrhocLocalizesAtTheAtomNotItsMirror)
{
    dfpt_test::make_nlcc_two_atom_cell(ucell_);
    SetupRho(k_d_, q_d_);
    const int iat = 1;
    const Atom &atom = ucell_.atoms[ucell_.iat2it[iat]];
    ASSERT_TRUE(atom.ncpp.nlcc);
    const ModuleBase::Vector3<double> tau = atom.tau[ucell_.iat2ia[iat]];
    const ModuleBase::Vector3<double> site = tau / dfpt_test::cubic_edge;
    const ModuleBase::Vector3<double> gamma;
    std::vector<std::complex<double>> gamma_fields[3];
    for (int dir = 0; dir < 3; ++dir)
    {
        SCOPED_TRACE(dir);
        rho_.compute_drhoc_g(ucell_, iat, dir, gamma, gamma_fields[dir]);
        CheckCoreLocalization(gamma_fields[dir], site, 0.01);
    }

    // A uniform phase leaves the centroid unchanged. Compare the dominant
    // y-derivative coefficient, where the shifted radial ratio stays positive.
    const std::vector<std::complex<double>> &gamma_field = gamma_fields[1];
    ASSERT_FALSE(gamma_field.empty());
    size_t peak = 0;
    for (size_t ig = 1; ig < gamma_field.size(); ++ig)
    {
        if (std::norm(gamma_field[ig]) > std::norm(gamma_field[peak]))
        {
            peak = ig;
        }
    }
    ASSERT_GT(std::norm(gamma_field[peak]), 0.0);
    const ModuleBase::Vector3<double> generic = q_d_ * 0.7 + ModuleBase::Vector3<double>(0.11, -0.07, 0.05);
    // The second shift gives a phase larger than the angular tolerance.
    const ModuleBase::Vector3<double> larger_shift(0.3, 0.3, 0.3);
    for (const ModuleBase::Vector3<double> &q : {generic, larger_shift})
    {
        const ModuleBase::Vector3<double> q_cart = q * ucell_.G;
        std::vector<std::complex<double>> coefficients;
        rho_.compute_drhoc_g(ucell_, iat, 1, q_cart, coefficients);
        ASSERT_EQ(coefficients.size(), gamma_field.size());
        CheckCoreLocalization(coefficients, site, 0.02);
        // q_cart and tau are in reciprocal lat0 and lat0 units, respectively.
        const double phase = -ModuleBase::TWO_PI * (q_cart * tau);
        const std::complex<double> expected = std::polar(1.0, phase);
        const std::complex<double> ratio = coefficients[peak] / gamma_field[peak];
        const std::complex<double> residual = ratio / expected;
        EXPECT_NEAR(std::arg(residual), 0.0, 0.05) << "expected phase " << phase;
    }
}

TEST_F(DFPTRhoSerialTest, NlccCutoffFollowsShiftedWavevector)
{
    dfpt_test::make_nlcc_two_atom_cell(ucell_);
    SetupRho(k_d_, q_d_);
    std::vector<std::complex<double>> reference;
    rho_.compute_drhoc_g(ucell_, 1, 0, q_cart_, reference);
    ASSERT_EQ(reference.size(), static_cast<size_t>(pw_rho_.npw));

    // Choose a shell moved inside the sphere by q and keep the boundary itself.
    const ModuleBase::Vector3<double> miller(-1.0, 0.0, 0.0);
    const ModuleBase::Vector3<double> boundary = miller * ucell_.G + q_cart_;
    const double cutoff = boundary.norm2();
    const ModuleDFPT::DFPT_Rho::Config config = {
        1, pw_rho_.nrxx, &pw_rho_, &pw_wfc_, ucell_.G, "rho_plain", 0.4, 0.0, 0};
    rho_.init(config, cutoff);
    std::vector<std::complex<double>> filtered;
    rho_.compute_drhoc_g(ucell_, 1, 0, q_cart_, filtered);
    ASSERT_EQ(filtered.size(), reference.size());
    bool moved_boundary = false;
    bool removed = false;
    for (int ig = 0; ig < pw_rho_.npw; ++ig)
    {
        const ModuleBase::Vector3<double> shifted = pw_rho_.gcar[ig] + q_cart_;
        const double gq2 = shifted.norm2();
        const std::complex<double> expected = gq2 <= cutoff ? reference[ig] : std::complex<double>();
        EXPECT_EQ(filtered[ig], expected);
        if (std::abs(reference[ig]) > 1.0e-7)
        {
            moved_boundary |= gq2 == cutoff && pw_rho_.gcar[ig].norm2() > cutoff;
            removed |= gq2 > cutoff;
        }
    }
    EXPECT_TRUE(moved_boundary);
    EXPECT_TRUE(removed);

    rho_.init(config);
    rho_.compute_drhoc_g(ucell_, 1, 0, q_cart_, filtered);
    EXPECT_EQ(filtered, reference);
}
