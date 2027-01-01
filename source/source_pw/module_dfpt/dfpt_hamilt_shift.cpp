#include "dfpt_hamilt_shift.h"

#include "dfpt_pert.h"
#include "dfpt_pool.h"
#include "source_base/constants.h"
#include "source_base/global_function.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"
#include "source_cell/unitcell.h"

#include <cmath>
#include <complex>
#include <vector>

namespace ModuleDFPT
{
namespace
{
// Both loop bounds must be identical before the per-atom overlap reductions.
void check_counts(const DFPT_Pool &pool, int nl_count, int atoms)
{
    const int pool_count = pool.max(nl_count);
    const int pool_atoms = pool.max(atoms);
    const bool nonnegative = nl_count >= 0 && atoms >= 0;
    const bool same_counts = nl_count == pool_count && atoms == pool_atoms;
    const bool mismatch = !nonnegative || !same_counts;
    if (pool.any(mismatch))
    {
        ModuleBase::WARNING_QUIT("DFPT_HamiltShift", "Inconsistent nonlocal projector dimensions within a PW pool.");
    }
}
} // namespace

DFPT_HamiltShift::DFPT_HamiltShift(
    const UnitCell &ucell,
    ModulePW::PW_Basis *pw_rho,
    ModulePW::PW_Basis_K *pw_wfc,
    const std::vector<double> &veff_r,
    const DFPT_Pert *pert)
    : ucell_(&ucell), pw_rho_(pw_rho), pw_wfc_(pw_wfc), pert_(pert), veff_r_(veff_r), tpiba2_(ucell.tpiba2)
{
    if (!pw_wfc_)
    {
        ModuleBase::WARNING_QUIT("DFPT_HamiltShift", "Missing wavefunction basis.");
    }
    nrxx_ = pw_rho_ ? pw_rho_->nrxx : 0;
    const DFPT_Pool pool(*pw_wfc_);
    check_counts(pool, ucell_->ntype, ucell_->nat);
    for (int it = 0; it < ucell_->ntype; ++it)
    {
        const pseudo &ncpp = ucell_->atoms[it].ncpp;
        check_counts(pool, ncpp.nh, ucell_->atoms[it].na);
        const bool unsupported = ncpp.tvanp || ncpp.has_so;
        if (pool.any(unsupported))
        {
            ModuleBase::WARNING_QUIT(
                "DFPT_HamiltShift", "the shifted Sternheimer operator is implemented for "
                                    "normal-conserving separable pseudopotentials only.");
        }
        // projector -> (radial beta index, m channel) tables, matching
        // build_vkb / dVnl_dtau
        std::vector<int> ib;
        std::vector<int> m;
        int mu = 0;
        for (int ibeta = 0; ibeta < ncpp.nbeta; ++ibeta)
        {
            const int l = ncpp.lll[ibeta];
            for (int im = 0; im < 2 * l + 1; ++im)
            {
                if (mu < ncpp.nh)
                {
                    ib.push_back(ibeta);
                    m.push_back(im);
                }
                ++mu;
            }
        }
        mu_ib_.push_back(ib);
        mu_m_.push_back(m);
    }
}

DFPT_HamiltShift::~DFPT_HamiltShift() {}

void DFPT_HamiltShift::set_context(const ModuleBase::Vector3<double> &q_cart, int k_idx)
{
    ModuleBase::TITLE("DFPT_HamiltShift", "set_context");
    ModuleBase::timer::start("DFPT_HamiltShift", "set_context");
    if (!pw_wfc_ && !pw_rho_)
    {
        ModuleBase::WARNING_QUIT("DFPT_HamiltShift", "Missing both FFT bases.");
    }
    kq_.init(pw_wfc_, pw_rho_, q_cart, k_idx);
    const int npw = kq_.get_npwk();

    const bool slab_ok = nrxx_ >= 0 && nrxx_ == pw_rho_->nrxx;
    const bool veff_ok = slab_ok && veff_r_.size() == static_cast<size_t>(nrxx_);
    check_fft(*pw_wfc_, veff_ok, "Local effective potential does not match the FFT slab.");

    // cache the beta projectors of every atom on the k+q list
    std::vector<ModuleBase::Vector3<double>> gk(npw);
    for (int igl = 0; igl < npw; ++igl)
    {
        gk[igl] = kq_.get_gpluskq(igl);
    }
    vkb_cache_.assign(ucell_->nat, std::vector<std::vector<std::complex<double>>>());
    for (int iat = 0; iat < ucell_->nat; ++iat)
    {
        const int it = ucell_->iat2it[iat];
        const int ia = ucell_->iat2ia[iat];
        if (ucell_->atoms[it].ncpp.nh == 0)
        {
            continue;
        }
        pert_->build_vkb(it, ia, gk, vkb_cache_[iat]);
    }

    psi_work_r_.resize(nrxx_);
    ModuleBase::timer::end("DFPT_HamiltShift", "set_context");
}

DFPT_Pool DFPT_HamiltShift::pw_pool() const { return DFPT_Pool(*pw_wfc_); }

int DFPT_HamiltShift::try_context(const ModuleBase::Vector3<double> &q_cart, int k_idx)
{
    ModuleBase::TITLE("DFPT_HamiltShift", "try_context");
    ModuleBase::timer::Scope timer("DFPT_HamiltShift", "try_context");
    const DFPT_Pool pool = pw_pool();
    // The incident FFT needs waves on every rank. A shifted shard may be empty.
    const bool valid_k = k_idx >= 0 && k_idx < pw_wfc_->nks;
    const bool has_count = valid_k && pw_wfc_->npwk;
    const int npw_k = has_count ? pw_wfc_->npwk[k_idx] : 0;
    const bool valid_width = npw_k > 0 && npw_k <= pw_wfc_->npwk_max;
    const bool missing = !pw_rho_ || !valid_width;
    if (!pool.any(missing))
    {
        set_context(q_cart, k_idx);
        const int local_npw = kq_.get_npwk();
        const int pool_npw = pool.pw_count(local_npw);
        if (pool_npw > 0)
        {
            return pool_npw;
        }
    }
    kq_.clear();
    vkb_cache_.clear();
    return 0;
}

void DFPT_HamiltShift::set_shift(double shift)
{
    ModuleBase::TITLE("DFPT_HamiltShift", "set_shift");
    ModuleBase::timer::start("DFPT_HamiltShift", "set_shift");
    shift_ = shift;
    ModuleBase::timer::end("DFPT_HamiltShift", "set_shift");
}

int DFPT_HamiltShift::dimension() const
{
    ModuleBase::TITLE("DFPT_HamiltShift", "dimension");
    ModuleBase::timer::start("DFPT_HamiltShift", "dimension");
    ModuleBase::timer::end("DFPT_HamiltShift", "dimension");
    return kq_.get_npwk();
}

void DFPT_HamiltShift::add_local_v(const std::complex<double> *psi_g, std::complex<double> *hpsi_g) const
{
    // The k+q Bloch phases cancel in the local potential product.
    std::complex<double> *psi_r = psi_work_r_.data();
    kq_.recip2real(psi_g, psi_r);
    for (int ir = 0; ir < nrxx_; ++ir)
    {
        psi_r[ir] *= veff_r_[ir];
    }
    const bool accumulate = true;
    kq_.real2recip(psi_r, hpsi_g, accumulate);
}

void DFPT_HamiltShift::apply(const std::complex<double> *psi_g, std::complex<double> *hpsi_g) const
{
    ModuleBase::TITLE("DFPT_HamiltShift", "apply");
    ModuleBase::timer::start("DFPT_HamiltShift", "apply");
    const int npw = kq_.get_npwk();
    const DFPT_Pool pool(*pw_wfc_);
    const bool missing_vec = !psi_g || !hpsi_g;
    const bool invalid = !kq_.is_valid() || (npw > 0 && missing_vec);
    if (pool.any(invalid))
    {
        ModuleBase::WARNING_QUIT("DFPT_HamiltShift", "Missing shifted Hamiltonian input or output.");
    }
    // kinetic part minus the eigenvalue shift
    for (int igl = 0; igl < npw; ++igl)
    {
        hpsi_g[igl] = (tpiba2_ * kq_.get_gk2(igl) - shift_) * psi_g[igl];
    }
    add_local_v(psi_g, hpsi_g);
    // nonlocal part with the cached k+q projectors
    for (int iat = 0; iat < ucell_->nat; ++iat)
    {
        const int it = ucell_->iat2it[iat];
        const int nh = ucell_->atoms[it].ncpp.nh;
        if (nh == 0)
        {
            continue;
        }
        const std::vector<std::vector<std::complex<double>>> &vkb = vkb_cache_[iat];
        becp_.assign(nh, std::complex<double>(0.0, 0.0));
        for (int mu = 0; mu < nh; ++mu)
        {
            for (int igl = 0; igl < npw; ++igl)
            {
                becp_[mu] += std::conj(vkb[mu][igl]) * psi_g[igl];
            }
        }
        pool.sum(becp_);
        dbecp_.assign(nh, std::complex<double>(0.0, 0.0));
        for (int mu = 0; mu < nh; ++mu)
        {
            for (int nu = 0; nu < nh; ++nu)
            {
                if (mu_m_[it][mu] != mu_m_[it][nu])
                {
                    continue;
                }
                dbecp_[mu] += ucell_->atoms[it].ncpp.dion(mu_ib_[it][mu], mu_ib_[it][nu]) * becp_[nu];
            }
        }
        for (int mu = 0; mu < nh; ++mu)
        {
            for (int igl = 0; igl < npw; ++igl)
            {
                hpsi_g[igl] += vkb[mu][igl] * dbecp_[mu];
            }
        }
    }
    ModuleBase::timer::end("DFPT_HamiltShift", "apply");
}

double DFPT_HamiltShift::debug_t_vnl(const std::vector<std::complex<double>> &x) const
{
    ModuleBase::TITLE("DFPT_HamiltShift", "debug_t_vnl");
    ModuleBase::timer::start("DFPT_HamiltShift", "debug_t_vnl");
    const int npw = kq_.get_npwk();
    const DFPT_Pool pool(*pw_wfc_);
    const bool short_wave = x.size() < static_cast<size_t>(npw);
    const bool invalid = !kq_.is_valid() || short_wave;
    if (pool.any(invalid))
    {
        ModuleBase::WARNING_QUIT("DFPT_HamiltShift", "Missing shifted Hamiltonian input.");
    }
    double ekin = 0.0;
    for (int igl = 0; igl < npw; ++igl)
    {
        ekin += tpiba2_ * kq_.get_gk2(igl) * std::norm(x[igl]);
    }
    double vnl = 0.0;
    for (int iat = 0; iat < ucell_->nat; ++iat)
    {
        const int it = ucell_->iat2it[iat];
        const int nh = ucell_->atoms[it].ncpp.nh;
        if (nh == 0)
        {
            continue;
        }
        const std::vector<std::vector<std::complex<double>>> &vkb = vkb_cache_[iat];
        becp_.assign(nh, std::complex<double>(0.0, 0.0));
        for (int mu = 0; mu < nh; ++mu)
        {
            for (int igl = 0; igl < npw; ++igl)
            {
                becp_[mu] += std::conj(vkb[mu][igl]) * x[igl];
            }
        }
        // Keep the bra local so this energy, like the kinetic term, is additive over G shards.
        const std::vector<std::complex<double>> local_becp = becp_;
        pool.sum(becp_);
        dbecp_.assign(nh, std::complex<double>(0.0, 0.0));
        for (int mu = 0; mu < nh; ++mu)
        {
            for (int nu = 0; nu < nh; ++nu)
            {
                if (mu_m_[it][mu] != mu_m_[it][nu])
                {
                    continue;
                }
                dbecp_[mu] += ucell_->atoms[it].ncpp.dion(mu_ib_[it][mu], mu_ib_[it][nu]) * becp_[nu];
            }
        }
        for (int mu = 0; mu < nh; ++mu)
        {
            const std::complex<double> e_channel = std::conj(local_becp[mu]) * dbecp_[mu];
            vnl += e_channel.real();
        }
    }
    ModuleBase::timer::end("DFPT_HamiltShift", "debug_t_vnl");
    return ekin + vnl;
}

double DFPT_HamiltShift::debug_v_wfc(const std::vector<std::complex<double>> &psi_g) const
{
    ModuleBase::TITLE("DFPT_HamiltShift", "debug_v_wfc");
    ModuleBase::timer::start("DFPT_HamiltShift", "debug_v_wfc");
    const int npw = kq_.get_npwk();
    const bool wave_ok = kq_.is_valid() && psi_g.size() == static_cast<size_t>(npw);
    check_fft(*pw_wfc_, wave_ok, "Shifted wavefunction does not match the local k+q basis.");
    std::vector<std::complex<double>> vpsi_g(npw);
    const std::complex<double> *psi = psi_g.data();
    std::complex<double> *vpsi = vpsi_g.data();
    add_local_v(psi, vpsi);
    double v_expect = 0.0;
    for (int ig = 0; ig < npw; ++ig)
    {
        v_expect += psi_g[ig].real() * vpsi_g[ig].real() + psi_g[ig].imag() * vpsi_g[ig].imag();
    }
    ModuleBase::timer::end("DFPT_HamiltShift", "debug_v_wfc");
    return v_expect;
}

} // namespace ModuleDFPT
