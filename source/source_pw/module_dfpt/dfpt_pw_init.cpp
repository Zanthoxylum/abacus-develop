// Ground-state wiring and occupied Gamma projectors.
#include "dfpt_pw_impl.h"

#include "dfpt_kq_basis.h"
#include "dfpt_pert.h"
#include "dfpt_phon.h"
#include "dfpt_pool.h"
#include "dfpt_pw_data.h"
#include "dfpt_q0.h"
#include "dfpt_rho.h"
#include "dfpt_validation.h"
#include "dfpt_xc_response.h"
#include "source_base/constants.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <utility>
#include <vector>

namespace ModuleDFPT
{

void DFPT_PW::Impl::setup_q_list(UnitCell &ucell)
{
    if (!qfile_.empty())
    {
        qlist_.read_from_file(qfile_, ucell);
    }
    else
    {
        std::vector<int> mp_grid = {nqx_, nqy_, nqz_};
        qlist_.generate_mesh(ucell, ucell.symm, mp_grid, true);
    }
    std::string q_error;
    if (qlist_.get_nq() == 0)
    {
        q_error = "failed to read the DFPT q-point file: " + qfile_;
    }
#ifdef __MPI
    q_error = first_pw_error(q_error);
#endif
    if (!q_error.empty())
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", q_error);
    }
#ifdef __MPI
    // The distributed driver admits only a single nonpolar Gamma point.
    // Decide collectively in check_pool before any q-dependent work.
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    if (world.size() > 1)
    {
        return;
    }
#endif
    // Polar products belong to a unique Gamma entry at the start of the list.
    validate_q_ordering(qlist_, data_.get_compute_q0());
    // The unwired q-list skeleton does not consume a ground-state IBZ mesh.
    if (wired())
    {
        const bool ibz_requested = ModuleSymmetry::Symmetry::symm_flag != -1;
        for (int iq = 0; iq < qlist_.get_nq(); ++iq)
        {
            const ModuleBase::Vector3<double> q_fractional = qlist_.get_q(iq);
            if (full_kmesh_fractional_.empty())
            {
                validate_response_symmetry(q_fractional, ibz_requested);
            }
        }
    }
}

void DFPT_PW::Impl::init_submodules(
    const DFPT_PW_InitContext &ctx,
    int nk,
    int nbands,
    int npw_max,
    int nrxx,
    int nspin,
    int nat)
{
    // plain-mixing coefficient: the response Jacobian has strongly
    // negative eigenvalues concentrated on the smallest-G shells (the
    // Coulomb stiffness 4pi/G^2; measured lambda ~ -2.2 on {111}/{200}
    // for the diamond smoke case), so the coefficient must stay below
    // 2 / (1 + |lambda_min|); the INPUT default 0.4 keeps margin up to
    // |lambda| ~ 3; the alternative is dfpt_mix_type = "rho_kerker", the
    // screen f_g = |G+q|^2 / (|G+q|^2 + a^2) in 1/lat0^2 units (a^2 via
    // dfpt_kerker_a2), which stabilizes those shells at beta up to 1;
    // both arrive through the INPUT setters (dfpt_mix_beta /
    // dfpt_mix_type / dfpt_kerker_a2)
    const double mix_beta = mix_beta_;
    const std::string mix_type = mix_type_;
    const double kerker_a2 = kerker_a2_;
    // DFPT_Rho handles density mixing only (the E-field loop in
    // dfpt_pw_q0.cpp always mixes the density, while the v_sc modes do
    // their own potential mixing in solve_displacement), so pass the
    // density-space counterpart: v_sc_plain -> rho_plain, v_sc_broyden
    // -> rho_broyden (the E-field solve must not silently fall back to
    // the plain beta mix when the INPUT selects a Broyden scheme)
    std::string rho_mix_type = mix_type;
    if (mix_type == "v_sc_plain")
    {
        rho_mix_type = "rho_plain";
    }
    else if (mix_type == "v_sc_broyden")
    {
        rho_mix_type = "rho_broyden";
    }
    rho_.init({nspin, nrxx, ctx.pw_rho, ctx.pw_wfc, ctx.ucell->G, rho_mix_type, mix_beta, kerker_a2, broyden_ndim_});
    phon_.init(*ctx.ucell, ctx.pw_rho, &pert_);
    // nlcc direct-term providers (QE dynmat_nlcc + dynmatcc equivalents):
    // the pure core-response builder and the ground-state XC potential
    phon_.set_rho(&rho_);
    // the Impl-owned copy: the context pointer refers to caller stack
    // state that dies when the esolver init returns
    // always pass the pointer (never nullptr): a rank with an empty
    // local field must still enter accum_nlcc_diag's collective
    // participation; the size checks inside gate only the local work
    phon_.set_vxc_r(&vxc_r_);
    q0_.init(*ctx.ucell, ctx.pw_rho, ctx.pw_wfc, &pert_);
    hamilt_.reset(new DFPT_HamiltShift(*ctx.ucell, ctx.pw_rho, ctx.pw_wfc, *ctx.veff_r, &pert_));
    data_.init(&qlist_, nk, nbands, npw_max, nrxx, nspin, nat, ctx.dftu);
}

namespace
{
std::string ground_error(const DFPT_PW_InitContext &ctx)
{
#ifdef __MPI
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const bool distributed = world.size() > 1;
    if (distributed)
    {
        // Only skip the pool check when every rank omits both PW bases.
        // The local validator still rejects a partially wired q list.
        const bool no_bases = !ctx.pw_wfc && !ctx.pw_rho;
        if (world.sum(no_bases) != world.size())
        {
            const int nat = ctx.ucell ? ctx.ucell->nat : 0;
            const int nbands = ctx.psi ? ctx.psi->get_nbands() : 0;
            const std::string pool = pw_pool_error(ctx.pw_wfc, ctx.pw_rho, nbands, nat);
            if (!pool.empty())
            {
                return pool;
            }
        }
    }
#else
    const bool distributed = false;
#endif
    return pw_state_error(ctx, distributed);
}
} // namespace

void DFPT_PW::init(const DFPT_PW_InitContext &ctx)
{
    ModuleBase::TITLE("DFPT_PW", "init");
    ModuleBase::timer::start("DFPT_PW", "init");
    std::string error = ground_error(ctx);
#ifdef __MPI
    error = first_pw_error(error);
#endif
    if (!error.empty())
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", error);
    }

    UnitCell *const ucell = ctx.ucell;
    const psi::Psi<std::complex<double>> *const psi = ctx.psi;
    pimpl_->ucell_ = ucell;
    pimpl_->pw_rho_ = ctx.pw_rho;
    pimpl_->pw_wfc_ = ctx.pw_wfc;
    pimpl_->sf_ = ctx.sf;
    pimpl_->gs_psi_ = *psi;
    pimpl_->gs_time_reversal_reduced_ = ctx.gs_time_reversal_reduced;
    pimpl_->veff_r_ = *ctx.veff_r;
    pimpl_->vxc_r_.clear();
    if (ctx.vxc_r != nullptr)
    {
        pimpl_->vxc_r_ = *ctx.vxc_r;
    }
    pimpl_->wg_ = *ctx.wg;
    pimpl_->eig_ = *ctx.eig;
    pimpl_->xc_ = ctx.xc;
    pimpl_->nelec_ = ctx.nelec;
    pimpl_->ecutwfc_ = ctx.ecutwfc;
    pimpl_->dftu_ = ctx.dftu;
    pimpl_->myrank_ = ctx.myrank;
    pimpl_->full_kmesh_fractional_.clear();
    if (ctx.full_kmesh_cartesian != nullptr)
    {
        const ModuleBase::Matrix3 inverse_reciprocal = ucell->G.Inverse();
        for (const ModuleBase::Vector3<double> &point : *ctx.full_kmesh_cartesian)
        {
            pimpl_->full_kmesh_fractional_.push_back(point * inverse_reciprocal);
        }
    }

    pimpl_->setup_q_list(*ucell);

    const int nk = psi->get_nk();
    const int nbands = psi->get_nbands();
    const int npw_max = psi->get_current_ngk();
    const bool has_pw_inputs = pimpl_->wired();
    const int nrxx = has_pw_inputs ? ctx.pw_rho->nrxx : 0;
    const int nspin = 1;
    const int nat = ucell->nat;

    if (has_pw_inputs)
    {
        pimpl_->pert_.init(*ucell, ctx.pw_rho, ctx.pw_wfc, *ctx.sf);
        pimpl_->init_submodules(ctx, nk, nbands, npw_max, nrxx, nspin, nat);
    }
    else
    {
        pimpl_->phon_.init(*ucell, nullptr, nullptr);
        pimpl_->data_.init(&pimpl_->qlist_, nk, nbands, npw_max, nrxx, nspin, nat, ctx.dftu);
    }
    ModuleBase::timer::end("DFPT_PW", "init");
}

bool DFPT_PW::Impl::has_nlcc() const
{
    for (int it = 0; it < ucell_->ntype; ++it)
    {
        if (ucell_->atoms[it].ncpp.nlcc)
        {
            return true;
        }
    }
    return false;
}

DFPT_PW::ResponseResult DFPT_PW::Impl::require_xc() const
{
    if (!wired())
    {
        return ResponseResult::success();
    }
    if (xc_ == nullptr)
    {
        return ResponseResult::failure("Missing DFPT XC kernel");
    }
    if (!valid_xc_kernel(*xc_, *pw_rho_))
    {
        return ResponseResult::failure("Invalid DFPT XC fields or ground-state grid");
    }
    if (has_nlcc() && static_cast<int>(vxc_r_.size()) != pw_rho_->nrxx)
    {
        return ResponseResult::failure("Missing ground-state XC potential on the NLCC grid");
    }
    return ResponseResult::success();
}

int DFPT_PW::Impl::occupied_band_count(int ik) const
{
    // insulator: the occupied-band count is k-independent; the metallic
    // guard in init() has already rejected a cut Fermi surface
    int nocc = 0;
    const int nbands = wg_.nc;

    for (int m = 0; m < nbands; ++m)
    {
        if (dfpt_band_occupied(wg_, ik, m))
        {

            nocc = m + 1;
        }
    }
    return nocc;
}

namespace
{
typedef std::array<int, 3> MillerIndex;

MillerIndex miller_index(const ModuleBase::Vector3<double> &g_cart, const ModuleBase::Matrix3 &ginv)
{
    const ModuleBase::Vector3<double> g_frac = g_cart * ginv;
    return {{static_cast<int>(std::lround(g_frac.x)), static_cast<int>(std::lround(g_frac.y)),
        static_cast<int>(std::lround(g_frac.z))}};
}
} // namespace

void DFPT_PW::Impl::proj_gamma_occ(int q_idx)
{
    ModuleBase::TITLE("DFPT_PW", "proj_gamma_occ");
    ModuleBase::timer::Scope timer("DFPT_PW", "proj_gamma_occ");
    const int nk = pw_wfc_->nks;
    occ_kq_.assign(nk, std::vector<std::vector<std::complex<double>>>());
    eig_kq_.assign(nk, std::vector<double>());
    const ModuleBase::Vector3<double> q_frac = data_.get_qvec(q_idx);
    const ModuleBase::Vector3<double> q_cart = q_frac * ucell_->G;
    const ModuleBase::Matrix3 ginv = pw_wfc_->G.Inverse();
    for (int ik = 0; ik < nk; ++ik)
    {
        hamilt_->set_context(q_cart, ik);
        const double zero_shift_ry = 0.0;
        hamilt_->set_shift(zero_shift_ry);
        const DFPT_KQ_Basis &kq = hamilt_->basis();
        const int npwk = kq.get_npwk();
        std::map<MillerIndex, int> ig_by_hkl;
        for (int jgl = 0; jgl < pw_wfc_->npwk[ik]; ++jgl)
        {
            const ModuleBase::Vector3<double> g_cart = pw_wfc_->getgcar(ik, jgl);
            const MillerIndex g_hkl = miller_index(g_cart, ginv);
            ig_by_hkl[g_hkl] = jgl;
        }
        for (int m = 0; m < gs_psi_.get_nbands(); ++m)
        {
            if (!dfpt_band_occupied(wg_, ik, m))
            {
                continue;
            }
            std::vector<std::complex<double>> psi_occ_g(npwk);
            for (int igl = 0; igl < npwk; ++igl)
            {
                const ModuleBase::Vector3<double> g_cart = kq.get_gcar(igl);
                const MillerIndex g_hkl = miller_index(g_cart, ginv);
                const std::map<MillerIndex, int>::const_iterator gs_pw = ig_by_hkl.find(g_hkl);
                if (gs_pw != ig_by_hkl.end())
                {
                    psi_occ_g[igl] = gs_psi_(ik, m, gs_pw->second);
                }
            }
            occ_kq_[ik].push_back(std::move(psi_occ_g));
            const double eig_band_ry = eig_(ik, m);
            eig_kq_[ik].push_back(eig_band_ry);
        }
    }
    last_q_ = q_idx;
    last_ik_ = -1;
}

} // namespace ModuleDFPT
