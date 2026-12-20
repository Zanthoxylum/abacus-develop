#include "dfpt_pw.h"
#include "dfpt_pw_impl.h"

#include "dfpt_hamilt_shift.h"
#include "dfpt_kq_basis.h"
#include "dfpt_metal.h"
#include "dfpt_pert.h"
#include "dfpt_phon.h"
#include "dfpt_pw_data.h"
#include "dfpt_q0.h"
#include "dfpt_rho.h"
#include "dfpt_stern.h"
#include "source_base/constants.h"
#include "source_base/global_function.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"
#include "source_cell/qlist.h"
#include "source_cell/stru_fac.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <vector>

namespace ModuleDFPT
{

DFPT_PW::Impl::Impl() {}

DFPT_PW::Impl::~Impl() {}

namespace
{
void require_input(const void *input, const char *name)
{
    if (input == nullptr)
    {
        const std::string message = std::string("Missing DFPT input ") + name;
        ModuleBase::WARNING_QUIT("DFPT_PW::init", message);
    }
}

bool empty_test_context(const DFPT_PW_InitContext &ctx)
{
    return ctx.pw_rho == nullptr && ctx.pw_wfc == nullptr && ctx.sf == nullptr && ctx.psi->size() == 0 &&
           ctx.veff_r->empty() && ctx.wg->nr == 0 && ctx.wg->nc == 0 && ctx.eig->nr == 0 && ctx.eig->nc == 0 &&
           ctx.xc == nullptr && ctx.vxc_r == nullptr && !ctx.gs_time_reversal_reduced;
}

bool matches_states(const ModuleBase::matrix &values, const psi::Psi<std::complex<double>> &states)
{
    return values.c != nullptr && values.nr == states.get_nk() && values.nc == states.get_nbands();
}

void validate_ground_state(const DFPT_PW_InitContext &ctx)
{
    const int nk = ctx.psi->get_nk();
    if (ctx.psi->size() == 0 || !ctx.psi->get_k_first() || nk != ctx.pw_wfc->nks || ctx.pw_wfc->npwk == nullptr ||
        ctx.pw_wfc->npwk_max <= 0 || ctx.psi->get_nbasis() < ctx.pw_wfc->npwk_max)
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "Ground-state wavefunctions must cover the k-point basis");
    }
    if (!matches_states(*ctx.wg, *ctx.psi) || !matches_states(*ctx.eig, *ctx.psi))
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "Ground-state occupations and eigenvalues must match psi");
    }
}

void validate_local_potentials(const DFPT_PW_InitContext &ctx)
{
    // An empty local potential is valid on a rank with no real-space planes.
    const int nrxx = ctx.pw_rho->nrxx;
    if (ctx.pw_rho->nxyz <= 0 || nrxx < 0 || ctx.veff_r->size() != static_cast<size_t>(nrxx))
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "veff_r must match the local charge grid");
    }
    if (ctx.vxc_r != nullptr && !ctx.vxc_r->empty() && ctx.vxc_r->size() != ctx.veff_r->size())
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "vxc_r must be empty or match the local charge grid");
    }
}
} // namespace

void DFPT_PW::Impl::bind_response_inputs(const DFPT_PW_InitContext &ctx)
{
    require_input(ctx.ucell, "ucell");
    require_input(ctx.psi, "psi");
    require_input(ctx.veff_r, "veff_r");
    require_input(ctx.wg, "wg");
    require_input(ctx.eig, "eig");
    if (ctx.ucell->nat <= 0 || ctx.ucell->ntype <= 0 || ctx.ucell->atoms == nullptr)
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "DFPT requires a populated unit cell");
    }

    pw_rho_ = ctx.pw_rho;
    pw_wfc_ = ctx.pw_wfc;
    sf_ = ctx.sf;
    if (wired())
    {
        validate_ground_state(ctx);
        validate_local_potentials(ctx);
    }
    else if (!empty_test_context(ctx))
    {
        ModuleBase::WARNING_QUIT("DFPT_PW::init", "DFPT response requires pw_rho, pw_wfc and sf together");
    }
}

bool DFPT_PW::Impl::wired() const { return pw_rho_ != nullptr && pw_wfc_ != nullptr && sf_ != nullptr; }

std::string DFPT_PW::Impl::response_context(
    const char *stage,
    int ik,
    int ib,
    int direction) const
{
    const ModuleBase::Vector3<double> q = data_.get_qvec(last_q_);
    std::ostringstream context;
    context << "stage=" << stage << " q_index=" << last_q_ << " q_direct=(" << q.x << "," << q.y << "," << q.z
            << ") direction=" << static_cast<char>('x' + direction) << " k_index=" << ik << " band_index=" << ib;
    if (std::string(stage) == "displacement_inner")
    {
        context << " atom=" << data_.get_pert_atom() + 1;
    }
    return context.str();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::require_projector(int q_idx, int ik) const
{
    const int required = occupied_band_count(ik);
    if (required > 0 && (ik >= static_cast<int>(occ_kq_.size()) || static_cast<int>(occ_kq_[ik].size()) != required))
    {
        std::ostringstream message;
        message << "DFPT response failure: stage=projector q_index=" << q_idx << " k_index=" << ik
                << " reason=InvalidInput missing occupied states";
        const std::string reason = message.str();
        return ResponseResult::failure(reason);
    }
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::solve_linear_response(
    const char *stage,
    int ik,
    int ib,
    int direction,
    int lin_max,
    double lin_thr,
    const std::vector<std::complex<double>> &rhs,
    std::vector<std::complex<double>> &solution)
{
    hamilt_->set_shift(eig_(ik, ib));
    const DFPT_Stern::Result result = stern_.solve_report(*hamilt_, occ_kq_[ik], rhs, lin_max, lin_thr, solution);
    if (!DFPT_Stern::is_converged(result))
    {
        const std::string context = response_context(stage, ik, ib, direction);
        const std::string message = DFPT_Stern::failure_message(result, context);
        return ResponseResult::failure(message);
    }
    return {true, result.residual, {}};
}

DFPT_PW::ResponseResult DFPT_PW::Impl::require_q_converged(int q_idx) const
{
    const int count = data_.get_nirr(q_idx);
    if (count <= 0)
    {
        return ResponseResult::failure("Missing required response blocks before consumption");
    }
    for (int irrep = 0; irrep < count; ++irrep)
    {
        if (!data_.get_converged(q_idx, irrep))
        {
            const std::string message = "Unverified DFPT response source at q_index=" + std::to_string(q_idx);
            return ResponseResult::failure(message);
        }
    }
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::verify_response_qualification() const
{
    if (!pimpl_->wired())
    {
        return ResponseResult::failure("Unwired DFPT skeleton has no publishable response results");
    }
    const int modes = 3 * pimpl_->ucell_->nat;
    for (int q = 0; q < get_nq(); ++q)
    {
        const ResponseResult source = pimpl_->require_q_converged(q);
        if (!source.ok)
        {
            return source;
        }
        const std::vector<double> frequencies = pimpl_->data_.get_phon_freq(q);
        if (frequencies.size() != static_cast<size_t>(modes))
        {
            return ResponseResult::failure("Missing complete phonon spectrum before publication");
        }
        for (const double frequency : frequencies)
        {
            if (!std::isfinite(frequency))
            {
                return ResponseResult::failure("Nonfinite phonon spectrum before publication");
            }
        }
        const ModuleBase::ComplexMatrix matrix = pimpl_->data_.get_dynmat_raw(q);
        if (matrix.nr != modes || matrix.nc != modes)
        {
            return ResponseResult::failure("Missing complete raw DFPT matrix before publication");
        }
        for (int i = 0; i < modes; ++i)
        {
            for (int j = 0; j < modes; ++j)
            {
                if (!std::isfinite(matrix(i, j).real()) || !std::isfinite(matrix(i, j).imag()))
                {
                    return ResponseResult::failure("Nonfinite raw DFPT matrix before publication");
                }
            }
        }
    }
    if (pimpl_->data_.get_compute_q0())
    {
        const ModuleBase::matrix eps = pimpl_->data_.get_dielectric();
        if (eps.nr != 3 || eps.nc != 3)
        {
            return ResponseResult::failure("Missing verified dielectric response before publication");
        }
        for (int atom = 0; atom < pimpl_->ucell_->nat; ++atom)
        {
            const ModuleBase::matrix born = pimpl_->data_.get_born(atom);
            if (born.nr != 3 || born.nc != 3)
            {
                return ResponseResult::failure("Missing verified Born response before publication");
            }
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    if (!std::isfinite(eps(i, j)) || !std::isfinite(born(i, j)))
                    {
                        return ResponseResult::failure("Nonfinite polar response before publication");
                    }
                }
            }
        }
    }
    if (pimpl_->data_.get_loto())
    {
        const std::vector<double> frequencies = pimpl_->data_.get_phon_freq_loto();
        if (!pimpl_->data_.get_compute_q0() || frequencies.size() != static_cast<size_t>(modes))
        {
            return ResponseResult::failure("LO-TO publication requires verified polar responses");
        }
        for (const double frequency : frequencies)
        {
            if (!std::isfinite(frequency))
            {
                return ResponseResult::failure("Nonfinite LO-TO spectrum before publication");
            }
        }
    }
    return ResponseResult::success();
}

DFPT_PW::DFPT_PW() : pimpl_(std::unique_ptr<Impl>(new Impl())) {}

DFPT_PW::~DFPT_PW() {}

bool DFPT_PW::get_with_u() const { return pimpl_->data_.with_u(); }

bool DFPT_PW::get_u_active() const { return pimpl_->data_.u_active(); }

int DFPT_PW::get_nq() const { return pimpl_->qlist_.get_nq(); }

const DFPT_PW_Data &DFPT_PW::get_data() const { return pimpl_->data_; }

int DFPT_PW::get_myrank() const { return pimpl_->myrank_; }

ModuleBase::Vector3<double> DFPT_PW::get_qvec(int q_idx) const { return pimpl_->data_.get_qvec(q_idx); }

std::vector<double> DFPT_PW::get_phonon_freq(int q_idx) const { return pimpl_->data_.get_phon_freq(q_idx); }

std::vector<double> DFPT_PW::get_phon_freq_loto() const { return pimpl_->data_.get_phon_freq_loto(); }

ModuleBase::Vector3<double> DFPT_PW::get_loto_dir() const { return pimpl_->data_.get_loto_dir(); }

std::string DFPT_PW::format_q_report(int q_idx) const { return pimpl_->phon_.format_q_report(q_idx, pimpl_->data_); }

std::string DFPT_PW::format_loto_report() const { return pimpl_->phon_.format_loto_report(pimpl_->data_); }

ModuleBase::matrix DFPT_PW::get_dielectric_tensor() const { return pimpl_->data_.get_dielectric(); }

ModuleBase::matrix DFPT_PW::get_born_charges(int atom_idx) const { return pimpl_->data_.get_born(atom_idx); }

void DFPT_PW::set_qfile(const std::string &filename) { pimpl_->qfile_ = filename; }

void DFPT_PW::set_qmesh(int nqx, int nqy, int nqz)
{
    pimpl_->nqx_ = nqx;
    pimpl_->nqy_ = nqy;
    pimpl_->nqz_ = nqz;
}

void DFPT_PW::set_conv_thr(double thr)
{
    pimpl_->conv_thr_ = thr;
    pimpl_->data_.set_conv_thr(thr);
}

void DFPT_PW::set_max_iter(int max_iter)
{
    pimpl_->max_iter_ = max_iter;
    pimpl_->data_.set_max_iter(max_iter);
}

void DFPT_PW::set_lin_conv_thr(double thr) { pimpl_->data_.set_lin_conv_thr(thr); }

void DFPT_PW::set_lin_max_iter(int max_iter) { pimpl_->data_.set_lin_max_iter(max_iter); }

void DFPT_PW::set_mix_beta(double beta)
{
    if (beta > 0.0 && beta <= 1.0)
    {
        pimpl_->mix_beta_ = beta;
    }
}

void DFPT_PW::set_asr(const std::string &asr_type)
{
    if (asr_type == "no" || asr_type == "simple" || asr_type == "crystal")
    {
        pimpl_->asr_type_ = asr_type;
    }
}

void DFPT_PW::set_mix_type(const std::string &mix_type)
{
    if (mix_type == "rho_plain" || mix_type == "rho_kerker" || mix_type == "rho_broyden" || mix_type == "v_sc_plain" ||
        mix_type == "v_sc_broyden")
    {
        pimpl_->mix_type_ = mix_type;
    }
}

void DFPT_PW::set_kerker_a2(double a2)
{
    if (a2 > 0.0)
    {
        pimpl_->kerker_a2_ = a2;
    }
}

void DFPT_PW::set_broyden_ndim(int ndim)
{
    if (ndim >= 1)
    {
        pimpl_->broyden_ndim_ = ndim;
    }
}

void DFPT_PW::set_compute_q0(bool flag) { pimpl_->data_.set_compute_q0(flag); }

void DFPT_PW::set_loto(bool flag) { pimpl_->data_.set_loto(flag); }

void DFPT_PW::set_loto_dir(const ModuleBase::Vector3<double> &dir) { pimpl_->data_.set_loto_dir(dir); }

} // namespace ModuleDFPT
