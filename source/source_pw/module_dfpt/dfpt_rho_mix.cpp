#include "dfpt_convergence.h"
#include "dfpt_mixing.h"
#include "dfpt_pw_data.h"
#include "dfpt_rho.h"

#include "source_base/module_mixing/plain_mixing.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <cmath>
#include <complex>
#include <functional>
#include <limits>
#include <vector>

namespace ModuleDFPT
{

void DFPT_Rho::reset_mixing(int q_idx)
{
    ModuleBase::TITLE("DFPT_Rho", "reset_mixing");
    ModuleBase::timer::start("DFPT_Rho", "reset_mixing");
    if (q_idx < 0)
    {
        ModuleBase::timer::end("DFPT_Rho", "reset_mixing");
        return;
    }
    if (q_idx < static_cast<int>(drho_in_.size()))
    {
        drho_in_[q_idx].clear();
    }
    if (q_idx < static_cast<int>(residual_.size()))
    {
        residual_[q_idx] = std::numeric_limits<double>::infinity();
    }
    if (q_idx < static_cast<int>(broyden_.size()))
    {
        broyden_[q_idx].reset();
    }
    ModuleBase::timer::end("DFPT_Rho", "reset_mixing");
}

void DFPT_Rho::mix_drho(int q_idx, DFPT_PW_Data &response)
{
    ModuleBase::TITLE("DFPT_Rho", "mix_drho");
    ModuleBase::timer::Scope timer("DFPT_Rho", "mix_drho");
    const double rejected = std::numeric_limits<double>::infinity();
    if (q_idx >= 0 && q_idx < static_cast<int>(residual_.size()))
    {
        residual_[q_idx] = rejected;
    }
    if (pw_rho_ == nullptr)
    {
        return;
    }
    const DFPT_Pool pool(*pw_rho_);
    const int npw = pw_rho_->npw;
    const int spin = 0;
    const std::vector<std::complex<double>> drho_out_g = response.get_drho_g(q_idx, spin);
    const bool wrong_size = npw <= 0 || drho_out_g.size() != static_cast<std::size_t>(npw);
    const bool invalid = q_idx < 0 || mixer_ == nullptr || wrong_size || nspin_ < 1;
    const bool fresh = q_idx >= 0 && (q_idx >= static_cast<int>(drho_in_.size()) || drho_in_[q_idx].empty());
    const bool broyden = mix_type_ == "rho_broyden";
    const bool kerker = mix_type_ == "rho_kerker";
    const int flags = 4;
    int counts[flags] = {invalid, fresh, broyden, kerker};
    pool.sum(counts, flags);
    // A local reset must not silently combine a zero seed with the old cycle.
    const int ranks = pool.size();
    if (counts[0] != 0)
    {
        return;
    }
    for (int flag = 1; flag < flags; ++flag)
    {
        if (counts[flag] != 0 && counts[flag] != ranks)
        {
            return;
        }
    }
    if (q_idx >= static_cast<int>(drho_in_.size()))
    {
        const int nq = q_idx + 1;
        drho_in_.resize(nq);
        residual_.resize(nq, rejected);
    }
    if (fresh)
    {
        drho_in_[q_idx].resize(nspin_);
        drho_in_[q_idx][spin].resize(npw);
    }
    std::vector<std::complex<double>> &drho_seed_g = drho_in_[q_idx][spin];
    const double defect = DFPT_Mixing::defect(pool, drho_seed_g, drho_out_g, npw);
    if (!std::isfinite(defect))
    {
        return;
    }
    std::vector<std::complex<double>> mixed;
    // the fractional q is needed both by the Kerker screen and by the
    // real-space manifest below; the q-shifted |G+q| convention matches
    // v_hartree_q (gcar + q_frac * recip, 1/lat0^2 units)
    const ModuleBase::Vector3<double> q_frac = response.get_qvec(q_idx);
    if (broyden)
    {
        if (q_idx >= static_cast<int>(broyden_.size()))
        {
            const int nq = q_idx + 1;
            broyden_.resize(nq);
        }
        if (!broyden_[q_idx])
        {
            broyden_[q_idx].reset(new DFPT_Mixing(broyden_ndim_, mix_beta_));
        }
        if (!broyden_[q_idx]->broyden(pool, drho_seed_g, drho_out_g, mixed))
        {
            return;
        }
    }
    else if (kerker)
    {
        mixed.resize(npw);
        const double w2_floor = 1.0e-12; // zero shell in 1/lat0^2
        const ModuleBase::Vector3<double> q_cart = q_frac * recip_matrix_;
        std::vector<std::complex<double>> seed_s(npw);
        std::vector<std::complex<double>> out_s(npw);
        std::vector<std::complex<double>> mixed_s(npw);
        for (int ig = 0; ig < npw; ++ig)
        {
            const ModuleBase::Vector3<double> w = pw_rho_->gcar[ig] + q_cart;
            const double w2 = w * w;
            // |G+q| = 0 harmonic: f = 0, frozen at the seed (that harmonic is
            // dropped by compute_drho, so both inputs are zero there)
            const double f = (w2 < w2_floor) ? 0.0 : w2 / (w2 + kerker_a2_);
            seed_s[ig] = f * drho_seed_g[ig];
            out_s[ig] = f * drho_out_g[ig];
        }
        const std::function<void(std::complex<double> *)> screen;
        std::complex<double> *screened = mixed_s.data();
        const std::complex<double> *seed_ptr = seed_s.data();
        const std::complex<double> *out_ptr = out_s.data();
        mixer_->plain_mix(screened, seed_ptr, out_ptr, npw, screen);
        // Retain the unscreened seed, so only the density change is damped.
        for (int ig = 0; ig < npw; ++ig)
        {
            mixed[ig] = drho_seed_g[ig] + (mixed_s[ig] - seed_s[ig]);
        }
    }
    else
    {
        mixed.resize(npw);
        const std::function<void(std::complex<double> *)> screen;
        std::complex<double> *mixed_ptr = mixed.data();
        const std::complex<double> *seed_ptr = drho_seed_g.data();
        const std::complex<double> *out_ptr = drho_out_g.data();
        mixer_->plain_mix(mixed_ptr, seed_ptr, out_ptr, npw, screen);
    }
    if (!broyden)
    {
        const bool failed = !finite_field(mixed);
        if (pool.any(failed))
        {
            return;
        }
    }
    std::vector<double> drho_r;
    make_drho_r_(mixed, q_frac, drho_r);
    bool failed = false;
    for (const double density : drho_r)
    {
        failed = failed || !std::isfinite(density);
    }
    if (pool.any(failed))
    {
        reset_mixing(q_idx);
        return;
    }
    residual_[q_idx] = defect;
    drho_seed_g.swap(mixed);
    response.set_drho_g(q_idx, spin, drho_seed_g);
    response.set_drho_r(q_idx, spin, drho_r);
}

double DFPT_Rho::get_residual(int q_idx, DFPT_PW_Data &data) const
{
    ModuleBase::TITLE("DFPT_Rho", "get_residual");
    ModuleBase::timer::start("DFPT_Rho", "get_residual");
    (void)data;
    if (q_idx < 0 || q_idx >= static_cast<int>(residual_.size()))
    {
        ModuleBase::timer::end("DFPT_Rho", "get_residual");
        return std::numeric_limits<double>::infinity();
    }
    ModuleBase::timer::end("DFPT_Rho", "get_residual");
    return residual_[q_idx];
}

} // namespace ModuleDFPT
