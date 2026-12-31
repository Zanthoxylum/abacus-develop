// Displacement response and the screened potential shared with the electric-field solve.
#include "dfpt_pw_impl.h"

#include "dfpt_convergence.h"
#include "dfpt_mixing.h"
#include "dfpt_pool.h"
#include "dfpt_pw_data.h"
#include "dfpt_xc_response.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <cmath>
#include <complex>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace ModuleDFPT
{

DFPT_PW::ResponseResult DFPT_PW::Impl::xc_potential(
    const ModuleBase::Vector3<double> &q_cart,
    const std::vector<std::complex<double>> &drho_g,
    const std::vector<std::complex<double>> *drhoc_g,
    std::vector<std::complex<double>> &dvxc_r) const
{
    const ResponseResult density = check_xc_drho(drho_g, drhoc_g);
    if (!density.ok)
    {
        dvxc_r.clear();
        return density;
    }
    const int nrxx = pw_rho_->nrxx;
    std::vector<std::complex<double>> drho_r(nrxx);
    const std::complex<double> *val_recip = drho_g.data();
    std::complex<double> *val_real = drho_r.data();
    pw_rho_->recip2real(val_recip, val_real);
    if (drhoc_g != nullptr)
    {
        std::vector<std::complex<double>> drhoc_r(nrxx);
        const std::complex<double> *core_recip = drhoc_g->data();
        std::complex<double> *core_real = drhoc_r.data();
        pw_rho_->recip2real(core_recip, core_real);
        for (int ir = 0; ir < nrxx; ++ir)
        {
            drho_r[ir] += drhoc_r[ir];
        }
    }
    dvxc_r.resize(nrxx);
    const bool computed = compute_dvxc(*xc_, *pw_rho_, q_cart, drho_r, dvxc_r);
    const DFPT_Pool pool(*pw_rho_);
    const bool failed = !computed || dvxc_r.size() != drho_r.size();
    if (pool.any(failed))
    {
        dvxc_r.clear();
        return ResponseResult::failure("Invalid DFPT XC kernel or response grid");
    }
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::assemble_v_sc(
    int q_idx,
    int moved_atom,
    const ModuleBase::Vector3<double> &q_cart,
    const std::vector<std::complex<double>> &drho_in_g,
    std::vector<std::complex<double>> &v_sc_r) const
{
    const DFPT_Pool pool(*pw_rho_);
    const bool unknown = moved_atom >= ucell_->nat;
    if (pool.any(unknown))
    {
        v_sc_r.clear();
        return ResponseResult::failure("Unknown atom in screening potential");
    }
    const bool with_core = moved_atom >= 0 && ucell_->atoms[ucell_->iat2it[moved_atom]].ncpp.nlcc;
    const std::vector<std::complex<double>> drhoc_g =
        with_core ? data_.get_drhoc_g(q_idx) : std::vector<std::complex<double>>{};
    const std::vector<std::complex<double>> *core_g = with_core ? &drhoc_g : nullptr;
    std::vector<std::complex<double>> dvxc_r;
    const ResponseResult xc_status = xc_potential(q_cart, drho_in_g, core_g, dvxc_r);
    if (!xc_status.ok)
    {
        v_sc_r.clear();
        return xc_status;
    }
    std::vector<std::complex<double>> dv_ha_g;
    rho_.v_hartree_q(q_cart, drho_in_g, dv_ha_g);
    const bool bad_hartree = dv_ha_g.size() != drho_in_g.size() || !finite_field(dv_ha_g);
    if (pool.any(bad_hartree))
    {
        v_sc_r.clear();
        return ResponseResult::failure("Invalid Hartree response on the local G basis");
    }
    const int nrxx = pw_rho_->nrxx;
    v_sc_r.resize(nrxx);
    const std::complex<double> *vh_recip = dv_ha_g.data();
    std::complex<double> *vh_real = v_sc_r.data();
    pw_rho_->recip2real(vh_recip, vh_real);
    for (int ir = 0; ir < nrxx; ++ir)
    {
        v_sc_r[ir] += dvxc_r[ir];
    }
    const bool bad_potential = !finite_field(v_sc_r);
    if (pool.any(bad_potential))
    {
        v_sc_r.clear();
        return ResponseResult::failure("Non-finite screening potential");
    }
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::sternheimer_per_band(
    int ik,
    int ib,
    const std::vector<std::vector<std::complex<double>>> &dv_sc,
    int nbands,
    int lin_max,
    double lin_thr)
{
    if (!dfpt_band_occupied(wg_, ik, ib))
    {
        return ResponseResult::success();
    }
    std::vector<std::complex<double>> rhs = data_.get_dpsi(last_q_, ik, ib);
    const bool dbg = (getenv("DFPT_DEBUG") != nullptr);
    const int direction = data_.get_pert_dir();
    if (rhs.empty() || static_cast<int>(dv_sc.size()) != nbands || rhs.size() != dv_sc[ib].size())
    {
        const std::string context = response_context("displacement_inner", ik, ib, direction);
        const std::string message = "DFPT response failure: " + context + " reason=InvalidInput missing response leg";
        return ResponseResult::failure(message);
    }
    for (size_t i = 0; i < rhs.size(); ++i)
    {
        rhs[i] = -(rhs[i] + dv_sc[ib][i]);
    }
    std::vector<std::complex<double>> dpsi_out;
    const ResponseResult result =
        solve_linear_response("displacement_inner", ik, ib, direction, lin_max, lin_thr, rhs, dpsi_out);
    if (!result.ok)
    {
        return result;
    }
    if (dbg)
    {
        double nr = 0.0;
        double nb2 = 0.0;
        for (size_t i = 0; i < dpsi_out.size(); ++i)
        {
            nr += std::norm(dpsi_out[i]);
            nb2 += std::norm(rhs[i]);
        }
        std::cout << "DBG solve ik=" << ik << " ib=" << ib << " eps=" << eig_(ik, ib) << " res=" << result.residual
                  << " |dpsi|=" << std::sqrt(nr) << " |rhs|=" << std::sqrt(nb2)
                  << " finite=" << (std::isfinite(std::sqrt(nr)) ? 1 : 0) << std::endl;
    }
    data_.set_dpsi(last_q_, ik, ib, dpsi_out);
    return result;
}

void DFPT_PW::Impl::stash_converged_disp_response(
    int q_idx,
    int iat,
    int idir,
    const std::vector<std::complex<double>> &v_sc_r_last,
    int nk,
    int nbands)
{
    data_.set_vsc_r(iat, idir, v_sc_r_last);
    // An NLCC species couples to every converged displacement column.
    if (has_nlcc())
    {
        const int spin = 0;
        const std::vector<std::complex<double>> drho_g = data_.get_drho_g(q_idx, spin);
        data_.set_drho_disp(iat, idir, drho_g);
    }
    std::vector<std::vector<std::vector<std::complex<double>>>> disp(
        nk, std::vector<std::vector<std::complex<double>>>(nbands));
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int ib = 0; ib < nbands; ++ib)
        {
            disp[ik][ib] = data_.get_dpsi(q_idx, ik, ib);
        }
    }
    data_.set_dpsi_disp(iat, idir, disp);
}

namespace
{

void trace_fields(
    const DFPT_Pool &pool,
    int iter,
    const std::vector<std::complex<double>> &drho_g,
    const std::vector<std::complex<double>> &v_sc_r)
{
    constexpr int field_count = 2;
    double norms[field_count] = {};
    for (const std::complex<double> &rho_g : drho_g)
    {
        norms[0] += std::norm(rho_g);
    }
    for (const std::complex<double> &v_sc : v_sc_r)
    {
        norms[1] += std::norm(v_sc);
    }
    pool.sum(norms, field_count);
    if (pool.rank() == 0)
    {
        std::cout << "DBG iter=" << iter << " |drho_in_g|=" << std::sqrt(norms[0])
                  << " |v_sc_r|=" << std::sqrt(norms[1]) << std::endl;
    }
}

void trace_hamilton(
    const DFPT_Pool &pool,
    DFPT_HamiltShift &hamilton,
    const std::vector<std::vector<std::complex<double>>> &occ_k,
    const std::vector<double> &eig_ry)
{
    if (pool.rank() == 0)
    {
        std::cout << "DBG occ_kq nstates=" << occ_k.size() << std::endl;
    }
    for (size_t band = 0; band < occ_k.size(); ++band)
    {
        const double zero_shift = 0.0;
        hamilton.set_shift(zero_shift);
        const std::size_t npw = occ_k[band].size();
        std::vector<std::complex<double>> hpsi_g(npw);
        const std::complex<double> *psi = occ_k[band].data();
        std::complex<double> *hpsi = hpsi_g.data();
        hamilton.apply(psi, hpsi);
        std::complex<double> energy{};
        for (size_t ig = 0; ig < npw; ++ig)
        {
            energy += std::conj(psi[ig]) * hpsi[ig];
        }
        // Both diagnostics may communicate. Only the output is rank restricted.
        const double t_vnl = hamilton.debug_t_vnl(occ_k[band]);
        const double v_loc = hamilton.debug_v_wfc(occ_k[band]);
        constexpr int terms = 4;
        double energies[terms] = {energy.real(), energy.imag(), t_vnl, v_loc};
        pool.sum(energies, terms);
        if (pool.rank() == 0)
        {
            const double eigenvalue = band < eig_ry.size() ? eig_ry[band] : 0.0;
            std::cout << "DBG   <psi_" << band << "|H|psi_" << band << "> = " << energies[0] << " + i " << energies[1]
                      << "  (nscf eig " << eigenvalue << ")" << std::endl;
            std::cout << "DBG   <psi_" << band << "|T+Vnl|psi_" << band << "> = " << energies[2] << std::endl;
            std::cout << "DBG   <psi_" << band << "|V(wfc-path)|psi_" << band << "> = " << energies[3] << std::endl;
        }
    }
}

} // namespace

DFPT_PW::ResponseResult DFPT_PW::Impl::solve_displacement(int q_idx, int iat, int idir)
{
    return solve_displacement(q_idx, iat, idir, std::vector<std::complex<double>>());
}

DFPT_PW::ResponseResult DFPT_PW::Impl::solve_displacement(
    int q_idx,
    int iat,
    int idir,
    const std::vector<std::complex<double>> &v_sc_seed)
{
    ModuleBase::TITLE("DFPT_PW", "solve_displacement");
    ModuleBase::timer::Scope timer("DFPT_PW", "solve_displacement");
    if (!wired() || hamilt_ == nullptr)
    {
        return ResponseResult::success();
    }
    const ModuleBase::Vector3<double> q_frac = data_.get_qvec(q_idx);
    const ModuleBase::Vector3<double> q_cart = q_frac * ucell_->G;
    const int nrxx = pw_rho_->nrxx;
    const int npw = pw_rho_->npw;
    const int nk = gs_psi_.get_nk();
    const int nbands = gs_psi_.get_nbands();
    const DFPT_Pool pool(*pw_rho_);
    const bool trace_local = getenv("DFPT_DEBUG") != nullptr;
    const bool dbg = pool.any(trace_local);
    std::vector<std::complex<double>> v_sc_in_r;
    const ResponseResult setup = init_mixing(v_sc_seed, v_sc_in_r);
    if (!setup.ok)
    {
        return setup;
    }

    pert_.build_dv(q_idx, iat, idir, data_);
    // The core response is fixed throughout this displacement solve.
    rho_.compute_drhoc(*ucell_, iat, idir, q_idx, data_);
    rho_.reset_mixing(q_idx);
    const int spin = 0;
    const std::vector<std::complex<double>> zero_g(npw);
    data_.set_drho_g(q_idx, spin, zero_g);

    const int lin_max = data_.get_lin_max_iter();
    const double lin_thr = data_.get_lin_conv_thr();

    bool converged = false;
    double residual = 0.0;
    int n_iter_done = 0;
    std::vector<std::complex<double>> v_sc_r_last;
    // Each perturbation starts its own real-space potential history.
    const bool vsc_mode = (mix_type_ == "v_sc_plain" || mix_type_ == "v_sc_broyden");
    std::unique_ptr<DFPT_Mixing> vsc_history;
    if (mix_type_ == "v_sc_broyden")
    {
        vsc_history.reset(new DFPT_Mixing(broyden_ndim_, mix_beta_));
    }
    for (int iter = 0; iter < max_iter_ && !converged; ++iter)
    {
        std::vector<std::complex<double>> v_sc_r;
        if (vsc_mode)
        {
            // use the mixed screening potential directly (the density is
            // only rebuilt from the converged potential for the 2n+1)
            v_sc_r = v_sc_in_r;
        }
        else
        {
            const std::vector<std::complex<double>> drho_in_g = data_.get_drho_g(q_idx, spin);
            const ResponseResult screening = assemble_v_sc(q_idx, iat, q_cart, drho_in_g, v_sc_r);
            if (!screening.ok)
            {
                return screening;
            }
        }
        if (dbg)
        {
            const std::vector<std::complex<double>> drho_g = data_.get_drho_g(q_idx, spin);
            trace_fields(pool, iter, drho_g, v_sc_r);
        }
        v_sc_r_last = v_sc_r;

        for (int ik = 0; ik < nk; ++ik)
        {
            const ResponseResult projector = require_projector(q_idx, ik);
            if (!projector.ok)
            {
                return projector;
            }
            if (static_cast<int>(occ_kq_.size()) <= ik || occ_kq_[ik].empty())
            {
                if (dbg)
                {
                    std::cout << "DBG skip ik=" << ik << " no occ_kq" << std::endl;
                }
                continue;
            }
            pert_.apply_dv(q_idx, ik, gs_psi_, data_);
            std::vector<std::vector<std::complex<double>>> dv_sc;
            pert_.apply_vr(q_idx, ik, v_sc_r, gs_psi_, q_cart, dv_sc);
            if (ik != last_ik_ || last_q_ != q_idx)
            {
                hamilt_->set_context(q_cart, ik);
                last_ik_ = ik;
                last_q_ = q_idx;
                if (dbg)
                {
                    trace_hamilton(pool, *hamilt_, occ_kq_[ik], eig_kq_[ik]);
                }
            }
            for (int ib = 0; ib < nbands; ++ib)
            {
                const ResponseResult band = sternheimer_per_band(ik, ib, dv_sc, nbands, lin_max, lin_thr);
                if (!band.ok)
                {
                    return band;
                }
            }
        }

        rho_.compute_drho(gs_psi_, wg_, q_idx, data_);
        if (vsc_mode)
        {
            // Mix the potential obtained from the output density.
            std::vector<std::complex<double>> v_sc_out_r;
            const std::vector<std::complex<double>> drho_out_g = data_.get_drho_g(q_idx, spin);
            const ResponseResult screening = assemble_v_sc(q_idx, iat, q_cart, drho_out_g, v_sc_out_r);
            if (!screening.ok)
            {
                return screening;
            }
            residual = DFPT_Mixing::defect(pool, v_sc_in_r, v_sc_out_r, nrxx);
            if (std::isfinite(residual))
            {
                if (vsc_history)
                {
                    const bool mixed = vsc_history->broyden(pool, v_sc_in_r, v_sc_out_r, v_sc_in_r);
                    if (!mixed)
                    {
                        return ResponseResult::failure("Invalid screening-potential mixing history in FFT pool");
                    }
                }
                else
                {
                    for (int ir = 0; ir < nrxx; ++ir)
                    {
                        v_sc_in_r[ir] += mix_beta_ * (v_sc_out_r[ir] - v_sc_in_r[ir]);
                    }
                    const bool failed = !finite_field(v_sc_in_r);
                    if (pool.any(failed))
                    {
                        return ResponseResult::failure("Non-finite mixed screening potential");
                    }
                }
            }
            // unlike the density-mixing branch, the v_sc loop never calls
            // mix_drho, so data_ still holds the last compute_drho output
            // (drho_out_g was read from it), which at convergence is the
            // density consistent with the final screening potential
        }
        else
        {
            rho_.mix_drho(q_idx, data_);
            residual = rho_.get_residual(q_idx, data_);
        }
        if (pool.rank() == 0)
        {
            std::ostringstream trace;
            trace << "  DFPT mix iter=" << std::setw(3) << std::right << iter + 1 << "/" << max_iter_
                  << " residual=" << std::setprecision(3) << std::scientific << residual << " (thr "
                  << std::setprecision(1) << std::scientific << conv_thr_ << ")" << std::endl;
            std::cout << trace.str();
        }
        if (dbg && pool.rank() == 0)
        {
            std::cout << "DBG iter=" << iter << " residual=" << residual << " conv_thr=" << conv_thr_ << std::endl;
        }
        if (!std::isfinite(residual))
        {
            std::ostringstream message;
            message << "DFPT response failure: stage=displacement q_index=" << q_idx
                    << " reason=NonFinite residual=unavailable";
            const std::string reason = message.str();
            return ResponseResult::failure(reason);
        }
        converged = (residual < conv_thr_);
        ++n_iter_done;
    }
    if (pool.rank() == 0)
    {
        std::ostringstream summary;
        summary << "DFPT disp q=(" << q_frac.x << "," << q_frac.y << "," << q_frac.z << ") atom=" << iat + 1 << "("
                << ucell_->atoms[ucell_->iat2it[iat]].label << ") dir=" << static_cast<char>('x' + idir) << " "
                << (converged ? "converged" : "NOT converged (max_iter reached)") << ", residual=" << std::scientific
                << std::setprecision(6) << residual << " (iter=" << n_iter_done << ")" << std::endl;
        std::cout << summary.str();
    }
    if (!converged)
    {
        std::ostringstream oss;
        oss << "DFPT response failure: stage=displacement q_index=" << q_idx << " atom=" << iat + 1
            << " direction=" << static_cast<char>('x' + idir) << " iterations=" << n_iter_done << " limit=" << max_iter_
            << " residual=" << std::scientific << std::setprecision(6) << residual << " threshold=" << conv_thr_
            << " q_direct=(" << q_frac.x << "," << q_frac.y << "," << q_frac.z
            << "). The response did not converge; stopping before caching or assembly.";
        const std::string reason = oss.str();
        return ResponseResult::failure(reason);
    }
    stash_converged_disp_response(q_idx, iat, idir, v_sc_r_last, nk, nbands);

    return {true, residual, {}};
}

} // namespace ModuleDFPT
