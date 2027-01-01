// Coupled Cartesian response solve. The density vector of ALL Cartesian
// perturbations is projected before constructing the next screening
// potential. Gamma keeps the GS gauge; finite q uses its per-q NSCF plan.
#include "dfpt_pw_impl.h"

#include "dfpt_convergence.h"
#include "dfpt_mixing.h"
#include "dfpt_pool.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <vector>

namespace ModuleDFPT
{
namespace
{
const int axes = 3;
const double axis_tol = 1.0e-12;

} // namespace

bool OrbitGrid::valid_fft(const ModulePW::PW_Basis &rho)
{
    const bool full = rho.nx == rho.fftnx && rho.ny == rho.fftny && rho.nz == rho.fftnz;
    if (!full || rho.nx <= 0 || rho.ny <= 0 || rho.nz <= 0)
    {
        return false;
    }
    const int sticks = rho.fftnxyz / rho.nz;
    return rho.fftnxyz % rho.nz == 0 && sticks % rho.ny == 0 && sticks / rho.ny == rho.nx;
}

bool OrbitGrid::same_grid(const ModulePW::PW_Basis &rho) const
{
    return valid_fft(rho) && rho.nx == nx_ && rho.ny == ny_ && rho.nz == nz_;
}

int OrbitGrid::compact_g(const ModulePW::PW_Basis &rho, const std::vector<int> &local_g)
{
    const int absent = -1;
    local_to_g_.assign(rho.npw, absent);
    int kept_g = 0;
    int mapped = 0;
    for (int cell = 0; cell < rho.fftnxyz; ++cell)
    {
        const int count = fft_to_g_[cell];
        const int ig = local_g[cell];
        if (count > 1 || ig < absent || ig >= rho.npw)
        {
            return 0;
        }
        fft_to_g_[cell] = count ? kept_g : absent;
        kept_g += count;
        if (ig != absent)
        {
            if (local_to_g_[ig] != absent)
            {
                return 0;
            }
            local_to_g_[ig] = fft_to_g_[cell];
            ++mapped;
        }
    }
    return mapped == rho.npw ? kept_g : 0;
}

bool OrbitGrid::valid_modes(
    const ModulePW::PW_Basis &rho, const std::vector<ModeOpImage> &ops,
    const std::vector<std::vector<std::complex<double>>> &drho_g) const
{
    const bool local_match = static_cast<int>(local_to_g_.size()) == rho.npw;
    const bool pool_match = rho.npwtot == npw_pool_ && npw_pool_ > 0;
    const bool complete_grid = local_match && pool_match && same_grid(rho);
    if (!complete_grid || ops.empty() || drho_g.empty() || drho_g.size() % axes != 0)
    {
        return false;
    }
    for (const std::vector<std::complex<double>> &drho : drho_g)
    {
        if (drho.size() != local_to_g_.size() || !finite_field(drho))
        {
            return false;
        }
    }
    const int atoms = static_cast<int>(drho_g.size()) / axes;
    for (const ModeOpImage &op : ops)
    {
        if (static_cast<int>(op.image_atom.size()) != atoms)
        {
            return false;
        }
        for (const int image : op.image_atom)
        {
            if (image < 0 || image >= atoms)
            {
                return false;
            }
        }
    }
    return true;
}

bool OrbitGrid::index_g(const ModulePW::PW_Basis &rho, const std::vector<int> &local_g)
{
    const DFPT_Pool pool(rho);
    npw_pool_ = 0;
    const int cells = rho.fftnxyz;
    nx_ = pool.max(rho.nx);
    ny_ = pool.max(rho.ny);
    nz_ = pool.max(rho.nz);
    const bool map_size = local_g.size() == static_cast<std::size_t>(cells);
    const bool valid_size = rho.npw >= 0 && rho.npw <= rho.npwtot && rho.npwtot <= cells;
    const bool invalid_map = !same_grid(rho) || !map_size || !valid_size;
    if (pool.any(invalid_map))
    {
        return false;
    }

    // An FFT cell has either no G or one owner. Number the occupied cells in
    // FFT order, independent of how the sticks are distributed within the pool.
    fft_to_g_.resize(cells);
    for (int cell = 0; cell < cells; ++cell)
    {
        fft_to_g_[cell] = local_g[cell] >= 0;
    }
    int *owners = fft_to_g_.data();
    pool.sum(owners, cells);
    const int kept_g = compact_g(rho, local_g);
    const bool incomplete = kept_g != rho.npwtot || kept_g == 0;
    if (pool.any(incomplete))
    {
        return false;
    }
    npw_pool_ = kept_g;
    return true;
}

bool OrbitGrid::project(
    const ModulePW::PW_Basis &rho,
    const std::vector<ModeOpImage> &ops,
    const std::vector<std::vector<std::complex<double>>> &drho_g,
    std::vector<std::vector<std::complex<double>>> &sym_drho_g)
{
    const DFPT_Pool pool(rho);
    const int nmodes = static_cast<int>(drho_g.size());
    const int nops = static_cast<int>(ops.size());
    const int max_ops = pool.max(nops);
    const int max_modes = pool.max(nmodes);
    const bool same_orbit = max_ops == nops && max_modes == nmodes;
    const bool invalid = !same_orbit || !valid_modes(rho, ops, drho_g);
    if (pool.any(invalid))
    {
        return false;
    }

    // Replicate just one source column. Each rank retains only its own
    // target G coefficients, including images arriving from other ranks.
    std::vector<std::complex<double>> column(npw_pool_);
    std::vector<std::complex<double>> rotated(npw_pool_);
    const std::complex<double> zero{};
    sym_drho_g.resize(nmodes);
    for (std::vector<std::complex<double>> &mode_g : sym_drho_g)
    {
        mode_g.assign(rho.npw, zero);
    }
    int *fft_to_g = fft_to_g_.data();
    std::complex<double> *source_g = column.data();
    std::complex<double> *image_g = rotated.data();
    for (int mode = 0; mode < nmodes; ++mode)
    {
        std::fill(column.begin(), column.end(), zero);
        for (int ig = 0; ig < rho.npw; ++ig)
        {
            column[local_to_g_[ig]] = drho_g[mode][ig];
        }
        pool.sum(column);
        ModuleBase::Vector3<double> axis;
        axis[mode % axes] = 1.0;
        for (const ModeOpImage &op : ops)
        {
            ModuleSymmetry::Symmetry::rhog_rotate_one(
                source_g, image_g, npw_pool_, fft_to_g, rho.nx, rho.ny, rho.nz, rho.fftnx, rho.fftny, rho.fftnz, op.kg,
                op.gtrans_frac);
            const int image = op.image_atom[mode / axes];
            const ModuleBase::Vector3<double> direction = op.rot_cart * axis;
            for (int cart = 0; cart < axes; ++cart)
            {
                if (std::abs(direction[cart]) < axis_tol)
                {
                    continue;
                }
                std::vector<std::complex<double>> &target = sym_drho_g[axes * image + cart];
                const double weight = direction[cart] / nops;
                for (int ig = 0; ig < rho.npw; ++ig)
                {
                    target[ig] += rotated[local_to_g_[ig]] * weight;
                }
            }
        }
    }
    return true;
}

void DFPT_PW::Impl::prepare_orbit_mode(int q_idx, int mode, bool electric_field)
{
    if (!electric_field)
    {
        const int atom = mode / 3;
        const int direction = mode % 3;
        pert_.build_dv(q_idx, atom, direction, data_);
        rho_.compute_drhoc(*ucell_, atom, direction, q_idx, data_);
    }
}

DFPT_PW::ResponseResult DFPT_PW::Impl::solve_orbit_mode(
    int q_idx,
    int mode,
    bool electric_field,
    const std::vector<std::complex<double>> &potential)
{
    const ModuleBase::Vector3<double> q_cart = data_.get_qvec(q_idx) * ucell_->G;
    const int nk = gs_psi_.get_nk();
    const int nbands = gs_psi_.get_nbands();
    const int lin_max = data_.get_lin_max_iter();
    const double lin_thr = data_.get_lin_conv_thr();
    std::vector<std::vector<std::vector<std::complex<double>>>> position;
    if (electric_field)
    {
        position = data_.get_pos_resp(mode);
        if (static_cast<int>(position.size()) != nk)
        {
            return ResponseResult::failure("missing position-response legs");
        }
    }
    for (int ik = 0; ik < nk; ++ik)
    {
        const ResponseResult projector = require_projector(q_idx, ik);
        if (!projector.ok)
        {
            return projector;
        }
        if (ik >= static_cast<int>(occ_kq_.size()) || occ_kq_[ik].empty())
        {
            continue;
        }
        if (last_q_ != q_idx || last_ik_ != ik)
        {
            hamilt_->set_context(q_cart, ik);
            last_q_ = q_idx;
            last_ik_ = ik;
        }
        std::vector<std::vector<std::complex<double>>> induced;
        pert_.apply_vr(q_idx, ik, potential, gs_psi_, q_cart, induced);
        if (electric_field)
        {
            const ResponseResult field = efield_per_band_solve(ik, mode, nbands, lin_max, lin_thr, position, induced);
            if (!field.ok)
            {
                return field;
            }
        }
        else
        {
            pert_.apply_dv(q_idx, ik, gs_psi_, data_);
            for (int ib = 0; ib < nbands; ++ib)
            {
                const ResponseResult band = sternheimer_per_band(ik, ib, induced, nbands, lin_max, lin_thr);
                if (!band.ok)
                {
                    return band;
                }
            }
        }
    }
    rho_.compute_drho(gs_psi_, wg_, q_idx, data_);
    if (electric_field)
    {
        stash_dpsi_efield(q_idx, mode, nk, nbands);
    }
    else
    {
        const int atom = mode / 3;
        const int direction = mode % 3;
        stash_converged_disp_response(q_idx, atom, direction, potential, nk, nbands);
    }
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::solve_response_orbit(
    int q_idx, bool electric_field, const QResponsePlan *kq_orbits)
{
    ModuleBase::TITLE("DFPT_PW", "solve_response_orbit");
    ModuleBase::timer::Scope timer("DFPT_PW", "solve_response_orbit");
    const bool gamma_orbit = kq_orbits == nullptr;
    const DFPT_Pool pool(*pw_rho_);
    const bool distributed = gamma_orbit && pool.size() > 1;
    OrbitGrid orbit;
    if (gamma_orbit)
    {
        const bool failed = !init_orbit_projection();
        if (pool.any(failed))
        {
            data_.discard_responses();
            return ResponseResult::failure("cannot project the symmetry-reduced response");
        }
        if (distributed && !orbit.index_g(*pw_rho_, orbit_ixyz2ipw_))
        {
            data_.discard_responses();
            return ResponseResult::failure("inconsistent density G ownership in the symmetry orbit");
        }
    }
    const bool nlcc_any = has_nlcc();
    std::vector<ModeOpImage> ops = orbit_ops_;
    if (electric_field)
    {
        for (ModeOpImage &op : ops)
        {
            op.image_atom.assign(1, 0);
        }
    }
    const int atoms = electric_field ? 1 : ucell_->nat;
    const int npw = pw_rho_->npw;
    const int nrxx = pw_rho_->nrxx;
    const bool potential_mixing = mix_type_ == "v_sc_plain" || mix_type_ == "v_sc_broyden";
    const bool broyden = mix_type_ == "v_sc_broyden" || mix_type_ == "rho_broyden";
    const int stride = potential_mixing ? nrxx : npw;
    const int max_atoms = pool.max(atoms);
    const int limit = std::numeric_limits<int>::max() / axes;
    const bool bad_size = atoms <= 0 || atoms != max_atoms || stride < 0 || atoms > limit || stride > limit / atoms;
    if (pool.any(bad_size) || !valid_mixing(pool, potential_mixing))
    {
        data_.discard_responses();
        return ResponseResult::failure("Invalid symmetry orbit dimensions or mixing controls");
    }
    const int nmodes = axes * atoms;
    const int size = nmodes * stride;
    const ModuleBase::Vector3<double> q_cart = data_.get_qvec(q_idx) * ucell_->G;
    // Each SCF vector holds either drho(G) or the screened potential dv(r).
    std::vector<std::complex<double>> scf_seed(size);
    std::vector<std::complex<double>> scf_response(size);
    // Kerker weights depend on G, independent of the displaced atom or axis.
    std::vector<double> weights;
    if (mix_type_ == "rho_kerker")
    {
        weights.resize(npw);
        for (int ig = 0; ig < npw; ++ig)
        {
            const ModuleBase::Vector3<double> wave = pw_rho_->gcar[ig] + q_cart;
            const double g2 = gamma_orbit ? pw_rho_->gcar[ig].norm2() : wave.norm2();
            weights[ig] = g2 == 0.0 ? 0.0 : g2 / (g2 + kerker_a2_);
        }
    }
    DFPT_Mixing mixer(broyden_ndim_, mix_beta_);
    const int spin = 0;
    double residual = std::numeric_limits<double>::max();
    for (int iter = 0; iter < max_iter_; ++iter)
    {
        std::vector<std::vector<std::complex<double>>> drho_g(nmodes);
        for (int mode = 0; mode < nmodes; ++mode)
        {
            prepare_orbit_mode(q_idx, mode, electric_field);
            const int offset = mode * stride;
            const std::vector<std::complex<double>>::const_iterator seed_begin = scf_seed.cbegin() + offset;
            const std::vector<std::complex<double>>::const_iterator seed_end = seed_begin + stride;
            const std::vector<std::complex<double>> seed(seed_begin, seed_end);
            std::vector<std::complex<double>> screened_r;
            if (!potential_mixing)
            {
                const int moved_atom = electric_field ? -1 : mode / 3;
                const ResponseResult screening = assemble_v_sc(q_idx, moved_atom, q_cart, seed, screened_r);
                if (!screening.ok)
                {
                    data_.discard_responses();
                    return screening;
                }
            }
            const std::vector<std::complex<double>> &potential = potential_mixing ? seed : screened_r;
            const ResponseResult solved = solve_orbit_mode(q_idx, mode, electric_field, potential);
            if (!solved.ok)
            {
                data_.discard_responses();
                return solved;
            }
            drho_g[mode] = data_.get_drho_g(q_idx, spin);
        }
        std::vector<std::vector<std::complex<double>>> sym_drho_g;
        if (!gamma_orbit)
        {
            project_q_response(drho_g, *kq_orbits, sym_drho_g);
        }
        else if (distributed)
        {
            if (!orbit.project(*pw_rho_, ops, drho_g, sym_drho_g))
            {
                data_.discard_responses();
                return ResponseResult::failure("inconsistent density columns in the symmetry orbit");
            }
        }
        else
        {
            int *const fft_to_g = orbit_ixyz2ipw_.data();
            project_drho_modes(
                drho_g, ops, sym_drho_g, fft_to_g, pw_rho_->nx, pw_rho_->ny, pw_rho_->nz, pw_rho_->fftnx,
                pw_rho_->fftny, pw_rho_->fftnz);
        }
        for (int mode = 0; mode < nmodes; ++mode)
        {
            const std::vector<std::complex<double>> &density_g = sym_drho_g[mode];
            if (!electric_field && nlcc_any)
            {
                const int atom = mode / 3;
                const int direction = mode % 3;
                data_.set_drho_disp(atom, direction, density_g);
            }
            std::vector<std::complex<double>> screened_r;
            if (potential_mixing)
            {
                prepare_orbit_mode(q_idx, mode, electric_field);
                const int moved_atom = electric_field ? -1 : mode / 3;
                const ResponseResult screening = assemble_v_sc(q_idx, moved_atom, q_cart, density_g, screened_r);
                if (!screening.ok)
                {
                    data_.discard_responses();
                    return screening;
                }
            }
            const int offset = mode * stride;
            const std::vector<std::complex<double>>::iterator destination = scf_response.begin() + offset;
            const std::vector<std::complex<double>> &next = potential_mixing ? screened_r : density_g;
            std::copy(next.begin(), next.end(), destination);
        }
        residual = DFPT_Mixing::defect(pool, scf_seed, scf_response, size);
        if (!std::isfinite(residual))
        {
            data_.discard_responses();
            return ResponseResult::failure("nonfinite residual in the symmetry orbit");
        }
        if (pool.rank() == 0)
        {
            std::ostringstream trace;
            trace << "DFPT " << (electric_field ? "efield" : "displacement") << " orbit iter=" << iter + 1
                  << " residual=" << std::scientific << std::setprecision(6) << residual << std::endl;
            std::cout << trace.str();
        }
        if (residual < conv_thr_)
        {
            return {true, residual, {}};
        }
        bool mixed = false;
        if (broyden)
        {
            mixed = mixer.broyden(pool, scf_seed, scf_response, scf_seed);
        }
        else
        {
            for (int i = 0; i < size; ++i)
            {
                const double weight = weights.empty() ? 1.0 : weights[i % stride];
                scf_seed[i] += mix_beta_ * weight * (scf_response[i] - scf_seed[i]);
            }
            const bool invalid = !finite_field(scf_seed);
            mixed = !pool.any(invalid);
        }
        if (!mixed)
        {
            data_.discard_responses();
            return ResponseResult::failure("invalid mixed field or history in the symmetry orbit");
        }
    }
    data_.discard_responses();
    const char *stage = electric_field ? "efield" : "displacement";
    std::ostringstream message;
    message << "DFPT response failure: stage=" << stage << " q_index=" << q_idx
            << " joint response did not converge within dfpt_max_iter=" << max_iter_ << " residual=" << residual
            << " threshold=" << conv_thr_;
    const std::string reason = message.str();
    return ResponseResult::failure(reason);
}
} // namespace ModuleDFPT
