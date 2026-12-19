// Select q-star representatives and reconstruct their partners. At each
// solved finite q, rebuild response states on the selected k mesh.
#include "dfpt_pw_impl.h"

#include "dfpt_nscf.h"
#include "dfpt_validation.h"
#include "source_basis/module_pw/pw_basis_k.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

namespace ModuleDFPT
{
namespace
{
std::string diagonalize_response(
    DFPT_HamiltShift &hamiltonian,
    double tpiba2,
    int nbands,
    int nocc,
    double threshold,
    std::vector<std::vector<std::complex<double>>> &states,
    std::vector<double> &energies)
{
    const DFPT_KQ_Basis &basis = hamiltonian.basis();
    const int size = basis.get_npwk();
    const int wanted = response_band_count(nbands, nocc, size);
    if (wanted == 0)
    {
        return "response basis cannot hold all occupied states";
    }
    std::vector<double> preconditioner(size);
    for (int ig = 0; ig < size; ++ig)
    {
        preconditioner[ig] = basis.get_gk2(ig) * tpiba2 + 0.1;
    }
    const int max_iter = 200;
    const int status =
        DFPT_NSCF::lowest_eigpairs(hamiltonian, preconditioner, wanted, max_iter, threshold, states, energies);
    if (status != 0)
    {
        return "per-q response NSCF did not converge";
    }
    return {};
}
} // namespace

void DFPT_PW::Impl::init_mesh_geometry(QMeshGeometry &geometry, int symmetry_mode) const
{
    geometry.lattice = ucell_->latvec;
    geometry.full_mesh = full_kmesh_fractional_;
    geometry.fft_grid[0] = pw_rho_->nx;
    geometry.fft_grid[1] = pw_rho_->ny;
    geometry.fft_grid[2] = pw_rho_->nz;
    geometry.valence_response_cutoff = 4.0 * ecutwfc_ / ucell_->tpiba2;
    for (int atom = 0; atom < ucell_->nat; ++atom)
    {
        const int type = ucell_->iat2it[atom];
        const int index = ucell_->iat2ia[atom];
        geometry.positions.push_back(ucell_->atoms[type].taud[index]);
    }
    const int nops = symmetry_mode == 1 ? ucell_->symm.nrotk : 0;
    std::vector<std::vector<int>> images(nops, std::vector<int>(ucell_->nat));
    for (int op = 0; op < nops; ++op)
    {
        for (int atom = 0; atom < ucell_->nat; ++atom)
        {
            images[op][atom] = ucell_->symm.get_rotated_atom(op, atom);
        }
    }
    geometry.space_group =
        build_mode_images(ucell_->latvec, ucell_->symm.gmatrix, ucell_->symm.gtrans, images, nops, ucell_->nat);
    if (symmetry_mode == 0)
    {
        // Only the identity and its time-reversed partner are candidates.
        ModeOpImage identity;
        identity.kg = ModuleBase::Matrix3();
        identity.rot_cart = ModuleBase::Matrix3();
        identity.image_atom.resize(ucell_->nat);
        for (int atom = 0; atom < ucell_->nat; ++atom)
        {
            identity.image_atom[atom] = atom;
        }
        geometry.space_group.assign(1, identity);
    }
}

QResponsePlan DFPT_PW::Impl::make_response_plan(int q_idx) const
{
    QResponseGeometry geometry;
    const int symmetry_mode = ModuleSymmetry::Symmetry::symm_flag;
    init_mesh_geometry(geometry, symmetry_mode);
    geometry.q = data_.get_qvec(q_idx);
    for (int ig = 0; ig < pw_rho_->npw; ++ig)
    {
        const int isz = pw_rho_->ig2isz[ig];
        const int iz = isz % pw_rho_->nz;
        const int is = isz / pw_rho_->nz;
        const int ixy = pw_rho_->is2fftixy[is];
        const int ix = ixy / pw_rho_->fftny;
        const int iy = ixy % pw_rho_->fftny;
        const int x = ix > pw_rho_->nx / 2 ? ix - pw_rho_->nx : ix;
        const int y = iy > pw_rho_->ny / 2 ? iy - pw_rho_->ny : iy;
        const int z = iz > pw_rho_->nz / 2 ? iz - pw_rho_->nz : iz;
        geometry.rho_millers.push_back(ModuleBase::Vector3<int>(x, y, z));
    }
    const bool include_time_reversal = symmetry_mode == 0 || symmetry_mode == 1;
    QResponsePlan plan = make_q_response_plan(geometry, include_time_reversal);
    if (!include_time_reversal)
    {
        plan.fallback_reason = "response symmetry disabled; full response mesh";
    }
    return plan;
}

void DFPT_PW::Impl::init_uniform_basis(const QResponsePlan &plan, ModulePW::PW_Basis_K &basis) const
{
#ifdef __MPI
    basis.initmpi(pw_rho_->poolnproc, pw_rho_->poolrank, pw_rho_->pool_world);
#endif
    std::vector<ModuleBase::Vector3<double>> points;
    for (const KQPair &pair : plan.pairs)
    {
        ModuleBase::Vector3<double> point = pair.k_frac;
        for (int direction = 0; direction < 3; ++direction)
        {
            point[direction] -= std::floor(point[direction] + 0.5);
        }
        points.push_back(point);
    }
    const int nk = static_cast<int>(points.size());
    basis.initgrids(ucell_->lat0, ucell_->latvec, pw_rho_->nx, pw_rho_->ny, pw_rho_->nz);
    ModuleBase::Vector3<double> *const coordinates = points.data();
    basis.initparameters(false, ecutwfc_, nk, coordinates);
    basis.fft_bundle.initfftmode(0);
    basis.setuptransform();
    basis.collect_local_pw();
}

void DFPT_PW::Impl::bind_response_basis(ModulePW::PW_Basis_K *basis)
{
    pw_wfc_ = basis;
    pert_.init(*ucell_, pw_rho_, basis, *sf_);
    std::string density_mixing = mix_type_;
    if (mix_type_ == "v_sc_plain")
    {
        density_mixing = "rho_plain";
    }
    else if (mix_type_ == "v_sc_broyden")
    {
        density_mixing = "rho_broyden";
    }
    rho_.init({1, pw_rho_->nrxx, pw_rho_, basis, ucell_->G, density_mixing, mix_beta_, kerker_a2_, broyden_ndim_});
    phon_.init(*ucell_, pw_rho_, &pert_);
    hamilt_.reset(new DFPT_HamiltShift(*ucell_, pw_rho_, basis, veff_r_, &pert_));
    last_q_ = -1;
    last_ik_ = -1;
}

DFPT_PW::ResponseResult DFPT_PW::Impl::build_response_states(
    int q_idx,
    const QResponsePlan *plan,
    int nbands,
    int nocc,
    const std::vector<int> &plane_wave_counts)
{
    const int nk = pw_wfc_->nks;
    const int npwk = pw_wfc_->npwk_max;
    psi::Psi<std::complex<double>> states(nk, nbands, npwk, plane_wave_counts, true);
    states.zero_out();
    ModuleBase::matrix energies(nk, nbands, true);
    std::vector<std::vector<double>> response_spectra;
    occ_kq_.assign(nk, std::vector<std::vector<std::complex<double>>>());
    eig_kq_.assign(nk, std::vector<double>());
    const double response_threshold = data_.get_lin_conv_thr() * 0.1;
    const double threshold = std::min(1e-10, response_threshold);
    const ModuleBase::Vector3<double> zero;
    const ModuleBase::Vector3<double> q_cart = data_.get_qvec(q_idx) * ucell_->G;
    for (int ik = 0; ik < nk; ++ik)
    {
        hamilt_->set_context(zero, ik);
        hamilt_->set_shift(0.0);
        std::vector<std::vector<std::complex<double>>> occupied;
        std::vector<double> eigenvalues;
        const std::string k_error =
            diagonalize_response(*hamilt_, ucell_->tpiba2, nbands, nocc, threshold, occupied, eigenvalues);
        if (!k_error.empty())
        {
            const std::string reason = "DFPT response failure: stage=nscf leg=k q_index=" + std::to_string(q_idx) +
                                       " k_index=" + std::to_string(ik) + " " + k_error;
            return ResponseResult::failure(reason);
        }
        response_spectra.push_back(eigenvalues);
        const int computed_k = static_cast<int>(eigenvalues.size());
        for (int band = 0; band < computed_k; ++band)
        {
            energies(ik, band) = eigenvalues[band];
            for (int ig = 0; ig < pw_wfc_->npwk[ik]; ++ig)
            {
                states(ik, band, ig) = occupied[band][ig];
            }
        }
        hamilt_->set_context(q_cart, ik);
        hamilt_->set_shift(0.0);
        const std::string kq_error =
            diagonalize_response(*hamilt_, ucell_->tpiba2, nbands, nocc, threshold, occupied, eigenvalues);
        if (!kq_error.empty())
        {
            const std::string reason = "DFPT response failure: stage=nscf leg=kq q_index=" + std::to_string(q_idx) +
                                       " k_index=" + std::to_string(ik) + " " + kq_error;
            return ResponseResult::failure(reason);
        }
        response_spectra.push_back(eigenvalues);
        for (int band = 0; band < nocc; ++band)
        {
            occ_kq_[ik].push_back(occupied[band]);
            eig_kq_[ik].push_back(eigenvalues[band]);
        }
    }
    const std::string error = response_spectrum_error(response_spectra, nocc);
    if (!error.empty())
    {
        const std::string reason =
            "DFPT response failure: stage=spectrum q_index=" + std::to_string(q_idx) + " " + error;
        return ResponseResult::failure(reason);
    }
    gs_psi_ = states;
    if (plan != nullptr)
    {
        wg_.create(nk, nbands, true);
        for (int ik = 0; ik < nk; ++ik)
        {
            const double weight = 2.0 * plan->pairs[ik].orbit_size / plan->full_mesh_size;
            for (int band = 0; band < nocc; ++band)
            {
                wg_(ik, band) = weight;
            }
        }
    }
    eig_ = energies;
    last_q_ = q_idx;
    last_ik_ = -1;
    return ResponseResult::success();
}

int DFPT_PW::Impl::q_source(int q_idx) const
{
    return q_star_plan_.images.empty() ? q_idx : q_star_plan_.images[q_idx].source;
}

DFPT_PW::ResponseResult DFPT_PW::Impl::reconstruct_star_member(int q_idx)
{
    const QStarImage &image = q_star_plan_.images[q_idx];
    const int source = image.source;
    if (source < 0 || source >= q_idx || q_source(source) != source)
    {
        const std::string reason = "Invalid q-star representative for q_index=" + std::to_string(q_idx);
        return ResponseResult::failure(reason);
    }
    const ResponseResult status = require_q_converged(source);
    if (!status.ok)
    {
        return status;
    }
    ModuleBase::ComplexMatrix matrix = data_.get_dynmat_raw(source);
    const int modes = 3 * ucell_->nat;
    if (matrix.nr != modes || matrix.nc != modes)
    {
        const std::string reason = "Missing q-star source matrix at q_index=" + std::to_string(source);
        return ResponseResult::failure(reason);
    }
    reconstruct_q_star_matrix(image, matrix);
    data_.set_dynmat_raw(q_idx, matrix);
    data_.set_dynmat(q_idx, matrix);
    finalize_q_matrix(q_idx);
    const char *kind = image.operation.conjugate ? "antiunitary" : "unitary";
    std::cout << " DFPT q-star q #" << q_idx << " reconstructed from #" << source << " using " << kind << " operation"
              << std::endl;
    return ResponseResult::success();
}

DFPT_PW::ResponseResult DFPT_PW::Impl::run_non_gamma(int q_idx)
{
    ModulePW::PW_Basis_K *const original_basis = pw_wfc_;
    ModulePW::PW_Basis *const original_rho = pw_rho_;
    const psi::Psi<std::complex<double>> original_states = gs_psi_;
    const ModuleBase::matrix original_weights = wg_;
    const ModuleBase::matrix original_energies = eig_;
    const int nbands = gs_psi_.get_nbands();
    const int nocc = occupied_band_count(0);
    // The GS smooth rho sphere is fixed at 4*ecutwfc even if ecutrho is
    // larger. A q-shifted density sphere is not closed in it. Use the
    // complete shared FFT grid for every finite-q response.
    ModulePW::PW_Basis response_rho;
#ifdef __MPI
    response_rho.initmpi(original_rho->poolnproc, original_rho->poolrank, original_rho->pool_world);
#endif
    response_rho.setfullpw(true, 0);
    response_rho.initgrids(ucell_->lat0, ucell_->latvec, original_rho->nx, original_rho->ny, original_rho->nz);
    const double density_cutoff = 4.0 * ecutwfc_;
    response_rho.initparameters(false, density_cutoff);
    response_rho.fft_bundle.initfftmode(0);
    response_rho.setuptransform();
    response_rho.collect_local_pw();
    pw_rho_ = &response_rho;
    // Explicit lists keep their order, basis and supplied quadrature weights.
    ModulePW::PW_Basis_K response_basis;
    ModulePW::PW_Basis_K *basis = original_basis;
    QResponsePlan plan;
    const QResponsePlan *active_plan = nullptr;
    if (!full_kmesh_fractional_.empty())
    {
        plan = make_response_plan(q_idx);
        if (plan.pairs.empty())
        {
            pw_rho_ = original_rho;
            return ResponseResult::failure("missing full uniform response k mesh");
        }
        init_uniform_basis(plan, response_basis);
        basis = &response_basis;
        active_plan = &plan;
        int unitary = 0;
        int antiunitary = 0;
        for (const QModeOp &op : plan.ops)
        {
            unitary += !op.conjugate;
            antiunitary += op.conjugate;
        }
        std::cout << " DFPT response q #" << q_idx << ": " << basis->nks << "/" << plan.full_mesh_size << " k pairs, "
                  << unitary << " unitary operations, " << antiunitary << " antiunitary operations" << std::endl;
        if (!plan.fallback_reason.empty())
        {
            std::cout << " DFPT full response mesh: " << plan.fallback_reason << std::endl;
        }
    }
    bind_response_basis(basis);
    // Psi borrows these counts until the original states have been restored.
    const int *const counts = basis->npwk;
    const int *const end = counts + basis->nks;
    const std::vector<int> plane_wave_counts(counts, end);
    ResponseResult result = build_response_states(q_idx, active_plan, nbands, nocc, plane_wave_counts);
    if (result.ok)
    {
        result = run_prepared_q(q_idx, active_plan);
    }
    // Restore every borrowed ground-state object before the per-q basis expires.
    gs_psi_ = original_states;
    wg_ = original_weights;
    eig_ = original_energies;
    pw_rho_ = original_rho;
    bind_response_basis(original_basis);
    return result;
}
} // namespace ModuleDFPT
