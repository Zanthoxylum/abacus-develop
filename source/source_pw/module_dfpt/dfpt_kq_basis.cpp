#include "dfpt_kq_basis.h"
#include "dfpt_pool.h"
#include "dfpt_pw_data.h"

#include "source_base/global_function.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace ModuleDFPT
{

namespace
{
enum FftError
{
    grid_ok,
    missing_pw,
    wrong_pool,
    real_basis,
    wrong_mesh,
    wrong_slab,
    bad_map,
    bad_sphere,
    invalid_k
};

void check_error(const DFPT_Pool &pool, FftError local_error)
{
    const int pool_error = pool.max(local_error);
    if (pool_error != grid_ok)
    {
        const char *messages[] = {"", "Missing wavefunction or charge basis.", "Incompatible FFT pools.",
            "Expected complex FFT bases.", "Incompatible FFT grid dimensions.", "Incompatible real-space FFT slabs.",
            "Invalid or duplicate charge FFT index.", "Invalid or inconsistent k, q, cutoff or reciprocal lattice.",
            "Invalid k index or missing local plane waves."};
        ModuleBase::WARNING_QUIT("DFPT response FFT", messages[pool_error]);
    }
}

bool same_fft_mesh(const ModulePW::PW_Basis &wfc, const ModulePW::PW_Basis &rho)
{
    const bool same_xy = wfc.nx == rho.nx && wfc.ny == rho.ny;
    const bool same_mesh = same_xy && wfc.nz == rho.nz;
    const bool positive_xy = wfc.nx > 0 && wfc.ny > 0;
    const bool positive_xyz = positive_xy && wfc.nz > 0;
    const bool complex_y = wfc.fftny == wfc.ny && rho.fftny == rho.ny;
    if (!same_mesh || !positive_xyz || !complex_y)
    {
        return false;
    }
    // The reverse map and its indices use int. Bound the product before multiplying.
    const long long nxy = static_cast<long long>(wfc.nx) * wfc.ny;
    const bool volume_ok = nxy <= rho.nxyz / rho.nz && nxy * rho.nz == rho.nxyz;
    return volume_ok && wfc.nxyz == rho.nxyz;
}

bool valid_slab(const ModulePW::PW_Basis &grid, int ranks, int rank)
{
    const bool valid_z = grid.startz_current >= 0 && grid.nplane >= 0;
    const bool fits_z = valid_z && grid.nplane <= grid.nz - grid.startz_current;
    if (!fits_z || grid.nrxx != grid.nx * grid.ny * grid.nplane)
    {
        return false;
    }
    if (ranks == 1)
    {
        return true;
    }
    const bool has_slabs = grid.startz && grid.numz;
    return has_slabs && grid.startz[rank] == grid.startz_current && grid.numz[rank] == grid.nplane;
}

FftError grid_error(const ModulePW::PW_Basis_K *wfc, const ModulePW::PW_Basis *rho, const DFPT_Pool &pool)
{
    if (!wfc || !rho)
    {
        return missing_pw;
    }
#ifdef __MPI
    if (wfc->pool_world != rho->pool_world)
    {
        return wrong_pool;
    }
#endif
    const int ranks = pool.size();
    const int rank = pool.rank();
    const bool same_size = wfc->poolnproc == ranks && rho->poolnproc == ranks;
    const bool same_rank = wfc->poolrank == rank && rho->poolrank == rank;
    if (!same_size || !same_rank)
    {
        return wrong_pool;
    }
    if (wfc->gamma_only || rho->gamma_only)
    {
        return real_basis;
    }
    if (!same_fft_mesh(*wfc, *rho))
    {
        return wrong_mesh;
    }
    const int nxy = rho->nx * rho->ny;
    const bool rho_sticks = rho->nst > 0 && rho->nst <= nxy && rho->is2fftixy;
    const bool rho_modes = rho->npw > 0 && rho->ig2isz;
    if (!rho_sticks || !rho_modes)
    {
        return missing_pw;
    }
    const bool same_z = wfc->startz_current == rho->startz_current && wfc->nplane == rho->nplane;
    const bool wfc_ok = valid_slab(*wfc, ranks, rank);
    const bool rho_ok = valid_slab(*rho, ranks, rank);
    const bool slabs_ok = same_z && wfc_ok && rho_ok;
    return slabs_ok ? grid_ok : wrong_slab;
}

// Invert the local stick and harmonic maps without overwriting a previous owner.
bool invert_fft_map(const int *cells, int count, std::vector<int> &local_index)
{
    const int capacity = static_cast<int>(local_index.size());
    if (count > capacity)
    {
        return false;
    }
    for (int i = 0; i < count; ++i)
    {
        const int cell = cells[i];
        if (cell < 0 || cell >= capacity || local_index[cell] >= 0)
        {
            return false;
        }
        local_index[cell] = i;
    }
    return true;
}

void check_k_point(
    const DFPT_Pool &pool,
    const ModulePW::PW_Basis_K &wfc,
    int ik,
    const ModuleBase::Vector3<double> &q,
    const ModuleBase::Matrix3 &g,
    bool map_ok)
{
    const bool in_range = ik >= 0 && ik < wfc.nks;
    const bool has_k = wfc.kvec_c && wfc.npwk;
    const bool valid_k = in_range && has_k;
    const int npw_k = valid_k ? wfc.npwk[ik] : 0;
    const bool valid_width = npw_k > 0 && npw_k <= wfc.npwk_max;
    const bool k_arrays = wfc.gcar && wfc.gk2 && wfc.igl2isz_k && wfc.is2fftixy;
    const bool has_pw = valid_width && k_arrays;
    // The count reduction below needs an identical sphere and Miller order on all ranks.
    const ModuleBase::Vector3<double> k = valid_k ? wfc.kvec_c[ik] : ModuleBase::Vector3<double>();
    const double sphere[] = {static_cast<double>(ik), k.x, k.y, k.z, q.x, q.y, q.z, wfc.gk_ecut, g.e11, g.e12, g.e13,
        g.e21, g.e22, g.e23, g.e31, g.e32, g.e33};
    const int fields = sizeof(sphere) / sizeof(sphere[0]);
    FftError error = map_ok ? grid_ok : bad_map;
    for (const double value : sphere)
    {
        if (!std::isfinite(value))
        {
            error = bad_sphere;
        }
    }
    if (pool.size() > 1)
    {
        double reference[fields] = {};
        if (pool.rank() == 0)
        {
            std::copy_n(sphere, fields, reference);
        }
        pool.sum(reference, fields);
        const double *end = sphere + fields;
        if (!std::equal(sphere, end, reference))
        {
            error = bad_sphere;
        }
    }
    if (wfc.gk_ecut < 0)
    {
        error = bad_sphere;
    }
    if (!has_pw)
    {
        error = invalid_k;
    }
    check_error(pool, error);
}
} // namespace

void check_fft(const ModulePW::PW_Basis &grid, bool local_ok, const char *message)
{
    const DFPT_Pool pool(grid);
    const bool failed = !local_ok;
    if (pool.any(failed))
    {
        ModuleBase::WARNING_QUIT("DFPT response FFT", message);
    }
}

void check_pw_grids(const ModulePW::PW_Basis_K *wfc, const ModulePW::PW_Basis *rho)
{
    // A surviving basis supplies the common communicator if its partner is absent.
    const ModulePW::PW_Basis *grid = wfc ? wfc : rho;
#ifdef __MPI
    const bool has_rho_pool = rho && rho->pool_world != MPI_COMM_NULL;
    const bool has_wfc_pool = wfc && wfc->pool_world != MPI_COMM_NULL;
    if (!has_wfc_pool && has_rho_pool)
    {
        grid = rho;
    }
#endif
    if (!grid)
    {
        ModuleBase::WARNING_QUIT("DFPT response FFT", "Missing wavefunction or charge basis.");
    }
    const DFPT_Pool pool(*grid);
    FftError error = grid_error(wfc, rho, pool);
    if (pool.size() > 1)
    {
        // Even a locally matching pair can disagree with the rest of the pool.
        const int mesh_fields = 4;
        double mesh[mesh_fields] = {};
        if (pool.rank() == 0)
        {
            mesh[0] = grid->nx;
            mesh[1] = grid->ny;
            mesh[2] = grid->nz;
        }
        mesh[3] = grid->nplane;
        pool.sum(mesh, mesh_fields);
        const bool same_mesh = grid->nx == mesh[0] && grid->ny == mesh[1] && grid->nz == mesh[2];
        if (error == grid_ok && !same_mesh)
        {
            error = wrong_mesh;
        }
        if (error == grid_ok && mesh[3] != mesh[2])
        {
            error = wrong_slab;
        }
    }
    check_error(pool, error);
}

void check_fft_batch(const ModulePW::PW_Basis_K &wfc, int nbands)
{
    const DFPT_Pool pool(wfc);
    const int batch_fields = 2;
    double batch[batch_fields] = {};
    if (pool.rank() == 0)
    {
        batch[0] = wfc.nks;
        batch[1] = nbands;
    }
    pool.sum(batch, batch_fields);
    const bool positive = wfc.nks > 0 && nbands > 0;
    const bool same_batch = positive && wfc.nks == batch[0] && nbands == batch[1];
    check_fft(wfc, same_batch, "Inconsistent FFT k-point or band counts.");
}

void check_occ_fft(
    const ModulePW::PW_Basis_K &wfc,
    int nk,
    int nbands,
    int nbasis,
    const ModuleBase::matrix &wg)
{
    check_fft_batch(wfc, nbands);
    const bool psi_ok = nk == wfc.nks && nbasis >= wfc.npwk_max;
    const bool weights_ok = wg.c && wg.nr >= nk && wg.nc >= nbands;
    const bool states_ok = psi_ok && weights_ok;
    check_fft(wfc, states_ok, "Incompatible wavefunctions or occupation weights.");
    const DFPT_Pool pool(wfc);
    const int ranks = pool.size();
    if (ranks == 1)
    {
        return;
    }
    // One reduction per k checks every band, including equal counts with different occupied indices.
    std::vector<double> occ_ranks(nbands);
    double *occ_mask = occ_ranks.data();
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int ib = 0; ib < nbands; ++ib)
        {
            occ_ranks[ib] = dfpt_band_occupied(wg, ik, ib);
        }
        pool.sum(occ_mask, nbands);
        for (const double count : occ_ranks)
        {
            if (count != 0 && count != ranks)
            {
                ModuleBase::WARNING_QUIT("DFPT response FFT", "Inconsistent occupied bands within the FFT pool.");
            }
        }
    }
}

DFPT_KQ_Basis::DFPT_KQ_Basis() {}

DFPT_KQ_Basis::~DFPT_KQ_Basis() {}

void DFPT_KQ_Basis::init(
    const ModulePW::PW_Basis_K *pw_wfc,
    const ModulePW::PW_Basis *pw_rho,
    const ModuleBase::Vector3<double> &q_cart,
    int ik)
{
    ModuleBase::TITLE("DFPT_KQ_Basis", "init");
    ModuleBase::timer::start("DFPT_KQ_Basis", "init");
    clear();
    if (!pw_wfc && !pw_rho)
    {
        ModuleBase::timer::end("DFPT_KQ_Basis", "init");
        return;
    }

    check_pw_grids(pw_wfc, pw_rho);
    // Only local charge sticks need a z lookup. A remote stick has no
    // local charge index, but its wavefunction still enters the k FFT.
    const int nxy = pw_rho->nx * pw_rho->ny;
    const int nz = pw_rho->nz;
    const int local_cells = pw_rho->nst * nz;
    const int absent = -1;
    std::vector<int> rho_stick(nxy, absent);
    std::vector<int> ig_by_isz(local_cells, absent);
    const bool sticks_ok = invert_fft_map(pw_rho->is2fftixy, pw_rho->nst, rho_stick);
    const bool modes_ok = invert_fft_map(pw_rho->ig2isz, pw_rho->npw, ig_by_isz);
    const bool map_ok = sticks_ok && modes_ok;
    const DFPT_Pool pool(*pw_wfc);
    check_k_point(pool, *pw_wfc, ik, q_cart, pw_rho->G, map_ok);
    pw_wfc_ = pw_wfc;
    pw_rho_ = pw_rho;
    const ModuleBase::Vector3<double> k_c = pw_wfc_->kvec_c[ik];
    kplusq_c_ = k_c + q_cart;

    // Gamma is canonicalized before Cartesian conversion. Use the same
    // ordering as the occupied states and the electric-field response.
    const ModuleBase::Vector3<double> gamma_q;
    if (q_cart == gamma_q)
    {
        wfc_k_ = ik;
        const int npwk_k = pw_wfc_->npwk[ik];
        for (int igl = 0; igl < npwk_k; ++igl)
        {
            gcar_.push_back(pw_wfc_->getgcar(ik, igl));
            gk2_.push_back(pw_wfc_->gk2[igl + ik * pw_wfc_->npwk_max]);
            const int isz = pw_wfc_->igl2isz_k[igl + ik * pw_wfc_->npwk_max];
            const int iz = isz % pw_wfc_->nz;
            const int is = isz / pw_wfc_->nz;
            const int ixy = pw_wfc_->is2fftixy[is];
            const int rho_is = rho_stick[ixy];
            const int ig_rho = rho_is < 0 ? absent : ig_by_isz[rho_is * nz + iz];
            ig_rho_.push_back(ig_rho);
        }
        npwk_ = static_cast<int>(gcar_.size());
        ModuleBase::timer::end("DFPT_KQ_Basis", "init");
        return;
    }

    // Enumerate the full FFT box in the same order on every rank. Store coefficients
    // only on the local charge sticks, including the positive Nyquist cell once.
    const bool distributed = pool.size() > 1;
    std::vector<double> owners;
    const char *missing = "Missing charge-grid G in the k+q sphere. Check ecutrho.";
    const double ball_cut2 = pw_wfc_->gk_ecut;
    const int hw_x = static_cast<int>(pw_wfc_->nx / 2) + 1;
    const int hw_y = static_cast<int>(pw_wfc_->ny / 2) + 1;
    const int hw_z = static_cast<int>(pw_wfc_->nz / 2) + 1;
    for (int ix = 0; ix < pw_wfc_->nx; ++ix)
    {
        const int wx = (ix >= hw_x) ? ix - pw_wfc_->nx : ix;
        for (int iy = 0; iy < pw_wfc_->ny; ++iy)
        {
            const int wy = (iy >= hw_y) ? iy - pw_wfc_->ny : iy;
            const int rho_is = rho_stick[ix * pw_wfc_->ny + iy];
            for (int iz = 0; iz < nz; ++iz)
            {
                const int wz = (iz >= hw_z) ? iz - pw_wfc_->nz : iz;
                const ModuleBase::Vector3<double> gcar = ModuleBase::Vector3<double>(wx, wy, wz) * pw_rho->G;
                const ModuleBase::Vector3<double> gpluskq = gcar + kplusq_c_;
                const double gk2 = gpluskq * gpluskq;
                if (gk2 > ball_cut2)
                {
                    continue;
                }
                const int ig = rho_is < 0 ? absent : ig_by_isz[rho_is * nz + iz];
                const bool owns_g = ig >= 0;
                if (distributed)
                {
                    owners.push_back(owns_g);
                }
                else if (!owns_g)
                {
                    ModuleBase::WARNING_QUIT("DFPT_KQ_Basis::init", missing);
                }
                if (!owns_g)
                {
                    continue;
                }
                gcar_.push_back(gcar);
                gk2_.push_back(gk2);
                ig_rho_.push_back(ig);
            }
        }
    }
    if (!owners.empty())
    {
        // One exact zero or one per in-sphere G. Even empty local spheres participate.
        const int sphere_size = static_cast<int>(owners.size());
        double *counts = owners.data();
        pool.sum(counts, sphere_size);
        for (const double count : owners)
        {
            if (count != 1)
            {
                const char *reason = count == 0 ? missing : "Duplicate charge-grid G in the k+q sphere.";
                ModuleBase::WARNING_QUIT("DFPT_KQ_Basis::init", reason);
            }
        }
    }
    npwk_ = static_cast<int>(gcar_.size());
    ModuleBase::timer::end("DFPT_KQ_Basis", "init");
}

void DFPT_KQ_Basis::recip2real(const std::complex<double> *field_g, std::complex<double> *field_r) const
{
    if (wfc_k_ >= 0)
    {
        pw_wfc_->recip2real(field_g, field_r, wfc_k_);
        return;
    }
    const std::complex<double> zero;
    rho_work_.assign(pw_rho_->npw, zero);
    for (int i = 0; i < npwk_; ++i)
    {
        rho_work_[ig_rho_[i]] = field_g[i];
    }
    const std::complex<double> *field_on_rho = rho_work_.data();
    pw_rho_->recip2real(field_on_rho, field_r);
}

void DFPT_KQ_Basis::real2recip(const std::complex<double> *field_r, std::complex<double> *field_g, bool add_to_g) const
{
    if (wfc_k_ >= 0)
    {
        pw_wfc_->real2recip(field_r, field_g, wfc_k_, add_to_g);
        return;
    }
    rho_work_.resize(pw_rho_->npw);
    std::complex<double> *field_on_rho = rho_work_.data();
    pw_rho_->real2recip(field_r, field_on_rho);
    for (int i = 0; i < npwk_; ++i)
    {
        const std::complex<double> field_ig = rho_work_[ig_rho_[i]];
        field_g[i] = add_to_g ? field_g[i] + field_ig : field_ig;
    }
}

void DFPT_KQ_Basis::clear()
{
    ModuleBase::TITLE("DFPT_KQ_Basis", "clear");
    ModuleBase::timer::start("DFPT_KQ_Basis", "clear");
    pw_wfc_ = nullptr;
    pw_rho_ = nullptr;
    wfc_k_ = -1;
    rho_work_.clear();
    kplusq_c_ = ModuleBase::Vector3<double>();
    npwk_ = 0;
    ig_rho_.clear();
    gk2_.clear();
    gcar_.clear();
    ModuleBase::timer::end("DFPT_KQ_Basis", "clear");
}

} // namespace ModuleDFPT
