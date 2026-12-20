#include "dfpt_kq_basis.h"
#include "dfpt_pw_data.h"

#include "source_base/global_function.h"
#include "source_base/parallel_cell.h"
#include "source_base/timer.h"
#include "source_base/tool_quit.h"
#include "source_base/tool_title.h"
#include "source_basis/module_pw/pw_basis.h"
#include "source_basis/module_pw/pw_basis_k.h"

#include <cstdlib>
#include <string>

namespace ModuleDFPT
{

namespace
{
// Serial PW tests in an MPI build link to the configured base library.
// Only the MPI implementation may construct or query a communication domain.
#ifdef __MPI
ModuleBase::CommunicationDomain fft_pool(const ModulePW::PW_Basis &grid)
{
    ModuleBase::CommunicationDomain pool;
    pool.initialize(grid.pool_world);
    return pool;
}
#endif

int fft_error(const ModulePW::PW_Basis *grid, int local_error)
{
#ifdef __MPI
    if (grid)
    {
        const ModuleBase::CommunicationDomain pool = fft_pool(*grid);
        if (pool.size() > 1)
        {
            return pool.max(local_error);
        }
    }
#else
    (void)grid;
#endif
    return local_error;
}

enum GridError
{
    grid_ok,
    missing_pw,
    wrong_pool,
    real_basis,
    wrong_mesh,
    wrong_slab
};

GridError grid_error(const ModulePW::PW_Basis_K *wfc, const ModulePW::PW_Basis *rho)
{
    if (!wfc || !rho)
    {
        return missing_pw;
    }
#ifdef __MPI
    const ModuleBase::CommunicationDomain pool = fft_pool(*wfc);
    const int ranks = pool.size();
    const int rank = pool.rank();
    if (wfc->pool_world != rho->pool_world)
    {
        return wrong_pool;
    }
#else
    constexpr int ranks = 1;
    constexpr int rank = 0;
#endif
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
    const bool same_xy = wfc->nx == rho->nx && wfc->ny == rho->ny;
    const bool same_mesh = same_xy && wfc->nz == rho->nz;
    const bool positive_xy = wfc->nx > 0 && wfc->ny > 0;
    const bool positive_xyz = positive_xy && wfc->nz > 0;
    if (!same_mesh || !positive_xyz)
    {
        return wrong_mesh;
    }
    // The reverse map and its indices use int. Bound the product before multiplying.
    const long long nxy = static_cast<long long>(wfc->nx) * wfc->ny;
    const bool volume_ok = nxy <= rho->nxyz / rho->nz && nxy * rho->nz == rho->nxyz;
    if (!volume_ok || wfc->nxyz != rho->nxyz)
    {
        return wrong_mesh;
    }
    const bool same_z = wfc->startz_current == rho->startz_current && wfc->nplane == rho->nplane;
    const bool valid_z = rho->startz_current >= 0 && rho->nplane >= 0;
    const bool fits_z = valid_z && rho->nplane <= rho->nz - rho->startz_current;
    if (!same_z || !fits_z)
    {
        return wrong_slab;
    }
    const bool slab_ok = wfc->nrxx == rho->nrxx && rho->nrxx == nxy * rho->nplane;
    return slab_ok ? grid_ok : wrong_slab;
}

void check_k_point(const ModulePW::PW_Basis_K &wfc, int ik)
{
    const bool in_range = ik >= 0 && ik < wfc.nks;
    const bool has_k = wfc.kvec_c && wfc.npwk;
    const bool valid_k = in_range && has_k;
    const int npw_k = valid_k ? wfc.npwk[ik] : 0;
    const bool has_pw = npw_k > 0 && npw_k <= wfc.npwk_max;
    check_fft(wfc, has_pw, "Invalid k index or missing local plane waves.");
#ifdef __MPI
    const ModuleBase::CommunicationDomain pool = fft_pool(wfc);
    if (pool.size() > 1)
    {
        // Only rank zero contributes. Share its index and k without rounding a sum of momenta.
        constexpr int k_fields = 4;
        double ref_k[k_fields] = {};
        const ModuleBase::Vector3<double> &k = wfc.kvec_c[ik];
        if (pool.rank() == 0)
        {
            ref_k[0] = ik;
            ref_k[1] = k.x;
            ref_k[2] = k.y;
            ref_k[3] = k.z;
        }
        pool.sum(ref_k, k_fields);
        const ModuleBase::Vector3<double> pool_k(ref_k[1], ref_k[2], ref_k[3]);
        const bool same_k = ik == ref_k[0] && k == pool_k;
        check_fft(wfc, same_k, "Inconsistent k-point order within the FFT pool.");
    }
#endif
}
} // namespace

void check_fft(const ModulePW::PW_Basis &grid, bool local_ok, const char *message)
{
    const int failed = !local_ok;
    const int pool_error = fft_error(&grid, failed);
    if (pool_error)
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
    const int local_error = grid_error(wfc, rho);
    const int pool_error = fft_error(grid, local_error);
    if (pool_error != grid_ok)
    {
        const char *messages[] = {"", "Missing wavefunction or charge basis.", "Incompatible FFT pools.",
            "Expected complex FFT bases.", "Incompatible FFT grid dimensions.", "Incompatible real-space FFT slabs."};
        ModuleBase::WARNING_QUIT("DFPT response FFT", messages[pool_error]);
    }
}

void check_fft_batch(const ModulePW::PW_Basis_K &wfc, int nbands)
{
    bool same_batch = wfc.nks > 0 && nbands > 0;
#ifdef __MPI
    const ModuleBase::CommunicationDomain pool = fft_pool(wfc);
    if (pool.size() > 1)
    {
        const int pool_nk = pool.max(wfc.nks);
        const int pool_bands = pool.max(nbands);
        const bool same_counts = wfc.nks == pool_nk && nbands == pool_bands;
        same_batch = same_batch && same_counts;
    }
#endif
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
    const bool weights_ok = wg.nr >= nk && wg.nc >= nbands;
    const bool states_ok = psi_ok && weights_ok;
    check_fft(wfc, states_ok, "Incompatible wavefunctions or occupation weights.");
#ifdef __MPI
    const ModuleBase::CommunicationDomain pool = fft_pool(wfc);
    const int ranks = pool.size();
    if (ranks == 1)
    {
        return;
    }
    // One reduction per k checks every band, including equal counts with different occupied indices.
    std::vector<int> occ_ranks(nbands);
    int *occ_mask = occ_ranks.data();
    for (int ik = 0; ik < nk; ++ik)
    {
        for (int ib = 0; ib < nbands; ++ib)
        {
            occ_ranks[ib] = dfpt_band_occupied(wg, ik, ib);
        }
        pool.sum(occ_mask, nbands);
        for (const int count : occ_ranks)
        {
            if (count != 0 && count != ranks)
            {
                ModuleBase::WARNING_QUIT("DFPT response FFT", "Inconsistent occupied bands within the FFT pool.");
            }
        }
    }
#endif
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
    check_k_point(*pw_wfc, ik);
    const ModuleBase::Vector3<double> gamma_q;
    const bool gamma = q_cart == gamma_q;
    const bool supported = gamma || pw_wfc->poolnproc == 1;
    check_fft(*pw_wfc, supported, "Only Gamma supports distributed response transforms.");
    pw_wfc_ = pw_wfc;
    pw_rho_ = pw_rho;
    const ModuleBase::Vector3<double> k_c = pw_wfc_->kvec_c[ik];
    kplusq_c_ = k_c + q_cart;

    // rho-grid reverse map of the shared FFT cell, used to attach the
    // charge-basis index of every enumerated k+q plane wave
    std::vector<int> ig_of_cell(pw_rho->nxyz, -1);
    for (int ig = 0; ig < pw_rho->npw; ++ig)
    {
        const int isz = pw_rho->ig2isz[ig];
        const int iz = isz % pw_rho->nz;
        const int is = isz / pw_rho->nz;
        const int ixy = pw_rho->is2fftixy[is];
        const int ix = ixy / pw_rho->fftny;
        const int iy = ixy % pw_rho->fftny;
        ig_of_cell[(ix * pw_rho->ny + iy) * pw_rho->nz + iz] = ig;
    }

    // Gamma is canonicalized before Cartesian conversion. Use the same
    // ordering as the occupied states and the electric-field response.
    if (gamma)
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
            const int ix = ixy / pw_wfc_->fftny;
            const int iy = ixy % pw_wfc_->fftny;
            const int cell = ((ix * pw_wfc_->ny) + iy) * pw_wfc_->nz + iz;
            ig_rho_.push_back(ig_of_cell[cell]);
        }
        npwk_ = static_cast<int>(gcar_.size());
        ModuleBase::timer::end("DFPT_KQ_Basis", "init");
        return;
    }

    // single-source enumeration over the full shared FFT cell: every integer
    // G with |G + (k+q)|^2 <= gk_ecut is a member of the k+q ball, and each
    // is carried by exactly one FFT cell (the half-space wrap makes the
    // cell-to-G map bijective), so scanning the whole cell space counts the
    // ball exactly -- no dependence on the ball layout of either
    // ground-state grid. A member whose cell carries no local charge-grid G
    // would break the veff convolution (kq2rho = -1); with ecutrho >= 4
    // ecutwfc and q inside the first Brillouin zone the charge ball has
    // twice the radius and carries every member, and the orphan counter
    // turns any violation into an explicit quit instead of a silent
    // coefficient zeroing.
    int orphan = 0;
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
            for (int iz = 0; iz < pw_wfc_->nz; ++iz)
            {
                const int wz = (iz >= hw_z) ? iz - pw_wfc_->nz : iz;
                const ModuleBase::Vector3<double> gcar = ModuleBase::Vector3<double>(wx, wy, wz) * pw_rho->G;
                const ModuleBase::Vector3<double> gpluskq = gcar + kplusq_c_;
                const double gk2 = gpluskq * gpluskq;
                if (gk2 > ball_cut2)
                {
                    continue;
                }
                const int ig = ig_of_cell[(ix * pw_wfc_->ny + iy) * pw_wfc_->nz + iz];
                if (ig < 0)
                {
                    ++orphan;
                    continue;
                }
                gcar_.push_back(gcar);
                gk2_.push_back(gk2);
                ig_rho_.push_back(ig);
            }
        }
    }
    if (orphan > 0)
    {
        ModuleBase::WARNING_QUIT(
            "DFPT_KQ_Basis::init", "the k+q ball contains " + std::to_string(orphan) +
                                       " plane waves whose FFT cell carries no charge-grid G; "
                                       "increase ecutrho (>= 4 x ecutwfc covers any q inside the "
                                       "first Brillouin zone).");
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
