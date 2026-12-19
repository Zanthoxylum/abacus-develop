#include "dfpt_kq_basis.h"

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

void require_fft_input(const ModulePW::PW_Basis &grid, bool valid, const char *message)
{
#ifdef __MPI
    if (grid.pool_world != MPI_COMM_NULL)
    {
        ModuleBase::CommunicationDomain pool;
        pool.initialize(grid.pool_world);
        const int failed = !valid || grid.poolnproc != pool.size() || grid.poolrank != pool.rank();
        const int failures = pool.size() > 1 ? pool.max(failed) : failed;
        valid = failures == 0;
    }
#else
    (void)grid;
#endif
    if (!valid)
    {
        ModuleBase::WARNING_QUIT("DFPT response FFT", message);
    }
}

void require_fft_batch(
    const ModulePW::PW_Basis_K &wfc,
    int bands,
    bool valid,
    const char *message)
{
#ifdef __MPI
    if (wfc.pool_world != MPI_COMM_NULL)
    {
        ModuleBase::CommunicationDomain pool;
        pool.initialize(wfc.pool_world);
        if (pool.size() > 1)
        {
            // Complete both reductions even if this rank already found a bad input.
            const int nk = pool.max(wfc.nks);
            const int nbands = pool.max(bands);
            valid = valid && wfc.nks == nk && bands == nbands;
        }
    }
#endif
    const bool ready = valid && bands > 0;
    require_fft_input(wfc, ready, message);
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
    if (pw_wfc == nullptr || pw_rho == nullptr)
    {
        ModuleBase::timer::end("DFPT_KQ_Basis", "init");
        return;
    }

    pw_wfc_ = pw_wfc;
    pw_rho_ = pw_rho;
    // Both real-space arrays are flattened in (x, y, local z) order.
    const bool gamma = q_cart == ModuleBase::Vector3<double>();
    const int real_points = pw_wfc->nx * pw_wfc->ny * pw_wfc->nplane;
    bool compatible = !pw_wfc->gamma_only && !pw_rho->gamma_only && ik >= 0 && ik < pw_wfc->nks &&
                      pw_wfc->nx == pw_rho->nx && pw_wfc->ny == pw_rho->ny && pw_wfc->nz == pw_rho->nz &&
                      pw_wfc->nplane >= 0 && pw_wfc->startz_current >= 0 &&
                      pw_wfc->startz_current + pw_wfc->nplane <= pw_wfc->nz && pw_wfc->poolnproc == pw_rho->poolnproc &&
                      pw_wfc->poolrank == pw_rho->poolrank && pw_wfc->startz_current == pw_rho->startz_current &&
                      pw_wfc->nplane == pw_rho->nplane && pw_wfc->nrxx == pw_rho->nrxx && pw_wfc->nrxx == real_points &&
                      (gamma || pw_wfc->poolnproc == 1);
#ifdef __MPI
    compatible = compatible && pw_wfc->pool_world == pw_rho->pool_world &&
                 (pw_wfc->poolnproc == 1 || pw_wfc->pool_world != MPI_COMM_NULL);
#endif
    require_fft_input(
        *pw_wfc, compatible,
        "Expected a valid k index, complex bases and matching FFT grids, pools and real-space slabs. "
        "Only Gamma supports distributed response transforms.");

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

void DFPT_KQ_Basis::recip2real(const std::complex<double> *coefficients, std::complex<double> *values) const
{
    if (wfc_k_ >= 0)
    {
        pw_wfc_->recip2real(coefficients, values, wfc_k_);
        return;
    }
    rho_work_.assign(pw_rho_->npw, std::complex<double>());
    for (int i = 0; i < npwk_; ++i)
    {
        rho_work_[ig_rho_[i]] = coefficients[i];
    }
    pw_rho_->recip2real(rho_work_.data(), values);
}

void DFPT_KQ_Basis::real2recip(const std::complex<double> *values, std::complex<double> *coefficients, bool add) const
{
    if (wfc_k_ >= 0)
    {
        pw_wfc_->real2recip(values, coefficients, wfc_k_, add);
        return;
    }
    rho_work_.resize(pw_rho_->npw);
    pw_rho_->real2recip(values, rho_work_.data());
    for (int i = 0; i < npwk_; ++i)
    {
        const std::complex<double> value = rho_work_[ig_rho_[i]];
        coefficients[i] = add ? coefficients[i] + value : value;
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
