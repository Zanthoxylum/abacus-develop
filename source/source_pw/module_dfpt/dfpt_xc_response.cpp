#include "dfpt_xc_response.h"

#include "dfpt_pool.h"

#include <array>
#include <cmath>
#include <cstddef>

namespace ModuleDFPT
{
namespace
{
const int lda = 1;
const int gga = 2;
const int ncart = 3;
} // namespace

bool valid_xc_grid(const ModulePW::PW_Basis &basis)
{
    const DFPT_Pool pool(basis);
    const int rank = pool.rank();
    const int ranks = pool.size();
    if (basis.poolrank != rank || basis.poolnproc != ranks)
    {
        return false;
    }
    if (basis.nx <= 0 || basis.ny <= 0 || basis.nz <= 0 || basis.nplane < 0)
    {
        return false;
    }
    const long long plane = static_cast<long long>(basis.nx) * basis.ny;
    const bool fits_z = basis.startz_current >= 0 && basis.nplane <= basis.nz - basis.startz_current;
    if (!fits_z || plane != basis.nxy || plane * basis.nplane != basis.nrxx)
    {
        return false;
    }
    const bool has_slabs = basis.startz && basis.numz;
    return has_slabs && basis.startz[rank] == basis.startz_current && basis.numz[rank] == basis.nplane;
}

bool finite_xc_field(const std::vector<std::complex<double>> &field)
{
    for (const std::complex<double> &amplitude : field)
    {
        if (!std::isfinite(amplitude.real()) || !std::isfinite(amplitude.imag()))
        {
            return false;
        }
    }
    return true;
}

bool valid_xc_kernel(const XC_First_Order &xc_kernel, const ModulePW::PW_Basis &response_basis)
{
    if (xc_kernel.ground_basis == nullptr)
    {
        return false;
    }
    // PW_Basis orders each slab by (ix * ny + iy) * nplane + iz_local.
    // The reciprocal support and its ordering can differ at finite q.
    const ModulePW::PW_Basis &ground = *xc_kernel.ground_basis;
#ifdef __MPI
    if (ground.pool_world != response_basis.pool_world)
    {
        return false;
    }
#endif
    const bool same_rank = ground.poolrank == response_basis.poolrank && ground.poolnproc == response_basis.poolnproc;
    const bool same_cell = ground.lat0 == response_basis.lat0 && ground.latvec == response_basis.latvec;
    const bool same_grid =
        ground.nx == response_basis.nx && ground.ny == response_basis.ny && ground.nz == response_basis.nz;
    const bool same_slab = ground.startz_current == response_basis.startz_current &&
                           ground.nplane == response_basis.nplane && ground.nrxx == response_basis.nrxx;
    if (!same_rank || !same_cell || !same_grid || !same_slab)
    {
        return false;
    }
    if (!valid_xc_grid(response_basis))
    {
        return false;
    }
    const std::size_t nrxx = ground.nrxx;
    if (xc_kernel.k_rr.size() != nrxx)
    {
        return false;
    }
    if (xc_kernel.func_type == lda)
    {
        return true;
    }
    if (xc_kernel.func_type != gga || xc_kernel.grho_r.size() != ncart)
    {
        return false;
    }
    const bool missing_g = response_basis.npw <= 0 || !response_basis.gcar;
    if (response_basis.gamma_only || missing_g || response_basis.npwtot <= 0)
    {
        return false;
    }
    for (const std::vector<double> &grad_axis : xc_kernel.grho_r)
    {
        if (grad_axis.size() != nrxx)
        {
            return false;
        }
    }
    return xc_kernel.k_sr.size() == nrxx && xc_kernel.k_ss.size() == nrxx && xc_kernel.k_s.size() == nrxx;
}

namespace
{
void gga_potential(
    const XC_First_Order &xc_kernel,
    const ModulePW::PW_Basis &response_basis,
    const ModuleBase::Vector3<double> &q_cart,
    const std::vector<std::complex<double>> &drho_r,
    std::vector<std::complex<double>> &dvxc_r)
{
    const int nrxx = response_basis.nrxx;
    // Both derivatives act on the Bloch field with K = (G + q) * 2 pi / lat0 in bohr^-1.
    const int npw = response_basis.npw;
    std::vector<std::complex<double>> drho_g(npw);
    std::vector<std::complex<double>> grad_g(npw);
    std::array<std::vector<std::complex<double>>, ncart> grad_drho;
    const std::complex<double> *drho_real = drho_r.data();
    std::complex<double> *drho_recip = drho_g.data();
    response_basis.real2recip(drho_real, drho_recip);
    for (int axis = 0; axis < ncart; ++axis)
    {
        for (int ig = 0; ig < npw; ++ig)
        {
            const double gq_axis = response_basis.tpiba * (response_basis.gcar[ig][axis] + q_cart[axis]);
            grad_g[ig] = std::complex<double>(0.0, gq_axis) * drho_g[ig];
        }
        grad_drho[axis].resize(nrxx);
        const std::complex<double> *grad_recip = grad_g.data();
        std::complex<double> *grad_real = grad_drho[axis].data();
        response_basis.recip2real(grad_recip, grad_real);
    }

    std::vector<std::complex<double>> grad_coeff(nrxx);
    for (int ir = 0; ir < nrxx; ++ir)
    {
        std::complex<double> grad_dot{};
        for (int axis = 0; axis < ncart; ++axis)
        {
            grad_dot += xc_kernel.grho_r[axis][ir] * grad_drho[axis][ir];
        }
        dvxc_r[ir] = xc_kernel.k_rr[ir] * drho_r[ir] + xc_kernel.k_sr[ir] * grad_dot;
        grad_coeff[ir] = xc_kernel.k_sr[ir] * drho_r[ir] + xc_kernel.k_ss[ir] * grad_dot;
    }

    // Subtract the q-shifted divergence of the GGA flux.
    std::vector<std::complex<double>> flux_r(nrxx);
    std::vector<std::complex<double>> flux_g(npw);
    std::vector<std::complex<double>> div_g(npw);
    for (int axis = 0; axis < ncart; ++axis)
    {
        for (int ir = 0; ir < nrxx; ++ir)
        {
            flux_r[ir] = grad_coeff[ir] * xc_kernel.grho_r[axis][ir] + xc_kernel.k_s[ir] * grad_drho[axis][ir];
        }
        const std::complex<double> *flux_real = flux_r.data();
        std::complex<double> *flux_recip = flux_g.data();
        response_basis.real2recip(flux_real, flux_recip);
        for (int ig = 0; ig < npw; ++ig)
        {
            const double gq_axis = response_basis.tpiba * (response_basis.gcar[ig][axis] + q_cart[axis]);
            div_g[ig] += std::complex<double>(0.0, gq_axis) * flux_g[ig];
        }
    }
    // All three flux components have been transformed. Reuse the slab for the divergence.
    std::vector<std::complex<double>> div_r;
    div_r.swap(flux_r);
    const std::complex<double> *div_recip = div_g.data();
    std::complex<double> *div_real = div_r.data();
    response_basis.recip2real(div_recip, div_real);
    for (int ir = 0; ir < nrxx; ++ir)
    {
        dvxc_r[ir] -= div_r[ir];
    }
}
} // namespace

bool compute_dvxc(
    const XC_First_Order &xc_kernel,
    const ModulePW::PW_Basis &response_basis,
    const ModuleBase::Vector3<double> &q_cart,
    const std::vector<std::complex<double>> &drho_r,
    std::vector<std::complex<double>> &dvxc_r)
{
    const DFPT_Pool pool(response_basis);
    const bool sizes_ok = drho_r.size() == xc_kernel.k_rr.size() && dvxc_r.size() == drho_r.size();
    const bool usable = sizes_ok && &drho_r != &dvxc_r && valid_xc_kernel(xc_kernel, response_basis);
    const bool finite_q = std::isfinite(q_cart.x) && std::isfinite(q_cart.y) && std::isfinite(q_cart.z);
    // A valid LDA shard must not return while its peers start GGA transforms.
    enum
    {
        invalid,
        gga_ranks,
        checks
    };
    int counts[checks] = {};
    counts[invalid] = !usable || !finite_q || !finite_xc_field(drho_r);
    counts[gga_ranks] = xc_kernel.func_type == gga;
    pool.sum(counts, checks);
    const bool mixed = counts[gga_ranks] != 0 && counts[gga_ranks] != pool.size();
    if (counts[invalid] || mixed)
    {
        return false;
    }
    const int nrxx = response_basis.nrxx;
    std::vector<std::complex<double>> potential(nrxx);
    if (xc_kernel.func_type == lda)
    {
        for (int ir = 0; ir < nrxx; ++ir)
        {
            potential[ir] = xc_kernel.k_rr[ir] * drho_r[ir];
        }
    }
    else
    {
        gga_potential(xc_kernel, response_basis, q_cart, drho_r, potential);
    }
    const bool failed = !finite_xc_field(potential);
    if (pool.any(failed))
    {
        return false;
    }
    dvxc_r.swap(potential);
    return true;
}

} // namespace ModuleDFPT
