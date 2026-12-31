#include "dfpt_gs_extract.h"

#include "dfpt_xc_analytic.h"
#include "source_cell/unitcell_data.h"
#include "source_estate/module_charge/charge.h"
#include "source_hamilt/module_xc/xc_functional.h"
#ifdef __LIBXC
#include "source_hamilt/module_xc/libxc_abacus.h"
#endif
#include "source_base/matrix.h"
#include "source_base/parallel_cell.h"
#include "source_base/parallel_comm.h"
#include "source_base/tool_quit.h"

#include <cmath>
#include <sstream>

namespace ModuleDFPT
{

std::vector<double> extract_veff_smooth(const ModuleBase::matrix &veff_smooth, int nrxx)
{
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const bool invalid = nrxx < 0 || veff_smooth.nc != nrxx || (nrxx > 0 && veff_smooth.nr < 1);
    if (world.max(invalid))
    {
        ModuleBase::WARNING_QUIT("ModuleDFPT::extract_veff_smooth", "veff_smooth is not on the rho grid");
    }
    std::vector<double> veff_r(veff_smooth.nc, 0.0);
    for (int ir = 0; ir < veff_smooth.nc; ++ir)
    {
        veff_r[ir] = veff_smooth(0, ir);
    }
    return veff_r;
}

void validate_xc_functional(const UnitCell &ucell)
{
    const int xc_func_type = XC_Functional::get_func_type();
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int lda = 1;
    const int gga = 2;
    const bool unsupported = xc_func_type != lda && xc_func_type != gga;
    if (world.max(unsupported))
    {
        std::stringstream msg;
        msg << "DFPT supports LDA/GGA functionals only; the ground-state functional '" << ucell.atoms[0].ncpp.xc_func
            << "' (func_type " << xc_func_type << ") needs response channels that are not implemented";
        ModuleBase::WARNING_QUIT("ModuleDFPT::validate_xc_functional", msg.str());
    }
}

std::unique_ptr<XC_First_Order> build_xc_kernel(const Charge &charge, const ModulePW::PW_Basis &rho_basis)
{
#ifdef __LIBXC
    // Public XC uses POOL_WORLD. Establish the single production pool before
    // dereferencing local charge arrays or entering any PW collective.
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const bool same_grid = charge.rhopw == &rho_basis && charge.nrxx == rho_basis.nrxx;
    const bool missing_valence = charge.nrxx > 0 && (!charge.rho || !charge.rho[0]);
    bool invalid = !same_grid || missing_valence || charge.nrxx < 0 || charge.nspin != 1;
#ifdef __MPI
    const bool same_pool = rho_basis.pool_world != MPI_COMM_NULL && rho_basis.pool_world == POOL_WORLD;
    invalid = invalid || !same_pool || rho_basis.poolnproc != world.size() || rho_basis.poolrank != world.rank();
#endif
    if (world.max(invalid))
    {
        return nullptr;
    }
    const bool has_core = charge.rho_core != nullptr;
    std::vector<double> rho0_r(rho_basis.nrxx, 0.0);
    for (int ir = 0; ir < rho_basis.nrxx; ++ir)
    {
        rho0_r[ir] = charge.rho[0][ir] + (has_core ? charge.rho_core[ir] : 0.0);
    }
    // Match the ground-state functional, including signed component weights.
    const std::vector<int> xc_func_id = XC_Functional::get_func_id();
    const int func_type = XC_Functional::get_func_type();
    const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
    const double hse_omega = XC_Functional::get_hse_omega();
    const std::vector<std::vector<double>> xc_ext_params =
        XC_Functional_Libxc::ext_params_for(xc_func_id, hybrid_alpha, hse_omega);
    std::vector<double> xc_weights(xc_func_id.size(), 1.0);
    for (size_t i = 0; i < xc_func_id.size(); ++i)
    {
        xc_weights[i] = XC_Functional::get_weight(xc_func_id[i]);
    }
    return make_xc_kernel(xc_func_id, func_type, rho0_r, rho_basis, xc_ext_params, xc_weights);
#else
    (void)charge;
    (void)rho_basis;
    return nullptr;
#endif
}

std::vector<double> build_nlcc_vxc(
    const UnitCell &ucell,
    const Charge &charge,
    ModulePW::PW_Basis &rho_basis,
    int gga_grad)
{
    bool nlcc_any = false;
    for (int it = 0; it < ucell.ntype; ++it)
    {
        if (ucell.atoms[it].ncpp.nlcc)
        {
            nlcc_any = true;
            break;
        }
    }
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int need_vxc = world.sum(nlcc_any);
    if (need_vxc != 0 && need_vxc != world.size())
    {
        ModuleBase::WARNING_QUIT(
            "ModuleDFPT::build_nlcc_vxc", "the nonlinear core correction flag differs between processes");
    }
    if (!need_vxc)
    {
        return {};
    }
    const bool missing_core = rho_basis.nrxx > 0 && !charge.rho_core;
    if (world.max(missing_core))
    {
        return {};
    }
    const int nspin = 1;
    const bool domag = false;
    const bool domag_z = false;
    const double hybrid_alpha = XC_Functional::get_hybrid_alpha();
    const double hse_omega = XC_Functional::get_hse_omega();
    const std::tuple<double, double, ModuleBase::matrix> etxc_vtxc_v =
        XC_Functional::v_xc(rho_basis.nrxx, &charge, &ucell, nspin, domag, domag_z, gga_grad, hybrid_alpha, hse_omega);
    const ModuleBase::matrix &v_xc_mat = std::get<2>(etxc_vtxc_v);
    const int nrxx = rho_basis.nrxx;
    bool invalid = v_xc_mat.nc != nrxx || (nrxx > 0 && v_xc_mat.nr < 1);
    std::vector<double> vxc_r(nrxx);
    for (int ir = 0; ir < nrxx && !invalid; ++ir)
    {
        vxc_r[ir] = v_xc_mat(0, ir);
        invalid = !std::isfinite(vxc_r[ir]);
    }
    if (world.max(invalid))
    {
        return {};
    }
    return vxc_r;
}

} // namespace ModuleDFPT
