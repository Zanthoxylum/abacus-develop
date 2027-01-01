#ifndef DFPT_HAMILT_SHIFT_H
#define DFPT_HAMILT_SHIFT_H

#include "dfpt_kq_basis.h"
#include "dfpt_pool.h"
#include "dfpt_stern.h"
#include "source_base/vector3.h"

#include <complex>
#include <vector>

namespace ModulePW
{
class PW_Basis;
class PW_Basis_K;
} // namespace ModulePW

class UnitCell;

namespace ModuleDFPT
{

class DFPT_Pert;

/**
 * @brief Production adapter of the shifted Sternheimer operator (C7).
 *
 * Applies y = (H(k+q) - eps_n) x on the k+q plane-wave basis, with the
 * ground-state Hamiltonian assembled from module_dfpt primitives instead
 * of the GS operator chain (which is index-bound to the GS k list):
 *   - kinetic        tpiba^2 |G+k+q|^2 (diagonal, DFPT_KQ_Basis)
 *   - local V_eff    FFT convolution with the real-space effective
 *                    potential injected by the esolver after the GS SCF
 *                    (veff_smooth row, shared FFT grid)
 *   - nonlocal V_nl  separable projectors from DFPT_Pert::build_vkb at
 *                    the k+q center, cached per (k,q) context
 *   - shift          -eps_n fixed before each solve
 * The phase-free convolution follows the response basis. At Gamma the
 * coefficient order is that of the ground-state wavefunctions at k.
 */
class DFPT_HamiltShift : public DFPT_Stern::LinearOperator
{
  public:
    DFPT_HamiltShift(
        const UnitCell &ucell,
        ModulePW::PW_Basis *pw_rho,
        ModulePW::PW_Basis_K *pw_wfc,
        const std::vector<double> &veff_r,
        const DFPT_Pert *pert);
    ~DFPT_HamiltShift();

    DFPT_HamiltShift(const DFPT_HamiltShift &) = delete;
    DFPT_HamiltShift &operator=(const DFPT_HamiltShift &) = delete;

    /// Fix the (k, q) context and cache the k+q projector set; the
    /// eigenvalue shift (Ry) is set per solve through set_shift.
    void set_context(const ModuleBase::Vector3<double> &q_cart, int k_idx);
    /// For NSCF, return the PW count over the pool, or zero with no bound basis.
    int try_context(const ModuleBase::Vector3<double> &q_cart, int k_idx);
    DFPT_Pool pw_pool() const override;
    void set_shift(double shift);
    int dimension() const override;

    /// the k+q basis cached by the last set_context (the nscf path
    /// reads it for the kinetic preconditioner)
    const DFPT_KQ_Basis &basis() const { return kq_; }

    void apply(const std::complex<double> *psi_g, std::complex<double> *hpsi_g) const override;

    /// Local contribution to <x|T + Vnl|x>, excluding the local potential.
    /// Sum once over the wavefunction pool to obtain the energy in Ry.
    double debug_t_vnl(const std::vector<std::complex<double>> &x) const;

    /// Local contribution to <x|V|x> in the active k+q basis.
    double debug_v_wfc(const std::vector<std::complex<double>> &psi_g) const;

  private:
    const UnitCell *ucell_ = nullptr;
    ModulePW::PW_Basis *pw_rho_ = nullptr;
    ModulePW::PW_Basis_K *pw_wfc_ = nullptr;
    const DFPT_Pert *pert_ = nullptr;
    std::vector<double> veff_r_;
    double tpiba2_ = 0.0;
    int nrxx_ = 0;

    DFPT_KQ_Basis kq_;
    double shift_ = 0.0;

    ///< projector bookkeeping per type (mu -> (beta index, m channel))
    std::vector<std::vector<int>> mu_ib_;
    std::vector<std::vector<int>> mu_m_;
    ///< cached beta projectors per atom on the k+q list
    std::vector<std::vector<std::vector<std::complex<double>>>> vkb_cache_;

    ///< apply-time scratch (apply is const)
    mutable std::vector<std::complex<double>> psi_work_r_;
    mutable std::vector<std::complex<double>> becp_;
    mutable std::vector<std::complex<double>> dbecp_;

    void add_local_v(const std::complex<double> *psi_g, std::complex<double> *hpsi_g) const;
};

} // namespace ModuleDFPT

#endif // DFPT_HAMILT_SHIFT_H
