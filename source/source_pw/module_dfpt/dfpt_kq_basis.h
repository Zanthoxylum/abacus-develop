#ifndef DFPT_KQ_BASIS_H
#define DFPT_KQ_BASIS_H

#include "source_base/vector3.h"

#include <complex>
#include <vector>

namespace ModulePW
{
class PW_Basis;
class PW_Basis_K;
} // namespace ModulePW

namespace ModuleDFPT
{

/// Reject a bad local FFT input on every rank before any rank enters the transform.
void require_fft_input(const ModulePW::PW_Basis &grid, bool valid, const char *message);

/// All ranks must enter the same k and band loops, even with an empty real-space slab.
void require_fft_batch(
    const ModulePW::PW_Basis_K &wfc,
    int bands,
    bool valid,
    const char *message);

/**
 * @brief Local plane waves of a first-order response at k+q.
 *
 * At Gamma the response uses the exact ground-state order and the k-indexed
 * wavefunction FFT. Charge and wavefunction sticks may have different owners.
 * At finite q the shifted sphere is enumerated on the shared grid and its
 * coefficients are mapped through charge FFT cells on a single rank.
 * Both complex bases must have identical real-space slabs.
 */
class DFPT_KQ_Basis
{
  public:
    DFPT_KQ_Basis();
    ~DFPT_KQ_Basis();

    /**
     * @brief Enumerate the local (per-processor) k+q plane-wave basis.
     * @param pw_wfc ground-state k-dependent plane-wave basis (complex)
     * @param pw_rho ground-state charge-density plane-wave basis
     * @param q_cart perturbation wavevector in Cartesian coordinates
     * @param ik index of the ground-state k point
     */
    void init(
        const ModulePW::PW_Basis_K *pw_wfc,
        const ModulePW::PW_Basis *pw_rho,
        const ModuleBase::Vector3<double> &q_cart,
        int ik);

    void clear();

    /// Transform the periodic part between the local k+q list and the shared real-space slab.
    void recip2real(const std::complex<double> *coefficients, std::complex<double> *values) const;
    void real2recip(const std::complex<double> *values, std::complex<double> *coefficients, bool add) const;

    bool is_valid() const { return pw_wfc_ != nullptr; }
    ///< number of k+q plane waves on this processor
    int get_npwk() const { return npwk_; }
    ///< index of the G vector in the charge-density basis (-1 if the shared
    ///< FFT cell position carries no local rho-grid G)
    int get_ig_rho(int igl) const { return ig_rho_[igl]; }
    ///< G in Cartesian coordinates
    ModuleBase::Vector3<double> get_gcar(int igl) const { return gcar_[igl]; }
    ///< G + (k+q) in Cartesian coordinates
    ModuleBase::Vector3<double> get_gpluskq(int igl) const { return gcar_[igl] + kplusq_c_; }
    ///< |G + (k+q)|^2 in units of 1/lat0^2
    double get_gk2(int igl) const { return gk2_[igl]; }
    ///< k+q wavevector in Cartesian coordinates
    ModuleBase::Vector3<double> get_kplusq() const { return kplusq_c_; }
    const std::vector<double> &get_gk2_all() const { return gk2_; }
    const std::vector<ModuleBase::Vector3<double>> &get_gcar_all() const { return gcar_; }

  private:
    const ModulePW::PW_Basis_K *pw_wfc_ = nullptr; ///< ground-state k-basis
    const ModulePW::PW_Basis *pw_rho_ = nullptr;
    int wfc_k_ = -1; ///< nonnegative only when the response uses the ground-state order
    mutable std::vector<std::complex<double>> rho_work_; ///< single-rank shifted sphere only
    ModuleBase::Vector3<double> kplusq_c_;               ///< k+q in Cartesian coordinates
    int npwk_ = 0;                                       ///< number of k+q plane waves
    std::vector<int> ig_rho_;                            ///< k+q index -> charge-grid G index
    std::vector<double> gk2_;                            ///< |G + (k+q)|^2
    std::vector<ModuleBase::Vector3<double>> gcar_;      ///< G in Cartesian coordinates
};

} // namespace ModuleDFPT

#endif // DFPT_KQ_BASIS_H
