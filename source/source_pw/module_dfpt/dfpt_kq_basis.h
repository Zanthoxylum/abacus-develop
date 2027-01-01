#ifndef DFPT_KQ_BASIS_H
#define DFPT_KQ_BASIS_H

#include "source_base/matrix.h"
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

/// Check a local prerequisite collectively before entering a response FFT.
void check_fft(const ModulePW::PW_Basis &grid, bool local_ok, const char *message);

/// The session establishes one common PW pool before this check. At least one
/// basis on each rank must retain that handle to report a missing partner.
/// Real-space slabs must coincide, while G sticks may have different owners.
void check_pw_grids(const ModulePW::PW_Basis_K *wfc, const ModulePW::PW_Basis *rho);

/// All ranks must execute the same k and band loops, including empty real-space slabs.
void check_fft_batch(const ModulePW::PW_Basis_K &wfc, int nbands);
void check_occ_fft(
    const ModulePW::PW_Basis_K &wfc,
    int nk,
    int nbands,
    int nbasis,
    const ModuleBase::matrix &wg);

/**
 * @brief Local plane waves of a first-order response at k+q.
 *
 * At Gamma the response uses the exact ground-state order and the k-indexed
 * wavefunction FFT. Charge and wavefunction sticks may have different owners.
 * At finite q the shifted sphere is enumerated on the shared grid and its
 * coefficients follow the unique owner of each charge FFT cell.
 * A rank without shifted waves still participates in both transforms.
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
    void recip2real(const std::complex<double> *field_g, std::complex<double> *field_r) const;
    void real2recip(const std::complex<double> *field_r, std::complex<double> *field_g, bool add_to_g) const;

    /// A borrowed outgoing basis must still refer to the caller's FFT grids.
    bool on_grids(const ModulePW::PW_Basis_K *wfc, const ModulePW::PW_Basis *rho) const
    {
        return pw_wfc_ && pw_rho_ && pw_wfc_ == wfc && pw_rho_ == rho;
    }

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
    mutable std::vector<std::complex<double>> rho_work_; ///< local charge harmonics at finite q
    ModuleBase::Vector3<double> kplusq_c_;               ///< k+q in Cartesian coordinates
    int npwk_ = 0;                                       ///< number of k+q plane waves
    std::vector<int> ig_rho_;                            ///< k+q index -> charge-grid G index
    std::vector<double> gk2_;                            ///< |G + (k+q)|^2
    std::vector<ModuleBase::Vector3<double>> gcar_;      ///< G in Cartesian coordinates
};

} // namespace ModuleDFPT

#endif // DFPT_KQ_BASIS_H
