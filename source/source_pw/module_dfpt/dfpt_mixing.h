#ifndef DFPT_MIXING_H
#define DFPT_MIXING_H

#include "dfpt_pool.h"
#include "source_base/module_mixing/broyden_mixing.h"

#include <complex>
#include <vector>

namespace ModuleDFPT
{

/// One Broyden cycle for either a G-space density or a real-space potential.
/// Keep the residual differences and the mixed fields bound to each other.
class DFPT_Mixing
{
  public:
    DFPT_Mixing(int depth, double beta);
    DFPT_Mixing(const DFPT_Mixing &) = delete;
    DFPT_Mixing &operator=(const DFPT_Mixing &) = delete;

    /// Relative defect before mixing. Each FFT shard contributes its own two squared norms.
    static double defect(
        const DFPT_Pool &pool,
        const std::vector<std::complex<double>> &scf_seed,
        const std::vector<std::complex<double>> &scf_response,
        int local_size);

    /// Call after a finite defect. The output can replace the seed on success.
    bool broyden(
        const DFPT_Pool &pool,
        const std::vector<std::complex<double>> &scf_seed,
        const std::vector<std::complex<double>> &scf_response,
        std::vector<std::complex<double>> &next_field);

  private:
    Base_Mixing::Broyden_Mixing mixer_;
    Base_Mixing::Mixing_Data history_;
    std::size_t shard_size_ = 0; ///< physical length, excluding any empty-slab padding
};

} // namespace ModuleDFPT
#endif
