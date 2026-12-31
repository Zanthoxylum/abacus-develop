#include "dfpt_mixing.h"

#include "dfpt_convergence.h"

#include <cmath>
#include <functional>
#include <limits>

namespace ModuleDFPT
{
DFPT_Mixing::DFPT_Mixing(int depth, double beta) : mixer_(depth, beta) {}

double DFPT_Mixing::defect(
    const DFPT_Pool &pool,
    const std::vector<std::complex<double>> &scf_seed,
    const std::vector<std::complex<double>> &scf_response,
    int local_size)
{
    const int norm_count = 2;
    double norms[norm_count] = {};
    const bool paired = scf_seed.size() == scf_response.size();
    if (local_size < 0 || !paired || scf_seed.size() != static_cast<std::size_t>(local_size))
    {
        norms[0] = std::numeric_limits<double>::infinity();
    }
    else
    {
        for (int i = 0; i < local_size; ++i)
        {
            const std::complex<double> delta = scf_response[i] - scf_seed[i];
            norms[0] += std::norm(delta);
            norms[1] += std::norm(scf_response[i]);
        }
    }
    pool.sum(norms, norm_count);
    return response_relative_residual(norms[0], norms[1]);
}

bool DFPT_Mixing::broyden(
    const DFPT_Pool &pool,
    const std::vector<std::complex<double>> &scf_seed,
    const std::vector<std::complex<double>> &scf_response,
    std::vector<std::complex<double>> &next_field)
{
    const std::size_t local_size = scf_seed.size();
    // The base mixer uses pointer offsets. A zero-point slab contributes
    // nothing to scalar products, but needs one valid internal slot.
    const bool empty = local_size == 0;
    const std::size_t slots = empty ? 1 : local_size;
    const bool bound = history_.ndim_tot != 0;
    const bool stale = bound && shard_size_ != local_size;

    // A partial reset changes the number of Gram products. All participants
    // must agree on the step and capacity before any history is advanced.
    const double steps = history_.ndim_history;
    const double depth = mixer_.data_ndim;
    const int counters = 2;
    double counts[counters] = {steps, depth};
    pool.sum(counts, counters);
    const int ranks = pool.size();
    const bool same_cycle = counts[0] == ranks * steps && counts[1] == ranks * depth;
    const bool invalid = stale || !same_cycle || depth < 2 || local_size != scf_response.size();
    if (pool.any(invalid))
    {
        return false;
    }
    if (!bound)
    {
        const std::size_t elem_bytes = sizeof(std::complex<double>);
        mixer_.init_mixing_data(history_, slots, elem_bytes);
        shard_size_ = local_size;
    }
    std::complex<double> padding{};
    const std::complex<double> *seed = empty ? &padding : scf_seed.data();
    const std::complex<double> *response = empty ? &padding : scf_response.data();
    const std::function<void(std::complex<double> *)> screen;
    const bool fit_history = true;
    mixer_.push_data(history_, seed, response, screen, fit_history);

    bool overflow = false;
    const std::function<double(std::complex<double> *, std::complex<double> *)> inner =
        [&pool, local_size, &overflow](std::complex<double> *left, std::complex<double> *right)
    {
        double overlap = 0.0;
        for (std::size_t i = 0; i < local_size; ++i)
        {
            const std::complex<double> product = left[i] * std::conj(right[i]);
            overlap += product.real();
        }
        pool.sum(overlap);
        // Keep non-finite entries out of the eigensolver. Finish the same
        // products on every rank, then discard the entire failed fit.
        if (!std::isfinite(overlap))
        {
            overflow = true;
            return 0.0;
        }
        return overlap;
    };
    mixer_.cal_coef(history_, inner);
    std::vector<std::complex<double>> mixed(local_size);
    std::complex<double> *mixed_ptr = empty ? &padding : mixed.data();
    mixer_.mix_data(history_, mixed_ptr);
    const bool failed = overflow || !finite_field(mixed);
    if (pool.any(failed))
    {
        history_.reset();
        mixer_.reset();
        return false;
    }
    next_field.swap(mixed);
    return true;
}
} // namespace ModuleDFPT
