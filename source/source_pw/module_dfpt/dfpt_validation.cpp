#include "dfpt_validation.h"

#include "dfpt_pool.h"
#include "dfpt_pw_data.h"
#include "source_base/tool_quit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

namespace ModuleDFPT
{

namespace
{
enum BandFault
{
    paired,
    bad_weights,
    no_bare,
    no_screen,
    no_displacement,
    non_finite,
    no_projector
};

BandFault weight_fault(const ModuleBase::matrix &wg, int ik, int ib)
{
    if (!wg.c || ik < 0 || ik >= wg.nr || ib >= wg.nc)
    {
        return bad_weights;
    }
    return std::isfinite(wg(ik, ib)) ? paired : non_finite;
}

bool finite_pair(
    const std::vector<std::complex<double>> &bare_g, const std::vector<std::complex<double>> &partner_g, bool screening)
{
    for (std::size_t ig = 0; ig < bare_g.size(); ++ig)
    {
        // The screened RHS can overflow even when both contributions are finite.
        if (screening)
        {
            const std::complex<double> rhs = bare_g[ig] + partner_g[ig];
            if (!std::isfinite(rhs.real()) || !std::isfinite(rhs.imag()))
            {
                return false;
            }
        }
        else if (!std::isfinite(bare_g[ig].real()) || !std::isfinite(bare_g[ig].imag()) ||
                 !std::isfinite(partner_g[ig].real()) || !std::isfinite(partner_g[ig].imag()))
        {
            return false;
        }
    }
    return true;
}

const char missing_bare[] = "InvalidInput missing or malformed bare perturbation";

// Resolve ties by pool rank only after selecting the first failed band.
BandFailure band_failure(
    const DFPT_Pool &pool,
    int first_band,
    int local_band,
    BandFault fault,
    int nbands)
{
    if (first_band == nbands)
    {
        return {nbands, nullptr, -1};
    }
    const bool failed_here = local_band == first_band;
    const int rank = pool.first_rank(failed_here);
    const int local_cause = pool.rank() == rank ? fault : paired;
    const int cause = pool.max(local_cause);
    const char *reasons[] = {nullptr, "InvalidInput missing occupation weights", missing_bare,
        "InvalidInput missing response leg", "InvalidInput missing or malformed displacement response",
        "NonFinite response band", "InvalidInput missing occupied states"};
    return {first_band, reasons[cause], rank};
}

// A solved k point and the stored displacement both use the same occupied
// bands. The projector must agree before any rank can skip a k point.
BandFailure check_mask(
    const DFPT_Pool &pool,
    const ModuleBase::matrix &wg,
    int ik,
    int nbands,
    int local_band,
    BandFault fault,
    bool empty_shard)
{
    const int ranks = pool.size();
    int first_band = local_band;
    if (ranks > 1)
    {
        // Count empty shards with the occupation mask and local errors.
        const int ncounts = nbands + 2;
        std::vector<int> occ_ranks(ncounts);
        for (int ib = 0; ib < local_band; ++ib)
        {
            occ_ranks[ib] = dfpt_band_occupied(wg, ik, ib);
        }
        occ_ranks[nbands] = fault != paired;
        occ_ranks.back() = empty_shard;
        int *counts = occ_ranks.data();
        pool.sum(counts, ncounts);
        first_band = nbands;
        if (occ_ranks[nbands] != 0)
        {
            const int bands_left = nbands - local_band;
            first_band -= pool.max(bands_left);
        }
        // Only the prefix before the first faulty band was valid on every rank.
        for (int ib = 0; ib < first_band; ++ib)
        {
            if (occ_ranks[ib] != 0 && occ_ranks[ib] != ranks)
            {
                const bool occupied = dfpt_band_occupied(wg, ik, ib);
                const int root_occ = pool.rank() == 0 && occupied;
                const bool differs = occupied != pool.max(root_occ);
                const int rank = pool.first_rank(differs);
                return {ib, "InvalidInput inconsistent occupied bands", rank};
            }
            if (occ_ranks[ib] && occ_ranks.back() == ranks)
            {
                return {ib, missing_bare, 0};
            }
        }
    }
    return band_failure(pool, first_band, local_band, fault, nbands);
}
} // namespace

BandFailure check_projector(
    const DFPT_Pool &pool,
    const ModuleBase::matrix &wg,
    int ik,
    int nbands,
    int projectors)
{
    // Projectors establish the occupied mask before the response basis is selected.
    const bool empty_shard = false;
    int occupied = 0;
    for (int ib = 0; ib < nbands; ++ib)
    {
        const BandFault fault = weight_fault(wg, ik, ib);
        if (fault != paired)
        {
            return check_mask(pool, wg, ik, nbands, ib, fault, empty_shard);
        }
        if (dfpt_band_occupied(wg, ik, ib))
        {
            if (ib >= projectors)
            {
                return check_mask(pool, wg, ik, nbands, ib, no_projector, empty_shard);
            }
            occupied = ib + 1;
        }
    }
    if (nbands > 0 && projectors != occupied)
    {
        const int last_band = nbands - 1;
        const int mismatch = std::min(occupied, last_band);
        return check_mask(pool, wg, ik, nbands, mismatch, no_projector, empty_shard);
    }
    return check_mask(pool, wg, ik, nbands, nbands, paired, empty_shard);
}

BandFailure check_dv_pair(
    const DFPT_Pool &pool,
    const ModuleBase::matrix &wg,
    int ik,
    int nbands,
    const std::vector<std::vector<std::complex<double>>> &bare_g,
    const std::vector<std::vector<std::complex<double>>> &partner_g,
    BandPartner partner,
    int npw_kq)
{
    const bool empty_shard = npw_kq == 0;
    const bool empty_local_basis = empty_shard && pool.size() == 1;
    const bool screening = partner == BandPartner::screening;
    const int partners = static_cast<int>(partner_g.size());
    BandFault fault = paired;
    int ib = 0;
    for (; ib < nbands; ++ib)
    {
        fault = weight_fault(wg, ik, ib);
        if (fault != paired)
        {
            break;
        }
        if (screening && (ib >= partners || partners > nbands))
        {
            fault = no_screen;
            break;
        }
        if (!dfpt_band_occupied(wg, ik, ib))
        {
            continue;
        }
        if (empty_local_basis || !has_pw_band(bare_g, ib, npw_kq))
        {
            fault = no_bare;
            break;
        }
        if (!has_pw_band(partner_g, ib, npw_kq))
        {
            fault = screening ? no_screen : no_displacement;
            break;
        }
        if (!finite_pair(bare_g[ib], partner_g[ib], screening))
        {
            fault = non_finite;
            break;
        }
    }

    if (!screening)
    {
        return check_mask(pool, wg, ik, nbands, ib, fault, empty_shard);
    }
    // The projector already checked the mask before entering the screened solve.
    // One pair of counts checks the entire batch. Only a failure needs
    // another reduction to locate the first affected band.
    int counts[] = {fault != paired, empty_shard};
    const int ncounts = 2;
    pool.sum(counts, ncounts);
    int first_band = nbands;
    if (counts[0] != 0)
    {
        const int bands_left = nbands - ib;
        first_band -= pool.max(bands_left);
    }
    if (counts[1] == pool.size())
    {
        for (int band = 0; band < first_band; ++band)
        {
            if (dfpt_band_occupied(wg, ik, band))
            {
                return {band, missing_bare, 0};
            }
        }
    }
    return band_failure(pool, first_band, ib, fault, nbands);
}

void validate_response_symmetry(const ModuleBase::Vector3<double> &q_fractional, bool ibz_requested)
{
    if (ibz_requested && !is_gamma_q(q_fractional))
    {
        ModuleBase::WARNING_QUIT(
            "DFPT", "non-Gamma response symmetry requires the original uniform Monkhorst-Pack mesh; "
                    "this k list cannot supply a complete response mesh. Use a uniform mesh or use symmetry -1");
    }
}

void validate_scf_convergence(bool converged)
{
    if (!converged)
    {
        ModuleBase::WARNING_QUIT(
            "DFPT", "the ground-state SCF did not converge; DFPT requires a converged ground state");
    }
}

void validate_insulating_occupations(const ModuleBase::matrix &weights, const ModuleBase::matrix &eigenvalues)
{
    if (weights.nr == 0 || weights.nc == 0)
    {
        return;
    }
    if (weights.nr != eigenvalues.nr || weights.nc != eigenvalues.nc)
    {
        ModuleBase::WARNING_QUIT("DFPT", "occupation and eigenvalue matrix shapes differ");
    }
    const double fraction_tolerance = 1.0e-3; ///< negligible smearing tails relative to the full k weight
    const double gap_floor = 1.0e-10;         ///< Ry: resolve the occupied/empty boundary above numerical degeneracy
    double highest_occupied = -std::numeric_limits<double>::infinity();
    double lowest_empty = std::numeric_limits<double>::infinity();
    for (int ik = 0; ik < weights.nr; ++ik)
    {
        const double reference = weights(ik, 0);
        if (!std::isfinite(reference) || reference < 0.0)
        {
            ModuleBase::WARNING_QUIT("DFPT", "invalid reference occupation");
        }
        if (reference == 0.0)
        {
            // The projector still reads these weights, but this k point
            // contributes no eigenvalues to the insulating gap.
            for (int ib = 1; ib < weights.nc; ++ib)
            {
                if (!std::isfinite(weights(ik, ib)))
                {
                    ModuleBase::WARNING_QUIT("DFPT", "invalid band occupation at zero k weight");
                }
            }
            continue;
        }
        double occupied_edge = -std::numeric_limits<double>::infinity();
        double empty_edge = std::numeric_limits<double>::infinity();
        for (int ib = 0; ib < weights.nc; ++ib)
        {
            const double weight = weights(ik, ib);
            const double energy = eigenvalues(ik, ib);
            if (!std::isfinite(weight) || !std::isfinite(energy) || weight < 0.0)
            {
                ModuleBase::WARNING_QUIT("DFPT", "invalid band occupation or eigenvalue");
            }
            const double fraction = weight / reference;
            if (fraction > fraction_tolerance && fraction < 1.0 - fraction_tolerance)
            {
                ModuleBase::WARNING_QUIT("DFPT", "fractional band occupation: metallic DFPT is not supported");
            }
            // Match the majority classifier used by the occupied projector.
            if (fraction > 0.5)
            {
                occupied_edge = std::max(occupied_edge, energy);
            }
            else
            {
                empty_edge = std::min(empty_edge, energy);
            }
        }
        if (empty_edge - occupied_edge <= gap_floor)
        {
            std::ostringstream message;
            message << "the occupied/empty gap at k index " << ik + 1 << " is " << empty_edge - occupied_edge
                    << " Ry; DFPT requires an insulating occupied subspace. Fixed occupations cannot split a "
                       "degenerate band multiplet; check the cutoff and the ground-state band structure.";
            ModuleBase::WARNING_QUIT("DFPT", message.str());
        }
        highest_occupied = std::max(highest_occupied, occupied_edge);
        lowest_empty = std::min(lowest_empty, empty_edge);
    }
    if (lowest_empty - highest_occupied <= gap_floor)
    {
        ModuleBase::WARNING_QUIT("DFPT", "the occupied/empty indirect gap is closed; metallic DFPT is not supported");
    }
}

int response_band_count(int requested, int occupied, int capacity)
{
    if (occupied < 1 || requested < occupied || capacity < occupied)
    {
        return 0;
    }
    return std::min(requested, capacity);
}

std::string response_spectrum_error(const std::vector<std::vector<double>> &spectra, int occupied)
{
    if (occupied < 1 || spectra.empty())
    {
        return "missing occupied response spectrum";
    }
    double highest_occupied = -std::numeric_limits<double>::infinity();
    double lowest_empty = std::numeric_limits<double>::infinity();
    for (const std::vector<double> &row : spectra)
    {
        const int size = static_cast<int>(row.size());
        if (size < occupied)
        {
            return "response spectrum has fewer states than occupied bands";
        }
        for (int band = 0; band < size; ++band)
        {
            const double energy = row[band];
            if (!std::isfinite(energy))
            {
                return "nonfinite response eigenvalue";
            }
            if (band < occupied)
            {
                highest_occupied = std::max(highest_occupied, energy);
            }
            else
            {
                lowest_empty = std::min(lowest_empty, energy);
            }
        }
    }
    const double gap_floor = 1.0e-10; // Same insulating boundary as the ground-state validator, in Ry.
    if (lowest_empty - highest_occupied <= gap_floor)
    {
        return "the occupied/empty gap across k and k+q spectra is closed";
    }
    return {};
}

} // namespace ModuleDFPT
