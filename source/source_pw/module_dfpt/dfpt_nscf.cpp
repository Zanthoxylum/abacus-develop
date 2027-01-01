#include "dfpt_nscf.h"
#include "dfpt_pool.h"

#include "source_base/complexmatrix.h"
#include "source_base/module_external/lapack_connector.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <utility>

namespace ModuleDFPT
{

namespace
{

// Project the distributed vectors onto the replicated Davidson subspace.
void project_h(
    const std::vector<std::vector<std::complex<double>>> &v,
    const std::vector<std::vector<std::complex<double>>> &w,
    int n,
    int m,
    ModuleBase::ComplexMatrix &out,
    const DFPT_Pool &pool)
{
    for (int j = 0; j < m; ++j)
    {
        for (int i = 0; i < m; ++i)
        {
            std::complex<double> acc(0.0, 0.0);
            const std::vector<std::complex<double>> &vi = v[i];
            const std::vector<std::complex<double>> &wj = w[j];
            for (int l = 0; l < n; ++l)
            {
                acc += std::conj(vi[l]) * wj[l];
            }
            out(i, j) = acc;
        }
    }
    // V and H V stay distributed. All ranks diagonalize the same projected H.
    pool.sum(out.c, out.size);
}

bool finite_matrix(const ModuleBase::ComplexMatrix &mat)
{
    for (std::size_t i = 0; i < mat.size; ++i)
    {
        if (!std::isfinite(mat.c[i].real()) || !std::isfinite(mat.c[i].imag()))
        {
            return false;
        }
    }
    return true;
}

bool solve_ritz(ModuleBase::ComplexMatrix &mat, std::vector<double> &theta, const DFPT_Pool &pool)
{
    // Reject invalid projected entries before passing the replicated matrix to LAPACK.
    if (!finite_matrix(mat))
    {
        return false;
    }
    const int m = mat.nr;
    // ZHEEV needs at least 2m-1 complex and 3m-2 real entries.
    const int padding = 10;
    const int workspace = 2 * m + padding;
    const int real_workspace = 3 * m + padding;
    std::vector<std::complex<double>> work(workspace);
    std::vector<double> rwork(real_workspace);
    const char eigenvectors = 'V';
    const char upper = 'U';
    int info = 0;
    LapackConnector::zheev(eigenvectors, upper, m, mat, m, theta.data(), work.data(), workspace, rwork.data(), &info);
    bool invalid = info != 0 || !finite_matrix(mat);
    for (const double energy : theta)
    {
        invalid = invalid || !std::isfinite(energy);
    }
    return !pool.any(invalid);
}

// The connector transposes twice, so the Ritz coefficients need no conjugation.
void combine(
    const std::vector<std::vector<std::complex<double>>> &v,
    const ModuleBase::ComplexMatrix &s,
    int n,
    int m_in,
    int m_out,
    std::vector<std::vector<std::complex<double>>> &out)
{
    out.assign(m_out, std::vector<std::complex<double>>(n, std::complex<double>(0.0, 0.0)));
    for (int j = 0; j < m_out; ++j)
    {
        std::vector<std::complex<double>> &oj = out[j];
        for (int k = 0; k < m_in; ++k)
        {
            const std::complex<double> sk = s(k, j);
            if (sk == std::complex<double>(0.0, 0.0))
            {
                continue;
            }
            const std::vector<std::complex<double>> &vk = v[k];
            for (int l = 0; l < n; ++l)
            {
                oj[l] += sk * vk[l];
            }
        }
    }
}

// Two passes of modified Gram-Schmidt against the preceding columns.
bool orthogonalize(
    std::vector<std::vector<std::complex<double>>> &vecs,
    int head,
    int n,
    int pool_npw,
    const DFPT_Pool &pool,
    bool scale_trial)
{
    // Tight residuals are small by construction. Test linear dependence
    // relative to the entire trial vector, including remote G coefficients.
    if (scale_trial)
    {
        double trial_norm2 = 0.0;
        for (int l = 0; l < n; ++l)
        {
            trial_norm2 += std::norm(vecs[head][l]);
        }
        pool.sum(trial_norm2);
        if (!std::isfinite(trial_norm2) || trial_norm2 == 0.0)
        {
            return false;
        }
        const double inv_norm = 1.0 / std::sqrt(trial_norm2);
        for (int l = 0; l < n; ++l)
        {
            vecs[head][l] *= inv_norm;
        }
    }
    const double dep_floor = 1.0e-8; ///< empirical parameter: Gram-Schmidt dependence floor
    for (int pass = 0; pass < 2; ++pass)
    {
        for (int k = 0; k < head; ++k)
        {
            std::complex<double> dot(0.0, 0.0);
            const std::vector<std::complex<double>> &vk = vecs[k];
            for (int l = 0; l < n; ++l)
            {
                dot += std::conj(vk[l]) * vecs[head][l];
            }
            pool.sum(dot);
            for (int l = 0; l < n; ++l)
            {
                vecs[head][l] -= dot * vk[l];
            }
        }
    }
    double nrm = 0.0;
    for (int l = 0; l < n; ++l)
    {
        nrm += std::norm(vecs[head][l]);
    }
    pool.sum(nrm);
    nrm = std::sqrt(nrm);
    if (!std::isfinite(nrm) || nrm < dep_floor * std::sqrt(static_cast<double>(pool_npw)))
    {
        return false;
    }
    const double inv = 1.0 / nrm;
    for (int l = 0; l < n; ++l)
    {
        vecs[head][l] *= inv;
    }
    return true;
}

} // namespace

int DFPT_NSCF::lowest_eigpairs(
    const DFPT_Stern::LinearOperator &hop,
    const std::vector<double> &precond,
    int nwant,
    int max_iter,
    double eig_tol,
    std::vector<std::vector<std::complex<double>>> &psi,
    std::vector<double> &eig)
{
    ModuleBase::TITLE("DFPT_NSCF", "lowest_eigpairs");
    ModuleBase::timer::Scope timer("DFPT_NSCF", "lowest_eigpairs");
    const int n = hop.dimension();
    const DFPT_Pool pool = hop.pw_pool();
    const double dep_limit = 1.e-8;
    const bool scale_trial = eig_tol < dep_limit;
    const bool trace = std::getenv("DFPT_NSCF_DEBUG") != nullptr;
    const bool dbg = pool.any(trace);
    psi.clear();
    eig.clear();
    const int pool_npw = pool.pw_count(n);
    const int bands = pool.max(nwant);
    const int iter_limit = pool.max(max_iter);
    const double tolerance = pool.max(eig_tol);
    const bool same_solve = bands == nwant && iter_limit == max_iter && tolerance == eig_tol;
    const bool valid_pw = n >= 0 && precond.size() == static_cast<std::size_t>(n);
    const bool valid_tol = std::isfinite(eig_tol) && eig_tol > 0;
    const bool valid_bands = nwant > 0 && nwant <= pool_npw;
    bool invalid = !same_solve || !valid_pw || !valid_tol || !valid_bands || max_iter <= 0;
    for (const double kinetic : precond)
    {
        invalid = invalid || !std::isfinite(kinetic);
    }
    if (pool.any(invalid))
    {
        return -1;
    }

    // Keep the Davidson window large enough for clustered bands. The LAPACK
    // connector indexes the transposed m x m block with signed int products.
    const long long subspace_factor = 8;
    const int spare_vectors = 32;
    const long long window = subspace_factor * nwant + spare_vectors;
    const int m_cap = static_cast<int>(std::min<long long>(pool_npw, window));
    if (m_cap > std::numeric_limits<int>::max() / m_cap)
    {
        return -1;
    }

    // initial guess: deterministic pseudo-random vectors filtered by the
    // kinetic preconditioner (high-|G| damping), then orthonormalized;
    // the fixed seed keeps runs reproducible for the reference tests
    std::vector<std::vector<std::complex<double>>> basis;
    basis.reserve(m_cap);
    // Distinct streams prevent identical shards in degenerate eigenspaces.
    const unsigned int seed = 20261125u;
    const unsigned int pw_seed = seed + static_cast<unsigned int>(pool.rank());
    std::mt19937 gen(pw_seed);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (int m = 0; m < nwant; ++m)
    {
        std::vector<std::complex<double>> v(n);
        for (int l = 0; l < n; ++l)
        {
            const double re = uni(gen);
            const double im = uni(gen);
            const double pc = precond[l] > 1.0 ? std::sqrt(precond[l]) : 1.0;
            v[l] = std::complex<double>(re / pc, im / pc);
        }
        basis.push_back(std::move(v));
        if (!orthogonalize(basis, m, n, pool_npw, pool, scale_trial))
        {
            // degenerate initial draw (not expected with random data);
            // redraw with a fresh batch of randoms instead
            for (int l = 0; l < n; ++l)
            {
                const double pc = precond[l] > 1.0 ? std::sqrt(precond[l]) : 1.0;
                const double re = uni(gen) / pc;
                const double im = uni(gen) / pc;
                basis[m][l] = std::complex<double>(re, im);
            }
            if (!orthogonalize(basis, m, n, pool_npw, pool, scale_trial))
            {
                return -2;
            }
        }
    }

    std::vector<std::vector<std::complex<double>>> wspace;
    // Tighten the intermediate target inside the restart window.
    double cur_tol = 1.0e-3;
    int status = 0;
    for (int outer = 0;; ++outer)
    {
        // An expansion leaves existing H V columns unchanged. A restart discards them.
        const int m = static_cast<int>(basis.size());
        const int applied = static_cast<int>(wspace.size());
        wspace.resize(m);
        for (int j = applied; j < m; ++j)
        {
            wspace[j].resize(n);
            const std::complex<double> *psi_g = basis[j].data();
            std::complex<double> *hpsi_g = wspace[j].data();
            hop.apply(psi_g, hpsi_g);
        }
        const bool zero_fill = false;
        ModuleBase::ComplexMatrix mat(m, m, zero_fill);
        project_h(basis, wspace, n, m, mat, pool);
        std::vector<double> theta(m);
        if (!solve_ritz(mat, theta, pool))
        {
            return -2;
        }
        if (dbg)
        {
            std::cout << "NSCF outer=" << outer << " m=" << m << " theta:";
            const int report_bands = nwant + 2;
            const int printed = std::min(m, report_bands);
            for (int j = 0; j < printed; ++j)
            {
                std::cout << " " << theta[j];
            }
            std::cout << std::endl;
            double worst = 0.0;
            for (int a = 0; a < m; ++a)
            {
                for (int b = a + 1; b < m; ++b)
                {
                    std::complex<double> dot(0.0, 0.0);
                    for (int l = 0; l < n; ++l)
                    {
                        dot += std::conj(basis[a][l]) * basis[b][l];
                    }
                    pool.sum(dot);
                    worst = std::max(worst, std::abs(dot));
                }
            }
            std::cout << "NSCF basis worst off-diag overlap = " << worst << std::endl;
        }
        std::vector<std::vector<std::complex<double>>> ritz;
        combine(basis, mat, n, m, nwant, ritz);
        // On exhaustion return the final Ritz pairs from the expanded subspace.
        if (outer == max_iter)
        {
            status = max_iter;
            psi.swap(ritz);
            theta.resize(nwant);
            eig.swap(theta);
            break;
        }

        // Reduce one block of squared residual norms for all requested bands.
        std::vector<std::vector<std::complex<double>>> res;
        combine(wspace, mat, n, m, nwant, res);
        std::vector<double> residual2(nwant);
        for (int j = 0; j < nwant; ++j)
        {
            for (int l = 0; l < n; ++l)
            {
                res[j][l] -= theta[j] * ritz[j][l];
                residual2[j] += std::norm(res[j][l]);
            }
        }
        double *norms = residual2.data();
        pool.sum(norms, nwant);
        bool converged = true;
        for (int j = 0; j < nwant; ++j)
        {
            if (!std::isfinite(residual2[j]))
            {
                return -2;
            }
            const double magnitude = std::fabs(theta[j]);
            const double scale = std::max(1.0, magnitude);
            if (std::sqrt(residual2[j]) > cur_tol * scale)
            {
                converged = false;
            }
        }
        if (converged)
        {
            if (cur_tol <= eig_tol)
            {
                psi.swap(ritz);
                theta.resize(nwant);
                eig.swap(theta);
                break;
            }
            const double tightened_tol = cur_tol / 10.0;
            cur_tol = std::max(eig_tol, tightened_tol);
        }
        // Restart with four additional Ritz directions to retain nearby bands.
        if (m + nwant > m_cap)
        {
            wspace.clear();
            const int extra_ritz = 4;
            const int keep_count = nwant + extra_ritz;
            const int keep = std::min(m, keep_count);
            std::vector<std::vector<std::complex<double>>> keep_basis;
            combine(basis, mat, n, m, keep, keep_basis);
            for (int k = 1; k < keep; ++k)
            {
                if (!orthogonalize(keep_basis, k, n, pool_npw, pool, scale_trial))
                {
                    return -2;
                }
            }
            // Reseed the compressed basis to recover components lost at restart.
            std::vector<std::complex<double>> t(n);
            for (int l = 0; l < n; ++l)
            {
                const double im = uni(gen);
                const double re = uni(gen);
                t[l] = std::complex<double>(re, im);
            }
            keep_basis.push_back(std::move(t));
            if (keep == m_cap || !orthogonalize(keep_basis, keep, n, pool_npw, pool, scale_trial))
            {
                keep_basis.pop_back();
            }
            basis.swap(keep_basis);
        }
        int kept_count = 0;
        for (int j = 0; j < nwant && static_cast<int>(basis.size()) < m_cap; ++j)
        {
            std::vector<std::complex<double>> t(n);
            for (int l = 0; l < n; ++l)
            {
                const double denom = precond[l] - theta[j];
                const double floor_den = 0.1; ///< empirical parameter: denominator clamp
                const double use = std::fabs(denom) < floor_den ? (denom >= 0.0 ? floor_den : -floor_den) : denom;
                t[l] = res[j][l] / use;
            }
            const int base = static_cast<int>(basis.size());
            basis.push_back(std::move(t));
            const bool kept = orthogonalize(basis, base, n, pool_npw, pool, scale_trial);
            if (dbg)
            {
                std::cout << "NSCF   kept[" << j << "]=" << kept << std::endl;
            }
            if (!kept)
            {
                // dependent direction: drop it (the remaining residuals
                // still expand the subspace)
                basis.pop_back();
            }
            else
            {
                ++kept_count;
            }
        }
        if (kept_count == 0 && static_cast<int>(basis.size()) < m_cap)
        {
            // every expansion direction lived inside the span (possible
            // when the preconditioner matches the operator structure);
            // inject a random orthogonal direction so the iteration can
            // still make progress instead of stagnating
            std::vector<std::complex<double>> t(n);
            for (int l = 0; l < n; ++l)
            {
                const double im = uni(gen);
                const double re = uni(gen);
                t[l] = std::complex<double>(re, im);
            }
            const int base = static_cast<int>(basis.size());
            basis.push_back(std::move(t));
            if (!orthogonalize(basis, base, n, pool_npw, pool, scale_trial))
            {
                basis.pop_back();
            }
        }
    }

    if (dbg)
    {
        for (int j = 0; j < nwant; ++j)
        {
            double nrm = 0.0;
            std::vector<std::complex<double>> hp(n, std::complex<double>(0.0, 0.0));
            const std::complex<double> *psi_g = psi[j].data();
            std::complex<double> *hpsi_g = hp.data();
            hop.apply(psi_g, hpsi_g);
            std::complex<double> hv(0.0, 0.0);
            for (int l = 0; l < n; ++l)
            {
                nrm += std::norm(psi[j][l]);
                hv += std::conj(psi[j][l]) * hp[l];
            }
            pool.sum(nrm);
            pool.sum(hv);
            std::cout << "NSCF final psi[" << j << "] norm=" << std::sqrt(nrm) << " <psi|H|psi>=" << hv.real()
                      << " theta=" << eig[j] << std::endl;
        }
    }
    return status;
}

} // namespace ModuleDFPT
