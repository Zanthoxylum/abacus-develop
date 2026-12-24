#include "dfpt_response_mesh.h"

#include "source_base/tool_quit.h"

#include <array>
#include <cmath>
#include <map>

namespace ModuleDFPT
{
namespace
{
bool fft_integer(double value) { return std::isfinite(value) && std::abs(value - std::round(value)) < 1e-8; }

ModuleBase::Vector3<double> wrap(const ModuleBase::Vector3<double> &value)
{
    ModuleBase::Vector3<double> folded_k = value;
    for (int i = 0; i < 3; ++i)
    {
        folded_k[i] -= std::floor(folded_k[i] + 1e-9);
    }
    return folded_k;
}

// In fractional coordinates the reciprocal rotations are integer matrices.
// A product may differ from its stored representative by a cell translation.
bool closed_group(const std::vector<QModeOp> &ops)
{
    const ModuleBase::Matrix3 identity;
    bool has_identity = false;
    for (const QModeOp &second : ops)
    {
        const ModeOpImage &right = second.spatial;
        if (!second.conjugate && right.kg == identity && is_integer_vec(right.gtrans_frac))
        {
            has_identity = true;
        }
        const ModuleBase::Matrix3 inverse = right.kg.Inverse();
        const ModuleBase::Matrix3 direct = inverse.Transpose();
        for (const QModeOp &first : ops)
        {
            const ModeOpImage &left = first.spatial;
            const ModuleBase::Matrix3 rotation = left.kg * right.kg;
            const ModuleBase::Vector3<double> shift = left.gtrans_frac * direct + right.gtrans_frac;
            const bool conjugate = first.conjugate != second.conjugate;
            const ModeOpImage *product = nullptr;
            for (const QModeOp &op : ops)
            {
                if (op.conjugate != conjugate || op.spatial.kg != rotation)
                {
                    continue;
                }
                const ModuleBase::Vector3<double> delta = shift - op.spatial.gtrans_frac;
                if (is_integer_vec(delta))
                {
                    if (product != nullptr)
                    {
                        return false;
                    }
                    product = &op.spatial;
                }
            }
            if (product == nullptr)
            {
                return false;
            }
            for (size_t atom = 0; atom < left.image_atom.size(); ++atom)
            {
                if (product->image_atom[atom] != right.image_atom[left.image_atom[atom]])
                {
                    return false;
                }
            }
        }
    }
    return has_identity;
}

bool fft_closed(const QResponseGeometry &geometry, const std::vector<QModeOp> &ops)
{
    for (const QModeOp &op : ops)
    {
        const ModuleBase::Matrix3 inverse = op.spatial.kg.Inverse();
        const ModuleBase::Matrix3 direct = inverse.Transpose();
        const double rotation[3][3] = {{direct.e11, direct.e12, direct.e13}, {direct.e21, direct.e22, direct.e23},
            {direct.e31, direct.e32, direct.e33}};
        for (int j = 0; j < 3; ++j)
        {
            const bool translation_fits = fft_integer(geometry.fft_grid[j] * op.spatial.gtrans_frac[j]);
            if (!translation_fits)
            {
                return false;
            }
            for (int i = 0; i < 3; ++i)
            {
                const double scale = rotation[i][j] * geometry.fft_grid[j] / geometry.fft_grid[i];
                if (!fft_integer(scale))
                {
                    return false;
                }
            }
        }
    }
    return true;
}
} // namespace

QResponsePlan make_q_response_plan(const QResponseGeometry &geometry, bool use_tr)
{
    QResponsePlan kq_orbits;
    kq_orbits.full_mesh_size = static_cast<int>(geometry.full_mesh.size());
    for (const ModuleBase::Vector3<double> &point : geometry.full_mesh)
    {
        KQPair pair;
        pair.k_frac = point;
        const ModuleBase::Vector3<double> shifted = point + geometry.q;
        pair.kq_frac = wrap(shifted);
        pair.orbit_size = 1;
        kq_orbits.pairs.push_back(pair);
    }
    std::vector<QModeOp> ops = build_q_mode_images(geometry.space_group, geometry.positions, geometry.q, use_tr);
    if (ops.empty())
    {
        kq_orbits.fallback_reason = "no valid finite-q mode-action table";
        return kq_orbits;
    }
    if (ops.size() == 1)
    {
        kq_orbits.fallback_reason = "trivial finite-q little group";
        return kq_orbits;
    }
    if (!closed_group(ops))
    {
        kq_orbits.fallback_reason = "finite-q little group is not closed or has duplicate operations";
        return kq_orbits;
    }
    if (!fft_closed(geometry, ops))
    {
        kq_orbits.fallback_reason = "FFT grid is not closed under the little group";
        return kq_orbits;
    }
    std::vector<KQPair> pairs = kq_pair_reps(ops, geometry.q, geometry.full_mesh);
    if (pairs.empty())
    {
        kq_orbits.fallback_reason = "missing or ambiguous k mesh images under the little group";
        return kq_orbits;
    }
    typedef std::array<int, 3> MillerIndex;
    std::map<MillerIndex, int> rho_index;
    const int nrho = static_cast<int>(geometry.rho_millers.size());
    for (int ig = 0; ig < nrho; ++ig)
    {
        const ModuleBase::Vector3<int> &m = geometry.rho_millers[ig];
        const MillerIndex g_hkl = {{m.x, m.y, m.z}};
        rho_index[g_hkl] = ig;
    }
    const ModuleBase::Matrix3 inv_lattice = geometry.lattice.Inverse();
    const ModuleBase::Matrix3 reciprocal = inv_lattice.Transpose();
    const ModuleBase::Vector3<double> rows[3] = {{geometry.lattice.e11, geometry.lattice.e12, geometry.lattice.e13},
        {geometry.lattice.e21, geometry.lattice.e22, geometry.lattice.e23},
        {geometry.lattice.e31, geometry.lattice.e32, geometry.lattice.e33}};
    int bounds[3];
    for (int i = 0; i < 3; ++i)
    {
        bounds[i] = static_cast<int>(std::ceil(
                        std::sqrt(geometry.valence_response_cutoff * rows[i].norm2()) + std::abs(geometry.q[i]))) +
                    1;
    }
    std::vector<ModuleBase::Vector3<int>> g_millers;
    std::vector<int> rho_g_indices;
    for (int x = -bounds[0]; x <= bounds[0]; ++x)
    {
        for (int y = -bounds[1]; y <= bounds[1]; ++y)
        {
            for (int z = -bounds[2]; z <= bounds[2]; ++z)
            {
                const ModuleBase::Vector3<double> m(x, y, z);
                const ModuleBase::Vector3<double> wave = (m + geometry.q) * reciprocal;
                if (wave.norm2() > geometry.valence_response_cutoff * (1.0 + 1e-12))
                {
                    continue;
                }
                const MillerIndex g_hkl = {{x, y, z}};
                const std::map<MillerIndex, int>::const_iterator found = rho_index.find(g_hkl);
                if (found == rho_index.end())
                {
                    kq_orbits.fallback_reason = "rho basis cannot carry the closed q-shifted valence support";
                    return kq_orbits;
                }
                const ModuleBase::Vector3<int> g_miller(x, y, z);
                g_millers.push_back(g_miller);
                rho_g_indices.push_back(found->second);
            }
        }
    }
    const bool closed = build_q_harmonic_maps(ops, geometry.q, g_millers);
    if (!closed)
    {
        kq_orbits.fallback_reason = "q-shifted harmonic support is not a permutation";
        return kq_orbits;
    }
    kq_orbits.pairs.swap(pairs);
    kq_orbits.ops.swap(ops);
    kq_orbits.rho_g_indices.swap(rho_g_indices);
    return kq_orbits;
}

void project_q_response(
    const std::vector<std::vector<std::complex<double>>> &drho_g, const QResponsePlan &kq_orbits,
    std::vector<std::vector<std::complex<double>>> &sym_drho_g)
{
    if (kq_orbits.ops.empty())
    {
        sym_drho_g = drho_g;
        return;
    }
    const size_t nmodes = drho_g.size();
    const size_t ng_closed = kq_orbits.rho_g_indices.size();
    const std::vector<std::complex<double>> zero_gq(ng_closed);
    std::vector<std::vector<std::complex<double>>> drho_gq(nmodes, zero_gq);
    double drho_norm2 = 0.0;
    double kept_norm2 = 0.0;
    for (size_t mode = 0; mode < nmodes; ++mode)
    {
        for (const std::complex<double> &drho_coeff : drho_g[mode])
        {
            drho_norm2 += std::norm(drho_coeff);
        }
        for (size_t ig = 0; ig < ng_closed; ++ig)
        {
            drho_gq[mode][ig] = drho_g[mode][kq_orbits.rho_g_indices[ig]];
            kept_norm2 += std::norm(drho_gq[mode][ig]);
        }
    }
    const double rel_tol = 1e-12;
    const double abs_tol = 1e-28;
    const double norm2_tol = rel_tol * drho_norm2 + abs_tol;
    const bool bad_support = !std::isfinite(drho_norm2) || drho_norm2 - kept_norm2 > norm2_tol;
    if (bad_support)
    {
        ModuleBase::WARNING_QUIT("project_q_response", "response has physical weight outside the closed support");
    }
    std::vector<std::vector<std::complex<double>>> sym_drho_gq;
    project_q_drho_modes(drho_gq, kq_orbits.ops, sym_drho_gq);
    const size_t ng_rho = drho_g[0].size();
    const std::vector<std::complex<double>> zero_g(ng_rho);
    sym_drho_g.assign(nmodes, zero_g);
    for (size_t mode = 0; mode < nmodes; ++mode)
    {
        for (size_t ig = 0; ig < ng_closed; ++ig)
        {
            sym_drho_g[mode][kq_orbits.rho_g_indices[ig]] = sym_drho_gq[mode][ig];
        }
    }
}
} // namespace ModuleDFPT
