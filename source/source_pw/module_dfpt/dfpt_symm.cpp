#include "dfpt_symm.h"

#include "dfpt_symm_q.h"

#include "source_base/constants.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <cmath>
#include <vector>

namespace ModuleDFPT
{

bool has_gamma_tr_reduction(
    int symmetry_mode,
    int spatial_operation_count,
    int full_mesh_count,
    int representative_count,
    const std::vector<std::map<int, ModuleBase::Vector3<double>>> &k_stars)
{
    if (symmetry_mode == 0)
    {
        return representative_count > 0 && full_mesh_count > representative_count;
    }
    if (symmetry_mode != 1 || spatial_operation_count <= 0)
    {
        return false;
    }
    typedef std::map<int, ModuleBase::Vector3<double>> KStar;
    for (const KStar &star : k_stars)
    {
        for (const KStar::value_type &member : star)
        {
            if (member.first >= spatial_operation_count)
            {
                return true;
            }
        }
    }
    return false;
}

bool is_integer_vec(const ModuleBase::Vector3<double> &delta)
{
    const double frac_tol = 1.0e-8;
    for (int axis = 0; axis < 3; ++axis)
    {
        const double shift = delta[axis];
        if (!std::isfinite(shift) || std::abs(shift - std::round(shift)) > frac_tol)
        {
            return false;
        }
    }
    return true;
}

std::vector<int> little_group_of_q(
    const ModuleBase::Matrix3 &latvec,
    const ModuleBase::Matrix3 *gmatrix,
    int nops,
    const ModuleBase::Vector3<double> &q_cart)
{
    ModuleBase::TITLE("DFPT_Symm", "little_group_of_q");
    ModuleBase::timer::start("DFPT_Symm", "little_group_of_q");
    std::vector<int> group;
    if (gmatrix == nullptr || nops <= 0)
    {
        ModuleBase::timer::end("DFPT_Symm", "little_group_of_q");
        return group;
    }
    // cartesian rotation images of the fractional operations, following
    // the symmetrize_mat3 construction (R = latvec^-1 G latvec)
    const ModuleBase::Matrix3 inv_lat = latvec.Inverse();
    // direct primitive vectors (rows of latvec) for the reciprocal test
    const ModuleBase::Vector3<double> a1(latvec.e11, latvec.e12, latvec.e13);
    const ModuleBase::Vector3<double> a2(latvec.e21, latvec.e22, latvec.e23);
    const ModuleBase::Vector3<double> a3(latvec.e31, latvec.e32, latvec.e33);
    for (int iop = 0; iop < nops; ++iop)
    {
        const ModuleBase::Matrix3 rot = inv_lat * gmatrix[iop] * latvec;
        const ModuleBase::Vector3<double> rq = rot * q_cart;
        for (int s = 1; s >= -1; s -= 2)
        {
            const ModuleBase::Vector3<double> diff = (s == 1) ? (rq - q_cart) : (rq + q_cart);
            const double d1 = diff * a1 / ModuleBase::TWO_PI;
            const double d2 = diff * a2 / ModuleBase::TWO_PI;
            const double d3 = diff * a3 / ModuleBase::TWO_PI;
            const ModuleBase::Vector3<double> shift(d1, d2, d3);
            if (is_integer_vec(shift))
            {
                group.push_back(iop);
                break; // either branch suffices; keep each operation once
            }
        }
    }
    ModuleBase::timer::end("DFPT_Symm", "little_group_of_q");
    return group;
}

namespace
{

/// wrap a fractional coordinate component to [0, 1) with an exact-1 snap
ModuleBase::Vector3<double> wrap01(const ModuleBase::Vector3<double> &v)
{
    const double c[3] = {v.x, v.y, v.z};
    double r[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; ++i)
    {
        r[i] = c[i] - std::floor(c[i] + 1.0e-9);
        if (std::abs(r[i] - 1.0) < 1.0e-9)
        {
            r[i] = 0.0;
        }
    }
    return ModuleBase::Vector3<double>(r[0], r[1], r[2]);
}

// Test the difference before wrapping so images across a cell face match.
int unique_k_image(const ModuleBase::Vector3<double> &image, const std::vector<ModuleBase::Vector3<double>> &mesh_frac)
{
    int match = -1;
    const int nk = static_cast<int>(mesh_frac.size());
    for (int ik = 0; ik < nk; ++ik)
    {
        const ModuleBase::Vector3<double> delta = image - mesh_frac[ik];
        if (is_integer_vec(delta))
        {
            if (match >= 0)
            {
                return -1;
            }
            match = ik;
        }
    }
    return match;
}
} // namespace

std::vector<KQPair> kq_pair_reps(
    const std::vector<QModeOp> &ops, const ModuleBase::Vector3<double> &q_frac,
    const std::vector<ModuleBase::Vector3<double>> &mesh_frac)
{
    ModuleBase::TITLE("DFPT_Symm", "kq_pair_reps");
    ModuleBase::timer::Scope timer("DFPT_Symm", "kq_pair_reps");
    std::vector<KQPair> pairs;
    const int nk = static_cast<int>(mesh_frac.size());
    std::vector<int> orbit_id(nk, -1);
    for (int ik = 0; ik < nk; ++ik)
    {
        std::vector<int> image_count(nk, 0);
        for (const QModeOp &op : ops)
        {
            const double sign = op.conjugate ? -1.0 : 1.0;
            const ModuleBase::Vector3<double> image = mesh_frac[ik] * op.spatial.kg * sign;
            const int target = unique_k_image(image, mesh_frac);
            if (target < 0)
            {
                return {};
            }
            ++image_count[target];
        }
        // All members must see the same orbit, with one stabilizer's
        // worth of operations taking the source to each member.
        const int known_orbit = orbit_id[ik];
        const int orbit = known_orbit < 0 ? static_cast<int>(pairs.size()) : known_orbit;
        int rep = ik;
        int weight = 0;
        for (int member = 0; member < nk; ++member)
        {
            if (image_count[member] == 0)
            {
                continue;
            }
            if (image_count[member] != image_count[ik] || orbit_id[member] != known_orbit)
            {
                return {};
            }
            orbit_id[member] = orbit;
            if (mesh_frac[member] < mesh_frac[rep])
            {
                rep = member;
            }
            ++weight;
        }
        if (weight == 0 || (known_orbit >= 0 && weight != pairs[known_orbit].orbit_size))
        {
            return {};
        }
        if (known_orbit < 0)
        {
            const ModuleBase::Vector3<double> shifted = mesh_frac[rep] + q_frac;
            KQPair pair;
            pair.k_frac = wrap01(mesh_frac[rep]);
            pair.kq_frac = wrap01(shifted);
            pair.orbit_size = weight;
            pairs.push_back(pair);
        }
    }
    return pairs;
}
} // namespace ModuleDFPT
