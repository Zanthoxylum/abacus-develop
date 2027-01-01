#include "dfpt_q0.h"

#include "dfpt_pool.h"
#include "source_base/timer.h"
#include "source_base/tool_title.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace ModuleDFPT
{

namespace
{

const int axes = 3;
const int tensor_size = axes * axes;

/// folded fractional equality with the lattice periodicity absorbed
inline bool folded_equal(double a, double b, double tol)
{
    const double d = std::abs(a - b);
    return d < tol || std::abs(d - 1.0) < tol;
}

/// true if kp differs from every already-folded star member
bool is_new_member(const std::vector<ModuleBase::Vector3<double>> &kfolds, const ModuleBase::Vector3<double> &kp)
{
    const double kfold_tol = 1.0e-5; ///< empirical parameter: folded fractional-coordinate match tolerance
    for (size_t im = 0; im < kfolds.size(); ++im)
    {
        if (folded_equal(kp.x, kfolds[im].x, kfold_tol) && folded_equal(kp.y, kfolds[im].y, kfold_tol) &&
            folded_equal(kp.z, kfolds[im].z, kfold_tol))
        {
            return false;
        }
    }
    return true;
}

/// atom image map iat -> image atom of the j-th symmetry operation
/// (direct-space gmatrix/gtrans pair; species map onto themselves).
/// Returns false when some atom has no same-species image, i.e. the
/// operation set is inconsistent with the structure.
bool make_atom_map(
    const UnitCell &ucell,
    const ModuleSymmetry::Symmetry &symm,
    int j,
    std::vector<int> &atom_map)
{
    const int nat = ucell.nat;
    const double tau_match_tol = 1.0e-4; ///< empirical parameter: direct-space atom-image match tolerance
    atom_map.assign(nat, -1);
    for (int iat = 0; iat < nat; ++iat)
    {
        const int it = ucell.iat2it[iat];
        const int ia = ucell.iat2ia[iat];
        ModuleBase::Vector3<double> tp = ucell.atoms[it].taud[ia] * symm.gmatrix[j] + symm.gtrans[j];
        tp.x -= std::floor(tp.x);
        tp.y -= std::floor(tp.y);
        tp.z -= std::floor(tp.z);
        for (int jat = 0; jat < nat; ++jat)
        {
            if (ucell.iat2it[jat] != it)
            {
                continue; // a species maps onto itself
            }
            const int ja = ucell.iat2ia[jat];
            const ModuleBase::Vector3<double> &tq = ucell.atoms[it].taud[ja];
            if (folded_equal(tp.x, tq.x, tau_match_tol) && folded_equal(tp.y, tq.y, tau_match_tol) &&
                folded_equal(tp.z, tq.z, tau_match_tol))
            {
                atom_map[iat] = jat;
                break;
            }
        }
        if (atom_map[iat] < 0)
        {
            return false;
        }
    }
    return true;
}

/// The three Cartesian columns of the conduction-projected position operator.
using PositionAxes = std::array<DFPT_PW_Data::DpsiView, 3>;

PositionAxes position_axes(const DFPT_PW_Data &response)
{
    const int x = 0;
    const int y = 1;
    const int z = 2;
    return {{response.position_leg(x), response.position_leg(y), response.position_leg(z)}};
}

bool valid_position(const ModulePW::PW_Basis_K &wfc, const ModuleBase::matrix &wg, const PositionAxes &pos)
{
    for (const DFPT_PW_Data::DpsiView &axis : pos)
    {
        if (!axis.has_shape(wg.nr, wg.nc))
        {
            return false;
        }
    }
    for (int ik = 0; ik < wg.nr; ++ik)
    {
        for (int ib = 0; ib < wg.nc; ++ib)
        {
            // A nonfinite weight can otherwise look like an empty band.
            const double weight = wg(ik, ib);
            if (!std::isfinite(weight))
            {
                return false;
            }
            if (!dfpt_band_occupied(wg, ik, ib))
            {
                continue;
            }
            for (const DFPT_PW_Data::DpsiView &axis : pos)
            {
                if (axis.band(ik, ib)->size() != static_cast<size_t>(wfc.npwk[ik]))
                {
                    return false;
                }
            }
        }
    }
    return true;
}

/// Accumulate one local column of chi_k for an electric field or an atomic displacement.
bool add_chi_column(
    const ModulePW::PW_Basis_K &wfc,
    const ModuleBase::matrix &wg,
    const PositionAxes &pos,
    const DFPT_PW_Data::DpsiView &dpsi,
    int idir,
    std::vector<ModuleBase::matrix> &chi_k)
{
    if (!dpsi.has_shape(wg.nr, wg.nc))
    {
        return false;
    }
    for (int ik = 0; ik < wg.nr; ++ik)
    {
        // Reuse the same k-resolved storage for successive atoms.
        for (int a = 0; a < axes; ++a)
        {
            chi_k[ik](a, idir) = 0.0;
        }
        const int npw_k = wfc.npwk[ik];
        for (int ib = 0; ib < wg.nc; ++ib)
        {
            if (!dfpt_band_occupied(wg, ik, ib))
            {
                continue;
            }
            const std::vector<std::complex<double>> &dpsi_g = *dpsi.band(ik, ib);
            if (dpsi_g.size() != static_cast<size_t>(npw_k))
            {
                return false;
            }
            for (int a = 0; a < axes; ++a)
            {
                const std::vector<std::complex<double>> &pos_g = *pos[a].band(ik, ib);
                // Re(conj(Y) * dpsi) = Re(Y) Re(dpsi) + Im(Y) Im(dpsi) for either order of the two responses.
                double overlap = 0.0;
                for (int ig = 0; ig < npw_k; ++ig)
                {
                    overlap += pos_g[ig].real() * dpsi_g[ig].real() + pos_g[ig].imag() * dpsi_g[ig].imag();
                }
                chi_k[ik](a, idir) += wg(ik, ib) * overlap;
            }
        }
    }
    return true;
}

/// Average the local electronic tensor over the star. A displacement
/// contributes to its image atom, a field to the same macroscopic tensor.
void add_star(
    const std::vector<std::vector<DFPT_Q0::StarMember>> &stars,
    const std::vector<ModuleBase::matrix> &chi_k,
    int atom,
    bool electric_field,
    ModuleBase::matrix &chi)
{
    for (size_t ik = 0; ik < stars.size(); ++ik)
    {
        const double weight = 1.0 / static_cast<double>(stars[ik].size());
        for (const DFPT_Q0::StarMember &member : stars[ik])
        {
            const bool permute = !electric_field && !member.atom_map.empty();
            const int image = permute ? member.atom_map[atom] : atom;
            double rotated[tensor_size];
            DFPT_Q0::rotate_tensor(member.cart, chi_k[ik], rotated);
            double *target = chi.c + image * tensor_size;
            for (int entry = 0; entry < tensor_size; ++entry)
            {
                target[entry] += weight * rotated[entry];
            }
        }
    }
}

bool finite_tensor(const ModuleBase::matrix &chi)
{
    const int entries = chi.nr * chi.nc;
    const double *first = chi.c;
    const double *last = first + entries;
    return std::all_of(first, last, [](double value) { return std::isfinite(value); });
}

} // namespace

void DFPT_Q0::init(
    UnitCell &ucell,
    ModulePW::PW_Basis *pw_rho,
    ModulePW::PW_Basis_K *pw_wfc,
    DFPT_Pert *pert)
{
    ModuleBase::TITLE("DFPT_Q0", "init");
    ModuleBase::timer::start("DFPT_Q0", "init");
    ucell_ = &ucell;
    pw_rho_ = pw_rho;
    pw_wfc_ = pw_wfc;
    pert_ = pert;
    stars_.clear();
    ModuleBase::timer::end("DFPT_Q0", "init");
}

void DFPT_Q0::build_stars(int nk)
{
    ModuleBase::TITLE("DFPT_Q0", "build_stars");
    ModuleBase::timer::start("DFPT_Q0", "build_stars");
    // every k starts with the identity member (also the permanent fallback)
    stars_.assign(nk, std::vector<StarMember>(1, StarMember()));
    if (ucell_ == nullptr || pw_wfc_ == nullptr || pw_wfc_->kvec_d == nullptr)
    {
        ModuleBase::timer::end("DFPT_Q0", "build_stars");
        return;
    }
    const ModuleSymmetry::Symmetry &symm = ucell_->symm;
    if (symm.nrotk <= 0)
    {
        // no point-group analysis (symmetry off / unreduced mesh): the
        // stored list is already the full mesh, identity members only
        ModuleBase::timer::end("DFPT_Q0", "build_stars");
        return;
    }
    const int nat = ucell_->nat;
    std::vector<ModuleBase::Vector3<double>> kfolds;
    for (int ik = 0; ik < nk; ++ik)
    {
        kfolds.clear();
        // the pre-filled identity member owns the folded k itself
        ModuleBase::Vector3<double> k0 = pw_wfc_->kvec_d[ik];
        k0.x -= std::round(k0.x);
        k0.y -= std::round(k0.y);
        k0.z -= std::round(k0.z);
        kfolds.push_back(k0);
        for (int j = 0; j < symm.nrotk; ++j)
        {
            ModuleBase::Vector3<double> kp = pw_wfc_->kvec_d[ik] * symm.kgmatrix[j];
            // fold to [-0.5, 0.5): star members are grid points, the
            // folded coordinates identify the distinct mesh points
            kp.x -= std::round(kp.x);
            kp.y -= std::round(kp.y);
            kp.z -= std::round(kp.z);
            if (!is_new_member(kfolds, kp))
            {
                continue;
            }
            kfolds.push_back(kp);
            StarMember mem;
            // cartesian form of the same operation: k_frac' = k_frac * K,
            // k_cart = k_frac * G, hence k_cart' = k_cart * (G^-1 K G). That
            // product is the row-convention operator; rotate_tensor applies
            // the column form chi' = R chi R^T, so store the transpose
            const ModuleBase::Matrix3 krow = ucell_->G.Inverse() * symm.kgmatrix[j] * ucell_->G;
            mem.cart = ModuleBase::Matrix3(
                krow.e11, krow.e21, krow.e31, krow.e12, krow.e22, krow.e32, krow.e13, krow.e23, krow.e33);
            if (!make_atom_map(*ucell_, symm, j, mem.atom_map))
            {
                // inconsistent operation set: fall back to identity-only
                // stars for every k (the unreduced-sum behavior)
                stars_.assign(nk, std::vector<StarMember>(1, StarMember()));
                ModuleBase::timer::end("DFPT_Q0", "build_stars");
                return;
            }
            stars_[ik].push_back(mem);
        }
    }
    ModuleBase::timer::end("DFPT_Q0", "build_stars");
}

void DFPT_Q0::rotate_tensor(const ModuleBase::Matrix3 &r, const ModuleBase::matrix &chi, double (&chi_rot)[9])
{
    ModuleBase::TITLE("DFPT_Q0", "rotate_tensor");
    ModuleBase::timer::Scope timer("DFPT_Q0", "rotate_tensor");
    const double cart[axes][axes] = {{r.e11, r.e12, r.e13}, {r.e21, r.e22, r.e23}, {r.e31, r.e32, r.e33}};
    for (int a = 0; a < axes; ++a)
    {
        for (int b = 0; b < axes; ++b)
        {
            double s = 0.0;
            for (int ap = 0; ap < axes; ++ap)
            {
                for (int bp = 0; bp < axes; ++bp)
                {
                    s += cart[a][ap] * cart[b][bp] * chi(ap, bp);
                }
            }
            chi_rot[axes * a + b] = s;
        }
    }
}

bool DFPT_Q0::valid_basis(const ModuleBase::matrix &wg, const psi::Psi<std::complex<double>> *states) const
{
    if (!pw_wfc_)
    {
        return false;
    }
    const DFPT_Pool pool(*pw_wfc_);
    const int nk = pool.max(wg.nr);
    const int bands = pool.max(wg.nc);
    const int atoms = ucell_ ? ucell_->nat : 0;
    const int nat = pool.max(atoms);
    const bool mesh = wg.c && wg.nr == nk && wg.nc == bands && nk > 0 && bands > 0;
    const bool cell = ucell_ && atoms == nat && nat > 0 && nat <= std::numeric_limits<int>::max() / tensor_size;
    const bool basis = pw_wfc_->npwk && pw_wfc_->nks == nk;
    const bool psi_ok = !states || (states->get_nk() == nk && states->get_nbands() == bands &&
                                       states->get_nbasis() >= pw_wfc_->npwk_max);
    bool invalid = !mesh || !basis || !cell || !psi_ok;
    bool empty = false;
    for (int ik = 0; ik < nk && !invalid; ++ik)
    {
        const int npw = pw_wfc_->npwk[ik];
        invalid = npw < 0 || npw > pw_wfc_->npwk_max;
        empty = empty || npw == 0;
    }
    if (pool.any(invalid))
    {
        return false;
    }
    // Local G lists may be empty, but every k must have a global basis.
    if (pool.any(empty))
    {
        for (int ik = 0; ik < nk; ++ik)
        {
            if (pool.max(pw_wfc_->npwk[ik]) == 0)
            {
                return false;
            }
        }
    }
    return true;
}

bool DFPT_Q0::electronic_chi(
    const ModuleBase::matrix &wg,
    const DFPT_PW_Data &response,
    bool electric_field,
    ModuleBase::matrix &chi)
{
    const DFPT_Pool pool(*pw_wfc_);
    const PositionAxes pos = position_axes(response);
    const int tensors = electric_field ? 1 : ucell_->nat;
    bool valid = valid_position(*pw_wfc_, wg, pos);
    build_stars(wg.nr);
    const ModuleBase::matrix zero(axes, axes);
    std::vector<ModuleBase::matrix> chi_k(wg.nr, zero);
    for (int iat = 0; iat < tensors && valid; ++iat)
    {
        for (int dir = 0; dir < axes && valid; ++dir)
        {
            const DFPT_PW_Data::DpsiView column =
                electric_field ? response.field_leg(dir) : response.disp_leg(iat, dir);
            valid = add_chi_column(*pw_wfc_, wg, pos, column, dir, chi_k);
        }
        if (valid)
        {
            add_star(stars_, chi_k, iat, electric_field, chi);
        }
    }
    // Star averaging and the image permutation are linear. Sum only the
    // electronic entries once, after every shard has finished every atom.
    const bool failed = !valid || !finite_tensor(chi);
    if (pool.any(failed))
    {
        return false;
    }
    const int count = tensors * tensor_size;
    pool.sum(chi.c, count);
    return true;
}

bool DFPT_Q0::compute_eps(const ModuleBase::matrix &wg, DFPT_PW_Data &response)
{
    ModuleBase::TITLE("DFPT_Q0", "compute_eps");
    ModuleBase::timer::Scope timer("DFPT_Q0", "compute_eps");
    response.set_dielectric({});
    if (!valid_basis(wg, nullptr))
    {
        return false;
    }
    const DFPT_Pool pool(*pw_wfc_);
    const double volume = ucell_->omega;
    const bool bad_volume = !std::isfinite(volume) || volume <= 0.0;
    if (pool.any(bad_volume))
    {
        return false;
    }
    ModuleBase::matrix eps(axes, axes);
    const bool electric_field = true;
    if (!electronic_chi(wg, response, electric_field, eps))
    {
        return false;
    }
    // Ry convention. wg already includes spin and the star multiplicity.
    const double scale = -16.0 * ModuleBase::PI / volume;
    eps *= scale;
    for (int a = 0; a < axes; ++a)
    {
        eps(a, a) += 1.0;
    }
    const bool invalid = !finite_tensor(eps);
    if (pool.any(invalid))
    {
        return false;
    }
    response.set_dielectric(eps);
    return true;
}

bool DFPT_Q0::compute_born(
    const psi::Psi<std::complex<double>> &psi, const ModuleBase::matrix &wg, DFPT_PW_Data &response)
{
    ModuleBase::TITLE("DFPT_Q0", "compute_born");
    ModuleBase::timer::Scope timer("DFPT_Q0", "compute_born");
    response.clear_born();
    if (!valid_basis(wg, &psi))
    {
        return false;
    }
    const DFPT_Pool pool(*pw_wfc_);
    const int nat = ucell_->nat;
    const int modes = axes * nat;
    ModuleBase::matrix charges(modes, axes);
    const bool electric_field = false;
    if (!electronic_chi(wg, response, electric_field, charges))
    {
        return false;
    }
    charges *= -2.0;
    for (int iat = 0; iat < nat; ++iat)
    {
        const int it = ucell_->iat2it[iat];
        const double zion = ucell_->atoms[it].ncpp.zv;
        for (int a = 0; a < axes; ++a)
        {
            const int row = axes * iat + a;
            charges(row, a) += zion;
        }
    }
    const bool invalid = !finite_tensor(charges);
    if (pool.any(invalid))
    {
        return false;
    }
    ModuleBase::matrix born(axes, axes);
    for (int iat = 0; iat < nat; ++iat)
    {
        const double *atom = charges.c + tensor_size * iat;
        std::copy_n(atom, tensor_size, born.c);
        response.set_born(iat, born);
    }
    return true;
}

} // namespace ModuleDFPT
