// ============================================================
// QList: q-point mesh generation and star reduction.
// ============================================================

#include "qlist.h"

#include "source_base/fs_compat.h"
#include <iostream>
#include <limits>
#include <sstream>

#include "module_symmetry/symmetry.h"
#include "source_base/global_function.h"
#include "source_base/global_variable.h"
#include "source_base/formatter.h"
#include "source_base/tool_quit.h"
#include "unitcell.h"
#include <cassert>

namespace ModuleCell {

namespace
{
// Keep a missing weight or interpolation count from consuming the next q point.
template <typename T>
bool read_qpoint(std::ifstream &ifq, ModuleBase::Vector3<double> &qvec, T &weight_or_count)
{
    std::string qline;
    ifq >> std::ws;
    if (!std::getline(ifq, qline))
    {
        return false;
    }
    std::istringstream row(qline);
    row >> qvec.x >> qvec.y >> qvec.z >> weight_or_count;
    return !row.fail();
}
} // namespace

QList::QList() {}

QList::~QList() {}

void QList::generate_mesh(UnitCell& ucell, ModuleSymmetry::Symmetry& symm,
                          const std::vector<int>& mp_grid, bool use_irreps) {
    if (mp_grid.size() != 3)
    {
        ModuleBase::WARNING_QUIT("QList::generate_mesh", "mp_grid must have three components.");
    }

    this->is_mp = true;
    this->nmp[0] = mp_grid[0];
    this->nmp[1] = mp_grid[1];
    this->nmp[2] = mp_grid[2];

    // Gamma-centered Monkhorst-Pack q mesh (k_type = 0), zero offset.
    const double offset[3] = {0.0, 0.0, 0.0};
    this->Monkhorst_Pack(this->nmp, offset, 0);

    this->nkstot_nospin = this->nkstot;
    this->nks = this->nkstot;

    // Star reduction: always use symmetry, always include the -q partner.
    const bool use_symm = true;
    bool match = true;
    this->reduce_qmesh(ucell, symm, use_symm, match);
    if (!match)
    {
        ModuleBase::WARNING("QList::generate_mesh",
                            "Reciprocal lattice is incompatible with the real-space lattice. "
                            "Falling back to the unreduced q-point mesh.");
        this->nkstot = this->nks = this->nkstot_nospin;
    }

    // weights sum to 1 (average over the full Brillouin zone)
    this->normalize_wk(1);

    // Cartesian coordinates of the reduced q-point list (from the direct ones).
    // The reciprocal lattice is stored in ucell.G (columns are the reciprocal
    // primitive vectors), so q_cart = q_direct * G.
    this->kvec_d2c(ucell.G);
    this->kc_done = true;

    // little-group irreducible-representation data (opt-in)
    if (use_irreps)
    {
        this->get_irreps(ucell, symm);
    }
    else
    {
        this->nirr_.clear();
        this->irrep_modes_.clear();
    }
}

void QList::reject_qfile(const std::string &reason)
{
    ModuleBase::WARNING("QList::read_from_file", reason);
    this->nkstot = 0;
    this->nkstot_nospin = 0;
    this->nks = 0;
    this->is_mp = false;
    this->kc_done = false;
    this->kd_done = false;
    this->renew(this->nkstot);
    this->kl_segids.clear();
    this->nirr_.clear();
    this->irrep_modes_.clear();
}

void QList::read_from_file(const std::string& filename, UnitCell& ucell) {
    std::ifstream ifq(filename.c_str());
    if (!ifq)
    {
        this->reject_qfile("Can not find the q-points file.");
        return;
    }

    std::string word;
    bool found_header = false;
    const std::streamsize line_limit = std::numeric_limits<std::streamsize>::max();
    while (ifq >> word)
    {
        ifq.ignore(line_limit, '\n');
        found_header = word == "Q_POINTS" || word == "QPOINTS" || word == "Q";
        if (found_header)
        {
            break;
        }
    }
    if (!found_header)
    {
        this->reject_qfile("symbol Q_POINTS not found.");
        return;
    }

    std::string qword;
    ModuleBase::GlobalFunc::READ_VALUE(ifq, this->nkstot);
    this->k_nkstot = this->nkstot;
    ModuleBase::GlobalFunc::READ_VALUE(ifq, qword);
    if (!ifq)
    {
        this->reject_qfile("Invalid q-point count or missing coordinate type.");
        return;
    }
    this->k_kword = qword;

    const int max_qpoints = 100000;
    if (this->nkstot < 0 || this->nkstot > max_qpoints)
    {
        this->reject_qfile("nkstot is negative or greater than MAX_QPOINTS.");
        return;
    }

    const bool line_direct = qword == "Line_Direct" || qword == "L" || qword == "Line";
    const bool line_cart = qword == "Line_Cartesian";
    const bool is_line = line_direct || line_cart;
    const bool cartesian = line_cart || qword == "Cartesian" || qword == "C";
    this->is_mp = this->nkstot == 0;
    this->kl_segids.clear();
    if (this->is_mp)
    {
        const bool use_mp = qword == "Monkhorst-Pack" || qword == "MP" || qword == "mp";
        const bool valid_mesh = use_mp || qword == "Gamma";
        if (!valid_mesh)
        {
            this->reject_qfile("neither Gamma nor Monkhorst-Pack.");
            return;
        }

        ifq >> this->nmp[0] >> this->nmp[1] >> this->nmp[2];
        // Check each dimension before multiplying: a negative pair has a
        // positive product, and the product itself can overflow even in 64-bit.
        const bool dims_positive = this->nmp[0] > 0 && this->nmp[1] > 0 && this->nmp[2] > 0;
        const bool product_fits_int =
            dims_positive && this->nmp[0] <= std::numeric_limits<int>::max() / this->nmp[1]
            && this->nmp[0] * this->nmp[1] <= std::numeric_limits<int>::max() / this->nmp[2];
        if (!ifq || !dims_positive || !product_fits_int)
        {
            this->reject_qfile("invalid Monkhorst-Pack grid dimensions in the q-points file.");
            return;
        }
        double q_offset[3];
        if (!(ifq >> q_offset[0] >> q_offset[1] >> q_offset[2]))
        {
            this->reject_qfile("Missing q-point offsets in the q-points file.");
            return;
        }

        // Reuse the unshifted mesh and its weights. On shifted axes combine
        // the integer terms first so cancellation cannot erase a small offset.
        const double no_offset[3] = {};
        const int q_type = use_mp ? 1 : 0;
        this->Monkhorst_Pack(this->nmp, no_offset, q_type);
        const int stride[3] = {1, this->nmp[0], this->nmp[0] * this->nmp[1]};
        for (int axis = 0; axis < 3; ++axis)
        {
            if (q_offset[axis] == 0.0)
            {
                continue;
            }
            const int nq_axis = this->nmp[axis];
            const double divisor = use_mp ? 2.0 * nq_axis : nq_axis;
            for (int iq = 0; iq < this->nkstot; ++iq)
            {
                const int axis_index = iq / stride[axis] % nq_axis;
                const double q_index = use_mp ? 2.0 * axis_index + 1.0 - nq_axis : axis_index;
                this->kvec_d[iq][axis] = (q_index + q_offset[axis]) / divisor;
            }
        }
    }
    else // explicit list or line path
    {
        const bool direct = line_direct || qword == "Direct" || qword == "D";
        const bool valid_coords = cartesian || direct;
        if (!valid_coords)
        {
            this->reject_qfile("neither Cartesian nor Direct qpoint.");
            return;
        }
        std::vector<ModuleBase::Vector3<double>> &qvec = cartesian ? this->kvec_c : this->kvec_d;
        if (is_line)
        {
            this->interpolate_q_between(ifq, qvec);
            for (double &weight : wk)
            {
                weight = 1.0;
            }
        }
        else
        {
            this->renew(this->nkstot);
            for (int iq = 0; iq < this->nkstot; ++iq)
            {
                if (!read_qpoint(ifq, qvec[iq], wk[iq]))
                {
                    this->reject_qfile("Invalid q-point coordinates or weight.");
                    return;
                }
            }
        }
    }

    this->nkstot_nospin = this->nkstot;
    this->nks = this->nkstot;

    if (cartesian)
    {
        this->kvec_c2d(ucell.latvec);
    }
    else
    {
        // Even tiny QFILE components can select a finite-q response.
        for (int iq = 0; iq < this->nkstot; ++iq)
        {
            this->kvec_c[iq] = this->kvec_d[iq] * ucell.G;
        }
    }
    this->kc_done = true;
    this->kd_done = true;

    // weights: a mesh or explicit list is normalized to sum 1; a line path
    // keeps its unnormalized weights (each point weight 1)
    if (!is_line)
    {
        const int q_degeneracy = 1;
        this->normalize_wk(q_degeneracy);
    }

    if (GlobalV::MY_RANK == 0)
    {
        const std::string qfile_path = ModuleBase::absolute_path_for_log(filename);
        const std::string read_msg = "Rank 0 read QFILE " + qfile_path;
        std::cout << read_msg << std::endl;
        GlobalV::ofs_running << read_msg << std::endl;
    }

    // no symmetry reduction (no symmetry object in this interface), so no
    // little-group irrep decomposition either; the DFPT driver requires at
    // least the fallback fully-symmetric placeholder (nirr = 1, empty mode
    // basis -> solve the full 3N displacement basis)
    this->nirr_.assign(this->nkstot, 1);
    this->irrep_modes_.assign(this->nkstot, std::vector<std::vector<int>>(1));
}

void QList::interpolate_q_between(std::ifstream& ifq, std::vector<ModuleBase::Vector3<double>>& qvec) {
    const int nqs_special = this->nkstot;
    std::vector<int> nql(nqs_special, 0);
    std::vector<ModuleBase::Vector3<double>> qs(nqs_special);

    // recalculate nkstot
    this->nkstot = 0;
    int qpt_segid = 0;
    for (int iqs = 0; iqs < nqs_special; ++iqs)
    {
        if (!read_qpoint(ifq, qs[iqs], nql[iqs]))
        {
            ModuleBase::WARNING_QUIT("QList::interpolate_q_between", "Invalid line-mode q-point or count.");
        }
        if (nql[iqs] <= 0)
        {
            ModuleBase::WARNING_QUIT("QList::interpolate_q_between",
                                     "Line-mode interpolation counts must be positive.");
        }
        if (nql[iqs] > std::numeric_limits<int>::max() - this->nkstot)
        {
            ModuleBase::WARNING_QUIT("QList::interpolate_q_between", "Too many interpolated q-points.");
        }
        this->nkstot += nql[iqs];
        if ((nql[iqs] == 1) && (iqs != (nqs_special - 1)))
        {
            ++qpt_segid;
        }
        this->kl_segids.push_back(qpt_segid);
    }
    if (nql[nqs_special - 1] != 1)
    {
        ModuleBase::WARNING_QUIT("QList::interpolate_q_between",
                                 "The final line-mode q-point must have an interpolation count of 1.");
    }

    this->renew(this->nkstot);

    int count = 0;
    for (int iqs = 1; iqs < nqs_special; ++iqs)
    {
        double dxs = (qs[iqs].x - qs[iqs - 1].x) / nql[iqs - 1];
        double dys = (qs[iqs].y - qs[iqs - 1].y) / nql[iqs - 1];
        double dzs = (qs[iqs].z - qs[iqs - 1].z) / nql[iqs - 1];
        for (int is = 0; is < nql[iqs - 1]; ++is)
        {
            qvec[count].x = qs[iqs - 1].x + is * dxs;
            qvec[count].y = qs[iqs - 1].y + is * dys;
            qvec[count].z = qs[iqs - 1].z + is * dzs;
            ++count;
        }
    }
    qvec[count].x = qs[nqs_special - 1].x;
    qvec[count].y = qs[nqs_special - 1].y;
    qvec[count].z = qs[nqs_special - 1].z;
    ++count;
    assert(count == this->nkstot);
}

void QList::print_qlists(std::ofstream& ofs) const {
    ModuleBase::TITLE("QList", "print_qlists");
    const int nq = this->nks;
    if (this->nkstot < nq)
    {
        ModuleBase::WARNING_QUIT("QList::print_qlists", "nkstot < nks");
    }
    std::string table;
    table += " Q-POINTS CARTESIAN COORDINATES\n";
    table += FmtCore::format("%8s%12s%12s%12s%8s\n", "QPOINTS", "CARTESIAN_X", "CARTESIAN_Y", "CARTESIAN_Z", "WEIGHT");
    for (int i = 0; i < nq; i++)
    {
        table += FmtCore::format("%8d%12.8f%12.8f%12.8f%8.4f\n",
                                 i + 1,
                                 this->kvec_c[i].x,
                                 this->kvec_c[i].y,
                                 this->kvec_c[i].z,
                                 this->wk[i]);
    }
    ofs << "\n" << table << std::endl;

    table.clear();
    table += " Q-POINTS DIRECT COORDINATES\n";
    table += FmtCore::format("%8s%12s%12s%12s%8s\n", "QPOINTS", "DIRECT_X", "DIRECT_Y", "DIRECT_Z", "WEIGHT");
    for (int i = 0; i < nq; i++)
    {
        table += FmtCore::format("%8d%12.8f%12.8f%12.8f%8.4f\n",
                                 i + 1,
                                 this->kvec_d[i].x,
                                 this->kvec_d[i].y,
                                 this->kvec_d[i].z,
                                 this->wk[i]);
    }
    ofs << "\n" << table << std::endl;
    return;
}

std::vector<int> QList::get_irrep_modes(int q_idx, int irrep_idx) const {
    if (q_idx < 0 || q_idx >= static_cast<int>(this->nirr_.size()))
    {
        return std::vector<int>();
    }
    if (irrep_idx < 0 || irrep_idx >= this->nirr_[q_idx])
    {
        return std::vector<int>();
    }
    return this->irrep_modes_[q_idx][irrep_idx];
}

void QList::reduce_by_symmetry(const UnitCell& ucell,
                               const ModuleSymmetry::Symmetry& symm,
                               bool use_symm,
                               std::string& skpt,
                               bool& match,
                               const int my_rank,
                               std::ofstream& ofs_running) {
    (void)skpt;
    (void)my_rank;
    (void)ofs_running;
    this->reduce_qmesh(ucell, symm, use_symm, match);
}

void QList::reduce_qmesh(
    const UnitCell &ucell,
    const ModuleSymmetry::Symmetry &symm,
    const bool use_symm,
    bool &match)
{
    // q-points are spin-free: build the point-group operations and always
    // double them by the time-reversal operation -q (no magnetic group).
    std::vector<ModuleBase::Matrix3> kgmatrix(48 * 2);
    ModuleBase::Matrix3 inv(-1, 0, 0, 0, -1, 0, 0, 0, -1);

    ModuleBase::Matrix3 q_vec; // k-lattice basis of the q mesh
    int nrotkm = 0;
    if (!this->build_star_ops(ucell, symm, use_symm, q_vec, kgmatrix, nrotkm))
    {
        match = false;
        return;
    }
    if (nrotkm == 0)
    {
        // no operations to apply: the mesh stays unreduced
        match = true;
        return;
    }

    bool include_inv = false;
    for (int i = 0; i < nrotkm; ++i)
    {
        if (kgmatrix[i] == inv)
        {
            include_inv = true;
            break;
        }
    }
    if (!include_inv)
    {
        for (int i = 0; i < nrotkm; ++i)
        {
            kgmatrix[i + nrotkm] = inv * kgmatrix[i];
        }
        nrotkm *= 2;
    }

    std::vector<ModuleBase::Matrix3> kkmatrix(nrotkm);
    symm.gmatrix_convert(kgmatrix.data(), kkmatrix.data(), nrotkm, ucell.G, q_vec);

    std::vector<ModuleBase::Vector3<double>> qvec_ibz;
    std::vector<double> wk_ibz;
    std::vector<int> ibz_index;
    std::vector<int> ibz2bz;
    this->reduce_ibz(kgmatrix.data(), nrotkm, ucell.G, q_vec, kkmatrix.data(), symm.epsilon, qvec_ibz, wk_ibz, ibz_index, ibz2bz);

    // update the reduced q-point list (no spin expansion)
    const int nq_ibz = qvec_ibz.size();
    this->nkstot = this->nks = nq_ibz;
    this->kvec_d.resize(this->nkstot);
    this->wk.resize(this->nkstot);
    for (int i = 0; i < this->nkstot; ++i)
    {
        this->kvec_d[i] = qvec_ibz[i];
        this->wk[i] = wk_ibz[i];
    }
    this->kd_done = true;
    this->kc_done = false;

    match = true;
    return;
}

void QList::get_irreps(const UnitCell& ucell, const ModuleSymmetry::Symmetry& symm) {
    (void)ucell;

    // Decompose each q-point via its little group (placeholder: one
    // fully-symmetric A1 irrep per q-point; the LittleGroup projection-operator
    // basis is filled in a later iteration).
    this->nirr_.assign(this->nkstot, 0);
    this->irrep_modes_.assign(this->nkstot, std::vector<std::vector<int>>());
    for (int iq = 0; iq < this->nkstot; ++iq)
    {
        this->little_group_.set_q(this->kvec_d[iq], symm);
        this->nirr_[iq] = this->little_group_.get_nirr();
        this->irrep_modes_[iq].resize(this->nirr_[iq]);
        for (int iirr = 0; iirr < this->nirr_[iq]; ++iirr)
        {
            this->irrep_modes_[iq][iirr] = this->little_group_.get_mode_basis(iirr);
        }
    }
}

} // namespace ModuleCell