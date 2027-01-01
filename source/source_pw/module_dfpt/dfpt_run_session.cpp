#include "dfpt_run_session.h"
#include "source_base/fs_compat.h"
#ifdef __MPI
#include "dfpt_validation.h"
#include "source_base/parallel_cell.h"
#include "source_base/parallel_common.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#endif

#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>

namespace ModuleDFPT
{
namespace
{
int make_private_directory(const std::string &path)
{
#ifdef _WIN32
    return ModuleBase::make_directory(path);
#else
    return mkdir(path.c_str(), 0700);
#endif
}

bool dyn_name(const std::string &name)
{
    if (name.size() <= 5 || name.substr(0, 5) != "dyn.q")
    {
        return false;
    }
    for (size_t i = 5; i < name.size(); ++i)
    {
        if (name[i] < '0' || name[i] > '9')
        {
            return false;
        }
    }
    return true;
}

bool regular_file(const std::string &path)
{
    struct stat info;
    return lstat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode);
}

bool owned_dyn(const std::string &path)
{
    if (!regular_file(path))
    {
        return false;
    }
    std::ifstream file(path);
    std::string first;
    std::string second;
    return static_cast<bool>(std::getline(file, first)) && static_cast<bool>(std::getline(file, second)) &&
           first == "Dynamical matrix file" && second.find("ABACUS DFPT output") == 0;
}

bool any_failure(bool failed)
{
#ifdef __MPI
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    if (world.size() > 1)
    {
        const int flag = failed;
        return world.max(flag) != 0;
    }
#endif
    return failed;
}

bool writer_ok(std::string &error)
{
#ifdef __MPI
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    if (world.size() > 1)
    {
        Parallel_Common::bcast_string(error);
    }
#endif
    return error.empty();
}
} // namespace

void DFPT_RunSession::record_read(const std::string &path) const
{
    std::cout << " DFPT session: read " << path << std::endl;
    if (running_log_ != nullptr)
    {
        (*running_log_) << " [rank " << rank_ << "] DFPT session: read " << path << std::endl;
    }
}

void DFPT_RunSession::record_file(const std::string &path) const
{
    if (running_log_ != nullptr)
    {
        (*running_log_) << " [rank " << rank_ << "] DFPT session: wrote " << path << std::endl;
    }
}

bool DFPT_RunSession::write_state(const char *state, const std::vector<std::string> &products)
{
    const std::string temporary = run_directory_ + "/state.next";
    std::ofstream file(temporary);
    file << "ABACUS DFPT session 1\nrun_id " << run_id_ << "\nstate " << state << "\nproduct_count " << products.size()
         << "\n";
    for (const std::string &product : products)
    {
        file << "product " << product << "\n";
    }
    file.close();
    const std::string destination = output_directory_ + "/dfpt.status";
    if (file.fail())
    {
        if (running_log_)
        {
            (*running_log_) << " [rank 0] Cannot write DFPT status file " << temporary << std::endl;
        }
        return false;
    }
    record_file(temporary);
    if (std::rename(temporary.c_str(), destination.c_str()) != 0)
    {
        return false;
    }
    record_file(destination);
    return true;
}

void DFPT_RunSession::mark_failed()
{
    const bool pending = state_ == State::Running || state_ == State::Verified;
    bool recorded = true;
    if (pending)
    {
        state_ = State::Failed;
        if (rank_ == 0)
        {
            recorded = write_state("Failed", {});
        }
    }
    // Even an idle peer must wait for the writer before terminating the job.
    const bool unwritten = !recorded;
    if (any_failure(unwritten) && rank_ == 0 && running_log_)
    {
        (*running_log_) << " [rank 0] Cannot record Failed in " << output_directory_ << "/dfpt.status" << std::endl;
    }
}

bool DFPT_RunSession::begin(
    const std::string &output_directory,
    int rank,
    std::ostream *running_log,
    std::string &error)
{
    error.clear();
#ifdef __MPI
    const ModuleBase::CommunicationDomain world = ModuleBase::world_comm_domain();
    const int world_size = world.size();
    const int single_rank = 1;
    const bool parallel = world_size > single_rank;
    if (parallel)
    {
        // Reject inconsistent callers before any rank can touch the output directory.
        const bool wrong_rank = rank != world.rank();
        const bool busy = state_ != State::Idle;
        const int invalid = wrong_rank || busy;
        const int any_invalid = world.max(invalid);
        if (any_invalid != 0)
        {
            error = "DFPT startup requires an idle session and the correct world rank on every process.";
            return false;
        }
    }
#endif

    const bool started = begin_local(output_directory, rank, running_log, error);
#ifdef __MPI
    if (parallel)
    {
        int threads = 1;
#ifdef _OPENMP
        const int local_threads = omp_get_max_threads();
        threads = world.max(local_threads);
#endif
        // Preserve a startup I/O error ahead of an unsupported launch.
        if (rank == 0 && started)
        {
            error = pw_rank_error(world_size, threads);
        }
        if (!writer_ok(error))
        {
            mark_failed();
            return false;
        }
    }
#endif
    return started;
}

bool DFPT_RunSession::begin_local(
    const std::string &output_dir,
    int rank,
    std::ostream *running_log,
    std::string &error)
{
    if (state_ != State::Idle)
    {
        error = "DFPT session is already initialized";
        return false;
    }
    rank_ = rank;
    running_log_ = running_log;
    if (rank_ != 0)
    {
        state_ = State::Running;
        return true;
    }
    char resolved[PATH_MAX];
    const char *path = output_dir.c_str();
    if (realpath(path, resolved) == nullptr)
    {
        error = "Cannot resolve the DFPT output directory: " + output_dir;
        return false;
    }
    output_directory_ = resolved;
    const std::string status_path = output_directory_ + "/dfpt.status";
    std::string previous;
    struct stat info;
    if (lstat(status_path.c_str(), &info) == 0)
    {
        if (!S_ISREG(info.st_mode))
        {
            error = "Refusing a non-regular DFPT status path; use a fresh output suffix: " + status_path;
            return false;
        }
        std::ifstream old(status_path);
        std::string header;
        std::string id_key;
        std::string id;
        std::string state_key;
        std::string state;
        std::getline(old, header);
        old >> id_key >> id >> state_key >> state;
        if (old.is_open())
        {
            record_read(status_path);
        }
        if (!old || header != "ABACUS DFPT session 1" || id_key != "run_id" || state_key != "state")
        {
            error = "Cannot establish ownership of the old status file; use a fresh output suffix: " + status_path;
            return false;
        }
        if (state != "Complete" && state != "Failed")
        {
            error = "An earlier DFPT session is incomplete or active; use a fresh output suffix: " + status_path;
            return false;
        }
        old.clear();
        old.seekg(0);
        std::ostringstream saved;
        saved << old.rdbuf();
        if (old.bad())
        {
            error = "Cannot preserve the previous DFPT status: " + status_path;
            return false;
        }
        previous = saved.str();
    }
    else if (errno != ENOENT)
    {
        error = "Cannot inspect the DFPT status path: " + status_path;
        return false;
    }
    const std::string pattern = output_directory_ + "/.dfpt-run-XXXXXX";
    std::vector<char> scratch(pattern.begin(), pattern.end());
    scratch.push_back('\0');
    char *created = mkdtemp(scratch.data());
    if (created == nullptr)
    {
        error = "Cannot create a private DFPT generation directory: " + output_directory_;
        return false;
    }
    run_directory_ = created;
    const size_t slash = run_directory_.find_last_of('/');
    run_id_ = run_directory_.substr(slash + 1);
    // Invalidate the previous Complete before archiving or GS setup.
    if (!write_state("Running", {}))
    {
        error = "Cannot establish the current DFPT Running status";
        return false;
    }
    state_ = State::Running;
    if (!previous.empty())
    {
        const std::string saved_path = run_directory_ + "/previous.status";
        std::ofstream saved(saved_path);
        saved << previous;
        saved.close();
        if (saved.fail())
        {
            error = "Cannot preserve the previous DFPT status: " + saved_path;
            return false;
        }
        record_file(saved_path);
    }
    staging_directory_ = run_directory_ + "/products";
    if (make_private_directory(staging_directory_) != 0)
    {
        error = "Cannot create DFPT staging directory: " + staging_directory_;
        return false;
    }
    if (!archive_previous_products(error))
    {
        return false;
    }
    std::cout << " DFPT run_id=" << run_id_ << " state=Running" << std::endl;
    return true;
}

bool DFPT_RunSession::archive_previous_products(std::string &error)
{
    DIR *directory = opendir(output_directory_.c_str());
    if (directory == nullptr)
    {
        error = "Cannot inspect old DFPT products: " + output_directory_;
        return false;
    }
    std::vector<std::string> names;
    errno = 0;
    for (dirent *entry = readdir(directory); entry != nullptr; entry = readdir(directory))
    {
        const std::string name = entry->d_name;
        if (dyn_name(name))
        {
            names.push_back(name);
        }
    }
    const int read_error = errno;
    const int close_error = closedir(directory);
    if (read_error != 0 || close_error != 0)
    {
        error = "Cannot finish reading the DFPT output directory";
        return false;
    }
    for (const std::string &name : names)
    {
        const std::string old_path = output_directory_ + "/" + name;
        record_read(old_path);
        if (!owned_dyn(old_path))
        {
            error = "Cannot establish ownership of an old dyn path; use a fresh output suffix: " + old_path;
            return false;
        }
    }
    const std::string history = run_directory_ + "/previous";
    if (!names.empty() && make_private_directory(history) != 0)
    {
        error = "Cannot create DFPT history directory: " + history;
        return false;
    }
    for (const std::string &name : names)
    {
        const std::string old_path = output_directory_ + "/" + name;
        const std::string archived_path = history + "/" + name;
        if (std::rename(old_path.c_str(), archived_path.c_str()) != 0)
        {
            error = "Cannot preserve the old DFPT product: " + old_path;
            return false;
        }
        record_file(archived_path);
    }
    return true;
}

bool DFPT_RunSession::verify(std::string &error)
{
    error.clear();
    const bool unready = state_ != State::Running;
    if (any_failure(unready))
    {
        error = "DFPT results cannot be verified in the current session state";
        return false;
    }
    if (rank_ == 0 && !write_state("Verified", {}))
    {
        error = "Cannot record verified DFPT results";
    }
    if (!writer_ok(error))
    {
        return false;
    }
    state_ = State::Verified;
    return true;
}

bool DFPT_RunSession::commit(int nq, bool write_dyn, std::string &error)
{
    error.clear();
    const bool unready = state_ != State::Verified || nq <= 0;
    if (any_failure(unready))
    {
        error = "DFPT publication requires verified results and a valid q count";
        return false;
    }
    if (rank_ == 0)
    {
        error = publish_dyn(nq, write_dyn);
    }
    if (!writer_ok(error))
    {
        return false;
    }
    state_ = State::Complete;
    return true;
}

std::string DFPT_RunSession::publish_dyn(int nq, bool write_dyn)
{
    std::vector<std::string> products;
    if (write_dyn)
    {
        for (int q = 0; q < nq; ++q)
        {
            const std::string name = "dyn.q" + std::to_string(q);
            const std::string staged = staging_directory_ + "/" + name;
            const std::string destination = output_directory_ + "/" + name;
            record_read(staged);
            if (!owned_dyn(staged))
            {
                return "Missing or invalid staged DFPT product: " + staged;
            }
            // link is an atomic no-overwrite publication on this filesystem;
            // all generation files were staged beneath the same output root.
            if (link(staged.c_str(), destination.c_str()) != 0)
            {
                return "Cannot publish DFPT product without overwriting another file: " + destination;
            }
            record_file(destination);
            if (unlink(staged.c_str()) != 0)
            {
                return "Cannot finish staging the DFPT product: " + staged;
            }
            products.push_back(name);
        }
    }
    if (!write_state("Complete", products))
    {
        return "Cannot commit DFPT Complete status after product publication";
    }
    // Report the public paths only after the whole generation is complete.
    // The writer's earlier diagnostics refer to temporary staging paths.
    for (const std::string &name : products)
    {
        std::cout << " DFPT_Write_Dyn: wrote " << output_directory_ << "/" << name << std::endl;
    }
    return {};
}
} // namespace ModuleDFPT
