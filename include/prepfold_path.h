#pragma once

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

inline std::filesystem::path resolve_prepfold_executable() {
    const char* home = std::getenv("PISCES_HOME");
    // read_symlink does not dereference a running executable replaced by a rebuild.
    auto executable = home && *home
        ? std::filesystem::path(home) / "bin/prepfoldzz"
        : std::filesystem::read_symlink("/proc/self/exe").parent_path() / "prepfoldzz";
    executable = std::filesystem::absolute(executable);
    if (!std::filesystem::is_regular_file(executable) || ::access(executable.c_str(), X_OK) != 0)
        throw std::runtime_error("Missing or non-executable prepfoldzz: " + executable.string());
    return executable;
}
