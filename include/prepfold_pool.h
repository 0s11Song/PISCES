#pragma once

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fcntl.h>
#include <iostream>
#include <spawn.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char **environ;

// Own only prepfold children; retain ownership until every submitted job is reaped.
class PrepfoldPool {
    struct Job { pid_t pid; std::string output, log; };
    size_t limit_;
    std::vector<Job> running_;
    size_t submitted_ = 0, completed_ = 0;

    void reap_one() {
        for (;;) {
            for (size_t i = 0; i < running_.size(); ++i) {
                int status = 0;
                pid_t pid = waitpid(running_[i].pid, &status, WNOHANG);
                if (pid == 0 || (pid < 0 && errno == EINTR)) continue;
                Job job = running_[i];
                running_.erase(running_.begin() + i);
                if (pid < 0) throw std::runtime_error("Cannot wait for prepfoldzz; see " + job.log);
                if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 ||
                    !std::filesystem::is_regular_file(job.output) || std::filesystem::file_size(job.output) == 0)
                    throw std::runtime_error("prepfoldzz failed for " + job.output + "; see " + job.log);
                ++completed_;
                std::cout << "[prepfoldzz] Completed " << completed_ << "/" << submitted_
                          << " submitted jobs; active=" << running_.size() << '\n' << std::flush;
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
public:
    explicit PrepfoldPool(size_t limit): limit_(limit) {
        if (limit == 0) throw std::runtime_error("--pool-size must be positive");
    }
    PrepfoldPool(const PrepfoldPool&) = delete;
    PrepfoldPool& operator=(const PrepfoldPool&) = delete;
    ~PrepfoldPool() {
        // On an export/spawn/child failure, finish and reap siblings before unwinding.
        for (const auto& job : running_) {
            int status;
            while (waitpid(job.pid, &status, 0) < 0 && errno == EINTR) {}
        }
    }
    void submit(std::vector<std::string> args, const std::string& output) {
        if (running_.size() >= limit_) reap_one();
        std::string log = output + ".log";
        std::vector<std::string> environment;
        for (char** entry = environ; *entry; ++entry)
            if (std::string(*entry).rfind("OMP_NUM_THREADS=", 0) != 0) environment.emplace_back(*entry);
        environment.emplace_back("OMP_NUM_THREADS=1");
        std::vector<char*> argv, envp;
        for (auto& arg : args) argv.push_back(arg.data());
        for (auto& entry : environment) envp.push_back(entry.data());
        argv.push_back(nullptr); envp.push_back(nullptr);
        posix_spawn_file_actions_t actions;
        int error = posix_spawn_file_actions_init(&actions);
        if (error) throw std::runtime_error("Cannot prepare prepfoldzz log: " + log);
        error = posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, log.c_str(), O_WRONLY|O_CREAT|O_TRUNC, 0666);
        if (!error) error = posix_spawn_file_actions_adddup2(&actions, STDOUT_FILENO, STDERR_FILENO);
        pid_t pid;
        if (!error) error = posix_spawn(&pid, args.front().c_str(), &actions, nullptr, argv.data(), envp.data());
        posix_spawn_file_actions_destroy(&actions);
        if (error) throw std::runtime_error("Cannot launch prepfoldzz (error " + std::to_string(error) + "); see " + log);
        running_.push_back({pid, output, log});
        ++submitted_;
    }
    void finish() { while (!running_.empty()) reap_one(); }
};
