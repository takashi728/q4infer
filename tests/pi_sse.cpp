// Run the production CLI on an OS-assigned port. Keep the HTTP/JSON assertions
// in an independent client so the server cannot validate its own wire encoding.
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
struct Server {
    pid_t pid;
    int fd;
    ~Server() {
        close(fd);
        kill(pid, SIGTERM);
        while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
        }
    }
};
int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::runtime_error("expected server, fixture, interpreter and client script");
    int startup[2];
    if (pipe(startup) < 0)
        throw std::runtime_error("pipe failed");
    auto child = fork();
    if (child == 0) {
        close(startup[0]);
        dup2(startup[1], STDOUT_FILENO);
        close(startup[1]);
        execl(argv[1], argv[1], "--model", argv[2], "--port", "0", "--ctx", "1024", "--spec", "hybrid",
              "--draft-tokens", "15", "--proposal-head", "optimized", nullptr);
        _exit(127);
    }
    if (child < 0)
        throw std::runtime_error("server fork failed");
    close(startup[1]);
    Server server{child, startup[0]};
    pollfd ready{server.fd, POLLIN, 0};
    if (poll(&ready, 1, 15000) <= 0)
        throw std::runtime_error("server startup timeout");
    std::string line;
    char c;
    while (read(server.fd, &c, 1) == 1 && c != '\n' && line.size() < 256)
        line += c;
    std::string prefix = "Listening on ";
    if (!line.starts_with(prefix))
        throw std::runtime_error("server failed to publish listening port");
    auto url = line.substr(prefix.size());
    auto client = fork();
    if (!client) {
        execl(argv[3], argv[3], argv[4], url.c_str(), nullptr);
        _exit(127);
    }
    if (client < 0)
        throw std::runtime_error("client fork failed");
    int status;
    while (waitpid(client, &status, 0) < 0)
        if (errno != EINTR)
            throw std::runtime_error("client wait failed");
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
