#pragma once
#include <atomic>
#include <functional>
#include <string>
#include <unordered_map>

namespace strixwin {

struct HttpRequest {
    std::string method;
    std::string path;    // path only (query stripped)
    std::string query;   // raw query string
    std::unordered_map<std::string, std::string> headers;  // lower-case keys
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
    bool is_sse = false;
    std::unordered_map<std::string, std::string> extra_headers;
    // Called with an emit callback; emit returns false on client disconnect. Each call emits one SSE 'data: ...' event.
    std::function<void(const std::function<bool(const std::string&)>&)> sse_runner;
};

class HttpServer {
public:
    using Handler = std::function<void(const HttpRequest&, HttpResponse&)>;

    ~HttpServer();
    void listen_and_run(const std::string& host, int port, Handler handler, std::atomic<bool>& stop_flag);
    void stop();

private:
    std::atomic<bool> running_{true};
    uintptr_t listen_socket_ = ~uintptr_t(0);
};

} // namespace strixwin
