#include "http_server.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <stdexcept>
#include <cstring>
#include <iostream>
#include <sstream>
#include <thread>
#include <vector>

namespace strixwin {

namespace {

std::string lower_copy(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

const char* status_text(int code) {
    switch (code) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 404: return "Not Found";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

bool send_all(SOCKET s, const char* data, size_t n) {
    size_t sent = 0;
    while (sent < n) {
        int r = send(s, data + sent, int(std::min<size_t>(n - sent, 65536)), 0);
        if (r <= 0) return false;
        sent += size_t(r);
    }
    return true;
}

bool send_all_str(SOCKET s, const std::string& text) { return send_all(s, text.data(), text.size()); }

void handle_client(SOCKET client, HttpServer::Handler handler) {
    BOOL one = TRUE;
    setsockopt(client, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
    DWORD rcv_timeout = 120000;
    setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_timeout), sizeof(rcv_timeout));

    std::string buf;
    buf.reserve(65536);
    char tmp[8192];

    while (true) {
        // Read headers
        size_t hdr_end = std::string::npos;
        while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 64 * 1024) { closesocket(client); return; }
            int r = recv(client, tmp, sizeof(tmp), 0);
            if (r <= 0) { closesocket(client); return; }
            buf.append(tmp, size_t(r));
        }

        std::string head = buf.substr(0, hdr_end);
        std::istringstream hs(head);
        std::string req_line;
        if (!std::getline(hs, req_line)) { closesocket(client); return; }
        if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

        HttpRequest req;
        {
            std::istringstream rl(req_line);
            std::string version;
            rl >> req.method >> req.path >> version;
            size_t qpos = req.path.find('?');
            if (qpos != std::string::npos) {
                req.query = req.path.substr(qpos + 1);
                req.path = req.path.substr(0, qpos);
            }
        }
        std::string line;
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            size_t c = line.find(':');
            if (c != std::string::npos) {
                std::string k = lower_copy(line.substr(0, c));
                std::string v = line.substr(c + 1);
                size_t b = 0, e = v.size();
                while (b < e && (v[b] == ' ' || v[b] == '\t')) ++b;
                while (e > b && (v[e - 1] == ' ' || v[e - 1] == '\t')) --e;
                req.headers[k] = v.substr(b, e - b);
            }
        }

        size_t content_len = 0;
        auto cl_it = req.headers.find("content-length");
        if (cl_it != req.headers.end()) content_len = size_t(std::strtoull(cl_it->second.c_str(), nullptr, 10));
        if (content_len > 64 * 1024 * 1024) { closesocket(client); return; }

        size_t body_start = hdr_end + 4;
        while (buf.size() < body_start + content_len) {
            int r = recv(client, tmp, sizeof(tmp), 0);
            if (r <= 0) { closesocket(client); return; }
            buf.append(tmp, size_t(r));
        }
        req.body = buf.substr(body_start, content_len);
        buf.erase(0, body_start + content_len);

        HttpResponse resp;
        try {
            handler(req, resp);
        } catch (const std::exception& e) {
            resp = HttpResponse();
            resp.status = 500;
            resp.content_type = "application/json";
            resp.body = std::string("{\"error\":{\"message\":\"internal error\",\"type\":\"server_error\"}}");
            (void)e;
        }

        if (resp.is_sse) {
            std::string hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\nAccess-Control-Allow-Origin: *\r\n\r\n";
            if (!send_all_str(client, hdr)) break;
            bool alive = true;
            auto emit = [&](const std::string& payload) -> bool {
                if (!alive) return false;
                std::string msg = "data: " + payload + "\n\n";
                alive = send_all_str(client, msg);
                return alive;
            };
            if (resp.sse_runner) resp.sse_runner(emit);
            send_all_str(client, "data: [DONE]\n\n");
            break;
        } else {
            std::string hdr = "HTTP/1.1 " + std::to_string(resp.status) + " " + status_text(resp.status) +
                              "\r\nContent-Type: " + resp.content_type +
                              "\r\nContent-Length: " + std::to_string(resp.body.size()) +
                              "\r\nConnection: keep-alive\r\nAccess-Control-Allow-Origin: *\r\n";
            for (const auto& kv : resp.extra_headers) hdr += kv.first + ": " + kv.second + "\r\n";
            hdr += "\r\n";
            if (!send_all_str(client, hdr) || !send_all_str(client, resp.body)) break;
            std::string conn;
            auto ci = req.headers.find("connection");
            if (ci != req.headers.end()) conn = lower_copy(ci->second);
            if (conn == "close") break;
        }
    }
    closesocket(client);
}

} // namespace

HttpServer::~HttpServer() { stop(); }

void HttpServer::stop() {
    running_ = false;
    if (listen_socket_ != ~uintptr_t(0)) {
        closesocket(static_cast<SOCKET>(listen_socket_));
        listen_socket_ = ~uintptr_t(0);
    }
}

void HttpServer::listen_and_run(const std::string& host, int port, Handler handler, std::atomic<bool>& stop_flag) {
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0)
        throw std::runtime_error("WSAStartup failed");

    SOCKET srv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (srv == INVALID_SOCKET) { WSACleanup(); throw std::runtime_error("socket() failed"); }
    BOOL reuse = TRUE;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (host == "0.0.0.0" || host.empty()) addr.sin_addr.s_addr = INADDR_ANY;
    else {
        if (InetPtonA(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            closesocket(srv); WSACleanup();
            throw std::runtime_error("Invalid listen host IP: " + host);
        }
    }
    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        int err = WSAGetLastError();
        closesocket(srv); WSACleanup();
        throw std::runtime_error("bind() failed on port " + std::to_string(port) + " WSA error " + std::to_string(err));
    }
    if (listen(srv, 64) != 0) {
        closesocket(srv); WSACleanup();
        throw std::runtime_error("listen() failed");
    }
    listen_socket_ = static_cast<uintptr_t>(srv);
    running_ = true;
    std::cout << "[strixwin] HTTP server listening on http://" << host << ":" << port << "\n" << std::flush;

    while (running_ && !stop_flag.load()) {
        SOCKET client = accept(srv, nullptr, nullptr);
        if (client == INVALID_SOCKET) {
            if (!running_ || stop_flag.load()) break;
            continue;
        }
        std::thread(handle_client, client, handler).detach();
    }
    closesocket(srv);
    listen_socket_ = ~uintptr_t(0);
    WSACleanup();
}

} // namespace strixwin
