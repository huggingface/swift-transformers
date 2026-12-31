import Foundation
import XCTest

@testable import Hub

#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif

/// Tests relative same-origin redirect handling, cross-origin refusal,
/// and reliable follow-then-refuse behavior in `HubApi.httpHead`.
final class HeadRedirectTests: XCTestCase {
    func testHaveSameOrigin() throws {
        let cases: [(String, String, Bool)] = [
            ("https://example.com/a", "https://example.com/b?c=d", true),
            ("https://example.com", "HTTPS://EXAMPLE.com:443/", true),
            ("http://example.com:80", "http://example.com", true),
            ("http://example.com", "https://example.com", false),
            ("http://example.com:443", "https://example.com", false),
            ("https://example.com", "https://example.com:8443", false),
            ("https://example.com", "https://www.example.com", false),
            ("https://example.com", "/relative", false),
        ]
        for (first, second, expected) in cases {
            XCTAssertEqual(
                haveSameOrigin(try XCTUnwrap(URL(string: first)), try XCTUnwrap(URL(string: second))),
                expected,
                "\(first) vs \(second)"
            )
        }
    }

    func testHttpHeadFollowsRelativeRedirectsPreservingMethodAndHeaders() async throws {
        let server = try LocalHTTPServer { request in
            switch request.path {
            case "/org/model/resolve/main/config.json":
                return .redirect(307, to: "/api/resolve-cache/models/org/model/commit123/config.json")
            case "/org/model/resolve/main/alias.json":
                return .redirect(307, to: "target.json")
            default:
                return .init(
                    status: 200,
                    headers: [
                        "ETag": "\"abc123\"",
                        "X-Repo-Commit": "0123456789abcdef0123456789abcdef01234567",
                        "Content-Length": "42",
                    ]
                )
            }
        }
        defer { server.stop() }

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let hubApi = HubApi(
            cache: nil,
            hfToken: "hf_secret",
            endpoint: server.url.absoluteString,
            urlSession: session
        )

        let metadata = try await hubApi.getFileMetadata(
            url: server.url.appending(path: "org/model/resolve/main/config.json")
        )
        XCTAssertEqual(metadata.etag, "abc123")
        XCTAssertEqual(metadata.size, 42)
        XCTAssertEqual(
            URL(string: metadata.location)?.path,
            "/api/resolve-cache/models/org/model/commit123/config.json"
        )

        let siblingMetadata = try await hubApi.getFileMetadata(
            url: server.url.appending(path: "org/model/resolve/main/alias.json")
        )
        XCTAssertEqual(
            URL(string: siblingMetadata.location)?.path,
            "/org/model/resolve/main/target.json"
        )

        let received = server.requests
        XCTAssertEqual(received.count, 4)
        XCTAssertTrue(received.allSatisfy { $0.method == "HEAD" })
        XCTAssertTrue(received.allSatisfy { $0.headers["authorization"] == "Bearer hf_secret" })
    }

    func testHttpHeadRefusesCrossOriginAndProtocolRelativeRedirects() async throws {
        let cdn = try LocalHTTPServer { _ in
            .init(status: 200, headers: ["Content-Length": "999"])
        }
        defer { cdn.stop() }

        let hubServer = try LocalHTTPServer { [cdnURL = cdn.url, cdnPort = cdn.port] request in
            let location: String
            if request.path.hasSuffix("protocol-relative.bin") {
                location = "//127.0.0.1:\(cdnPort)/blob/weights.bin"
            } else {
                location = cdnURL.appending(path: "blob/weights.bin").absoluteString
            }
            return .init(
                status: 302,
                headers: [
                    "Location": location,
                    "X-Repo-Commit": "0123456789abcdef0123456789abcdef01234567",
                    "X-Linked-Etag": "\"linked-etag\"",
                    "X-Linked-Size": "12345",
                ]
            )
        }
        defer { hubServer.stop() }

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let hubApi = HubApi(
            cache: nil,
            hfToken: "hf_secret",
            endpoint: hubServer.url.absoluteString,
            urlSession: session
        )

        let absoluteMetadata = try await hubApi.getFileMetadata(
            url: hubServer.url.appending(path: "org/model/resolve/main/weights.bin")
        )
        XCTAssertEqual(absoluteMetadata.etag, "linked-etag")
        XCTAssertEqual(absoluteMetadata.size, 12345)
        XCTAssertEqual(absoluteMetadata.location, cdn.url.appending(path: "blob/weights.bin").absoluteString)

        let protocolRelativeMetadata = try await hubApi.getFileMetadata(
            url: hubServer.url.appending(path: "org/model/resolve/main/protocol-relative.bin")
        )
        XCTAssertEqual(protocolRelativeMetadata.etag, "linked-etag")
        XCTAssertEqual(protocolRelativeMetadata.location, "//127.0.0.1:\(cdn.port)/blob/weights.bin")

        XCTAssertTrue(cdn.requests.isEmpty, "Cross-origin redirect target must not be contacted")
    }

    func testHttpHeadHandlesRelativeRedirectFollowedByCrossOriginRedirectReliably() async throws {
        let cdn = try LocalHTTPServer { _ in .init(status: 200) }
        defer { cdn.stop() }

        let hubServer = try LocalHTTPServer { [cdnURL = cdn.url] request in
            if request.path == "/old-org/model/resolve/main/weights.bin" {
                return .redirect(307, to: "/new-org/model/resolve/main/weights.bin")
            }
            return .init(
                status: 302,
                headers: [
                    "Location": cdnURL.appending(path: "blob/weights.bin").absoluteString,
                    "X-Repo-Commit": "0123456789abcdef0123456789abcdef01234567",
                    "X-Linked-Etag": "\"two-hop-etag\"",
                    "X-Linked-Size": "4096",
                ]
            )
        }
        defer { hubServer.stop() }

        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let hubApi = HubApi(
            cache: nil,
            hfToken: "hf_secret",
            endpoint: hubServer.url.absoluteString,
            urlSession: session
        )
        let targetURL = hubServer.url.appending(path: "old-org/model/resolve/main/weights.bin")

        // Repeat to exercise the intermittent Apple URLSession bug when a refused redirect
        // follows an earlier redirect.
        for _ in 0..<150 {
            let metadata = try await hubApi.getFileMetadata(url: targetURL)
            XCTAssertEqual(metadata.etag, "two-hop-etag")
            XCTAssertEqual(metadata.size, 4096)
            XCTAssertEqual(metadata.location, cdn.url.appending(path: "blob/weights.bin").absoluteString)
        }
        XCTAssertTrue(cdn.requests.isEmpty)
    }
}

// MARK: - Minimal loopback HTTP server for deterministic tests

private final class LocalHTTPServer: @unchecked Sendable {
    struct Request: Sendable {
        var method: String
        var path: String
        var headers: [String: String]
        var body: String
    }

    struct Response: Sendable {
        var status = 200
        var headers: [String: String] = [:]
        var body = ""

        static func redirect(_ status: Int, to location: String) -> Response {
            Response(status: status, headers: ["Location": location])
        }
    }

    let port: UInt16
    private let listener: Int32
    private let handler: @Sendable (Request) -> Response
    private let lock = NSLock()
    private var received: [Request] = []
    private var isStopped = false

    init(handler: @escaping @Sendable (Request) -> Response) throws {
        let listener = Self.makeSocket()
        var address = Self.address(port: 0)
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let result = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { address in
                guard bind(listener, address, length) == 0, listen(listener, 64) == 0 else { return Int32(-1) }
                return getsockname(listener, address, &length)
            }
        }
        guard result == 0 else {
            close(listener)
            throw POSIXError(.EADDRNOTAVAIL)
        }
        self.port = UInt16(bigEndian: address.sin_port)
        self.listener = listener
        self.handler = handler
        Thread { [self] in serve() }.start()
    }

    var url: URL { URL(string: "http://127.0.0.1:\(port)")! }

    var requests: [Request] { lock.withLock { received } }

    func stop() {
        let shouldWake = lock.withLock {
            if isStopped { return false }
            isStopped = true
            return true
        }
        guard shouldWake else { return }
        let connection = Self.makeSocket()
        var address = Self.address(port: port)
        _ = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(connection, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        close(connection)
    }

    private static func makeSocket() -> Int32 {
        #if canImport(Glibc)
        socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
        #else
        socket(AF_INET, SOCK_STREAM, 0)
        #endif
    }

    private static func address(port: UInt16) -> sockaddr_in {
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        address.sin_port = port.bigEndian
        return address
    }

    private func serve() {
        defer { close(listener) }
        while true {
            let connection = accept(listener, nil, nil)
            guard connection >= 0 else { return }
            defer { close(connection) }
            guard !lock.withLock({ isStopped }) else { return }
            guard let request = readRequest(from: connection) else { continue }
            lock.withLock { received.append(request) }
            let response = handler(request)
            var headers = response.headers
            headers["Connection"] = "close"
            if headers["Content-Length"] == nil && headers["content-length"] == nil {
                headers["Content-Length"] = "\(response.body.utf8.count)"
            }
            let wireBody = request.method == "HEAD" ? "" : response.body
            let text =
                "HTTP/1.1 \(response.status) Response\r\n"
                + headers.map { "\($0.key): \($0.value)\r\n" }.joined() + "\r\n" + wireBody
            _ = Array(text.utf8).withUnsafeBytes { send(connection, $0.baseAddress, $0.count, 0) }
        }
    }

    private func readRequest(from connection: Int32) -> Request? {
        var data = Data()
        var buffer = [UInt8](repeating: 0, count: 16 * 1024)
        func readMore() -> Bool {
            guard data.first != 0x16 else { return false }
            let count = recv(connection, &buffer, buffer.count, 0)
            guard count > 0 else { return false }
            data.append(contentsOf: buffer[..<count])
            return true
        }

        let separator = Data("\r\n\r\n".utf8)
        while data.range(of: separator) == nil {
            guard readMore() else { return nil }
        }
        guard let end = data.range(of: separator) else { return nil }
        let lines = String(decoding: data[..<end.lowerBound], as: UTF8.self).components(separatedBy: "\r\n")
        let requestLine = lines[0].split(separator: " ")
        guard requestLine.count == 3 else { return nil }
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] =
                line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let length = headers["content-length"].flatMap(Int.init) ?? 0
        while data.count - end.upperBound < length, readMore() {}
        return Request(
            method: String(requestLine[0]),
            path: String(requestLine[1]),
            headers: headers,
            body: String(decoding: data[end.upperBound...], as: UTF8.self)
        )
    }
}
