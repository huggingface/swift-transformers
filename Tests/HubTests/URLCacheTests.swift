import Foundation
import Testing

@testable import Hub

#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
#if canImport(Glibc)
import Glibc
#elseif canImport(Darwin)
import Darwin
#endif

/// A URL cache keeps a request's headers and body in a file as plain text,
/// so tokens and private responses must not reach one.
@Suite("URL Cache Tests", .timeLimit(.minutes(2)))
struct URLCacheTests {
    private static let host = URL(string: "https://example.com")!

    private func makeHubApi(
        token: String = "hf_secret",
        endpoint: String? = nil,
        configure: (URLSessionConfiguration) -> Void = { _ in }
    ) -> (hubApi: HubApi, session: URLSession) {
        let configuration = URLSessionConfiguration.default
        configure(configuration)
        let session = URLSession(configuration: configuration)
        let hubApi = HubApi(
            cache: nil,
            hfToken: token,
            endpoint: endpoint ?? Self.host.absoluteString,
            urlSession: session
        )
        return (hubApi, session)
    }

    // MARK: - Request construction

    @Test("Anonymous GET and HEAD requests keep their headers and policy")
    func anonymousRequestsAreUnchanged() async throws {
        let policies: [URLRequest.CachePolicy] = [
            .useProtocolCachePolicy,
            .reloadIgnoringLocalCacheData,
            .returnCacheDataElseLoad,
            .returnCacheDataDontLoad,
        ]
        for policy in policies {
            let (hubApi, session) = makeHubApi(token: "") { $0.requestCachePolicy = policy }
            defer { session.invalidateAndCancel() }

            let getRequest = try await hubApi.makeGetRequest(for: Self.host)
            #expect(getRequest.value(forHTTPHeaderField: "Authorization") == nil)
            #expect(getRequest.value(forHTTPHeaderField: "Cache-Control") == nil)
            #expect(getRequest.cachePolicy == .useProtocolCachePolicy)

            let headRequest = try await hubApi.makeHeadRequest(for: Self.host, in: session.configuration)
            #expect(headRequest.httpMethod == "HEAD")
            #expect(headRequest.value(forHTTPHeaderField: "Authorization") == nil)
            #expect(headRequest.value(forHTTPHeaderField: "Cache-Control") == nil)
            #expect(headRequest.cachePolicy == .useProtocolCachePolicy)
        }
    }

    @Test("Authenticated GET and HEAD requests avoid the URL cache")
    func authenticatedRequestsAvoidURLCache() async throws {
        let policies: [URLRequest.CachePolicy] = [
            .useProtocolCachePolicy,
            .reloadIgnoringLocalCacheData,
            .returnCacheDataElseLoad,
        ]
        for policy in policies {
            let (hubApi, session) = makeHubApi(token: "hf_secret") { $0.requestCachePolicy = policy }
            defer { session.invalidateAndCancel() }

            let getRequest = try await hubApi.makeGetRequest(for: Self.host)
            #expect(getRequest.cachePolicy == .reloadIgnoringLocalCacheData)
            #expect(getRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")
            #expect(getRequest.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")

            let headRequest = try await hubApi.makeHeadRequest(for: Self.host, in: session.configuration)
            #expect(headRequest.httpMethod == "HEAD")
            #expect(headRequest.cachePolicy == .reloadIgnoringLocalCacheData)
            #expect(headRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")
            #expect(headRequest.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")
        }
    }

    @Test(
        "Session credential headers count as credentials",
        arguments: ["Authorization", "authorization", "Cookie", "cookie"]
    )
    func sessionCredentialHeadersAvoidURLCache(header: String) async throws {
        let (hubApi, session) = makeHubApi(token: "") {
            $0.httpAdditionalHeaders = [header: "hf_secret"]
        }
        defer { session.invalidateAndCancel() }

        let getRequest = try await hubApi.makeGetRequest(for: Self.host)
        #expect(getRequest.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(getRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")

        let headRequest = try await hubApi.makeHeadRequest(for: Self.host, in: session.configuration)
        #expect(headRequest.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(headRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")
    }

    @Test(
        "A user or password in the URL counts as credentials",
        arguments: ["hf_secret", "user:hf_secret", ":hf_secret"]
    )
    func urlCredentialsAvoidURLCache(userInfo: String) async throws {
        let url = try #require(URL(string: "https://\(userInfo)@example.com/file"))
        let (hubApi, session) = makeHubApi(token: "")
        defer { session.invalidateAndCancel() }

        let getRequest = try await hubApi.makeGetRequest(for: url)
        #expect(getRequest.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(getRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")

        let headRequest = try await hubApi.makeHeadRequest(for: url, in: session.configuration)
        #expect(headRequest.cachePolicy == .reloadIgnoringLocalCacheData)
        #expect(headRequest.value(forHTTPHeaderField: "Cache-Control") == "no-store")
    }

    @Test("Existing Cache-Control directives are preserved")
    func existingCacheControlDirectivesArePreserved() async throws {
        let (hubApi, session) = makeHubApi(token: "hf_secret") {
            $0.httpAdditionalHeaders = ["cache-control": "max-stale=60"]
        }
        defer { session.invalidateAndCancel() }

        let getRequest = try await hubApi.makeGetRequest(for: Self.host)
        #expect(getRequest.value(forHTTPHeaderField: "Cache-Control") == "max-stale=60, no-store")

        let (reloadHubApi, reloadSession) = makeHubApi(token: "hf_secret") {
            $0.requestCachePolicy = .reloadIgnoringLocalAndRemoteCacheData
        }
        defer { reloadSession.invalidateAndCancel() }

        let reloadRequest = try await reloadHubApi.makeGetRequest(for: Self.host)
        #expect(reloadRequest.value(forHTTPHeaderField: "Cache-Control") == "no-cache, no-store")
    }

    @Test("returnCacheDataDontLoad clears credentials on Apple platforms")
    func returnCacheDataDontLoadClearsCredentialsOnApplePlatforms() async throws {
        let (hubApi, session) = makeHubApi(token: "hf_secret") {
            $0.requestCachePolicy = .returnCacheDataDontLoad
        }
        defer { session.invalidateAndCancel() }

        let getRequest = try await hubApi.makeGetRequest(for: Self.host)
        let headRequest = try await hubApi.makeHeadRequest(for: Self.host, in: session.configuration)
        #if canImport(FoundationNetworking)
        #expect(getRequest.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")
        #expect(headRequest.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret")
        #else
        #expect(getRequest.cachePolicy == .returnCacheDataDontLoad)
        #expect(getRequest.value(forHTTPHeaderField: "Authorization") == "")
        #expect(getRequest.value(forHTTPHeaderField: "Cookie") == "")

        #expect(headRequest.cachePolicy == .returnCacheDataDontLoad)
        #expect(headRequest.value(forHTTPHeaderField: "Authorization") == "")
        #expect(headRequest.value(forHTTPHeaderField: "Cookie") == "")
        #endif
    }

    // MARK: - On-disk URLCache verification (Apple platforms)

    #if !canImport(FoundationNetworking)
    private final class TemporaryURLCache {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("HubURLCacheTests-\(UUID().uuidString)")
        let cache: URLCache

        init() throws {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            cache = URLCache(memoryCapacity: 1_000_000, diskCapacity: 10_000_000, directory: directory)
        }

        deinit {
            try? FileManager.default.removeItem(at: directory)
        }

        func makeSession(headers: [String: String] = [:], policy: URLRequest.CachePolicy? = nil) -> URLSession {
            let configuration = URLSessionConfiguration.default
            configuration.urlCache = cache
            configuration.httpAdditionalHeaders = headers
            if let policy {
                configuration.requestCachePolicy = policy
            }
            return URLSession(configuration: configuration)
        }

        /// Returns every byte in the cache's files, once all earlier responses are in them.
        ///
        /// `URLSession` writes responses in the background and in any order,
        /// so this waits for a response of its own, and then until the files stop changing.
        @discardableResult
        func contents() async throws -> Data {
            let server = try LocalHTTPServer { _ in
                .init(
                    status: 200,
                    headers: ["ETag": "\"marker\"", "Content-Type": "application/json"],
                    body: "{}"
                )
            }
            defer { server.stop() }
            let marker = "marker-\(UUID().uuidString)"
            var request = URLRequest(url: server.url.appending(path: "flush/\(marker)"))
            request.setValue(marker, forHTTPHeaderField: "Authorization")
            let session = makeSession()
            defer { session.invalidateAndCancel() }
            _ = try await session.data(for: request)

            var contents = Data()
            while true {
                try await Task.sleep(for: .seconds(1))
                let latest = allBytes()
                if latest == contents, latest.range(of: Data(marker.utf8)) != nil {
                    return latest
                }
                contents = latest
            }
        }

        private func allBytes() -> Data {
            let enumerator = FileManager.default.enumerator(at: directory, includingPropertiesForKeys: nil)
            var contents = Data()
            while let file = enumerator?.nextObject() as? URL {
                if let data = try? Data(contentsOf: file) {
                    contents.append(data)
                }
            }
            return contents
        }
    }

    @Test("Authenticated httpGet and httpHead stay out of the disk URL cache")
    func authenticatedHttpGetAndHeadStayOutOfDiskURLCache() async throws {
        let server = try LocalHTTPServer { request in
            if request.headers["if-none-match"] != nil {
                return .init(status: 304, headers: ["ETag": "\"etag\""])
            }
            switch request.path {
            case "/api/whoami-v2":
                return .init(
                    status: 200,
                    headers: ["ETag": "\"etag\"", "Content-Type": "application/json"],
                    body: #"{"name":"private_user_secret"}"#
                )
            case "/api/models/org/private-model/revision/main":
                let isAuth = request.headers["authorization"] != nil
                let filename = isAuth ? "private_weights_secret.safetensors" : "public.json"
                return .init(
                    status: 200,
                    headers: ["ETag": "\"etag\"", "Content-Type": "application/json"],
                    body: #"{"siblings":[{"rfilename":"\#(filename)"}]}"#
                )
            case "/org/private-model/resolve/main/file.json":
                return .redirect(307, to: "/api/resolve-cache/models/org/private-model/commit/file.json")
            case "/api/resolve-cache/models/org/private-model/commit/file.json":
                return .init(
                    status: 200,
                    headers: [
                        "ETag": "\"etag\"",
                        "X-Repo-Commit": "0123456789abcdef0123456789abcdef01234567",
                        "Content-Length": "16",
                    ],
                    body: request.method == "HEAD" ? "" : "public_body_data"
                )
            default:
                return .init(status: 404)
            }
        }
        defer { server.stop() }

        let tempCache = try TemporaryURLCache()

        // First populate the cache with anonymous responses to verify that subsequent
        // authenticated requests neither reuse nor rewrite those entries with the token.
        let anonymousSession = tempCache.makeSession()
        defer { anonymousSession.invalidateAndCancel() }
        let anonymousHub = HubApi(
            cache: nil,
            hfToken: "",
            endpoint: server.url.absoluteString,
            urlSession: anonymousSession
        )
        _ = try await anonymousHub.getFilenames(from: "org/private-model")
        _ = try await anonymousHub.httpGet(for: server.url.appending(path: "api/resolve-cache/models/org/private-model/commit/file.json"))
        _ = try await anonymousHub.getFileMetadata(url: server.url.appending(path: "org/private-model/resolve/main/file.json"))
        let warmupBytes = try await tempCache.contents()
        #expect(warmupBytes.range(of: Data("public_body_data".utf8)) != nil)

        // Now send authenticated requests for the same URLs + whoami.
        let authSession = tempCache.makeSession()
        defer { authSession.invalidateAndCancel() }
        let authHub = HubApi(
            cache: nil,
            hfToken: "hf_super_secret_token",
            endpoint: server.url.absoluteString,
            urlSession: authSession
        )
        let whoami = try await authHub.whoami()
        #expect(whoami.name.string() == "private_user_secret")

        let files = try await authHub.getFilenames(from: "org/private-model")
        #expect(files == ["private_weights_secret.safetensors"])

        let metadata = try await authHub.getFileMetadata(
            url: server.url.appending(path: "org/private-model/resolve/main/file.json")
        )
        #expect(metadata.etag == "etag")

        // Verify the redirected HEAD kept its method and no-store header.
        let redirectedHead = server.requests.last { $0.path == "/api/resolve-cache/models/org/private-model/commit/file.json" }
        #expect(redirectedHead?.method == "HEAD")
        #expect(redirectedHead?.headers["cache-control"] == "no-store")

        let diskBytes = try await tempCache.contents()
        for secret in ["hf_super_secret_token", "private_user_secret", "private_weights_secret.safetensors"] {
            #expect(
                diskBytes.range(of: Data(secret.utf8)) == nil,
                "URLCache on disk must not contain '\(secret)'"
            )
        }
    }

    @Test("Anonymous httpGet can still use the URL cache")
    func anonymousHttpGetCanStillUseURLCache() async throws {
        let server = try LocalHTTPServer { request in
            if request.headers["if-none-match"] != nil {
                return .init(status: 304, headers: ["ETag": "\"etag\""])
            }
            return .init(
                status: 200,
                headers: ["ETag": "\"etag\"", "Content-Type": "application/json"],
                body: #"{"ok":true}"#
            )
        }
        defer { server.stop() }

        let tempCache = try TemporaryURLCache()
        let session = tempCache.makeSession()
        defer { session.invalidateAndCancel() }
        let hubApi = HubApi(cache: nil, hfToken: "", endpoint: server.url.absoluteString, urlSession: session)
        let url = server.url.appending(path: "public.json")

        let (first, _) = try await hubApi.httpGet(for: url)
        #expect(String(decoding: first, as: UTF8.self) == #"{"ok":true}"#)
        try await tempCache.contents()

        // Second request with returnCacheDataDontLoad should succeed from cache with server stopped.
        server.stop()
        let offlineSession = tempCache.makeSession(policy: .returnCacheDataDontLoad)
        defer { offlineSession.invalidateAndCancel() }
        let offlineHub = HubApi(cache: nil, hfToken: "", endpoint: server.url.absoluteString, urlSession: offlineSession)
        let (cached, _) = try await offlineHub.httpGet(for: url)
        #expect(String(decoding: cached, as: UTF8.self) == #"{"ok":true}"#)
    }
    #endif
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
