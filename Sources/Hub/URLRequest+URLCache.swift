import Foundation

#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

extension URLRequest {
    /// Keeps this request, which contains a secret, out of the session's URL cache.
    ///
    /// A URL cache stores a request's headers and body together with the response,
    /// in a file as plain text.
    /// The `no-store` directive alone doesn't prevent this:
    /// when the cache already has a response for the URL,
    /// `URLSession` stores it again with the headers of the request that it answers.
    /// So the request must not use a stored response either.
    ///
    /// On Apple platforms, a `GET` or `HEAD` request with the policy `returnCacheDataDontLoad`
    /// can still use a stored response.
    /// It never reaches the server, so it loses its credential headers instead.
    /// `URLSession` can send a request with another method despite that policy,
    /// so such a request keeps its headers and loads.
    /// FoundationNetworking ignores the policy and loads every request.
    ///
    /// The request keeps the cache directives that it would have otherwise.
    /// `URLSession` adds `no-cache` for `reloadIgnoringLocalAndRemoteCacheData`,
    /// but not to a request that already has a `Cache-Control` value.
    ///
    /// - Parameters:
    ///   - configuration: The configuration of the session that sends the request.
    ///   - policy: The caller's policy, or `nil` to use the policy of the configuration.
    mutating func keepOutOfURLCache(in configuration: URLSessionConfiguration, policy: CachePolicy? = nil) {
        let policy = policy ?? configuration.requestCachePolicy
        let directives =
            value(forHTTPHeaderField: "Cache-Control")
            ?? configuration.additionalHeader("Cache-Control")
            ?? (policy == .reloadIgnoringLocalAndRemoteCacheData ? "no-cache" : nil)
        setValue(
            [directives, "no-store"].compactMap { $0 }.joined(separator: ", "),
            forHTTPHeaderField: "Cache-Control"
        )
        #if !canImport(FoundationNetworking)
        let method = httpMethod ?? "GET"
        if policy == .returnCacheDataDontLoad, method == "GET" || method == "HEAD" {
            cachePolicy = policy
            // An empty value also replaces a header from the session's configuration.
            for field in credentialHeaderFields { setValue("", forHTTPHeaderField: field) }
            return
        }
        #endif
        cachePolicy = .reloadIgnoringLocalCacheData
    }

    /// Whether the request has a token or a cookie, or a user or a password in its URL.
    var hasCredentials: Bool {
        credentialHeaderFields.contains { value(forHTTPHeaderField: $0) != nil }
            || url?.user != nil || url?.password != nil
    }
}

extension URLSessionConfiguration {
    /// Whether the session adds a token or a cookie to each request.
    var hasCredentialHeaders: Bool {
        credentialHeaderFields.contains { additionalHeader($0) != nil }
    }

    /// Returns the value of a header that the session adds to each request.
    fileprivate func additionalHeader(_ field: String) -> String? {
        httpAdditionalHeaders?.first {
            ($0.key.base as? String)?.caseInsensitiveCompare(field) == .orderedSame
        }.map { "\($0.value)" }
    }
}

private let credentialHeaderFields = ["Authorization", "Cookie"]
