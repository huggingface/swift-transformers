//
//  Decoder.swift
//
//
//  Created by Pedro Cuenca on 17/7/23.
//

import Foundation
import Hub

/// A protocol for decoding operations that convert tokens back to readable text.
///
/// Decoders handle the reverse transformation of tokens into human-readable text,
/// performing operations like removing special prefixes, converting byte representations
/// back to characters, and joining token pieces into words.
public protocol Decoder {
    /// Decodes tokens back into text components.
    ///
    /// - Parameter tokens: The token strings to decode
    /// - Returns: An array of decoded text components
    func decode(tokens: [String]) -> [String]

    /// Function call syntax for token decoding.
    ///
    /// - Parameter tokens: The token strings to decode
    /// - Returns: An array of decoded text components
    func callAsFunction(tokens: [String]) -> [String]

    /// Initializes the decoder from configuration.
    ///
    /// - Parameter config: The configuration for this decoder
    /// - Throws: An error if a configured regular expression cannot be compiled.
    init(config: Config) throws
}

extension Decoder {
    func callAsFunction(tokens: [String]) -> [String] {
        decode(tokens: tokens)
    }
}

enum DecoderType: String {
    case Sequence
    case WordPiece
    case ByteLevel
    case Replace
    case ByteFallback
    case Fuse
    case Strip
    case Metaspace
    case Unknown = ""
}

struct DecoderFactory {
    static func fromConfig(config: Config?, addedTokens: Set<String>? = nil) throws -> Decoder? {
        // TODO: not sure if we need to include `addedTokens` in all the decoder initializers (and the protocol)
        guard let config else { return nil }
        guard let typeName = config.type.string() else { return nil }
        let type = DecoderType(rawValue: typeName)
        switch type {
        case .Sequence: return try DecoderSequence(config: config)
        case .ByteLevel: return ByteLevelDecoder(config: config, addedTokens: addedTokens)
        case .Replace: return try ReplaceDecoder(config: config)
        case .ByteFallback: return ByteFallbackDecoder(config: config)
        case .Fuse: return FuseDecoder(config: config)
        case .Strip: return StripDecoder(config: config)
        case .Metaspace: return MetaspaceDecoder(config: config)
        case .WordPiece: return WordPieceDecoder(config: config)
        default: fatalError("Unsupported Decoder type: \(typeName)")
        }
    }
}

class WordPieceDecoder: Decoder {
    let prefix: String
    let cleanup: Bool

    /// https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/wordpiece.rs#L31
    private let re = try! NSRegularExpression(pattern: "\\s(\\.|\\?|\\!|\\,|'\\s|n't|'m|'s|'ve|'re)", options: [])

    required init(config: Config) {
        guard let prefix = config.prefix.string() else { fatalError("Missing `prefix` configuration for WordPieceDecoder.") }
        self.prefix = prefix
        cleanup = config.cleanup.boolean(or: false)
    }

    func decode(tokens: [String]) -> [String] {
        guard let first = tokens.first else { return [] }
        let firstToken = cleanup ? cleanUpTokenization(first) : first
        return [firstToken]
            + tokens.dropFirst().map { token in
                let token = token.hasPrefix(prefix) ? token.replacingCharacters(in: token.range(of: prefix)!, with: "") : " \(token)"
                return cleanup ? cleanUpTokenization(token) : token
            }
    }

    /// https://github.com/huggingface/tokenizers/blob/main/tokenizers/src/decoders/wordpiece.rs#L40
    private func cleanUpTokenization(_ token: String) -> String {
        let range = NSRange(location: 0, length: token.utf16.count)
        return re.stringByReplacingMatches(in: token, options: [], range: range, withTemplate: "$1")
            .replacingOccurrences(of: " do not", with: " don't")
    }
}

class DecoderSequence: Decoder {
    let decoders: [Decoder]

    required init(config: Config) throws {
        guard let configs = config.decoders.array() else { fatalError("No decoders in Sequence") }
        decoders = try configs.compactMap { try DecoderFactory.fromConfig(config: $0) }
    }

    func decode(tokens: [String]) -> [String] {
        decoders.reduce(tokens) { current, decoder in
            decoder(tokens: current)
        }
    }
}

class ByteLevelDecoder: Decoder {
    let addedTokens: Set<String>

    required init(config: Config) {
        addedTokens = []
    }

    init(config: Config, addedTokens: Set<String>?) {
        self.addedTokens = addedTokens ?? []
    }

    func decode(tokens: [String]) -> [String] {
        var subTexts: [String] = []
        var currentSubText: [String] = []

        func convertTokensToString(_ tokens: [String]) -> String {
            let text = tokens.joined(separator: "")

            let utfCodepoints = text.map { byteDecoder[String($0)]! }
            return String(decoding: utfCodepoints, as: UTF8.self)
        }

        for token in tokens {
            if addedTokens.contains(token) {
                if !currentSubText.isEmpty {
                    subTexts.append(convertTokensToString(currentSubText))
                    currentSubText = []
                }
                subTexts.append(token)
            } else {
                currentSubText.append(token)
            }
        }

        if !currentSubText.isEmpty {
            subTexts.append(convertTokensToString(currentSubText))
        }

        return subTexts
    }
}

class ReplaceDecoder: Decoder {
    let pattern: StringReplacePattern?

    required init(config: Config) throws {
        pattern = try StringReplacePattern.from(config: config)
    }

    func decode(tokens: [String]) -> [String] {
        guard let pattern else { return tokens }
        return tokens.map { pattern.replace($0) }
    }
}

class ByteFallbackDecoder: Decoder {
    required init(config: Config) {}

    func decode(tokens: [String]) -> [String] {
        var newTokens: [String] = []
        var byteTokens: [Int] = []

        func parseByte(_ token: String) -> Int? {
            guard token.count == 6, token.hasPrefix("<0x"), token.hasSuffix(">") else {
                return nil
            }
            let startIndex = token.index(token.startIndex, offsetBy: 3)
            let endIndex = token.index(token.startIndex, offsetBy: 5)
            return Int(token[startIndex..<endIndex], radix: 16)
        }

        func flushPendingBytes() {
            guard !byteTokens.isEmpty else { return }
            let codeUnits = byteTokens.map { UTF8.CodeUnit($0) }
            let decoded = String(decoding: codeUnits, as: UTF8.self)
            if Array(decoded.utf8) == codeUnits {
                newTokens.append(decoded)
            } else {
                // The run is not valid UTF-8: like Rust `tokenizers`, emit one U+FFFD per byte token.
                newTokens.append(contentsOf: Array(repeating: "\u{FFFD}", count: codeUnits.count))
            }
            byteTokens.removeAll()
        }

        for token in tokens {
            if let byte = parseByte(token) {
                byteTokens.append(byte)
            } else {
                flushPendingBytes()
                newTokens.append(token)
            }
        }
        flushPendingBytes()
        return newTokens
    }
}

class FuseDecoder: Decoder {
    required init(config: Config) {}

    func decode(tokens: [String]) -> [String] {
        [tokens.joined(separator: "")]
    }
}

class StripDecoder: Decoder {
    let content: String
    let start: Int
    let stop: Int

    required init(config: Config) {
        guard let content = config.content.string() else { fatalError("Incorrect StripDecoder configuration: can't parse `content`.") }
        guard let start = config.start.integer() else { fatalError("Incorrect StripDecoder configuration: can't parse `start`.") }
        guard let stop = config.stop.integer() else { fatalError("Incorrect StripDecoder configuration: can't parse `stop`.") }
        self.content = content
        self.start = start
        self.stop = stop
    }

    private var stripScalar: Unicode.Scalar? { content.unicodeScalars.first }

    func decode(tokens: [String]) -> [String] {
        tokens.map { token in
            token.trimmingFromStart(of: stripScalar, upto: start).trimmingFromEnd(of: stripScalar, upto: stop)
        }
    }
}

class MetaspaceDecoder: Decoder {
    let addPrefixSpace: Bool
    let replacement: String

    required init(config: Config) {
        // See MetaspacePreTokenizer.init
        let scheme: MetaspacePreTokenizer.PrependScheme
        if let schemeStr = config.prependScheme.string() {
            scheme = MetaspacePreTokenizer.PrependScheme(rawValue: schemeStr) ?? .always
        } else {
            scheme = config.addPrefixSpace.boolean(or: true) ? .always : .never
        }
        addPrefixSpace = (scheme != .never)
        replacement = config.replacement.string(or: "_")
    }

    /// https://github.com/huggingface/tokenizers/blob/accd0650b802f2180df40ef1def3bce32156688e/tokenizers/src/pre_tokenizers/metaspace.rs#L132
    /// Replacements become spaces, except in the first token when a prefix was prepended, where they are dropped.
    func decode(tokens: [String]) -> [String] {
        tokens.enumerated().map { index, token in
            let substitute = index == 0 && addPrefixSpace ? "" : " "
            return token.replacingOccurrences(of: replacement, with: substitute, options: .literal)
        }
    }
}

/// Strips up to `upto` leading/trailing scalars equal to `scalar`. Works on Unicode scalars, not
/// grapheme clusters, as Rust `tokenizers` does: a space followed by a combining mark is one `Character`.
private extension String {
    func trimmingFromStart(of scalar: Unicode.Scalar?, upto: Int) -> String {
        guard let scalar else { return self }
        var scalars = Substring(self).unicodeScalars
        var trimmed = 0
        while trimmed < upto, scalars.first == scalar {
            scalars.removeFirst()
            trimmed += 1
        }
        return String(scalars)
    }

    func trimmingFromEnd(of scalar: Unicode.Scalar?, upto: Int) -> String {
        guard let scalar else { return self }
        var scalars = Substring(self).unicodeScalars
        var trimmed = 0
        while trimmed < upto, scalars.last == scalar {
            scalars.removeLast()
            trimmed += 1
        }
        return String(scalars)
    }
}
