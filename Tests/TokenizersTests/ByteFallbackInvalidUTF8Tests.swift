import Foundation
import Hub
import Testing

@testable import Tokenizers

/// Expected values come from Rust `tokenizers` (0.23.3, via its Python bindings).
@Suite("Byte fallback, Strip decoder and Prepend normalizer parity")
struct ByteFallbackInvalidUTF8Tests {
    private func decoder(_ config: [NSString: Any]) throws -> any Decoder {
        try #require(try DecoderFactory.fromConfig(config: Config(config)))
    }

    @Test("An invalid byte run yields one U+FFFD per byte token")
    func invalidRun() throws {
        let decoder = try decoder(["type": "ByteFallback"])
        #expect(decoder.decode(tokens: ["<0xF0>", "<0x9F>"]).joined() == "\u{FFFD}\u{FFFD}")
        #expect(decoder.decode(tokens: ["<0x45>", "<0xF1>", "<0x7A>"]).joined() == "\u{FFFD}\u{FFFD}\u{FFFD}")
        #expect(decoder.decode(tokens: ["a", "<0xE2>", "<0x82>", "b"]).joined() == "a\u{FFFD}\u{FFFD}b")
        #expect(decoder.decode(tokens: ["<0xE2>", "<0x82>", "<0xAC>", "<0xFF>"]).joined() == String(repeating: "\u{FFFD}", count: 4))
        #expect(decoder.decode(tokens: ["<0xE2>", "<0x82>", "<0xAC>"]) == ["€"])
    }

    @Test("Strip decoder strips a space that is followed by a combining mark")
    func stripCombiningMark() throws {
        let decoder = try decoder(["type": "Strip", "content": " ", "start": 1, "stop": 0])
        #expect(decoder.decode(tokens: [" \u{0301}abc"]) == ["\u{0301}abc"])
        #expect(decoder.decode(tokens: ["abc"]) == ["abc"])
        #expect(decoder.decode(tokens: [" abc"]) == ["abc"])
    }

    @Test("Strip decoder only strips its configured content")
    func stripContent() throws {
        let decoder = try decoder(["type": "Strip", "content": "x", "start": 1, "stop": 1])
        #expect(decoder.decode(tokens: ["xabcx"]) == ["abc"])
        #expect(decoder.decode(tokens: [" abc "]) == [" abc "])
    }

    @Test("Prepend normalizer leaves empty text empty")
    func prependEmpty() throws {
        let normalizer = PrependNormalizer(config: Config(["type": "Prepend", "prepend": "▁"] as [NSString: Any]))
        #expect(normalizer.normalize(text: "") == "")
        #expect(normalizer.normalize(text: "a") == "▁a")
    }
}
