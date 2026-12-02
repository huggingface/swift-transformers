import Foundation
import Testing

@testable import Hub
@testable import Tokenizers

private func makeBPETokenizer(
    vocab: [String: Int],
    merges: [String] = [],
    byteFallback: Bool = false,
    fuseUnknown: Bool = false,
    unknownToken: String? = nil
) throws -> BPETokenizer {
    var model: [String: Any] = [
        "type": "BPE",
        "vocab": vocab,
        "merges": merges,
        "byte_fallback": byteFallback,
        "fuse_unk": fuseUnknown,
    ]
    model["unk_token"] = unknownToken as Any
    var config: [String: Any] = [:]
    config["unk_token"] = unknownToken as Any
    let tokenizerData = try JSONDecoder().decode(
        Config.self, from: JSONSerialization.data(withJSONObject: ["model": model])
    )
    let tokenizerConfig = try JSONDecoder().decode(
        Config.self, from: JSONSerialization.data(withJSONObject: config)
    )
    return try BPETokenizer(tokenizerConfig: tokenizerConfig, tokenizerData: tokenizerData, addedTokens: [:])
}

@Suite("BPE pre-merge unknown character handling")
struct BPEPreMergeUnknownTests {
    @Test("Unknown characters are dropped before merging when unk_token and byte_fallback are unset")
    func mergesAcrossDroppedUnknowns() throws {
        let tokenizer = try makeBPETokenizer(
            vocab: ["▁": 1, "a": 2, "b": 3, "ab": 4, "▁▁": 5],
            merges: ["a b", "▁ ▁"]
        )
        #expect(tokenizer.tokenize(text: "a🦜b") == ["ab"])
        #expect(tokenizer.tokenize(text: "▁🦜😀▁ꙮꙮ") == ["▁▁"])
    }

    @Test("Byte fallback pieces do not flush a pending fused unknown token")
    func byteFallbackKeepsPendingUnknownUnflushed() throws {
        let tokenizer = try makeBPETokenizer(
            vocab: [
                "<unk>": 0,
                "b": 1,
                "<0xEA>": 2,
                "<0x99>": 3,
                "<0xAE>": 4,
            ],
            byteFallback: true,
            fuseUnknown: true,
            unknownToken: "<unk>"
        )
        // `🦜` lacks `<0xF0>` so it queues a pending `<unk>`; `ꙮ` resolves via bytes without flushing;
        // the second `🦜` merges into the still-pending `<unk>`, which flushes before `"b"`.
        #expect(tokenizer.tokenize(text: "🦜ꙮ🦜b") == ["<0xEA>", "<0x99>", "<0xAE>", "<unk>", "b"])
    }

    @Test("Unknown tokens prevent merges across them and obey fuse_unk", arguments: [(true, ["a", "<unk>", "b"]), (false, ["a", "<unk>", "<unk>", "b"])])
    func unknownPreventsMergeAcrossGap(fuseUnknown: Bool, expected: [String]) throws {
        let tokenizer = try makeBPETokenizer(
            vocab: ["<unk>": 0, "a": 1, "b": 2, "ab": 3],
            merges: ["a b"],
            byteFallback: false,
            fuseUnknown: fuseUnknown,
            unknownToken: "<unk>"
        )
        #expect(tokenizer.tokenize(text: "a🦜😀b") == expected)
    }

    @Test("Pre-merge resolution preserves standard byte-fallback behavior")
    func byteFallbackAndMissingByteFallback() throws {
        let fullBytes = try makeBPETokenizer(
            vocab: ["<unk>": 0, "A": 1, "L": 2, "<0xF0>": 3, "<0x9F>": 4, "<0x90>": 5, "<0x88>": 6],
            byteFallback: true,
            unknownToken: "<unk>"
        )
        #expect(fullBytes.tokenize(text: "A🐈L") == ["A", "<0xF0>", "<0x9F>", "<0x90>", "<0x88>", "L"])

        let partialBytes = try makeBPETokenizer(
            vocab: ["<unk>": 0, "A": 1, "L": 2, "<0xF0>": 3, "<0x9F>": 4, "<0x90>": 5],
            byteFallback: true,
            unknownToken: "<unk>"
        )
        #expect(partialBytes.tokenize(text: "A🐈L") == ["A", "<unk>", "L"])
    }
}
