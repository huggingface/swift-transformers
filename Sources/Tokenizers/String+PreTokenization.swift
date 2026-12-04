import Foundation

import struct Hub.Config

/// How a ``SplitPreTokenizer`` treats the pieces matched by its pattern. Mirrors `SplitDelimiterBehavior` in `tokenizers`.
enum SplitPatternBehavior: String {
    case removed = "Removed"
    case isolated = "Isolated"
    case mergedWithPrevious = "MergedWithPrevious"
    case mergedWithNext = "MergedWithNext"
    case contiguous = "Contiguous"
}

enum StringSplitPattern {
    case regexp(regexp: NSRegularExpression)
    case string(pattern: String)

    /// Splits `text` into consecutive pieces, each flagged with whether it is a match of the pattern.
    ///
    /// Empty matches are kept as empty pieces, as in `tokenizers`, so they still separate their neighbors.
    func segments(in text: String) -> [(text: String, isMatch: Bool)] {
        let nsText = text as NSString
        var result: [(text: String, isMatch: Bool)] = []
        var start = 0
        func add(_ range: NSRange) {
            if start < range.location {
                result.append((nsText.substring(with: NSRange(location: start, length: range.location - start)), false))
            }
            result.append((nsText.substring(with: range), true))
            start = NSMaxRange(range)
        }
        switch self {
        case let .regexp(regexp):
            // `NSRegularExpression` matches on code points, as `tokenizers` does. Like Oniguruma in `tokenizers`,
            // skip an empty match where the previous match ended.
            var previousEnd: Int?
            regexp.enumerateMatches(in: text, range: NSRange(location: 0, length: nsText.length)) { match, _, _ in
                guard let range = match?.range, range.length > 0 || range.location != previousEnd else { return }
                add(range)
                previousEnd = NSMaxRange(range)
            }
        case let .string(pattern):
            let needle = pattern as NSString
            if needle.length > 0 {
                var searchRange = NSRange(location: 0, length: nsText.length)
                while true {
                    let found = nsText.range(of: pattern, options: .literal, range: searchRange)
                    if found.location == NSNotFound { break }
                    add(found)
                    searchRange = NSRange(location: NSMaxRange(found), length: nsText.length - NSMaxRange(found))
                }
            }
        }
        if start < nsText.length {
            result.append((nsText.substring(from: start), false))
        }
        return result
    }

    /// Splits `text` the way the `Split` pre-tokenizer of `tokenizers` does.
    ///
    /// With `invert`, the matched and unmatched pieces swap roles before `behavior` is applied.
    func split(_ text: String, behavior: SplitPatternBehavior = .isolated, invert: Bool = false) -> [String] {
        let segments = segments(in: text).map { (text: $0.text, isMatch: $0.isMatch != invert) }
        var result: [String] = []
        switch behavior {
        case .removed:
            result = segments.filter { !$0.isMatch }.map(\.text)
        case .isolated:
            result = segments.map(\.text)
        case .mergedWithPrevious:
            var previousIsMatch = false
            for (piece, isMatch) in segments {
                if isMatch, !previousIsMatch, !result.isEmpty {
                    result[result.count - 1] += piece
                } else {
                    result.append(piece)
                }
                previousIsMatch = isMatch
            }
        case .mergedWithNext:
            var previousIsMatch = false
            for (piece, isMatch) in segments.reversed() {
                if isMatch, !previousIsMatch, !result.isEmpty {
                    result[result.count - 1] = piece + result[result.count - 1]
                } else {
                    result.append(piece)
                }
                previousIsMatch = isMatch
            }
            result.reverse()
        case .contiguous:
            var previousIsMatch = false
            for (piece, isMatch) in segments {
                if isMatch == previousIsMatch, !result.isEmpty {
                    result[result.count - 1] += piece
                } else {
                    result.append(piece)
                }
                previousIsMatch = isMatch
            }
        }
        return result.filter { !$0.isEmpty }
    }

    static func from(config: Config) throws -> StringSplitPattern? {
        if let pattern = config.pattern.String.string() {
            return .string(pattern: pattern)
        }
        if let pattern = config.pattern.Regex.string() {
            do {
                return .regexp(regexp: try NSRegularExpression(pattern: pattern))
            } catch {
                throw TokenizerError.invalidRegex(pattern: pattern, underlyingError: error)
            }
        }
        return nil
    }
}

enum SplitDelimiterBehavior {
    case removed
    case isolated
    case mergedWithPrevious
    case mergedWithNext
}

extension String {
    func ranges(of string: String, options: CompareOptions = .regularExpression) -> [Range<Index>] {
        var result: [Range<Index>] = []
        var start = startIndex
        while let range = range(of: string, options: options, range: start..<endIndex) {
            result.append(range)
            start = range.lowerBound < range.upperBound ? range.upperBound : index(range.lowerBound, offsetBy: 1, limitedBy: endIndex) ?? endIndex
        }
        return result
    }

    func split(by string: String, options: CompareOptions = .regularExpression, includeSeparators: Bool = false, omittingEmptySubsequences: Bool = true) -> [String] {
        var result: [String] = []
        var start = startIndex
        while let range = range(of: string, options: options, range: start..<endIndex) {
            // Prevent empty strings
            if omittingEmptySubsequences, start < range.lowerBound {
                result.append(String(self[start..<range.lowerBound]))
            }
            if includeSeparators {
                result.append(String(self[range]))
            }
            start = range.upperBound
        }

        if omittingEmptySubsequences, start < endIndex {
            result.append(String(self[start...]))
        }
        return result
    }

    /// This version supports capture groups, wheres the one above doesn't
    func split(by captureRegex: NSRegularExpression) -> [String] {
        // Find the matching capture groups
        let selfRange = NSRange(startIndex..<endIndex, in: self)
        let matches = captureRegex.matches(in: self, options: [], range: selfRange)

        if matches.isEmpty { return [self] }

        var result: [String] = []
        var start = startIndex

        for match in matches {
            // IMPORTANT: convert from NSRange to Range<String.Index>
            // https://stackoverflow.com/questions/75543272/convert-a-given-utf8-nsrange-in-a-string-to-a-utf16-nsrange
            guard let matchRange = Range(match.range, in: self) else { continue }

            // Add text before the match
            if start < matchRange.lowerBound {
                result.append(String(self[start..<matchRange.lowerBound]))
            }

            // Move start to after the match
            start = matchRange.upperBound

            // Append separator, supporting capture groups
            for r in (0..<match.numberOfRanges).reversed() {
                let nsRange = match.range(at: r)
                if let sepRange = Range(nsRange, in: self) {
                    result.append(String(self[sepRange]))
                    break
                }
            }
        }

        // Append remaining suffix
        if start < endIndex {
            result.append(String(self[start...]))
        }

        return result
    }

    /// Splits around every match of `regex` and keeps the matches, like the `Isolated` behavior in `tokenizers`.
    ///
    /// `NSRegularExpression` matches on code points, as `tokenizers` does. `range(of:options: .regularExpression)`
    /// can match whole grapheme clusters instead, so it may not split "0\u{FE0F}\u{20E3}" after the digit.
    func split(isolating regex: NSRegularExpression) -> [String] {
        let nsText = self as NSString
        var result: [String] = []
        var start = 0
        regex.enumerateMatches(in: self, range: NSRange(location: 0, length: nsText.length)) { match, _, _ in
            guard let range = match?.range else { return }
            if start < range.location {
                result.append(nsText.substring(with: NSRange(location: start, length: range.location - start)))
            }
            if range.length > 0 {
                result.append(nsText.substring(with: range))
            }
            start = NSMaxRange(range)
        }
        if start < nsText.length {
            result.append(nsText.substring(from: start))
        }
        return result
    }

    /// Splits on an exact literal, including matches inside a grapheme cluster.
    /// An empty delimiter leaves nonempty input intact.
    func split(byLiteral delimiter: String, behavior: SplitDelimiterBehavior) -> [String] {
        guard !delimiter.isEmpty else { return isEmpty ? [] : [self] }
        return split(by: delimiter, options: .literal, behavior: behavior)
    }

    func split(by string: String, options: CompareOptions = .regularExpression, behavior: SplitDelimiterBehavior) -> [String] {
        func mergedWithNext(ranges: [Range<String.Index>]) -> [Range<String.Index>] {
            var merged: [Range<String.Index>] = []
            var currentStart = startIndex
            for range in ranges {
                if range.lowerBound == startIndex { continue }
                let mergedRange = currentStart..<range.lowerBound
                currentStart = range.lowerBound
                merged.append(mergedRange)
            }
            if currentStart < endIndex {
                merged.append(currentStart..<endIndex)
            }
            return merged
        }

        func mergedWithPrevious(ranges: [Range<String.Index>]) -> [Range<String.Index>] {
            var merged: [Range<String.Index>] = []
            var currentStart = startIndex
            for range in ranges {
                let mergedRange = currentStart..<range.upperBound
                currentStart = range.upperBound
                merged.append(mergedRange)
            }
            if currentStart < endIndex {
                merged.append(currentStart..<endIndex)
            }
            return merged
        }

        switch behavior {
        case .removed:
            return split(by: string, options: options, includeSeparators: false)
        case .isolated:
            return split(by: string, options: options, includeSeparators: true)
        case .mergedWithNext:
            // Obtain ranges and merge them
            // "the-final--countdown" -> (3, 4), (9, 10), (10, 11) -> (start, 2), (3, 8), (9, 9), (10, end)
            let ranges = ranges(of: string, options: options)
            let merged = mergedWithNext(ranges: ranges)
            return merged.map { String(self[$0]) }
        case .mergedWithPrevious:
            // Obtain ranges and merge them
            // "the-final--countdown" -> (3, 4), (9, 10), (10, 11) -> (start, 3), (4, 9), (10, 10), (11, end)
            let ranges = ranges(of: string, options: options)
            let merged = mergedWithPrevious(ranges: ranges)
            return merged.map { String(self[$0]) }
        }
    }
}
