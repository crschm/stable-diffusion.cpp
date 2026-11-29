// Checks parse_prompt_attention against the examples of the A1111 parser it ports
// (modules/prompt_parser.py, parse_prompt_attention docstring) and the escapes
// \( \) \[ \] \\, which must reach the text encoder as the literal character.
// Exit code 0 when every case matches; each failing case prints expected and got.
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "core/util.h"

using Parsed = std::vector<std::pair<std::string, float>>;

static std::string show(const Parsed& p) {
    std::string s = "[";
    for (const auto& [text, weight] : p) {
        char w[32];
        snprintf(w, sizeof(w), "%.4f", weight);
        s += "['" + text + "', " + w + "] ";
    }
    return s + "]";
}

static bool same(const Parsed& a, const Parsed& b) {
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].first != b[i].first || std::fabs(a[i].second - b[i].second) > 1e-4f)
            return false;
    return true;
}

int main() {
    const std::vector<std::pair<std::string, Parsed>> cases = {
        {"normal text", {{"normal text", 1.0f}}},
        {"an (important) word", {{"an ", 1.0f}, {"important", 1.1f}, {" word", 1.0f}}},
        {"(unbalanced", {{"unbalanced", 1.1f}}},
        {"\\(literal\\]", {{"(literal]", 1.0f}}},
        {"(unnecessary)(parens)", {{"unnecessaryparens", 1.1f}}},
        {"a (((house:1.3)) [on] a (hill:0.5), sun, (((sky))).",
         {{"a ", 1.0f}, {"house", 1.573f}, {" ", 1.1f}, {"on", 1.0f}, {" a ", 1.1f}, {"hill", 0.55f}, {", sun, ", 1.1f},
          {"sky", 1.4641f}, {".", 1.1f}}},
        // Every escape keeps its character and does not open or close a group.
        {"\\(a\\)", {{"(a)", 1.0f}}},
        {"\\[a\\]", {{"[a]", 1.0f}}},
        {"a\\\\b", {{"a\\b", 1.0f}}},
        {"(x \\) y)", {{"x ) y", 1.1f}}},
        {"[x \\] y]", {{"x ] y", 1.0f / 1.1f}}},
        {"\\\\(x)", {{"\\", 1.0f}, {"x", 1.1f}}},
        // A lone backslash before a plain character stays as it is.
        {"a\\b", {{"a\\b", 1.0f}}},
    };
    int failed = 0;
    for (const auto& [input, expected] : cases) {
        const Parsed got = parse_prompt_attention(input);
        if (!same(got, expected)) {
            ++failed;
            printf("FAIL %s\n  expected %s\n  got      %s\n", input.c_str(), show(expected).c_str(), show(got).c_str());
        }
    }
    printf("prompt-attention-check: %zu cases, %d failed\n", cases.size(), failed);
    return failed ? 1 : 0;
}
