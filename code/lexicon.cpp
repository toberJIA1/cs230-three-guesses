// Count tries for an interpolated character 7-gram and word-prefix predictor.
// All inputs use raw Unicode code points. Only printable actions in the supplied
// vocabulary (IDs >= 2) receive output probability; the final mixture is normalized.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

using U = uint32_t;
struct Node {
    U ch = 0, count = 0, total = 0, first = 0, sibling = 0;
};

struct Trie {
    std::vector<Node> nodes{Node{}};
    std::unordered_map<uint64_t, U> edges;
    U find(U parent, U ch) const {
        auto found = edges.find((uint64_t(parent) << 32) | ch);
        return found == edges.end() ? 0 : found->second;
    }
    U child(U parent, U ch) {
        uint64_t key = (uint64_t(parent) << 32) | ch;
        auto result = edges.try_emplace(key, (U)nodes.size());
        U id = result.first->second;
        if (result.second) {
            Node node;
            node.ch = ch;
            node.sibling = nodes[parent].first;
            nodes.push_back(node);
            nodes[parent].first = id;
        }
        return id;
    }
    U count(U parent, U ch) {
        U id = child(parent, ch);
        ++nodes[parent].total;
        ++nodes[id].count;
        return id;
    }
};

static bool space(U c) {
    return (c >= 9 && c <= 13) || (c >= 28 && c <= 32) || c == 0x85 ||
        c == 0xa0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) || c == 0x2028 ||
        c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

struct Lexicon {
    Trie grams, words;
    std::vector<int> vocab_id;
    std::vector<float> unigram;
    explicit Lexicon(const U* text, int n, const U* vocab, int size)
        : vocab_id(0x110000, -1), unigram(size, 0) {
        for (int i = 2; i < size; ++i) vocab_id[vocab[i]] = i;
        std::array<U, 7> prev{};
        int depth = 0;
        if (n) { prev[1] = grams.child(0, text[0]); depth = 1; }
        for (int i = 1; i < n; ++i) {
            const U ch = text[i];
            const int next_depth = std::min(depth + 1, 6);
            for (int k = depth; k >= 0; --k) {
                U id = grams.count(prev[k], ch);
                if (k < 6) prev[k + 1] = id;
            }
            depth = ch == '\n' ? 1 : next_depth;
        }
        for (int start = 0; start < n;) {
            while (start < n && space(text[start])) ++start;
            int end = start;
            while (end < n && !space(text[end])) ++end;
            if (end > start && end - start <= 20) {
                U context = words.child(0, text[start]);
                for (int i = start + 1; i <= end; ++i)
                    context = words.count(context, i == end ? U(' ') : text[i]);
            }
            start = end;
        }
        add(grams, 0, 1.0f, unigram.data());
    }
    void add(const Trie& table, U ctx, float weight, float* out) const {
        const Node& parent = table.nodes[ctx];
        if (!parent.total) return;
        float coefficient = weight / parent.total;
        for (U child = parent.first; child; child = table.nodes[child].sibling) {
            const Node& node = table.nodes[child];
            int id = vocab_id[node.ch];
            if (id >= 0) out[id] += coefficient * node.count;
        }
    }
    void score(const U* prefix, int n, float* out, float* feats) const {
        std::copy(unigram.begin(), unigram.end(), out);
        int highest = 0, total_weight = 1;
        U count = grams.nodes[0].total;
        for (int order = 1; order <= std::min(n, 6); ++order) {
            U context = 0;
            for (int i = n-order; i < n; ++i) {
                context = grams.find(context, prefix[i]);
                if (!context) break;
            }
            if (context && grams.nodes[context].total) {
                int weight = 1 << order;
                add(grams, context, float(weight), out);
                total_weight += weight;
                highest = order;
                count = grams.nodes[context].total;
            }
        }
        int start = n;
        while (start > 0 && n - start <= 20 && !space(prefix[start-1])) --start;
        if (start != n && n-start <= 20) {
            U word = 0;
            for (int i = start; i < n; ++i) {
                word = words.find(word, prefix[i]);
                if (!word) break;
            }
            if (word) add(words, word, total_weight * (0.4f / 0.6f), out);
        }
        float top1 = 0, top2 = 0, top3 = 0;
        double sum = 0;
        for (size_t i = 2; i < unigram.size(); ++i) {
            float v = out[i];
            sum += v;
            if (v > top3) {
                if (v > top1) { top3 = top2; top2 = top1; top1 = v; }
                else if (v > top2) { top3 = top2; top2 = v; }
                else top3 = v;
            }
        }
        float inverse = float(1.0 / sum);
        for (size_t i = 2; i < unigram.size(); ++i) out[i] *= inverse;
        feats[0] = highest / 6.0f;
        feats[1] = std::log1p(float(count));
        feats[2] = top1 * inverse;
        feats[3] = (top1 + top2 + top3) * inverse;
    }
};

extern "C" {
void* make_lexicon(const U* text, int n, const U* vocab, int size) {
    return new Lexicon(text, n, vocab, size);
}
void delete_lexicon(void* object) { delete static_cast<Lexicon*>(object); }
void score_last(void* object, const U* text, int n, float* out, float* features) {
    static_cast<Lexicon*>(object)->score(text, n, out, features);
}
// text includes a leading BOS, then all true characters. Each row predicts one character.
void score_sentence(void* object, const U* text, int n, float* out, float* features) {
    auto lex = static_cast<Lexicon*>(object);
    for (int i = 0; i < n-1; ++i)
        lex->score(text, i+1, out + size_t(i)*lex->unigram.size(), features + 4*i);
}
}
