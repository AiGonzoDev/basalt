#pragma once
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include <cstdlib>
#include <map>

namespace basalt::core {

inline const char* language_dir() {
    const char* dir = std::getenv("BASALT_LANGUAGE_PACKS");
    return dir && *dir ? dir : nullptr;
}

struct LanguageCache {
    std::map<std::string, bool> coding_only;
    std::string policy = "base";

    bool read(std::string& err) {
        if (!language_dir()) return true;
        return configure(std::getenv("BASALT_LANGUAGES"), std::getenv("BASALT_LANGUAGE_SELECTOR"), err);
    }

    bool configure(const char* value, const char* selector, std::string& err) {
        coding_only.clear();
        policy = selector ? selector : "base";
        if (policy != "base" && policy != "union" && policy != "full") {
            err = "BASALT_LANGUAGE_SELECTOR must be base, union or full";
            return false;
        }
        const std::vector<std::string> codes = {"ar","el","en","fr","he","hi","ja","ko","ru","th","zh"};
        const std::string list = value ? value : "all";
        if (list == "all" || list == "all_code") {
            for (const auto& code : codes) coding_only[code] = list == "all_code";
            return true;
        }
        size_t start = 0;
        for (;;) {
            const size_t end = list.find(',', start);
            const auto item = list.substr(start, end - start);
            const auto code = item.substr(0, 2);
            if (std::find(codes.begin(), codes.end(), code) == codes.end() ||
                (item != code && item != code + "_code")) {
                err = "invalid BASALT_LANGUAGES item: " + item;
                return false;
            }
            // An unrestricted entry includes coding. Repeated entries share a map.
            auto [it, inserted] = coding_only.emplace(code, item != code);
            if (!inserted && item == code) it->second = false;
            if (end == std::string::npos) break;
            start = end + 1;
        }
        return true;
    }

    bool extend(std::vector<int32_t>& ids, int64_t n, int top_k, std::string& err) const {
        if (policy != "union") return true;
        std::vector<bool> used((size_t) n);
        for (auto id : ids) used[id] = true;
        for (const auto& entry : coding_only) {
            FileRange file;
            std::vector<int32_t> base;
            if (!draft_list_read(std::string(language_dir()) + "/" + entry.first + ".bin", n, file, err) ||
                !dflash2_read_list(file, n, top_k, base, err)) return false;
            for (auto id : base) used[id] = true;
        }
        ids.clear();
        for (int64_t id = 0; id < n; ++id) if (used[id]) ids.push_back((int32_t) id);
        return true;
    }
};

}  // namespace basalt::core
