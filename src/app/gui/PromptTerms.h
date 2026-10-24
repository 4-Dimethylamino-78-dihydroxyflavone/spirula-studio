#pragma once
// A mask prompt as the masker splits it -- phrases between semicolons -- and,
// for a YOLO model, which phrases it has no class for and what each most
// likely meant. Pure, so mask_doc_test pins it without drawing anything.

#include "yolo/Classes.h"

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace gui {

inline std::string trim_term(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char)s[a])) a++;
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

inline std::string lower_term(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

inline std::vector<std::string> split_terms(const std::string& prompt) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= prompt.size()) {
        const size_t sep = prompt.find(';', start);
        const std::string piece = trim_term(
            prompt.substr(start, sep == std::string::npos ? std::string::npos : sep - start));
        if (!piece.empty()) out.push_back(piece);
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return out;
}

inline std::string join_terms(const std::vector<std::string>& terms) {
    std::string out;
    for (const std::string& t : terms) {
        if (!out.empty()) out += "; ";
        out += t;
    }
    return out;
}

// The names a YOLO checkpoint reads: COCO's for a seg model, Cityscapes' for a
// sky model.
inline const char* const* class_table(bool semantic) {
    return semantic ? yolo::kCityscapesClasses : yolo::kCocoClasses;
}
inline int class_table_size(bool semantic) {
    return semantic ? yolo::kCityscapesCount : yolo::kCocoCount;
}
inline bool is_class(const std::string& term, bool semantic) {
    return yolo::find_class(class_table(semantic), class_table_size(semantic), term) >= 0;
}

inline int term_distance(const std::string& a, const std::string& b) {
    std::vector<int> row(b.size() + 1);
    for (size_t j = 0; j <= b.size(); ++j) row[j] = (int)j;
    for (size_t i = 1; i <= a.size(); ++i) {
        int diag = row[0];
        row[0] = (int)i;
        for (size_t j = 1; j <= b.size(); ++j) {
            const int up = row[j];
            row[j] = std::min({row[j] + 1, row[j - 1] + 1, diag + (a[i - 1] != b[j - 1])});
            diag = up;
        }
    }
    return row[b.size()];
}

// What a phrase the model has no class for most likely meant, as classes
// between semicolons: a word for one, a plural, or a typo; "" when nothing is
// close. Cityscapes' sky takes the clouds in it, and its vegetation every tree.
inline std::string class_guess(const std::string& term, bool semantic) {
    using Word = std::pair<const char*, const char*>;
    static const std::vector<Word> kCoco = {
        {"people", "person"}, {"persons", "person"}, {"human", "person"},
        {"humans", "person"}, {"man", "person"}, {"men", "person"}, {"woman", "person"},
        {"women", "person"}, {"child", "person"}, {"children", "person"}, {"kid", "person"},
        {"kids", "person"}, {"boy", "person"}, {"girl", "person"}, {"tourist", "person"},
        {"visitor", "person"}, {"pedestrian", "person"}, {"photographer", "person"},
        {"worker", "person"}, {"security guard", "person"}, {"cyclist", "person"},
        {"bike", "bicycle"}, {"motorbike", "motorcycle"}, {"scooter", "motorcycle"},
        {"phone", "cell phone"}, {"phone held up", "cell phone"},
        {"mobile phone", "cell phone"}, {"smartphone", "cell phone"},
        {"cellphone", "cell phone"}, {"television", "tv"}, {"monitor", "tv"},
        {"screen", "tv"}, {"sofa", "couch"}, {"plant", "potted plant"},
        {"houseplant", "potted plant"}, {"table", "dining table"}, {"bag", "handbag"},
        {"purse", "handbag"}, {"luggage", "suitcase"}, {"vehicle", "car; bus; truck"},
    };
    static const std::vector<Word> kCityscapes = {
        {"cloud", "sky"}, {"clouds", "sky"}, {"tree", "vegetation"}, {"trees", "vegetation"},
        {"bush", "vegetation"}, {"bushes", "vegetation"}, {"plant", "vegetation"},
        {"plants", "vegetation"}, {"leaves", "vegetation"}, {"foliage", "vegetation"},
        {"hedge", "vegetation"}, {"grass", "terrain"}, {"ground", "terrain"},
        {"soil", "terrain"}, {"people", "person"}, {"persons", "person"},
        {"pedestrian", "person"}, {"pedestrians", "person"}, {"human", "person"},
        {"tourist", "person"}, {"cyclist", "rider"}, {"bike", "bicycle"},
        {"motorbike", "motorcycle"}, {"scooter", "motorcycle"}, {"street", "road"},
        {"pavement", "sidewalk"}, {"house", "building"}, {"houses", "building"},
        {"sign", "traffic sign"}, {"traffic signal", "traffic light"},
        {"vehicle", "car; truck; bus"},
    };
    const std::string t = lower_term(trim_term(term));
    if (t.empty()) return "";
    for (const Word& w : semantic ? kCityscapes : kCoco)
        if (t == w.first) return w.second;
    const char* const* names = class_table(semantic);
    const int count = class_table_size(semantic);
    // Singular first: "buses" is "bus", "bicyles" is "bicycle" misspelt.
    std::vector<std::string> forms = {t};
    if (t.size() > 3 && t.compare(t.size() - 2, 2, "es") == 0)
        forms.push_back(t.substr(0, t.size() - 2));
    if (t.size() > 2 && t.back() == 's') forms.push_back(t.substr(0, t.size() - 1));
    for (size_t f = 1; f < forms.size(); ++f)
        if (yolo::find_class(names, count, forms[f]) >= 0) return forms[f];
    // One edit under eight letters, two from eight: "poster" stays out of "toaster".
    std::string best;
    int best_d = 3;
    for (const std::string& form : forms) {
        if (form.size() < 5) continue;
        const int allowed = form.size() >= 8 ? 2 : 1;
        for (int i = 0; i < count; ++i) {
            const int d = term_distance(form, names[i]);
            if (d <= allowed && d < best_d) {
                best = names[i];
                best_d = d;
            }
        }
    }
    return best;
}

struct UnknownTerm {
    std::string term;    // as typed
    std::string guess;   // class_guess(); "" for none
};

// Each phrase of `prompt` the model has no class for, once, in prompt order.
inline std::vector<UnknownTerm> unknown_class_terms(const std::string& prompt, bool semantic) {
    std::vector<UnknownTerm> out;
    for (const std::string& t : split_terms(prompt)) {
        if (is_class(t, semantic)) continue;
        const bool seen = std::any_of(out.begin(), out.end(), [&](const UnknownTerm& u) {
            return lower_term(u.term) == lower_term(t);
        });
        if (!seen) out.push_back({t, class_guess(t, semantic)});
    }
    return out;
}

// `prompt` with every phrase the model has no class for replaced by its guess,
// or dropped without one, and each class named once.
inline std::string prompt_with_guesses(const std::string& prompt, bool semantic) {
    std::vector<std::string> out;
    auto add = [&](const std::string& term) {
        const std::string key = lower_term(trim_term(term));
        for (const std::string& o : out)
            if (lower_term(o) == key) return;
        out.push_back(trim_term(term));
    };
    for (const std::string& t : split_terms(prompt)) {
        if (is_class(t, semantic)) add(t);
        else
            for (const std::string& g : split_terms(class_guess(t, semantic))) add(g);
    }
    return join_terms(out);
}

}  // namespace gui
