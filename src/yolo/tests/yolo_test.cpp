// YOLO26 gate: a checkpoint loads, a canvas runs, the head is finite. The
// network's numbers are tools/yolo/compare_ort.py's job -- we do not own
// these weights and cannot embed a golden copy.
//
//   ./build_vulkan/yolo_test                                    # every cached checkpoint, synthetic canvas, or SKIP
//   ./build_vulkan/yolo_test --model ID|PATH --image IMG [--text "person; car"] [--conf F]
//                            [--img-size N] [--refine] [--out mask.png] [--repeat N]
//   ./build_vulkan/yolo_test --model ID|PATH --npy input.npy --dump DIR      # raw head, for the parity script
//   ./build_vulkan/yolo_test --model A,B,.. --list frames.txt --dump DIR [--conf F]   # every instance, every frame

#include "yolo/Yolo.h"

#include "nn/Device.h"
#include "nn/core/Error.h"
#include "nn/core/Log.h"
#include "nn/io/Image.h"
#include "nn/io/StageDump.h"
#include "sam/Masking.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

bool head_finite(const yolo::RawOutputs& r) {
    return finite(r.boxes) && finite(r.scores) && finite(r.coeff) && finite(r.protos) &&
           finite(r.sem);
}

// [3, H, W] with structure in it: a bright disc on a textured ground.
std::vector<float> synthetic_canvas(int H, int W) {
    std::vector<float> chw((size_t)3 * H * W);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const bool disc = (x - 320) * (x - 320) + (y - 300) * (y - 300) < 150 * 150;
            const float t = (float)((x * 7 + y * 3) % 23) / 60.0f;
            chw[(size_t)0 * H * W + (size_t)y * W + x] = disc ? 0.9f : 0.2f + t;
            chw[(size_t)1 * H * W + (size_t)y * W + x] = disc ? 0.3f : 0.25f + t;
            chw[(size_t)2 * H * W + (size_t)y * W + x] = disc ? 0.2f : 0.3f + t;
        }
    return chw;
}

std::vector<int> parse_classes(const yolo::Predictor& p, const std::string& text) {
    std::vector<int> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t end = text.find(';', start);
        const std::string phrase =
            text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        if (phrase.find_first_not_of(" \t") != std::string::npos) {
            const int id = p.classId(phrase);
            NN_CHECK(id >= 0, "'%s' is not one of this model's %d classes", phrase.c_str(),
                     yolo::class_count(p.task()));
            out.push_back(id);
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

std::string json_str(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += c;
    }
    return o + "\"";
}

// The requested class's candidates read off the raw head, each with the best
// other class at its anchor: [score, x0, y0, x1, y1, rival score, rival class],
// boxes as fractions of the image, the order detect() gives.
std::string rival_records(const yolo::RawOutputs& r, const yolo::Canvas& cv, int cls,
                          float conf) {
    const int nc = (int)(r.scores.size() / (size_t)r.anchors);
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    struct Rec { float s, x0, y0, x1, y1, rs; int rc; };
    std::vector<Rec> recs;
    int64_t a = 0;
    for (int lvl = 0; lvl < 3; ++lvl) {
        const int st = 8 << lvl, h = cv.H / st, w = cv.W / st;
        auto fx = [&](float v) { return std::clamp(v * st / cv.r / cv.src_w, 0.0f, 1.0f); };
        auto fy = [&](float v) { return std::clamp(v * st / cv.r / cv.src_h, 0.0f, 1.0f); };
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x, ++a) {
                const float* sc = &r.scores[(size_t)a * nc];
                if (sig(sc[cls]) < conf) continue;
                int rc = -1;
                for (int c = 0; c < nc; ++c)
                    if (c != cls && (rc < 0 || sc[c] > sc[rc])) rc = c;
                const float* d = &r.boxes[(size_t)a * 4];
                recs.push_back({sig(sc[cls]), fx(x + 0.5f - d[0]), fy(y + 0.5f - d[1]),
                                fx(x + 0.5f + d[2]), fy(y + 0.5f + d[3]), sig(sc[rc]), rc});
            }
    }
    std::stable_sort(recs.begin(), recs.end(), [](const Rec& p, const Rec& q) { return p.s > q.s; });
    std::string out;
    char buf[160];
    for (size_t k = 0; k < recs.size(); ++k) {
        const Rec& e = recs[k];
        std::snprintf(buf, sizeof buf, "%s[%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%d]", k ? "," : "", e.s,
                      e.x0, e.y0, e.x1, e.y1, e.rs, e.rc);
        out += buf;
    }
    return out;
}

// Each frame through every model as the masker prepares it, at `conf` as a floor:
// a JSON line per frame per model and a PNG whose bit k is detection k's mask (the
// best eight), or with `rivals` rival_records() alone, for thresholds applied later.
int run_list(const std::string& models, const std::string& list, const std::string& dir,
             const std::string& text, float conf, int img_size, bool rivals) {
    constexpr int kMaskPx = 512;
    struct Run {
        std::unique_ptr<yolo::Predictor> p;
        std::vector<int> classes;
        std::string stem;
        std::ofstream jsonl;
    };
    std::vector<Run> runs;
    for (size_t a = 0; a <= models.size();) {
        const size_t b = std::min(models.find(',', a), models.size());
        Run r;
        r.p = std::make_unique<yolo::Predictor>();
        r.p->load(models.substr(a, b - a));
        r.classes = parse_classes(*r.p, text.empty() ? "person" : text);
        r.stem = fs::path(models.substr(a, b - a)).stem().string();
        fs::create_directories(fs::path(dir) / r.stem);
        r.jsonl.open(fs::path(dir) / (r.stem + (rivals ? ".rivals.jsonl" : ".jsonl")));
        runs.push_back(std::move(r));
        a = b + 1;
    }
    std::ifstream in(list);
    NN_CHECK(in.good(), "cannot read %s", list.c_str());
    std::string line;
    int idx = 0;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.empty()) continue;
        const nn::Image img = nn::load_image(line);
        NN_CHECK(!img.empty(), "cannot read %s", line.c_str());
        const nn::Image scaled = sam::downscale_to_fit(img, sam::MaskOptions{}.max_size);
        const yolo::Canvas cv = yolo::letterbox(scaled, img_size);
        const int W = scaled.width, H = scaled.height;
        const double s = (double)kMaskPx / std::max(W, H);
        const int mw = std::max(1, (int)(W * s)), mh = std::max(1, (int)(H * s));
        std::vector<float> chw;
        if (rivals) {
            const size_t plane = (size_t)cv.H * cv.W;
            chw.resize(plane * 3);
            for (size_t i = 0; i < plane; ++i)
                for (int c = 0; c < 3; ++c) chw[c * plane + i] = cv.hwc[i * 3 + c];
        }
        for (Run& r : runs) {
            if (rivals) {
                const double t0 = nn::now_ms();
                const std::string ds =
                    rival_records(r.p->forwardRaw(chw, cv.H, cv.W), cv, r.classes[0], conf);
                r.jsonl << "{\"i\":" << idx << ",\"ms\":" << nn::now_ms() - t0 << ",\"d\":[" << ds
                        << "]}\n";
                continue;
            }
            yolo::DetectOptions o;
            o.conf = conf;
            o.img_size = img_size;
            o.classes = r.classes;
            const double t0 = nn::now_ms();
            const std::vector<yolo::Detection> dets = r.p->detect(scaled, o, &cv);
            const double ms = nn::now_ms() - t0;
            std::vector<uint8_t> bits((size_t)mw * mh, 0);
            std::string ds;
            char buf[160];
            for (size_t k = 0; k < dets.size(); ++k) {
                const yolo::Detection& d = dets[k];
                size_t area = 0;   // the mask is cropped to its box
                for (int y = (int)d.box.y0; y < std::min(H, (int)std::ceil(d.box.y1)); ++y)
                    for (int x = (int)d.box.x0; x < std::min(W, (int)std::ceil(d.box.x1)); ++x)
                        area += d.mask[(size_t)y * W + x] != 0;
                if (k < 8)
                    for (int y = 0; y < mh; ++y)
                        for (int x = 0; x < mw; ++x)
                            if (d.mask[(size_t)(int)(y / s) * W + (int)(x / s)])
                                bits[(size_t)y * mw + x] |= (uint8_t)(1u << k);
                std::snprintf(buf, sizeof buf, "%s[%.4f,%.4f,%.4f,%.4f,%.4f,%.6f]",
                              k ? "," : "", d.score, d.box.x0 / W, d.box.y0 / H, d.box.x1 / W,
                              d.box.y1 / H, (double)area / ((double)W * H));
                ds += buf;
            }
            std::snprintf(buf, sizeof buf, "%06d.png", idx);
            nn::save_gray_png(bits.data(), mw, mh, (fs::path(dir) / r.stem / buf).string());
            r.jsonl << "{\"i\":" << idx << ",\"image\":" << json_str(line) << ",\"w\":" << W
                    << ",\"h\":" << H << ",\"ms\":" << ms << ",\"d\":[" << ds << "]}\n";
        }
        if (++idx % 100 == 0) std::printf("%d frames\n", idx);
    }
    std::printf("%d frames, %zu models -> %s\nok\n", idx, runs.size(), dir.c_str());
    return 0;
}

// The Predictor is a local here so it is gone before main() shuts the device down.
int run(int argc, char** argv) {
    std::string model, image, text, out, npy_in, dump, list;
    float conf = 0.25f;
    int   img_size = 640, repeat = 1;
    bool  refine = false, rivals = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model = next();
        else if (a == "--image") image = next();
        else if (a == "--text") text = next();
        else if (a == "--out") out = next();
        else if (a == "--npy") npy_in = next();
        else if (a == "--dump") dump = next();
        else if (a == "--list") list = next();
        else if (a == "--conf") conf = std::strtof(next().c_str(), nullptr);
        else if (a == "--img-size") img_size = std::atoi(next().c_str());
        else if (a == "--repeat") repeat = std::atoi(next().c_str());
        else if (a == "--refine") refine = true;
        else if (a == "--rivals") rivals = true;
    }
    nn::set_log_level(2);
    try {
        if (!list.empty()) {
            NN_CHECK(!model.empty() && !dump.empty(), "--list needs --model and --dump");
            return run_list(model, list, dump, text, conf, img_size, rivals);
        }
        if (model.empty()) {
            // Every cached checkpoint, since the arena is planned from each one's
            // widths and forwardRaw reserves that plan and nothing more.
            int ran = 0;
            const std::string ids = yolo::model_id_list();
            for (size_t a = 0; a < ids.size();) {
                const size_t b = std::min(ids.find(", ", a), ids.size());
                const yolo::ModelSource* src = yolo::find_model_source(ids.substr(a, b - a));
                a = b + 2;
                const std::string path = nn::cached_path(src->onnx);
                if (!fs::exists(path)) continue;
                yolo::Predictor p;
                p.load(src->id);
                if (!yolo::is_checkpoint(path) ||
                    !head_finite(p.forwardRaw(synthetic_canvas(640, 640), 640, 640))) {
                    std::printf("FAIL: %s\n", src->id);
                    return 1;
                }
                std::printf("%s ok\n", src->id);
                ++ran;
            }
            std::printf(ran ? "ok\n" : "SKIP: no YOLO checkpoint cached\n");
            return 0;
        }
        yolo::Predictor p;
        p.load(model);
        // The GUI hands the masker a file, never an id.
        if (const yolo::ModelSource* src = yolo::find_model_source(model)) {
            if (!yolo::is_checkpoint(nn::cached_path(src->onnx))) {
                std::printf("FAIL: %s is not recognised as a YOLO26 checkpoint\n",
                            nn::cached_path(src->onnx).c_str());
                return 1;
            }
        }

        // ---- raw head over a prepared canvas: the parity path --------------
        if (!npy_in.empty() || image.empty()) {
            std::vector<float> chw;
            int H = 640, W = 640;
            if (!npy_in.empty()) {
                std::vector<int64_t> shape;
                NN_CHECK(nn::read_npy_f32(npy_in, chw, shape) && shape.size() == 4 &&
                             shape[0] == 1 && shape[1] == 3,
                         "%s is not a [1, 3, H, W] float32 array", npy_in.c_str());
                H = (int)shape[2];
                W = (int)shape[3];
            } else {
                chw = synthetic_canvas(H, W);
            }
            yolo::RawOutputs r;
            for (int k = 0; k < repeat; ++k) {
                const double t0 = nn::now_ms();
                r = p.forwardRaw(chw, H, W);
                std::printf("forward %d: %.1f ms (%dx%d canvas, %d anchors)\n", k,
                            nn::now_ms() - t0, W, H, r.anchors);
            }
            if (!head_finite(r)) {
                std::printf("FAIL: the head is not finite\n");
                return 1;
            }
            if (!dump.empty()) {
                std::error_code ec;
                fs::create_directories(dump, ec);
                if (r.task == yolo::Task::Semantic) {
                    const int nc = (int)(r.sem.size() / ((size_t)r.sem_h * r.sem_w));
                    nn::write_npy_f32(dump + "/sem.npy", r.sem.data(), {r.sem_h, r.sem_w, nc});
                    std::printf("wrote sem to %s\n", dump.c_str());
                } else {
                    const int nc = (int)(r.scores.size() / (size_t)r.anchors);
                    const int nm = (int)(r.coeff.size() / (size_t)r.anchors);
                    nn::write_npy_f32(dump + "/boxes.npy", r.boxes.data(), {r.anchors, 4});
                    nn::write_npy_f32(dump + "/scores.npy", r.scores.data(), {r.anchors, nc});
                    nn::write_npy_f32(dump + "/coeff.npy", r.coeff.data(), {r.anchors, nm});
                    nn::write_npy_f32(dump + "/protos.npy", r.protos.data(), {r.hp, r.wp, nm});
                    std::printf("wrote boxes/scores/coeff/protos to %s\n", dump.c_str());
                }
            }
            std::printf("ok\n");
            return 0;
        }

        // ---- the public path: an image in, instances out ------------------
        nn::Image img = nn::load_image(image);
        NN_CHECK(!img.empty(), "cannot read %s", image.c_str());
        yolo::DetectOptions o;
        o.conf = conf;
        o.img_size = img_size;
        o.classes = parse_classes(p, text);
        o.refine = refine;
        if (p.task() == yolo::Task::Semantic && conf == 0.25f) o.conf = 0.5f;
        std::vector<yolo::Detection> dets;
        for (int k = 0; k < repeat; ++k) {
            const double t0 = nn::now_ms();
            dets = p.detect(img, o);
            std::printf("detect %d: %.1f ms\n", k, nn::now_ms() - t0);
        }
        std::vector<uint8_t> all((size_t)img.width * img.height, 0);
        for (const yolo::Detection& d : dets) {
            size_t area = 0;
            for (size_t i = 0; i < d.mask.size(); ++i)
                if (d.mask[i]) { ++area; all[i] = 255; }
            std::printf("%-14s %.3f  [%.0f, %.0f, %.0f, %.0f]  mask %zu px\n",
                        p.className(d.cls), d.score, d.box.x0, d.box.y0, d.box.x1, d.box.y1,
                        area);
        }
        std::printf("%zu instances in %dx%d\n", dets.size(), img.width, img.height);
        if (!out.empty()) nn::save_gray_png(all.data(), img.width, img.height, out);
        std::printf("ok\n");
    } catch (const std::exception& e) {
        std::printf("FAIL: %s\n", e.what());
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    const int rc = run(argc, argv);
    std::fflush(stdout);
    nn::shutdown();
    return rc;
}
