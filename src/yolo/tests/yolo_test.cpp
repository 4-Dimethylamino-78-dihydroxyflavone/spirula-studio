// YOLO26 gate: a checkpoint loads, a canvas runs, the head is finite. The
// network's numbers are tools/yolo/compare_ort.py's job -- we do not own
// these weights and cannot embed a golden copy.
//
//   ./build_vulkan/yolo_test                                    # cached checkpoint, synthetic canvas, or SKIP
//   ./build_vulkan/yolo_test --model ID|PATH --image IMG [--text "person; car"] [--conf F]
//                            [--img-size N] [--refine] [--out mask.png] [--repeat N]
//   ./build_vulkan/yolo_test --model ID|PATH --npy input.npy --dump DIR      # raw head, for the parity script

#include "yolo/Yolo.h"

#include "nn/Device.h"
#include "nn/core/Error.h"
#include "nn/core/Log.h"
#include "nn/io/Image.h"
#include "nn/io/StageDump.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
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

// The Predictor is a local here so it is gone before main() shuts the device down.
int run(int argc, char** argv) {
    std::string model, image, text, out, npy_in, dump;
    float conf = 0.25f;
    int   img_size = 640, repeat = 1;
    bool  refine = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--model") model = next();
        else if (a == "--image") image = next();
        else if (a == "--text") text = next();
        else if (a == "--out") out = next();
        else if (a == "--npy") npy_in = next();
        else if (a == "--dump") dump = next();
        else if (a == "--conf") conf = std::strtof(next().c_str(), nullptr);
        else if (a == "--img-size") img_size = std::atoi(next().c_str());
        else if (a == "--repeat") repeat = std::atoi(next().c_str());
        else if (a == "--refine") refine = true;
    }
    nn::set_log_level(2);
    try {
        if (model.empty()) {
            for (const char* id : {"yolo26n-seg", "yolo26s-seg"}) {
                const yolo::ModelSource* src = yolo::find_model_source(id);
                if (fs::exists(nn::cached_path(src->onnx))) { model = id; break; }
            }
            if (model.empty()) {
                std::printf("SKIP: no YOLO checkpoint cached\n");
                return 0;
            }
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
                // A canvas with structure in it: a bright disc on a textured ground.
                chw.resize((size_t)3 * H * W);
                for (int y = 0; y < H; ++y)
                    for (int x = 0; x < W; ++x) {
                        const bool disc = (x - 320) * (x - 320) + (y - 300) * (y - 300) < 150 * 150;
                        const float t = (float)((x * 7 + y * 3) % 23) / 60.0f;
                        chw[(size_t)0 * H * W + (size_t)y * W + x] = disc ? 0.9f : 0.2f + t;
                        chw[(size_t)1 * H * W + (size_t)y * W + x] = disc ? 0.3f : 0.25f + t;
                        chw[(size_t)2 * H * W + (size_t)y * W + x] = disc ? 0.2f : 0.3f + t;
                    }
            }
            yolo::RawOutputs r;
            for (int k = 0; k < repeat; ++k) {
                const double t0 = nn::now_ms();
                r = p.forwardRaw(chw, H, W);
                std::printf("forward %d: %.1f ms (%dx%d canvas, %d anchors)\n", k,
                            nn::now_ms() - t0, W, H, r.anchors);
            }
            if (!finite(r.boxes) || !finite(r.scores) || !finite(r.coeff) || !finite(r.protos) ||
                !finite(r.sem)) {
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
