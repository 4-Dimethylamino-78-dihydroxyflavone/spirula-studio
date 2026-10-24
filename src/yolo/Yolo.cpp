#include "yolo/Yolo.h"

#include "nn/Ops.h"
#include "nn/core/Error.h"
#include "nn/core/Log.h"
#include "nn/core/Parallel.h"
#include "nn/io/Onnx.h"
#include "nn/vk/Stream.h"
#include "yolo/model/Model.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_set>

namespace yolo {
namespace {

using nn::DType;
using nn::Tensor;
namespace vk = nn::vk;

// COCO, in the order every Ultralytics detection head emits them.
const char* const kCoco[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"};

// Cityscapes' train ids, the order the semantic export's metadata lists.
const char* const kCityscapes[19] = {
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle"};

}  // namespace

Canvas letterbox(const nn::Image& img, int img_size) {
    NN_CHECK(!img.empty() && img.channels == 3, "yolo: the image is empty or not RGB");
    Canvas c;
    c.img_size = img_size;
    c.src_w = img.width;
    c.src_h = img.height;
    const int longest = std::max(img.width, img.height);
    c.r = (img_size > 0 && longest > img_size) ? (float)img_size / (float)longest : 1.0f;
    c.w_fit = std::max(1, (int)std::lround(img.width * c.r));
    c.h_fit = std::max(1, (int)std::lround(img.height * c.r));
    c.W = (c.w_fit + 31) / 32 * 32;
    c.H = (c.h_fit + 31) / 32 * 32;
    const nn::Image src = (c.w_fit == img.width && c.h_fit == img.height)
                              ? img
                              : nn::resize_image(img, c.w_fit, c.h_fit);
    c.hwc.assign((size_t)c.H * c.W * 3, 114.0f / 255.0f);
    nn::parallel_for(c.h_fit, [&](int64_t lo, int64_t hi) {
        for (int64_t y = lo; y < hi; ++y) {
            const uint8_t* s = &src.data[(size_t)y * src.width * 3];
            float* d = &c.hwc[(size_t)y * c.W * 3];
            for (int i = 0; i < c.w_fit * 3; ++i) d[i] = s[i] * (1.0f / 255.0f);
        }
    }, /*min_chunk=*/16);
    return c;
}

namespace {

struct Cand {
    int   anchor = 0, cls = -1;
    float score = 0.0f;
    Box   box;
};

// The one-to-one head needs no NMS: every anchor is its own candidate, kept
// when its best requested class clears the threshold, best scores first.
// `scores` holds the logits of `cls` only, in that order, per anchor.
std::vector<Cand> decode(const HeadOutputs& ho, const std::vector<float>& boxes,
                         const std::vector<float>& scores, const std::vector<int>& cls,
                         const Canvas& cv, const nn::Image& img, const DetectOptions& o) {
    const float conf = std::min(0.999f, std::max(0.001f, o.conf));
    const float thr = std::log(conf / (1.0f - conf));
    const size_t nk = cls.size();
    const float inv = 1.0f / cv.r;
    std::vector<Cand> out;
    int64_t off = 0;
    for (int lvl = 0; lvl < 3; ++lvl) {
        const int h = ho.level_h[lvl], w = ho.level_w[lvl];
        const float s = (float)kStrides[lvl];
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                const int64_t a = off + (int64_t)y * w + x;
                const float* sc = &scores[(size_t)a * nk];
                float best = -INFINITY;
                int   bc = -1;
                for (size_t j = 0; j < nk; ++j)
                    if (sc[j] > best) { best = sc[j]; bc = cls[j]; }
                if (best < thr) continue;
                const float* d = &boxes[(size_t)a * 4];
                Cand k;
                k.anchor = (int)a;
                k.cls = bc;
                k.score = 1.0f / (1.0f + std::exp(-best));
                k.box.x0 = std::min((float)img.width, std::max(0.0f, (x + 0.5f - d[0]) * s * inv));
                k.box.y0 = std::min((float)img.height, std::max(0.0f, (y + 0.5f - d[1]) * s * inv));
                k.box.x1 = std::min((float)img.width, std::max(0.0f, (x + 0.5f + d[2]) * s * inv));
                k.box.y1 = std::min((float)img.height, std::max(0.0f, (y + 0.5f + d[3]) * s * inv));
                out.push_back(k);
            }
        off += (int64_t)h * w;
    }
    std::stable_sort(out.begin(), out.end(),
                     [](const Cand& a, const Cand& b) { return a.score > b.score; });
    if ((int)out.size() > o.max_det) out.resize((size_t)o.max_det);
    return out;
}

// One device map -> the image: resized to the canvas at image scale,
// thresholded and packed on the device, then cropped on the host to the image
// rectangle and, when one is given, the box.
struct MaskFetch {
    Tensor bytes;
    std::vector<uint8_t> tmp;
    int Ho = 0, Wo = 0;

    MaskFetch(vk::Arena& arena, int Ho_, int Wo_) : Ho(Ho_), Wo(Wo_) {
        bytes = nn::arena_tensor(arena, DType::U8, ((int64_t)Ho * Wo + 3) / 4 * 4);
    }
    void fetch(const Tensor& map, float threshold, const nn::Image& img, const Box* box,
               std::vector<uint8_t>& out) {
        nn::resize_binarize(bytes, map, Ho, Wo, threshold);
        read(img, box, out);
    }
    // `bytes` as written, cropped to the image and `box`. Only the rows kept
    // come down, straight into `out` when they are already its rows.
    void read(const nn::Image& img, const Box* box, std::vector<uint8_t>& out) {
        const int W = img.width, H = img.height;
        vk::Stream& s = vk::Stream::get();
        if (!box && Wo == W) {
            out.resize((size_t)W * H);
            s.download(out.data(), bytes.ptr, out.size());
            return;
        }
        int x0 = 0, x1 = W, y0 = 0, y1 = H;
        if (box) {
            x0 = std::max(0, (int)std::floor(box->x0));
            x1 = std::min(W, (int)std::ceil(box->x1));
            y0 = std::max(0, (int)std::floor(box->y0));
            y1 = std::min(H, (int)std::ceil(box->y1));
        }
        out.assign((size_t)W * H, 0);
        if (x1 <= x0 || y1 <= y0) return;
        tmp.resize((size_t)(y1 - y0) * Wo);
        s.download(tmp.data(), bytes.ptr + (uint64_t)y0 * Wo, tmp.size());
        for (int y = y0; y < y1; ++y)
            std::memcpy(&out[(size_t)y * W + x0], &tmp[(size_t)(y - y0) * Wo + x0],
                        (size_t)(x1 - x0));
    }
};

// Each survivor's mask: its coefficients against the prototypes in one GEMM,
// then each row through MaskFetch at logit 0 (probability 0.5, Ultralytics'
// gt_(0.0)).
void instance_masks(Model& m, const HeadOutputs& ho, int nm, const std::vector<Cand>& cands,
                    const nn::Image& img, MaskFetch& fetch, std::vector<Detection>& dets) {
    const int n = (int)cands.size();
    const int64_t hw = (int64_t)ho.hp * ho.wp;
    std::vector<int32_t> anchors((size_t)n);
    for (int i = 0; i < n; ++i) anchors[(size_t)i] = cands[(size_t)i].anchor;
    Tensor ids = nn::arena_tensor(m.arena, DType::I32, n);
    vk::Stream::get().upload(ids.ptr, anchors.data(), anchors.size() * sizeof(int32_t));
    Tensor cfd = nn::arena_tensor(m.arena, DType::F32, n, nm, 1, 1, 2);
    nn::gather_rows(cfd, ho.coeff, ids);
    Tensor logits = nn::arena_tensor(m.arena, DType::F32, n, hw, 1, 1, 2);
    nn::matmul_nt(logits, cfd, ho.protos.view(hw, nm));
    for (int i = 0; i < n; ++i)
        fetch.fetch(logits.offsetElems(i * hw).view(ho.hp, ho.wp, 1), 0.0f, img,
                    &cands[(size_t)i].box, dets[(size_t)i].mask);
}

// ---------------------------------------------------------------------------
// The sky refinement (src/yolo/README.md, "The sky pass")
// ---------------------------------------------------------------------------

constexpr int   kSkyClass = 10;            // kCityscapes
// Below it, or the threshold if lower, the colour is not consulted. 0.2 / 0.1 /
// 0.05 left 97k / 64k / 47k px of trees_bright's halo over 3 px (205k plain),
// with no false sky on the facade and building frames at any of them.
constexpr float kGuideFloor = 0.1f;

// The sky decided per pixel from its probability and the image, the colour
// models measured on the device from the canvas the network saw.
void sky_mask(vk::Arena& arena, const Tensor& pc, const Tensor& canvas, const Canvas& cv,
              const nn::Image& img, float threshold, MaskFetch& fetch,
              std::vector<uint8_t>& out) {
    const int64_t h = pc.dim(0), w = pc.dim(1);
    const nn::GuideStats gs;
    Tensor models = nn::arena_tensor(arena, DType::F32, h, w, nn::kGuideChannels, 1, 3);
    Tensor scratch = nn::arena_tensor(arena, DType::F32, nn::guide_scratch_elems(h, w));
    nn::guide_models(models, pc, canvas, cv.h_fit, cv.w_fit, scratch, gs);
    vk::Stream& s = vk::Stream::get();
    s.flush();   // the forward runs while the image is copied up
    Tensor rgb = nn::arena_tensor(arena, DType::U8, ((int64_t)img.data.size() + 3) / 4 * 4);
    s.upload(rgb.ptr, img.data.data(), img.data.size());
    nn::guided_binarize(fetch.bytes, pc, models, rgb, img.height, img.width, fetch.Ho, fetch.Wo,
                        threshold, std::min(kGuideFloor, threshold), gs.eps);
    fetch.read(img, nullptr, out);
}

}  // namespace

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

int class_count(Task task) { return task == Task::Semantic ? 19 : 80; }

const char* class_name(Task task, int id) {
    if (id < 0 || id >= class_count(task)) return "?";
    return task == Task::Semantic ? kCityscapes[id] : kCoco[id];
}

int class_id(Task task, const std::string& name) {
    const size_t b = name.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return -1;
    const size_t e = name.find_last_not_of(" \t\r\n");
    std::string key = name.substr(b, e - b + 1);
    for (char& ch : key) ch = (char)std::tolower((unsigned char)ch);
    for (int i = 0; i < class_count(task); ++i)
        if (key == class_name(task, i)) return i;
    char* end = nullptr;
    const long n = std::strtol(key.c_str(), &end, 10);
    if (end != key.c_str() && *end == '\0' && n >= 0 && n < class_count(task)) return (int)n;
    return -1;
}

bool is_checkpoint(const std::string& path) {
    try {
        // A structure-only read lists no initializers, so a weight is found
        // where a node consumes it.
        const nn::OnnxFile f = nn::read_onnx_structure(path);
        std::unordered_set<std::string> used;
        for (const nn::OnnxNode& n : f.nodes) used.insert(n.inputs.begin(), n.inputs.end());
        auto has = [&](const char* name) { return used.count(name) != 0; };
        if (!has("model.0.conv.weight")) return false;
        return has("model.17.classifier.1.weight") ||
               (has("model.23.proto.cv3.conv.weight") && has("model.23.one2one_cv2.0.2.weight"));
    } catch (const std::exception&) {
        return false;
    }
}

struct Predictor::Impl {
    Model m;
};

Predictor::Predictor() : impl_(new Impl) {}
Predictor::~Predictor() { unload(); }

void Predictor::load(const std::string& id_or_path) {
    unload();
    impl_.reset(new Impl);
    impl_->m.w.load(resolve_model(id_or_path));
}

bool Predictor::loaded() const { return impl_ && impl_->m.w.loaded(); }

void Predictor::unload() {
    if (!impl_) return;
    vk::Stream::get().drain();
    impl_->m.w.release();
    impl_->m.arena.release();
}

uint64_t Predictor::deviceBytes() const { return impl_->m.w.deviceBytes(); }

Task Predictor::task() const {
    return loaded() && impl_->m.w.hp().head == HeadKind::Semantic ? Task::Semantic
                                                                  : Task::Instance;
}

std::vector<Detection> Predictor::detect(const nn::Image& image, const DetectOptions& o,
                                         const Canvas* canvas) {
    NN_CHECK(loaded(), "yolo: no model loaded");
    NN_CHECK(!image.empty() && image.channels == 3, "yolo: the image is empty or not RGB");
    Model& m = impl_->m;
    const Hparams& hp = m.w.hp();
    const bool semantic = hp.head == HeadKind::Semantic;
    NN_CHECK(!canvas || (canvas->img_size == o.img_size && canvas->src_w == image.width &&
                         canvas->src_h == image.height),
             "yolo: the canvas was made from another image or size");
    Canvas own;
    if (!canvas) own = letterbox(image, o.img_size);
    const Canvas& cv = canvas ? *canvas : own;
    const int64_t hw = (int64_t)(cv.H / 4) * (cv.W / 4);
    // The whole canvas at image scale, so every mask row maps 1:1 onto the image.
    const int Wo = std::max(image.width, (int)std::lround(cv.W / cv.r));
    const int Ho = std::max(image.height, (int)std::lround(cv.H / cv.r));
    // The refined sky also holds the image and one colour table on the device.
    const uint64_t guide = o.refine && semantic
                               ? (uint64_t)image.data.size() +
                                     (uint64_t)nn::guide_scratch_elems(cv.H / 8, cv.W / 8) * 4 +
                                     (uint64_t)hw / 4 * nn::kGuideChannels * 4
                               : 0;
    // The requested classes' logits, gathered so only they come down.
    std::vector<int> cls = o.classes;
    if (cls.empty())
        for (int c = 0; c < hp.nc; ++c) cls.push_back(c);
    for (int c : cls) NN_CHECK(c >= 0 && c < hp.nc, "yolo: class %d is not one of the %d", c, hp.nc);
    const uint64_t picked =
        semantic || o.classes.empty() ? 0 : (uint64_t)cv.H * cv.W / 48 * cls.size() * 4;
    m.arena.reserve(m.planArena(cv.H, cv.W) + (uint64_t)o.max_det * (uint64_t)hw * 4 +
                    (uint64_t)Ho * (uint64_t)Wo + guide + picked + (16ull << 20));
    const uint64_t cap = m.arena.capacity();

    std::vector<Detection> dets;
    {
        vk::ArenaScope scope(m.arena);
        Tensor img = nn::arena_tensor(m.arena, DType::F32, cv.H, cv.W, 3, 1, 3);
        nn::tensor_from_host(img, cv.hwc.data(), (int64_t)cv.hwc.size());
        const HeadOutputs ho = m.forward(img, cv.H, cv.W);
        if (semantic) {
            MaskFetch fetch(m.arena, Ho, Wo);
            const int64_t n = (int64_t)ho.sem_h * ho.sem_w;
            for (int c : cls) {
                Detection d;
                d.cls = c;
                d.score = 1.0f;
                if (o.masks) {
                    Tensor pc = nn::arena_tensor(m.arena, DType::F32, ho.sem_h, ho.sem_w, 1, 1, 3);
                    nn::strided_copy(pc, ho.sem.offsetElems(c), n, 1, hp.nc, 1);
                    const float t = std::min(0.999f, std::max(0.001f, o.conf));
                    if (o.refine && c == kSkyClass)
                        sky_mask(m.arena, pc, img, cv, image, t, fetch, d.mask);
                    else
                        fetch.fetch(pc, t, image, nullptr, d.mask);
                }
                dets.push_back(std::move(d));
            }
        } else {
            const int64_t k = (int64_t)cls.size();
            Tensor picked_scores = ho.scores;
            if (!o.classes.empty()) {
                picked_scores = nn::arena_tensor(m.arena, DType::F32, ho.anchors, k, 1, 1, 2);
                for (int64_t j = 0; j < k; ++j)
                    nn::strided_copy(picked_scores.offsetElems(j), ho.scores.offsetElems(cls[j]),
                                     ho.anchors, 1, hp.nc, k);
            }
            std::vector<float> boxes((size_t)ho.anchors * 4), scores((size_t)(ho.anchors * k));
            nn::tensor_to_host(ho.boxes, boxes.data(), (int64_t)boxes.size());
            nn::tensor_to_host(picked_scores, scores.data(), (int64_t)scores.size());
            const std::vector<Cand> cands = decode(ho, boxes, scores, cls, cv, image, o);
            dets.resize(cands.size());
            for (size_t i = 0; i < cands.size(); ++i) {
                dets[i].box = cands[i].box;
                dets[i].score = cands[i].score;
                dets[i].cls = cands[i].cls;
            }
            if (o.masks && !cands.empty()) {
                MaskFetch fetch(m.arena, Ho, Wo);
                instance_masks(m, ho, hp.nm, cands, image, fetch, dets);
            }
        }
    }
    NN_CHECK(m.arena.capacity() == cap,
             "yolo: the arena grew from %.0f to %.0f MB mid-pass; planArena is wrong",
             (double)cap / 1e6, (double)m.arena.capacity() / 1e6);
    return dets;
}

RawOutputs Predictor::forwardRaw(const std::vector<float>& chw, int H, int W) {
    NN_CHECK(loaded(), "yolo: no model loaded");
    NN_CHECK((int64_t)chw.size() == (int64_t)3 * H * W, "yolo: input is not [3, %d, %d]", H, W);
    Model& m = impl_->m;
    const Hparams& hp = m.w.hp();
    std::vector<float> hwc(chw.size());
    const size_t plane = (size_t)H * W;
    for (size_t i = 0; i < plane; ++i)
        for (int c = 0; c < 3; ++c) hwc[i * 3 + c] = chw[c * plane + i];
    m.arena.reserve(m.planArena(H, W));
    const uint64_t cap = m.arena.capacity();
    RawOutputs r;
    r.task = task();
    {
        vk::ArenaScope scope(m.arena);
        Tensor img = nn::arena_tensor(m.arena, DType::F32, H, W, 3, 1, 3);
        nn::tensor_from_host(img, hwc.data(), (int64_t)hwc.size());
        const HeadOutputs ho = m.forward(img, H, W);
        if (hp.head == HeadKind::Semantic) {
            r.sem_h = ho.sem_h;
            r.sem_w = ho.sem_w;
            r.sem.resize((size_t)ho.sem_h * ho.sem_w * hp.nc);
            nn::tensor_to_host(ho.sem, r.sem.data(), (int64_t)r.sem.size());
        } else {
            r.anchors = ho.anchors;
            r.hp = ho.hp;
            r.wp = ho.wp;
            r.boxes.resize((size_t)ho.anchors * 4);
            r.scores.resize((size_t)ho.anchors * hp.nc);
            r.coeff.resize((size_t)ho.anchors * hp.nm);
            r.protos.resize((size_t)ho.hp * ho.wp * hp.nm);
            nn::tensor_to_host(ho.boxes, r.boxes.data(), (int64_t)r.boxes.size());
            nn::tensor_to_host(ho.scores, r.scores.data(), (int64_t)r.scores.size());
            nn::tensor_to_host(ho.coeff, r.coeff.data(), (int64_t)r.coeff.size());
            nn::tensor_to_host(ho.protos, r.protos.data(), (int64_t)r.protos.size());
        }
    }
    NN_CHECK(m.arena.capacity() == cap,
             "yolo: the arena grew from %.0f to %.0f MB mid-pass; planArena is wrong",
             (double)cap / 1e6, (double)m.arena.capacity() / 1e6);
    NN_LOG_INFO("[yolo] arena peak %.0f of %.0f MB\n", (double)m.arena.highWater() / 1e6,
                (double)cap / 1e6);
    return r;
}

}  // namespace yolo
