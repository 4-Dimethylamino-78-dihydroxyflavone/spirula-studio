#include "sam/Masking.h"

#include "birefnet/BiRefNet.h"
#include "gdino/GroundingDino.h"
#include "nn/core/Parallel.h"
#include "yolo/Yolo.h"

#include <algorithm>
#include <cstring>
#include <future>
#include <map>
#include <optional>

namespace sam {

std::vector<std::string> split_phrases(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= s.size()) {
        const size_t end = s.find(';', start);
        std::string p = s.substr(start, end == std::string::npos ? std::string::npos
                                                                 : end - start);
        const size_t b = p.find_first_not_of(" \t");
        const size_t e = p.find_last_not_of(" \t");
        if (b != std::string::npos) out.push_back(p.substr(b, e - b + 1));
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return out;
}

nn::Image downscale_to_fit(const nn::Image& src, int max_size) {
    const int longest = std::max(src.width, src.height);
    if (max_size <= 0 || longest <= max_size || src.empty()) return src;

    // PIL's Image.resize((w, h)) rounds the target down, as mask.py's
    // int(size * scale) does; the sampling below is the plain box-free bilinear
    // the model's own preprocessing would have applied anyway.
    const double sc = (double)max_size / (double)longest;
    nn::Image out;
    out.width = std::max(1, (int)(src.width * sc));
    out.height = std::max(1, (int)(src.height * sc));
    out.channels = src.channels;
    out.data.resize((size_t)out.width * out.height * 3);

    const double sx = (double)src.width / out.width;
    const double sy = (double)src.height / out.height;
    // Each column's taps once, as byte offsets. A source row's horizontal blend
    // is the same double whichever output row reads it, so each is made once and
    // kept while the next output row may want it; the sums are unchanged.
    std::vector<int> xa((size_t)out.width), xb((size_t)out.width);
    std::vector<double> wxs((size_t)out.width);
    for (int x = 0; x < out.width; ++x) {
        double fx = (x + 0.5) * sx - 0.5;
        if (fx < 0.0) fx = 0.0;
        const int x0 = (int)fx;
        xa[(size_t)x] = x0 * 3;
        xb[(size_t)x] = ((x0 < src.width - 1) ? x0 + 1 : x0) * 3;
        wxs[(size_t)x] = fx - x0;
    }
    const size_t row_n = (size_t)out.width * 3;
    // Row-parallel: at 4K in, this is tens of milliseconds of the per-frame
    // budget on one thread and a rounding error on many, and every caller runs
    // it once per frame with the GPU idle behind it.
    nn::parallel_for(out.height, [&](int64_t y_lo, int64_t y_hi) {
    std::vector<double> slot[2] = {std::vector<double>(row_n), std::vector<double>(row_n)};
    int key[2] = {-1, -1};
    auto blended = [&](int r, int other) -> const double* {
        for (int i = 0; i < 2; ++i)
            if (key[i] == r) return slot[i].data();
        const int i = key[0] == other ? 1 : 0;
        const uint8_t* row = &src.data[(size_t)r * src.width * 3];
        double* h = slot[i].data();
        for (int x = 0; x < out.width; ++x) {
            const double wx = wxs[(size_t)x];
            const uint8_t* p = row + xa[(size_t)x];
            const uint8_t* q = row + xb[(size_t)x];
            for (int c = 0; c < 3; ++c)
                h[x * 3 + c] = (1 - wx) * (double)p[c] + wx * (double)q[c];
        }
        key[i] = r;
        return h;
    };
    for (int y = (int)y_lo; y < (int)y_hi; ++y) {
        double fy = (y + 0.5) * sy - 0.5;
        if (fy < 0.0) fy = 0.0;
        const int y0 = (int)fy;
        const int y1 = (y0 < src.height - 1) ? y0 + 1 : y0;
        const double wy = fy - y0;
        const double* h0 = blended(y0, y1);
        const double* h1 = blended(y1, y0);
        uint8_t* o = &out.data[(size_t)y * row_n];
        for (size_t i = 0; i < row_n; ++i) {
            const double v = (1 - wy) * h0[i] + wy * h1[i];
            o[i] = (uint8_t)std::min(255, std::max(0, (int)(v + 0.5)));
        }
    }
    }, /*min_chunk=*/16);
    return out;
}

namespace {

// Nearest-neighbour, matching mask.py's Image.NEAREST upscale back to the
// source resolution, each byte through `map` on the way. Anything smoother
// would put grey along every edge of a mask that is by definition binary.
template <class Map>
void upscale_nearest(const std::vector<uint8_t>& src, int sw, int sh,
                     std::vector<uint8_t>& dst, int dw, int dh, const Map& map) {
    dst.resize((size_t)dw * dh);
    std::vector<int> xs((size_t)dw);
    for (int x = 0; x < dw; ++x) xs[(size_t)x] = std::min(sw - 1, (int)((int64_t)x * sw / dw));
    nn::parallel_for(dh, [&](int64_t y_lo, int64_t y_hi) {
        int prev = -1;
        for (int y = (int)y_lo; y < (int)y_hi; ++y) {
            const int sy = std::min(sh - 1, (int)((int64_t)y * sh / dh));
            uint8_t* d = dst.data() + (size_t)y * dw;
            if (sy == prev) {
                std::memcpy(d, d - dw, (size_t)dw);
                continue;
            }
            prev = sy;
            const uint8_t* s = src.data() + (size_t)sy * sw;
            for (int x = 0; x < dw; ++x) d[x] = map(s[xs[(size_t)x]]);
        }
    }, /*min_chunk=*/64);
}

}  // namespace

struct Masker::Impl {
    sam::Session session;
    birefnet::Predictor subject;
    gdino::Detector detector;
    yolo::Predictor classes;
    // The semantic model `feature_model` names, answering `feat` on its own.
    yolo::Predictor features;
    bool subject_mode = false, class_mode = false;
    std::string loaded_subject, loaded_detector, loaded_classes, loaded_features;
    // The class ids `pos`, `neg` and `feat` name, in the model that reads them.
    std::vector<int> pos_ids, neg_ids, feat_ids;
    std::string error;
    // One tracker per positive phrase, plus -- when there are clicks -- one
    // more that only ever propagates what was seeded into it by hand.
    std::vector<std::unique_ptr<sam::Tracker>> trackers;
    std::unique_ptr<sam::Tracker> visual;
    std::vector<std::string> pos, neg, feat;
    MaskOptions opts;
    int64_t frame = 0;
    // Seeds not yet applied, in frame order, and the instance each object was
    // given when its first seed landed.
    std::vector<SeedPrompt> pending;
    std::map<int, int> instance_of;
    // The class memory: where each positive class was found with confidence,
    // and on which of the sequence's frames (`step` counts them).
    std::vector<std::pair<int64_t, yolo::DetectOptions::Seen>> seen;
    int64_t step = 0;

    static void append(sam::Result& all, const sam::Result& r) {
        all.detections.insert(all.detections.end(), r.detections.begin(),
                              r.detections.end());
    }

    // Clicks arrive in pixels of the caller's image; the model sees the
    // downscaled one.
    static sam::VisualPrompt scaled_prompt(const sam::VisualPrompt& in, double fx,
                                           double fy) {
        sam::VisualPrompt vp = in;
        for (auto& p : vp.pos_points) { p.x = (float)(p.x * fx); p.y = (float)(p.y * fy); }
        for (auto& p : vp.neg_points) { p.x = (float)(p.x * fx); p.y = (float)(p.y * fy); }
        vp.box.x0 = (float)(vp.box.x0 * fx);
        vp.box.x1 = (float)(vp.box.x1 * fx);
        vp.box.y0 = (float)(vp.box.y0 * fy);
        vp.box.y1 = (float)(vp.box.y1 * fy);
        return vp;
    }

    // For the overlay and the subject mask's margin; the pipeline's own
    // mask_bounding_box lives behind sam/pipeline/, which this file is not part of.
    static sam::Box bounding_box(const sam::Mask& m) {
        int x0 = m.width, y0 = m.height, x1 = -1, y1 = -1;
        for (int y = 0; y < m.height; ++y)
            for (int x = 0; x < m.width; ++x)
                if (m.data[(size_t)y * m.width + x] > 127) {
                    if (x < x0) x0 = x;
                    if (x > x1) x1 = x;
                    if (y < y0) y0 = y;
                    if (y > y1) y1 = y;
                }
        if (x1 < 0) return {};
        return {(float)x0, (float)y0, (float)x1, (float)y1};
    }
};

Masker::Masker() : impl_(new Impl()) {}
Masker::~Masker() = default;

const std::string& Masker::lastError() const {
    return impl_->error.empty() ? impl_->session.lastError() : impl_->error;
}
sam::Session& Masker::session() { return impl_->session; }
bool Masker::subjectMode() const { return impl_->subject_mode; }
bool Masker::classMode() const { return impl_->class_mode; }
bool Masker::hasTarget() const {
    return impl_->subject_mode || !impl_->pos.empty() || !impl_->opts.seeds.empty();
}
bool Masker::hasFeatureMask() const { return !impl_->feat.empty(); }

void Masker::new_sequence() { impl_->seen.clear(); }

void Masker::unload() {
    impl_->trackers.clear();
    impl_->visual.reset();
    impl_->session.unload();
    impl_->subject.unload();
    impl_->detector.unload();
    impl_->classes.unload();
    impl_->features.unload();
    impl_->loaded_subject.clear();
    impl_->loaded_detector.clear();
    impl_->loaded_classes.clear();
    impl_->loaded_features.clear();
}

// The score a remembered class's candidate must still reach. On one lens of a
// 360 walk, 0.05 over 15 frames took the frames masked from 115 of 540
// to 350; 44 of 48 sampled additions were the person (src/yolo/README.md).
constexpr float kWeakFloor = 0.05f;

bool is_subject_model(const std::string& model) {
    return birefnet::find_model_source(model) != nullptr || birefnet::is_checkpoint(model);
}

bool is_class_model(const std::string& model) {
    return yolo::find_model_source(model) != nullptr || yolo::is_checkpoint(model);
}

namespace {

// Every phrase as a class id of `model`, or the one that is not a class in `bad`.
bool class_ids(const yolo::Predictor& model, const std::vector<std::string>& phrases,
               std::vector<int>& ids, std::string& bad) {
    ids.clear();
    for (const std::string& p : phrases) {
        const int id = model.classId(p);
        if (id < 0) { bad = p; return false; }
        ids.push_back(id);
    }
    return true;
}

// Three examples of what `model` can be asked for, for an error message.
std::string class_examples(const yolo::Predictor& model) {
    std::string s;
    const int pick[3] = {model.task() == yolo::Task::Semantic ? 10 : 0,
                         model.task() == yolo::Task::Semantic ? 8 : 2,
                         model.task() == yolo::Task::Semantic ? 2 : 16};
    for (int id : pick) s += std::string(s.empty() ? "" : ", ") + model.className(id);
    return s;
}

}  // namespace

bool Masker::init(const MaskOptions& o, std::string& error) {
    // init() is also how a policy is *changed* -- the mask preview calls it on
    // every edit -- so everything a previous run accumulated goes first. The
    // trackers hold a reference to the session and must not outlive its model.
    impl_->trackers.clear();
    impl_->visual.reset();
    impl_->instance_of.clear();
    impl_->seen.clear();
    impl_->step = 0;
    impl_->frame = 0;
    impl_->opts = o;
    impl_->pos = split_phrases(o.text);
    impl_->neg = split_phrases(o.neg_text);
    impl_->feat = split_phrases(o.feature_text);
    // Exceptions to nothing: with only feature phrases there is no union for
    // them to carve out of.
    if (impl_->pos.empty() && o.seeds.empty()) impl_->neg.clear();
    impl_->pending = o.seeds;
    // Applied in frame order regardless of the order they were given in, so a
    // correction drawn on frame 200 cannot land before the click on frame 3
    // that created the object it corrects.
    std::stable_sort(impl_->pending.begin(), impl_->pending.end(),
                     [](const SeedPrompt& a, const SeedPrompt& b) {
                         return a.frame < b.frame;
                     });
    impl_->error.clear();
    impl_->subject_mode = is_subject_model(o.model);
    impl_->class_mode = !impl_->subject_mode && is_class_model(o.model);
    const bool feat_own = !o.feature_model.empty() && !impl_->feat.empty();
    // BiRefNet reads no words and a COCO model has no sky class: without a
    // feature model of their own, feature phrases have nothing to run on.
    if ((impl_->subject_mode || impl_->class_mode) && !feat_own) impl_->feat.clear();
    try {
        if (!impl_->subject_mode && !impl_->loaded_subject.empty()) {
            impl_->subject.unload();
            impl_->loaded_subject.clear();
        }
        if (!impl_->class_mode && !impl_->loaded_classes.empty()) {
            impl_->classes.unload();
            impl_->loaded_classes.clear();
        }
        if (feat_own) {
            if (impl_->loaded_features != o.feature_model) {
                impl_->features.load(o.feature_model);
                impl_->loaded_features = o.feature_model;
            }
            std::string bad;
            if (!class_ids(impl_->features, impl_->feat, impl_->feat_ids, bad)) {
                error = "'" + bad + "' is not a class the feature model knows (it has " +
                        class_examples(impl_->features) + ", ...)";
                return false;
            }
        } else if (!impl_->loaded_features.empty()) {
            impl_->features.unload();
            impl_->loaded_features.clear();
        }
        if (impl_->subject_mode) {
            if (impl_->loaded_subject != o.model) {
                impl_->session.unload();
                impl_->detector.unload();
                impl_->loaded_detector.clear();
                impl_->subject.load(o.model);
                impl_->loaded_subject = o.model;
            }
            return true;
        }
        if (impl_->class_mode) {
            if (!o.detector.empty()) {
                error = "a YOLO model finds its own boxes; --detector does not apply to it";
                return false;
            }
            if (!o.seeds.empty()) {
                error = "a YOLO model reads class names, not clicks; name the class with --text";
                return false;
            }
            if (impl_->loaded_classes != o.model) {
                impl_->session.unload();
                impl_->detector.unload();
                impl_->loaded_detector.clear();
                impl_->classes.load(o.model);
                impl_->loaded_classes = o.model;
            }
            std::string bad;
            if (!class_ids(impl_->classes, impl_->pos, impl_->pos_ids, bad) ||
                !class_ids(impl_->classes, impl_->neg, impl_->neg_ids, bad)) {
                error = "'" + bad + "' is not a class this model knows (it has " +
                        class_examples(impl_->classes) + ", ...)";
                return false;
            }
            // A sky model of its own can be the whole job.
            if (impl_->pos_ids.empty() && impl_->feat.empty()) {
                error = "nothing to segment: give --text with a class name (" +
                        class_examples(impl_->classes) + ", ...)";
                return false;
            }
            return true;
        }
        if (o.detector.empty()) {
            impl_->detector.unload();
            impl_->loaded_detector.clear();
        } else if (impl_->loaded_detector != o.detector &&
                   (!impl_->pos.empty() || !impl_->neg.empty() || !impl_->feat.empty())) {
            impl_->detector.load(o.detector);
            impl_->loaded_detector = o.detector;
        }
    } catch (const std::exception& e) {
        error = e.what();
        return false;
    }
    if (impl_->pos.empty() && impl_->pending.empty() && impl_->feat.empty()) {
        error = "nothing to segment: give --text, or --point to click on an object";
        return false;
    }

    sam::ModelParams mp;
    mp.model_path = o.model;
    // One spelling, parsed by the shared resolver: an ordinal is an ordinal,
    // a name is a name, "uuid:<hex>" is an identity -- never a name substring.
    mp.device = o.device;
    mp.validation = o.validate;
    mp.profile = o.profile;
    mp.img_size = o.img_size;
    if (!impl_->session.loadModel(mp)) {
        error = impl_->session.lastError();
        return false;
    }
    if ((!impl_->pos.empty() || !impl_->feat.empty()) && o.detector.empty() &&
        !impl_->session.supportsTextPrompts()) {
        error = "this checkpoint has no text encoder, so --text cannot be used; seed an "
                "instance with --point, or pair it with --detector gdino-tiny (SAM 2 "
                "checkpoints are visual-only)";
        return false;
    }

    if (o.video) {
        // One tracker per positive phrase, all reading the same backbone pass.
        auto make = [&](const std::string& phrase) {
            sam::VideoParams vp;
            vp.text_prompt = phrase;
            vp.score_threshold = o.threshold;
            vp.nms_threshold = o.nms;
            vp.detect_every = o.detect_every;
            vp.max_memory_frames = o.memory_frames;
            return std::make_unique<sam::Tracker>(impl_->session, vp);
        };
        // Grounding DINO detects every frame afresh, so text needs no tracker.
        if (o.detector.empty())
            for (const std::string& p : impl_->pos) impl_->trackers.push_back(make(p));
        // Clicked objects get their own tracker with no text, so the detector
        // never invents a second instance of something the user pointed at.
        if (!impl_->pending.empty()) impl_->visual = make("");
    }
    return true;
}

struct Masker::Prepared {
    int src_w = 0, src_h = 0;
    nn::Image scaled;   // empty when the frame already fits: run() reads the frame
};

std::shared_ptr<const Masker::Prepared> Masker::prepare(const nn::Image& image) const {
    const Impl& s = *impl_;
    auto p = std::make_shared<Prepared>();
    p->src_w = image.width;
    p->src_h = image.height;
    if (s.opts.max_size > 0 && std::max(image.width, image.height) > s.opts.max_size)
        p->scaled = downscale_to_fit(image, s.opts.max_size);
    return p;
}

bool Masker::run(const nn::Image& image, sam::Mask& out, sam::Result* overlay_out,
                 int64_t frame_id, sam::Mask* features_out, const Prepared* prepared) {
    Impl& s = *impl_;
    if (frame_id < 0) frame_id = s.frame;
    if (features_out) *features_out = sam::Mask{};
    // No decoder passes for a second mask nobody reads, and none on the SAM
    // side when a feature model answers the phrases itself.
    const std::vector<std::string> no_phrases;
    const std::vector<std::string>& feat = features_out ? s.feat : no_phrases;
    const bool feat_own = !s.opts.feature_model.empty();
    const std::vector<std::string>& feat_sam = feat_own ? no_phrases : feat;
    std::shared_ptr<const Prepared> own;
    if (!prepared) {
        own = prepare(image);
        prepared = own.get();
    }
    if (prepared->src_w != image.width || prepared->src_h != image.height) {
        s.error = "the prepared frame was made from another image";
        return false;
    }
    const nn::Image& scaled = prepared->scaled.empty() ? image : prepared->scaled;
    const size_t n = (size_t)scaled.width * scaled.height;
    const double fx = (double)scaled.width / std::max(1, image.width);
    const double fy = (double)scaled.height / std::max(1, image.height);
    std::vector<uint8_t> hit(n, 0);
    // Both YOLO models read the same canvas, made once.
    const int yolo_size = s.opts.img_size > 0 ? s.opts.img_size : 640;
    std::optional<yolo::Canvas> canvas;
    auto yolo_canvas = [&]() -> const yolo::Canvas* {
        if (!canvas) canvas = yolo::letterbox(scaled, yolo_size);
        return &*canvas;
    };
    sam::Result all;
    sam::Result neg;
    sam::Result feat_found;
    s.error.clear();

    if (s.subject_mode) {
        // BiRefNet: the whole mask is one detection, so the margin and the
        // polarity below treat it exactly as they treat a prompted object.
        try {
            sam::Detection d;
            d.mask.width = scaled.width;
            d.mask.height = scaled.height;
            d.mask.data = s.subject.segment(scaled);
            d.box = Impl::bounding_box(d.mask);
            d.score = d.mask.iou_score = 1.0f;
            const bool any = std::any_of(d.mask.data.begin(), d.mask.data.end(),
                                         [](uint8_t v) { return v > 127; });
            if (any) all.detections.push_back(std::move(d));
        } catch (const std::exception& e) {
            s.error = e.what();
            return false;
        }
    } else if (s.class_mode) {
        // YOLO: every instance of a named class is one detection, positive or
        // negative by its class, at the scaled image's own size. Nothing named
        // means the sky model alone, and no forward here.
        try {
            yolo::DetectOptions yo;
            yo.conf = s.opts.threshold;
            yo.img_size = yolo_size;
            yo.classes = s.pos_ids;
            yo.refine = s.opts.refine_sky;
            yo.classes.insert(yo.classes.end(), s.neg_ids.begin(), s.neg_ids.end());
            if (s.opts.class_memory > 0) {
                const int64_t keep = s.opts.class_memory;
                s.seen.erase(std::remove_if(s.seen.begin(), s.seen.end(),
                                            [&](const auto& m) { return s.step - m.first > keep; }),
                             s.seen.end());
                for (const auto& m : s.seen) yo.seen.push_back(m.second);
                yo.seen_conf = kWeakFloor;
            }
            std::vector<yolo::Detection> found =
                s.pos_ids.empty() ? std::vector<yolo::Detection>{}
                                  : s.classes.detect(scaled, yo, yolo_canvas());
            for (yolo::Detection& f : found) {
                sam::Detection d;
                // A semantic class comes with an empty box, so the margin
                // measured from it stays at its floor rather than growing a
                // sky by a share of the frame.
                d.box = {f.box.x0, f.box.y0, f.box.x1, f.box.y1};
                d.score = d.mask.iou_score = f.score;
                d.mask.width = scaled.width;
                d.mask.height = scaled.height;
                d.mask.data = std::move(f.mask);
                const bool positive =
                    std::find(s.pos_ids.begin(), s.pos_ids.end(), f.cls) != s.pos_ids.end();
                // Only a confident find is remembered, so a weak one never
                // stretches the memory by itself.
                if (positive && s.opts.class_memory > 0 && f.score >= yo.conf)
                    s.seen.push_back({s.step, {f.box, f.cls}});
                (positive ? all : neg).detections.push_back(std::move(d));
            }
        } catch (const std::exception& e) {
            s.error = e.what();
            return false;
        }
    } else if (!s.session.encodeImage(scaled)) {
        return false;
    }

    if (s.subject_mode || s.class_mode) {
        // Neither needs a prompt pass, a tracker or a second decode.
    } else if (s.opts.video) {
        for (auto& t : s.trackers) {
            sam::Result r = t->trackEncoded();
            Impl::append(all, r);
        }
        if (s.visual) {
            // Propagate first: addInstance below attributes the instance to the
            // frame the tracker has just finished, and on an empty tracker this
            // is a no-op anyway.
            sam::Result r = s.visual->trackEncoded();
            Impl::append(all, r);

            // Everything drawn at or before this frame that has not been used
            // yet. "At or before" and not "on", because the frame a click was
            // drawn on may be one this run never sees -- the extractor keeps
            // the sharpest frame of each window and drops the rest.
            while (!s.pending.empty() && s.pending.front().frame <= frame_id) {
                const SeedPrompt seed = s.pending.front();
                s.pending.erase(s.pending.begin());
                const sam::VisualPrompt vp =
                    Impl::scaled_prompt(seed.prompt, fx, fy);
                // The propagation above ran before this instance existed, so
                // its mask for THIS frame comes back from the seeding call
                // itself rather than from that Result.
                sam::Result seeded;
                seeded.detections.emplace_back();
                sam::Mask& m = seeded.detections.back().mask;
                auto it = s.instance_of.find(seed.object);
                if (it == s.instance_of.end()) {
                    const int id = s.visual->addInstance(vp, &m);
                    if (id < 0) return false;
                    s.instance_of[seed.object] = id;
                } else if (!s.visual->refineInstance(it->second, vp.pos_points,
                                                     vp.neg_points, &m)) {
                    return false;
                }
                seeded.detections.back().instance_id = m.instance_id;
                seeded.detections.back().score = m.iou_score;
                seeded.detections.back().box = Impl::bounding_box(m);
                Impl::append(all, seeded);
            }
        }
    } else {
        for (const std::string& phrase : s.opts.detector.empty() ? s.pos
                                                                 : std::vector<std::string>{}) {
            sam::ConceptPrompt cp;
            cp.text = phrase;
            cp.score_threshold = s.opts.threshold;
            cp.nms_threshold = s.opts.nms;
            sam::Result r = s.session.segmentConcept(cp);
            Impl::append(all, r);
        }
        // Without a memory bank a click means nothing on any frame but its own,
        // so only the seeds drawn on this one are used -- one segmentation per
        // object, unioned, never one prompt holding everybody's clicks.
        std::map<int, sam::VisualPrompt> per_object;
        for (const SeedPrompt& seed : s.opts.seeds) {
            if (seed.frame != frame_id) continue;
            sam::VisualPrompt& vp = per_object[seed.object];
            const sam::VisualPrompt sc = Impl::scaled_prompt(seed.prompt, fx, fy);
            vp.pos_points.insert(vp.pos_points.end(), sc.pos_points.begin(),
                                 sc.pos_points.end());
            vp.neg_points.insert(vp.neg_points.end(), sc.neg_points.begin(),
                                 sc.neg_points.end());
            if (sc.use_box) { vp.box = sc.box; vp.use_box = true; }
        }
        for (const auto& kv : per_object) {
            sam::Result r = s.session.segmentVisual(kv.second);
            Impl::append(all, r);
        }
    }

    // Grounding DINO: one detection pass for every phrase, positive, negative
    // and feature-only alike, then one box-prompted SAM decode per box -- the
    // features are already on the device.
    if (!s.subject_mode && !s.opts.detector.empty() &&
        (!s.pos.empty() || !s.neg.empty() || !feat_sam.empty())) {
        std::vector<std::string> phrases = s.pos;
        phrases.insert(phrases.end(), s.neg.begin(), s.neg.end());
        phrases.insert(phrases.end(), feat_sam.begin(), feat_sam.end());
        std::vector<gdino::Detection> boxes;
        try {
            gdino::DetectOptions go;
            go.box_threshold = s.opts.detector_threshold;
            boxes = s.detector.detect(scaled, phrases, go);
        } catch (const std::exception& e) {
            s.error = e.what();
            return false;
        }
        for (const gdino::Detection& b : boxes) {
            sam::VisualPrompt vp;
            vp.box = {b.x0, b.y0, b.x1, b.y1};
            vp.use_box = true;
            sam::Result r = s.session.segmentVisual(vp);
            if (r.detections.empty()) {
                if (!s.session.lastError().empty()) return false;
                continue;
            }
            r.detections.resize(1);
            r.detections[0].box = vp.box;
            r.detections[0].score = b.score;
            const size_t k = (size_t)b.phrase;
            Impl::append(k < s.pos.size()                ? all
                         : k < s.pos.size() + s.neg.size() ? neg
                                                           : feat_found,
                         r);
        }
    }

    // Negative phrases carve back out of what the positives found. The features
    // are already on the device, so this is a decoder pass only.
    for (const std::string& phrase : s.subject_mode || s.class_mode || !s.opts.detector.empty()
                                         ? std::vector<std::string>{}
                                         : s.neg) {
        sam::ConceptPrompt cp;
        cp.text = phrase;
        cp.score_threshold = s.opts.threshold;
        cp.nms_threshold = s.opts.nms;
        Impl::append(neg, s.session.segmentConcept(cp));
    }
    for (const std::string& phrase : s.opts.detector.empty() ? feat_sam : no_phrases) {
        sam::ConceptPrompt cp;
        cp.text = phrase;
        cp.score_threshold = s.opts.threshold;
        cp.nms_threshold = s.opts.nms;
        Impl::append(feat_found, s.session.segmentConcept(cp));
    }
    // Covered (a byte over `above`) -> 0, 255 under `keep`, at the caller's
    // resolution.
    auto emit = [&](const std::vector<uint8_t>& covered, uint8_t above, bool keep,
                    sam::Mask& m) {
        const uint8_t on = keep ? 255 : 0, off = keep ? 0 : 255;
        m.width = image.width;
        m.height = image.height;
        upscale_nearest(covered, scaled.width, scaled.height, m.data, image.width, image.height,
                        [on, off, above](uint8_t c) { return c > above ? on : off; });
    };
    // Every positive detection reached `all` as it was found, so the union and
    // the margin happen once here. The boxes it measures the margin from are
    // still in `scaled` pixels; the overlay below is what converts them.
    auto compose_out = [&] {
        compose_hit(all, neg, s.opts.dilate_ratio, hit);
        // With nothing to keep by name, "keep the named" would keep nothing.
        emit(hit, 0, s.opts.keep_prompted && hasTarget(), out);
    };
    // The feature model: one mask per named class, boxes left empty so the
    // margin has nothing to measure. `out` needs nothing from it, so it is
    // composed on another thread while this pass waits on the GPU.
    if (features_out && feat_own && !feat.empty()) {
        std::future<void> composed = std::async(std::launch::async, compose_out);
        try {
            yolo::DetectOptions yo;
            yo.conf = s.opts.threshold;
            yo.img_size = yolo_size;
            yo.classes = s.feat_ids;
            yo.refine = s.opts.refine_sky;
            for (yolo::Detection& f : s.features.detect(scaled, yo, yolo_canvas())) {
                sam::Detection d;
                d.score = d.mask.iou_score = f.score;
                d.mask.width = scaled.width;
                d.mask.height = scaled.height;
                d.mask.data = std::move(f.mask);
                feat_found.detections.push_back(std::move(d));
            }
        } catch (const std::exception& e) {
            s.error = e.what();
            return false;
        }
        composed.get();
    } else {
        compose_out();
    }
    if (features_out && !feat.empty()) {
        // Grounding DINO answers a phrase it cannot place with a box round the
        // whole frame (0.32 for "sky" indoors, 0.59 on real sky), which SAM
        // fills with everything: as a feature mask that hides the frame.
        const float fw = 0.95f * scaled.width, fh = 0.95f * scaled.height;
        auto& fd = feat_found.detections;
        fd.erase(std::remove_if(fd.begin(), fd.end(),
                                [&](const sam::Detection& d) {
                                    return d.box.x1 - d.box.x0 >= fw &&
                                           d.box.y1 - d.box.y0 >= fh;
                                }),
                 fd.end());
        // No margin: it covers the halo round a moving object, and grown into
        // the skyline it would take the rooftops a distant scene registers by.
        // So one mask, the sky alone, is its own union.
        if (fd.size() == 1 && fd[0].mask.data.size() == n) {
            emit(fd[0].mask.data, 127, false, *features_out);
        } else {
            std::vector<uint8_t> covered(n, 0);
            compose_hit(feat_found, sam::Result{}, 0.0f, covered);
            emit(covered, 0, false, *features_out);
        }
    }

    if (overlay_out) {
        // The overlay is drawn over the caller's image, so per-instance masks
        // have to come back to its resolution too.
        if (scaled.width != image.width || scaled.height != image.height) {
            for (auto& d : all.detections) {
                if (d.mask.data.size() != n) continue;
                std::vector<uint8_t> up;
                upscale_nearest(d.mask.data, scaled.width, scaled.height, up, image.width,
                                image.height, [](uint8_t v) { return v; });
                d.mask.data = std::move(up);
                d.mask.width = image.width;
                d.mask.height = image.height;
                const double fx = (double)image.width / scaled.width;
                const double fy = (double)image.height / scaled.height;
                d.box.x0 = (float)(d.box.x0 * fx);
                d.box.x1 = (float)(d.box.x1 * fx);
                d.box.y0 = (float)(d.box.y0 * fy);
                d.box.y1 = (float)(d.box.y1 * fy);
            }
        }
        *overlay_out = std::move(all);
    }
    s.frame = frame_id + 1;
    ++s.step;
    return true;
}

}  // namespace sam
