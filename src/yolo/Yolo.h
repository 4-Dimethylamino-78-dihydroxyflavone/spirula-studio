#pragma once
// Ultralytics YOLO26 segmentation on the inference layer: an instance model
// gives one box, score, class and mask per object; a semantic model gives a
// mask per named class. Read against ultralytics 8.4's block.py / head.py;
// src/yolo/README.md.

#include "nn/io/Image.h"
#include "yolo/model/Fetch.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yolo {

// Which head a checkpoint carries: Segment26 over the 80 COCO classes, or
// SemanticSegment over Cityscapes' 19.
enum class Task { Instance, Semantic };

// Whether `path` is a YOLO26 segmentation export of either kind. Reads the
// structure only.
bool is_checkpoint(const std::string& path);

int         class_count(Task task);
const char* class_name(Task task, int id);
// Case-insensitive with outer blanks ignored, or the id spelled as a number;
// -1 when the model knows no such class.
int class_id(Task task, const std::string& name);

struct Box {
    float x0 = 0, y0 = 0, x1 = 0, y1 = 0;   // image pixels, top-left / bottom-right
};

struct Detection {
    // Empty for a semantic class, so a margin measured from it stays at its floor.
    Box   box;
    float score = 0.0f;
    int   cls = -1;
    // The instance (or the class) at the image's own size, 0 or 255; empty
    // unless asked for.
    std::vector<uint8_t> mask;
};

// The image resized and padded the way the network reads it. Making one is
// most of detect()'s host time on a large frame, and one serves every model.
struct Canvas {
    int   H = 0, W = 0;          // padded to multiples of 32
    int   h_fit = 0, w_fit = 0;  // the image inside it, top-left
    float r = 1.0f;              // image pixels -> canvas pixels
    int   img_size = 0, src_w = 0, src_h = 0;   // what it was made from
    std::vector<float> hwc;      // [H, W, 3] in 0..1, grey 114 past the image
};

// Ultralytics' LetterBox with the padding on the right and bottom only, and
// no upscaling: the network is fully convolutional, so the canvas only has to
// be a multiple of 32, not square.
Canvas letterbox(const nn::Image& image, int img_size);

struct DetectOptions {
    // Instance: the class probability a detection must reach. Semantic: the
    // probability a pixel must give the class, after the softmax.
    float conf = 0.25f;
    int   img_size = 640;    // longest side the network sees; never upscaled
    int   max_det = 300;     // most instances kept, best scores first
    // Class ids to look for; empty means every class.
    std::vector<int> classes;
    bool  masks = true;
    // Semantic: the sky's mask decided per pixel from its probability and the
    // image's colour, sharp round thin branches (src/yolo/README.md, "The sky
    // pass"). A few ms a frame; every other class is thresholded as it was.
    bool  refine = false;
    // A class model's memory (sam::MaskOptions::class_memory): a candidate under
    // `conf` but at least `seen_conf` is kept when its box meets a `seen` box of
    // its own class, grown by half that box's size on each side.
    struct Seen {
        Box box;
        int cls = -1;
    };
    std::vector<Seen> seen;
    float seen_conf = 1.0f;
};

// The head's output for one canvas, for a parity check: per anchor the box
// distances, class logits and mask coefficients plus the [hp, wp, nm]
// prototypes, or a semantic head's [sem_h, sem_w, nc] class probabilities.
struct RawOutputs {
    Task task = Task::Instance;
    int anchors = 0, hp = 0, wp = 0;
    std::vector<float> boxes, scores, coeff, protos;
    int sem_h = 0, sem_w = 0;
    std::vector<float> sem;
};

class Predictor {
public:
    Predictor();
    ~Predictor();
    Predictor(const Predictor&) = delete;
    Predictor& operator=(const Predictor&) = delete;

    // An id from model_id_list() or a path. Throws nn::Error.
    void load(const std::string& id_or_path);
    bool loaded() const;
    // Returns the weights and the workspace to the device.
    void unload();
    uint64_t deviceBytes() const;

    Task task() const;
    int  classId(const std::string& name) const { return class_id(task(), name); }
    const char* className(int id) const { return class_name(task(), id); }

    // `canvas`, when given, is letterbox(image, opts.img_size), made once for
    // several models.
    std::vector<Detection> detect(const nn::Image& image, const DetectOptions& opts,
                                  const Canvas* canvas = nullptr);

    // The network on a prepared canvas: `chw` is [3, H, W] f32 in 0..1 with
    // both sides multiples of 32. Nothing is resized or decoded.
    RawOutputs forwardRaw(const std::vector<float>& chw, int H, int W);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace yolo
