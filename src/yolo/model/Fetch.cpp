#include "yolo/model/Fetch.h"

#include "nn/core/Error.h"

#include <filesystem>

namespace fs = std::filesystem;

namespace yolo {
namespace {

// Release v8.4.0 of github.com/ultralytics/assets, exported by ultralytics
// 8.4.38 with end2end=True: no NMS and no DFL in the graph.
const ModelSource kSources[] = {
    {"yolo26n-seg",
     {"yolo26n-seg.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.onnx",
      "711e0ef837c677ae4006f65fe503a62a6b0529979f4828ed50b674a7482b7d2e", 11218582ull,
      nullptr, kLicenseFamily}},
    {"yolo26s-seg",
     {"yolo26s-seg.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-seg.onnx",
      "d205b2c489e7cf0cdb183bb23e56dc8a32a79602e8c5b1f5ecb01af0dc6822c3", 41912273ull,
      nullptr, kLicenseFamily}},
    {"yolo26m-seg",
     {"yolo26m-seg.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m-seg.onnx",
      "38a6e1140fba87287d5943170975e111872a4a1c489d6209646455ac01081dac", 94615730ull,
      nullptr, kLicenseFamily}},
    {"yolo26l-seg",
     {"yolo26l-seg.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l-seg.onnx",
      "9b539ad883aba3274e3160e3a079f1bc5b8fbd2c0aec57aa9118528d270c36ba", 112265910ull,
      nullptr, kLicenseFamily}},
    {"yolo26x-seg",
     {"yolo26x-seg.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x-seg.onnx",
      "f2cb1de3ae835cea37f24fcefdab652ef19ca11df908c00b1635c12897c03d27", 251680732ull,
      nullptr, kLicenseFamily}},
    // Semantic (a class per pixel), trained on Cityscapes: sky, vegetation,
    // building, road and 15 more. Exported by 8.4.80.
    {"yolo26n-sem",
     {"yolo26n-sem.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-sem.onnx",
      "7b3881f57103a42a14c40737885346f3349fa0387c9a4ecaa3cc348b3c0c4e9d", 6284598ull,
      nullptr, kLicenseFamily}},
    {"yolo26s-sem",
     {"yolo26s-sem.onnx",
      "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26s-sem.onnx",
      "5a72a19216765e301828b5704103644b0cf51a91fb8b943434f3051abc84bb47", 24855580ull,
      nullptr, kLicenseFamily}},
};

}  // namespace

const ModelSource* find_model_source(const std::string& id) {
    for (const ModelSource& s : kSources)
        if (id == s.id) return &s;
    return nullptr;
}

std::string model_id_list() {
    std::string s;
    for (const ModelSource& m : kSources) s += (s.empty() ? "" : ", ") + std::string(m.id);
    return s;
}

std::string resolve_model(const std::string& id_or_path) {
    if (const ModelSource* src = find_model_source(id_or_path))
        return nn::ensure_file(src->onnx, "yolo");
    std::error_code ec;
    NN_CHECK(fs::exists(id_or_path, ec),
             "'%s' is neither a known YOLO id (%s) nor a file that exists", id_or_path.c_str(),
             model_id_list().c_str());
    return id_or_path;
}

}  // namespace yolo
