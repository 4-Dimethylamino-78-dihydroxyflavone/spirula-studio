#pragma once
// The class tables the YOLO26 heads emit, in head order, and the one rule a
// name is read against them by. Header-only, so the GUI checks a prompt the
// way the masker will read it, in a build without the inference layer too.

#include <cctype>
#include <cstdlib>
#include <string>

namespace yolo {

// COCO, in the order every Ultralytics detection head emits them.
inline constexpr const char* kCocoClasses[] = {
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
inline constexpr int kCocoCount = (int)(sizeof(kCocoClasses) / sizeof(kCocoClasses[0]));

// Cityscapes' train ids, the order the semantic export's metadata lists.
inline constexpr const char* kCityscapesClasses[] = {
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
    "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
    "motorcycle", "bicycle"};
inline constexpr int kCityscapesCount =
    (int)(sizeof(kCityscapesClasses) / sizeof(kCityscapesClasses[0]));

// Case-insensitive with outer blanks ignored, or the id spelled as a number;
// -1 when `names` holds no such class.
inline int find_class(const char* const* names, int count, const std::string& name) {
    const size_t b = name.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return -1;
    const size_t e = name.find_last_not_of(" \t\r\n");
    std::string key = name.substr(b, e - b + 1);
    for (char& ch : key) ch = (char)std::tolower((unsigned char)ch);
    for (int i = 0; i < count; ++i)
        if (key == names[i]) return i;
    char* end = nullptr;
    const long n = std::strtol(key.c_str(), &end, 10);
    if (end != key.c_str() && *end == '\0' && n >= 0 && n < count) return (int)n;
    return -1;
}

}  // namespace yolo
