// bcd_infer: building change detection with an exported ONNX model (ONNX Runtime C++ API, CPU).
//
//   bcd_infer --model M.onnx --before A.png --after B.png --out mask.png
//             [--threshold-json T.json] [--threads N] [--bench RUNS --warmup W]
//
// Same pipeline as the Python evaluation (src/bcd/data.py, src/bcd/engine.py):
//   * RGB 8-bit images, height and width multiples of 256, cut into non-overlapping 256x256 tiles in
//     row-major order; all tiles of a pair go through the model as one batch.
//   * x = (pixel / 255 - mean) / std per channel, ImageNet mean/std, CHW float32.
//   * p = sigmoid(logit); bin = clamp(floor(p * 1000), 0, 999); change iff bin >= round(threshold * 1000).
//   * The threshold is the top-level "threshold" of threshold.json (default: next to the model).
// Output: a single-channel PNG, 255 = change, 0 = no change.
//
// With --bench, the program also times the forward pass on one tile and on one full pair, and the whole
// pipeline (decode, preprocess, forward, threshold, encode), and prints the raw timings as JSON.

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <onnxruntime_cxx_api.h>

#include <sys/resource.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int TILE = 256;
constexpr int BINS = 1000;
constexpr std::array<float, 3> MEAN = {0.485f, 0.456f, 0.406f};
constexpr std::array<float, 3> STD = {0.229f, 0.224f, 0.225f};

struct Args {
  std::string model, before, after, out, threshold_json;
  int threads = 0;  // 0 = ONNX Runtime default
  int bench = 0, warmup = 5;
};

[[noreturn]] void usage(const char* msg) {
  std::cerr << "error: " << msg << "\n"
            << "usage: bcd_infer --model M.onnx --before A.png --after B.png --out mask.png\n"
               "                 [--threshold-json T.json] [--threads N] [--bench RUNS --warmup W]\n";
  std::exit(2);
}

Args parse_args(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (i + 1 >= argc) usage(("missing value for " + k).c_str());
    std::string v = argv[++i];
    if (k == "--model") a.model = v;
    else if (k == "--before") a.before = v;
    else if (k == "--after") a.after = v;
    else if (k == "--out") a.out = v;
    else if (k == "--threshold-json") a.threshold_json = v;
    else if (k == "--threads") a.threads = std::stoi(v);
    else if (k == "--bench") a.bench = std::stoi(v);
    else if (k == "--warmup") a.warmup = std::stoi(v);
    else usage(("unknown option " + k).c_str());
  }
  if (a.model.empty() || a.before.empty() || a.after.empty() || a.out.empty())
    usage("--model, --before, --after and --out are required");
  if (a.threshold_json.empty()) {
    auto slash = a.model.find_last_of('/');
    a.threshold_json = (slash == std::string::npos ? std::string(".") : a.model.substr(0, slash)) + "/threshold.json";
  }
  return a;
}

// The value of the top-level key "threshold" in a JSON object. Nested objects/arrays (e.g. the
// threshold curve, whose entries also have a "threshold") are skipped by tracking depth.
double read_threshold(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  const std::string s = ss.str();
  int depth = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    char c = s[i];
    if (c == '{' || c == '[') ++depth;
    else if (c == '}' || c == ']') --depth;
    else if (c == '"') {
      size_t j = i + 1;
      std::string key;
      while (j < s.size() && s[j] != '"') {
        if (s[j] == '\\') ++j;
        if (j < s.size()) key += s[j];
        ++j;
      }
      size_t k = j + 1;
      while (k < s.size() && std::isspace(static_cast<unsigned char>(s[k]))) ++k;
      if (depth == 1 && key == "threshold" && k < s.size() && s[k] == ':') {
        const char* start = s.c_str() + k + 1;
        char* end = nullptr;
        double t = std::strtod(start, &end);
        if (end == start || !(t > 0.0 && t < 1.0)) throw std::runtime_error("bad threshold in " + path);
        return t;
      }
      i = j;
    }
  }
  throw std::runtime_error("no top-level \"threshold\" in " + path);
}

struct Image {
  int w = 0, h = 0;
  std::vector<unsigned char> rgb;  // HWC
};

Image load_rgb(const std::string& path) {
  Image im;
  int ch = 0;
  unsigned char* p = stbi_load(path.c_str(), &im.w, &im.h, &ch, 3);
  if (!p) throw std::runtime_error("cannot read " + path + ": " + stbi_failure_reason());
  im.rgb.assign(p, p + static_cast<size_t>(im.w) * im.h * 3);
  stbi_image_free(p);
  return im;
}

// HWC uint8 image -> [n_tiles, 3, TILE, TILE] float32, tiles in row-major order.
void to_tiles(const Image& im, std::vector<float>& out) {
  const int cols = im.w / TILE, rows = im.h / TILE;
  out.resize(static_cast<size_t>(rows) * cols * 3 * TILE * TILE);
  float* dst = out.data();
  for (int t = 0; t < rows * cols; ++t) {
    const int y0 = (t / cols) * TILE, x0 = (t % cols) * TILE;
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < TILE; ++y) {
        const unsigned char* row = im.rgb.data() + (static_cast<size_t>(y0 + y) * im.w + x0) * 3 + c;
        for (int x = 0; x < TILE; ++x) *dst++ = (static_cast<float>(row[3 * x]) / 255.0f - MEAN[c]) / STD[c];
      }
  }
}

class Model {
 public:
  Model(const std::string& path, int threads)
      : env_(ORT_LOGGING_LEVEL_WARNING, "bcd_infer"), mem_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    session_ = Ort::Session(env_, path.c_str(), opts);
  }

  // a, b: [n, 3, TILE, TILE]; returns logits [n, TILE, TILE].
  std::vector<float> run(std::vector<float>& a, std::vector<float>& b, int n) {
    const std::array<int64_t, 4> shape = {n, 3, TILE, TILE};
    const size_t count = static_cast<size_t>(n) * 3 * TILE * TILE;
    std::array<Ort::Value, 2> inputs = {
        Ort::Value::CreateTensor<float>(mem_, a.data(), count, shape.data(), shape.size()),
        Ort::Value::CreateTensor<float>(mem_, b.data(), count, shape.data(), shape.size())};
    const char* in_names[] = {"before", "after"};
    const char* out_names[] = {"logits"};
    auto out = session_.Run(Ort::RunOptions{nullptr}, in_names, inputs.data(), 2, out_names, 1);
    auto info = out[0].GetTensorTypeAndShapeInfo();
    const float* p = out[0].GetTensorData<float>();
    return std::vector<float>(p, p + info.GetElementCount());
  }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_;
  Ort::Session session_{nullptr};
};

// Logits of all tiles -> full-size mask (0/255), same decision rule as bcd.engine.binarize.
std::vector<unsigned char> to_mask(const std::vector<float>& logits, int w, int h, double threshold) {
  const int k = static_cast<int>(std::nearbyint(threshold * BINS));  // Python round(): half to even
  const int cols = w / TILE;
  std::vector<unsigned char> mask(static_cast<size_t>(w) * h);
  for (int t = 0; t < (h / TILE) * cols; ++t) {
    const int y0 = (t / cols) * TILE, x0 = (t % cols) * TILE;
    const float* l = logits.data() + static_cast<size_t>(t) * TILE * TILE;
    for (int y = 0; y < TILE; ++y)
      for (int x = 0; x < TILE; ++x) {
        const float p = 1.0f / (1.0f + std::exp(-l[y * TILE + x]));
        const int bin = std::clamp(static_cast<int>(std::floor(p * static_cast<float>(BINS))), 0, BINS - 1);
        mask[static_cast<size_t>(y0 + y) * w + x0 + x] = bin >= k ? 255 : 0;
      }
  }
  return mask;
}

struct Pipeline {
  Model& model;
  double threshold;
  std::vector<float> a, b;
  int w = 0, h = 0, n = 0;

  void load(const std::string& before, const std::string& after) {
    Image ia = load_rgb(before), ib = load_rgb(after);
    if (ia.w != ib.w || ia.h != ib.h) throw std::runtime_error("before and after differ in size");
    if (ia.w % TILE || ia.h % TILE)
      throw std::runtime_error("image size must be a multiple of " + std::to_string(TILE));
    w = ia.w, h = ia.h, n = (w / TILE) * (h / TILE);
    to_tiles(ia, a);
    to_tiles(ib, b);
  }

  void run(const std::string& before, const std::string& after, const std::string& out) {
    load(before, after);
    auto mask = to_mask(model.run(a, b, n), w, h, threshold);
    if (!stbi_write_png(out.c_str(), w, h, 1, mask.data(), w)) throw std::runtime_error("cannot write " + out);
  }
};

std::vector<double> time_ms(int warmup, int runs, const std::function<void()>& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  std::vector<double> ms;
  for (int i = 0; i < runs; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    fn();
    ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  return ms;
}

std::string json_list(const std::vector<double>& v) {
  std::ostringstream o;
  o.precision(6);
  o << '[';
  for (size_t i = 0; i < v.size(); ++i) o << (i ? "," : "") << v[i];
  return o.str() + ']';
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Args args = parse_args(argc, argv);
    const double threshold = read_threshold(args.threshold_json);
    Model model(args.model, args.threads);
    Pipeline pipe{model, threshold, {}, {}};
    pipe.run(args.before, args.after, args.out);
    std::cerr << "bcd_infer: " << pipe.w << "x" << pipe.h << ", " << pipe.n << " tiles, threshold " << threshold
              << " -> " << args.out << "\n";

    if (args.bench > 0) {
      // Forward pass only, inputs already preprocessed (comparable with the Python benchmark).
      std::vector<float> ta(pipe.a.begin(), pipe.a.begin() + 3 * TILE * TILE);
      std::vector<float> tb(pipe.b.begin(), pipe.b.begin() + 3 * TILE * TILE);
      auto tile = time_ms(args.warmup, args.bench, [&] { model.run(ta, tb, 1); });
      auto pair = time_ms(args.warmup, args.bench, [&] { model.run(pipe.a, pipe.b, pipe.n); });
      // Whole program path: PNG decode, preprocess, forward, threshold, PNG encode.
      auto e2e = time_ms(args.warmup, args.bench, [&] { pipe.run(args.before, args.after, args.out); });
      struct rusage ru {};
      getrusage(RUSAGE_SELF, &ru);
#ifdef __APPLE__
      const long long peak = ru.ru_maxrss;  // bytes
#else
      const long long peak = static_cast<long long>(ru.ru_maxrss) * 1024;  // kilobytes
#endif
      std::cout << "{\"threads\":" << args.threads << ",\"warmup\":" << args.warmup << ",\"runs\":" << args.bench
                << ",\"tiles_per_pair\":" << pipe.n << ",\"tile_ms\":" << json_list(tile)
                << ",\"pair_ms\":" << json_list(pair) << ",\"e2e_ms\":" << json_list(e2e)
                << ",\"peak_rss_bytes\":" << peak << "}\n";
    }
    return 0;
  } catch (const Ort::Exception& e) {
    std::cerr << "onnxruntime error: " << e.what() << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
  }
  return 1;
}
