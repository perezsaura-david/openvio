// SPDX-License-Identifier: MIT
/**
 * @file      odometry_pipeline.cc
 * @brief     Implements the odometry pipeline.
 * @author    Seungwon Choi
 * @email     csw3575@snu.ac.kr
 * @date      2026-10-05
 * @copyright Copyright (c) 2026 Seungwon Choi. All rights reserved.
 *
 * @par License
 * This project is released under the MIT License.
 */

#include "vio/pipeline/odometry_pipeline.h"

#include "vio/geometry/lie_group.h"
#include "vio/util/logging.h"

#include <Eigen/Geometry>
#include <opencv2/imgproc.hpp>
#include <png.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <csetjmp>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <sstream>

#include <opencv2/imgcodecs.hpp>

namespace vio {
namespace {

namespace fs = std::filesystem;

/**
 * 8-bit grayscale image of a PNG file, decoded with libpng the way cv::imread(path, cv::IMREAD_GRAYSCALE) does it:
 * 16-bit samples keep their high byte, alpha is dropped, a palette is expanded, and color becomes gray with
 * png_set_rgb_to_gray(0.299, 0.587). Reading with libpng directly keeps OpenCV's image-codec module, and the many
 * libraries it loads (GDAL, GDCM, ...), out of the process. Empty when the file cannot be decoded.
 */
cv::Mat ReadGrayPng(const std::string& path) {
  cv::Mat image;
  std::vector<png_bytep> rows;
  FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    return image;
  }
  png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = (png != nullptr) ? png_create_info_struct(png) : nullptr;
  png_infop end_info = (png != nullptr) ? png_create_info_struct(png) : nullptr;
  if (info == nullptr || end_info == nullptr || setjmp(png_jmpbuf(png)) != 0) {
    // libpng reported an error (or could not start): no image
    image.release();
  } else {
    png_init_io(png, file);
    png_read_info(png, info);
    png_uint_32 width = 0;
    png_uint_32 height = 0;
    int bit_depth = 0;
    int color_type = 0;
    png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
    if (bit_depth == 16) {
      png_set_strip_16(png);
    }
    png_set_strip_alpha(png);
    if (color_type == PNG_COLOR_TYPE_PALETTE) {
      png_set_palette_to_rgb(png);
    }
    if ((color_type & PNG_COLOR_MASK_COLOR) == 0 && bit_depth < 8) {
      png_set_expand_gray_1_2_4_to_8(png);
    }
    png_set_rgb_to_gray(png, 1, 0.299, 0.587);
    png_set_interlace_handling(png);
    png_read_update_info(png, info);
    image.create(static_cast<int>(height), static_cast<int>(width), CV_8UC1);
    rows.resize(height);
    for (png_uint_32 y = 0; y < height; ++y) {
      rows[y] = image.ptr<uchar>(static_cast<int>(y));
    }
    png_read_image(png, rows.data());
    png_read_end(png, end_info);
  }
  png_destroy_read_struct(&png, &info, &end_info);
  std::fclose(file);
  return image;
}

// Grayscale image of a PNG (libpng) or JPEG (OpenCV, e.g. the original bytes of a compressed ROS image topic) file
cv::Mat ReadImage(const fs::path& path) {
  return path.extension() == ".png" ? ReadGrayPng(path.string()) : cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
}

std::future<cv::Mat> ReadImageAsync(const fs::path& path) {
  return std::async(std::launch::async, [path]() { return ReadImage(path); });
}

struct Dataset {
  std::vector<fs::path> images;
  std::vector<fs::path> images1;  // Stereo: camera-1 image of every camera-0 image (empty path: none)
  std::vector<double> image_times;
  std::vector<ImuSample> imu;
};

// PNG (or JPEG) files of a directory, sorted by name
std::vector<fs::path> ListImages(const fs::path& directory) {
  std::vector<fs::path> images;
  std::error_code error;
  for (const auto& entry : fs::directory_iterator(directory, error)) {
    const std::string ext = entry.path().extension().string();
    if (entry.is_regular_file() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg")) {
      images.push_back(entry.path());
    }
  }
  std::sort(images.begin(), images.end());
  return images;
}

bool ReadDataset(const fs::path& root, bool stereo, Dataset* dataset) {
  // Prepared datasets link the images as images/ (and the camera-1 images as images1/); raw sequences keep them in
  // panocam/
  dataset->images = ListImages(fs::exists(root / "images") ? root / "images" : root / "panocam");
  if (stereo) {
    // A camera-1 image pairs with the camera-0 image of the same name (time stamp); without one, the image is
    // processed monocular
    size_t pairs = 0;
    for (const fs::path& image : dataset->images) {
      const fs::path image1 = root / "images1" / image.filename();
      const bool exists = fs::exists(image1);
      dataset->images1.push_back(exists ? image1 : fs::path());
      pairs += exists ? 1 : 0;
    }
    if (pairs == 0) {
      LOG_ERROR("Dataset {}: no camera-1 image in images1/ (stereo config)", root.string());
      return false;
    }
    LOG_INFO("Stereo: {} of {} images have a camera-1 image", pairs, dataset->images.size());
  }

  std::ifstream times(root / "cam_timestamps.txt");
  double t;
  while (times >> t) {
    dataset->image_times.push_back(t);
  }

  // The IMU is read in single precision, as in the reference runs (D9 quirk)
  std::ifstream imu(root / "imu_data.csv");
  std::string line;
  std::getline(imu, line);
  while (std::getline(imu, line)) {
    std::replace(line.begin(), line.end(), ',', ' ');
    std::istringstream row(line);
    double timestamp;
    float ax, ay, az, gx, gy, gz;
    if (row >> timestamp >> ax >> ay >> az >> gx >> gy >> gz) {
      dataset->imu.push_back({timestamp, Eigen::Vector3d(gx, gy, gz), Eigen::Vector3d(ax, ay, az)});
    }
  }
  if (dataset->images.empty() || dataset->images.size() != dataset->image_times.size() || dataset->imu.size() < 2) {
    LOG_ERROR("Dataset {}: {} images, {} image times, {} IMU samples", root.string(), dataset->images.size(),
              dataset->image_times.size(), dataset->imu.size());
    return false;
  }
  return true;
}

template <typename Derived>
std::string Format(const Eigen::MatrixBase<Derived>& v, int precision = 6) {
  std::ostringstream text;
  text << std::setprecision(precision);
  for (int i = 0; i < v.size(); ++i) {
    text << (i > 0 ? "," : "") << v(i);
  }
  return text.str();
}

// Sums of the per-image statistics over a run
struct RunTotals {
  EstimatorStatistics sum;
  int images = 0;
  double landmarks_in_state_sum = 0.0;

  void Add(const EstimatorStatistics& s) {
    sum.candidates += s.candidates;
    sum.too_few_measurements += s.too_few_measurements;
    sum.triangulation_failed += s.triangulation_failed;
    sum.triangulation_ill_conditioned += s.triangulation_ill_conditioned;
    sum.triangulation_linear_depth += s.triangulation_linear_depth;
    sum.triangulation_refined_depth += s.triangulation_refined_depth;
    sum.triangulation_baseline += s.triangulation_baseline;
    sum.triangulation_not_finite += s.triangulation_not_finite;
    sum.projection_failed += s.projection_failed;
    sum.gate_rejected += s.gate_rejected;
    sum.accepted += s.accepted;
    sum.gate_tested += s.gate_tested;
    sum.nis_sum += s.nis_sum;
    sum.nis_accepted_sum += s.nis_accepted_sum;
    sum.landmarks_updated += s.landmarks_updated;
    sum.landmarks_gate_rejected += s.landmarks_gate_rejected;
    sum.landmarks_lost += s.landmarks_lost;
    sum.landmarks_initialized += s.landmarks_initialized;
    sum.landmarks_relinearized += s.landmarks_relinearized;
    sum.landmarks_dormant += s.landmarks_dormant;
    sum.landmarks_found_again += s.landmarks_found_again;
    sum.landmarks_removed += s.landmarks_removed;
    sum.landmark_life_sum += s.landmark_life_sum;
    sum.landmark_updates_sum += s.landmark_updates_sum;
    for (int k = 0; k < 6; ++k) {
      sum.landmark_life_histogram[k] += s.landmark_life_histogram[k];
    }
    sum.landmarks_in_state = std::max(sum.landmarks_in_state, s.landmarks_in_state);
    landmarks_in_state_sum += s.landmarks_in_state;
    ++images;
  }
};

// Rig calibration relative to the configured values (it moves only when estimated online)
std::string CalibrationText(const VisualInertialOdometryOptions& options, const Estimator& estimator) {
  const Rig& rig = estimator.rig();
  const Eigen::Vector3d dphi = LogSO3(rig.R_ItoC * options.rig.R_ItoC.transpose()) * 180.0 / M_PI;
  const Eigen::Vector3d dp = 100.0 * (rig.p_IinC - options.rig.p_IinC);
  std::ostringstream text;
  text << "time_offset=" << rig.time_offset << " sensor_time_offset=" << rig.sensor_time_offset
       << " extrinsic_rotation_deg=" << Format(dphi) << " extrinsic_translation_cm=" << Format(dp)
       << " camera_params=" << Format(Eigen::Map<const Eigen::VectorXd>(estimator.camera().params.data(),
                                                                           estimator.camera().params.size()));
  return text.str();
}

}  // namespace

OdometryPipeline::OdometryPipeline(const VisualInertialOdometryOptions& options, const std::string& dataset_path,
                                   const std::string& output_path, const std::string& keyframe_path)
    : options_(options), dataset_path_(dataset_path), output_path_(output_path), keyframe_path_(keyframe_path) {}

void OdometryPipeline::AddCallback(CallbackType type, std::function<void()> callback) {
  callbacks_[type].push_back(std::move(callback));
}

void OdometryPipeline::Callback(CallbackType type) const {
  const auto it = callbacks_.find(type);
  if (it == callbacks_.end()) {
    return;
  }
  for (const auto& callback : it->second) {
    callback();
  }
}

bool OdometryPipeline::Run() {
  Dataset dataset;
  if (!ReadDataset(dataset_path_, options_.IsStereo(), &dataset)) {
    return false;
  }
  std::ofstream out;
  if (!output_path_.empty()) {
    out.open(output_path_);
    if (!out) {
      LOG_ERROR("Cannot open the trajectory output {}", output_path_);
      return false;
    }
    out << std::fixed << std::setprecision(9) << std::unitbuf;
  }
  // Keyframes: TUM file (same pose convention and clock as the trajectory) and a CSV with the details
  std::ofstream kf_out, kf_info;
  if (!keyframe_path_.empty()) {
    fs::path info_path = fs::path(keyframe_path_).replace_extension(".csv");
    if (info_path == fs::path(keyframe_path_)) {
      info_path += "_info.csv";
    }
    kf_out.open(keyframe_path_);
    kf_info.open(info_path);
    if (!kf_out || !kf_info) {
      LOG_ERROR("Cannot open the keyframe outputs {} / {}", keyframe_path_, info_path.string());
      return false;
    }
    kf_out << std::fixed << std::setprecision(9);
    kf_info << std::setprecision(9);
    // Pose: IMU in the world frame, Hamilton q_ItoG (as in the TUM files). Covariance: 6x6 row-major of the
    // estimator's error state [theta (JPL orientation error), p_IinG]
    kf_info << "image_index,image_file,image_timestamp,capture_time,p_x,p_y,p_z,q_x,q_y,q_z,q_w,num_observations";
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        kf_info << ",cov_" << r << c;
      }
    }
    kf_info << '\n';
  }
  size_t kf_image = 0;  // Image of the next keyframe (keyframes leave the window in image order)
  odometry_ =std::make_unique<VisualInertialOdometry>(options_);
  const Estimator& estimator = odometry_->estimator();

  RunTotals totals;
  int initialized_index = -1;
  size_t next_imu = 0;
  stop_ = false;
  const bool stereo = !dataset.images1.empty();

  // Processes image i once its IMU has been added; false if the odometry stopped
  auto process_image = [&](size_t i, cv::Mat image, cv::Mat image1) {
    const double image_time = dataset.image_times[i];
    if (image.cols != options_.camera.width || image.rows != options_.camera.height) {
      cv::resize(image, image, cv::Size(options_.camera.width, options_.camera.height));
    }
    if (!image1.empty() && (image1.cols != options_.camera1.width || image1.rows != options_.camera1.height)) {
      cv::resize(image1, image1, cv::Size(options_.camera1.width, options_.camera1.height));
    }
    image_ = image;
    if (!odometry_->ProcessImage(image_time, image, static_cast<int>(i), image1)) {
      LOG_ERROR("Odometry stopped at image {}: {}", i, odometry_->failure());
      Callback(kFrameCallback);
      return false;
    }

    const FrameReport& report = odometry_->report();
    if (report.initialized) {
      const InitializerResult& init = report.initialization;
      initialized_index = static_cast<int>(i);
      LOG_INFO("Initialized ({}) at image {}: t={:.9f} v={} q_GtoI={} bg={} ba={}", init.method, i, init.timestamp,
               Format(init.v_IinG, 9), Format(init.q_GtoI, 9), Format(init.gyro_bias, 9), Format(init.accel_bias, 9));
      Callback(kInitializedCallback);
    }
    if (report.has_state) {
      const EstimatorStatistics& stats = estimator.statistics();
      totals.Add(stats);
      const Eigen::Quaterniond q_ItoG(jpl::ToRotation(estimator.orientation()).transpose());
      const Eigen::Vector3d& p = estimator.position();
      if (out.is_open()) {
        out << estimator.timestamp() << ' ' << p.x() << ' ' << p.y() << ' ' << p.z() << ' ' << q_ItoG.x() << ' '
            << q_ItoG.y() << ' ' << q_ItoG.z() << ' ' << q_ItoG.w() << '\n';
      }
      if (estimator.marginalized_keyframe()) {
        const Keyframe& kf = *estimator.marginalized_keyframe();
        if (kf_out.is_open()) {
          while (kf_image + 1 < dataset.image_times.size() && dataset.image_times[kf_image] < kf.timestamp - 1e-6) {
            ++kf_image;
          }
          const Eigen::Quaterniond q(jpl::ToRotation(kf.q_GtoI).transpose());
          const Eigen::Vector3d& p = kf.p_IinG;
          kf_out << kf.capture_time << ' ' << p.x() << ' ' << p.y() << ' ' << p.z() << ' ' << q.x() << ' ' << q.y()
                 << ' ' << q.z() << ' ' << q.w() << '\n';
          kf_info << kf_image << ',' << dataset.images[kf_image].filename().string() << ',' << std::fixed
                  << kf.timestamp << ',' << kf.capture_time << ',' << p.x() << ',' << p.y() << ',' << p.z() << ','
                  << q.x() << ',' << q.y() << ',' << q.z() << ',' << q.w() << ',' << kf.observations.size()
                  << std::defaultfloat;
          for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
              kf_info << ',' << kf.covariance(r, c);
            }
          }
          kf_info << '\n';
        }
        Callback(kKeyframeCallback);
      }
      if (i % 100 == 0) {
        LOG_INFO("image={} features={} clones={} candidates={} accepted={} rows={} landmarks={} position={} "
                 "speed={:.3f} {}",
                 i, report.observations.size(), estimator.NumClones(), stats.candidates, stats.accepted,
                 stats.update_rows, stats.landmarks_in_state, Format(p), estimator.velocity().norm(),
                 CalibrationText(options_, estimator));
      }
    }
    Callback(kFrameCallback);
    return true;
  };

  if (realtime_speed_ > 0.0) {
    if (!RunRealtime(dataset.imu, dataset.image_times, dataset.images, dataset.images1, &next_imu, process_image)) {
      return false;
    }
  } else {
    // The next image is decoded while this one is processed, as a camera driver delivers images
    std::future<cv::Mat> next_image = ReadImageAsync(dataset.images[0]);
    std::future<cv::Mat> next_image1 = stereo ? ReadImageAsync(dataset.images1[0]) : std::future<cv::Mat>();
    for (size_t i = 0; i < dataset.images.size() && !stop_; ++i) {
      // A live system processes an image once the IMU has passed its capture time
      const double image_time = dataset.image_times[i];
      while (next_imu < dataset.imu.size()) {
        const ImuSample& sample = dataset.imu[next_imu++];
        odometry_->AddImu(sample);
        if (odometry_->ToCameraClock(sample.timestamp) > odometry_->CaptureTime(image_time)) {
          break;
        }
      }
      cv::Mat image = next_image.get();
      cv::Mat image1 = stereo ? next_image1.get() : cv::Mat();
      if (i + 1 < dataset.images.size()) {
        next_image = ReadImageAsync(dataset.images[i + 1]);
        if (stereo) {
          next_image1 = ReadImageAsync(dataset.images1[i + 1]);
        }
      }
      if (image.empty() || (stereo && image1.empty() && !dataset.images1[i].empty())) {
        LOG_ERROR("Cannot read the image {}", (image.empty() ? dataset.images : dataset.images1)[i].string());
        return false;
      }
      if (!process_image(i, image, image1)) {
        return false;
      }
    }
  }

  const EstimatorStatistics& s = totals.sum;
  const LandmarkTracker::Statistics& found = odometry_->landmark_tracker().statistics();
  auto by_loss = [](const int (&counts)[kNumTrackLosses]) {
    std::ostringstream text;
    for (int k = 0; k < kNumTrackLosses; ++k) {
      text << (k > 0 ? "," : "") << counts[k];
    }
    return text.str();
  };
  LOG_INFO("Run summary: initialized_image={} images_with_state={} candidates={} accepted={} too_few={} "
           "triangulation_failed={} (ill_conditioned={} linear_depth={} refined_depth={} baseline={} not_finite={}) "
           "projection_failed={} gate_rejected={} mean_nis_tested={:.3f} mean_nis_accepted={:.3f}",
           initialized_index, totals.images, s.candidates, s.accepted, s.too_few_measurements, s.triangulation_failed,
           s.triangulation_ill_conditioned, s.triangulation_linear_depth, s.triangulation_refined_depth,
           s.triangulation_baseline, s.triangulation_not_finite, s.projection_failed, s.gate_rejected,
           s.nis_sum / std::max(1, s.gate_tested), s.nis_accepted_sum / std::max(1, s.accepted));
  LOG_INFO("Landmarks: initialized={} updated={} gate_rejected={} lost={} max_in_state={} mean_in_state={:.1f} "
           "relinearized={} dormant={} found_again={} removed={} mean_life={:.2f} "
           "mean_updates={:.1f} life_histogram={},{},{},{},{},{}",
           s.landmarks_initialized, s.landmarks_updated, s.landmarks_gate_rejected, s.landmarks_lost,
           s.landmarks_in_state, totals.landmarks_in_state_sum / std::max(1, totals.images),
           s.landmarks_relinearized, s.landmarks_dormant, s.landmarks_found_again, s.landmarks_removed,
           s.landmark_life_sum / std::max(1, s.landmarks_removed),
           s.landmark_updates_sum / std::max(1, s.landmarks_removed), s.landmark_life_histogram[0],
           s.landmark_life_histogram[1], s.landmark_life_histogram[2], s.landmark_life_histogram[3],
           s.landmark_life_histogram[4], s.landmark_life_histogram[5]);
  LOG_INFO("Landmark tracker: searched={} matched={} conflicts={} added={} merged={} added_by_loss={} "
           "accepted_by_loss={} mean_offset={:.2f}",
           found.searched, found.matched, found.conflicts, found.added, found.merged, by_loss(found.added_by_loss),
           by_loss(found.accepted_by_loss), found.offset_sum / std::max(1, found.added));
  if (initialized_index >= 0) {
    LOG_INFO("Calibration: {}", CalibrationText(options_, estimator));
  }
  return initialized_index >= 0;
}

bool OdometryPipeline::RunRealtime(const std::vector<ImuSample>& imu, const std::vector<double>& image_times,
                                   const std::vector<fs::path>& images, const std::vector<fs::path>& images1,
                                   size_t* next_imu, const std::function<bool(size_t, cv::Mat, cv::Mat)>& process) {
  using Clock = std::chrono::steady_clock;
  struct Frame {
    size_t index = 0;
    cv::Mat image, image1;
  };
  const size_t queue_size = static_cast<size_t>(std::max(1, realtime_queue_));
  const double t0 = std::min(imu.front().timestamp, image_times.front());
  const Clock::time_point wall_start = Clock::now();
  // Wall time at which a measurement with data time t is published
  auto due = [&](double t) {
    return wall_start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>((t - t0) / realtime_speed_));
  };

  std::mutex mutex;
  std::condition_variable changed;
  size_t imu_published = 0;   // IMU samples [0, imu_published) have been published
  std::deque<size_t> arrived;  // Published images not yet decoded (subscriber queue)
  std::deque<Frame> frames;    // Decoded images not yet processed (estimator input queue)
  bool reader_done = false, decoder_done = false, abort = false;
  size_t dropped_arrived = 0, dropped_decoded = 0;
  double reader_max_lateness = 0.0;

  // Reader: publishes the IMU samples and images in time order, each when its time stamp is due
  std::thread reader([&] {
    size_t k = 0, i = 0;
    while (k < imu.size() || i < images.size()) {
      const bool next_is_imu = k < imu.size() && (i >= images.size() || imu[k].timestamp <= image_times[i]);
      const Clock::time_point when = due(next_is_imu ? imu[k].timestamp : image_times[i]);
      std::this_thread::sleep_until(when);
      const double lateness = std::chrono::duration<double>(Clock::now() - when).count();
      std::lock_guard<std::mutex> lock(mutex);
      if (abort) {
        break;
      }
      reader_max_lateness = std::max(reader_max_lateness, lateness);
      if (next_is_imu) {
        imu_published = ++k;
      } else {
        if (arrived.size() >= queue_size) {
          arrived.pop_front();
          ++dropped_arrived;
        }
        arrived.push_back(i++);
      }
      changed.notify_all();
    }
    std::lock_guard<std::mutex> lock(mutex);
    reader_done = true;
    changed.notify_all();
  });

  // Decoder: decodes (and scales) each published image, as an image subscriber callback does
  std::thread decoder([&] {
    while (true) {
      size_t i;
      {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return abort || !arrived.empty() || reader_done; });
        if (abort || arrived.empty()) {
          break;
        }
        i = arrived.front();
        arrived.pop_front();
      }
      Frame frame;
      frame.index = i;
      frame.image = ReadImage(images[i]);
      if (!images1.empty() && !images1[i].empty()) {
        frame.image1 = ReadImage(images1[i]);
      }
      if (!frame.image.empty() &&
          (frame.image.cols != options_.camera.width || frame.image.rows != options_.camera.height)) {
        cv::resize(frame.image, frame.image, cv::Size(options_.camera.width, options_.camera.height));
      }
      if (!frame.image1.empty() &&
          (frame.image1.cols != options_.camera1.width || frame.image1.rows != options_.camera1.height)) {
        cv::resize(frame.image1, frame.image1, cv::Size(options_.camera1.width, options_.camera1.height));
      }
      std::lock_guard<std::mutex> lock(mutex);
      if (frames.size() >= queue_size) {
        frames.pop_front();
        ++dropped_decoded;
      }
      frames.push_back(std::move(frame));
      changed.notify_all();
    }
    std::lock_guard<std::mutex> lock(mutex);
    decoder_done = true;
    changed.notify_all();
  });

  auto shutdown = [&] {
    {
      std::lock_guard<std::mutex> lock(mutex);
      abort = true;
      changed.notify_all();
    }
    reader.join();
    decoder.join();
  };

  LOG_INFO("Real-time playback at speed {} (input queue {}, oldest image dropped)", realtime_speed_, queue_size);
  std::vector<double> latencies;  // Publication of an image to the end of its processing [s]
  bool ok = true;
  while (!stop_) {
    Frame frame;
    {
      std::unique_lock<std::mutex> lock(mutex);
      changed.wait(lock, [&] { return !frames.empty() || decoder_done; });
      if (frames.empty()) {
        break;
      }
      frame = std::move(frames.front());
      frames.pop_front();
    }
    // Wait for the IMU to pass the capture time, as in the offline loop
    const double image_time = image_times[frame.index];
    bool passed = false;
    while (!passed) {
      size_t available;
      {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock, [&] { return *next_imu < imu_published || reader_done; });
        available = imu_published;
      }
      if (*next_imu >= available) {
        break;  // No more IMU
      }
      while (*next_imu < available && !passed) {
        const ImuSample& sample = imu[(*next_imu)++];
        odometry_->AddImu(sample);
        passed = odometry_->ToCameraClock(sample.timestamp) > odometry_->CaptureTime(image_time);
      }
    }
    if (frame.image.empty() || (!images1.empty() && frame.image1.empty() && !images1[frame.index].empty())) {
      LOG_ERROR("Cannot read the image {}", (frame.image.empty() ? images : images1)[frame.index].string());
      ok = false;
      break;
    }
    if (!process(frame.index, frame.image, frame.image1)) {
      ok = false;
      break;
    }
    latencies.push_back(std::chrono::duration<double>(Clock::now() - due(image_time)).count());
  }
  shutdown();

  const size_t dropped = dropped_arrived + dropped_decoded;
  std::vector<double> sorted = latencies;
  std::sort(sorted.begin(), sorted.end());
  auto percentile = [&](double q) {
    return sorted.empty() ? 0.0 : 1000.0 * sorted[std::min(sorted.size() - 1, static_cast<size_t>(q * sorted.size()))];
  };
  double mean = 0.0;
  for (double l : latencies) {
    mean += l;
  }
  mean = latencies.empty() ? 0.0 : 1000.0 * mean / latencies.size();
  LOG_INFO("real-time playback (speed {}, queue {}): {} images, {} processed, {} dropped ({:.1f}%: {} before decoding, "
           "{} before the estimator); latency publish->pose mean {:.1f} ms, median {:.1f}, p95 {:.1f}, max {:.1f} ms; "
           "reader max lateness {:.1f} ms",
           realtime_speed_, queue_size, images.size(), latencies.size(), dropped,
           100.0 * dropped / std::max<size_t>(1, images.size()), dropped_arrived, dropped_decoded, mean,
           percentile(0.5), percentile(0.95), sorted.empty() ? 0.0 : 1000.0 * sorted.back(),
           1000.0 * reader_max_lateness);
  return ok;
}

}  // namespace vio
