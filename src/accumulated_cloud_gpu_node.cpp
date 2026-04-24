#include <ros/ros.h>
#include <geometry_msgs/TwistStamped.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/PointField.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "pc2_filter_gpu/gpu_pc2_transform.hpp"

namespace
{

struct CloudFrame
{
  std::vector<float> x;
  std::vector<float> y;
  std::vector<float> z;
  double movement_time = 0.0;
  double pose_x = 0.0;
  double pose_y = 0.0;
  double pose_yaw = 0.0;
};

struct CellKey
{
  int x = 0;
  int y = 0;

  bool operator==(const CellKey& other) const
  {
    return x == other.x && y == other.y;
  }
};

struct CellKeyHash
{
  std::size_t operator()(const CellKey& key) const
  {
    const std::size_t hx = std::hash<int>()(key.x);
    const std::size_t hy = std::hash<int>()(key.y);
    return hx ^ (hy + 0x9e3779b97f4a7c15ULL + (hx << 6) + (hx >> 2));
  }
};

struct VoxelKey
{
  int x = 0;
  int y = 0;
  int z = 0;

  bool operator==(const VoxelKey& other) const
  {
    return x == other.x && y == other.y && z == other.z;
  }
};

struct VoxelKeyHash
{
  std::size_t operator()(const VoxelKey& key) const
  {
    std::size_t h = std::hash<int>()(key.x);
    h ^= std::hash<int>()(key.y) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= std::hash<int>()(key.z) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
  }
};

struct VoxelAccum
{
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  int count = 0;
};

struct TerrainCell
{
  float z = -std::numeric_limits<float>::infinity();
};

float readFloat(const uint8_t* ptr)
{
  float value;
  std::memcpy(&value, ptr, sizeof(float));
  return value;
}

int floorIndex(const float value, const double resolution)
{
  return static_cast<int>(std::floor(static_cast<double>(value) / resolution));
}

void makeRelativeYawTransform(const CloudFrame& frame,
                              const double current_x,
                              const double current_y,
                              const double current_yaw,
                              float T[16])
{
  const double dyaw = frame.pose_yaw - current_yaw;
  const double c = std::cos(dyaw);
  const double s = std::sin(dyaw);
  const double dx = frame.pose_x - current_x;
  const double dy = frame.pose_y - current_y;
  const double cc = std::cos(current_yaw);
  const double ss = std::sin(current_yaw);
  const double tx = cc * dx + ss * dy;
  const double ty = -ss * dx + cc * dy;

  T[0] = static_cast<float>(c);
  T[1] = static_cast<float>(-s);
  T[2] = 0.0f;
  T[3] = static_cast<float>(tx);
  T[4] = static_cast<float>(s);
  T[5] = static_cast<float>(c);
  T[6] = 0.0f;
  T[7] = static_cast<float>(ty);
  T[8] = 0.0f;
  T[9] = 0.0f;
  T[10] = 1.0f;
  T[11] = 0.0f;
  T[12] = 0.0f;
  T[13] = 0.0f;
  T[14] = 0.0f;
  T[15] = 1.0f;
}

sensor_msgs::PointCloud2 packXYZ(const std::vector<float>& x,
                                 const std::vector<float>& y,
                                 const std::vector<float>& z,
                                 const std::string& frame_id)
{
  sensor_msgs::PointCloud2 out;
  out.header.stamp = ros::Time::now();
  out.header.frame_id = frame_id;
  out.height = 1;
  out.width = static_cast<uint32_t>(x.size());
  out.is_bigendian = false;
  out.is_dense = false;

  out.fields.resize(3);
  out.fields[0].name = "x";
  out.fields[0].offset = 0;
  out.fields[0].datatype = sensor_msgs::PointField::FLOAT32;
  out.fields[0].count = 1;
  out.fields[1].name = "y";
  out.fields[1].offset = 4;
  out.fields[1].datatype = sensor_msgs::PointField::FLOAT32;
  out.fields[1].count = 1;
  out.fields[2].name = "z";
  out.fields[2].offset = 8;
  out.fields[2].datatype = sensor_msgs::PointField::FLOAT32;
  out.fields[2].count = 1;

  out.point_step = 12;
  out.row_step = out.point_step * out.width;
  out.data.resize(static_cast<std::size_t>(out.row_step));

  for (std::size_t i = 0; i < x.size(); ++i) {
    uint8_t* point = out.data.data() + i * out.point_step;
    std::memcpy(point, &x[i], sizeof(float));
    std::memcpy(point + 4, &y[i], sizeof(float));
    std::memcpy(point + 8, &z[i], sizeof(float));
  }

  return out;
}

}  // namespace

class AccumulatedCloudGpuNode
{
public:
  AccumulatedCloudGpuNode()
    : nh_()
    , pnh_("~")
  {
    pnh_.param<std::string>("input_topic", input_topic_, "/points_raw/dist/self");
    pnh_.param<std::string>("velocity_topic", velocity_topic_, "/estimated_robot_velocity");
    pnh_.param<std::string>("output_topic", output_topic_, "/accumulated_cloud");
    pnh_.param<std::string>("output_frame", output_frame_, "remote_robot/base_frame");
    pnh_.param("decay_time", decay_time_, 10.0);
    pnh_.param("publish_rate", publish_rate_, 20.0);
    pnh_.param("prediction_time", prediction_time_, 0.08);
    pnh_.param("max_frames", max_frames_, 30);
    pnh_.param("max_accumulated_points", max_accumulated_points_, 150000);
    pnh_.param("publish_on_cloud", publish_on_cloud_, true);
    pnh_.param("range_limit", range_limit_, 2.0);
    pnh_.param("z_limit", z_limit_, 0.5);
    pnh_.param("stop_threshold", stop_threshold_, 0.01);
    pnh_.param("voxel_size", voxel_size_, 0.05);
    pnh_.param("enable_terrain_2_5d", enable_terrain_2_5d_, true);
    pnh_.param("terrain_2_5d_resolution", terrain_2_5d_resolution_, 0.05);
    pnh_.param("enable_voxel_downsample", enable_voxel_downsample_, true);
    pnh_.param("enable_visibility_cleanup", enable_visibility_cleanup_, true);
    pnh_.param("visibility_cleanup_resolution", visibility_cleanup_resolution_, 0.05);

    cloud_sub_ = nh_.subscribe(input_topic_, 2, &AccumulatedCloudGpuNode::cloudCallback, this);
    velocity_sub_ = nh_.subscribe(velocity_topic_, 20, &AccumulatedCloudGpuNode::velocityCallback, this);
    cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);

    const double timer_rate = std::max(1.0, publish_rate_);
    publish_timer_ = nh_.createTimer(ros::Duration(1.0 / timer_rate),
                                     &AccumulatedCloudGpuNode::publishCallback,
                                     this);

    ROS_INFO_STREAM("accumulated_cloud_gpu: input=" << input_topic_
                    << " velocity=" << velocity_topic_
                    << " output=" << output_topic_
                    << " frame=" << output_frame_);
  }

private:
  void velocityCallback(const geometry_msgs::TwistStamped::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    latest_vx_ = msg->twist.linear.x;
    latest_wz_ = msg->twist.angular.z;
    if (!last_velocity_stamp_.isZero()) {
      const double dt = (msg->header.stamp - last_velocity_stamp_).toSec();
      if (dt > 0.0 && dt < 1.0) {
        pose_x_ += std::cos(pose_yaw_) * latest_vx_ * dt;
        pose_y_ += std::sin(pose_yaw_) * latest_vx_ * dt;
        pose_yaw_ -= latest_wz_ * dt;

        if (std::abs(latest_vx_) > stop_threshold_ || std::abs(latest_wz_) > stop_threshold_) {
          movement_time_ += dt;
        }
        trimOldFramesLocked();
      }
    }
    last_velocity_stamp_ = msg->header.stamp;
  }

  void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    int off_x = -1;
    int off_y = -1;
    int off_z = -1;
    for (const auto& field : msg->fields) {
      if (field.name == "x") {
        off_x = static_cast<int>(field.offset);
      } else if (field.name == "y") {
        off_y = static_cast<int>(field.offset);
      } else if (field.name == "z") {
        off_z = static_cast<int>(field.offset);
      }
    }
    if (off_x < 0 || off_y < 0 || off_z < 0) {
      ROS_WARN_THROTTLE(1.0, "accumulated_cloud_gpu: input PointCloud2 has no xyz fields");
      return;
    }

    CloudFrame frame;
    const std::size_t count = static_cast<std::size_t>(msg->width) * msg->height;
    frame.x.reserve(count);
    frame.y.reserve(count);
    frame.z.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
      const uint8_t* point = msg->data.data() + i * msg->point_step;
      const float x = readFloat(point + off_x);
      const float y = readFloat(point + off_y);
      const float z = readFloat(point + off_z);
      if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
        continue;
      }
      if (std::abs(z) > z_limit_) {
        continue;
      }
      if (std::hypot(x, y) > range_limit_) {
        continue;
      }
      frame.x.push_back(x);
      frame.y.push_back(y);
      frame.z.push_back(z);
    }

    if (frame.x.empty()) {
      return;
    }

    {
      std::lock_guard<std::mutex> lock(mutex_);
      frame.movement_time = movement_time_;
      frame.pose_x = pose_x_;
      frame.pose_y = pose_y_;
      frame.pose_yaw = pose_yaw_;
      frames_.push_back(std::move(frame));
      trimOldFramesLocked();
    }

    if (publish_on_cloud_) {
      publishAccumulatedCloud();
    }
  }

  void publishCallback(const ros::TimerEvent&)
  {
    publishAccumulatedCloud();
  }

  void publishAccumulatedCloud()
  {
    std::lock_guard<std::mutex> publish_lock(publish_mutex_);

    std::deque<CloudFrame> frames;
    double current_x = 0.0;
    double current_y = 0.0;
    double current_yaw = 0.0;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      frames = frames_;
      getPredictedPoseLocked(ros::Time::now(), current_x, current_y, current_yaw);
    }

    if (frames.empty()) {
      return;
    }

    std::unordered_set<CellKey, CellKeyHash> visible_cells;
    if (enable_visibility_cleanup_ && visibility_cleanup_resolution_ > 0.0) {
      const CloudFrame& latest = frames.back();
      std::vector<float> lx;
      std::vector<float> ly;
      std::vector<float> lz;
      if (transformFrame(latest, current_x, current_y, current_yaw, lx, ly, lz)) {
        visible_cells.reserve(lx.size());
        for (std::size_t i = 0; i < lx.size(); ++i) {
          visible_cells.insert(CellKey{floorIndex(lx[i], visibility_cleanup_resolution_),
                                       floorIndex(ly[i], visibility_cleanup_resolution_)});
        }
      }
    }

    std::vector<float> merged_x;
    std::vector<float> merged_y;
    std::vector<float> merged_z;
    for (std::size_t frame_index = 0; frame_index < frames.size(); ++frame_index) {
      const bool is_latest = frame_index + 1 == frames.size();
      std::vector<float> tx;
      std::vector<float> ty;
      std::vector<float> tz;
      if (!transformFrame(frames[frame_index], current_x, current_y, current_yaw, tx, ty, tz)) {
        continue;
      }

      merged_x.reserve(merged_x.size() + tx.size());
      merged_y.reserve(merged_y.size() + ty.size());
      merged_z.reserve(merged_z.size() + tz.size());
      for (std::size_t i = 0; i < tx.size(); ++i) {
        if (!is_latest && !visible_cells.empty()) {
          const CellKey cell{floorIndex(tx[i], visibility_cleanup_resolution_),
                             floorIndex(ty[i], visibility_cleanup_resolution_)};
          if (visible_cells.find(cell) != visible_cells.end()) {
            continue;
          }
        }
        merged_x.push_back(tx[i]);
        merged_y.push_back(ty[i]);
        merged_z.push_back(tz[i]);
      }
    }

    if (enable_terrain_2_5d_) {
      projectTerrain2_5D(merged_x, merged_y, merged_z);
    } else if (enable_voxel_downsample_ && voxel_size_ > 0.0) {
      voxelDownsample(merged_x, merged_y, merged_z);
    }

    cloud_pub_.publish(packXYZ(merged_x, merged_y, merged_z, output_frame_));
  }

  void getPredictedPoseLocked(const ros::Time& stamp,
                              double& x,
                              double& y,
                              double& yaw) const
  {
    x = pose_x_;
    y = pose_y_;
    yaw = pose_yaw_;
    double dt = prediction_time_;
    if (!last_velocity_stamp_.isZero()) {
      dt += std::max(0.0, (stamp - last_velocity_stamp_).toSec());
    }
    dt = std::min(dt, 0.25);
    x += std::cos(yaw) * latest_vx_ * dt;
    y += std::sin(yaw) * latest_vx_ * dt;
    yaw -= latest_wz_ * dt;
  }

  bool transformFrame(const CloudFrame& frame,
                      const double current_x,
                      const double current_y,
                      const double current_yaw,
                      std::vector<float>& out_x,
                      std::vector<float>& out_y,
                      std::vector<float>& out_z) const
  {
    if (frame.x.empty()) {
      return true;
    }

    float T[16];
    makeRelativeYawTransform(frame, current_x, current_y, current_yaw, T);
    if (!gpu_transform_xyz_only(frame.x.data(),
                                frame.y.data(),
                                frame.z.data(),
                                static_cast<int>(frame.x.size()),
                                T,
                                out_x,
                                out_y,
                                out_z)) {
      ROS_WARN_THROTTLE(1.0, "accumulated_cloud_gpu: GPU transform failed");
      return false;
    }
    return true;
  }

  void voxelDownsample(std::vector<float>& x, std::vector<float>& y, std::vector<float>& z) const
  {
    std::unordered_map<VoxelKey, VoxelAccum, VoxelKeyHash> voxels;
    voxels.reserve(x.size());

    for (std::size_t i = 0; i < x.size(); ++i) {
      const VoxelKey key{floorIndex(x[i], voxel_size_),
                         floorIndex(y[i], voxel_size_),
                         floorIndex(z[i], voxel_size_)};
      VoxelAccum& accum = voxels[key];
      accum.x += x[i];
      accum.y += y[i];
      accum.z += z[i];
      ++accum.count;
    }

    x.clear();
    y.clear();
    z.clear();
    x.reserve(voxels.size());
    y.reserve(voxels.size());
    z.reserve(voxels.size());
    for (const auto& item : voxels) {
      const VoxelAccum& accum = item.second;
      if (accum.count <= 0) {
        continue;
      }
      const double inv = 1.0 / static_cast<double>(accum.count);
      x.push_back(static_cast<float>(accum.x * inv));
      y.push_back(static_cast<float>(accum.y * inv));
      z.push_back(static_cast<float>(accum.z * inv));
    }
  }

  void projectTerrain2_5D(std::vector<float>& x, std::vector<float>& y, std::vector<float>& z) const
  {
    const double resolution = terrain_2_5d_resolution_ > 0.0 ? terrain_2_5d_resolution_ : voxel_size_;
    if (resolution <= 0.0) {
      return;
    }

    std::unordered_map<CellKey, TerrainCell, CellKeyHash> terrain;
    terrain.reserve(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      const CellKey key{floorIndex(x[i], resolution), floorIndex(y[i], resolution)};
      TerrainCell& cell = terrain[key];
      if (z[i] > cell.z) {
        cell.z = z[i];
      }
    }

    x.clear();
    y.clear();
    z.clear();
    x.reserve(terrain.size());
    y.reserve(terrain.size());
    z.reserve(terrain.size());

    const float half = static_cast<float>(resolution * 0.5);
    for (const auto& item : terrain) {
      if (!std::isfinite(item.second.z)) {
        continue;
      }
      x.push_back(static_cast<float>(item.first.x * resolution) + half);
      y.push_back(static_cast<float>(item.first.y * resolution) + half);
      z.push_back(item.second.z);
    }
  }

  void trimOldFramesLocked()
  {
    while (!frames_.empty() && movement_time_ - frames_.front().movement_time > decay_time_) {
      frames_.pop_front();
    }
    while (max_frames_ > 0 && static_cast<int>(frames_.size()) > max_frames_) {
      frames_.pop_front();
    }
    if (max_accumulated_points_ > 0) {
      std::size_t total = 0;
      for (const auto& frame : frames_) {
        total += frame.x.size();
      }
      while (!frames_.empty() && total > static_cast<std::size_t>(max_accumulated_points_)) {
        total -= frames_.front().x.size();
        frames_.pop_front();
      }
    }
  }

  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber cloud_sub_;
  ros::Subscriber velocity_sub_;
  ros::Publisher cloud_pub_;
  ros::Timer publish_timer_;

  std::mutex mutex_;
  std::mutex publish_mutex_;
  std::deque<CloudFrame> frames_;
  ros::Time last_velocity_stamp_;
  double pose_x_ = 0.0;
  double pose_y_ = 0.0;
  double pose_yaw_ = 0.0;
  double movement_time_ = 0.0;
  double latest_vx_ = 0.0;
  double latest_wz_ = 0.0;

  std::string input_topic_;
  std::string velocity_topic_;
  std::string output_topic_;
  std::string output_frame_;
  double decay_time_ = 10.0;
  double publish_rate_ = 20.0;
  double prediction_time_ = 0.08;
  int max_frames_ = 30;
  int max_accumulated_points_ = 150000;
  bool publish_on_cloud_ = true;
  double range_limit_ = 2.0;
  double z_limit_ = 0.5;
  double stop_threshold_ = 0.01;
  double voxel_size_ = 0.05;
  bool enable_terrain_2_5d_ = true;
  double terrain_2_5d_resolution_ = 0.05;
  bool enable_voxel_downsample_ = true;
  bool enable_visibility_cleanup_ = true;
  double visibility_cleanup_resolution_ = 0.05;
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "accumulated_cloud_gpu");
  AccumulatedCloudGpuNode node;
  ros::spin();
  return 0;
}
