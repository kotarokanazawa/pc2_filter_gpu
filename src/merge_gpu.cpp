#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "pc2_filter_gpu/gpu_cloud_merge.hpp"

class PointCloudMergerGpu
{
public:
  PointCloudMergerGpu() : nh_(), pnh_("~"), tf_listener_(tf_buffer_)
  {
    pnh_.param<std::string>("target_frame", target_frame_, "remote_robot/base_link");

    double publish_hz;
    pnh_.param("publish_hz", publish_hz, 20.0);
    timer_period_ = ros::Duration(1.0 / std::max(1.0, publish_hz));

    sub1_ = nh_.subscribe("/pointcloud1", 1, &PointCloudMergerGpu::pointCloudCallback1, this);
    sub2_ = nh_.subscribe("/pointcloud2", 1, &PointCloudMergerGpu::pointCloudCallback2, this);
    pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/merged_pointcloud", 1);
    timer_ = nh_.createTimer(timer_period_, &PointCloudMergerGpu::timerCallback, this);

    ROS_INFO("GPU pointcloud merger initialized.");
  }

private:
  ros::NodeHandle nh_;
  ros::NodeHandle pnh_;
  ros::Subscriber sub1_;
  ros::Subscriber sub2_;
  ros::Publisher pub_;
  ros::Timer timer_;
  ros::Duration timer_period_;

  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;

  std::mutex cloud_mutex_;
  sensor_msgs::PointCloud2 point1_;
  sensor_msgs::PointCloud2 point2_;
  bool have_point1_ = false;
  bool have_point2_ = false;
  std::string target_frame_;

  static inline float readFloat(const uint8_t* ptr)
  {
    float value;
    std::memcpy(&value, ptr, sizeof(float));
    return value;
  }

  bool getTransformMatrix(const std::string& source_frame, const ros::Time& stamp, float transform[16])
  {
    try {
      const geometry_msgs::TransformStamped tf =
        tf_buffer_.lookupTransform(target_frame_, source_frame, stamp, ros::Duration(0.05));

      const tf2::Quaternion q(tf.transform.rotation.x,
                              tf.transform.rotation.y,
                              tf.transform.rotation.z,
                              tf.transform.rotation.w);
      const tf2::Matrix3x3 rotation(q);
      const tf2::Vector3 translation(tf.transform.translation.x,
                                     tf.transform.translation.y,
                                     tf.transform.translation.z);

      transform[0] = rotation[0][0];
      transform[1] = rotation[0][1];
      transform[2] = rotation[0][2];
      transform[3] = translation.x();
      transform[4] = rotation[1][0];
      transform[5] = rotation[1][1];
      transform[6] = rotation[1][2];
      transform[7] = translation.y();
      transform[8] = rotation[2][0];
      transform[9] = rotation[2][1];
      transform[10] = rotation[2][2];
      transform[11] = translation.z();
      transform[12] = 0.0f;
      transform[13] = 0.0f;
      transform[14] = 0.0f;
      transform[15] = 1.0f;
      return true;
    } catch (const tf2::TransformException& ex) {
      ROS_WARN_THROTTLE(1.0, "TF Error (%s <- %s): %s",
                        target_frame_.c_str(), source_frame.c_str(), ex.what());
      return false;
    }
  }

  bool unpackXYZ(const sensor_msgs::PointCloud2& msg,
                 std::vector<float>& x,
                 std::vector<float>& y,
                 std::vector<float>& z)
  {
    int offset_x = -1;
    int offset_y = -1;
    int offset_z = -1;
    for (const auto& field : msg.fields) {
      if (field.name == "x") {
        offset_x = field.offset;
      } else if (field.name == "y") {
        offset_y = field.offset;
      } else if (field.name == "z") {
        offset_z = field.offset;
      }
    }

    if (offset_x < 0 || offset_y < 0 || offset_z < 0) {
      ROS_WARN_THROTTLE(1.0, "PointCloud2 has no xyz fields.");
      return false;
    }

    const size_t point_count = static_cast<size_t>(msg.width) * static_cast<size_t>(msg.height);
    x.resize(point_count);
    y.resize(point_count);
    z.resize(point_count);

    const uint8_t* data = msg.data.data();
    for (size_t i = 0; i < point_count; ++i) {
      const uint8_t* point = data + i * msg.point_step;
      x[i] = readFloat(point + offset_x);
      y[i] = readFloat(point + offset_y);
      z[i] = readFloat(point + offset_z);
    }
    return true;
  }

  sensor_msgs::PointCloud2 packXYZ(const std::vector<float>& x,
                                   const std::vector<float>& y,
                                   const std::vector<float>& z,
                                   const ros::Time& stamp) const
  {
    sensor_msgs::PointCloud2 output;
    output.header.stamp = stamp;
    output.header.frame_id = target_frame_;
    output.height = 1;
    output.width = static_cast<uint32_t>(x.size());
    output.is_bigendian = false;
    output.is_dense = false;

    output.fields.resize(3);
    output.fields[0].name = "x";
    output.fields[0].offset = 0;
    output.fields[0].datatype = sensor_msgs::PointField::FLOAT32;
    output.fields[0].count = 1;
    output.fields[1].name = "y";
    output.fields[1].offset = 4;
    output.fields[1].datatype = sensor_msgs::PointField::FLOAT32;
    output.fields[1].count = 1;
    output.fields[2].name = "z";
    output.fields[2].offset = 8;
    output.fields[2].datatype = sensor_msgs::PointField::FLOAT32;
    output.fields[2].count = 1;

    output.point_step = 12;
    output.row_step = output.point_step * output.width;
    output.data.resize(static_cast<size_t>(output.row_step));

    for (size_t i = 0; i < x.size(); ++i) {
      uint8_t* point = output.data.data() + i * output.point_step;
      std::memcpy(point, &x[i], sizeof(float));
      std::memcpy(point + 4, &y[i], sizeof(float));
      std::memcpy(point + 8, &z[i], sizeof(float));
    }
    return output;
  }

  void pointCloudCallback1(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lock(cloud_mutex_);
    point1_ = *msg;
    have_point1_ = true;
  }

  void pointCloudCallback2(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lock(cloud_mutex_);
    point2_ = *msg;
    have_point2_ = true;
  }

  void timerCallback(const ros::TimerEvent&)
  {
    sensor_msgs::PointCloud2 point1;
    sensor_msgs::PointCloud2 point2;
    {
      std::lock_guard<std::mutex> lock(cloud_mutex_);
      if (!have_point1_ || !have_point2_) {
        return;
      }
      point1 = point1_;
      point2 = point2_;
    }

    float transform1[16];
    float transform2[16];
    if (!getTransformMatrix(point1.header.frame_id, point1.header.stamp, transform1)) {
      return;
    }
    if (!getTransformMatrix(point2.header.frame_id, point2.header.stamp, transform2)) {
      return;
    }

    std::vector<float> x1;
    std::vector<float> y1;
    std::vector<float> z1;
    std::vector<float> x2;
    std::vector<float> y2;
    std::vector<float> z2;
    if (!unpackXYZ(point1, x1, y1, z1) || !unpackXYZ(point2, x2, y2, z2)) {
      return;
    }

    std::vector<float> output_x;
    std::vector<float> output_y;
    std::vector<float> output_z;
    const bool ok = gpu_transform_and_merge_xyz(
      x1.data(), y1.data(), z1.data(), static_cast<int>(x1.size()),
      x2.data(), y2.data(), z2.data(), static_cast<int>(x2.size()),
      transform1, transform2,
      output_x, output_y, output_z);

    if (!ok) {
      ROS_WARN_THROTTLE(1.0, "GPU pointcloud merge failed.");
      return;
    }

    pub_.publish(packXYZ(output_x, output_y, output_z, ros::Time::now()));
  }
};

int main(int argc, char** argv)
{
  ros::init(argc, argv, "pointcloud_merger_gpu");
  PointCloudMergerGpu merger;
  ros::spin();
  return 0;
}
