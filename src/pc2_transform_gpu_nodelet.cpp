#include <ros/ros.h>
#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <sensor_msgs/PointCloud2.h>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Vector3.h>

#include <vector>
#include <string>
#include <cstring>
#include <memory>

#include "pc2_filter_gpu/gpu_pc2_transform.hpp"

namespace pointcloud_filter {

class pc2_transform_gpu : public nodelet::Nodelet
{
public:
  void onInit() override
  {
    ros::NodeHandle& pnh = getPrivateNodeHandle();

    pnh.param<std::string>("input_topic",  input_topic_,  std::string("/input_point_cloud_topic"));
    pnh.param<std::string>("output_topic", output_topic_, std::string("/output_point_cloud_topic"));
    pnh.param<std::string>("output_frame", output_frame_, std::string("base_link"));

    tf_buffer_   = std::make_shared<tf2_ros::Buffer>();
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    sub_ = pnh.subscribe(input_topic_, 1, &pc2_transform_gpu::cb, this);
    pub_ = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);

    NODELET_INFO("pc2_transform_gpu initialized");
  }

private:
  ros::Subscriber sub_;
  ros::Publisher pub_;
  std::string input_topic_, output_topic_, output_frame_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  static inline float readFloat(const uint8_t* ptr)
  {
    float v; std::memcpy(&v, ptr, sizeof(float)); return v;
  }

  bool getT(float T[16], const std::string& src_frame, const ros::Time& stamp)
  {
    geometry_msgs::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform(output_frame_, src_frame, stamp, ros::Duration(0.05));
    } catch (const std::exception& e) {
      NODELET_WARN_THROTTLE(1.0, "TF lookup failed (%s <- %s): %s",
                            output_frame_.c_str(), src_frame.c_str(), e.what());
      return false;
    }

    tf2::Quaternion q(tf.transform.rotation.x,
                      tf.transform.rotation.y,
                      tf.transform.rotation.z,
                      tf.transform.rotation.w);
    tf2::Matrix3x3 R(q);
    tf2::Vector3 t(tf.transform.translation.x,
                   tf.transform.translation.y,
                   tf.transform.translation.z);

    T[0]=R[0][0]; T[1]=R[0][1]; T[2]=R[0][2]; T[3]=t.x();
    T[4]=R[1][0]; T[5]=R[1][1]; T[6]=R[1][2]; T[7]=t.y();
    T[8]=R[2][0]; T[9]=R[2][1]; T[10]=R[2][2]; T[11]=t.z();
    T[12]=0.f;    T[13]=0.f;    T[14]=0.f;     T[15]=1.f;
    return true;
  }

  static sensor_msgs::PointCloud2 packXYZ(const std::vector<float>& x,
                                          const std::vector<float>& y,
                                          const std::vector<float>& z,
                                          const std_msgs::Header& header,
                                          const std::string& frame_id)
  {
    sensor_msgs::PointCloud2 out;
    out.header = header;
    out.header.frame_id = frame_id;
    out.height = 1;
    out.width  = (uint32_t)x.size();
    out.is_bigendian = false;
    out.is_dense = false;

    out.fields.resize(3);
    out.fields[0].name="x"; out.fields[0].offset=0; out.fields[0].datatype=sensor_msgs::PointField::FLOAT32; out.fields[0].count=1;
    out.fields[1].name="y"; out.fields[1].offset=4; out.fields[1].datatype=sensor_msgs::PointField::FLOAT32; out.fields[1].count=1;
    out.fields[2].name="z"; out.fields[2].offset=8; out.fields[2].datatype=sensor_msgs::PointField::FLOAT32; out.fields[2].count=1;

    out.point_step = 12;
    out.row_step = out.point_step * out.width;
    out.data.resize((size_t)out.row_step);

    for (size_t i=0;i<x.size();++i){
      uint8_t* p = out.data.data() + i*out.point_step;
      std::memcpy(p+0, &x[i], sizeof(float));
      std::memcpy(p+4, &y[i], sizeof(float));
      std::memcpy(p+8, &z[i], sizeof(float));
    }
    return out;
  }

  void cb(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    // offsets
    int off_x=-1, off_y=-1, off_z=-1;
    for (const auto& f : msg->fields){
      if (f.name=="x") off_x=f.offset;
      else if (f.name=="y") off_y=f.offset;
      else if (f.name=="z") off_z=f.offset;
    }
    if (off_x<0 || off_y<0 || off_z<0) {
      NODELET_WARN_THROTTLE(1.0, "PointCloud2 has no xyz fields");
      return;
    }

    int n = (int)(msg->width * msg->height);
    if (n <= 0) return;

    float T[16];
    if (!getT(T, msg->header.frame_id, msg->header.stamp)) return;

    // unpack xyz (CPU)
    std::vector<float> hx(n), hy(n), hz(n);
    const uint8_t* data = msg->data.data();
    uint32_t step = msg->point_step;
    for (int i=0;i<n;++i){
      const uint8_t* p = data + (size_t)i*step;
      hx[i]=readFloat(p+off_x);
      hy[i]=readFloat(p+off_y);
      hz[i]=readFloat(p+off_z);
    }

    // GPU
    std::vector<float> ox, oy, oz;
    if (!gpu_transform_xyz_only(hx.data(), hy.data(), hz.data(), n, T, ox, oy, oz)) {
      NODELET_WARN_THROTTLE(1.0, "GPU transform failed");
      return;
    }

    std_msgs::Header h = msg->header;
    h.stamp = ros::Time::now();
    auto out = packXYZ(ox, oy, oz, h, output_frame_);
    pub_.publish(out);
  }
};

} // namespace pointcloud_filter

PLUGINLIB_EXPORT_CLASS(pointcloud_filter::pc2_transform_gpu, nodelet::Nodelet);
