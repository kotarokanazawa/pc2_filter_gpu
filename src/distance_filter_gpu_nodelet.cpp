#include <ros/ros.h>
#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <sensor_msgs/PointCloud2.h>

#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>

#include <vector>
#include <cstring>
#include <memory>

#include "pc2_filter_gpu/gpu_distance_filter.hpp"

namespace pointcloud_filter {

class distance_filter_gpu : public nodelet::Nodelet
{
public:
  void onInit() override
  {
    ros::NodeHandle& pnh = getPrivateNodeHandle();

    pnh.param<std::string>("input_topic",  input_topic_,  std::string("/input_pointcloud_topic"));
    pnh.param<std::string>("output_topic", output_topic_, std::string("/output_pointcloud_topic"));

    pnh.param<std::string>("frame_id", frame_id_, std::string("base_link"));
    pnh.param<std::string>("pc2topic_frame_id", pc2_frame_id_, std::string("remote_robot/livox"));

    pnh.param("max_distance_x", max_x_, 1.0);
    pnh.param("max_distance_y", max_y_, 1.0);
    pnh.param("max_distance_z", max_z_, 1.0);
    pnh.param("min_distance_x", min_x_, -max_x_);
    pnh.param("min_distance_y", min_y_, -max_y_);
    pnh.param("min_distance_z", min_z_, -max_z_);

    tf_buffer_   = std::make_shared<tf2_ros::Buffer>();
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    sub_ = pnh.subscribe(input_topic_, 1, &distance_filter_gpu::cb, this);
    pub_ = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);

    NODELET_INFO("distance_filter_gpu initialized");
  }

private:
  ros::Subscriber sub_;
  ros::Publisher pub_;
  std::string input_topic_, output_topic_;
  std::string frame_id_, pc2_frame_id_;

  double max_x_{1.0}, max_y_{1.0}, max_z_{1.0};
  double min_x_{-1.0}, min_y_{-1.0}, min_z_{-1.0};

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  static inline float readFloat(const uint8_t* ptr)
  {
    float v; std::memcpy(&v, ptr, sizeof(float)); return v;
  }

  bool getTransformRowMajor4x4(float T[16], const ros::Time& stamp)
  {
    geometry_msgs::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform(frame_id_, pc2_frame_id_, stamp, ros::Duration(0.05));
    } catch (const std::exception& e) {
      NODELET_WARN_THROTTLE(1.0, "TF lookup failed (%s <- %s): %s",
                            frame_id_.c_str(), pc2_frame_id_.c_str(), e.what());
      return false;
    }

    tf2::Quaternion q(
      tf.transform.rotation.x,
      tf.transform.rotation.y,
      tf.transform.rotation.z,
      tf.transform.rotation.w);

    tf2::Matrix3x3 R(q);
    tf2::Vector3 t(
      tf.transform.translation.x,
      tf.transform.translation.y,
      tf.transform.translation.z);

    // row-major 4x4
    T[0]=R[0][0]; T[1]=R[0][1]; T[2]=R[0][2]; T[3]=t.x();
    T[4]=R[1][0]; T[5]=R[1][1]; T[6]=R[1][2]; T[7]=t.y();
    T[8]=R[2][0]; T[9]=R[2][1]; T[10]=R[2][2]; T[11]=t.z();
    T[12]=0.f;    T[13]=0.f;    T[14]=0.f;     T[15]=1.f;
    return true;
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
    if (off_x<0 || off_y<0 || off_z<0) { pub_.publish(*msg); return; }

    int n = (int)(msg->width * msg->height);
    if (n <= 0) { pub_.publish(*msg); return; }

    float T[16];
    if (!getTransformRowMajor4x4(T, msg->header.stamp)) {
      pub_.publish(*msg);
      return;
    }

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
    bool ok = gpu_transform_and_aabb_filter_xyz(
      hx.data(), hy.data(), hz.data(), n,
      T,
      (float)min_x_, (float)max_x_,
      (float)min_y_, (float)max_y_,
      (float)min_z_, (float)max_z_,
      ox, oy, oz);

    if (!ok){
      NODELET_WARN_THROTTLE(1.0, "GPU distance filter failed; passthrough");
      pub_.publish(*msg);
      return;
    }

    // output PointCloud2 (XYZ only, frame=frame_id_)
    sensor_msgs::PointCloud2 out;
    out.header = msg->header;
    out.header.frame_id = frame_id_;
    out.height = 1;
    out.width  = (uint32_t)ox.size();
    out.is_bigendian = msg->is_bigendian;
    out.is_dense = false;

    out.fields.resize(3);
    out.fields[0].name="x"; out.fields[0].offset=0; out.fields[0].datatype=sensor_msgs::PointField::FLOAT32; out.fields[0].count=1;
    out.fields[1].name="y"; out.fields[1].offset=4; out.fields[1].datatype=sensor_msgs::PointField::FLOAT32; out.fields[1].count=1;
    out.fields[2].name="z"; out.fields[2].offset=8; out.fields[2].datatype=sensor_msgs::PointField::FLOAT32; out.fields[2].count=1;

    out.point_step = 12;
    out.row_step   = out.point_step * out.width;
    out.data.resize((size_t)out.row_step);

    for (size_t i=0;i<ox.size();++i){
      uint8_t* p = out.data.data() + i*out.point_step;
      std::memcpy(p+0, &ox[i], sizeof(float));
      std::memcpy(p+4, &oy[i], sizeof(float));
      std::memcpy(p+8, &oz[i], sizeof(float));
    }

    pub_.publish(out);
  }
};

} // namespace pointcloud_filter

PLUGINLIB_EXPORT_CLASS(pointcloud_filter::distance_filter_gpu, nodelet::Nodelet);
