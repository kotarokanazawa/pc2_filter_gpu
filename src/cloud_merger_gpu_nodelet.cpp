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
#include <string>
#include <cstring>
#include <mutex>
#include <memory>

#include "pc2_filter_gpu/gpu_cloud_merge.hpp"

namespace pointcloud_filter {

class cloud_merger_gpu : public nodelet::Nodelet
{
public:
  void onInit() override
  {
    ros::NodeHandle& pnh = getPrivateNodeHandle();

    pnh.param<std::string>("topic1", topic1_, std::string("/pointcloud1"));
    pnh.param<std::string>("topic2", topic2_, std::string("/pointcloud2"));
    pnh.param<std::string>("output_topic", output_topic_, std::string("/merged_pointcloud"));
    pnh.param<std::string>("target_frame", target_frame_, std::string("remote_robot/base_link"));

    double pub_hz;
    pnh.param("publish_hz", pub_hz, 20.0); // 0.05s
    timer_period_ = ros::Duration(1.0 / std::max(1.0, pub_hz));

    tf_buffer_   = std::make_shared<tf2_ros::Buffer>();
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    sub1_ = pnh.subscribe(topic1_, 1, &cloud_merger_gpu::cb1, this);
    sub2_ = pnh.subscribe(topic2_, 1, &cloud_merger_gpu::cb2, this);
    pub_  = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);

    timer_ = pnh.createTimer(timer_period_, &cloud_merger_gpu::onTimer, this);

    NODELET_INFO("cloud_merger_gpu initialized");
  }

private:
  ros::Subscriber sub1_, sub2_;
  ros::Publisher pub_;
  ros::Timer timer_;
  ros::Duration timer_period_;

  std::string topic1_, topic2_, output_topic_, target_frame_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  std::mutex mtx_;
  sensor_msgs::PointCloud2 last1_, last2_;
  bool have1_{false}, have2_{false};

  static inline float readFloat(const uint8_t* ptr)
  {
    float v; std::memcpy(&v, ptr, sizeof(float)); return v;
  }

  bool getT(float T[16], const std::string& src_frame, const ros::Time& stamp)
  {
    geometry_msgs::TransformStamped tf;
    try {
      tf = tf_buffer_->lookupTransform(target_frame_, src_frame, stamp, ros::Duration(0.05));
    } catch (const std::exception& e) {
      NODELET_WARN_THROTTLE(1.0, "TF lookup failed (%s <- %s): %s",
                            target_frame_.c_str(), src_frame.c_str(), e.what());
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

    // row-major
    T[0]=R[0][0]; T[1]=R[0][1]; T[2]=R[0][2]; T[3]=t.x();
    T[4]=R[1][0]; T[5]=R[1][1]; T[6]=R[1][2]; T[7]=t.y();
    T[8]=R[2][0]; T[9]=R[2][1]; T[10]=R[2][2]; T[11]=t.z();
    T[12]=0.f;    T[13]=0.f;    T[14]=0.f;     T[15]=1.f;
    return true;
  }

  bool unpackXYZ(const sensor_msgs::PointCloud2& msg,
                 std::vector<float>& x, std::vector<float>& y, std::vector<float>& z)
  {
    int off_x=-1, off_y=-1, off_z=-1;
    for (const auto& f : msg.fields){
      if (f.name=="x") off_x=f.offset;
      else if (f.name=="y") off_y=f.offset;
      else if (f.name=="z") off_z=f.offset;
    }
    if (off_x<0 || off_y<0 || off_z<0) return false;

    int n = (int)(msg.width * msg.height);
    if (n <= 0) { x.clear(); y.clear(); z.clear(); return true; }

    x.resize(n); y.resize(n); z.resize(n);
    const uint8_t* data = msg.data.data();
    const uint32_t step = msg.point_step;

    for (int i=0;i<n;++i){
      const uint8_t* p = data + (size_t)i * step;
      x[i]=readFloat(p+off_x);
      y[i]=readFloat(p+off_y);
      z[i]=readFloat(p+off_z);
    }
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

  void cb1(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lk(mtx_);
    last1_ = *msg;
    have1_ = true;
  }

  void cb2(const sensor_msgs::PointCloud2::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lk(mtx_);
    last2_ = *msg;
    have2_ = true;
  }

  void onTimer(const ros::TimerEvent&)
  {
    sensor_msgs::PointCloud2 c1, c2;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      if (!have1_ || !have2_) return;
      c1 = last1_;
      c2 = last2_;
    }

    // transforms
    float T1[16], T2[16];
    if (!getT(T1, c1.header.frame_id, c1.header.stamp)) return;
    if (!getT(T2, c2.header.frame_id, c2.header.stamp)) return;

    // unpack
    std::vector<float> x1,y1,z1,x2,y2,z2;
    if (!unpackXYZ(c1, x1,y1,z1)) return;
    if (!unpackXYZ(c2, x2,y2,z2)) return;

    // GPU merge
    std::vector<float> ox, oy, oz;
    bool ok = gpu_transform_and_merge_xyz(
      x1.data(), y1.data(), z1.data(), (int)x1.size(),
      x2.data(), y2.data(), z2.data(), (int)x2.size(),
      T1, T2,
      ox, oy, oz);

    if (!ok) {
      NODELET_WARN_THROTTLE(1.0, "GPU merge failed");
      return;
    }

    // publish
    std_msgs::Header h;
    h.stamp = (c1.header.stamp.isZero() || c2.header.stamp > c1.header.stamp) ? c2.header.stamp : c1.header.stamp;
    if (h.stamp.isZero()) {
      h.stamp = ros::Time::now();
    }
    h.frame_id = target_frame_;
    auto out = packXYZ(ox, oy, oz, h, target_frame_);
    pub_.publish(out);
  }
};

} // namespace pointcloud_filter

PLUGINLIB_EXPORT_CLASS(pointcloud_filter::cloud_merger_gpu, nodelet::Nodelet);
