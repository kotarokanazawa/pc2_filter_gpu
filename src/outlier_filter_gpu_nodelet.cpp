#include <ros/ros.h>
#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <sensor_msgs/PointCloud2.h>

#include <vector>
#include <cstring>

#include "pc2_filter_gpu/gpu_radius_outlier.hpp"

namespace pc2_filter_gpu {

class outlier_filter_gpu : public nodelet::Nodelet
{
public:
  void onInit() override
  {
    ros::NodeHandle& pnh = getPrivateNodeHandle();

    pnh.param("radius", radius_, 0.1);
    pnh.param("min_neighbors", min_neighbors_, 5);
    pnh.param<std::string>("input_topic",  input_topic_,  std::string("/input_pointcloud_topic"));
    pnh.param<std::string>("output_topic", output_topic_, std::string("/output_pointcloud_topic"));

    sub_ = pnh.subscribe(input_topic_, 1, &outlier_filter_gpu::cloudCallback, this);
    pub_ = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);

    NODELET_INFO("outlier_filter_gpu initialized");
  }

private:
  ros::Subscriber sub_;
  ros::Publisher pub_;
  std::string input_topic_, output_topic_;
  double radius_{0.1};
  int min_neighbors_{5};

  static inline float readFloat(const uint8_t* ptr)
  {
    float v; std::memcpy(&v, ptr, sizeof(float)); return v;
  }

  void cloudCallback(const sensor_msgs::PointCloud2::ConstPtr& input_cloud)
  {
    // x,y,z offsets
    int off_x=-1, off_y=-1, off_z=-1;
    for (const auto& f : input_cloud->fields){
      if (f.name=="x") off_x=f.offset;
      else if (f.name=="y") off_y=f.offset;
      else if (f.name=="z") off_z=f.offset;
    }
    if (off_x<0 || off_y<0 || off_z<0) { pub_.publish(*input_cloud); return; }

    const int n = (int)(input_cloud->width * input_cloud->height);
    if (n <= 0) { pub_.publish(*input_cloud); return; }

    std::vector<float> hx(n), hy(n), hz(n);
    const uint8_t* data = input_cloud->data.data();
    const uint32_t step = input_cloud->point_step;

    for (int i=0;i<n;++i){
      const uint8_t* p = data + (size_t)i * step;
      hx[i] = readFloat(p + off_x);
      hy[i] = readFloat(p + off_y);
      hz[i] = readFloat(p + off_z);
    }

    std::vector<float> ox, oy, oz;
    bool ok = gpu_radius_outlier_filter_xyz(
      hx.data(), hy.data(), hz.data(), n,
      (float)radius_, min_neighbors_,
      (float)radius_,   // voxel_size = radius
      ox, oy, oz);

    if (!ok) {
      NODELET_WARN_THROTTLE(1.0, "GPU outlier filter failed; passthrough");
      pub_.publish(*input_cloud);
      return;
    }

    // output PointCloud2 (XYZ only)
    sensor_msgs::PointCloud2 out;
    out.header = input_cloud->header;
    out.height = 1;
    out.width  = (uint32_t)ox.size();
    out.is_bigendian = input_cloud->is_bigendian;
    out.is_dense = false;

    out.fields.resize(3);
    out.fields[0].name="x"; out.fields[0].offset=0; out.fields[0].datatype=sensor_msgs::PointField::FLOAT32; out.fields[0].count=1;
    out.fields[1].name="y"; out.fields[1].offset=4; out.fields[1].datatype=sensor_msgs::PointField::FLOAT32; out.fields[1].count=1;
    out.fields[2].name="z"; out.fields[2].offset=8; out.fields[2].datatype=sensor_msgs::PointField::FLOAT32; out.fields[2].count=1;

    out.point_step = 12;
    out.row_step = out.point_step * out.width;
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

} // namespace pc2_filter_gpu

PLUGINLIB_EXPORT_CLASS(pc2_filter_gpu::outlier_filter_gpu, nodelet::Nodelet);
