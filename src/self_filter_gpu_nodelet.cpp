#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>

#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/JointState.h>

#include <tf2/LinearMath/Vector3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>

#include <mutex>
#include <tuple>
#include <vector>
#include <string>
#include <cstring>
#include <algorithm>

#include "pc2_filter_gpu/gpu_self_filter.hpp"

namespace pc2_filter_gpu {

class self_filter_gpu : public nodelet::Nodelet
{
public:
  void onInit() override
  {
    ros::NodeHandle& pnh = getPrivateNodeHandle();

    pnh.param<std::string>("input_topic",  input_topic_,  std::string("/input_pointcloud_topic"));
    pnh.param<std::string>("output_topic", output_topic_, std::string("/output_pointcloud_topic"));
    pnh.param<std::string>("joint_topic",  joint_topic_,  std::string("/remote_robot/joint_states"));

    sub_ = pnh.subscribe(input_topic_, 1, &self_filter_gpu::Cloud_Callback, this);
    pub_ = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);
    sub_joint_ = pnh.subscribe(joint_topic_, 1, &self_filter_gpu::Jointstates_Callback, this);

    flipper_joints_.name = {"joint_left_front","joint_right_front","joint_left_rear","joint_right_rear"};
    flipper_joints_.position.assign(4, 0.0);

    arm_joints_.name = {"yaw_joint","first_link_joint","second_link_joint","third_link_joint","hand_pitch","hand_roll"};
    arm_joints_.position.assign(6, 0.0);

    NODELET_INFO("self_filter_gpu initialized");
  }

private:
  // ---- parameters (あなたの値をそのまま) ----
  tf2::Vector3 body_size_ = {0.614, 0.435, 0.164};

  tf2::Vector3 robot_box_size = {0.614, 0.435, 0.164};
  tf2::Vector3 robot_box_pos  = {0.0, 0.0, 0.15};

  tf2::Vector3 flipper_pos={0.225,0.23,0};
  tf2::Vector3 flipper_box_size={0.554,0.1,0.3};
  tf2::Vector3 flipper_joint_to_box_center={0.145,0.0,0.0};

  tf2::Vector3 yaw_link_pos={0.202,0,0.201};
  tf2::Vector3 first_link_joint={0.0,0.0,0.0};
  tf2::Vector3 second_link_joint={-0.4,0.0,0.0};
  tf2::Vector3 third_link_joint={0.05,0.0,0.08};
  tf2::Vector3 hand_pitch_joint={0.4,0.0,0.0};
  tf2::Vector3 hand_roll_joint={0.06225,0.0,0.0};

  tf2::Vector3 yaw_link_size={0.1,0.2,0.2};
  tf2::Vector3 first_link_size={0.5,0.25,0.2};
  tf2::Vector3 second_link_size={0.12,0.15,0.12};
  tf2::Vector3 third_link_size={0.4,0.12,0.12};
  tf2::Vector3 hand_pitch_size={0.15,0.15,0.15};
  tf2::Vector3 hand_roll_size={0.2,0.2,0.2};

  tf2::Vector3 yaw_link_offset={0.0,0.0,0.0};
  tf2::Vector3 first_link_offset={-0.25,0.0,0.0};
  tf2::Vector3 second_link_offset={0.02,0.0,0.08};
  tf2::Vector3 third_link_offset={0.2,0.0,0.0};
  tf2::Vector3 hand_pitch_offset={0.0,0.0,0.0};
  tf2::Vector3 hand_roll_offset={0.0,0.0,0.0};

  tf2::Vector3 lidar_place_front={0.290254,0,0.11171};
  tf2::Vector3 lidar_place_rear={-0.290254,0,0.11171};
  tf2::Vector3 lidar_blind_box={0.5,0.3,0.3};

  // ---- state ----
  sensor_msgs::JointState flipper_joints_, arm_joints_;
  std::mutex mtx_;

  // ---- ROS ----
  std::string input_topic_, output_topic_, joint_topic_;
  ros::Subscriber sub_, sub_joint_;
  ros::Publisher pub_;

  // ---- helpers ----
  static inline float readFloat(const uint8_t* ptr)
  {
    float v; std::memcpy(&v, ptr, sizeof(float)); return v;
  }

  static GpuBox makeBoxFromTF(const tf2::Transform& T_world_box, const tf2::Vector3& size_xyz)
  {
    GpuBox b{};
    tf2::Vector3 c = T_world_box.getOrigin();
    tf2::Matrix3x3 R = T_world_box.getBasis();

    b.cx = c.x(); b.cy = c.y(); b.cz = c.z();
    b.hx = 0.5f * (float)size_xyz.x();
    b.hy = 0.5f * (float)size_xyz.y();
    b.hz = 0.5f * (float)size_xyz.z();

    // row-major world<-local
    b.r00 = (float)R[0][0]; b.r01 = (float)R[0][1]; b.r02 = (float)R[0][2];
    b.r10 = (float)R[1][0]; b.r11 = (float)R[1][1]; b.r12 = (float)R[1][2];
    b.r20 = (float)R[2][0]; b.r21 = (float)R[2][1]; b.r22 = (float)R[2][2];
    return b;
  }

  static inline void setIdentity(tf2::Transform& T)
  {
    T.setOrigin(tf2::Vector3(0,0,0));
    T.setRotation(tf2::Quaternion(0,0,0,1));
  }

  void Jointstates_Callback(const sensor_msgs::JointState::ConstPtr& msg)
  {
    std::lock_guard<std::mutex> lk(mtx_);

    for (size_t i=0;i<msg->name.size();++i){
      for (size_t j=0;j<flipper_joints_.name.size();++j){
        if (msg->name[i] == flipper_joints_.name[j]) flipper_joints_.position[j] = msg->position[i];
      }
      for (size_t j=0;j<arm_joints_.name.size();++j){
        if (msg->name[i] == arm_joints_.name[j]) arm_joints_.position[j] = msg->position[i];
      }
    }
  }

  void Cloud_Callback(const sensor_msgs::PointCloud2::ConstPtr& input_cloud)
  {
    // x,y,z offsets
    int off_x=-1, off_y=-1, off_z=-1;
    for (const auto& f : input_cloud->fields){
      if (f.name=="x") off_x=f.offset;
      else if (f.name=="y") off_y=f.offset;
      else if (f.name=="z") off_z=f.offset;
    }
    if (off_x<0 || off_y<0 || off_z<0) return;

    const int n = (int)(input_cloud->width * input_cloud->height);
    if (n <= 0) return;

    std::vector<float> hx(n), hy(n), hz(n);
    const uint8_t* data = input_cloud->data.data();
    const uint32_t step = input_cloud->point_step;

    for (int i=0;i<n;++i){
      const uint8_t* p = data + (size_t)i * step;
      hx[i] = readFloat(p + off_x);
      hy[i] = readFloat(p + off_y);
      hz[i] = readFloat(p + off_z);
    }

    // ---- boxes build (CPU) ----
    sensor_msgs::JointState fl, ar;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      fl = flipper_joints_;
      ar = arm_joints_;
    }

    std::vector<GpuBox> boxes;
    boxes.reserve(32);

    // (1) body (center at base_link origin, axis-aligned)
    {
      tf2::Transform T; setIdentity(T);
      boxes.push_back(makeBoxFromTF(T, body_size_));
    }

    // (2) robot box (axis-aligned, offset pos)
    {
      tf2::Transform T; setIdentity(T);
      T.setOrigin(robot_box_pos);
      boxes.push_back(makeBoxFromTF(T, robot_box_size));
    }

    // (3) lidar blind (front/rear) axis-aligned
    {
      tf2::Transform T; setIdentity(T);
      T.setOrigin(lidar_place_front);
      boxes.push_back(makeBoxFromTF(T, lidar_blind_box));
      setIdentity(T);
      T.setOrigin(lidar_place_rear);
      boxes.push_back(makeBoxFromTF(T, lidar_blind_box));
    }

    // (4) flippers (rotated around pitch; rear has yaw pi)
    {
      tf2::Vector3 pos_fl = { flipper_pos.x(),  flipper_pos.y(), flipper_pos.z() };
      tf2::Vector3 pos_fr = { flipper_pos.x(), -flipper_pos.y(), flipper_pos.z() };
      tf2::Vector3 pos_rl = {-flipper_pos.x(),  flipper_pos.y(), flipper_pos.z() };
      tf2::Vector3 pos_rr = {-flipper_pos.x(), -flipper_pos.y(), flipper_pos.z() };

      struct F { tf2::Vector3 pos; double pitch; double yaw; };
      std::vector<F> fs = {
        {pos_fl, fl.position[0], 0.0},
        {pos_fr, fl.position[1], 0.0},
        {pos_rl, fl.position[2], M_PI},
        {pos_rr, fl.position[3], M_PI},
      };

      for (const auto& f : fs){
        tf2::Quaternion q;
        q.setRPY(0.0, f.pitch, f.yaw);
        tf2::Transform T;
        T.setRotation(q);

        // box center = pos + R * joint_to_box_center
        tf2::Vector3 c = f.pos + tf2::Matrix3x3(q) * flipper_joint_to_box_center;
        T.setOrigin(c);

        boxes.push_back(makeBoxFromTF(T, flipper_box_size));
      }
    }

    // (5) arm links: forward-kinematics accumulation (あなたの実装の構造を維持)
    {
      std::vector<std::tuple<tf2::Vector3, tf2::Vector3, tf2::Vector3, tf2::Vector3>> arm_links = {
        {yaw_link_pos,      yaw_link_size,      tf2::Vector3(0,0, ar.position[0]), yaw_link_offset},
        {first_link_joint,  first_link_size,    tf2::Vector3(0, ar.position[1],0), first_link_offset},
        {second_link_joint, second_link_size,   tf2::Vector3(0,-ar.position[2],0), second_link_offset},
        {third_link_joint,  third_link_size,    tf2::Vector3(ar.position[3],0,0),  third_link_offset},
        {hand_pitch_joint,  hand_pitch_size,    tf2::Vector3(0, ar.position[4],0), hand_pitch_offset},
        {hand_roll_joint,   hand_roll_size,     tf2::Vector3(ar.position[5],0,0),  hand_roll_offset},
      };

      tf2::Transform Tcur; setIdentity(Tcur);

      for (const auto& [joint_pos, joint_size, joint_rpy, joint_offset] : arm_links){
        tf2::Quaternion q;
        q.setRPY(joint_rpy.x(), joint_rpy.y(), joint_rpy.z());

        tf2::Transform Tjoint;
        Tjoint.setOrigin(joint_pos);
        Tjoint.setRotation(q);

        Tcur = Tcur * Tjoint;

        // box center = current_origin + current_basis * offset
        tf2::Transform Tbox = Tcur;
        Tbox.setOrigin(Tcur.getOrigin() + Tcur.getBasis() * joint_offset);

        boxes.push_back(makeBoxFromTF(Tbox, joint_size));
      }
    }

    // ---- GPU filter ----
    std::vector<float> ox, oy, oz;
    bool ok = gpu_filter_points_xyz_remove_inside_boxes(
        hx.data(), hy.data(), hz.data(), n,
        boxes.data(), (int)boxes.size(),
        ox, oy, oz);

    if (!ok){
      NODELET_WARN_THROTTLE(1.0, "GPU filter failed; passthrough");
      pub_.publish(*input_cloud);
      return;
    }

    // ---- build output PointCloud2 (XYZ only) ----
    sensor_msgs::PointCloud2 out;
    out.header = input_cloud->header;
    out.height = 1;
    out.width  = (uint32_t)ox.size();
    out.is_bigendian = input_cloud->is_bigendian;
    out.is_dense = false;

    out.fields.resize(3);
    out.fields[0].name = "x"; out.fields[0].offset = 0;  out.fields[0].datatype = sensor_msgs::PointField::FLOAT32; out.fields[0].count = 1;
    out.fields[1].name = "y"; out.fields[1].offset = 4;  out.fields[1].datatype = sensor_msgs::PointField::FLOAT32; out.fields[1].count = 1;
    out.fields[2].name = "z"; out.fields[2].offset = 8;  out.fields[2].datatype = sensor_msgs::PointField::FLOAT32; out.fields[2].count = 1;

    out.point_step = 12;
    out.row_step   = out.point_step * out.width;
    out.data.resize((size_t)out.row_step);

    for (size_t i=0;i<ox.size();++i){
      uint8_t* p = out.data.data() + i * out.point_step;
      std::memcpy(p + 0, &ox[i], sizeof(float));
      std::memcpy(p + 4, &oy[i], sizeof(float));
      std::memcpy(p + 8, &oz[i], sizeof(float));
    }

    pub_.publish(out);
  }
};

} // namespace pc2_filter_gpu

PLUGINLIB_EXPORT_CLASS(pc2_filter_gpu::self_filter_gpu, nodelet::Nodelet);
