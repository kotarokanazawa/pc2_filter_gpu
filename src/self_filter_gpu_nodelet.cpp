#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <ros/ros.h>

#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/JointState.h>
#include <visualization_msgs/MarkerArray.h>

#include <tf2/LinearMath/Vector3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Transform.h>

#include <mutex>
#include <tuple>
#include <vector>
#include <string>
#include <deque>
#include <cstring>
#include <algorithm>
#include <utility>

#include <XmlRpcValue.h>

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
    pnh.param<bool>("publish_marker_array", publish_marker_array_, false);
    pnh.param<std::string>("marker_topic", marker_topic_, std::string("self_filter_marker_array"));
    pnh.param<std::string>("marker_frame_id", marker_frame_id_, std::string(""));
    pnh.param("joint_history_size", joint_history_size_, 200);
    pnh.param("joint_lookup_tolerance_sec", joint_lookup_tolerance_sec_, 0.1);
    pnh.param("joint_trailing_window_sec", joint_trailing_window_sec_, 0.1);

    sub_ = pnh.subscribe(input_topic_, 1, &self_filter_gpu::Cloud_Callback, this);
    pub_ = pnh.advertise<sensor_msgs::PointCloud2>(output_topic_, 1);
    sub_joint_ = pnh.subscribe(joint_topic_, 1, &self_filter_gpu::Jointstates_Callback, this);
    if (publish_marker_array_) {
      marker_pub_ = pnh.advertise<visualization_msgs::MarkerArray>(marker_topic_, 1, true);
    }

    loadParameters(pnh);

    flipper_joints_.name = {"joint_left_front","joint_right_front","joint_left_rear","joint_right_rear"};
    flipper_joints_.position.assign(4, 0.0);

    arm_joints_.name = {"yaw_joint","first_link_joint","second_link_joint","third_link_joint","hand_pitch","hand_roll"};
    arm_joints_.position.assign(6, 0.0);

    NODELET_INFO("self_filter_gpu initialized");
  }

private:
  // ---- parameters (あなたの値をそのまま) ----
  tf2::Vector3 body_size_ = {0.614, 0.435, 0.164};

  tf2::Vector3 robot_box_size = {0.614, 0.435, 0.5};
  tf2::Vector3 robot_box_pos  = {0.0, 0.0, 0.2};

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
  tf2::Vector3 second_link_size={0.4,0.2,0.2};
  tf2::Vector3 third_link_size={0.4,0.12,0.12};
  tf2::Vector3 hand_pitch_size={0.15,0.15,0.15};
  tf2::Vector3 hand_roll_size={0.2,0.4,0.4};

  tf2::Vector3 yaw_link_offset={0.0,0.0,0.0};
  tf2::Vector3 first_link_offset={-0.25,0.0,0.0};
  tf2::Vector3 second_link_offset={0.02,0.0,0.08};
  tf2::Vector3 third_link_offset={0.2,0.0,0.0};
  tf2::Vector3 hand_pitch_offset={0.0,0.0,0.0};
  tf2::Vector3 hand_roll_offset={0.0,0.0,0.1};

  tf2::Vector3 lidar_place_front={0.290254,0,0.11171};
  tf2::Vector3 lidar_place_rear={-0.290254,0,0.11171};
  tf2::Vector3 lidar_blind_box={0.5,0.3,0.3};

  // ---- state ----
  struct JointSnapshot
  {
    ros::Time stamp;
    sensor_msgs::JointState flipper;
    sensor_msgs::JointState arm;
  };
  sensor_msgs::JointState flipper_joints_, arm_joints_;
  std::deque<JointSnapshot> joint_history_;
  std::mutex mtx_;
  int joint_history_size_{200};
  double joint_lookup_tolerance_sec_{0.1};
  double joint_trailing_window_sec_{0.1};

  // ---- ROS ----
  std::string input_topic_, output_topic_, joint_topic_;
  std::string marker_topic_, marker_frame_id_;
  ros::Subscriber sub_, sub_joint_;
  ros::Publisher pub_;
  ros::Publisher marker_pub_;
  bool publish_marker_array_{false};

  struct BoxSpec
  {
    tf2::Transform pose;
    tf2::Vector3 size;
    std::string ns;
    int id;
    std_msgs::ColorRGBA color;
  };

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

  static std_msgs::ColorRGBA makeColor(float r, float g, float b, float a)
  {
    std_msgs::ColorRGBA color;
    color.r = r;
    color.g = g;
    color.b = b;
    color.a = a;
    return color;
  }

  static bool loadVector3Param(const ros::NodeHandle& nh, const std::string& name, tf2::Vector3& value)
  {
    XmlRpc::XmlRpcValue param;
    if (!nh.getParam(name, param)) {
      return false;
    }
    if (param.getType() != XmlRpc::XmlRpcValue::TypeArray || param.size() != 3) {
      ROS_WARN_STREAM("Parameter '" << nh.resolveName(name) << "' must be an array with 3 elements");
      return false;
    }

    double xyz[3];
    for (int i = 0; i < 3; ++i) {
      if (param[i].getType() == XmlRpc::XmlRpcValue::TypeInt) {
        xyz[i] = static_cast<int>(param[i]);
      } else if (param[i].getType() == XmlRpc::XmlRpcValue::TypeDouble) {
        xyz[i] = static_cast<double>(param[i]);
      } else {
        ROS_WARN_STREAM("Parameter '" << nh.resolveName(name) << "' contains a non-numeric value at index " << i);
        return false;
      }
    }

    value.setValue(xyz[0], xyz[1], xyz[2]);
    return true;
  }

  void loadParameters(const ros::NodeHandle& pnh)
  {
    loadVector3Param(pnh, "body_size", body_size_);
    loadVector3Param(pnh, "robot_box_size", robot_box_size);
    loadVector3Param(pnh, "robot_box_pos", robot_box_pos);
    loadVector3Param(pnh, "flipper_pos", flipper_pos);
    loadVector3Param(pnh, "flipper_box_size", flipper_box_size);
    loadVector3Param(pnh, "flipper_joint_to_box_center", flipper_joint_to_box_center);

    loadVector3Param(pnh, "yaw_link_pos", yaw_link_pos);
    loadVector3Param(pnh, "first_link_joint", first_link_joint);
    loadVector3Param(pnh, "second_link_joint", second_link_joint);
    loadVector3Param(pnh, "third_link_joint", third_link_joint);
    loadVector3Param(pnh, "hand_pitch_joint", hand_pitch_joint);
    loadVector3Param(pnh, "hand_roll_joint", hand_roll_joint);

    loadVector3Param(pnh, "yaw_link_size", yaw_link_size);
    loadVector3Param(pnh, "first_link_size", first_link_size);
    loadVector3Param(pnh, "second_link_size", second_link_size);
    loadVector3Param(pnh, "third_link_size", third_link_size);
    loadVector3Param(pnh, "hand_pitch_size", hand_pitch_size);
    loadVector3Param(pnh, "hand_roll_size", hand_roll_size);

    loadVector3Param(pnh, "yaw_link_offset", yaw_link_offset);
    loadVector3Param(pnh, "first_link_offset", first_link_offset);
    loadVector3Param(pnh, "second_link_offset", second_link_offset);
    loadVector3Param(pnh, "third_link_offset", third_link_offset);
    loadVector3Param(pnh, "hand_pitch_offset", hand_pitch_offset);
    loadVector3Param(pnh, "hand_roll_offset", hand_roll_offset);

    loadVector3Param(pnh, "lidar_place_front", lidar_place_front);
    loadVector3Param(pnh, "lidar_place_rear", lidar_place_rear);
    loadVector3Param(pnh, "lidar_blind_box", lidar_blind_box);
  }

  static visualization_msgs::Marker makeMarkerFromBoxSpec(
      const BoxSpec& spec,
      const std::string& frame_id,
      const ros::Time& stamp)
  {
    visualization_msgs::Marker marker;
    marker.header.frame_id = frame_id;
    marker.header.stamp = stamp;
    marker.ns = spec.ns;
    marker.id = spec.id;
    marker.type = visualization_msgs::Marker::CUBE;
    marker.action = visualization_msgs::Marker::ADD;
    marker.pose.position.x = spec.pose.getOrigin().x();
    marker.pose.position.y = spec.pose.getOrigin().y();
    marker.pose.position.z = spec.pose.getOrigin().z();
    const tf2::Quaternion q = spec.pose.getRotation();
    marker.pose.orientation.x = q.x();
    marker.pose.orientation.y = q.y();
    marker.pose.orientation.z = q.z();
    marker.pose.orientation.w = q.w();
    marker.scale.x = spec.size.x();
    marker.scale.y = spec.size.y();
    marker.scale.z = spec.size.z();
    marker.color = spec.color;
    marker.lifetime = ros::Duration(0.0);
    return marker;
  }

  void publishMarkers(const std::vector<BoxSpec>& specs, const std::string& frame_id, const ros::Time& stamp)
  {
    if (!publish_marker_array_ || !marker_pub_) {
      return;
    }

    visualization_msgs::MarkerArray marker_array;

    visualization_msgs::Marker delete_all;
    delete_all.header.frame_id = frame_id;
    delete_all.header.stamp = stamp;
    delete_all.action = visualization_msgs::Marker::DELETEALL;
    marker_array.markers.push_back(delete_all);

    for (const auto& spec : specs) {
      marker_array.markers.push_back(makeMarkerFromBoxSpec(spec, frame_id, stamp));
    }

    marker_pub_.publish(marker_array);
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

    JointSnapshot snapshot;
    snapshot.stamp = ros::Time::now();
    snapshot.flipper = flipper_joints_;
    snapshot.arm = arm_joints_;
    joint_history_.push_back(std::move(snapshot));

    while (static_cast<int>(joint_history_.size()) > std::max(1, joint_history_size_)) {
      joint_history_.pop_front();
    }
  }

  std::vector<JointSnapshot> getJointWindowForStamp(const ros::Time& stamp)
  {
    std::lock_guard<std::mutex> lk(mtx_);

    std::vector<JointSnapshot> snapshots;
    snapshots.reserve(joint_history_.size() + 1);

    if (joint_history_.empty() || stamp.isZero()) {
      snapshots.push_back({stamp, flipper_joints_, arm_joints_});
      return snapshots;
    }

    auto best_it = joint_history_.end();
    ros::Duration best_diff = ros::DURATION_MAX;
    const ros::Time window_begin = stamp - ros::Duration(joint_trailing_window_sec_);
    for (auto it = joint_history_.begin(); it != joint_history_.end(); ++it) {
      if (it->stamp.isZero()) {
        continue;
      }
      if (it->stamp <= stamp && it->stamp >= window_begin) {
        snapshots.push_back(*it);
      }
      const ros::Duration diff = (it->stamp > stamp) ? (it->stamp - stamp) : (stamp - it->stamp);
      if (diff < best_diff) {
        best_diff = diff;
        best_it = it;
      }
    }

    if (best_it == joint_history_.end()) {
      if (snapshots.empty()) {
        snapshots.push_back({stamp, flipper_joints_, arm_joints_});
      }
      return snapshots;
    }

    if (best_diff > ros::Duration(joint_lookup_tolerance_sec_)) {
      NODELET_WARN_THROTTLE(
          1.0,
          "Joint state is %.4f s away from cloud stamp; using nearest sample anyway",
          best_diff.toSec());
    }

    if (snapshots.empty() || snapshots.back().stamp != best_it->stamp) {
      snapshots.push_back(*best_it);
    }
    return snapshots;
  }

  void appendDynamicBoxes(
      const sensor_msgs::JointState& fl,
      const sensor_msgs::JointState& ar,
      int sample_index,
      std::vector<BoxSpec>& specs) const
  {
    const int flipper_id_offset = sample_index * 100;
    const int arm_id_offset = sample_index * 100 + 50;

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

    int marker_id = 0;
    for (const auto& f : fs){
      tf2::Quaternion q;
      q.setRPY(0.0, f.pitch, f.yaw);
      tf2::Transform T;
      T.setRotation(q);

      tf2::Vector3 c = f.pos + tf2::Matrix3x3(q) * flipper_joint_to_box_center;
      T.setOrigin(c);

      specs.push_back({T, flipper_box_size, "flipper", flipper_id_offset + marker_id++, makeColor(1.0f, 0.1f, 0.1f, 0.25f)});
    }

    std::vector<std::tuple<tf2::Vector3, tf2::Vector3, tf2::Vector3, tf2::Vector3>> arm_links = {
      {yaw_link_pos,      yaw_link_size,      tf2::Vector3(0,0, ar.position[0]), yaw_link_offset},
      {first_link_joint,  first_link_size,    tf2::Vector3(0, ar.position[1],0), first_link_offset},
      {second_link_joint, second_link_size,   tf2::Vector3(0,-ar.position[2],0), second_link_offset},
      {third_link_joint,  third_link_size,    tf2::Vector3(ar.position[3],0,0),  third_link_offset},
      {hand_pitch_joint,  hand_pitch_size,    tf2::Vector3(0, ar.position[4],0), hand_pitch_offset},
      {hand_roll_joint,   hand_roll_size,     tf2::Vector3(ar.position[5],0,0),  hand_roll_offset},
    };

    tf2::Transform Tcur; setIdentity(Tcur);
    marker_id = 0;

    for (const auto& arm_link : arm_links){
      const tf2::Vector3& joint_pos = std::get<0>(arm_link);
      const tf2::Vector3& joint_size = std::get<1>(arm_link);
      const tf2::Vector3& joint_rpy = std::get<2>(arm_link);
      const tf2::Vector3& joint_offset = std::get<3>(arm_link);
      tf2::Quaternion q;
      q.setRPY(joint_rpy.x(), joint_rpy.y(), joint_rpy.z());

      tf2::Transform Tjoint;
      Tjoint.setOrigin(joint_pos);
      Tjoint.setRotation(q);

      Tcur = Tcur * Tjoint;

      tf2::Transform Tbox = Tcur;
      Tbox.setOrigin(Tcur.getOrigin() + Tcur.getBasis() * joint_offset);

      specs.push_back({Tbox, joint_size, "arm", arm_id_offset + marker_id++, makeColor(0.8f, 0.0f, 0.8f, 0.25f)});
    }
  }

  void Cloud_Callback(const sensor_msgs::PointCloud2::ConstPtr& input_cloud)
  {
    const ros::Time cloud_received_stamp = ros::Time::now();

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
    const std::vector<JointSnapshot> joint_window = getJointWindowForStamp(cloud_received_stamp);

    std::vector<BoxSpec> specs;
    specs.reserve(4 + joint_window.size() * 10);

    // (1) body (center at base_link origin, axis-aligned)
    {
      tf2::Transform T; setIdentity(T);
      specs.push_back({T, body_size_, "body", 0, makeColor(0.1f, 0.7f, 0.9f, 0.25f)});
    }

    // (2) robot box (axis-aligned, offset pos)
    {
      tf2::Transform T; setIdentity(T);
      T.setOrigin(robot_box_pos);
      specs.push_back({T, robot_box_size, "body", 1, makeColor(0.0f, 0.8f, 0.2f, 0.2f)});
    }

    // (3) lidar blind (front/rear) axis-aligned
    {
      tf2::Transform T; setIdentity(T);
      T.setOrigin(lidar_place_front);
      specs.push_back({T, lidar_blind_box, "lidar_blind", 0, makeColor(1.0f, 0.5f, 0.0f, 0.18f)});
      setIdentity(T);
      T.setOrigin(lidar_place_rear);
      specs.push_back({T, lidar_blind_box, "lidar_blind", 1, makeColor(1.0f, 0.5f, 0.0f, 0.18f)});
    }

    for (size_t i = 0; i < joint_window.size(); ++i) {
      appendDynamicBoxes(joint_window[i].flipper, joint_window[i].arm, static_cast<int>(i), specs);
    }

    std::vector<GpuBox> boxes;
    boxes.reserve(specs.size());
    for (const auto& spec : specs) {
      boxes.push_back(makeBoxFromTF(spec.pose, spec.size));
    }

    const std::string marker_frame = marker_frame_id_.empty() ? input_cloud->header.frame_id : marker_frame_id_;
    publishMarkers(specs, marker_frame, input_cloud->header.stamp);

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
