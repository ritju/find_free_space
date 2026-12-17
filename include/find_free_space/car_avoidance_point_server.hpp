#ifndef FIND_FREE_SPACE__CAR_AVOIDANCE_POINT_SERVER_HPP_
#define FIND_FREE_SPACE__CAR_AVOIDANCE_POINT_SERVER_HPP_

#include <chrono>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "capella_ros_msg/action/find_car_avoidance_point.hpp"
#include "capella_ros_msg/srv/is_car_passable.hpp"
#include "garage_utils_msgs/msg/road_model_array.hpp"
#include "garage_road_model/road_model_query.hpp"
#include "garage_utils_msgs/msg/polygons.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "geometry_msgs/msg/pose_array.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "geometry_msgs/msg/quaternion.hpp"
#include "nav2_costmap_2d/costmap_2d.hpp"
#include "nav2_msgs/msg/costmap.hpp"
#include "rcl_interfaces/srv/get_parameters.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "tf2_ros/buffer.h"
#include "tf2_ros/transform_listener.h"
#include "visualization_msgs/msg/marker.hpp"

namespace find_free_space
{

using Vec2 = Eigen::Vector2d;
using Ring = std::vector<Vec2>;

// Shared by the search, server and candidate checks.
geometry_msgs::msg::Quaternion yawToQuaternion(double yaw);
bool pointInPolygon(const Vec2 & point, const Ring & vertices);
double angleDiff(double a, double b);
double addAngles(double current_angle, double rotation_angle);
Ring convexHull(Ring points);

class CarAvoidancePointServer : public rclcpp::Node
{
public:
  using FindCarAvoidancePoint = capella_ros_msg::action::FindCarAvoidancePoint;
  using GoalHandle = rclcpp_action::ServerGoalHandle<FindCarAvoidancePoint>;
  using IsCarPassable = capella_ros_msg::srv::IsCarPassable;
  using PoseStamped = geometry_msgs::msg::PoseStamped;

  CarAvoidancePointServer();

private:
  using GetParameters = rcl_interfaces::srv::GetParameters;

  struct WeltMotionLimits
  {
    double width_extend;
    double move_predict_near;
    double move_predict_far;
    double linear_velocity_near;
    double linear_velocity_far;
    double angle_tolerance;
  };

  struct MapView
  {
    const uint8_t * data{nullptr};
    double origin_x{0.0};
    double origin_y{0.0};
    double resolution{0.0};
    int width{0};
    int height{0};

    uint8_t at(int x, int y) const
    {
      return data[static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x)];
    }
  };

  enum class FootprintCheck {Free, Collision, OutsideMap};

  // Nav2 的边线检查直接读取任务内的同一帧代价地图。
  class FootprintCostmap final : private nav2_costmap_2d::Costmap2D
  {
  public:
    explicit FootprintCostmap(nav2_msgs::msg::Costmap::ConstSharedPtr snapshot);
    ~FootprintCostmap() override;
    FootprintCostmap(const FootprintCostmap &) = delete;
    FootprintCostmap & operator=(const FootprintCostmap &) = delete;

    double footprintCostAtPose(
      double x, double y, double yaw, const std::vector<geometry_msgs::msg::Point> & footprint);

  private:
    nav2_msgs::msg::Costmap::ConstSharedPtr snapshot_;
  };

  // 一次 action 请求内固定不变的输入
  struct Task
  {
    std::shared_ptr<const FindCarAvoidancePoint::Goal> goal;
    std::shared_ptr<GoalHandle> handle;
    PoseStamped robot_pose;
    Ring vertices;
    Ring local_footprint;
    WeltMotionLimits welt;
    // 任务开始时的道路模型
    std::optional<garage_road_model::RoadModelData> road_model;
  };

  struct SearchContext
  {
    nav2_msgs::msg::Costmap::ConstSharedPtr costmap;
    std::unique_ptr<FootprintCostmap> footprint_costmap;
    std::chrono::duration<double> passability_wait_remaining{0.0};
    MapView map;
    nav2_msgs::msg::Costmap::ConstSharedPtr local_costmap;
    std::optional<MapView> local_map;
    Vec2 local_from_map_offset{0.0, 0.0};
    double local_from_map_yaw{0.0};
    Vec2 robot;
    double robot_yaw{0.0};
    Vec2 car;
    std::shared_ptr<garage_road_model::RoadModelQuery> query;
    garage_road_model::SideId side{garage_road_model::SideId::A};
    double foot_s{0.0};
    std::optional<double> far_foot_s;
    // +1 沿弧长增大的方向远离来车，-1 沿弧长减小。决定搜索带沿侧边往哪边展开。
    double away_sign{1.0};
    Ring side_line;
    Ring channel;
    bool collision_marker_published{false};
  };

  // car_avoidance_point_server.cpp
  void initParams();
  using Deadline = std::chrono::steady_clock::time_point;
  bool loadWeltParameters(Task & task, Deadline deadline);
  void footprintCallback(const geometry_msgs::msg::PolygonStamped::ConstSharedPtr msg, uint64_t generation);
  Ring snapshotFootprint();
  void globalCostmapCallback(const nav2_msgs::msg::Costmap::ConstSharedPtr msg, uint64_t generation);
  void specialTerrainCallback(const garage_utils_msgs::msg::Polygons::ConstSharedPtr msg, uint64_t generation);
  void vehicleStopPointsCallback(const geometry_msgs::msg::PoseArray::ConstSharedPtr msg, uint64_t generation);
  void roadModelsCallback(const garage_utils_msgs::msg::RoadModelArray::ConstSharedPtr msg, uint64_t generation);
  std::optional<garage_road_model::RoadModelData> matchRoadModel(
    int source_index, const std::vector<garage_road_model::RoadModelData> & models,
    std::string & reason) const;
  void startTaskSubscriptions();
  void stopTaskSubscriptions();
  bool waitForGlobalCostmap(Deadline deadline, const std::shared_ptr<GoalHandle> & handle);
  bool snapshotCostmap(SearchContext & ctx);
  static std::optional<MapView> makeMapView(const nav2_msgs::msg::Costmap::ConstSharedPtr & costmap);
  void waitForSpecialTerrain(Deadline deadline, const std::shared_ptr<GoalHandle> & handle);
  std::optional<PoseStamped> getFreshRobotPose(const std::shared_ptr<GoalHandle> & handle);
  void execute(const std::shared_ptr<GoalHandle> goal_handle);
  void runTask(const std::shared_ptr<GoalHandle> & goal_handle);
  void publishDebugMarkers(
    const Vec2 & robot, const Vec2 & car, const Ring & side_line,
    const Ring * search_band = nullptr, const PoseStamped * avoidance_point = nullptr);
  void publishAllPassagesMarker(const std::vector<geometry_msgs::msg::Polygon> & polygons);
  void publishCollisionMarker(SearchContext & ctx, const Ring & footprint);

  // avoidance_search.cpp
  std::optional<SearchContext> selectAvoidanceFoot(const Task & task);
  bool selectFarFoot(SearchContext & ctx);
  bool normalAtFoot(SearchContext & ctx);
  std::optional<PoseStamped> findAvoidancePoint(
    const Task & task, SearchContext & ctx, bool include_current_position);
  std::optional<PoseStamped> findExternalPoint(const Task & task, SearchContext & ctx);

  enum class CandidateKind {Standard, CurrentPosition, ExternalOutside};
  bool validateCandidate(
    const Task & task, SearchContext & ctx, const PoseStamped & candidate,
    CandidateKind kind);
  bool carCanPassAt(const Task & task, SearchContext & ctx, const PoseStamped & candidate);
  bool isPointInSpecialTerrain(double x, double y) const;
  bool isFootprintInSpecialTerrain(const Ring & local_footprint, double x, double y, double yaw) const;
  FootprintCheck checkPolygonCells(
    const MapView & map, const Ring & polygon, bool require_full_coverage) const;
  FootprintCheck checkPolygonInCostmaps(const SearchContext & ctx, const Ring & polygon) const;
  bool checkFootprintAtPose(SearchContext & ctx, const Ring & local_footprint, double x, double y, double yaw);
  bool checkRotationSweep(const Task & task, SearchContext & ctx, double target_yaw, double radius);
  bool checkFootprintSweep(const Task & task, SearchContext & ctx, const Vec2 & target);
  enum class PassabilityResult {Passable, Blocked, Unavailable};
  PassabilityResult checkAvoidance(
    const IsCarPassable::Request::SharedPtr & request, const Task & task,
    std::chrono::duration<double> remaining);

  // 参数
  std::string topic_name_global_costmap_;
  std::string topic_name_footprint_;
  double search_radius_min_{3.0};
  double search_radius_max_{4.0};
  double search_radius_extra_dis_{2.5};
  double search_point_interval_{0.15};
  double outside_min_{0.0};
  double outside_max_{0.5};
  double check_service_max_time_{2.5};
  bool show_global_costmap_raw_cv2_{false};
  bool show_global_costmap_raw_colored_cv2_{false};
  double external_point_max_distance_{8.0};
  double max_robot_pose_age_{1.0};
  double robot_pose_wait_timeout_{1.5};
  bool car_avoidance_demonstration_{false};

  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_car_pose_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_robot_pose_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_avoidance_side_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_searching_rect_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_parking_point_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_selected_parking_point_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_special_terrain_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_all_passages_publisher_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr marker_collision_footprint_publisher_;

  rclcpp::CallbackGroup::SharedPtr action_cb_group_;
  rclcpp::CallbackGroup::SharedPtr costmap_cb_group_;
  rclcpp::CallbackGroup::SharedPtr service_cb_group_;
  rclcpp::CallbackGroup::SharedPtr footprint_cb_group_;

  rclcpp::Subscription<geometry_msgs::msg::PolygonStamped>::SharedPtr footprint_sub_;
  rclcpp::Subscription<nav2_msgs::msg::Costmap>::SharedPtr global_costmap_sub_;
  rclcpp::Subscription<nav2_msgs::msg::Costmap>::SharedPtr local_costmap_sub_;
  rclcpp::Subscription<garage_utils_msgs::msg::Polygons>::SharedPtr special_terrain_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseArray>::SharedPtr vehicle_stop_points_sub_;
  rclcpp::Subscription<garage_utils_msgs::msg::RoadModelArray>::SharedPtr road_models_sub_;
  rclcpp_action::Server<FindCarAvoidancePoint>::SharedPtr action_server_;
  rclcpp::Client<IsCarPassable>::SharedPtr check_avoidance_service_;
  rclcpp::Client<GetParameters>::SharedPtr welt_parameters_client_;
  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  // 订阅回调与 action 线程共享的数据
  mutable std::mutex data_mutex_;
  uint64_t subscription_generation_{0};
  geometry_msgs::msg::PolygonStamped::ConstSharedPtr footprint_msg_;
  nav2_msgs::msg::Costmap::ConstSharedPtr global_costmap_;
  nav2_msgs::msg::Costmap::ConstSharedPtr local_costmap_;
  std::shared_ptr<const std::vector<geometry_msgs::msg::Polygon>> special_terrain_polygons_;
  geometry_msgs::msg::PoseArray::ConstSharedPtr vehicle_avoidance_stop_points_;
  std::vector<garage_road_model::RoadModelData> cached_road_models_;

  std::mutex execute_mutex_;
};

}  // namespace find_free_space

#endif  // FIND_FREE_SPACE__CAR_AVOIDANCE_POINT_SERVER_HPP_
