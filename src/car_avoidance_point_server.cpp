#include "find_free_space/car_avoidance_point_server.hpp"
#include "find_free_space/visualization.hpp"
#include "garage_road_model/polygon_processor.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include "rcl_interfaces/msg/parameter_type.hpp"
#include "tf2/exceptions.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"
#include "tf2/utils.h"

namespace find_free_space
{

namespace
{

double radToDeg(double radians)
{
  return radians * (180.0 / M_PI);
}

std::string formatRing(const Ring & ring)
{
  std::ostringstream out;
  out.setf(std::ios::fixed);
  out.precision(3);
  for (size_t i = 0; i < ring.size(); ++i) {
    out << (i == 0 ? "" : ", ") << "(" << ring[i].x() << ", " << ring[i].y() << ")";
  }
  return out.str();
}

}  // namespace

CarAvoidancePointServer::CarAvoidancePointServer()
: rclcpp::Node("find_free_space_action_server")
{
  RCLCPP_INFO(get_logger(), "find_free_space_action_server started.");
  initParams();

  const auto marker_qos = rclcpp::QoS(1).transient_local();
  marker_car_pose_publisher_ = create_publisher<visualization_msgs::msg::Marker>("marker_car_pose", marker_qos);
  marker_robot_pose_publisher_ = create_publisher<visualization_msgs::msg::Marker>("marker_robot_pose", marker_qos);
  marker_avoidance_side_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_avoidance_side", marker_qos);
  marker_searching_rect_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_searching_rect", marker_qos);
  marker_parking_point_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_parking_point", marker_qos);
  marker_selected_parking_point_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_selected_parking_point", marker_qos);
  marker_special_terrain_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_special_terrain", marker_qos);
  marker_all_passages_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_all_passages", marker_qos);
  marker_collision_footprint_publisher_ =
    create_publisher<visualization_msgs::msg::Marker>("marker_collision_footprint", marker_qos);

  action_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  costmap_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  service_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  footprint_cb_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  rcl_action_server_options_t action_options = rcl_action_server_get_default_options();
  action_options.feedback_topic_qos.depth = 1;
  action_options.feedback_topic_qos.durability = RMW_QOS_POLICY_DURABILITY_TRANSIENT_LOCAL;
  action_server_ = rclcpp_action::create_server<FindCarAvoidancePoint>(
    this, "/find_car_avoidance_point_action",
    [](const rclcpp_action::GoalUUID &, std::shared_ptr<const FindCarAvoidancePoint::Goal>) {
      return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
    },
    [](const std::shared_ptr<GoalHandle>) {
      return rclcpp_action::CancelResponse::ACCEPT;
    },
    [this](const std::shared_ptr<GoalHandle> goal_handle) {
      auto self = std::static_pointer_cast<CarAvoidancePointServer>(shared_from_this());
      std::thread{[self, goal_handle]() {self->execute(goal_handle);}}.detach();
    },
    action_options, action_cb_group_);

  check_avoidance_service_ = create_client<IsCarPassable>(
    "/check_car_passable", rmw_qos_profile_services_default, service_cb_group_);
  welt_parameters_client_ = create_client<GetParameters>("/welt_model_node/get_parameters");
}

void CarAvoidancePointServer::initParams()
{
  // 找点和通行服务使用同一个 Compose 环境变量。
  const char * demo_env = std::getenv("CAR_AVOIDANCE_DEMONSTRATION");
  std::string demo_value = demo_env ? demo_env : "";
  std::transform(demo_value.begin(), demo_value.end(), demo_value.begin(),
    [](unsigned char c) {return static_cast<char>(std::tolower(c));});
  const bool demo_enabled =
    demo_value == "on" || demo_value == "true" || demo_value == "1" || demo_value == "yes";
  car_avoidance_demonstration_ = declare_parameter("car_avoidance_demonstration", demo_enabled);
  topic_name_global_costmap_ = declare_parameter<std::string>("topic_name_global_costmap", "");
  topic_name_footprint_ = declare_parameter<std::string>("topic_name_footprint", "");
  search_radius_min_ = declare_parameter("search_radius_min", 3.0);
  search_radius_max_ = declare_parameter("search_radius_max", 4.0);
  search_radius_extra_dis_ = declare_parameter("search_radius_extra_dis", 2.5);
  search_point_interval_ = declare_parameter("search_point_interval", 0.15);
  outside_min_ = declare_parameter("outside_min", 0.0);
  outside_max_ = declare_parameter("outside_max", 0.5);
  check_service_max_time_ = declare_parameter("check_service_max_time", 2.5);
  show_global_costmap_raw_cv2_ = declare_parameter("show_global_costmap_raw_cv2", false);
  show_global_costmap_raw_colored_cv2_ = declare_parameter("show_global_costmap_raw_colored_cv2", false);
  external_point_max_distance_ = declare_parameter("external_point_max_distance", 8.0);
  max_robot_pose_age_ = declare_parameter("max_robot_pose_age", 1.0);
  robot_pose_wait_timeout_ = declare_parameter("robot_pose_wait_timeout", 1.5);

  RCLCPP_INFO(get_logger(), "topic_name_global_costmap: %s", topic_name_global_costmap_.c_str());
  RCLCPP_INFO(get_logger(), "topic_name_footprint: %s", topic_name_footprint_.c_str());
  RCLCPP_INFO(get_logger(), "search_radius_min: %f", search_radius_min_);
  RCLCPP_INFO(get_logger(), "search_radius_max: %f", search_radius_max_);
  RCLCPP_INFO(get_logger(), "search_radius_extra_dis: %f", search_radius_extra_dis_);
  RCLCPP_INFO(get_logger(), "search_point_interval: %f", search_point_interval_);
  RCLCPP_INFO(get_logger(), "outside_min: %f", outside_min_);
  RCLCPP_INFO(get_logger(), "outside_max: %f", outside_max_);
  RCLCPP_INFO(get_logger(), "check_service_max_time: %f", check_service_max_time_);
  RCLCPP_INFO(get_logger(), "show_global_costmap_raw_cv2: %d", show_global_costmap_raw_cv2_);
  RCLCPP_INFO(get_logger(), "show_global_costmap_raw_colored_cv2: %d", show_global_costmap_raw_colored_cv2_);
  RCLCPP_INFO(get_logger(), "external_point_max_distance: %f", external_point_max_distance_);
  RCLCPP_INFO(get_logger(), "max_robot_pose_age: %f", max_robot_pose_age_);
  RCLCPP_INFO(get_logger(), "robot_pose_wait_timeout: %f", robot_pose_wait_timeout_);
}

bool CarAvoidancePointServer::loadWeltParameters(Task & task, Deadline deadline)
{
  // Welt 支持运行时调参，每轮找点读取一次，整轮使用同一组参数。
  auto waiting = [&]() {
      return rclcpp::ok() && !task.handle->is_canceling() &&
             std::chrono::steady_clock::now() < deadline;
    };
  while (waiting() && !welt_parameters_client_->wait_for_service(std::chrono::milliseconds(25))) {}
  if (!waiting()) {
    return false;
  }
  auto request = std::make_shared<GetParameters::Request>();
  request->names = {
    "width_extend", "move_predict_near", "move_predict_far",
    "linear_velocity_near", "linear_velocity_far", "angle_tolerance"};
  auto future = welt_parameters_client_->async_send_request(request);
  while (future.wait_for(std::chrono::milliseconds(25)) != std::future_status::ready) {
    if (!waiting()) {
      welt_parameters_client_->remove_pending_request(future);
      return false;
    }
  }
  const auto response = future.get();
  const auto & values = response->values;
  if (values.size() != request->names.size() ||
    !std::all_of(values.begin(), values.end(), [](const auto & value) {
    return value.type == rcl_interfaces::msg::ParameterType::PARAMETER_DOUBLE &&
           std::isfinite(value.double_value) && value.double_value >= 0.0;
  })) {
    return false;
  }
  task.welt = WeltMotionLimits{
    values[0].double_value, values[1].double_value, values[2].double_value,
    values[3].double_value, values[4].double_value, values[5].double_value};
  return true;
}

void CarAvoidancePointServer::footprintCallback(
  const geometry_msgs::msg::PolygonStamped::ConstSharedPtr msg, uint64_t generation)
{
  if (msg->polygon.points.size() >= 3) {
    std::lock_guard<std::mutex> lock(data_mutex_);
    if (generation != subscription_generation_) {return;}
    footprint_msg_ = msg;
  }
}

Ring CarAvoidancePointServer::snapshotFootprint()
{
  geometry_msgs::msg::PolygonStamped::ConstSharedPtr msg;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    msg = footprint_msg_;
  }
  if (!msg || (msg->header.stamp.sec == 0 && msg->header.stamp.nanosec == 0) ||
    std::abs((now() - rclcpp::Time(msg->header.stamp, get_clock()->get_clock_type())).seconds()) >
    max_robot_pose_age_)
  {
    return {};
  }
  geometry_msgs::msg::PolygonStamped footprint_in_base;
  try {
    footprint_in_base = msg->header.frame_id == "base_link" ? *msg :
      tf_buffer_->transform(*msg, "base_link", tf2::durationFromSec(0.15));
  } catch (const tf2::TransformException & e) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "等待 footprint 坐标变换: %s", e.what());
    return {};
  }
  Ring local;
  local.reserve(footprint_in_base.polygon.points.size());
  for (const auto & point : footprint_in_base.polygon.points) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y)) {
      return {};
    }
    local.emplace_back(point.x, point.y);
  }
  if (local.size() > 1 && (local.front() - local.back()).norm() < 1e-9) {
    local.pop_back();
  }
  if (convexHull(local).size() < 3) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 3000, "等待有效的机器人 footprint");
    return {};
  }
  RCLCPP_INFO(get_logger(), "机器人 footprint (base_link): [%s]", formatRing(local).c_str());
  return local;
}

void CarAvoidancePointServer::globalCostmapCallback(
  const nav2_msgs::msg::Costmap::ConstSharedPtr msg, uint64_t generation)
{
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    if (generation != subscription_generation_) {return;}
    global_costmap_ = msg;
  }
  if (!show_global_costmap_raw_colored_cv2_ && !show_global_costmap_raw_cv2_) {
    return;
  }
  const int width = static_cast<int>(msg->metadata.size_x);
  const int height = static_cast<int>(msg->metadata.size_y);
  const cv::Mat costmap_data(height, width, CV_8UC1, const_cast<uint8_t *>(msg->data.data()));
  RCLCPP_INFO_ONCE(get_logger(), "count0: %d", cv::countNonZero(costmap_data == 0));
  RCLCPP_INFO_ONCE(get_logger(), "count254: %d", cv::countNonZero(costmap_data == 254));
  RCLCPP_INFO_ONCE(get_logger(), "count255: %d", cv::countNonZero(costmap_data == 255));
  if (show_global_costmap_raw_colored_cv2_) {
    cv::Mat colored_map;
    cv::applyColorMap(costmap_data, colored_map, cv::COLORMAP_JET);
    cv::imshow("Global Costmap Raw Colored", colored_map);
  }
  if (show_global_costmap_raw_cv2_) {
    cv::imshow("Global Costmap Raw", costmap_data);
  }
  cv::waitKey(1);
}

void CarAvoidancePointServer::specialTerrainCallback(
  const garage_utils_msgs::msg::Polygons::ConstSharedPtr msg, uint64_t generation)
{
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    if (generation != subscription_generation_) {return;}
    special_terrain_polygons_ = std::make_shared<const std::vector<geometry_msgs::msg::Polygon>>(msg->polygons);
  }
  for (size_t idx = 0; idx < msg->polygons.size(); ++idx) {
    Ring ring;
    for (const auto & p : msg->polygons[idx].points) {
      ring.emplace_back(p.x, p.y);
    }
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 20000, "禁扫区[%zu]: %s", idx, formatRing(ring).c_str());
  }
  RCLCPP_INFO_ONCE(get_logger(), "收到禁扫区: %zu个区域", msg->polygons.size());

  marker_special_terrain_publisher_->publish(makePolygonOutline(
      now(), 10, 0.05F, 1.F, 0.F, 0.F, 0.5F, msg->polygons));
}

void CarAvoidancePointServer::vehicleStopPointsCallback(
  const geometry_msgs::msg::PoseArray::ConstSharedPtr msg, uint64_t generation)
{
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    if (generation != subscription_generation_) {return;}
    vehicle_avoidance_stop_points_ = msg;
  }
  RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "收到避车停车点: %zu个", msg->poses.size());
  if (!msg->poses.empty()) {
    const auto & orientation = msg->poses[0].orientation;
    const bool is_default_orientation =
      std::abs(orientation.x) < 1e-6 && std::abs(orientation.y) < 1e-6 &&
      std::abs(orientation.z) < 1e-6 && std::abs(std::abs(orientation.w) - 1.0) < 1e-6;
    if (is_default_orientation) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "外部停车点没有发 yaw，将使用避让方向自行计算");
    }
  }
}

void CarAvoidancePointServer::roadModelsCallback(
  const garage_utils_msgs::msg::RoadModelArray::ConstSharedPtr msg, uint64_t generation)
{
  std::vector<garage_road_model::RoadModelData> roads;
  roads.reserve(msg->roads.size());
  auto load_points = [](const geometry_msgs::msg::Polygon & polygon) {
      std::vector<Eigen::Vector2d> points;
      points.reserve(polygon.points.size());
      for (const auto & point : polygon.points) {
        points.emplace_back(point.x, point.y);
      }
      return points;
    };
  for (const auto & item : msg->roads) {
    garage_road_model::RoadModelData road;
    road.source_index = item.source_index;
    road.start_cap = load_points(item.start_cap);
    road.end_cap = load_points(item.end_cap);
    auto load_side = [&](const garage_utils_msgs::msg::SideBoundary & side) {
        garage_road_model::SideBoundary out;
        out.raw = load_points(side.raw);
        out.length = side.length;
        for (const auto & sample : side.samples) {
          garage_road_model::RoadSampleData data;
          data.x = sample.x;
          data.y = sample.y;
          data.yaw = sample.yaw;
          data.s = sample.s;
          data.corner = sample.corner;
          out.samples.push_back(data);
        }
        return out;
      };
    road.side_a = load_side(item.side_a);
    road.side_b = load_side(item.side_b);
    roads.push_back(std::move(road));
  }
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    if (generation != subscription_generation_) {return;}
    cached_road_models_ = std::move(roads);
  }
  RCLCPP_INFO(get_logger(), "收到 /garage_road_models，数量 %zu", msg->roads.size());
}

std::optional<garage_road_model::RoadModelData> CarAvoidancePointServer::matchRoadModel(
  int source_index, const std::vector<garage_road_model::RoadModelData> & models,
  std::string & reason) const
{
  if (source_index < 0) {
    reason = "通道下标无效";
    return std::nullopt;
  }
  std::vector<size_t> matches;
  for (size_t i = 0; i < models.size(); ++i) {
    if (models[i].source_index == static_cast<uint32_t>(source_index)) {
      matches.push_back(i);
    }
  }
  if (matches.empty()) {
    reason = "通道下标没有对应的道路模型";
    return std::nullopt;
  }
  if (matches.size() > 1) {
    reason = "通道下标对应多个道路模型，无法确定";
    return std::nullopt;
  }
  return models[matches.front()];
}

void CarAvoidancePointServer::startTaskSubscriptions()
{
  uint64_t generation;
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    generation = ++subscription_generation_;
  }
  tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_, this);
  const auto latched = rclcpp::QoS(1).reliable().transient_local();
  rclcpp::SubscriptionOptions footprint_options;
  footprint_options.callback_group = footprint_cb_group_;
  footprint_sub_ = create_subscription<geometry_msgs::msg::PolygonStamped>(
    topic_name_footprint_, rclcpp::QoS(1),
    [this, generation](geometry_msgs::msg::PolygonStamped::ConstSharedPtr msg) {
      footprintCallback(msg, generation);
    }, footprint_options);
  rclcpp::SubscriptionOptions costmap_options;
  costmap_options.callback_group = costmap_cb_group_;
  global_costmap_sub_ = create_subscription<nav2_msgs::msg::Costmap>(
    topic_name_global_costmap_, latched,
    [this, generation](nav2_msgs::msg::Costmap::ConstSharedPtr msg) {
      globalCostmapCallback(msg, generation);
    }, costmap_options);
  local_costmap_sub_ = create_subscription<nav2_msgs::msg::Costmap>(
    "/local_costmap/costmap_raw", latched,
    [this, generation](nav2_msgs::msg::Costmap::ConstSharedPtr msg) {
      std::lock_guard<std::mutex> lock(data_mutex_);
      if (generation == subscription_generation_) {local_costmap_ = std::move(msg);}
    }, costmap_options);
  special_terrain_sub_ = create_subscription<garage_utils_msgs::msg::Polygons>(
    "/cleaning_tool_retraction_areas", latched,
    [this, generation](garage_utils_msgs::msg::Polygons::ConstSharedPtr msg) {
      specialTerrainCallback(msg, generation);
    });
  vehicle_stop_points_sub_ = create_subscription<geometry_msgs::msg::PoseArray>(
    "/vehicle_avoidance_stop_points", latched,
    [this, generation](geometry_msgs::msg::PoseArray::ConstSharedPtr msg) {
      vehicleStopPointsCallback(msg, generation);
    });
  road_models_sub_ = create_subscription<garage_utils_msgs::msg::RoadModelArray>(
    "/garage_road_models", latched,
    [this, generation](garage_utils_msgs::msg::RoadModelArray::ConstSharedPtr msg) {
      roadModelsCallback(msg, generation);
    }, costmap_options);
}

void CarAvoidancePointServer::stopTaskSubscriptions()
{
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    ++subscription_generation_;
    footprint_msg_.reset();
    global_costmap_.reset();
    local_costmap_.reset();
    special_terrain_polygons_.reset();
    vehicle_avoidance_stop_points_.reset();
    cached_road_models_.clear();
  }
  footprint_sub_.reset();
  global_costmap_sub_.reset();
  local_costmap_sub_.reset();
  special_terrain_sub_.reset();
  vehicle_stop_points_sub_.reset();
  road_models_sub_.reset();
  tf_listener_.reset();
  tf_buffer_.reset();
}

bool CarAvoidancePointServer::waitForGlobalCostmap(Deadline deadline, const std::shared_ptr<GoalHandle> & handle)
{
  do {
    if (!rclcpp::ok() || handle->is_canceling()) {return false;}
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      if (global_costmap_ && global_costmap_->header.frame_id == "map" &&
        std::abs((now() - rclcpp::Time(
          global_costmap_->header.stamp, get_clock()->get_clock_type())).seconds()) <= 2.0 &&
        makeMapView(global_costmap_))
      {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  } while (std::chrono::steady_clock::now() < deadline);
  return false;
}

std::optional<CarAvoidancePointServer::MapView> CarAvoidancePointServer::makeMapView(
  const nav2_msgs::msg::Costmap::ConstSharedPtr & costmap)
{
  if (!costmap || costmap->metadata.size_x == 0 || costmap->metadata.size_y == 0 ||
    costmap->metadata.size_x > static_cast<unsigned int>(std::numeric_limits<int>::max()) ||
    costmap->metadata.size_y > static_cast<unsigned int>(std::numeric_limits<int>::max()) ||
    !std::isfinite(costmap->metadata.resolution) || costmap->metadata.resolution <= 0.0 ||
    !std::isfinite(costmap->metadata.origin.position.x) ||
    !std::isfinite(costmap->metadata.origin.position.y) ||
    costmap->data.size() < static_cast<size_t>(costmap->metadata.size_x) * costmap->metadata.size_y)
  {
    return std::nullopt;
  }
  return MapView{
    costmap->data.data(),
    costmap->metadata.origin.position.x,
    costmap->metadata.origin.position.y,
    costmap->metadata.resolution,
    static_cast<int>(costmap->metadata.size_x),
    static_cast<int>(costmap->metadata.size_y)};
}

bool CarAvoidancePointServer::snapshotCostmap(SearchContext & ctx)
{
  {
    std::lock_guard<std::mutex> lock(data_mutex_);
    ctx.costmap = global_costmap_;
    ctx.local_costmap = local_costmap_;
  }
  const auto map = makeMapView(ctx.costmap);
  if (!map || ctx.costmap->header.frame_id != "map") {
    RCLCPP_ERROR(get_logger(), "没有可用的 map 坐标系全局代价地图");
    return false;
  }
  ctx.map = *map;
  ctx.footprint_costmap = std::make_unique<FootprintCostmap>(ctx.costmap);
  ctx.passability_wait_remaining = std::chrono::duration<double>(
    std::isfinite(check_service_max_time_) ? std::max(0.0, check_service_max_time_) : 0.0);

  const auto local_map = makeMapView(ctx.local_costmap);
  if (local_map) {
    const auto & header = ctx.local_costmap->header;
    const auto stamp = rclcpp::Time(header.stamp, get_clock()->get_clock_type());
    const double age = (now() - stamp).seconds();
    if (!header.frame_id.empty() && stamp.nanoseconds() > 0 && std::abs(age) <= 2.0) {
      try {
        if (header.frame_id != "map") {
          const auto transform = tf_buffer_->lookupTransform(header.frame_id, "map", stamp);
          ctx.local_from_map_offset = Vec2(
            transform.transform.translation.x, transform.transform.translation.y);
          ctx.local_from_map_yaw = tf2::getYaw(transform.transform.rotation);
        }
        ctx.local_map = local_map;
      } catch (const tf2::TransformException & e) {
        RCLCPP_DEBUG(get_logger(), "局部代价地图坐标变换不可用: %s", e.what());
      }
    }
  }
  return true;
}

void CarAvoidancePointServer::waitForSpecialTerrain(Deadline deadline, const std::shared_ptr<GoalHandle> & handle)
{
  while (rclcpp::ok() && !handle->is_canceling() && std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      if (special_terrain_polygons_ &&
        (vehicle_avoidance_stop_points_ || vehicle_stop_points_sub_->get_publisher_count() == 0))
      {
        return;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  std::lock_guard<std::mutex> lock(data_mutex_);
  if (!special_terrain_polygons_) {
    RCLCPP_WARN(get_logger(), "等待禁扫区超时，本次任务不拦截禁扫区");
  }
}

std::optional<CarAvoidancePointServer::PoseStamped> CarAvoidancePointServer::getFreshRobotPose(const std::shared_ptr<GoalHandle> & handle)
{
  const auto deadline = std::chrono::steady_clock::now() +
    std::chrono::duration<double>(robot_pose_wait_timeout_);
  while (rclcpp::ok() && !handle->is_canceling() && std::chrono::steady_clock::now() < deadline) {
    try {
      const auto trans = tf_buffer_->lookupTransform("map", "base_link", tf2::TimePointZero);
      const double age = (now() - rclcpp::Time(trans.header.stamp)).seconds();
      if (age > max_robot_pose_age_) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "TF 位姿过旧 age=%.2fs", age);
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        continue;
      }
      PoseStamped pose;
      pose.header.stamp = trans.header.stamp;
      pose.header.frame_id = "map";
      pose.pose.position.x = trans.transform.translation.x;
      pose.pose.position.y = trans.transform.translation.y;
      pose.pose.orientation = trans.transform.rotation;
      return pose;
    } catch (const tf2::LookupException & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "%s", e.what());
    } catch (const tf2::ConnectivityException & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "%s", e.what());
    } catch (const tf2::ExtrapolationException & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000, "%s", e.what());
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
  return std::nullopt;
}

void CarAvoidancePointServer::execute(const std::shared_ptr<GoalHandle> goal_handle)
{
  std::lock_guard<std::mutex> execute_lock(execute_mutex_);
  RCLCPP_INFO(get_logger(), "开始寻找避让点...");
  try {
    if (!goal_handle->is_canceling() && rclcpp::ok()) {
      startTaskSubscriptions();
      runTask(goal_handle);
    }
  } catch (const std::exception & e) {
    RCLCPP_ERROR(get_logger(), "Error raised in execute callback: %s", e.what());
  }
  stopTaskSubscriptions();
  if (!rclcpp::ok()) {return;}
  if (goal_handle->is_canceling()) {
    goal_handle->canceled(std::make_shared<FindCarAvoidancePoint::Result>());
  } else if (goal_handle->is_active()) {
    goal_handle->abort(std::make_shared<FindCarAvoidancePoint::Result>());
  }
}

void CarAvoidancePointServer::runTask(const std::shared_ptr<GoalHandle> & goal_handle)
{
  Task task;
  task.goal = goal_handle->get_goal();
  task.handle = goal_handle;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  if (!loadWeltParameters(task, deadline)) {
    RCLCPP_WARN(get_logger(), "Welt 参数尚未就绪");
    return;
  }

  visualization_msgs::msg::Marker clear;
  clear.header.frame_id = "map";
  clear.header.stamp = now();
  clear.action = visualization_msgs::msg::Marker::DELETEALL;
  marker_searching_rect_publisher_->publish(clear);
  marker_selected_parking_point_publisher_->publish(clear);

  if (!waitForGlobalCostmap(deadline, goal_handle)) {
    RCLCPP_ERROR(get_logger(), "等待全局代价地图超时");
    return;
  }

  // 获取一份新鲜的机器人位姿，任务全程固定使用
  const auto robot_pose = getFreshRobotPose(goal_handle);
  if (!robot_pose) {
    RCLCPP_ERROR(get_logger(), "无法获取新鲜的机器人位姿，abort");
    return;
  }

  do {
    task.local_footprint = snapshotFootprint();
    if (!task.local_footprint.empty()) {break;}
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  } while (rclcpp::ok() && !goal_handle->is_canceling() && std::chrono::steady_clock::now() < deadline);
  if (task.local_footprint.empty()) {
    RCLCPP_WARN(get_logger(), "机器人 footprint 尚未就绪");
    return;
  }

  task.robot_pose = *robot_pose;
  RCLCPP_INFO(get_logger(), "polygons: %zu个通道", task.goal->polygons.size());
  publishAllPassagesMarker(task.goal->polygons);

  RCLCPP_INFO(get_logger(), "寻找当前通行区域...");
  const Vec2 robot(task.robot_pose.pose.position.x, task.robot_pose.pose.position.y);
  // 与 Robot 一致：重叠时选包含机器人、且原始边界最近的通道。
  int polygon_index = -1;
  double nearest_distance = std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < task.goal->polygons.size(); ++i) {
    const auto & polygon = task.goal->polygons[i];
    Ring current_polygon_vertices;
    for (const auto & point : polygon.points) {
      current_polygon_vertices.emplace_back(point.x, point.y);
    }
    if (current_polygon_vertices.size() < 3) {continue;}
    const double distance = garage_road_model::distanceToEdges(robot, current_polygon_vertices, true);
    if (distance < nearest_distance && (distance == 0.0 || pointInPolygon(robot, current_polygon_vertices))) {
      nearest_distance = distance;
      task.vertices = std::move(current_polygon_vertices);
      polygon_index = static_cast<int>(i);
    }
  }
  if (task.vertices.empty()) {
    RCLCPP_ERROR(get_logger(), "未找到用于寻找停靠点的通道");
    return;
  }
  RCLCPP_INFO(get_logger(), "当前通行区域: [%s]", formatRing(task.vertices).c_str());

  std::string match_reason;
  do {
    {
      std::lock_guard<std::mutex> lock(data_mutex_);
      auto matched = matchRoadModel(polygon_index, cached_road_models_, match_reason);
      if (matched && matched->side_a.samples.size() >= 2 && matched->side_b.samples.size() >= 2) {
        task.road_model = std::move(matched);
        break;
      }
      if (matched) {match_reason = "侧边采样为空";}
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  } while (rclcpp::ok() && !goal_handle->is_canceling() && std::chrono::steady_clock::now() < deadline);
  if (!task.road_model) {
    RCLCPP_ERROR(get_logger(), "没有可用曲线（%s）", match_reason.c_str());
    return;
  }
  waitForSpecialTerrain(deadline, goal_handle);
  if (!rclcpp::ok() || goal_handle->is_canceling()) {return;}

  auto search = selectAvoidanceFoot(task);
  if (!search || !snapshotCostmap(*search)) {
    return;
  }

  if (const auto external = findExternalPoint(task, *search)) {
    auto result = std::make_shared<FindCarAvoidancePoint::Result>();
    result->pose = *external;
    result->side = 3;
    if (goal_handle->is_canceling()) {return;}
    marker_selected_parking_point_publisher_->publish(makeParkingPointMarker(now(), *external));
    goal_handle->succeed(result);
    if (external->pose.position.z >= 25.0) {
      RCLCPP_INFO(get_logger(), "优先使用通道外外部停靠点，保留上位机朝向，z=%.0f", external->pose.position.z);
    } else {
      RCLCPP_INFO(get_logger(), "优先使用通道内外部停靠点，车头沿侧边背离来车，z=%.0f",
        external->pose.position.z);
    }
    return;
  }

  RCLCPP_INFO(get_logger(), "寻找停靠点...");
  uint8_t side = 1;
  // 演示模式的通行服务会放行停车候选，跳过原地候选，继续搜索可实际到达的停靠点。
  if (car_avoidance_demonstration_) {
    RCLCPP_INFO(get_logger(), "演示避车跳过当前位置，继续搜索近侧停靠点");
  }
  auto avoidance_point = findAvoidancePoint(task, *search, !car_avoidance_demonstration_);
  if (!avoidance_point && !goal_handle->is_canceling() && task.goal->enable_far_side && selectFarFoot(*search)) {
    RCLCPP_INFO(get_logger(), "近侧无可用点，搜索远侧");
    side = 2;
    avoidance_point = findAvoidancePoint(task, *search, false);
  }
  if (!avoidance_point) {
    RCLCPP_ERROR(get_logger(), "未找到避让点");
    return;
  }
  const auto & ap = avoidance_point->pose;
  RCLCPP_INFO(get_logger(), "成功找到避让点: x=%.3f, y=%.3f, z=%.3f, yaw=%.3f°",
    ap.position.x, ap.position.y, ap.position.z, radToDeg(tf2::getYaw(ap.orientation)));

  auto result = std::make_shared<FindCarAvoidancePoint::Result>();
  result->pose = *avoidance_point;
  result->side = side;
  if (goal_handle->is_canceling()) {return;}
  marker_selected_parking_point_publisher_->publish(makeParkingPointMarker(now(), *avoidance_point));
  goal_handle->succeed(result);
  const auto & rp = result->pose.pose;
  RCLCPP_INFO(get_logger(), "成功找到避让点*****: x=%.3f, y=%.3f, z=%.3f, yaw=%.3f°",
    rp.position.x, rp.position.y, rp.position.z, radToDeg(tf2::getYaw(rp.orientation)));
}

void CarAvoidancePointServer::publishDebugMarkers(
  const Vec2 & robot, const Vec2 & car, const Ring & side_line,
  const Ring * search_band, const PoseStamped * avoidance_point)
{
  const auto markers = makeDebugMarkers(now(), robot, car, side_line, search_band, avoidance_point);
  marker_car_pose_publisher_->publish(markers.car);
  marker_robot_pose_publisher_->publish(markers.robot);
  if (markers.side) {
    marker_avoidance_side_publisher_->publish(*markers.side);
  }
  if (markers.search_band) {
    marker_searching_rect_publisher_->publish(*markers.search_band);
  }
  if (markers.parking_point) {
    marker_parking_point_publisher_->publish(*markers.parking_point);
  }
}

void CarAvoidancePointServer::publishAllPassagesMarker(const std::vector<geometry_msgs::msg::Polygon> & polygons)
{
  marker_all_passages_publisher_->publish(makePolygonOutline(
      now(), 20, 0.03F, 0.F, 0.5F, 1.F, 0.8F, polygons));
}

void CarAvoidancePointServer::publishCollisionMarker(SearchContext & ctx, const Ring & footprint)
{
  if (!ctx.collision_marker_published) {
    marker_collision_footprint_publisher_->publish(makeCollisionFootprintMarker(now(), footprint));
    ctx.collision_marker_published = true;
  }
}

}  // namespace find_free_space
