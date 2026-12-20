# The stamp is the source depth frame time. All waypoint vectors use frame_id.
std_msgs/Header header
# Absolute ROS time at which the controller may activate the new trajectory.
builtin_interfaces/Time activation_stamp
TrajectoryWaypoint[] waypoints
