#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import PointStamped, Twist
import math

class WaypointController:
    def __init__(self):
        rospy.init_node('waypoint_controller', anonymous=True)

        # Subscribers
        self.waypoint_sub = rospy.Subscriber("/waypoints", PointStamped, self.waypoint_callback, queue_size=1)

        # Publisher
        self.cmd_vel_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)

        # 조향각 및 속도 설정
        self.max_steering_angle = 40.0  # 최대 조향각 (도)
        self.speed = rospy.get_param("~speed", 0.2)  # 기본 속도 (사용자가 조정 가능)

        self.current_waypoint = None

    def waypoint_callback(self, msg):
        """waypoint 정보를 업데이트."""
        self.current_waypoint = msg.point

    def calculate_control(self):
        """waypoint에 따라 조향각 및 속도 제어 명령 생성."""
        if self.current_waypoint is None:
            rospy.logwarn("Waypoint 정보가 없습니다.")
            return None

        # LiDAR 기준 (0, 0)에서 waypoint까지의 거리와 각도 계산
        waypoint_x = self.current_waypoint.x
        waypoint_y = self.current_waypoint.y

        # 거리 계산
        distance = math.sqrt(waypoint_x**2 + waypoint_y**2)

        # 각도 계산 (라디안 -> 도로 변환)
        angle = math.degrees(math.atan2(waypoint_y, waypoint_x))

        # 조향각 제한 (-max_steering_angle ~ max_steering_angle)
        steering_angle = max(-self.max_steering_angle, min(self.max_steering_angle, angle))

        rospy.loginfo("Waypoint: (%.2f, %.2f), Distance: %.2f, Angle: %.2f, Steering Angle: %.2f"
                      % (waypoint_x, waypoint_y, distance, angle, steering_angle))

        return steering_angle, self.speed

    def main(self):
        rate = rospy.Rate(30)  # 30 Hz
        while not rospy.is_shutdown():
            control = self.calculate_control()
            if control is not None:
                steering_angle, speed = control

                # Twist 메시지 생성 및 퍼블리시
                cmd_msg = Twist()
                cmd_msg.linear.x = speed
                cmd_msg.angular.z = math.radians(steering_angle)  # 조향각을 라디안으로 변환
                self.cmd_vel_pub.publish(cmd_msg)

            rate.sleep()


if __name__ == "__main__":
    try:
        controller = WaypointController()
        controller.main()
    except rospy.ROSInterruptException:
        pass

