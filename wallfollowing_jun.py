#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from math import pi
import time

class LimoObstacleAvoidance:
    def __init__(self):
        rospy.init_node("obstacle_avoidance_node")
        rospy.Subscriber("/scan", LaserScan, self.laser_callback)
        rospy.Subscriber("/path_", String, self.command_callback)
        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.cmd_vel_msg = Twist()

        self.scan_data = None
        self.is_scan_available = False

        self.turn_threshold = 0.18
        self.default_speed = 0.35
        self.default_turn_angle = 0.5

        self.command = None
        self.command_active = False
        self.command_end_time = rospy.Time.now()
        self.command_received = False

        self.no_obstacle_start_time = None
        self.no_obstacle_duration = 1.0
        self.custom_move_duration_1 = 3.0
        self.custom_move_duration_2 = 2.0

    def laser_callback(self, msg):
        self.scan_data = msg
        self.is_scan_available = True

    def command_callback(self, msg):
        if not self.command_active:
            self.command = msg.data
            if self.command in ['A', 'B', 'C']:
                self.command_received = True
                self.move_left(self.command)

    def move_left(self, command):
        self.command_active = True        
        if command == 'A':
            first_duration = 4
            second_duration = 4
            ang_z1 = 1.5

        elif command == 'B':
            first_duration = 3
            second_duration = 2
            ang_z1 = 2.0

        elif command == 'C':
            first_duration = 7
            second_duration = 0
            ang_z1 = 0.5

        self.command_end_time = rospy.Time.now() + rospy.Duration(first_duration + second_duration)
        # First half: angular.z = 0.6
        end_time_first_half = rospy.Time.now() + rospy.Duration(first_duration)
        while rospy.Time.now() < end_time_first_half and not rospy.is_shutdown():
            self.cmd_vel_msg.linear.x = 0.15  # Move forward while turning left
            self.cmd_vel_msg.angular.z = ang_z1
            self.pub.publish(self.cmd_vel_msg)
            rospy.sleep(0.1)

        # Second half: angular.z = -0.3
        end_time_second_half = rospy.Time.now() + rospy.Duration(second_duration)
        while rospy.Time.now() < end_time_second_half and not rospy.is_shutdown():
            self.cmd_vel_msg.linear.x = 0.18  # Move forward while turning right
            self.cmd_vel_msg.angular.z = -0.1
            self.pub.publish(self.cmd_vel_msg)
            rospy.sleep(0.1)

        rospy.loginfo("Completed move left for command {}.".format(command))
        self.command_active = False

    def process_scan(self):
        if not self.scan_data:
            return float('inf'), float('inf')

        num_scans = len(self.scan_data.ranges)
        left_distances = []
        right_distances = []

        for i, distance in enumerate(self.scan_data.ranges):
            angle = self.scan_data_angle(i, num_scans)
            if -90 <= angle < 0 and 0 < distance < self.turn_threshold:
                right_distances.append(distance)
            elif 0 < angle <= 90 and 0 < distance < self.turn_threshold:
                left_distances.append(distance)

        left_avg = sum(left_distances) / len(left_distances) if left_distances else float('inf')
        right_avg = sum(right_distances) / len(right_distances) if right_distances else float('inf')

        rospy.loginfo("Left Avg: {}, Right Avg: {}".format(left_avg, right_avg))
        return left_avg, right_avg

    def scan_data_angle(self, i, num_scans):
        angle_min = self.scan_data.angle_min
        angle_increment = self.scan_data.angle_increment
        return (angle_min + i * angle_increment) * 180 / pi

    def control_motion(self):
        if not self.command_received:
            return

        if self.command_active:
            if rospy.Time.now() < self.command_end_time:
                self.pub.publish(self.cmd_vel_msg)
            else:
                self.command_active = False
                self.cmd_vel_msg.angular.z = 0
                self.cmd_vel_msg.linear.x = self.default_speed
                self.pub.publish(self.cmd_vel_msg)
            return

        if not self.is_scan_available:
            return

        left_avg, right_avg = self.process_scan()
        
        if right_avg < self.turn_threshold:
            self.cmd_vel_msg.angular.z = self.default_turn_angle + 0.2
            self.cmd_vel_msg.linear.x = 0.3
            rospy.loginfo("Turning LEFT to avoid right obstacle.")
            self.no_obstacle_start_time = None
        elif left_avg < self.turn_threshold:
            self.cmd_vel_msg.angular.z = -0.2
            self.cmd_vel_msg.linear.x = 0.3
            rospy.loginfo("Turning RIGHT to avoid left obstacle.")
            self.no_obstacle_start_time = None
        elif left_avg >= self.turn_threshold and right_avg >= self.turn_threshold:
            if self.command == 'A':
                if self.no_obstacle_start_time is None:
                    self.no_obstacle_start_time = rospy.Time.now()
                elif (rospy.Time.now() - self.no_obstacle_start_time).to_sec() >= self.no_obstacle_duration:
                    rospy.loginfo("A first movement working!".format(self.no_obstacle_duration, self.custom_move_duration_1))
                    end_time_1 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_1)
                    while rospy.Time.now() < end_time_1 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 0.1
                        self.cmd_vel_msg.angular.z = -0.5
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    rospy.loginfo("First movement phase completed, moving to second phase.")
                    end_time_2 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_2)
                    while rospy.Time.now() < end_time_2 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 0.1
                        self.cmd_vel_msg.angular.z = 10
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    self.no_obstacle_start_time = None

            elif self.command == 'B':
                # Two-phase movement for command 'B'
                if self.no_obstacle_start_time is None:
                    self.no_obstacle_start_time = rospy.Time.now()
                elif (rospy.Time.now() - self.no_obstacle_start_time).to_sec() >= self.no_obstacle_duration:
                    rospy.loginfo("No obstacles detected for {} seconds, moving forward for {} seconds with linear.x = 1.2 and angular.z = 0.4.".format(self.no_obstacle_duration, self.custom_move_duration_1))
                    end_time_1 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_1)
                    while rospy.Time.now() < end_time_1 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 0.5
                        self.cmd_vel_msg.angular.z = 1.5
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    rospy.loginfo("First movement phase for command 'B' completed, moving to second phase.")
                    end_time_2 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_2)
                    while rospy.Time.now() < end_time_2 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 0.8
                        self.cmd_vel_msg.angular.z = -0.2
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    self.no_obstacle_start_time = None
# The two-phase movement for command 'B' has been commented out
# 
            elif self.command == 'C':
                # Two-phase movement for command 'C'
                if self.no_obstacle_start_time is None:
                    self.no_obstacle_start_time = rospy.Time.now()
                elif (rospy.Time.now() - self.no_obstacle_start_time).to_sec() >= self.no_obstacle_duration:
                    rospy.loginfo("No obstacles detected for {} seconds, moving forward for {} seconds with linear.x = 1.0 and angular.z = 0.3.".format(self.no_obstacle_duration, self.custom_move_duration_1))
                    end_time_1 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_1)
                    while rospy.Time.now() < end_time_1 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 1.0
                        self.cmd_vel_msg.angular.z = 0.3
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    rospy.loginfo("First movement phase for command 'C' completed, moving to second phase.")
                    end_time_2 = rospy.Time.now() + rospy.Duration(self.custom_move_duration_2)
                    while rospy.Time.now() < end_time_2 and not rospy.is_shutdown():
                        self.cmd_vel_msg.linear.x = 0.7
                        self.cmd_vel_msg.angular.z = -0.1
                        self.pub.publish(self.cmd_vel_msg)
                        rospy.sleep(0.1)
                    self.no_obstacle_start_time = None
# The two-phase movement for command 'C' has been commented out
# 
        self.pub.publish(self.cmd_vel_msg)

    def run(self):
        rate = rospy.Rate(10)
        while not rospy.is_shutdown():
            self.control_motion()
            rate.sleep()

if __name__ == "__main__":
    try:
        limo_avoidance = LimoObstacleAvoidance()
        limo_avoidance.run()
    except rospy.ROSInterruptException:
        pass

