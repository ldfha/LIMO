#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import print_function, division
import rospy
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
from math import pi

class LimoObstacleAvoidance:
    def __init__(self):
        rospy.init_node("obstacle_avoidance_node", anonymous=True)
        rospy.Subscriber("/scan", LaserScan, self.laser_callback)
        self.pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.cmd_vel_msg = Twist()

        self.scan_data = None
        self.is_scan_available = False

        self.default_speed = 0.4  
        self.speed = self.default_speed  # Speed variable for linear velocity management

        self.cmd_vel_msg.linear.x = self.speed
        self.cmd_vel_msg.angular.z = 0

    def laser_callback(self, msg):
        self.scan_data = msg
        self.is_scan_available = True

    def process_scan(self):
        if not self.scan_data:
            return [float('inf')] * 8  # Initialize sectors with infinite distance

        num_scans = len(self.scan_data.ranges)
        sectors = [[] for _ in range(8)]  # Initialize 8 sectors as lists

        for i, distance in enumerate(self.scan_data.ranges):
            angle = self.scan_data_angle(i, num_scans)

            # Assign distance values to sectors based on angle range
            if -90 <= angle < -67.5:
                sectors[0].append(distance)  # Sector 1: -90° ~ -67.5°
            elif -67.5 <= angle < -45:
                sectors[1].append(distance)  # Sector 2: -67.5° ~ -45°
            elif -45 <= angle < -22.5:
                sectors[2].append(distance)  # Sector 3: -45° ~ -22.5°
            elif -22.5 <= angle < 0:
                sectors[3].append(distance)  # Sector 4: -22.5° ~ 0°
            elif 0 <= angle < 22.5:
                sectors[4].append(distance)  # Sector 5: 0° ~ 22.5°
            elif 22.5 <= angle < 45:
                sectors[5].append(distance)  # Sector 6: 22.5° ~ 45°
            elif 45 <= angle < 67.5:
                sectors[6].append(distance)  # Sector 7: 45° ~ 67.5°
            elif 67.5 <= angle <= 90:
                sectors[7].append(distance)  # Sector 8: 67.5° ~ 90°

        # Calculate average distance for each sector (use infinity if empty)
        sector_avgs = [
            sum(sector) / len(sector) if sector else float('inf') for sector in sectors
        ]

        rospy.loginfo(
            "S3: {}, S4: {}, S5: {}, S6: {}".format(
                sector_avgs[2], sector_avgs[3], sector_avgs[4], sector_avgs[5]
            )
        )
        return sector_avgs

    def control_motion(self):
        if not self.is_scan_available:
            return

        sector_avgs = self.process_scan()
        sector4 = sector_avgs[3]  # Sector 4
        sector5 = sector_avgs[4]  # Sector 5

        # If Sector 5 is closer than 0.5, turn left
        if sector5 < 0.5:
            rospy.loginfo("Sector 5 is too close. Steering left (angular.z = -2.2).")
            self.cmd_vel_msg.angular.z = -2.2
            self.cmd_vel_msg.linear.x = self.speed

        # If Sector 4 is closer than 0.5, turn right
        elif sector4 < 0.5:
            rospy.loginfo("Sector 4 is too close. Steering right (angular.z = 2.0).")
            self.cmd_vel_msg.angular.z = 2.0
            self.cmd_vel_msg.linear.x = self.speed

        # If both are safe, move forward
        else:
            rospy.loginfo("No obstacles in Sector 4 and 5. Moving forward.")
            self.cmd_vel_msg.angular.z = 0
            self.cmd_vel_msg.linear.x = self.speed

        # Publish command
        self.pub.publish(self.cmd_vel_msg)

    def scan_data_angle(self, i, num_scans):
        angle_min = self.scan_data.angle_min
        angle_increment = self.scan_data.angle_increment
        return (angle_min + i * angle_increment) * 180 / pi

    def run(self):
        rate = rospy.Rate(10)  # 10 Hz
        while not rospy.is_shutdown():
            self.control_motion()
            rate.sleep()

if __name__ == "__main__":
    try:
        limo_avoidance = LimoObstacleAvoidance()
        limo_avoidance.run()
    except rospy.ROSInterruptException:
        pass

