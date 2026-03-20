#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CompressedImage, LaserScan
from geometry_msgs.msg import Twist
from dynamic_reconfigure.server import Server
from limo_application.cfg import image_processingConfig
import threading


class LaneAndObstacleFollower:
    def __init__(self):
        rospy.init_node("lane_obstacle_follower_node", anonymous=True)

        # 퍼블리셔와 서브스크라이버 초기화
        self.cmd_vel_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.image_sub = rospy.Subscriber(
            "/camera/rgb/image_raw/compressed", CompressedImage, self.image_callback
        )
        self.laser_sub = rospy.Subscriber("/scan", LaserScan, self.laser_callback)

        # 이미지 처리 도구 초기화
        self.bridge = CvBridge()

        # 차선 주행 기본 설정
        self.linear_speed = 0.2
        self.angular_speed = 0.0
        self.debug_count = 0

        # 장애물 회피 기본 설정
        self.turn_threshold = 0.18
        self.scan_data = None
        self.is_scan_available = False
        self.current_mode = "Lane Following"  # 기본 모드: 차선 주행

        # 투영 변환 설정
        self.src_points = np.float32(
            [[200, 480], [440, 480], [110, 320], [530, 320]]
        )
        self.dst_points = np.float32(
            [[150, 480], [490, 480], [150, 0], [490, 0]]
        )

        # 기본 색상 범위
        self.YELLOW_LANE_LOW_TH = np.array([20, 100, 100])
        self.YELLOW_LANE_HIGH_TH = np.array([30, 255, 255])
        self.WHITE_LANE_LOW_TH = np.array([0, 200, 0])
        self.WHITE_LANE_HIGH_TH = np.array([180, 255, 255])

        rospy.loginfo("Lane and Obstacle Follower initialized")

    def preprocess_image(self, image):
        height, width = image.shape[:2]
        small_image = cv2.resize(image, (width // 2, height // 2))
        hls = cv2.cvtColor(small_image, cv2.COLOR_BGR2HLS)

        # 흰색 차선 검출
        mask_white = cv2.inRange(hls, self.WHITE_LANE_LOW_TH, self.WHITE_LANE_HIGH_TH)

        # 블러링 적용
        blurred = cv2.GaussianBlur(mask_white, (3, 3), 0)

        # Bird's Eye View 변환
        bird_eye_view = self.get_bird_eye_view(blurred)
        return bird_eye_view

    def get_bird_eye_view(self, image):
        """
        Bird's Eye View (조감도) 변환
        """
        height, width = image.shape[:2]
        matrix = cv2.getPerspectiveTransform(self.src_points, self.dst_points)
        bird_eye_view = cv2.warpPerspective(image, matrix, (width, height))
        return bird_eye_view

    def process_bird_eye_view(self, bird_eye_view):
        """
        차선 중심 계산
        """
        y_start, y_end = 360 // 2, 410 // 2
        cropped_area = bird_eye_view[y_start:y_end, :]

        # 히스토그램 생성
        histogram = np.sum(cropped_area, axis=0)
        mid_point = len(histogram) // 2
        left_lane = (
            np.argmax(histogram[:mid_point]) if np.any(histogram[:mid_point]) else None
        )
        right_lane = (
            np.argmax(histogram[mid_point:]) + mid_point
            if np.any(histogram[mid_point:])
            else None
        )

        if left_lane is None and right_lane is None:
            rospy.logwarn("No lanes detected.")
            return -1

        if left_lane is None:
            rospy.logwarn("Left lane not detected. Using right lane.")
            return right_lane - 150
        elif right_lane is None:
            rospy.logwarn("Right lane not detected. Using left lane.")
            return left_lane + 150

        # 차선 중심
        return (left_lane + right_lane) // 2

    def calculate_control(self, lane_center, frame_center):
        """
        차선 중심과 프레임 중심의 오차를 기반으로 각도 계산
        """
        error = lane_center - frame_center
        k_p = 0.01
        return -error * k_p

    def laser_callback(self, msg):
        """
        라이다 데이터를 수신하여 장애물 정보를 업데이트
        """
        self.scan_data = msg
        self.is_scan_available = True

    def process_scan(self):
        """
        라이다 데이터를 처리하여 장애물 거리 계산
        """
        if not self.scan_data:
            return float("inf"), float("inf")

        left_distances = []
        right_distances = []
        num_scans = len(self.scan_data.ranges)

        for i in range(num_scans):
            distance = self.scan_data.ranges[i]
            angle = self.scan_data_angle(i, num_scans)
            if -90 <= angle < 0 and 0 < distance < self.turn_threshold:
                right_distances.append(distance)
            elif 0 < angle <= 90 and 0 < distance < self.turn_threshold:
                left_distances.append(distance)

        left_avg = sum(left_distances) / len(left_distances) if left_distances else float("inf")
        right_avg = sum(right_distances) / len(right_distances) if right_distances else float("inf")

        return left_avg, right_avg

    def scan_data_angle(self, i, num_scans):
        """
        라이다 데이터 인덱스를 각도로 변환
        """
        angle_min = self.scan_data.angle_min
        angle_increment = self.scan_data.angle_increment
        return (angle_min + i * angle_increment) * 180 / pi

    def image_callback(self, msg):
        """
        카메라 이미지를 처리하여 레인 주행 수행
        """
        try:
            np_arr = np.fromstring(msg.data, np.uint8)
            image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: {0}".format(e))
            return

        threading.Thread(target=self.image_processing_thread, args=(image,)).start()

    def image_processing_thread(self, image):
        """
        이미지 처리 및 주행 제어
        """
        # 장애물 감지
        left_avg, right_avg = self.process_scan()
        if left_avg < self.turn_threshold or right_avg < self.turn_threshold:
            if self.current_mode != "Obstacle Avoidance":
                rospy.loginfo("Switching to Obstacle Avoidance Mode.")
                self.current_mode = "Obstacle Avoidance"

            self.control_motion_obstacle(left_avg, right_avg)
            return

        # 차선 주행
        if self.current_mode != "Lane Following":
            rospy.loginfo("Switching to Lane Following Mode.")
            self.current_mode = "Lane Following"

        bird_eye_view = self.preprocess_image(image)
        if bird_eye_view is None:
            return

        lane_center = self.process_bird_eye_view(bird_eye_view)
        height, width = bird_eye_view.shape[:2]
        frame_center = width // 2

        if lane_center == -1:
            target_linear_speed = 0.3
            target_angular_speed = 0.1
        else:
            target_angular_speed = self.calculate_control(lane_center, frame_center)
            target_linear_speed = max(0.7, 1.4 - abs(target_angular_speed))

        twist = Twist()
        twist.linear.x = target_linear_speed
        twist.angular.z = target_angular_speed
        self.cmd_vel_pub.publish(twist)

    def control_motion_obstacle(self, left_avg, right_avg):
        """
        장애물 회피 제어
        """
        twist = Twist()
        if right_avg < self.turn_threshold:
            twist.angular.z = self.default_turn_angle + 0.2
            twist.linear.x = 0.3
            rospy.loginfo("Turning LEFT to avoid right obstacle.")
        elif left_avg < self.turn_threshold:
            twist.angular.z = -0.15
            twist.linear.x = 0.3
            rospy.loginfo("Turning RIGHT to avoid left obstacle.")
        else:
            twist.linear.x = 0.45
            twist.angular.z = 0.0
            rospy.loginfo("No obstacles. Moving forward.")

        self.cmd_vel_pub.publish(twist)

    def run(self):
        """
        ROS 노드 실행
        """
        rospy.spin()


if __name__ == "__main__":
    try:
        lane_obstacle_follower = LaneAndObstacleFollower()
        lane_obstacle_follower.run()
    except rospy.ROSInterruptException:
        pass

