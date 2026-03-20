#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import Twist
from dynamic_reconfigure.server import Server
from limo_application.cfg import image_processingConfig
import threading


class LaneFollower:
    def __init__(self):
        rospy.init_node("lane_follower_node", anonymous=True)
        self.bridge = CvBridge()

        # 퍼블리셔와 서브스크라이버 정의
        self.cmd_vel_pub = rospy.Publisher("/cmd_vel", Twist, queue_size=1)
        self.image_sub = rospy.Subscriber(
            "/camera/rgb/image_raw/compressed", CompressedImage, self.image_callback)

        # 동적 재구성 서버
        self.srv = Server(image_processingConfig, self.reconfigure_callback)

        # 주행 속도 및 초기화
        self.linear_speed = 0.2
        self.angular_speed = 0.0
        self.debug_count = 0  # 디스플레이 빈도 조정

        # 투영 변환 설정
        self.src_points = np.float32(
            [[200, 480], [440, 480], [110, 320], [530, 320]])
        self.dst_points = np.float32(
            [[150, 480], [490, 480], [150, 0], [490, 0]])

        # 기본 색상 범위 (Dynamic Reconfigure로 업데이트 가능)
        self.YELLOW_LANE_LOW_TH = np.array(
            [20, 100, 100])  # HLS 기반 노란색 하한
        self.YELLOW_LANE_HIGH_TH = np.array(
            [30, 255, 255])  # HLS 기반 노란색 상한
        self.WHITE_LANE_LOW_TH = np.array(
            [0, 200, 0])  # HLS 기반 하얀색 하한
        self.WHITE_LANE_HIGH_TH = np.array(
            [180, 255, 255])  # HLS 기반 하얀색 상한

        rospy.loginfo("Lane follower initialized")

    def preprocess_image(self, image):
        """
        이미지를 전처리하여 Bird Eye View를 생성
        """
        height, width = image.shape[:2]

        # 이미지 크기 축소
        small_image = cv2.resize(image, (width // 2, height // 2))

        # HLS 변환
        hls = cv2.cvtColor(small_image, cv2.COLOR_BGR2HLS)
        mask_white = cv2.inRange(
            hls, self.WHITE_LANE_LOW_TH, self.WHITE_LANE_HIGH_TH)

        # 블러링 및 팽창 최소화
        blurred = cv2.GaussianBlur(mask_white, (3, 3), 0)
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(blurred, kernel, iterations=1)

        # Bird Eye View 변환
        bird_eye_view = self.get_bird_eye_view(dilated)
        return bird_eye_view

    def get_bird_eye_view(self, image):
        """
        이미지를 Bird Eye View로 변환
        """
        height, width = image.shape[:2]
        self.src_points = np.float32([
            [0, int(height * 0.9)],        # 좌측 하단
            [width, int(height * 0.9)],    # 우측 하단
            [int(width * 0.2), int(height * 0.6)],  # 좌측 상단
            [int(width * 0.8), int(height * 0.6)],  # 우측 상단
        ])

        self.dst_points = np.float32([
            [0, height],       # 좌측 하단
            [width, height],   # 우측 하단
            [0, 0],            # 좌측 상단
            [width, 0],        # 우측 상단
        ])
        matrix = cv2.getPerspectiveTransform(
            self.src_points, self.dst_points)
        bird_eye_view = cv2.warpPerspective(
            image, matrix, (width, height))
        return bird_eye_view

    def process_bird_eye_view(self, bird_eye_view):
        """
        Bird Eye View에서 y축 390~410 범위의 픽셀만 추출하여 차선 감지
        """
        y_start, y_end = 360 // 2, 410 // 2  # 축소된 해상도에 맞게 조정
        cropped_area = bird_eye_view[y_start:y_end, :]  # 관심 영역

        # 왼쪽과 오른쪽 차선 검출
        histogram = np.sum(cropped_area, axis=0)
        mid_point = len(histogram) // 2
        left_half = histogram[:mid_point]
        right_half = histogram[mid_point:]

        left_max = np.max(left_half)
        right_max = np.max(right_half)

        if left_max > 0:
            left_lane = np.argmax(left_half)
        else:
            left_lane = None

        if right_max > 0:
            right_lane = np.argmax(right_half) + mid_point
        else:
            right_lane = None

        # 병합 처리
        min_distance_threshold = 150  # 두 점이 하나로 간주될 최소 거리

        if left_lane is not None and right_lane is not None:
            distance = abs(right_lane - left_lane)
            if distance <= min_distance_threshold:
                rospy.loginfo("Merging lanes into one point.")
                merged_lane = (left_lane + right_lane) // 2

                # 병합된 점이 왼쪽에 있는지 오른쪽에 있는지 판단
                if merged_lane < mid_point:
                    rospy.loginfo("Merged point is on the left side.")
                    left_lane = merged_lane
                    right_lane = None
                else:
                    rospy.loginfo("Merged point is on the right side.")
                    left_lane = None
                    right_lane = merged_lane

        # 중앙 근처의 단일 차선 처리
        center_threshold = 50  # 중앙에서 ±50 픽셀 이내를 중앙 근처로 간주
        if left_lane is not None and right_lane is None:
            # 왼쪽 차선만 감지된 경우
            if abs(left_lane - mid_point) < center_threshold:
                rospy.loginfo(
                    "Single lane near center detected, treating as right lane.")
                right_lane = left_lane
                left_lane = None
        elif right_lane is not None and left_lane is None:
            # 오른쪽 차선만 감지된 경우 (추가 처리 필요 없음)
            pass

            # 차선 존재 여부 확인 및 처리
        if left_lane is None and right_lane is None:  # 차선이 모두 없는 경우
            rospy.logwarn("No lanes detected. Steering left.")
            lane_center = -1
        elif left_lane is None:  # 왼쪽 차선이 없는 경우
            rospy.logwarn("Left lane not detected. Using right lane.")
            lane_center = right_lane - 90  # 오른쪽 차선 기준 왼쪽으로 오프셋
        elif right_lane is None:  # 오른쪽 차선이 없는 경우
            rospy.logwarn("Right lane not detected. Using left lane.")
            lane_center = left_lane + 90  # 왼쪽 차선 기준 오른쪽으로 오프셋
        else:  # 두 차선이 모두 있는 경우
            lane_center = (left_lane + right_lane) // 2

        # 디버깅용 시각화 제한
        if self.debug_count % 10 == 0:  # 10번 중 1번만 디스플레이 갱신
            debug_image = cv2.cvtColor(bird_eye_view, cv2.COLOR_GRAY2BGR)
            if left_lane is not None:
                cv2.circle(debug_image, (left_lane, (y_start + y_end) // 2),
                           5, (255, 0, 0), -1)  # 파란색 동그라미
            if right_lane is not None:
                cv2.circle(debug_image, (right_lane, (y_start + y_end) // 2),
                           5, (255, 0, 0), -1)  # 파란색 동그라미
            if lane_center != -1:
                cv2.circle(debug_image, (lane_center, (y_start + y_end) // 2),
                           5, (0, 0, 255), -1)  # 빨간색 동그라미
            cv2.imshow("Bird Eye View with Focus Area", debug_image)
            cv2.waitKey(1)
        self.debug_count += 1

        return lane_center

    def calculate_control(self, lane_center, frame_center):
        """
        차선 중심과 프레임 중심의 오차를 계산하여 조향 각도 결정
        """
        error = lane_center - frame_center

        # 왼쪽 조향 보정을 위한 계수
        left_boost = 1.7 if error < 0 else 1.0  # 왼쪽으로 이동하면 보정 계수 적용

        # 조향 각도 계산 (간단한 비례 제어)
        k_p = 0.0105   # 비례 제어 상수
        angular_z = -error * k_p * left_boost

        return angular_z

    def image_processing_thread(self, image):
        """
        이미지 처리 및 제어 명령 실행 (스레드에서 호출)
        """
        bird_eye_view = self.preprocess_image(image)
        if bird_eye_view is None:
            rospy.logwarn("Bird Eye View is None, skipping this frame.")
            return

        lane_center = self.process_bird_eye_view(bird_eye_view)

        # Bird Eye View의 중심 계산
        height, width = bird_eye_view.shape[:2]
        frame_center = width // 2

        if lane_center == -1:
            rospy.logwarn("Lane not detected. Steering left.")
            target_linear_speed = 0.3  # 속도 유지
            target_angular_speed = 0.1  # 좌회전
        else:
            # 제어 명령 계산
            target_angular_speed = self.calculate_control(lane_center, frame_center)
            # 조향 값에 따라 목표 속도 조정 (선형적으로 증가)
            target_linear_speed = max(0.2, 0.9 - abs(target_angular_speed))
# 0.6 1.3ddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd
        # 선형 보간으로 속도 점진적 증가
        self.linear_speed += (target_linear_speed - self.linear_speed) * 0.7
        self.angular_speed += (target_angular_speed - self.angular_speed) * 0.7

        # Twist 메시지 생성 및 퍼블리시
        twist = Twist()
        twist.linear.x = self.linear_speed
        twist.angular.z = self.angular_speed
        self.cmd_vel_pub.publish(twist)

    def image_callback(self, msg):
        """
        카메라 이미지를 처리하고 차량의 속도와 조향을 제어
        """
        try:
            # 압축된 이미지 메시지를 OpenCV 이미지로 변환
            np_arr = np.fromstring(msg.data, np.uint8)
            image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except CvBridgeError as e:
            rospy.logerr("CvBridge Error: {0}".format(e))
            return

        # 멀티스레드를 사용하여 이미지 처리
        threading.Thread(target=self.image_processing_thread,
                         args=(image,)).start()

    def reconfigure_callback(self, config, level):
        """
        Dynamic Reconfigure를 통해 색상 범위를 업데이트
        """
        self.YELLOW_LANE_LOW_TH = np.array(
            [config.yellow_h_low, config.yellow_l_low, config.yellow_s_low])
        self.YELLOW_LANE_HIGH_TH = np.array(
            [config.yellow_h_high, config.yellow_l_high, config.yellow_s_high])
        return config

    def run(self):
        rospy.spin()


if __name__ == "__main__":
    try:
        lane_follower = LaneFollower()
        lane_follower.run()
    except rospy.ROSInterruptException:
        pass
