#!/usr/bin/env python
# -*- coding: utf-8 -*-


from __future__ import division  # 나누기 연산자 호환성 확보

import rospy
import numpy as np
from geometry_msgs.msg import Point, PointStamped
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray

class LidarProcessor2D:
    def __init__(self):
        rospy.init_node('lidar_processor_2d', anonymous=True)
        
        # Subscribers
        self.scan_sub = rospy.Subscriber("/scan", LaserScan, self.laser_scan_callback, queue_size=1)
        
        # Publishers
        # Centroid 정보 시각화를 위한 MarkerArray 퍼블리셔
        self.centroid_markers_pub = rospy.Publisher("/centroid_markers", MarkerArray, queue_size=1)
        
        # Waypoint 퍼블리시 및 시각화를 위한 MarkerArray 퍼블리셔
        self.waypoint_markers_pub = rospy.Publisher("/waypoint_markers", MarkerArray, queue_size=1)
        
        # Waypoint 퍼블리시를 위한 PointStamped 퍼블리셔 (선택 사항)
        self.waypoint_pub = rospy.Publisher("/waypoints", PointStamped, queue_size=10)  # 여러 waypoint를 퍼블리시하므로 queue_size를 늘림
        
        # 파라미터 설정
        self.crop_x = rospy.get_param("~crop_x", [0, 1])  # x 범위 제한
        self.crop_y = rospy.get_param("~crop_y", [-0.5, 0.5])  # y 범위 제한
        self.dbscan_eps = rospy.get_param("~dbscan_eps", 0.3)  # DBSCAN epsilon 파라미터
        self.dbscan_min_samples = rospy.get_param("~dbscan_min_samples", 7)  # DBSCAN min_samples 파라미터
        
        # 클러스터 크기 필터링
        self.min_cluster_size = rospy.get_param("~min_cluster_size", 5)  # 최소 클러스터 크기
        self.max_cluster_size = rospy.get_param("~max_cluster_size", 150)  # 최대 클러스터 크기
        
        # Waypoint 선택 파라미터
        self.forward_distance = rospy.get_param("~forward_distance", 0.5)  # 전방 거리 (조정 가능)
        
    def laser_scan_callback(self, msg):
        # LaserScan 데이터를 2D 포인트로 변환
        points = self.convert_laserscan_to_2d(msg)
        if points.shape[0] < 3:
            rospy.logwarn("처리할 포인트가 충분하지 않습니다.")
            return

        # 크롭 필터 적용
        cropped_points = self.apply_crop_filter(points)
        if cropped_points.shape[0] < 3:
            rospy.logwarn("크롭 후 처리할 포인트가 충분하지 않습니다.")
            return

        # 클러스터링 수행
        labels = self.perform_clustering(cropped_points)

        # Centroid 처리 및 Waypoint 계산
        waypoints, centroid_markers = self.process_centroids(cropped_points, labels, msg.header)
        
        # Waypoint 마커 생성
        waypoint_markers = self.create_waypoint_markers(waypoints, msg.header)
        
        # Waypoints 퍼블리시
        if waypoints:
            for wp in waypoints:
                self.publish_waypoint(wp, msg.header)
            rospy.loginfo("Published %d waypoints." % len(waypoints))
        else:
            rospy.loginfo("퍼블리시할 Waypoint가 없습니다.")
        
        # Centroid 마커 퍼블리시
        if centroid_markers and len(centroid_markers.markers) > 0:
            self.centroid_markers_pub.publish(centroid_markers)
            rospy.loginfo("Published %d centroid markers." % len(centroid_markers.markers))
        else:
            rospy.loginfo("퍼블리시할 Centroid 마커가 없습니다.")
        
        # Waypoint 마커 퍼블리시
        if waypoint_markers and len(waypoint_markers.markers) > 0:
            self.waypoint_markers_pub.publish(waypoint_markers)
            rospy.loginfo("Published %d waypoint markers." % len(waypoint_markers.markers))
        else:
            rospy.loginfo("퍼블리시할 Waypoint 마커가 없습니다.")
    
    def convert_laserscan_to_2d(self, scan_msg):
        """LaserScan 데이터를 2D 포인트 (x, y)로 변환."""
        points = []
        angle = scan_msg.angle_min
        for r in scan_msg.ranges:
            if scan_msg.range_min < r < scan_msg.range_max:
                x = r * np.cos(angle)
                y = r * np.sin(angle)
                points.append([x, y])
            angle += scan_msg.angle_increment
        return np.array(points)
    
    def apply_crop_filter(self, points):
        """지정된 x, y 범위 내의 포인트만 유지하도록 크롭 필터 적용."""
        x_min, x_max = self.crop_x
        y_min, y_max = self.crop_y

        mask = (
            (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
            (points[:, 1] >= y_min) & (points[:, 1] <= y_max)
        )
        return points[mask]
    
    def perform_clustering(self, points):
        """직접 구현한 DBSCAN 알고리즘을 사용하여 2D 포인트 클러스터링 수행."""
        if points.shape[0] > 0:
            labels = self.custom_dbscan(points, self.dbscan_eps, self.dbscan_min_samples)
            return labels
        else:
            return np.array([])
    
    def custom_dbscan(self, points, eps, min_samples):
        """DBSCAN 알고리즘의 직접 구현."""
        labels = np.full(points.shape[0], -1)  # 모든 포인트를 초기에는 노이즈(-1)로 설정
        cluster_id = 0
        visited = np.zeros(points.shape[0], dtype=bool)

        for idx in range(points.shape[0]):
            if not visited[idx]:
                visited[idx] = True
                neighbors = self.region_query(points, idx, eps)
                if len(neighbors) < min_samples:
                    labels[idx] = -1  # 노이즈로 남겨둠
                else:
                    self.expand_cluster(points, labels, idx, neighbors, cluster_id, eps, min_samples, visited)
                    cluster_id += 1
        return labels
    
    def region_query(self, points, idx, eps):
        """현재 포인트로부터 eps 거리 내의 모든 이웃 포인트의 인덱스를 반환."""
        point = points[idx]
        distances = np.linalg.norm(points - point, axis=1)
        neighbors = np.where(distances <= eps)[0]
        return neighbors
    
    def expand_cluster(self, points, labels, idx, neighbors, cluster_id, eps, min_samples, visited):
        """클러스터를 확장."""
        labels[idx] = cluster_id
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            if not visited[neighbor_idx]:
                visited[neighbor_idx] = True
                neighbor_neighbors = self.region_query(points, neighbor_idx, eps)
                if len(neighbor_neighbors) >= min_samples:
                    neighbors = np.concatenate((neighbors, neighbor_neighbors))
            if labels[neighbor_idx] == -1:
                labels[neighbor_idx] = cluster_id
            i += 1
    
    def process_centroids(self, points, labels, header):
        """Centroid 분류, 거리 필터링, 가장 가까운 left/right 선택, Waypoint 계산 및 Centroid 마커 생성."""
        unique_labels = set(labels)
        unique_labels.discard(-1)  # 노이즈 제거

        centroids_left = []
        centroids_right = []
        centroid_markers = MarkerArray()
        marker_id = 0

        for cluster_id in unique_labels:
            cluster_points = points[labels == cluster_id]
            cluster_size = cluster_points.shape[0]

            # 클러스터 크기 필터링
            if cluster_size < self.min_cluster_size or cluster_size > self.max_cluster_size:
                rospy.loginfo("클러스터 %d은(는) 크기 %d으로 인해 무시됩니다." % (cluster_id, cluster_size))
                continue

            # Centroid 계산
            centroid = np.mean(cluster_points, axis=0)
            
            # 지정된 전방 거리 내의 Centroid만 필터링
            distance = np.linalg.norm(centroid)
            if distance > self.forward_distance:
                rospy.loginfo("Centroid %d은(는) 거리 %.2fm으로 인해 무시됩니다." % (cluster_id, distance))
                continue

            # y좌표를 기준으로 left 또는 right로 분류
            if centroid[1] > 0:
                centroids_left.append((centroid, cluster_size))
            elif centroid[1] < 0:
                centroids_right.append((centroid, cluster_size))
            else:
                # y == 0일 경우, 무시하거나 양쪽으로 분류할 수 있음
                pass

            # Centroid 마커 생성
            marker = Marker()
            marker.header = header
            marker.ns = "centroids"
            marker.id = marker_id
            marker.type = Marker.SPHERE  # 구 형태로 변경
            marker.action = Marker.ADD
            marker.pose.position = Point(centroid[0], centroid[1], 0.0)
            marker.pose.orientation.w = 1.0
            # 클러스터 크기에 비례하여 마커 크기 설정 (예: 고정 크기)
            marker.scale.x = 0.05
            marker.scale.y = 0.05
            marker.scale.z = 0.05
            marker.color.r = 0.0
            marker.color.g = 0.0
            marker.color.b = 1.0  # 파란색
            marker.color.a = 0.8  # 투명도
            marker.lifetime = rospy.Duration(0.1)  # lifetime 설정
            centroid_markers.markers.append(marker)

            marker_id += 1

        # 가장 가까운 left와 right Centroid 선택
        closest_left = self.get_closest_centroid(centroids_left)
        closest_right = self.get_closest_centroid(centroids_right)

        waypoints = []
        if closest_left is not None and closest_right is not None:
            # 중점 계산
            midpoint = (closest_left[0] + closest_right[0]) / 2.0
            waypoints.append(midpoint)
            rospy.loginfo("Waypoint 계산됨: x=%.2f, y=%.2f" % (midpoint[0], midpoint[1]))
        else:
            rospy.loginfo("Waypoint를 계산하기 위한 충분한 Centroid가 없습니다.")

        return waypoints, centroid_markers
    
    def get_closest_centroid(self, centroids):
        """원점 (0,0)에 가장 가까운 Centroid 반환."""
        if not centroids:
            return None
        # 각 Centroid까지의 거리 계산
        distances = [np.linalg.norm(centroid[0]) for centroid in centroids]
        min_index = np.argmin(distances)
        return centroids[min_index]
    
    def create_waypoint_markers(self, waypoints, header):
        """Waypoint 마커를 생성하여 MarkerArray로 반환."""
        waypoint_markers = MarkerArray()
        marker_id = 0
        for wp in waypoints:
            marker = Marker()
            marker.header = header
            marker.ns = "waypoints"
            marker.id = marker_id
            marker.type = Marker.SPHERE  # 구 형태로 설정
            marker.action = Marker.ADD
            marker.pose.position = Point(wp[0], wp[1], 0.0)
            marker.pose.orientation.w = 1.0  # 회전 없음
            # Waypoint의 중요도나 다른 기준에 따라 크기 설정 (예: 고정 크기 또는 동적으로 조정)
            marker.scale.x = 0.05  # 구의 크기 설정
            marker.scale.y = 0.05
            marker.scale.z = 0.05
            marker.color.r = 1.0  # 빨간색
            marker.color.g = 0.0
            marker.color.b = 0.0
            marker.color.a = 1.0  # 불투명도
            marker.lifetime = rospy.Duration(0.1)  # lifetime 설정
            waypoint_markers.markers.append(marker)
            marker_id += 1
        return waypoint_markers
    
    def publish_waypoint(self, waypoint, header):
        """Waypoint을 PointStamped로 퍼블리시."""
        # PointStamped 메시지 생성 및 퍼블리시
        waypoint_msg = PointStamped()
        waypoint_msg.header = header
        waypoint_msg.point = Point(waypoint[0], waypoint[1], 0.0)
        self.waypoint_pub.publish(waypoint_msg)
        rospy.loginfo("Waypoint 퍼블리시됨: x=%.2f, y=%.2f" % (waypoint[0], waypoint[1]))

if __name__ == "__main__":
    try:
        processor = LidarProcessor2D()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
