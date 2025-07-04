import cv2
import numpy as np
import pyrealsense2 as rs

# --- RealSense 세팅 ---
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipe.start(cfg)
align = rs.align(rs.stream.color)
depth_sensor = profile.get_device().first_depth_sensor()
depth_scale = depth_sensor.get_depth_scale()  # meter 단위

# Stereo baseline (approximate, RealSense D435 ~50mm)
baseline = 0.05  # meters
# Intrinsics 가져오기
depth_intrin = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()

# Occlusion metric 함수
def occlusion_term(P, cams, n_samples=50):
    bad = 0
    for _ in range(n_samples):
        n = np.random.randn(3)
        n /= np.linalg.norm(n)
        visible = sum(np.dot(cam - P, n) > 0 for cam in cams)
        if visible < 2:
            bad += 1
    return bad / n_samples

# 카메라 위치 정의 (Left at origin, Right at [baseline,0,0])
cams = [np.array([0., 0., 0.]), np.array([baseline, 0., 0.])]

# 실행 루프
try:
    while True:
        frames = pipe.wait_for_frames()
        aligned = align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        if not depth_frame or not color_frame:
            continue

        # numpy 변환
        color_img = np.asanyarray(color_frame.get_data())
        depth_img = np.asanyarray(depth_frame.get_data())

        # 해상도 축소 (속도 위해)
        small_h, small_w = 60, 80
        depth_small = cv2.resize(depth_img, (small_w, small_h), interpolation=cv2.INTER_NEAREST)

        # 마스크 계산
        mask_small = np.zeros((small_h, small_w), dtype=np.uint8)
        for i in range(small_h):
            for j in range(small_w):
                depth_mm = depth_small[i, j]
                if depth_mm == 0:
                    continue
                Z = depth_mm * depth_scale  # meters
                # 픽셀 -> 카메라 좌표계 3D point
                P = np.array(rs.rs2_deproject_pixel_to_point(depth_intrin, [j, i], Z))
                if occlusion_term(P, cams, n_samples=20) > 0.5:
                    mask_small[i, j] = 255

        # 원본 해상도로 확장
        h, w = color_img.shape[:2]
        mask = cv2.resize(mask_small, (w, h), interpolation=cv2.INTER_NEAREST)

        # 마스크 오버레이
        overlay = color_img.copy()
        overlay[mask == 255] = (0, 0, 255)
        output = cv2.addWeighted(color_img, 0.7, overlay, 0.3, 0)

        cv2.imshow('Occlusion Detection', output)
        if cv2.waitKey(1) & 0xFF == 27:  # ESC 종료
            break
finally:
    pipe.stop()
    cv2.destroyAllWindows()
