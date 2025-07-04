import pyrealsense2 as rs, numpy as np, cv2

# 관심영역 사다리꼴
pts = np.array([
    # [126, 118],
    # [568, 118],
    # [568, 410],
    # [126, 410],
    # [117, 89],
    # [576, 118],
    # [576, 393],
    # [117, 430],
    [138, 90],
    [563, 132],
    [563, 377],
    [138, 450],
], dtype=np.int32)

# 파이프라인 설정
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
profile = pipe.start(cfg)
align = rs.align(rs.stream.color)
scale = profile.get_device().first_depth_sensor().get_depth_scale() * 1000.0

GRAD_TH_MM = 5
mask = np.zeros((480, 640), dtype=np.uint8)
cv2.fillConvexPoly(mask, pts, 255)

while True:
    frames = pipe.wait_for_frames()
    frames = align.process(frames)
    dframe = frames.get_depth_frame()
    cframe = frames.get_color_frame()
    if not dframe or not cframe:
        continue

    # Depth 처리
    depth_raw = np.asanyarray(dframe.get_data(), dtype=np.uint16)
    depth_mm = depth_raw.astype(np.float32) * scale
    roi_raw = cv2.bitwise_and(depth_raw, depth_raw, mask=mask)
    roi_mm = cv2.bitwise_and(depth_mm, depth_mm, mask=mask)

    # 컬러 처리
    color = np.asanyarray(cframe.get_data())  # shape: (480,640,3)
    color_roi = cv2.bitwise_and(color, color, mask=mask)

    # Hole 비율
    hole_mask = (roi_raw == 0)
    hole_pct = hole_mask.sum() / np.count_nonzero(mask) * 100 / 255

    # Jaggies
    gx = cv2.Sobel(roi_mm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_mm, cv2.CV_32F, 0, 1, ksize=3)
    jag_mask = (np.sqrt(gx**2 + gy**2) > GRAD_TH_MM) & (mask == 255)
    jag_pct = jag_mask.sum() / np.count_nonzero(mask) * 100

    print(f"[ROI-trapezoid] hole: {hole_pct:4.1f}%   jaggies: {jag_pct:4.1f}%")

    # 시각화 (Depth)
    depth_vis = cv2.applyColorMap(
        cv2.convertScaleAbs(depth_mm/scale/10, alpha=0.03), cv2.COLORMAP_TURBO)
    depth_vis[jag_mask] = (0,0,255)
    depth_vis[hole_mask] = (255,255,255)
    cv2.polylines(depth_vis, [pts], isClosed=True, color=(255,255,255), thickness=1)

    # 시각화 (Color)
    color_vis = color.copy()
    cv2.polylines(color_vis, [pts], isClosed=True, color=(0,255,0), thickness=2)

    # 화면 표시
    cv2.imshow('Depth w/ Artefacts', depth_vis)
    cv2.imshow('RGB Image w/ ROI', color_vis)

    # 종료
    key = cv2.waitKey(1)
    if key == 27:
        break
    elif key == ord('s'):
        # S 키를 누르면 RGB ROI를 저장
        cv2.imwrite('rgb_roi.png', color_roi)
        print("Saved rgb_roi.png")

pipe.stop()
