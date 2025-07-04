import pyrealsense2 as rs, numpy as np, cv2

#########################
# 0. 세팅
#########################
# ❶ 관심영역(픽셀 좌표) 지정 ──  (예) 좌상단 (x1,y1) = (120,80), 우하단 (x2,y2) = (420,360)
x1, y1, x2, y2 = 130, 115, 450, 340

pipe = rs.pipeline()
cfg  = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipe.start(cfg)
align   = rs.align(rs.stream.color)          # 깊이-컬러 정렬(선택)
scale   = profile.get_device()\
                .first_depth_sensor().get_depth_scale() * 1000.0  # → mm

# user-tunable
GRAD_TH_MM = 15      # 5 mm 이상 경사면 = jaggy
PLANE_WIN  = 15     # N×N 평면 적합 창
VISUALIZE  = True
# ❶ 관심 영역을 사다리꼴 좌표로 지정 (픽셀 좌표 기준)
# ┌────────────┐
# │ p1       p2│
# │            │
# │  p4     p3 │
# └────────────┘

pts = np.array([
    # [85, 92],  # p1 (좌상단) # deg 0
    # [492, 92],  # p2 (우상단)
    # [492, 351],  # p3 (우하단)
    # [85, 351],  # p4 (좌하단)
    # [120, 120],  # p1 (좌상단) # deg 0
    # [469, 120],  # p2 (우상단)
    # [469, 351],  # p3 (우하단)
    # [120, 351],  # p4 (좌하단)
    # [96, 81],  # p1 (좌상단) # deg 15
    # [480, 110],  # p2 (우상단)
    # [485, 343],  # p3 (우하단)
    # [99, 369],  # p4 (좌하단)
    # [120, 94],  # p1 (좌상단) # deg 15
    # [473, 141],  # p2 (우상단)
    # [473, 343],  # p3 (우하단)
    # [120, 369],  # p4 (좌하단)
    # [0, 0],  # p1 (좌상단)
    # [640, 0],  # p2 (우상단)
    # [640, 480],  # p3 (우하단)
    # [0, 480],  # p4 (좌하단
    [138, 90], # deg 30
    [467, 128],
    [467, 341],
    [138, 380],
], dtype=np.int32)

# 마스크 만들기
mask = np.zeros((480, 640), dtype=np.uint8)  # 이미지 크기에 맞게 설정
cv2.fillConvexPoly(mask, pts, 255)  # ROI 영역만 255로 채움

while True:
    frames = align.process(pipe.wait_for_frames())
    dframe = frames.get_depth_frame()
    if not dframe:
        continue

    depth_raw = np.asanyarray(dframe.get_data(), dtype=np.uint16)
    depth_mm  = depth_raw.astype(np.float32) * scale

    # ❷ ROI 영역만 선택 (사다리꼴 마스크를 이용)
    roi_raw = cv2.bitwise_and(depth_raw, depth_raw, mask=mask)
    roi_mm  = cv2.bitwise_and(depth_mm, depth_mm, mask=mask)

    # 비측정(0) 픽셀 비율
    hole_mask = (roi_raw == 0)
    hole_pct  = hole_mask.sum() / np.count_nonzero(mask) * 100 / 255

    # jaggies 계산
    gx = cv2.Sobel(roi_mm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_mm, cv2.CV_32F, 0, 1, ksize=3)
    jag_mask = (np.sqrt(gx**2 + gy**2) > GRAD_TH_MM) & (mask == 255)
    jag_pct  = jag_mask.sum() / np.count_nonzero(mask) * 100

    print(f"[ROI-trapezoid] hole: {hole_pct:4.1f}%   jaggies: {jag_pct:4.1f}%")

    # 시각화
    vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_mm/scale/10, alpha=0.03), cv2.COLORMAP_TURBO)
    vis[jag_mask]  = (0, 0, 255)
    vis[hole_mask] = (255, 255, 255)

    # ROI 영역 테두리 표시
    cv2.polylines(vis, [pts], isClosed=True, color=(255,255,255), thickness=1)
    cv2.imshow('Trapezoid ROI', vis)

    if cv2.waitKey(1) == 27:
        break

pipe.stop()
