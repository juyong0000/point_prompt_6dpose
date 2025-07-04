import pyrealsense2 as rs, numpy as np, cv2

#########################
# 0. 세팅
#########################
# ❶ 관심영역(픽셀 좌표) 지정 ──  (예) 좌상단 (x1,y1) = (120,80), 우하단 (x2,y2) = (420,360)
x1, y1, x2, y2 = 120, 115, 470, 350 # deg 0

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

#########################
# 1. 프레임 루프
#########################
while True:
    frames = align.process(pipe.wait_for_frames())
    dframe = frames.get_depth_frame()
    if not dframe:
        continue

    depth_raw = np.asanyarray(dframe.get_data(), dtype=np.uint16)
    depth_mm  = depth_raw.astype(np.float32) * scale

    # ❷ ROI 슬라이싱 ── 전체 대신 [y1:y2, x1:x2] 부분만 사용
    roi_raw = depth_raw[y1:y2, x1:x2]
    roi_mm  = depth_mm[y1:y2, x1:x2]

    # • 비측정(0) 픽셀 비율
    hole_mask = roi_raw == 0
    hole_pct  = hole_mask.sum() / hole_mask.size * 100

    # • jaggies
    gx = cv2.Sobel(roi_mm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_mm, cv2.CV_32F, 0, 1, ksize=3)
    jag_mask = np.sqrt(gx**2 + gy**2) > GRAD_TH_MM
    jag_pct  = jag_mask.sum() / jag_mask.size * 100

    print(f"[ROI] hole: {hole_pct:4.1f}%   jaggies: {jag_pct:4.1f}%")

    # ❸ 시각화 ── ROI만 자른 뒤 overlay (또는 전체에 사각형만 표시)
    # ↓ 원본 영상에도 ROI 박스를 그리고 싶다면:
    full_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_mm/scale/10, alpha=0.03),
                                 cv2.COLORMAP_TURBO)
    cv2.rectangle(full_vis, (x1,y1), (x2,y2), (255,255,255), 1)
    cv2.imshow(f'full w/ ROI, GRAD_TH_MM={GRAD_TH_MM}', full_vis)

    # ↓ ROI만 시각화
    roi_vis = cv2.applyColorMap(
        cv2.convertScaleAbs(roi_mm/scale/10, alpha=0.03), cv2.COLORMAP_TURBO)

    roi_vis[jag_mask]  = (0,   0, 255)     # jaggies = 빨강
    roi_vis[hole_mask] = (255, 0, 255)     # hole    = 마젠타
    cv2.imshow(f'ROI artefacts, GRAD_TH_MM={GRAD_TH_MM}', roi_vis)

    if cv2.waitKey(1) == 27:
        break
pipe.stop()