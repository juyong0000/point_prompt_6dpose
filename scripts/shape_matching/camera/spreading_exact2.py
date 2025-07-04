import pyrealsense2 as rs, numpy as np, cv2

#########################
# 0. RealSense 세팅
#########################
pipe = rs.pipeline()
cfg  = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
profile = pipe.start(cfg)
align   = rs.align(rs.stream.color)          # 깊이-컬러 정렬(선택)
scale   = profile.get_device()\
                .first_depth_sensor().get_depth_scale() * 1000.0  # → mm

# user-tunable
GRAD_TH_MM = 5      # 5 mm 이상 경사면 = jaggy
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

    depth_raw = np.asanyarray(dframe.get_data(),  dtype=np.uint16)   # z16 그대로
    depth_mm  = depth_raw.astype(np.float32) * scale                 # mm 스케일

    # ▣ 1) non-detectable(=0) 픽셀 마스크 & 비율 ------------------------
    hole_mask   = depth_raw == 0            # True where camera failed
    hole_pct    = hole_mask.sum() / hole_mask.size * 100
    print(f"Hole / no-depth coverage: {hole_pct:4.1f}%")

    # ▣ 2) jaggies 계산 (이전과 동일) -----------------------------------
    gx, gy = cv2.Sobel(depth_mm, cv2.CV_32F, 1, 0, ksize=3), \
             cv2.Sobel(depth_mm, cv2.CV_32F, 0, 1, ksize=3)
    grad   = np.sqrt(gx**2 + gy**2)
    jag_mask = grad > GRAD_TH_MM
    jag_pct  = jag_mask.sum() / jag_mask.size * 100

    # ▣ 3) 시각화 --------------------------------------------------------
    vis = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_mm/scale/10, alpha=0.03),
            cv2.COLORMAP_TURBO)

    vis[jag_mask]   = (0, 0, 255)    # 붉은색 = jaggies
    vis[hole_mask]  = (255, 0, 255)  # 자홍색 = no-depth
    cv2.imshow('depth + artefacts', vis)

    if cv2.waitKey(1) == 27:
        break
pipe.stop()