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
GRAD_TH_MM = 15      # 5 mm 이상 경사면 = jaggy
PLANE_WIN  = 15     # N×N 평면 적합 창
VISUALIZE  = True

#########################
# 1. 프레임 루프
#########################
while True:
    frames = align.process(pipe.wait_for_frames())
    dframe = frames.get_depth_frame()
    if not dframe: continue
    depth  = np.asanyarray(dframe.get_data(), dtype=np.float32) * scale

    # -- 방법 A: Sobel 기울기 --
    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx**2 + gy**2)
    mask = grad > GRAD_TH_MM          # jaggies 픽셀 마스크

    # -- 방법 B: 로컬 평면 잔차 (선택) --
    # plane_residual = depth - cv2.blur(depth, (PLANE_WIN, PLANE_WIN))
    # mask = np.abs(plane_residual) > GRAD_TH_MM

    # -- 후처리 & 통계 --
    mask = cv2.medianBlur(mask.astype(np.uint8)*255, 3)
    # jag_pct = mask.sum() / mask.size * 100
    jag_pct = mask.sum() / 255 / mask.size * 100

    print(f"Jaggies coverage: {jag_pct:4.1f}%")
    
    if VISUALIZE:
        vis = cv2.applyColorMap(
            cv2.convertScaleAbs(depth/scale/10, alpha=0.03), cv2.COLORMAP_TURBO
        )
        vis[mask>0] = (0,0,255)  # 빨간색 overlay
        cv2.imshow('depth w/ jaggies', vis)
        if cv2.waitKey(1)==27: break

pipe.stop()
