# Point Prompt 6D Pose Estimation

RealSense D455 카메라를 사용한 실시간 interactive 객체 segmentation 및 6D pose estimation 시스템

## ✨ 주요 특징

- 🖱️ **Interactive Point Prompt**: 클릭으로 객체 선택
- ⚡ **FastSAM Segmentation**: 실시간 객체 분할 (0.04초)
- 🎯 **Shape Recognition**: Cylinder, Plane, Sphere 인식
- 🔧 **최적화된 성능**: NumPy vectorization으로 ~0.5초 shape fitting
- 📦 **6D Pose Output**: 위치 + 방향 (transformation matrix)
- 🤖 **Grasp Planner 통합 가능**: CoAS-Net, DexNet, Suction Net 연결 지원

## 🚀 Quick Start

### 설치

```bash
# Conda 환경 생성 (권장)
conda env create -f environment.yml
conda activate point_prompt_test

# 또는 pip 사용
pip install -r requirements.txt
```

### 실행

```bash
python interactive_segmentation.py
```

**사용법**:
1. RealSense 카메라 연결
2. 프로그램 실행 → RGB 이미지 표시
3. 객체 클릭 → FastSAM segmentation + Shape recognition 실행
4. 결과: 6D pose (위치, 방향, 크기)

## 📁 프로젝트 구조

```
point_prompt_6dpose/
│
├── interactive_segmentation.py    # ⭐ 메인 프로그램
│
├── lib/                            # 핵심 라이브러리
│   ├── fastsam/                   # FastSAM 모듈
│   ├── shape_matching/
│   │   └── shape_recognition/
│   │       ├── shape_recog_for_vis.py  # ⭐ 최적화된 shape recognition
│   │       └── shape_recognition.py    # (autowrap 버전)
│   ├── SE3.py, SO3.py             # 변환 행렬 유틸리티
│   ├── pose_msg.py                # 데이터 구조
│   └── utils.py
│
├── scripts/                        # 호환성을 위한 스크립트
│   ├── fastsam/
│   ├── pose_msg.py
│   └── shape_matching/
│
├── FastSAM-x.pt                   # FastSAM 모델 가중치
├── requirements.txt
├── environment.yml
└── README.md
```

## ⚡ 성능

| 단계 | 시간 | 설명 |
|------|------|------|
| **FastSAM Segmentation** | ~0.04초 | 전체 이미지 마스크 생성 (캐싱) |
| **Mask 선택** | ~0.001초 | 클릭 포인트에 해당하는 마스크 찾기 |
| **Point Cloud 생성** | ~0.03초 | Depth + RGB → 3D 포인트 클라우드 |
| **Shape Recognition** | ~0.5초 | Cylinder/Plane/Sphere fitting (최적화됨) |
| **전체 파이프라인** | **~0.6초** | 클릭부터 6D pose까지 |

### 최적화 내역

**Shape Recognition 최적화 (shape_recog_for_vis.py:477-550)**:
- **이전**: Python for loop로 2500+ 함수 호출 → 18초
- **현재**: NumPy vectorization (한 번 호출) → **0.5초**
- **개선**: **36배 속도 향상**

```python
# 최적화 전 (느림)
jacobian = np.array([lambdified_func(*row) for row in points])  # 2500번 호출

# 최적화 후 (빠름)
result = lambdified_func(points[:,0], points[:,1], ...)  # 1번 호출
jacobian = np.vstack(result).T
```

## 🔌 Grasp Planner 통합

이 시스템은 point prompt를 통해 얻은 객체의 6D pose를 grasp planner에 전달하여 로봇 파지 계획에 사용할 수 있습니다.

### 지원하는 Grasp Planners

- **CoAS-Net**: Contact-based grasp synthesis
- **DexNet**: Data-driven grasp planning
- **Suction Net**: Suction-based grasp planning

### 통합 방법

#### 1️⃣ 코드 수정 위치

**파일**: `interactive_segmentation.py`

**수정 위치**: `process_click()` 메소드 (line 380-450)

```python
def process_click(self, x, y):
    # ... (FastSAM segmentation + Shape recognition)

    # 6D pose 결과
    geometry = self.shape_recognizer.shape_recognition(...)

    # ⭐ 여기에 grasp planner 연결
    grasp_pose = self.plan_grasp(geometry, obj_pcd, transformation)

    return geometry
```

#### 2️⃣ Grasp Planner 함수 추가

**파일**: `interactive_segmentation.py`에 클래스 메소드 추가

```python
class InteractiveSegmentation:
    def __init__(self):
        # ... 기존 초기화 코드 ...

        # Grasp planner 초기화
        self.grasp_planner_type = "coas"  # "coas", "dexnet", "suction"
        self.init_grasp_planner()

    def init_grasp_planner(self):
        """Grasp planner 초기화"""
        if self.grasp_planner_type == "coas":
            # CoAS-Net 모델 로드
            import sys
            sys.path.append("path/to/CoAS-Net")
            from coas_net import CoASNet
            self.grasp_model = CoASNet(model_path="coas_weights.pth")

        elif self.grasp_planner_type == "dexnet":
            # DexNet 모델 로드
            from dexnet.grasping import GraspPlanner
            self.grasp_model = GraspPlanner(model_path="dexnet_weights.h5")

        elif self.grasp_planner_type == "suction":
            # Suction Net 모델 로드
            from suction_net import SuctionPlanner
            self.grasp_model = SuctionPlanner(model_path="suction_weights.pth")

    def plan_grasp(self, geometry_info, point_cloud, transformation):
        """
        6D pose 정보를 기반으로 grasp pose 계획

        Args:
            geometry_info: shape recognition 결과
                - type: 'cylinder', 'plane', 'sphere'
                - radius, height, length, width 등
            point_cloud: Open3D PointCloud 객체
            transformation: 4x4 transformation matrix

        Returns:
            grasp_pose: 6D grasp pose (position + orientation)
        """
        # Point cloud를 numpy array로 변환
        points = np.asarray(point_cloud.points)
        colors = np.asarray(point_cloud.colors) if point_cloud.has_colors() else None
        normals = np.asarray(point_cloud.normals) if point_cloud.has_normals() else None

        if self.grasp_planner_type == "coas":
            # CoAS-Net: Contact-based approach
            # Input: point cloud + object center
            object_center = transformation[:3, 3]
            grasp_pose = self.grasp_model.predict(
                points=points,
                center=object_center,
                geometry_type=geometry_info['type']
            )

        elif self.grasp_planner_type == "dexnet":
            # DexNet: 깊이 이미지 기반
            # Depth image crop around object
            depth_crop = self.crop_depth_image(self.current_depth, transformation)
            grasp_pose = self.grasp_model.plan_grasp(
                depth_image=depth_crop,
                camera_intrinsics=self.camera.intrinsics
            )

        elif self.grasp_planner_type == "suction":
            # Suction Net: 평면 감지 기반
            # Normals 사용하여 평평한 표면 찾기
            if normals is not None:
                grasp_pose = self.grasp_model.find_suction_points(
                    points=points,
                    normals=normals,
                    geometry_info=geometry_info
                )

        # Grasp pose 시각화
        self.visualize_grasp(grasp_pose, point_cloud)

        return grasp_pose

    def visualize_grasp(self, grasp_pose, point_cloud):
        """Grasp pose 시각화 (gripper frame)"""
        import copy

        # Gripper coordinate frame
        gripper_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=0.05, origin=grasp_pose[:3, 3]
        )
        gripper_frame.rotate(grasp_pose[:3, :3])

        # 시각화
        vis_pcd = copy.deepcopy(point_cloud)
        o3d.visualization.draw_geometries(
            [vis_pcd, gripper_frame],
            window_name="Grasp Visualization"
        )
```

#### 3️⃣ process_click 수정

```python
def process_click(self, x, y):
    # ... (기존 코드: FastSAM + Shape recognition)

    # Step 5: Grasp Planning (추가)
    print("\n🤖 Step 5: Planning grasp pose...")
    grasp_start = time.time()

    grasp_pose = self.plan_grasp(
        geometry_info=geometry,
        point_cloud=obj_pcd,
        transformation=transformation
    )

    grasp_time = time.time() - grasp_start
    print(f"   ✅ Grasp planned in {grasp_time:.3f}s")
    print(f"   Grasp position: {grasp_pose[:3, 3]}")
    print(f"   Grasp orientation: {grasp_pose[:3, :3]}")

    # 타이밍 요약에 추가
    print(f"   Step 5 (Grasp planning):    {grasp_time:.3f}s")

    return geometry
```

### 데이터 흐름

```
User Click (x, y)
    ↓
FastSAM Segmentation (0.04s)
    ↓
Mask Selection (0.001s)
    ↓
Point Cloud Generation (0.03s)
    ↓
Shape Recognition (0.5s)
    → type: cylinder/plane/sphere
    → transformation: 4x4 matrix
    → radius, height, etc.
    ↓
Grasp Planning (0.1-0.5s)  ⭐ 여기서 추가
    → CoAS-Net: contact points
    → DexNet: antipodal grasps
    → Suction Net: suction points
    ↓
Grasp Pose (6D)
    → position [x, y, z]
    → orientation [R_3x3]
```

### 전달되는 정보

Grasp planner에 전달되는 정보:

1. **Point Cloud** (Open3D format):
   - XYZ coordinates
   - RGB colors (optional)
   - Normals (optional)

2. **Geometry Info** (dict):
   ```python
   {
       'type': 'cylinder' | 'plane' | 'sphere',
       'transformation': np.ndarray (4x4),  # Object pose
       'radius': float,                      # For cylinder/sphere
       'height': float,                      # For cylinder
       'length': float,                      # For plane
       'width': float                        # For plane
   }
   ```

3. **Camera Info**:
   - Intrinsics (fx, fy, cx, cy)
   - Depth image
   - RGB image

### 예제: CoAS-Net 통합

```python
# CoAS-Net 통합 예제
import torch
from coas_net.models import CoASNet

class InteractiveSegmentation:
    def init_grasp_planner(self):
        # CoAS-Net 모델 로드
        self.grasp_model = CoASNet()
        self.grasp_model.load_state_dict(
            torch.load("path/to/coas_net_weights.pth")
        )
        self.grasp_model.eval()

    def plan_grasp(self, geometry_info, point_cloud, transformation):
        # Point cloud 전처리
        points = torch.from_numpy(
            np.asarray(point_cloud.points)
        ).float()

        # Object center from transformation
        center = transformation[:3, 3]

        # CoAS-Net inference
        with torch.no_grad():
            grasp_candidates = self.grasp_model(
                points.unsqueeze(0),  # Batch dimension
                center=torch.from_numpy(center).float()
            )

        # Best grasp 선택
        grasp_pose = self.select_best_grasp(grasp_candidates)

        return grasp_pose
```

## 🔧 요구사항

- Python 3.9+
- Intel RealSense camera
- CUDA GPU (권장)

**핵심 라이브러리**:
- PyTorch, torchvision
- Open3D
- OpenCV
- pyrealsense2
- numpy, scipy, sympy
- ultralytics (FastSAM)

## 📊 시스템 아키텍처

```
RealSense Camera
        ↓
[RGB Image] + [Depth Image]
        ↓
User Click (x, y) → Point Prompt
        ↓
FastSAM Segmentation
        ↓
Mask → Point Cloud
        ↓
Shape Recognition (Optimized)
    ├─ Cylinder Fitting
    ├─ Plane Fitting
    └─ Sphere Fitting
        ↓
6D Pose (4x4 Matrix)
        ↓
(Optional) Grasp Planning
    ├─ CoAS-Net
    ├─ DexNet
    └─ Suction Net
        ↓
Grasp Pose (6D)
```

## 🎯 주요 코드 위치

| 기능 | 파일 | 라인 |
|------|------|------|
| 메인 프로그램 | `interactive_segmentation.py` | - |
| Point prompt 처리 | `interactive_segmentation.py` | 380-450 |
| FastSAM integration | `interactive_segmentation.py` | 200-250 |
| Shape recognition | `lib/shape_matching/shape_recognition/shape_recog_for_vis.py` | - |
| Cylinder fitting (최적화) | `shape_recog_for_vis.py` | 477-550 |
| Jacobian 계산 (vectorized) | `shape_recog_for_vis.py` | 481-488, 545-550 |

## 🐛 Troubleshooting

### RealSense 연결 오류
```bash
# RealSense 장치 확인
rs-enumerate-devices

# 권한 문제 시
sudo usermod -a -G plugdev $USER
```

### OOM (Out of Memory) 에러
- `interactive_segmentation.py` line 360: `workers=4`를 더 낮은 값으로 조정

### Shape recognition 느림
- 현재 버전은 이미 최적화됨 (0.5초)
- `shape_recog_for_vis.py`의 NumPy vectorization 확인

## 📄 License

Apache 2.0 (from FastSAM)

## 🔗 참고

- [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM) - Fast Segment Anything Model
- [Open3D](http://www.open3d.org/) - 3D data processing
- [Intel RealSense](https://www.intelrealsense.com/) - Depth camera SDK
