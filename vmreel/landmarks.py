"""Stage 3: face landmarks, used to put the eyes on the reel window.

MediaPipe's face landmarker returns 478 points per face; points 468 and 473
are the iris centres. A photograph without a detectable face yields an empty
list and the focus falls back to ``focus.point``.
"""

from __future__ import annotations

import urllib.request

import numpy as np
from PIL import Image

from .scene import REPO, Scene

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/"
    "face_landmarker.task"
)
IRIS = (468, 473)


def model_path():
    path = REPO / "checkpoints" / "face_landmarker.task"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def detect(rgb8: np.ndarray, max_faces: int = 6) -> list[dict]:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path())),
        num_faces=max_faces,
        min_face_detection_confidence=0.4,
    )
    faces = []
    with vision.FaceLandmarker.create_from_options(options) as detector:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb8))
        result = detector.detect(image)
    h, w = rgb8.shape[:2]
    for landmarks in result.face_landmarks:
        pts = np.array([[p.x * w - 0.5, p.y * h - 0.5] for p in landmarks])
        faces.append(
            {
                "pupils": [pts[i].round(2).tolist() for i in IRIS],
                "box": [*pts.min(0).round(1).tolist(), *pts.max(0).round(1).tolist()],
                "nose": pts[4].round(2).tolist(),
            }
        )
    return faces


def run(scene: Scene) -> dict:
    rgb8 = np.asarray(Image.open(scene.work / "image.png").convert("RGB"))
    note = None
    try:
        faces = detect(rgb8)
    except Exception as error:  # a missing model or library must not stop a landscape scene
        faces, note = [], f"face detection unavailable: {error}"
    scene.save_json("landmarks.json", {"faces": faces, "note": note})
    geo = scene.geometry
    return {
        "faces": len(faces),
        "pupils_source_xy": [
            [[round(float(v), 1) for v in geo.to_source(p)] for p in face["pupils"]] for face in faces
        ],
        "note": note,
    }
