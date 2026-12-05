# Face tracking models

`face_detector.onnx` and `face_landmarks.onnx` are the BlazeFace short-range
detector and the face landmarks detector from Google's MediaPipe Face Landmarker
(`face_landmarker.task`, float16, published at
https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task).

They were converted from TFLite to ONNX with tf2onnx 1.17.0 (opset 17) on
2026-12-05. Conversion expands the float16 weights to float32; the graphs are
otherwise unchanged.

Copyright 2023 The MediaPipe Authors. Licensed under the Apache License,
Version 2.0: https://www.apache.org/licenses/LICENSE-2.0
