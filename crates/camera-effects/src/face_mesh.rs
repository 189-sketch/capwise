use anyhow::Context;
use ort::session::Session;
use ort::value::TensorRef;

const DETECTOR_BYTES: &[u8] = include_bytes!("../assets/face_detector.onnx");
const LANDMARKS_BYTES: &[u8] = include_bytes!("../assets/face_landmarks.onnx");
const DETECTOR_SIZE: usize = 128;
const LANDMARKS_SIZE: usize = 256;
const ANCHOR_COUNT: usize = 896;
const DETECTION_THRESHOLD: f32 = 0.5;
const PRESENCE_THRESHOLD: f32 = 0.5;
const ROI_SCALE: f32 = 1.5;
const RIGHT_EYE_OUTER: usize = 33;
const LEFT_EYE_OUTER: usize = 263;

pub const FACE_MESH_POINTS: usize = 478;

#[derive(Clone, Copy)]
pub struct RgbFrame<'a> {
    pub data: &'a [u8],
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

/// Image-space landmarks of the MediaPipe face mesh: x and y in pixels with
/// y pointing down, z in the same pixel scale and smaller toward the camera.
pub type FaceMeshPoints = Vec<[f32; 3]>;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Roi {
    center: [f32; 2],
    size: f32,
    rotation: f32,
}

impl Roi {
    fn to_image(self, u: f32, v: f32) -> [f32; 2] {
        let (sin, cos) = self.rotation.sin_cos();
        let x = (u / LANDMARKS_SIZE as f32 - 0.5) * self.size;
        let y = (v / LANDMARKS_SIZE as f32 - 0.5) * self.size;
        [
            self.center[0] + x * cos - y * sin,
            self.center[1] + x * sin + y * cos,
        ]
    }

    fn around(points: &[[f32; 3]]) -> Option<Self> {
        let right = points.get(RIGHT_EYE_OUTER)?;
        let left = points.get(LEFT_EYE_OUTER)?;
        let (mut min, mut max) = ([f32::INFINITY; 2], [f32::NEG_INFINITY; 2]);
        for point in points {
            for axis in 0..2 {
                min[axis] = min[axis].min(point[axis]);
                max[axis] = max[axis].max(point[axis]);
            }
        }
        let size = (max[0] - min[0]).max(max[1] - min[1]) * ROI_SCALE;
        (size.is_finite() && size > 1.).then(|| Self {
            center: [(min[0] + max[0]) / 2., (min[1] + max[1]) / 2.],
            size,
            rotation: eye_line_rotation(*right, *left),
        })
    }
}

fn eye_line_rotation(start: [f32; 3], end: [f32; 3]) -> f32 {
    (end[1] - start[1]).atan2(end[0] - start[0])
}

/// MediaPipe's two-stage face landmarker on ONNX Runtime: BlazeFace finds a
/// face once, then each frame's mesh seeds the next crop until the face is
/// lost. Calls block on CPU inference; run them on a thread with a deep stack
/// (see `INFERENCE_THREAD_STACK_SIZE` in segmentation).
pub struct FaceMesh {
    detector: Session,
    landmarks: Session,
    anchors: Vec<[f32; 2]>,
    roi: Option<Roi>,
    detector_input: Vec<f32>,
    landmarks_input: Vec<f32>,
}

impl FaceMesh {
    pub fn new() -> anyhow::Result<Self> {
        crate::segmentation::init_runtime()?;
        Ok(Self {
            detector: session(DETECTOR_BYTES).context("Failed to load the face detector")?,
            landmarks: session(LANDMARKS_BYTES).context("Failed to load the face mesh model")?,
            anchors: anchors(),
            roi: None,
            detector_input: vec![0.; DETECTOR_SIZE * DETECTOR_SIZE * 3],
            landmarks_input: vec![0.; LANDMARKS_SIZE * LANDMARKS_SIZE * 3],
        })
    }

    pub fn track(&mut self, frame: RgbFrame<'_>) -> anyhow::Result<Option<FaceMeshPoints>> {
        anyhow::ensure!(
            frame.width > 0
                && frame.height > 0
                && frame.stride >= frame.width * 3
                && frame.data.len() >= frame.stride * (frame.height - 1) + frame.width * 3,
            "Invalid face tracking frame"
        );
        let roi = match self.roi {
            Some(roi) => roi,
            None => match self.detect(frame)? {
                Some(roi) => roi,
                None => return Ok(None),
            },
        };
        let points = self.landmarks(frame, roi)?;
        self.roi = points.as_deref().and_then(Roi::around);
        Ok(points)
    }

    fn detect(&mut self, frame: RgbFrame<'_>) -> anyhow::Result<Option<Roi>> {
        let side = frame.width.max(frame.height) as f32;
        let offset = [
            (side - frame.width as f32) / 2.,
            (side - frame.height as f32) / 2.,
        ];
        let scale = side / DETECTOR_SIZE as f32;
        for (index, pixel) in self.detector_input.chunks_exact_mut(3).enumerate() {
            let x = ((index % DETECTOR_SIZE) as f32 + 0.5) * scale - offset[0] - 0.5;
            let y = ((index / DETECTOR_SIZE) as f32 + 0.5) * scale - offset[1] - 0.5;
            let rgb = sample(frame, x, y);
            for (to, from) in pixel.iter_mut().zip(rgb) {
                *to = from / 127.5 - 1.;
            }
        }
        let input = TensorRef::from_array_view((
            [1usize, DETECTOR_SIZE, DETECTOR_SIZE, 3],
            &*self.detector_input,
        ))
        .context("Failed to create the face detector input")?;
        let outputs = self
            .detector
            .run(ort::inputs![input])
            .context("Face detection failed")?;
        let (_, boxes) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("Missing face boxes")?;
        let (_, scores) = outputs[1]
            .try_extract_tensor::<f32>()
            .context("Missing face scores")?;
        anyhow::ensure!(
            boxes.len() >= ANCHOR_COUNT * 16 && scores.len() >= ANCHOR_COUNT,
            "Unexpected face detector output"
        );
        let Some((best, score)) = scores[..ANCHOR_COUNT]
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
        else {
            return Ok(None);
        };
        if sigmoid(score) < DETECTION_THRESHOLD {
            return Ok(None);
        }
        let regression = &boxes[best * 16..best * 16 + 16];
        let anchor = self.anchors[best];
        let to_image = |dx: f32, dy: f32| {
            [
                (anchor[0] + dx / DETECTOR_SIZE as f32) * side - offset[0],
                (anchor[1] + dy / DETECTOR_SIZE as f32) * side - offset[1],
            ]
        };
        let center = to_image(regression[0], regression[1]);
        let size = regression[2].max(regression[3]) / DETECTOR_SIZE as f32 * side * ROI_SCALE;
        let right_eye = to_image(regression[4], regression[5]);
        let left_eye = to_image(regression[6], regression[7]);
        Ok((size.is_finite() && size > 1.).then(|| Roi {
            center,
            size,
            rotation: eye_line_rotation(
                [right_eye[0], right_eye[1], 0.],
                [left_eye[0], left_eye[1], 0.],
            ),
        }))
    }

    fn landmarks(
        &mut self,
        frame: RgbFrame<'_>,
        roi: Roi,
    ) -> anyhow::Result<Option<FaceMeshPoints>> {
        for (index, pixel) in self.landmarks_input.chunks_exact_mut(3).enumerate() {
            let [x, y] = roi.to_image(
                (index % LANDMARKS_SIZE) as f32,
                (index / LANDMARKS_SIZE) as f32,
            );
            let rgb = sample(frame, x, y);
            for (to, from) in pixel.iter_mut().zip(rgb) {
                *to = from / 255.;
            }
        }
        let input = TensorRef::from_array_view((
            [1usize, LANDMARKS_SIZE, LANDMARKS_SIZE, 3],
            &*self.landmarks_input,
        ))
        .context("Failed to create the face mesh input")?;
        let outputs = self
            .landmarks
            .run(ort::inputs![input])
            .context("Face mesh inference failed")?;
        let (_, presence) = outputs[1]
            .try_extract_tensor::<f32>()
            .context("Missing face presence")?;
        if presence
            .first()
            .is_none_or(|logit| sigmoid(*logit) < PRESENCE_THRESHOLD)
        {
            return Ok(None);
        }
        let (_, raw) = outputs[0]
            .try_extract_tensor::<f32>()
            .context("Missing face mesh")?;
        anyhow::ensure!(
            raw.len() >= FACE_MESH_POINTS * 3,
            "Unexpected face mesh output"
        );
        let depth = roi.size / LANDMARKS_SIZE as f32;
        Ok(Some(
            raw.chunks_exact(3)
                .take(FACE_MESH_POINTS)
                .map(|point| {
                    let [x, y] = roi.to_image(point[0], point[1]);
                    [x, y, point[2] * depth]
                })
                .collect(),
        ))
    }
}

fn session(model: &[u8]) -> anyhow::Result<Session> {
    Session::builder()
        .context("Failed to create ONNX session builder")?
        .with_intra_op_spinning(false)
        .map_err(|error| anyhow::anyhow!("Failed to disable ONNX intra-op spinning: {error}"))?
        .with_inter_op_spinning(false)
        .map_err(|error| anyhow::anyhow!("Failed to disable ONNX inter-op spinning: {error}"))?
        .with_intra_threads(2)
        .map_err(|error| anyhow::anyhow!("Failed to limit face tracking threads: {error}"))?
        .commit_from_memory(model)
        .context("Failed to load the ONNX model")
}

fn anchors() -> Vec<[f32; 2]> {
    let mut anchors = Vec::with_capacity(ANCHOR_COUNT);
    for (stride, per_cell) in [(8, 2), (16, 6)] {
        let grid = DETECTOR_SIZE / stride;
        for y in 0..grid {
            for x in 0..grid {
                let center = [
                    (x as f32 + 0.5) / grid as f32,
                    (y as f32 + 0.5) / grid as f32,
                ];
                anchors.extend(std::iter::repeat_n(center, per_cell));
            }
        }
    }
    anchors
}

fn sigmoid(logit: f32) -> f32 {
    1. / (1. + (-logit.clamp(-80., 80.)).exp())
}

fn sample(frame: RgbFrame<'_>, x: f32, y: f32) -> [f32; 3] {
    if !(x > -1. && y > -1. && x < frame.width as f32 && y < frame.height as f32) {
        return [0.; 3];
    }
    let x = x.clamp(0., (frame.width - 1) as f32);
    let y = y.clamp(0., (frame.height - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = (
        (x0 + 1).min(frame.width - 1),
        (y0 + 1).min(frame.height - 1),
    );
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let at = |px: usize, py: usize, channel: usize| {
        f32::from(frame.data[py * frame.stride + px * 3 + channel])
    };
    std::array::from_fn(|channel| {
        let top = at(x0, y0, channel) * (1. - fx) + at(x1, y0, channel) * fx;
        let bottom = at(x0, y1, channel) * (1. - fx) + at(x1, y1, channel) * fx;
        top * (1. - fy) + bottom * fy
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anchors_cover_both_blazeface_grids() {
        let anchors = anchors();
        assert_eq!(anchors.len(), ANCHOR_COUNT);
        assert_eq!(anchors[0], [1. / 32., 1. / 32.]);
        assert_eq!(anchors[512], [1. / 16., 1. / 16.]);
    }

    #[test]
    fn roi_maps_crop_center_and_rotation_into_the_image() {
        let roi = Roi {
            center: [100., 50.],
            size: 64.,
            rotation: std::f32::consts::FRAC_PI_2,
        };
        assert_eq!(roi.to_image(128., 128.), [100., 50.]);
        let [x, y] = roi.to_image(256., 128.);
        assert!((x - 100.).abs() < 1e-3 && (y - 82.).abs() < 1e-3);
    }

    #[test]
    fn roi_follows_a_tilted_mesh() {
        let mut points = vec![[0.; 3]; FACE_MESH_POINTS];
        points[RIGHT_EYE_OUTER] = [10., 10., 0.];
        points[LEFT_EYE_OUTER] = [20., 20., 0.];
        let roi = Roi::around(&points).unwrap();
        assert_eq!(roi.center, [10., 10.]);
        assert_eq!(roi.size, 30.);
        assert!((roi.rotation - std::f32::consts::FRAC_PI_4).abs() < 1e-6);
    }

    #[test]
    fn sampling_outside_the_frame_is_black_and_inside_is_bilinear() {
        let data = [0, 0, 0, 200, 100, 50];
        let frame = RgbFrame {
            data: &data,
            width: 2,
            height: 1,
            stride: 6,
        };
        assert_eq!(sample(frame, -5., 0.), [0.; 3]);
        assert_eq!(sample(frame, 0.5, 0.), [100., 50., 25.]);
    }

    #[test]
    #[ignore = "needs ONNX Runtime; set ORT_DYLIB_PATH and CAP_FACE_MESH_IMAGE"]
    fn tracks_a_real_face_and_reuses_the_mesh_crop() {
        let path = std::env::var("CAP_FACE_MESH_IMAGE").unwrap();
        let ppm = std::fs::read(path).unwrap();
        let mut fields = ppm
            .split(|byte| byte.is_ascii_whitespace())
            .filter(|f| !f.is_empty());
        assert_eq!(fields.next(), Some(&b"P6"[..]));
        let mut number = || -> usize {
            std::str::from_utf8(fields.next().unwrap())
                .unwrap()
                .parse()
                .unwrap()
        };
        let (width, height, _) = (number(), number(), number());
        let data = &ppm[ppm.len() - width * height * 3..];
        let frame = RgbFrame {
            data,
            width,
            height,
            stride: width * 3,
        };
        let mut mesh = FaceMesh::new().unwrap();
        let first = mesh.track(frame).unwrap().expect("face");
        assert_eq!(first.len(), FACE_MESH_POINTS);
        let roi = mesh.roi.expect("mesh crop");
        let second = mesh.track(frame).unwrap().expect("tracked face");
        let drift = first
            .iter()
            .zip(&second)
            .map(|(a, b)| (a[0] - b[0]).hypot(a[1] - b[1]))
            .fold(0_f32, f32::max);
        assert!(drift < roi.size * 0.05, "drift {drift}");
        println!("{:?} {:?}", first[RIGHT_EYE_OUTER], first[LEFT_EYE_OUTER]);
    }
}
