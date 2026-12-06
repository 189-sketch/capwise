/// One tracked face in the units Apple Vision reports. The animator's filters
/// and thresholds were tuned against Vision, so every tracker maps into them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct FaceObservation {
    pub yaw: Option<f32>,
    pub pitch: Option<f32>,
    pub roll: Option<f32>,
    pub eyes: [Option<f32>; 2],
    pub lip_gap: Option<f64>,
    pub mouth_width: Option<f64>,
}

/// Lid and lip contours in an isotropic frame with y pointing up.
pub(crate) struct FaceContours<'a> {
    pub left_eye: &'a [[f64; 2]],
    pub right_eye: &'a [[f64; 2]],
    pub outer_lips: &'a [[f64; 2]],
    pub inner_lips: &'a [[f64; 2]],
}

impl FaceContours<'_> {
    pub fn measure(&self) -> FaceObservation {
        let center = |points: &[[f64; 2]]| {
            (!points.is_empty()).then(|| {
                let (x, y) = points
                    .iter()
                    .fold((0., 0.), |(x, y), point| (x + point[0], y + point[1]));
                [x / points.len() as f64, y / points.len() as f64]
            })
        };
        let axis = center(self.left_eye)
            .zip(center(self.right_eye))
            .and_then(|(left, right)| {
                let dx = right[0] - left[0];
                let dy = right[1] - left[1];
                let length = dx.hypot(dy);
                (length > 0.05).then(|| ([dx / length, dy / length], length))
            });
        let (horizontal, eye_distance) = axis.unwrap_or(([1., 0.], 0.));
        let shape = |points: &[[f64; 2]]| {
            if points.len() < 3 {
                return None;
            }
            let project = |point: &[f64; 2]| {
                [
                    point[0] * horizontal[0] + point[1] * horizontal[1],
                    point[1] * horizontal[0] - point[0] * horizontal[1],
                ]
            };
            let (mut left, mut right, mut bottom, mut top) = (
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::INFINITY,
                f64::NEG_INFINITY,
            );
            let mut previous = project(points.last()?);
            let mut area = 0.;
            for point in points {
                let [x, y] = project(point);
                left = left.min(x);
                right = right.max(x);
                bottom = bottom.min(y);
                top = top.max(y);
                area += previous[0] * y - previous[1] * x;
                previous = [x, y];
            }
            Some((right - left, top - bottom, area.abs() * 0.5))
        };
        let eye_ratio = |points| {
            shape(points)
                .filter(|(width, _, _)| *width > 0.001)
                .map(|(width, height, _)| (height / width) as f32)
        };
        let outer_width = shape(self.outer_lips).map(|(width, _, _)| width);
        FaceObservation {
            yaw: None,
            pitch: None,
            roll: None,
            eyes: [eye_ratio(self.left_eye), eye_ratio(self.right_eye)],
            lip_gap: outer_width.zip(shape(self.inner_lips)).map(
                |(outer, (width, height, area))| {
                    (0.6 * height + 0.4 * area / width.max(0.001)) / outer.max(0.001)
                },
            ),
            mouth_width: outer_width
                .filter(|_| eye_distance > 0.05)
                .map(|width| width / eye_distance),
        }
    }
}

#[cfg(any(windows, test))]
pub(crate) mod mesh {
    use super::{FaceContours, FaceObservation};

    const LEFT_EYE: [usize; 16] = [
        263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249,
    ];
    const RIGHT_EYE: [usize; 16] = [
        33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7,
    ];
    const OUTER_LIPS: [usize; 20] = [
        61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
    ];
    const INNER_LIPS: [usize; 20] = [
        78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
    ];
    const RIGHT_EYE_OUTER: usize = 33;
    const LEFT_EYE_OUTER: usize = 263;
    const NOSE_TIP: usize = 1;
    const RIGHT_CHEEK: usize = 234;
    const LEFT_CHEEK: usize = 454;
    const FOREHEAD: usize = 10;
    const CHIN: usize = 152;

    /// Maps MediaPipe face mesh landmarks (image pixels, y down) onto Vision's
    /// scale. The gains are least-squares fits of both trackers on the same
    /// 550 webcam and portrait frames (2026-12-05): correlation 0.97 for roll,
    /// 0.93 yaw, 0.83 pitch, 0.95 lip gap and 0.89 eye openness.
    pub(crate) fn observe(points: &[[f32; 3]]) -> Option<FaceObservation> {
        let point = |index: usize| points.get(index).copied();
        let right = point(RIGHT_EYE_OUTER)?;
        let left = point(LEFT_EYE_OUTER)?;
        let image_roll = f64::from(left[1] - right[1]).atan2(f64::from(left[0] - right[0]));
        let (sin, cos) = (-image_roll).sin_cos();
        let level = |[x, y, z]: [f32; 3]| {
            let (x, y) = (f64::from(x), f64::from(y));
            [x * cos - y * sin, x * sin + y * cos, f64::from(z)]
        };
        let [nose, right_cheek, left_cheek, forehead, chin] =
            [NOSE_TIP, RIGHT_CHEEK, LEFT_CHEEK, FOREHEAD, CHIN]
                .map(|index| point(index).map(level));
        let (nose, right_cheek, left_cheek, forehead, chin) =
            (nose?, right_cheek?, left_cheek?, forehead?, chin?);
        let face_width = (left_cheek[0] - right_cheek[0]).abs();
        let face_height = (chin[1] - forehead[1]).abs();
        if face_width < 1. || face_height < 1. {
            return None;
        }
        let yaw = (nose[0] - (right_cheek[0] + left_cheek[0]) / 2.) / face_width * 1.375;
        let pitch = (chin[2] - forehead[2]).atan2(chin[1] - forehead[1]) * 0.99 - 0.03;
        let contour = |indices: &[usize]| -> Option<Vec<[f64; 2]>> {
            indices
                .iter()
                .map(|index| {
                    point(*index)
                        .map(|[x, y, _]| [f64::from(x) / face_height, -f64::from(y) / face_height])
                })
                .collect()
        };
        let (left_eye, right_eye) = (contour(&LEFT_EYE)?, contour(&RIGHT_EYE)?);
        let (outer_lips, inner_lips) = (contour(&OUTER_LIPS)?, contour(&INNER_LIPS)?);
        let measured = FaceContours {
            left_eye: &left_eye,
            right_eye: &right_eye,
            outer_lips: &outer_lips,
            inner_lips: &inner_lips,
        }
        .measure();
        Some(FaceObservation {
            yaw: Some(yaw as f32),
            pitch: Some(pitch as f32),
            roll: Some((-0.86 * image_roll) as f32),
            eyes: measured
                .eyes
                .map(|ratio| ratio.map(|ratio| 0.72 * ratio + 0.06)),
            lip_gap: measured.lip_gap.map(|gap| 1.155 * gap - 0.025),
            mouth_width: measured.mouth_width,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ellipse(center: [f64; 2], radius: [f64; 2], count: usize) -> Vec<[f64; 2]> {
        (0..count)
            .map(|index| {
                let angle = std::f64::consts::TAU * index as f64 / count as f64;
                [
                    center[0] + radius[0] * angle.cos(),
                    center[1] + radius[1] * angle.sin(),
                ]
            })
            .collect()
    }

    #[test]
    fn contours_measure_eye_and_mouth_openness() {
        let left_eye = ellipse([-0.2, 0.6], [0.06, 0.018], 16);
        let right_eye = ellipse([0.2, 0.6], [0.06, 0.018], 16);
        let outer_lips = ellipse([0., 0.2], [0.17, 0.06], 20);
        let closed = ellipse([0., 0.2], [0.13, 0.], 20);
        let open = ellipse([0., 0.2], [0.13, 0.05], 20);
        let measure = |inner_lips: &[[f64; 2]]| {
            FaceContours {
                left_eye: &left_eye,
                right_eye: &right_eye,
                outer_lips: &outer_lips,
                inner_lips,
            }
            .measure()
        };
        let closed = measure(&closed);
        let open = measure(&open);
        assert!((closed.eyes[0].unwrap() - 0.3).abs() < 0.01);
        assert!((closed.mouth_width.unwrap() - 0.85).abs() < 0.01);
        assert!(closed.lip_gap.unwrap() < 0.01);
        assert!((open.lip_gap.unwrap() - 0.27).abs() < 0.01);
    }

    #[test]
    fn mesh_pose_signs_follow_vision() {
        let mut points = vec![[0_f32; 3]; 478];
        let place = |points: &mut Vec<[f32; 3]>, indices: &[usize], center: [f32; 2]| {
            for (offset, index) in indices.iter().enumerate() {
                let angle = std::f32::consts::TAU * offset as f32 / indices.len() as f32;
                points[*index] = [
                    center[0] + 8. * angle.cos(),
                    center[1] + 3. * angle.sin(),
                    0.,
                ];
            }
        };
        place(
            &mut points,
            &[33, 246, 161, 160, 159, 158, 157, 173],
            [80., 100.],
        );
        place(
            &mut points,
            &[263, 466, 388, 387, 386, 385, 384, 398],
            [120., 100.],
        );
        points[33] = [70., 100., 0.];
        points[263] = [130., 100., 0.];
        points[234] = [50., 120., 0.];
        points[454] = [150., 120., 0.];
        points[10] = [100., 60., 0.];
        points[152] = [100., 180., 0.];
        points[1] = [110., 130., 0.];
        let observation = mesh::observe(&points).unwrap();
        assert!(observation.yaw.unwrap() > 0.1);
        assert!(observation.roll.unwrap().abs() < 1e-6);

        let tilted: Vec<_> = points
            .iter()
            .map(|[x, y, z]| [*x, y + 0.2 * x, *z])
            .collect();
        assert!(mesh::observe(&tilted).unwrap().roll.unwrap() < -0.1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "needs ONNX Runtime; set ORT_DYLIB_PATH, CAP_AVATAR_FRAMES and CAP_AVATAR_OUT"]
    fn mesh_tracking_drives_the_character_on_real_footage() {
        let frames = std::env::var("CAP_AVATAR_FRAMES").unwrap();
        let out = std::path::PathBuf::from(std::env::var("CAP_AVATAR_OUT").unwrap());
        let mut paths: Vec<_> = std::fs::read_dir(frames)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        let mut mesh = cap_camera_effects::FaceMesh::new().unwrap();
        let mut animator = super::super::animator::Animator::new();
        let (mut tracked, mut mouth_peak) = (0, 0_f32);
        for (index, path) in paths.iter().enumerate() {
            let image = image::open(path).unwrap().to_rgb8();
            animator.advance(index as f64 / 30.);
            let points = mesh
                .track(cap_camera_effects::RgbFrame {
                    data: image.as_raw(),
                    width: image.width() as usize,
                    height: image.height() as usize,
                    stride: image.width() as usize * 3,
                })
                .unwrap();
            let observation = points.as_deref().and_then(mesh::observe);
            tracked += usize::from(observation.is_some());
            if let Some(observation) = observation {
                mouth_peak = mouth_peak.max(observation.lip_gap.unwrap_or(0.) as f32);
            }
            animator.observe(Ok(observation));
            let canvas = animator
                .draw(
                    super::super::AvatarKind::Cat,
                    false,
                    image.width() as usize,
                    image.height() as usize,
                )
                .unwrap();
            canvas
                .save_png(out.join(format!("a{index:04}.png")))
                .unwrap();
        }
        assert!(
            tracked * 10 >= paths.len() * 9,
            "tracked {tracked}/{}",
            paths.len()
        );
        assert!(mouth_peak > 0.15, "mouth peak {mouth_peak}");
    }
}
