use super::{
    AvatarKind, Pose,
    face::FaceObservation,
    paint::Portrait,
    tracking::{EyeFilter, HeadFilter},
};
use anyhow::Context;
use std::time::Instant;

pub(crate) const CANVAS_HEIGHT: u32 = 640;
const TRACKING_INTERVAL: f64 = 0.025;

pub(crate) struct Animator {
    portrait: Portrait,
    pose: Pose,
    target: Pose,
    start: Instant,
    now: Instant,
    dt: f64,
    last_tracking: Option<f64>,
    last_frame: Option<(Instant, f64)>,
    frame_clock: f64,
    head_filter: HeadFilter,
    eyes: [EyeFilter; 2],
    neutral_mouth_width: Option<f64>,
    last_face: Option<Instant>,
    tracking_active: bool,
}

impl Animator {
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            portrait: Portrait::new(),
            pose: Pose::default(),
            target: Pose::default(),
            start: now,
            now,
            dt: 1. / 30.,
            last_tracking: None,
            last_frame: None,
            frame_clock: 0.,
            head_filter: HeadFilter::default(),
            eyes: [EyeFilter::default(), EyeFilter::default()],
            neutral_mouth_width: None,
            last_face: None,
            tracking_active: false,
        }
    }

    /// Starts a camera frame captured at `pts` seconds and returns whether
    /// the face should be tracked on it.
    pub fn advance(&mut self, pts: f64) -> bool {
        let now = Instant::now();
        self.dt = self
            .last_frame
            .replace((now, pts))
            .map_or(1. / 30., |(last, previous_pts)| {
                let capture_interval = pts - previous_pts;
                if capture_interval.is_finite() && capture_interval > 0. {
                    capture_interval
                } else {
                    now.saturating_duration_since(last).as_secs_f64()
                }
            });
        self.now = now;
        self.frame_clock += self.dt.max(0.001);
        let due = self
            .last_tracking
            .is_none_or(|last| self.frame_clock - last >= TRACKING_INTERVAL);
        if due {
            self.last_tracking = Some(self.frame_clock);
        }
        due
    }

    pub fn observe(&mut self, observation: anyhow::Result<Option<FaceObservation>>) {
        match observation {
            Ok(Some(face)) => {
                if !self.tracking_active {
                    tracing::info!("Cartoon camera face tracking active");
                    self.tracking_active = true;
                }
                let mut pose = self.pose_from(face);
                [pose.yaw, pose.pitch, pose.roll] = self.head_filter.update(
                    [pose.yaw, pose.pitch, pose.roll],
                    [self.pose.yaw, self.pose.pitch, self.pose.roll],
                    self.frame_clock,
                );
                self.target = pose;
                self.last_face = Some(self.now);
            }
            Ok(None) => {}
            Err(error) => tracing::debug!("{error:#}"),
        }
    }

    fn pose_from(&mut self, face: FaceObservation) -> Pose {
        let [left_filter, right_filter] = &mut self.eyes;
        let left_eye = left_filter.update(face.eyes[0], self.frame_clock);
        let right_eye = right_filter.update(face.eyes[1], self.frame_clock);
        let mouth = face
            .lip_gap
            .map_or(0., |gap| ((gap - 0.032) / 0.37).clamp(0., 1.));
        let mouth_width = face
            .mouth_width
            .filter(|ratio| (0.32..=1.40).contains(ratio))
            .map_or(0., |ratio| {
                if mouth < 0.08 {
                    let neutral = self.neutral_mouth_width.get_or_insert(ratio);
                    *neutral += (ratio - *neutral) * 0.045;
                }
                let neutral = self.neutral_mouth_width.unwrap_or(0.76);
                ((ratio / neutral - 1.) / 0.30).clamp(-1., 1.)
            });
        Pose {
            yaw: face.yaw.map_or(self.target.yaw, |yaw| yaw / 0.70),
            pitch: face.pitch.map_or(self.target.pitch, |pitch| pitch / 0.52),
            roll: face.roll.map_or(self.target.roll, |roll| -roll),
            left_eye,
            right_eye,
            mouth: mouth as f32,
            mouth_width: mouth_width as f32,
            smile: 0.,
        }
    }

    /// Draws the character for the current frame on an opaque RGBA canvas
    /// `CANVAS_HEIGHT` tall with the camera's aspect ratio.
    pub fn draw(
        &mut self,
        kind: AvatarKind,
        split: bool,
        width: usize,
        height: usize,
    ) -> anyhow::Result<tiny_skia::Pixmap> {
        let now = self.now;
        let elapsed = now.saturating_duration_since(self.start).as_secs_f32();
        let missing = self.last_face.map_or(f32::INFINITY, |last| {
            now.saturating_duration_since(last).as_secs_f32()
        });
        let mut target = self.target;
        if missing > 0.09 {
            target.mouth = 0.;
            target.mouth_width = 0.;
        }
        if missing > 0.24 {
            if self.tracking_active {
                tracing::info!("Cartoon camera holding neutral pose without a tracked face");
                self.tracking_active = false;
            }
            let weight = 1. - ((missing - 0.24) / 0.42).clamp(0., 1.);
            target.yaw *= weight;
            target.pitch *= weight;
            target.roll *= weight;
            let blink = ((elapsed % 4.3 - 0.13).abs() / 0.075).clamp(0., 1.);
            target.left_eye = blink;
            target.right_eye = blink;
        }
        self.pose.approach(target, self.dt.clamp(0.001, 0.1) as f32);
        self.portrait.draw(kind, self.pose, elapsed, split);
        let canvas_height = CANVAS_HEIGHT as f32;
        let small_width = (canvas_height * width as f32 / height.max(1) as f32)
            .round()
            .clamp(1., 2560.) as u32;
        let mut canvas = tiny_skia::Pixmap::new(small_width, CANVAS_HEIGHT)
            .context("Invalid camera dimensions")?;
        let color = self
            .portrait
            .pixels
            .pixel(0, 0)
            .context("Missing portrait")?
            .demultiply();
        canvas.fill(tiny_skia::Color::from_rgba8(
            color.red(),
            color.green(),
            color.blue(),
            255,
        ));
        canvas.draw_pixmap(
            0,
            0,
            self.portrait.pixels.as_ref(),
            &tiny_skia::PixmapPaint::default(),
            tiny_skia::Transform::from_translate((small_width as f32 - canvas_height) / 2., 0.),
            None,
        );
        Ok(canvas)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracking_is_throttled_by_capture_time() {
        let mut animator = Animator::new();
        assert!(animator.advance(10.));
        assert!(!animator.advance(10.01));
        assert!(animator.advance(10.04));
    }

    #[test]
    fn an_observed_face_moves_the_drawn_pose() {
        let mut animator = Animator::new();
        animator.advance(0.);
        animator.observe(Ok(Some(FaceObservation {
            yaw: Some(0.35),
            eyes: [Some(0.28), Some(0.28)],
            lip_gap: Some(0.4),
            mouth_width: Some(0.8),
            ..FaceObservation::default()
        })));
        assert!(animator.target.yaw > 0.);
        assert!(animator.target.mouth > 0.9);
        let canvas = animator.draw(AvatarKind::Cat, false, 1280, 720).unwrap();
        assert_eq!((canvas.width(), canvas.height()), (1138, CANVAS_HEIGHT));
        assert!(canvas.pixels().iter().all(|pixel| pixel.alpha() == 255));
    }
}
