use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(any(target_os = "macos", windows, test))]
mod animator;
#[cfg(any(target_os = "macos", windows, test))]
mod cat;
#[cfg(any(target_os = "macos", windows, test))]
mod face;
#[cfg(any(target_os = "macos", windows, test))]
mod idle_body;
#[cfg(any(target_os = "macos", windows, test))]
mod illustrated;
#[cfg(any(target_os = "macos", windows, test))]
mod layers;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(any(target_os = "macos", windows, test))]
mod motion;
#[cfg(any(target_os = "macos", windows, test))]
mod paint;
#[cfg(any(target_os = "macos", windows, test))]
mod tracking;
#[cfg(any(target_os = "macos", windows, test))]
mod views;
#[cfg(windows)]
mod win;

#[cfg(target_os = "macos")]
pub(crate) use macos::AvatarWorker;
#[cfg(windows)]
pub(crate) use win::AvatarWorker;

/// Whether this build can replace the camera with a character.
pub const SUPPORTED: bool = cfg!(any(target_os = "macos", windows));

#[cfg(any(target_os = "macos", windows))]
pub(crate) struct AvatarFrame {
    pub native: crate::output_pipeline::NativeCameraFrame,
    pub ffmpeg: Option<ffmpeg::frame::Video>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[repr(u8)]
pub enum AvatarKind {
    #[default]
    Camera = 0,
    Cat = 1,
    Bear = 2,
    Fox = 3,
    Raven = 4,
    #[serde(
        alias = "curlyPresenter",
        alias = "blackSuitPresenter",
        alias = "blueJacketPresenter"
    )]
    RetroRobot = 5,
    SilverPresenter = 6,
}

impl AvatarKind {
    pub const ALL: [Self; 7] = [
        Self::Camera,
        Self::Cat,
        Self::Bear,
        Self::Fox,
        Self::Raven,
        Self::RetroRobot,
        Self::SilverPresenter,
    ];

    pub fn uses_illustration(self) -> bool {
        matches!(self, Self::Raven | Self::RetroRobot | Self::SilverPresenter)
    }
}

#[derive(Debug, Default)]
pub struct AvatarControl(AtomicU64);

impl AvatarControl {
    const KIND_MASK: u64 = 255;
    const SPLIT: u64 = 256;
    const REVISION: u64 = 512;

    pub fn snapshot(&self) -> u64 {
        self.0.load(Ordering::Acquire)
    }

    pub fn kind(&self) -> AvatarKind {
        Self::kind_at(self.snapshot())
    }

    pub fn kind_at(snapshot: u64) -> AvatarKind {
        AvatarKind::ALL
            .get((snapshot & Self::KIND_MASK) as usize)
            .copied()
            .unwrap_or_default()
    }

    pub fn set(&self, kind: AvatarKind) {
        let _ = self
            .0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                Some((old & !Self::KIND_MASK).wrapping_add(Self::REVISION) | kind as u64)
            });
    }

    pub(crate) fn split_at(snapshot: u64) -> bool {
        snapshot & Self::SPLIT != 0
    }

    pub fn set_split(&self, split: bool) -> bool {
        self.0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |old| {
                (Self::split_at(old) != split)
                    .then(|| old.wrapping_add(Self::REVISION) ^ Self::SPLIT)
            })
            .is_ok()
    }
}

#[cfg(any(target_os = "macos", windows, test))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Pose {
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
    pub left_eye: f32,
    pub right_eye: f32,
    pub mouth: f32,
    pub mouth_width: f32,
    pub smile: f32,
}

#[cfg(any(target_os = "macos", windows, test))]
impl Default for Pose {
    fn default() -> Self {
        Self {
            yaw: 0.,
            pitch: 0.,
            roll: 0.,
            left_eye: 1.,
            right_eye: 1.,
            mouth: 0.,
            mouth_width: 0.,
            smile: 0.,
        }
    }
}

#[cfg(any(target_os = "macos", windows, test))]
impl Pose {
    pub fn approach(&mut self, next: Self, dt: f32) {
        fn blend(current: &mut f32, target: f32, hz: f32, dt: f32) {
            if target.is_finite() {
                let alpha = 1. - (-std::f32::consts::TAU * hz * dt).exp();
                *current += (target - *current) * alpha;
            }
        }

        blend(&mut self.yaw, next.yaw.clamp(-1., 1.), 9., dt);
        blend(&mut self.pitch, next.pitch.clamp(-1., 1.), 9., dt);
        blend(&mut self.roll, next.roll.clamp(-0.5, 0.5), 9., dt);
        blend(&mut self.left_eye, next.left_eye.clamp(0., 1.), 22., dt);
        blend(&mut self.right_eye, next.right_eye.clamp(0., 1.), 22., dt);
        blend(&mut self.mouth, next.mouth.clamp(0., 1.), 22., dt);
        blend(
            &mut self.mouth_width,
            next.mouth_width.clamp(-1., 1.),
            15.,
            dt,
        );
        blend(&mut self.smile, next.smile.clamp(0., 1.), 12., dt);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switching_back_invalidates_in_flight_frames() {
        let control = AvatarControl::default();
        control.set(AvatarKind::Cat);
        let first = control.snapshot();
        control.set(AvatarKind::Bear);
        control.set(AvatarKind::Cat);
        assert_eq!(control.kind(), AvatarKind::Cat);
        assert_ne!(first, control.snapshot());
    }

    #[test]
    fn retired_avatars_restore_to_a_virtual_character() {
        for saved in [
            "\"curlyPresenter\"",
            "\"blackSuitPresenter\"",
            "\"blueJacketPresenter\"",
        ] {
            let avatar = serde_json::from_str::<AvatarKind>(saved).unwrap();
            assert_eq!(avatar, AvatarKind::RetroRobot);
            assert_eq!(serde_json::to_string(&avatar).unwrap(), "\"retroRobot\"");
        }
    }

    #[test]
    fn legacy_avatar_defaults_to_camera() {
        assert_eq!(AvatarKind::default(), AvatarKind::Camera);
        assert_eq!(serde_json::to_string(&AvatarKind::Fox).unwrap(), "\"fox\"");
    }

    #[test]
    fn tracking_cannot_poison_pose_with_nan() {
        let mut pose = Pose::default();
        pose.approach(
            Pose {
                yaw: f32::NAN,
                mouth: 20.,
                ..Pose::default()
            },
            1.,
        );
        assert_eq!(pose.yaw, 0.);
        assert_eq!(pose.mouth, 1.);
    }
}
