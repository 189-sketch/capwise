use super::{
    AvatarFrame, AvatarKind,
    animator::{Animator, CANVAS_HEIGHT},
    face,
};
use crate::output_pipeline::{MjpegDecoder, NativeCameraFrame, camera_frame_to_ffmpeg};
use anyhow::{Context, anyhow};
use cap_camera_windows::PixelFormat;
use cap_mediafoundation_utils::IMFMediaBufferExt;
use ffmpeg::{format::Pixel, frame::Video, software::scaling};
use windows::Win32::Media::MediaFoundation::MFCreateMemoryBuffer;

const TRACKING_MAX_SIDE: u32 = 640;
// ONNX Runtime's CPU kernels need a deep stack; see the segmentation thread.
const WORKER_STACK_SIZE: usize = 16 * 1024 * 1024;

struct Job {
    frame: NativeCameraFrame,
    kind: AvatarKind,
    split: bool,
    ffmpeg: bool,
}

pub(crate) struct AvatarWorker {
    input: flume::Sender<Job>,
    output: flume::Receiver<anyhow::Result<AvatarFrame>>,
}

impl AvatarWorker {
    pub fn new() -> anyhow::Result<Self> {
        let (input, jobs) = flume::bounded::<Job>(1);
        let (results, output) = flume::bounded(1);
        std::thread::Builder::new()
            .name("cartoon-camera".into())
            .stack_size(WORKER_STACK_SIZE)
            .spawn(move || {
                cap_mediafoundation_utils::thread_init();
                let mut renderer = Renderer::new();
                while let Ok(job) = jobs.recv() {
                    if results.send(renderer.render(job)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self { input, output })
    }

    pub async fn render(
        &self,
        frame: NativeCameraFrame,
        kind: AvatarKind,
        split: bool,
        ffmpeg: bool,
    ) -> anyhow::Result<AvatarFrame> {
        self.input
            .send_async(Job {
                frame,
                kind,
                split,
                ffmpeg,
            })
            .await?;
        self.output.recv_async().await?
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ScaleKey {
    from: (Pixel, u32, u32),
    to: (Pixel, u32, u32),
}

struct Scaler {
    key: ScaleKey,
    context: scaling::Context,
}

impl Scaler {
    fn run(slot: &mut Option<Self>, input: &Video, to: (Pixel, u32, u32)) -> anyhow::Result<Video> {
        let key = ScaleKey {
            from: (input.format(), input.width(), input.height()),
            to,
        };
        if slot.as_ref().is_none_or(|scaler| scaler.key != key) {
            *slot = Some(Self {
                key,
                context: scaling::Context::get(
                    key.from.0,
                    key.from.1,
                    key.from.2,
                    key.to.0,
                    key.to.1,
                    key.to.2,
                    scaling::Flags::BILINEAR,
                )
                .map_err(|e| anyhow!("Avatar scaler: {e}"))?,
            });
        }
        let Some(scaler) = slot.as_mut() else {
            anyhow::bail!("Avatar scaler is missing");
        };
        let mut output = Video::new(to.0, to.1, to.2);
        scaler
            .context
            .run(input, &mut output)
            .map_err(|e| anyhow!("Avatar scaling failed: {e}"))?;
        Ok(output)
    }
}

struct Renderer {
    animator: Animator,
    start: cap_timestamp::Timestamps,
    mesh: Option<anyhow::Result<cap_camera_effects::FaceMesh>>,
    mjpeg: MjpegDecoder,
    tracking: Option<Scaler>,
    ffmpeg_output: Option<Scaler>,
    native_output: Option<Scaler>,
}

impl Renderer {
    fn new() -> Self {
        Self {
            animator: Animator::new(),
            start: cap_timestamp::Timestamps::now(),
            mesh: None,
            mjpeg: MjpegDecoder::default(),
            tracking: None,
            ffmpeg_output: None,
            native_output: None,
        }
    }

    fn track(&mut self, camera: &Video) -> anyhow::Result<Option<face::FaceObservation>> {
        let mesh = match self.mesh.get_or_insert_with(|| {
            let mesh = cap_camera_effects::FaceMesh::new();
            if let Err(error) = &mesh {
                tracing::error!("Cartoon camera face tracking unavailable: {error:#}");
            }
            mesh
        }) {
            Ok(mesh) => mesh,
            Err(_) => return Ok(None),
        };
        let (width, height) = (camera.width(), camera.height());
        let scale = (TRACKING_MAX_SIDE as f32 / width.max(height) as f32).min(1.);
        let size = |side: u32| (((side as f32 * scale).round() as u32).max(2)) & !1;
        let rgb = Scaler::run(
            &mut self.tracking,
            camera,
            (Pixel::RGB24, size(width), size(height)),
        )?;
        let points = mesh.track(cap_camera_effects::RgbFrame {
            data: rgb.data(0),
            width: rgb.width() as usize,
            height: rgb.height() as usize,
            stride: rgb.stride(0),
        })?;
        Ok(points.as_deref().and_then(face::mesh::observe))
    }

    fn render(&mut self, job: Job) -> anyhow::Result<AvatarFrame> {
        let camera = camera_frame_to_ffmpeg(&job.frame, &mut self.mjpeg)?;
        let pts = job.frame.timestamp.signed_duration_since_secs(self.start);
        if self.animator.advance(pts) {
            let observation = self.track(&camera);
            self.animator.observe(observation);
        }
        let (width, height) = (job.frame.width, job.frame.height);
        let canvas = self
            .animator
            .draw(job.kind, job.split, width as usize, height as usize)?;
        let mut art = Video::new(Pixel::RGBA, canvas.width(), CANVAS_HEIGHT);
        let stride = art.stride(0);
        let row = canvas.width() as usize * 4;
        for (to, from) in art
            .data_mut(0)
            .chunks_mut(stride)
            .zip(canvas.data().chunks_exact(row))
        {
            to[..row].copy_from_slice(from);
        }

        let (native_format, native_pixel) = native_output(job.frame.pixel_format);
        let native = Scaler::run(&mut self.native_output, &art, (native_pixel, width, height))?;
        let ffmpeg = if job.ffmpeg {
            let pixel = match job.frame.pixel_format {
                PixelFormat::UYVY422 => Pixel::UYVY422,
                _ => camera.format(),
            };
            Some(if pixel == native_pixel {
                native.clone()
            } else {
                Scaler::run(&mut self.ffmpeg_output, &art, (pixel, width, height))?
            })
        } else {
            None
        };
        Ok(AvatarFrame {
            native: NativeCameraFrame {
                buffer: std::sync::Arc::new(std::sync::Mutex::new(media_buffer(
                    &native,
                    native_pixel,
                )?)),
                pixel_format: native_format,
                width,
                height,
                is_bottom_up: false,
                timestamp: job.frame.timestamp,
            },
            ffmpeg,
        })
    }
}

/// The recording encoder was configured for the camera's own format, so
/// keep it whenever the encoder can read it directly and fall back to NV12,
/// which is also what the encoder assumes for compressed cameras.
fn native_output(format: PixelFormat) -> (PixelFormat, Pixel) {
    match format {
        PixelFormat::YUYV422 => (format, Pixel::YUYV422),
        PixelFormat::UYVY422 => (format, Pixel::UYVY422),
        PixelFormat::ARGB | PixelFormat::RGB32 => (format, Pixel::BGRA),
        PixelFormat::RGB24 | PixelFormat::BGR24 => (format, Pixel::BGR24),
        _ => (PixelFormat::NV12, Pixel::NV12),
    }
}

fn plane_rows(frame: &Video, pixel: Pixel) -> Vec<(usize, usize)> {
    let width = frame.width() as usize;
    let height = frame.height() as usize;
    match pixel {
        Pixel::NV12 => vec![(width, height), (width, height / 2)],
        Pixel::YUYV422 | Pixel::UYVY422 => vec![(width * 2, height)],
        Pixel::BGRA => vec![(width * 4, height)],
        _ => vec![(width * 3, height)],
    }
}

fn packed_bytes(frame: &Video, pixel: Pixel) -> Vec<u8> {
    let rows = plane_rows(frame, pixel);
    let mut bytes = Vec::with_capacity(rows.iter().map(|(row, count)| row * count).sum());
    for (plane, (row, count)) in rows.into_iter().enumerate() {
        let stride = frame.stride(plane);
        for line in frame.data(plane).chunks(stride).take(count) {
            bytes.extend_from_slice(&line[..row]);
        }
    }
    bytes
}

fn media_buffer(
    frame: &Video,
    pixel: Pixel,
) -> anyhow::Result<windows::Win32::Media::MediaFoundation::IMFMediaBuffer> {
    let bytes = packed_bytes(frame, pixel);
    let length = u32::try_from(bytes.len()).context("Avatar frame is too large")?;
    let buffer = unsafe { MFCreateMemoryBuffer(length) }.context("Avatar media buffer")?;
    {
        let mut lock = buffer
            .lock_for_write()
            .context("Avatar media buffer lock")?;
        lock.copy_from_slice(&bytes);
    }
    unsafe { buffer.SetCurrentLength(length) }.context("Avatar media buffer length")?;
    Ok(buffer)
}
