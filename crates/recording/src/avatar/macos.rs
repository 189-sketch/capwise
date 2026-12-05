use super::{
    AvatarFrame, AvatarKind,
    animator::{Animator, CANVAS_HEIGHT},
    face::{FaceContours, FaceObservation},
};
use crate::NativeCameraFrame;
use anyhow::{Context, anyhow};
use cidre::{arc, cf, cm, cv, ns, vn, vt};
use objc::{msg_send, sel, sel_impl};

unsafe extern "C" {
    fn CVPixelBufferGetBaseAddress(buffer: &cv::PixelBuf) -> *mut u8;
    fn CVPixelBufferGetBytesPerRow(buffer: &cv::PixelBuf) -> usize;
}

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
            .spawn(move || {
                let mut renderer = Renderer::new();
                while let Ok(job) = jobs.recv() {
                    let result = objc::rc::autoreleasepool(|| match &mut renderer {
                        Ok(renderer) => renderer.render(job),
                        Err(error) => Err(anyhow!("{error:#}")),
                    });
                    if results.send(result).is_err() {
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

struct Request(*mut objc::runtime::Object);
impl Drop for Request {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.0, release];
        }
    }
}

impl Request {
    fn new(name: &str) -> anyhow::Result<Self> {
        let class = objc::runtime::Class::get(name).context("Face tracking is unavailable")?;
        let raw: *mut objc::runtime::Object = unsafe { msg_send![class, new] };
        anyhow::ensure!(!raw.is_null(), "Cannot initialize face tracking");
        Ok(Self(raw))
    }

    fn as_request(&self) -> &vn::Request {
        unsafe { &*self.0.cast::<vn::Request>() }
    }
}

struct Renderer {
    animator: Animator,
    handler: arc::R<vn::SequenceRequestHandler>,
    transfer: arc::R<vt::PixelTransferSession>,
}

impl Renderer {
    fn new() -> anyhow::Result<Self> {
        let mut transfer = vt::PixelTransferSession::new().map_err(|e| anyhow!("{e:?}"))?;
        transfer.set_realtime(true).map_err(|e| anyhow!("{e:?}"))?;
        Ok(Self {
            animator: Animator::new(),
            handler: vn::SequenceRequestHandler::new(),
            transfer,
        })
    }

    fn track(&mut self, pixel: &cv::PixelBuf) -> anyhow::Result<Option<FaceObservation>> {
        // A landmarks request on its own reports yaw and roll as 0 and no
        // pitch; running face rectangles in the same pass supplies the angles.
        let rectangles = Request::new("VNDetectFaceRectanglesRequest")?;
        let landmarks = Request::new("VNDetectFaceLandmarksRequest")?;
        let requests = ns::Array::<vn::Request>::from_slice(&[
            rectangles.as_request(),
            landmarks.as_request(),
        ]);
        self.handler
            .perform_on_cv_pixel_buf(&requests, pixel)
            .map_err(|e| anyhow!("Face tracking failed: {e:?}"))?;
        let results: *const ns::Array<vn::FaceObservation> =
            unsafe { msg_send![landmarks.0, results] };
        let Some(results) = (unsafe { results.as_ref() }) else {
            return Ok(None);
        };
        let Some(face) = results.iter().max_by(|a, b| {
            let a = a.bounding_box().size;
            let b = b.bounding_box().size;
            (a.width * a.height).total_cmp(&(b.width * b.height))
        }) else {
            return Ok(None);
        };
        let Some(regions) = face.landmarks() else {
            return Ok(None);
        };
        let bounds = face.bounding_box().size;
        let aspect =
            bounds.width * pixel.width() as f64 / (bounds.height * pixel.height() as f64).max(1.);
        let contour = |region: Option<arc::R<vn::FaceLandmarkRegion2d>>| {
            region.map_or_else(Vec::new, |region| {
                region
                    .normalized_points()
                    .iter()
                    .map(|point| [point.x * aspect, point.y])
                    .collect()
            })
        };
        let left_eye = contour(regions.left_eye());
        let right_eye = contour(regions.right_eye());
        let outer_lips = contour(regions.outer_lips());
        let inner_lips = contour(regions.inner_lips());
        Ok(Some(FaceObservation {
            yaw: face.yaw().map(|v| v.as_f64() as f32),
            pitch: face.pitch().map(|v| v.as_f64() as f32),
            roll: face.roll().map(|v| v.as_f64() as f32),
            ..FaceContours {
                left_eye: &left_eye,
                right_eye: &right_eye,
                outer_lips: &outer_lips,
                inner_lips: &inner_lips,
            }
            .measure()
        }))
    }

    fn render(&mut self, job: Job) -> anyhow::Result<AvatarFrame> {
        let input = job
            .frame
            .sample_buf
            .image_buf()
            .context("Camera frame has no image")?;
        if self.animator.advance(job.frame.sample_buf.pts().as_secs()) {
            let observation = self.track(input);
            self.animator.observe(observation);
        }
        let width = input.width();
        let height = input.height();
        let canvas = self.animator.draw(job.kind, job.split, width, height)?;
        let canvas_width = canvas.width() as usize;
        let canvas_height = CANVAS_HEIGHT as usize;
        let mut bgra = pixel_buffer(canvas_width, canvas_height, cv::PixelFormat::_32_BGRA)?;
        unsafe {
            bgra.lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT)
                .result()
                .map_err(|e| anyhow!("{e:?}"))?;
        }
        let stride = unsafe { CVPixelBufferGetBytesPerRow(&bgra) };
        let address = unsafe { CVPixelBufferGetBaseAddress(&bgra) };
        if address.is_null() {
            unsafe {
                bgra.unlock_lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT);
            }
            anyhow::bail!("Avatar buffer is not addressable");
        }
        let pixels = unsafe { std::slice::from_raw_parts_mut(address, stride * canvas_height) };
        for (row, rgba) in pixels
            .chunks_mut(stride)
            .zip(canvas.data().chunks_exact(canvas_width * 4))
        {
            for (to, from) in row.chunks_exact_mut(4).zip(rgba.chunks_exact(4)) {
                to.copy_from_slice(&[from[2], from[1], from[0], 255]);
            }
        }
        unsafe {
            bgra.unlock_lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT);
        }
        let output = pixel_buffer(width, height, input.pixel_format())?;
        self.transfer
            .transfer(&bgra, &output)
            .map_err(|e| anyhow!("Avatar conversion failed: {e:?}"))?;
        let desc = cm::FormatDesc::with_image_buf(&output).map_err(|e| anyhow!("{e:?}"))?;
        let timing = job
            .frame
            .sample_buf
            .timing_info(0)
            .map_err(|e| anyhow!("{e:?}"))?;
        let sample_buf =
            cm::SampleBuf::with_image_buf(&output, true, None, std::ptr::null(), &desc, &timing)
                .map_err(|e| anyhow!("{e:?}"))?;
        let ffmpeg = job
            .ffmpeg
            .then(|| cap_camera_ffmpeg::sample_buf_as_ffmpeg(&sample_buf).ok())
            .flatten();
        Ok(AvatarFrame {
            native: NativeCameraFrame {
                sample_buf,
                timestamp: job.frame.timestamp,
            },
            ffmpeg,
        })
    }
}

fn pixel_buffer(
    width: usize,
    height: usize,
    format: cv::PixelFormat,
) -> anyhow::Result<arc::R<cv::PixelBuf>> {
    let props = cf::Dictionary::new();
    let keys: [&cf::Type; 2] = [
        cv::pixel_buffer::keys::io_surf_props().as_ref(),
        cv::pixel_buffer::keys::metal_compatibility().as_ref(),
    ];
    let values: [&cf::Type; 2] = [props.as_ref(), cf::Boolean::value_true().as_ref()];
    let attrs =
        cf::Dictionary::with_keys_values(&keys, &values).context("Avatar buffer attributes")?;
    cv::PixelBuf::new(width, height, format, Some(&attrs))
        .map_err(|e| anyhow!("Avatar pixel buffer: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn bgra_buffer(image: &image::RgbImage) -> arc::R<cv::PixelBuf> {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let mut buffer = pixel_buffer(width, height, cv::PixelFormat::_32_BGRA).unwrap();
        unsafe {
            buffer
                .lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT)
                .result()
                .unwrap();
            let stride = CVPixelBufferGetBytesPerRow(&buffer);
            let data = std::slice::from_raw_parts_mut(
                CVPixelBufferGetBaseAddress(&buffer),
                stride * height,
            );
            for (row, pixels) in data
                .chunks_mut(stride)
                .zip(image.as_raw().chunks_exact(width * 3))
            {
                for (to, from) in row.chunks_exact_mut(4).zip(pixels.chunks_exact(3)) {
                    to.copy_from_slice(&[from[2], from[1], from[0], 255]);
                }
            }
            buffer
                .unlock_lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT)
                .result()
                .unwrap();
        }
        buffer
    }

    #[test]
    fn vision_reports_head_angles_for_a_tilted_face() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../apps/desktop-gpui/assets/personas/hanfu/blazer-smile.webp"
        );
        let upright = image::open(path).unwrap().to_rgb8();
        let (sin, cos) = 0.35_f32.sin_cos();
        let (cx, cy) = (upright.width() as f32 / 2., upright.height() as f32 / 2.);
        let tilted = image::RgbImage::from_fn(upright.width(), upright.height(), |x, y| {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let (sx, sy) = (cx + dx * cos - dy * sin, cy + dx * sin + dy * cos);
            if sx >= 0. && sy >= 0. && sx < upright.width() as f32 && sy < upright.height() as f32 {
                *upright.get_pixel(sx as u32, sy as u32)
            } else {
                image::Rgb([255, 255, 255])
            }
        });
        let mut renderer = Renderer::new().unwrap();
        let level = renderer.track(&bgra_buffer(&upright)).unwrap().unwrap();
        let turned = renderer.track(&bgra_buffer(&tilted)).unwrap().unwrap();
        assert!(level.pitch.is_some());
        assert!(level.roll.unwrap().abs() < 0.3, "{level:?}");
        assert!(
            (turned.roll.unwrap() - level.roll.unwrap()).abs() > 0.2,
            "{level:?} {turned:?}"
        );
    }

    #[tokio::test]
    async fn camera_pixels_are_replaced_before_delivery_and_keep_timing() {
        let mut input = pixel_buffer(640, 360, cv::PixelFormat::_32_BGRA).unwrap();
        unsafe {
            input
                .lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT)
                .result()
                .unwrap();
            let stride = CVPixelBufferGetBytesPerRow(&input);
            let data =
                std::slice::from_raw_parts_mut(CVPixelBufferGetBaseAddress(&input), stride * 360);
            for pixel in data.chunks_exact_mut(4) {
                pixel.copy_from_slice(&[255, 0, 255, 255]);
            }
            input
                .unlock_lock_base_addr(cv::pixel_buffer::LockFlags::DEFAULT)
                .result()
                .unwrap();
        }
        let timing = cm::SampleTimingInfo {
            duration: cm::Time::new(1, 30),
            pts: cm::Time::new(10, 30),
            dts: cm::Time::invalid(),
        };
        let desc = cm::FormatDesc::with_image_buf(&input).unwrap();
        let sample =
            cm::SampleBuf::with_image_buf(&input, true, None, std::ptr::null(), &desc, &timing)
                .unwrap();
        let frame = NativeCameraFrame {
            sample_buf: sample,
            timestamp: cap_timestamp::Timestamp::Instant(Instant::now()),
        };
        let worker = AvatarWorker::new().unwrap();
        for kind in AvatarKind::ALL.into_iter().skip(1) {
            let result = worker
                .render(frame.clone(), kind, kind.uses_illustration(), true)
                .await
                .unwrap();
            let native = &result.native.sample_buf;
            assert_eq!(native.pts(), frame.sample_buf.pts());
            assert_eq!(native.image_buf().unwrap().width(), 640);
            assert_eq!(native.image_buf().unwrap().height(), 360);
            let ffmpeg = result.ffmpeg.unwrap();
            assert!(
                !ffmpeg
                    .data(0)
                    .chunks_exact(4)
                    .any(|pixel| pixel == [255, 0, 255, 255])
            );
        }
    }
}
