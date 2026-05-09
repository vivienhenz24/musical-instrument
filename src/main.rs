use std::fs;
use std::path::Path;

use opencv::{
    core::{Mat, Size},
    highgui,
    prelude::*,
    videoio,
};

const WINDOW_NAME: &str = "Camera Preview";
const OUTPUT_PATH: &str = "recordings/capture.mp4";

fn main() -> opencv::Result<()> {
    prepare_output_dir()?;

    let mut camera = open_default_camera()?;
    let mut first_frame = Mat::default();
    camera.read(&mut first_frame)?;

    if first_frame.empty() {
        return Err(opencv::Error::new(0, "camera opened, but no frame was captured"));
    }

    let frame_size = first_frame.size()?;
    let fps = read_camera_fps(&camera);
    let mut writer = create_writer(frame_size, fps)?;

    highgui::named_window(WINDOW_NAME, highgui::WINDOW_AUTOSIZE)?;

    loop {
        let mut frame = Mat::default();
        camera.read(&mut frame)?;

        if frame.empty() {
            continue;
        }

        highgui::imshow(WINDOW_NAME, &frame)?;
        writer.write(&frame)?;

        let key = highgui::wait_key(1)?;
        if key == 'q' as i32 || key == 27 {
            break;
        }
    }

    writer.release()?;
    camera.release()?;
    highgui::destroy_window(WINDOW_NAME)?;
    Ok(())
}

fn prepare_output_dir() -> opencv::Result<()> {
    let parent = Path::new(OUTPUT_PATH)
        .parent()
        .ok_or_else(|| opencv::Error::new(0, "invalid output path"))?;

    fs::create_dir_all(parent)
        .map_err(|err| opencv::Error::new(0, format!("failed to create output directory: {err}")))?;

    Ok(())
}

fn open_default_camera() -> opencv::Result<videoio::VideoCapture> {
    let camera = videoio::VideoCapture::new(0, videoio::CAP_ANY)?;
    if !camera.is_opened()? {
        return Err(opencv::Error::new(0, "failed to open the default camera"));
    }

    Ok(camera)
}

fn read_camera_fps(camera: &videoio::VideoCapture) -> f64 {
    match camera.get(videoio::CAP_PROP_FPS) {
        Ok(fps) if fps.is_finite() && fps > 0.0 => fps,
        _ => 30.0,
    }
}

fn create_writer(frame_size: Size, fps: f64) -> opencv::Result<videoio::VideoWriter> {
    let fourcc = videoio::VideoWriter::fourcc('m', 'p', '4', 'v')?;
    let writer = videoio::VideoWriter::new(OUTPUT_PATH, fourcc, fps, frame_size, true)?;

    if !writer.is_opened()? {
        return Err(opencv::Error::new(0, "failed to open the video writer"));
    }

    Ok(writer)
}
