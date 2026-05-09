use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, TrySendError, sync_channel};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use opencv::{
    core::Mat,
    prelude::*,
    videoio,
};

use crate::frame::FramePacket;

const CAPTURE_BUFFER_SIZE: usize = 2;
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(20);

#[derive(Clone, Copy)]
pub struct CameraConfig {
    pub device_index: i32,
    pub width: i32,
    pub height: i32,
    pub fps: f64,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            device_index: 0,
            width: 1280,
            height: 720,
            fps: 30.0,
        }
    }
}

pub enum CaptureEvent {
    Frame(FramePacket),
    Ended,
    Error(opencv::Error),
}

pub enum CaptureCommand {
    Shutdown,
}

pub struct CaptureWorker {
    pub events: Receiver<CaptureEvent>,
    pub commands: SyncSender<CaptureCommand>,
    handle: Option<JoinHandle<()>>,
}

impl CaptureWorker {
    pub fn spawn(config: CameraConfig) -> Self {
        let (event_tx, event_rx) = sync_channel(CAPTURE_BUFFER_SIZE);
        let (command_tx, command_rx) = sync_channel(1);
        let handle = thread::spawn(move || run_capture(config, event_tx, command_rx));

        Self {
            events: event_rx,
            commands: command_tx,
            handle: Some(handle),
        }
    }

    pub fn join(&mut self) {
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for CaptureWorker {
    fn drop(&mut self) {
        let _ = self.commands.try_send(CaptureCommand::Shutdown);
        self.join();
    }
}

fn run_capture(
    config: CameraConfig,
    event_tx: SyncSender<CaptureEvent>,
    command_rx: Receiver<CaptureCommand>,
) {
    if let Err(error) = capture_loop(config, event_tx.clone(), command_rx) {
        let _ = event_tx.send(CaptureEvent::Error(error));
    }
}

fn capture_loop(
    config: CameraConfig,
    event_tx: SyncSender<CaptureEvent>,
    command_rx: Receiver<CaptureCommand>,
) -> opencv::Result<()> {
    let mut camera = videoio::VideoCapture::new(config.device_index, videoio::CAP_ANY)?;
    if !camera.is_opened()? {
        return Err(opencv::Error::new(0, "failed to open the default camera"));
    }

    camera.set(videoio::CAP_PROP_FRAME_WIDTH, config.width as f64)?;
    camera.set(videoio::CAP_PROP_FRAME_HEIGHT, config.height as f64)?;
    camera.set(videoio::CAP_PROP_FPS, config.fps)?;

    let mut frame_id = 0_u64;

    loop {
        match command_rx.recv_timeout(STOP_POLL_INTERVAL) {
            Ok(CaptureCommand::Shutdown) => break,
            Err(RecvTimeoutError::Disconnected) => break,
            Err(RecvTimeoutError::Timeout) => {}
        }

        let mut image = Mat::default();
        camera.read(&mut image)?;
        if image.empty() {
            continue;
        }

        let packet = FramePacket::new(frame_id, image);
        frame_id += 1;

        match event_tx.try_send(CaptureEvent::Frame(packet)) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => break,
        }
    }

    camera.release()?;
    let _ = event_tx.send(CaptureEvent::Ended);
    Ok(())
}
