use std::path::PathBuf;
use std::sync::mpsc::TryRecvError;

use opencv::{
    highgui,
    prelude::*,
};

use crate::camera::{CameraConfig, CaptureCommand, CaptureEvent, CaptureWorker};
use crate::recorder::{RecorderCommand, RecorderEvent, RecorderWorker};

const WINDOW_NAME: &str = "Camera Preview";
const OUTPUT_PATH: &str = "recordings/capture.mp4";

pub struct App {
    capture: CaptureWorker,
    recorder: Option<RecorderWorker>,
    recording_enabled: bool,
}

impl App {
    pub fn new(config: CameraConfig) -> Self {
        Self {
            capture: CaptureWorker::spawn(config),
            recorder: None,
            recording_enabled: true,
        }
    }

    pub fn run(&mut self) -> opencv::Result<()> {
        highgui::named_window(WINDOW_NAME, highgui::WINDOW_AUTOSIZE)?;

        loop {
            self.poll_recorder_events()?;

            let event = match self.capture.events.recv() {
                Ok(event) => event,
                Err(_) => break,
            };

            match event {
                CaptureEvent::Frame(frame) => {
                    if self.recorder.is_none() {
                        let frame_size = frame.image.size()?;
                        self.recorder = Some(RecorderWorker::spawn(
                            PathBuf::from(OUTPUT_PATH),
                            frame_size,
                            30.0,
                        ));
                    }

                    highgui::imshow(WINDOW_NAME, &frame.image)?;

                    if self.recording_enabled {
                        self.send_to_recorder(frame)?;
                    }

                    let key = highgui::wait_key(1)?;
                    if key == 'q' as i32 || key == 27 {
                        break;
                    }

                    if key == 'r' as i32 {
                        self.recording_enabled = !self.recording_enabled;
                    }
                }
                CaptureEvent::Ended => break,
                CaptureEvent::Error(error) => return Err(error),
            }
        }

        self.shutdown();
        highgui::destroy_window(WINDOW_NAME)?;
        Ok(())
    }

    fn send_to_recorder(&self, frame: crate::frame::FramePacket) -> opencv::Result<()> {
        if let Some(recorder) = &self.recorder {
            let copy = frame.duplicate()?;
            let _ = recorder.commands.try_send(RecorderCommand::Frame(copy));
        }

        Ok(())
    }

    fn poll_recorder_events(&mut self) -> opencv::Result<()> {
        if let Some(recorder) = &self.recorder {
            match recorder.events.try_recv() {
                Ok(RecorderEvent::Error(error)) => return Err(error),
                Ok(RecorderEvent::Finished) => self.recorder = None,
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => self.recorder = None,
            }
        }

        Ok(())
    }

    fn shutdown(&mut self) {
        let _ = self.capture.commands.send(CaptureCommand::Shutdown);
        self.capture.join();

        if let Some(mut recorder) = self.recorder.take() {
            let _ = recorder.commands.send(RecorderCommand::Shutdown);
            recorder.join();
        }
    }
}
