use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, Ordering},
};
use std::time::Duration;

use opencv::core;
use rodio::{OutputStream, Sink, Source};

const SAMPLE_RATE: u32 = 44100;
const AMPLITUDE: f32 = 0.18;
const ATTACK_SPEED: f32 = 0.05;   // fast attack so the note snaps on
const RELEASE_DECAY: f32 = 0.997; // ~330ms ring-out after finger lifts

const RIGHT_BASE: [f32; 5] = [261.63, 293.66, 329.63, 349.23, 392.00]; // C4 D4 E4 F4 G4
const LEFT_BASE:  [f32; 5] = [246.94, 220.00, 196.00, 174.61, 164.81]; // B3 A3 G3 F3 E3

pub const RIGHT_NAMES: [&str; 5] = ["C", "D", "E", "F", "G"];
pub const LEFT_NAMES:  [&str; 5] = ["B", "A", "G", "F", "E"]; // thumb→pinky

pub const TIPS: [usize; 5] = [4, 8, 12, 16, 20];

// ── TrackedHand ───────────────────────────────────────────────────────────────

/// Output of the tracking pipeline for one hand.
/// `triggered[i]` = true for exactly one frame when that fingertip moved fast enough.
/// `velocity[i]`  = pixel/frame speed of that tip (for visual scaling).
pub struct TrackedHand {
    pub handedness: f32,
    pub screen_landmarks: Vec<core::Point3f>, // EMA-smoothed
    pub triggered: [bool; 5],
    pub velocity:  [f32; 5],
}

impl TrackedHand {
    pub fn is_right(&self) -> bool { self.handedness > 0.5 }
}

// ── Oscillator ────────────────────────────────────────────────────────────────

struct OscState {
    active: AtomicBool,
    freq_bits: AtomicU32,
}

struct FingerOsc {
    state: Arc<OscState>,
    phases: [f32; 4],
    envelope: f32,
    was_active: bool,
    attacking: bool,
}

impl FingerOsc {
    fn new(state: Arc<OscState>) -> Self {
        Self { state, phases: [0.0; 4], envelope: 0.0, was_active: false, attacking: false }
    }
}

const HARM_AMPS: [f32; 4] = [1.0, 0.5, 0.25, 0.12];
const HARM_NORM: f32 = 1.0 / (1.0 + 0.5 + 0.25 + 0.12);

impl Iterator for FingerOsc {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        let active = self.state.active.load(Ordering::Relaxed);
        let freq   = f32::from_bits(self.state.freq_bits.load(Ordering::Relaxed));

        // Rising edge → restart attack envelope
        if active && !self.was_active { self.attacking = true; }
        self.was_active = active;

        if self.attacking {
            self.envelope += (AMPLITUDE - self.envelope) * ATTACK_SPEED;
            if AMPLITUDE - self.envelope < 0.0005 { self.attacking = false; }
        } else if active {
            self.envelope += (AMPLITUDE - self.envelope) * 0.001; // hold
        } else {
            self.envelope *= RELEASE_DECAY; // ring out
        }

        let sr = SAMPLE_RATE as f32;
        let mut s = 0.0f32;
        for h in 0..4 {
            s += HARM_AMPS[h] * (std::f32::consts::TAU * self.phases[h]).sin();
            self.phases[h] = (self.phases[h] + (h as f32 + 1.0) * freq / sr).fract();
        }
        Some(self.envelope * s * HARM_NORM)
    }
}

impl Source for FingerOsc {
    fn current_frame_len(&self) -> Option<usize> { None }
    fn channels(&self) -> u16 { 1 }
    fn sample_rate(&self) -> u32 { SAMPLE_RATE }
    fn total_duration(&self) -> Option<Duration> { None }
}

// ── Instrument ────────────────────────────────────────────────────────────────

pub struct Instrument {
    _stream: OutputStream,
    right: [Arc<OscState>; 5],
    left:  [Arc<OscState>; 5],
}

impl Instrument {
    pub fn new() -> Result<Self, Box<dyn std::error::Error>> {
        let (stream, handle) = OutputStream::try_default()?;
        let make = |base: &[f32; 5]| -> [Arc<OscState>; 5] {
            std::array::from_fn(|i| {
                let s = Arc::new(OscState {
                    active: AtomicBool::new(false),
                    freq_bits: AtomicU32::new(base[i].to_bits()),
                });
                let sink = Sink::try_new(&handle).expect("sink");
                sink.append(FingerOsc::new(s.clone()));
                sink.detach();
                s
            })
        };
        Ok(Self { _stream: stream, right: make(&RIGHT_BASE), left: make(&LEFT_BASE) })
    }

    pub fn update(&self, hands: &[TrackedHand], frame_height: i32) {
        let mut saw_right = false;
        let mut saw_left  = false;

        for hand in hands {
            if hand.is_right() { fire_hand(&self.right, hand, &RIGHT_BASE, frame_height); saw_right = true; }
            else                { fire_hand(&self.left,  hand, &LEFT_BASE,  frame_height); saw_left  = true; }
        }

        if !saw_right { silence(&self.right); }
        if !saw_left  { silence(&self.left);  }
    }
}

/// For each finger: if triggered this frame, set active=true (attack fires).
/// Otherwise set false so the oscillator enters release and rings out naturally.
/// The note is a one-shot: active stays true for exactly one video frame (~33ms),
/// which is enough for the attack to complete at ATTACK_SPEED=0.05 @ 44100Hz.
fn fire_hand(states: &[Arc<OscState>; 5], hand: &TrackedHand, base: &[f32; 5], frame_h: i32) {
    let wrist_y = hand.screen_landmarks.first().map(|p| p.y).unwrap_or(0.0);
    let octave = if wrist_y < frame_h as f32 * 0.33 {
        2.0f32
    } else if wrist_y < frame_h as f32 * 0.66 {
        1.0
    } else {
        0.5
    };

    for i in 0..5 {
        if hand.triggered[i] {
            states[i].freq_bits.store((base[i] * octave).to_bits(), Ordering::Relaxed);
        }
        // active=true only on the trigger frame; oscillator releases on every other frame
        states[i].active.store(hand.triggered[i], Ordering::Relaxed);
    }
}

fn silence(states: &[Arc<OscState>; 5]) {
    for s in states { s.active.store(false, Ordering::Relaxed); }
}
