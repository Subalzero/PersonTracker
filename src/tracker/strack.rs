use crate::tracker::{KalmanFilter, StateCov, StateMean};
use crate::tracker::rect::Rect;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum STrackState {
        New,
        Tracked,
        Lost, 
        Removed
}

#[derive(Debug, Clone)]
pub struct Strack {
    kalman_filter: KalmanFilter,
    mean: StateMean,
    cov: StateCov,

    pub rect: Rect<f32>,
    pub state: STrackState,

    pub is_activated: bool,
    pub score: f32,
    pub track_id: u64,
    pub frame_id: u64,
    pub start_frame_id: u64,
    pub tracklet_length: u64,
}

impl Strack {
    pub fn new(rect: Rect<f32>, score: f32) -> Self {
        let kalman_filter = KalmanFilter::new(1.0f32 / 20.0f32, 1.0 / 160.0f32);
        let mean = StateMean::zeros();
        let cov = StateCov::zeros();
        let state = STrackState::New;
        let is_activated = false;
        let track_id = 0;
        let frame_id = 0;
        let start_frame_id = 0;
        let tracklet_length = 0;

        Self {
            kalman_filter,
            mean,
            cov,
            rect,
            state,
            is_activated,
            score,
            track_id,
            frame_id,
            start_frame_id,
            tracklet_length
        }
    }

    pub fn activate(&mut self, frame_id: u64, track_id: u64) {
        let (mean, cov) = self.kalman_filter.initiate(&self.rect.to_xyah());
        self.mean = mean;
        self.cov = cov;

        self.update_rect();

        self.state = STrackState::Tracked;
        if frame_id == 1 {
            self.is_activated = true;
        }
        self.frame_id = frame_id;
        self.start_frame_id = frame_id;
        self.track_id = track_id;
        self.tracklet_length = 0;
    }

    pub fn reactivate(&mut self, new_track: &Strack, frame_id: u64, new_track_id: Option<u64>) {
        let (mean, cov) = self.kalman_filter.update(&self.mean, &self.cov, &new_track.rect.to_xyah());
        self.mean = mean;
        self.cov = cov;

        self.update_rect();

        self.state = STrackState::Tracked;

        if let Some(id) = new_track_id {
            self.track_id = id;
        }
        self.frame_id = frame_id;
        self.tracklet_length = 0;
    }

    pub fn predict(&mut self) {
        if self.state != STrackState::Tracked {
            self.mean[7] = 0.0;
        }
        let (mean, cov) = self.kalman_filter.predict(&self.mean, &self.cov);
        self.mean = mean;
        self.cov = cov;

        self.update_rect();
    }

    pub fn update(&mut self, new_track: &Strack, frame_id: u64) {
        let (mean, cov) = self.kalman_filter.update(&self.mean, &self.cov, &new_track.rect.to_xyah());
        self.mean = mean;
        self.cov = cov;

        self.update_rect();

        self.state = STrackState::Tracked;
        self.is_activated = true;
        self.frame_id = frame_id;
        self.tracklet_length += 1;
    }

    pub fn mark_lost(&mut self) {
        self.state = STrackState::Lost;
    }

    pub fn mark_removed(&mut self) {
        self.state = STrackState::Removed;
    }

    fn update_rect(&mut self) {
        self.rect.w = self.mean[2] * self.mean[3];
        self.rect.h = self.mean[3];
        self.rect.x = self.mean[0] - self.rect.w / 2.0;
        self.rect.y = self.mean[1] - self.rect.h / 2.0;
    }

}