use std::cell::RefCell;
use std::collections::BTreeMap;
use std::error::Error;
use std::rc::Rc;

use crate::LRUCache;
use crate::tracker::{Object, Rect, iou};
use crate::tracker::strack::{STrackState, Strack};

pub type StrackPtr = Rc<RefCell<Strack>>;

#[derive(Debug)]
pub struct ByteTracker {
    track_thresh: f32,
    high_thresh: f32,
    match_thresh: f32,
    max_time_lost: u64,

    frame_id: u64,
    track_id_count: u64,

    tracked_stracks: Vec<StrackPtr>,
    lost_stracks: Vec<StrackPtr>,
    removed_stracks: LRUCache<u64, StrackPtr>
}

impl ByteTracker {
    pub fn new(
        frame_rate: i32,
        track_buffer: i32,
        track_thresh: f32,
        high_thresh: f32,
        match_thresh: f32) -> Self {
    
        let frame_id = 0u64;
        let track_id_count = 0u64;
        let max_time_lost = (frame_rate as f32 / 30.0 * track_buffer as f32) as u64;

        let tracked_stracks: Vec<StrackPtr> = Vec::new();
        let lost_stracks: Vec<StrackPtr> = Vec::new();
        let removed_stracks: LRUCache<u64, Rc<RefCell<Strack>>> = LRUCache::new(60usize);

        Self {
            track_thresh,
            high_thresh,
            match_thresh,
            max_time_lost,
            frame_id,
            track_id_count,
            tracked_stracks,
            lost_stracks,
            removed_stracks
        }
    }

    pub fn update(&mut self, objects: Vec<Object>) -> Result<(Vec<StrackPtr>, Vec<StrackPtr>), Box<dyn Error>> {
        ///////////////// Step 1: Get Detections ///////////////////////////////
        
        self.frame_id += 1;
        // Create new stracks using the result of object detection
        let mut det_stracks: Vec<StrackPtr> = Vec::new();
        let mut det_low_stracks: Vec<StrackPtr> = Vec::new();

        for object in objects {
            let strack = Rc::new(RefCell::new(Strack::new(object.rect, object.prob, object.data)));
            if object.prob >= self.track_thresh {
                det_stracks.push(strack);
            }
            else {
                det_low_stracks.push(strack);
            }
        }

        // Create list of existing STrack
        let mut active_stracks: Vec<StrackPtr> = Vec::new();
        let mut non_active_stracks: Vec<StrackPtr> = Vec::new();

        for tracked_strack in &self.tracked_stracks {
            if !tracked_strack.borrow().is_activated {
                non_active_stracks.push(Rc::clone(tracked_strack));
            }
            else {
                active_stracks.push(Rc::clone(tracked_strack));
            }
        }

        let strack_pool = self.joint_stracks(&active_stracks, &self.lost_stracks);

        // Predict current pose by KF
        for strack in &strack_pool {
            strack.borrow_mut().predict();
        }

        //////////////////// Step 2: First association, with IoU //////////////////////////
        let mut current_tracked_stracks: Vec<StrackPtr> = Vec::new();
        let mut remain_tracked_stracks: Vec<StrackPtr> = Vec::new();
        let mut remain_det_stracks: Vec<StrackPtr> = Vec::new();
        let mut refind_stracks: Vec<StrackPtr> = Vec::new();

        {
            let dists = self.calc_iou_distance(&strack_pool, &det_stracks);
            let (matches_idx, unmatch_track_idx, unmatch_detection_idx) 
                = self.linear_assignment(dists, strack_pool.len() as i32, det_stracks.len() as i32, self.match_thresh)?;

            for match_idx in matches_idx {
                let track = &strack_pool[match_idx[0] as usize];
                let det = &det_stracks[match_idx[1] as usize];
                if track.borrow().state == STrackState::Tracked {
                    track.borrow_mut().update(&det.borrow(), self.frame_id);
                    current_tracked_stracks.push(Rc::clone(track));
                }
                else {
                    track.borrow_mut().reactivate(&det.borrow(), self.frame_id, None);
                    refind_stracks.push(Rc::clone(track));
                }
            }

            for unmatch_idx in unmatch_detection_idx {
                remain_det_stracks.push(Rc::clone(&det_stracks[unmatch_idx as usize]));
            }

            for unmatch_idx in unmatch_track_idx {
                if strack_pool[unmatch_idx as usize].borrow().state == STrackState::Tracked {
                    remain_tracked_stracks.push(Rc::clone(&strack_pool[unmatch_idx as usize]));
                }
            }
        }

        /////////////////////////////// Step 3: Second association, using low score dets /////////////////////////////////////
        let mut current_lost_stracks: Vec<StrackPtr> = Vec::new();
        {
            let dists = self.calc_iou_distance(&remain_tracked_stracks, &det_low_stracks);
            let (matches_idx, unmatched_track_idx, _)
                    = self.linear_assignment(dists, remain_tracked_stracks.len() as i32, det_low_stracks.len() as i32, 0.5)?;
            
            for match_idx in matches_idx {
                let track = &remain_tracked_stracks[match_idx[0] as usize];
                let det = &det_low_stracks[match_idx[1] as usize];
                if track.borrow().state == STrackState::Tracked {
                    track.borrow_mut().update(&det.borrow(), self.frame_id);
                    current_tracked_stracks.push(Rc::clone(track));
                }
                else {
                    track.borrow_mut().reactivate(&det.borrow(), self.frame_id, None);
                    refind_stracks.push(Rc::clone(track));
                }
            }

            for unmatch_idx in unmatched_track_idx {
                let track = &remain_tracked_stracks[unmatch_idx as usize];
                if track.borrow().state != STrackState::Lost {
                    track.borrow_mut().mark_lost();
                    current_lost_stracks.push(Rc::clone(track));
                }
            }
        }

        ////////////////////////////// Step 4: Init new stracks /////////////////////////////////
        let mut current_removed_stracks: Vec<StrackPtr> = Vec::new();
        {
            let dists = self.calc_iou_distance(&non_active_stracks, &remain_det_stracks);
            let (matches_idx, unmatch_unconfirmed_idx, unmatch_detection_idx)
                    = self.linear_assignment(dists, non_active_stracks.len() as i32, remain_det_stracks.len() as i32, 0.7)?;
            
            for match_idx in matches_idx {
                let track = &non_active_stracks[match_idx[0] as usize];
                let det = &remain_det_stracks[match_idx[1] as usize];
                track.borrow_mut().update(&det.borrow(), self.frame_id);
                current_tracked_stracks.push(Rc::clone(track));
            }

            for unmatch_idx in unmatch_unconfirmed_idx {
                let track = &non_active_stracks[unmatch_idx as usize];
                track.borrow_mut().mark_removed();
                current_removed_stracks.push(Rc::clone(track));
            }

            // Add new stracks
            for unmatch_idx in unmatch_detection_idx {
                let track = &remain_det_stracks[unmatch_idx as usize];
                if track.borrow().score < self.high_thresh {
                    continue;
                }
                self.track_id_count += 1;
                track.borrow_mut().activate(self.frame_id, self.track_id_count);
                current_tracked_stracks.push(Rc::clone(track));
            }
        }

        ////////////////////////// Step 5: Update state ///////////////////////////
        for lost_strack in &self.lost_stracks {
            if self.frame_id - lost_strack.borrow().frame_id > self.max_time_lost {
                lost_strack.borrow_mut().mark_removed();
                current_removed_stracks.push(Rc::clone(lost_strack));
            }
        }

        let mut cached_removed_stracks: Vec<StrackPtr> = self.removed_stracks.iter()
                                            .map(|(_, v)| Rc::clone(v)).collect();

        self.tracked_stracks = self.joint_stracks(&current_tracked_stracks, &refind_stracks);
        cached_removed_stracks = self.joint_stracks(&cached_removed_stracks, &current_removed_stracks);
        self.lost_stracks = self.sub_stracks(
                                &self.joint_stracks(
                                                &self.sub_stracks(
                                                    &self.lost_stracks, 
                                                    &self.tracked_stracks), &current_lost_stracks), &cached_removed_stracks);

        for strack in cached_removed_stracks {
            self.removed_stracks.put(strack.borrow().track_id, Rc::clone(&strack));
        }

        let (tracked_stracks_out, lost_stracks_out) = self.remove_duplicate_stracks(&self.tracked_stracks, &self.lost_stracks);
        self.tracked_stracks = tracked_stracks_out;
        self.lost_stracks = lost_stracks_out;

        Ok((self.tracked_stracks.clone(), self.lost_stracks.clone()))
    }

    fn calc_ious(&self, a_rect: Vec<Rect<f32>>, b_rect: Vec<Rect<f32>>) -> Vec<Vec<f32>> {
        let mut ious = vec![vec![0f32; b_rect.len()]; a_rect.len()];
        if a_rect.is_empty() || b_rect.is_empty() {
            return ious;
        }

        for (i, &a) in a_rect.iter().enumerate() {
            for (j, &b) in b_rect.iter().enumerate() {
                ious[i][j] = iou(&a, &b);
            }
        }

        ious
    }

    fn calc_iou_distance(&self, a_tracks: &[StrackPtr], b_tracks: &[StrackPtr]) -> Vec<Vec<f32>> {
        let a_rects: Vec<Rect<f32>> = a_tracks
                        .iter()
                        .map(|s| s.borrow().rect)
                        .collect();
        let b_rects: Vec<Rect<f32>> = b_tracks
                        .iter()
                        .map(|s| s.borrow().rect)
                        .collect();

        let ious = self.calc_ious(a_rects, b_rects);

        let cost_matrix = ious.iter()
                            .map(|row| {
                                row.iter().map(|&iou| 1.0 - iou)
                                    .collect()
                            }).collect();

        cost_matrix
    }

    fn joint_stracks(&self, a_tlist: &[StrackPtr], b_tlist: &[StrackPtr]) -> Vec<StrackPtr> {
        let mut exists: BTreeMap<u64, u64> = BTreeMap::new();
        let mut res: Vec<StrackPtr> = Vec::new();

        for track in a_tlist {
            exists.insert(track.borrow().track_id, 1);
            res.push(Rc::clone(track));
        }

        for track in b_tlist {
            let tid = track.borrow().track_id;
            if !exists.contains_key(&tid) {
                exists.insert(tid, 1);
                res.push(Rc::clone(track));
            }
        }

        res
    }

    fn sub_stracks(&self, a_tlist: &[StrackPtr], b_tlist: &[StrackPtr]) -> Vec<StrackPtr> {
        let mut stracks: BTreeMap<u64, StrackPtr> = BTreeMap::new();
        for track in a_tlist {
            stracks.insert(track.borrow().track_id, Rc::clone(track));
        }

        for track in b_tlist {
            let tid = track.borrow().track_id;
            if stracks.contains_key(&tid) {
                stracks.remove(&tid);
            }
        }

        let res = stracks.iter()
                    .map(|(_,v)| Rc::clone(v))
                    .collect();

        res
    }

    fn remove_duplicate_stracks(&self, a_stracks: &[StrackPtr], b_stracks: &[StrackPtr]) -> (Vec<StrackPtr>, Vec<StrackPtr>) {
        let ious = self.calc_iou_distance(a_stracks, b_stracks);

        let mut overlapping_combinations: Vec<(usize, usize)> = Vec::new();
        for (i, row) in ious.iter().enumerate() {
            for (j, &iou) in row.iter().enumerate() {
                if iou < 0.15 {
                    overlapping_combinations.push((i, j));
                }
            }
        }

        let mut a_overlapping = vec![false; a_stracks.len()];
        let mut b_overlapping = vec![false; b_stracks.len()];
        for (a_idx, b_idx) in overlapping_combinations {
            let timep = a_stracks[a_idx].borrow().frame_id - a_stracks[a_idx].borrow().start_frame_id;
            let timeq = b_stracks[b_idx].borrow().frame_id - b_stracks[b_idx].borrow().start_frame_id;
            if timep > timeq {
                b_overlapping[b_idx] = true;
            }
            else {
                a_overlapping[a_idx] = true;
            }
        }

        let a_res: Vec<StrackPtr> = a_stracks.iter()
                        .zip(a_overlapping.iter())
                        .filter(|&(_, &overlapping)| !overlapping)
                        .map(|(strack,_)| Rc::clone(strack))
                        .collect();

        let b_res: Vec<StrackPtr> = b_stracks.iter()
                        .zip(b_overlapping.iter())
                        .filter(|&(_, &overlapping)| !overlapping)
                        .map(|(strack,_)| Rc::clone(strack))
                        .collect();

        (a_res, b_res)
    }

    fn linear_assignment(&self, cost_matrix: Vec<Vec<f32>>, cost_matrix_size: i32, cost_matrix_size_size: i32, thresh: f32) 
                    -> Result<(Vec<Vec<i32>>, Vec<i32>, Vec<i32>), Box<dyn Error>>  {
    
        if cost_matrix_size == 0 || cost_matrix_size_size == 0 {
            let a_unmatched: Vec<i32> = (0..cost_matrix_size).collect();
            let b_unmatched: Vec<i32> = (0..cost_matrix_size_size).collect();
            return Ok((Vec::new(), a_unmatched, b_unmatched));
        }

        let mut a_unmatched: Vec<i32> = Vec::new();
        let mut b_unmatched: Vec<i32> = Vec::new();
        let mut matches: Vec<Vec<i32>> = Vec::new();

        let (rowsol, colsol, _) = self.exec_lapjv(cost_matrix, true, thresh, true)?;

        for (i, &row) in rowsol.iter().enumerate() {
            if row >= 0 {
                matches.push(vec![i as i32, row]);
            }
            else {
                a_unmatched.push(i as i32);
            }
        }

        for (j, &col) in colsol.iter().enumerate() {
            if col < 0 {
                b_unmatched.push(j as i32);
            }
        }

        Ok((matches, a_unmatched, b_unmatched))
    }

    fn exec_lapjv(&self, cost: Vec<Vec<f32>>, extend_cost: bool, cost_limit: f32, return_cost: bool) -> Result<(Vec<i32>, Vec<i32>, f64), Box<dyn Error>> {
        let mut cost_c: Vec<Vec<f32>> = cost.iter().map(|v| {
                                v.iter().map(|&i| i).collect()
                            }).collect();

        let mut cost_c_extended: Vec<Vec<f32>>;
        
        let mut rowsol: Vec<i32> = Vec::new();
        let mut colsol: Vec<i32> = Vec::new();

        let n_rows = cost.len();
        let n_cols = cost[0].len();
        rowsol.resize(n_rows, 0);
        colsol.resize(n_cols, 0);

        let mut n = 0;
        if n_rows == n_cols {
            n = n_rows;
        }
        else {
            if !extend_cost {
                return Err(format!("The 'extend_cost' variable should set True").into());
            }
        }

        if extend_cost || cost_limit < f32::MAX {
            n = n_rows + n_cols;
            cost_c_extended = vec![vec![0f32; n]; n];

            if cost_limit < f32::MAX {
                for row in cost_c_extended.iter_mut() {
                    for cost in row.iter_mut() {
                        *cost = cost_limit / 2.0;
                    }
                }
            }
            else {
                let mut cost_max = -1.0f32;
                for row in &cost_c {
                    for &cost in row {
                        if cost > cost_max {
                            cost_max = cost;
                        }
                    }
                }
                for row in &mut cost_c_extended {
                    for cost in row {
                        *cost = cost_max + 1f32;
                    }
                }
            }

            for row in cost_c_extended.iter_mut().skip(n_rows) {
                for cost in row.iter_mut().skip(n_cols) {
                    *cost = 0.0;
                }
            }
            for (r_ex, r) in cost_c_extended.iter_mut().zip(cost_c.iter()).take(n_rows) {
                for (cost_ex, cost) in r_ex.iter_mut().zip(r.iter()).take(n_cols) {
                    *cost_ex = *cost;
                }
            }

            cost_c = cost_c_extended;
        }

        let flat_costs = cost_c.iter().flat_map(|row| row.iter().copied()).collect();

        let costs = lapjv::Matrix::from_shape_vec((n, n), flat_costs)?;

        let (x_c, y_c) = lapjv::lapjv(&costs)?;
    
        let mut opt: f64 = 0.0;

        if n != n_rows {
            for (row, &assignment) in rowsol.iter_mut().zip(x_c.iter()).take(n_rows) {
                *row = if assignment >= n_cols {
                    -1
                } else {
                    assignment as i32
                };
            }

            for (col, &assignment) in colsol.iter_mut().zip(y_c.iter()).take(n_cols) {
                *col = if assignment >= n_rows {
                    -1
                } else {
                    assignment as i32
                };
            }

            if return_cost {
                for (i, &row) in rowsol.iter().enumerate() {
                    if row != -1 {
                        opt += cost_c[i][row as usize] as f64;
                    }
                }
            }
        }
        else if return_cost {
            for (i, &row) in rowsol.iter().enumerate() {
                opt += cost_c[i][row as usize] as f64;
            }
        }

        Ok((rowsol, colsol, opt))
    }
}

impl Default for ByteTracker {
    fn default() -> Self {
        const FRAME_RATE: i32 = 30;
        const TRACK_BUFFER: i32 = 30;
        let track_thresh = 0.5f32;
        let high_thresh = 0.6f32;
        let match_thresh = 0.8f32;

        Self::new(FRAME_RATE, TRACK_BUFFER, track_thresh, high_thresh, match_thresh)
    }
}