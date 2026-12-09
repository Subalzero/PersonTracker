use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::Path;

use opencv::core::{self, CV_8UC3, CV_32F, Mat, Rect, Scalar, Size, Vector};
use opencv::imgproc::{self, INTER_LINEAR};
use opencv::prelude::*;

use rsinference::RequestId;
use rsinference::engine::{Engine, InferInstance};
use rsinference::types::{Dtype, Shape, Tensor};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32
}

struct Pending {
    r: f32,
    request_id: RequestId,
    frame_w: i32,
    frame_h: i32
}

pub struct PersonDetector<'e> {
    instance: InferInstance<'e>,
    threshold: f32,
    input_name: String,
    input_shape: Shape,
    width: i32,
    height: i32,

    pending: RefCell<VecDeque<Pending>>
}

const STRIDES: [usize; 3] = [8, 16, 32];
const NUM_CLASSES: usize = 80;
const PERSON: usize = 0;
const NMS_IOU: f32 = 0.25;

impl<'e> PersonDetector<'e> {
    pub fn new(engine: &'e Engine, model: &Path, threshold: f32) -> Result<Self> {
        let cfg = r#"{
            "device": "GPU",
            "num_infer_requests": 2
         }"#;
        let instance = engine
            .create_infer_instance(&model.to_path_buf(), Some(cfg))?;

        let input_name = instance.input_name(0)?;
        let input_shape = instance.input_shape(0)?;
        let height = i32::try_from(input_shape[2])?;
        let width = i32::try_from(input_shape[3])?;
        Ok(Self { instance, threshold, input_name, input_shape, width, height, pending: RefCell::new(VecDeque::new()) })
    }

    pub fn preprocess(&self, frame: &Mat) -> Result<(Vec<u8>, f32)> {
        let r = (self.width as f32 / frame.cols() as f32).min(self.height as f32 / frame.rows() as f32);
        let (nw, nh) = ((frame.cols() as f32 * r) as i32, (frame.rows() as f32 * r) as i32);

        let mut resized = Mat::default();
        imgproc::resize(frame, &mut resized, Size::new(nw, nh), 
                0.0, 0.0, imgproc::INTER_LINEAR)?;

        let mut canvas = Mat::new_rows_cols_with_default(self.height, self.width, CV_8UC3,
             Scalar::all(114.0))?;
        let mut roi = canvas.roi_mut(Rect::new(0, 0, nw, nh))?;
        resized.copy_to(&mut roi)?;

        let mut float = Mat::default();
        canvas.convert_to(&mut float, CV_32F, 1.0, 0.0)?;
        let mut planes = Vector::<Mat>::new();
        core::split(&float, &mut planes)?;

        let mut bytes = Vec::with_capacity((self.width * self.height * 3 * 4) as usize);
        for p in planes.iter() {
            bytes.extend_from_slice(p.data_bytes()?);
        }

        Ok((bytes, r))
    }

    pub fn postprocess(&self, outputs: &[Tensor], r: f32, frame_w: i32, frame_h: i32) -> Result<Vec<Detection>> {
        let out = outputs.first().ok_or("model returned no output.")?;
        let data = as_f32(out)?;
        let row = 5 + NUM_CLASSES;

        let (in_w, in_h) = (self.width as usize, self.height as usize);
        let (max_x, max_y) = ((frame_w - 1) as f32, (frame_h - 1) as f32);

        let mut dets = Vec::new();
        let mut anchor = 0usize;

        for &stride in &STRIDES {
            let (gw, gh) = (in_w / stride, in_h / stride);
            for gy in 0..gh {
                for gx in 0..gw {
                    let p = &data[anchor * row..(anchor + 1) * row];
                    anchor += 1;

                    let score = p[4] * p[5 + PERSON];
                    if score < self.threshold {
                        continue;
                    }

                    let s = stride as f32;
                    let cx = (p[0] + gx as f32) * s;
                    let cy = (p[1] + gy as f32) * s;
                    let w = p[2].exp() * s;
                    let h = p[3].exp() * s;

                    dets.push(Detection {
                        x1: ((cx - w / 2.0) / r).clamp(0.0, max_x),
                        y1: ((cy - h / 2.0) / r).clamp(0.0, max_y),
                        x2: ((cx + w / 2.0) / r).clamp(0.0, max_x),
                        y2: ((cy + h / 2.0) / r).clamp(0.0, max_y),
                        score,
                    });
                }
            }
        }

        if anchor * row != data.len() {
            return Err(format!("expected {} values, got {}", anchor * row, data.len()).into());
        }

        Ok(nms(dets, NMS_IOU))

    }

    pub fn detect(&self, frame: &Mat) -> Result<Vec<Detection>> {
        let (data, r) = self.preprocess(frame)?;
        let input = Tensor {
            name: self.input_name.clone(),
            shape: self.input_shape.clone(),
            dtype: Dtype::F32,
            data: data
        };

        let id = self.instance.infer(&[input])?;
        let outputs = self.instance.get_results(id)?;
        self.postprocess(&outputs, r, frame.cols(), frame.rows())
    }

    pub fn detect_async(&self, frame: &Mat) -> Result<()> {
        let (data, r) = self.preprocess(frame)?;
        let input = Tensor {
            name: self.input_name.clone(),
            shape: self.input_shape.clone(),
            dtype: Dtype::F32,
            data: data
        };

        let id = self.instance.infer_async(&[input])?;
        self.pending.borrow_mut().push_back(Pending {
            r, request_id: id, frame_w: frame.cols(), frame_h: frame.rows()
        });
        Ok(())
    }

    pub fn get_detections_async(&self) -> Result<Vec<Detection>> {
        let pending = self.pending.borrow_mut().pop_front().ok_or("no frame pending")?;
        let outputs = self.instance.get_results(pending.request_id)?;
        self.postprocess(&outputs, pending.r, pending.frame_w, pending.frame_h)
    }
}


fn as_f32(t: &Tensor) -> Result<Vec<f32>> {
    if t.dtype != Dtype::F32 {
        return Err(format!("tensor '{}' is {:?}, expected F32", t.name, t.dtype).into());
    }

    Ok(t.data.chunks_exact(4)
            .map(|c| f32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let iw = (a.x2.min(b.x2) - a.x1.max(b.x1)).max(0.0);
    let ih = (a.y2.min(b.y2) - a.y1.max(b.y1)).max(0.0);
    let inter = iw * ih;
    let area = |d: &Detection| (d.x2 - d.x1) * (d.y2 - d.y1);
    inter / (area(a) + area(b) - inter + 1e-6)
}

fn nms(mut dets: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep: Vec<Detection> = Vec::new();
    for d in dets {
        if keep.iter().all(|k| iou(k, &d) <= iou_thr) {
            keep.push(d);
        }
    }
    keep
}