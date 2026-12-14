use std::{path::PathBuf};

use opencv::{core::{CV_32F, Mat, Scalar, Size, subtract}, imgproc};
use opencv::core::*;
use rsinference::{Engine, InferInstance, types::{Dtype, Shape, Tensor}};

use crate::{Pending, Result};

pub struct GoogleNet<'e> {
    instance: InferInstance<'e>,
    input_name: String,
    input_shape: Shape,
    width: i32,
    height: i32
}

impl<'e> GoogleNet<'e> {
    pub fn new(engine: &'e Engine, model_path: &PathBuf) -> Result<Self> {
        let cfg = r#"{
            "n_contexts": 15,
            "device_id": 0
        }"#;
        let instance = engine.create_infer_instance(model_path, Some(cfg))?;
        let input_name = instance.input_name(0)?;
        let input_shape = instance.input_shape(0)?;
        let width = i32::try_from(input_shape[3])?;
        let height = i32::try_from(input_shape[2])?;

        Ok(Self {
            instance,
            input_name,
            input_shape,
            width,
            height
        })
    }

    fn preprocess(&self, frame: &Mat) -> Result<Vec<u8>> {
        let mut rgb = Mat::default();
        imgproc::cvt_color_def(frame, &mut rgb, imgproc::COLOR_BGR2RGB)?;

        let mut resized = Mat::default();
        imgproc::resize(&rgb, &mut resized, Size::new(224, 224), 0.0, 0.0, imgproc::INTER_LINEAR)?;

        let mean = Scalar::new(104.0, 117.0, 123.0, 0.0);

        let mut sub = Mat::default();
        subtract(&resized, &mean, &mut sub, &opencv::core::no_array(), CV_32F)?;

        let mut channels = Vector::<Mat>::new();
        opencv::core::split(&sub, &mut channels)?;

        let mut bytes = Vec::<u8>::with_capacity(self.width as usize * self.height as usize * std::mem::size_of::<f32>() * 3);
        for c in channels {
            bytes.extend_from_slice(c.data_bytes()?);
        }

        Ok(bytes)
    }

    fn postprocess(&self, outputs: &[Tensor]) -> Result<(usize, f32)> {
        let out = outputs.first().ok_or("inference returned not output")?;
        let data = as_f32(out)?;

        let max = data.iter().enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|i| (i.0, *i.1)).unwrap();

        Ok(max)
    }

    pub fn run(&self, frame: &Mat) -> Result<(usize, f32)> {
        let data = self.preprocess(frame)?;
        let tensor = Tensor {
            name: self.input_name.clone(),
            shape: self.input_shape.clone(),
            dtype: Dtype::F32,
            data
        };

        let id = self.instance.infer(&[tensor])?;
        let output = self.instance.get_results(id)?;

        self.postprocess(&output)
    }

    pub fn run_async(&self, frame: &Mat) -> Result<Pending> {
        let data = self.preprocess(frame)?;
        let tensor = Tensor {
            name: self.input_name.clone(),
            shape: self.input_shape.clone(),
            dtype: Dtype::F32,
            data
        };

        let id = self.instance.infer_async(&[tensor])?;

        Ok(Pending { r: 1.0, request_id: id, frame_w: frame.cols(), frame_h: frame.rows() })
    }

    pub fn get_pending_async(&self, pending: &Pending) -> Result<(usize, f32)> {
        let outputs = self.instance.get_results(pending.request_id)?;

        self.postprocess(&outputs)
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