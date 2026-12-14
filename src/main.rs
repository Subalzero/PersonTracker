use std::collections::HashMap;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::path::{PathBuf};
use std::time::Instant;

use opencv::core::{Mat, Point, Rect, Rect_, Scalar};
use opencv::highgui::{WINDOW_AUTOSIZE, wait_key};
use opencv::prelude::*;
use opencv::videoio::CAP_MSMF;
use opencv::videoio::VideoCaptureProperties::{CAP_PROP_FRAME_HEIGHT, CAP_PROP_FRAME_WIDTH};
use opencv::{highgui, imgproc, videoio};

use person_tracker::googlenet::GoogleNet;
use person_tracker::object::Data;
use rsinference::Engine;
use person_tracker::{AgeCategory, BoundedVec, ByteTracker, FaceDetector, Gender, Object, Pending, PersonDetector, hungarian_match};
use rsinference::EngineType::TensorRT;

static EXIT_FLAG: AtomicBool = AtomicBool::new(false);

fn frame_loop(ov_engine: &Engine, trt_engine: &Engine, camera_index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/yolox_s.onnx";
    let face_model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/version-RFB-640.onnx";
    let gender_model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/gender_googlenet.onnx";
    let age_model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/age_googlenet.onnx";

    let detector = PersonDetector::new(trt_engine, &PathBuf::from_str(model_path)?, 0.3)?;
    let face_dectector = FaceDetector::new(trt_engine, &PathBuf::from_str(face_model_path)?)?;
    let gender_classifier = GoogleNet::new(trt_engine, &PathBuf::from_str(gender_model_path)?)?;
    let age_classifier = GoogleNet::new(trt_engine, &PathBuf::from_str(age_model_path)?)?;

    let mut tracker = ByteTracker::default();

    let mut cap = videoio::VideoCapture::new(camera_index as i32, CAP_MSMF)?;
    if !cap.is_opened()? {
        println!("Video Capture error.");
    }

    cap.set(CAP_PROP_FRAME_WIDTH.into(), 1920.0)?;
    cap.set(CAP_PROP_FRAME_HEIGHT.into(), 1080.0)?;

    highgui::named_window(&format!("Window {}", camera_index), WINDOW_AUTOSIZE)?;
    let mut prev = Mat::default();
    let mut frame = Mat::default();

    // Get first frame
    cap.read(&mut prev)?;
    detector.detect_async(&prev)?;
    face_dectector.detect_async(&prev)?;

    let mut frame_rates: BoundedVec<f64> = BoundedVec::default();
    let now = Instant::now();
    let mut last_dur = now.elapsed();
    loop {
        if EXIT_FLAG.load(Ordering::Relaxed) {
            break;
        }
        cap.read(&mut frame)?;
        if frame.empty() { break; }
        detector.detect_async(&frame)?;
        face_dectector.detect_async(&frame)?;
        
        let detections = detector.get_detections_async()?;
        let face_detections = face_dectector.get_detections_async()?;

        let (matches_idx, _, _) = hungarian_match(&detections, &face_detections,
             |(_, d), (_, f)| {
                let d_center = ((d.x2 - d.x1) / 2.0, d.y1);
                let f_center = ((f.x2 - f.x1) / 2.0, (f.y2 - f.y1) / 2.0);

                let square = |x: f64|  x * x ;
                
                let d_x_sqr = square(d_center.0 as f64 - f_center.0 as f64);
                let d_y_sqr = square(d_center.1 as f64 - f_center.1 as f64);

                (d_x_sqr + d_y_sqr).sqrt()
        });

        let mut pending_genders = HashMap::<usize, Pending>::new();
        let mut pending_ages = HashMap::<usize, Pending>::new();
        for (_, f_idx) in &matches_idx {
            let face = &face_detections[*f_idx];
            let face_rect = Rect::new(face.x1 as i32, face.y1 as i32, (face.x2 - face.x1) as i32, (face.y2 - face.y1) as i32);
            let roi = prev.roi(face_rect)?;

            let pending_gender = gender_classifier.run_async(&roi.clone_pointee())?;
            pending_genders.insert(*f_idx, pending_gender);

            let pending_age = age_classifier.run_async(&roi.clone_pointee())?;
            pending_ages.insert(*f_idx, pending_age);
        }

        let mut objects: Vec<Object> = Vec::new();
        for (i, detection) in detections.iter().enumerate() {
            let mut data = Data::default();
            let face_idx = matches_idx.iter().find(|(d, _)| i == *d).map(|t| t.1);
            if let Some(idx) = face_idx {
                let face = face_detections[idx];
                data.face_box = Some(person_tracker::Rect { x: face.x1, y: face.y1, w: face.x2 - face.x1 , h: face.y2 - face.y1 });

                if let Some(pending) = pending_genders.remove(&idx) {
                    // Get Gender
                    const GENDERS: [Gender; 2] = [Gender::Male, Gender::Female];
                    let gender = gender_classifier.get_pending_async(&pending)?;

                    data.gender = Some((GENDERS[gender.0].clone(), gender.1));
                }

                if let Some(pending) = pending_ages.remove(&idx) {
                    // Get Age
                    const AGE_CATEGORIES: [AgeCategory; 8] = [
                        AgeCategory::Age0to2,
                        AgeCategory::Age4to6,
                        AgeCategory::Age8to12,
                        AgeCategory::Age15to20,
                        AgeCategory::Age25to32,
                        AgeCategory::Age38to43,
                        AgeCategory::Age48to53,
                        AgeCategory::Age60to100
                    ];
                    let age = age_classifier.get_pending_async(&pending)?;

                    data.age_category = Some((AGE_CATEGORIES[age.0].clone(), age.1));
                }
            }
            
            objects.push(Object {
                rect: person_tracker::Rect { x: detection.x1, y: detection.y1, w: detection.x2 - detection.x1 , h: detection.y2 - detection.y1 },
                label: 0,
                prob: detection.score,
                data
            });
        }

        // Consume and remove all pending genders to remove mem leaks
        for (_, v) in pending_genders {
            gender_classifier.get_pending_async(&v)?;
        }
        for (_, v) in pending_ages {
            age_classifier.get_pending_async(&v)?;
        }

        let (tracked, _) = tracker.update(objects)?;

        // draw rectangles
        for detection in tracked {
            let track = detection.borrow();
            let rect = track.rect;
            imgproc::rectangle(&mut prev, 
                Rect_::new(rect.x as i32, rect.y as i32, rect.w as i32, rect.h as i32), 
                Scalar::from((0.0, 0.0, 255.0)),2, imgproc::LINE_AA, 0)?;

            if let Some(face_rect) = &track.data.face_box {
                imgproc::rectangle(&mut prev, 
                    Rect_::new(face_rect.x as i32, face_rect.y as i32, face_rect.w as i32, face_rect.h as i32), 
                    Scalar::from((255.0, 0.0, 0.0)),2, imgproc::LINE_AA, 0)?;
            }

            if let Some(gender) = &track.data.gender {
                let g_label = format!("Gender: {:?}, {:.1}", gender.0, gender.1);
                imgproc::put_text(&mut prev, &g_label,  Point {x: rect.x as i32 + 10, y: rect.y as i32 + 15} , 
                imgproc::FONT_HERSHEY_COMPLEX_SMALL, 0.5, Scalar::new(0.0, 255.0, 0.0, 0.0), 1, imgproc::LINE_AA, false)?;
            }

            if let Some(age) = &track.data.age_category {
                let a_label = format!("Age: {:?}, {:.1}", age.0, age.1);
                imgproc::put_text(&mut prev, &a_label,  Point {x: rect.x as i32 + 10, y: rect.y as i32 + 25} , 
                imgproc::FONT_HERSHEY_COMPLEX_SMALL, 0.5, Scalar::new(0.0, 255.0, 0.0, 0.0), 1, imgproc::LINE_AA, false)?;
            }

            let dwell = track.dwell_secs(30.0); // frame rate matches ByteTracker::default
            let label = if dwell >= 5.0 {
                format!("{} loiter {:.1}s", track.track_id, dwell)
            } else {
                format!("{} {:.1}s", track.track_id, dwell)
            };
            imgproc::put_text(&mut prev, &label,  Point {x: rect.x as i32, y: rect.y as i32} , 
                imgproc::FONT_HERSHEY_COMPLEX_SMALL, 0.5, Scalar::new(0.0, 255.0, 0.0, 0.0), 1, imgproc::LINE_AA, false)?;
        }

        let elapsed = now.elapsed();
        let diff = elapsed - last_dur;
        last_dur = elapsed;
        let frame_rate = 1e9 / diff.as_nanos() as f64;
        frame_rates.push(frame_rate);
        let ave = frame_rates.iter().fold(0.0, |acc, x| acc + x) / frame_rates.len() as f64;

        imgproc::put_text(&mut prev, &format!("{:.1} fps", ave),  Point {x: 10, y: 10} , 
                imgproc::FONT_HERSHEY_COMPLEX_SMALL, 0.7, Scalar::new(0.0, 0.0, 255.0, 0.0), 1, imgproc::LINE_AA, false)?;

        highgui::imshow(&format!("Window {}", camera_index), &prev)?;

        std::mem::swap(&mut prev, &mut frame);
        if wait_key(1)? == 27 {
            EXIT_FLAG.store(true, Ordering::Relaxed);
            break;
        }
    }


    cap.release()?;

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ov_engine = Engine::load(rsinference::EngineType::OpenVINO)?;
    let trt_engine = Engine::load(TensorRT)?;
    println!("Engine loaded: {:?}", ov_engine);
    println!("Engine loaded: {:?}", trt_engine);

    thread::scope(|s| {
        let ov_engine_ref = &ov_engine;
        let trt_engine_ref = &trt_engine;
        let handles: Vec<_>  = (0..2)
            .map(|i| {
                s.spawn(move || {
                    frame_loop(ov_engine_ref, trt_engine_ref, i).expect("Track error");
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    });
    
    Ok(())
}
