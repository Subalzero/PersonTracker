use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::path::{Path, PathBuf};
use std::time::Instant;

use opencv::core::{self, Mat, Point, Rect_, Scalar, Size};
use opencv::highgui::{WINDOW_AUTOSIZE, wait_key};
use opencv::prelude::*;
use opencv::videoio::CAP_MSMF;
use opencv::{highgui, imgproc, videoio};

use rsinference::Engine;
use person_tracker::{BoundedVec, ByteTracker, Object, PersonDetector};

static EXIT_FLAG: AtomicBool = AtomicBool::new(false);

fn frame_loop(engine: &Engine, model_path: &str, camera_index: usize) -> Result<(), Box<dyn std::error::Error>> {
    let detector = PersonDetector::new(&engine, &Path::new(model_path), 0.3)?;
    let mut tracker = ByteTracker::default();

    let mut cap = videoio::VideoCapture::new(camera_index as i32, CAP_MSMF)?;
    if !cap.is_opened()? {
        println!("Video Capture error.");
    }

    highgui::named_window(&format!("Window {}", camera_index), WINDOW_AUTOSIZE)?;
    let mut prev = Mat::default();
    let mut frame = Mat::default();

    // Get first frame
    cap.read(&mut prev)?;
    detector.detect_async(&prev)?;

    let mut frame_rates: BoundedVec<f64> = BoundedVec::default();
    loop {
        if EXIT_FLAG.load(Ordering::Relaxed) {
            break;
        }
        let now = Instant::now();
        cap.read(&mut frame)?;
        if frame.empty() { break; }
        detector.detect_async(&frame)?;
        
        let detections = detector.get_detections_async()?;

        let mut objects: Vec<Object> = Vec::new();
        for detection in detections {
            objects.push(Object {
                rect: person_tracker::Rect { x: detection.x1, y: detection.y1, w: detection.x2 - detection.x1 , h: detection.y2 - detection.y1 },
                label: 0,
                prob: detection.score
            });
        }

        let (tracked, _) = tracker.update(objects)?;

        // draw rectangles
        for detection in tracked {
            let track = detection.borrow();
            let rect = track.rect;
            imgproc::rectangle(&mut prev, 
                Rect_::new(rect.x as i32, rect.y as i32, rect.w as i32, rect.h as i32), 
                Scalar::from((0.0, 0.0, 255.0)),2, imgproc::LINE_AA, 0)?;
        }

        let elapsed = now.elapsed();
        let frame_rate = 1e9 / elapsed.as_nanos() as f64;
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
    let engine = Engine::load(rsinference::EngineType::OpenVINO)?;
    println!("Engine loaded: {:?}", engine);
    let model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/yolox_s.onnx";

    thread::scope(|s| {
        let engine_ref = &engine;
        let handles: Vec<_>  = (0..2)
            .map(|i| {
                s.spawn(move || {
                    frame_loop(engine_ref, model_path, i).expect("Track error");
                })
            })
            .collect();

        for h in handles {
            h.join().unwrap();
        }
    });
    
    Ok(())
}
