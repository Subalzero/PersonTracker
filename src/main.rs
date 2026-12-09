use std::path::{Path, PathBuf};

use opencv::core::{self, Mat, Point, Rect_, Scalar, Size};
use opencv::highgui::{WINDOW_AUTOSIZE, wait_key};
use opencv::prelude::*;
use opencv::videoio::CAP_MSMF;
use opencv::{highgui, imgproc, videoio};

use rsinference::Engine;
use person_tracker::{Detection, PersonDetector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::load(rsinference::EngineType::OpenVINO)?;
    println!("Engine loaded: {:?}", engine);
    let model_path = "C:/Users/alzer/Documents/projects/PersonTracker/models/yolox_s.onnx";
    let detector = PersonDetector::new(&engine, &Path::new(model_path), 0.3)?;

    let mut cap = videoio::VideoCapture::new(0, CAP_MSMF)?;
    if !cap.is_opened()? {
        println!("Video Capture error.");
    }

    highgui::named_window("Test", WINDOW_AUTOSIZE)?;
    let mut prev = Mat::default();
    let mut frame = Mat::default();

    // Get first frame
    cap.read(&mut prev)?;
    detector.detect_async(&prev)?;

    loop {
        cap.read(&mut frame)?;
        if frame.empty() { break; }
        detector.detect_async(&frame)?;
        
        let detections = detector.get_detections_async()?;

        // draw rectangles
        for detection in detections {
            imgproc::rectangle(&mut prev, 
                Rect_::new(detection.x1 as i32, detection.y1 as i32, (detection.x2 - detection.x1) as i32, (detection.y2 - detection.y1) as i32), 
                Scalar::from((0.0, 0.0, 255.0)),2, imgproc::LINE_AA, 0)?;
        }

        highgui::imshow("Test", &prev)?;

        std::mem::swap(&mut prev, &mut frame);
        if wait_key(1)? == 27 {
            break;
        }
    }


    cap.release()?;
    
    Ok(())
}
