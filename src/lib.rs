mod detector;
mod tracker;
mod utils;
mod algo;

pub use detector::{Detection, PersonDetector, FaceDetector};
pub use tracker::*;
pub use utils::*;
pub use algo::*;