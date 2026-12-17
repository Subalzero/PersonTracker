use rsinference::RequestId;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Debug, Clone, Copy)]
pub struct Detection {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub score: f32
}

pub struct Pending {
    pub r: f32,
    pub request_id: RequestId,
    pub frame_w: i32,
    pub frame_h: i32
}