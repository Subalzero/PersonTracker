use crate::tracker::rect::Rect;

#[derive(Debug, Copy, Clone)]
pub struct Object {
    pub rect: Rect<f32>,
    pub label: i32,
    pub prob: f32
}