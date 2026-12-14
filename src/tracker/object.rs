use crate::tracker::rect::Rect;

#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct Data {
    pub face_box: Option<Rect<f32>>
}

#[derive(Debug, Clone)]
pub struct Object {
    pub rect: Rect<f32>,
    pub label: i32,
    pub prob: f32,
    pub data: Data
}