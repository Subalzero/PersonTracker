use nalgebra::*;
use num_traits::{Num, ToPrimitive};

pub type Tlwh<T> = SMatrix<T, 1, 4>;
pub type Xyah<T> = SMatrix<T, 1, 4>;
pub type Tlbr<T> = SMatrix<T, 1, 4>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rect<T> {
    pub x: T,
    pub y: T,
    pub w: T,
    pub h: T
}

impl<T: RealField + Copy> Rect<T> {
    pub fn new(x: T, y: T, w: T, h: T) -> Self {
        Self { x, y, w, h }
    }

    pub fn from_tlwh(tlwh: Tlwh<T>) -> Self {
        Self { x: tlwh[0], y: tlwh[1], w: tlwh[2], h: tlwh[3] }
    }

    pub fn to_tlwh(&self) -> Tlwh<T> {
        SMatrix::<T, 1, 4>::from_row_slice(&[self.x, self.y, self.w, self.h])
    }

    pub fn from_xyah(xyah: Xyah<T>) -> Self {
        let w = xyah[2] * xyah[3];
        let h = xyah[3];
        let x = xyah[0] - w / (T::one() + T::one());
        let y = xyah[1] - h / (T::one() + T::one());
        Self { x, y, w, h }
    }

    pub fn to_xyah(&self) -> Xyah<T> {
        let x_center = self.x + self.w / (T::one() + T::one());
        let y_center = self.y + self.h / (T::one() + T::one());
        let aspect_ratio = self.w / self.h;
        SMatrix::<T, 1, 4>::from_row_slice(&[x_center, y_center, aspect_ratio, self.h])
    }

    pub fn from_tlbr(tlbr: Tlbr<T>) -> Self {
        let w = tlbr[2] - tlbr[0];
        let h = tlbr[3] - tlbr[1];
        Self { x: tlbr[0], y: tlbr[1], w, h }
    }

    pub fn to_tlbr(&self) -> Tlbr<T> {
        SMatrix::<T, 1, 4>::from_row_slice(&[self.x, self.y, self.x + self.w, self.y + self.h])
    }
}

pub fn iou<T: RealField + Copy + ToPrimitive>(
    rect1: &Rect<T>,
    rect2: &Rect<T>,
) -> f32 {
    let x1 = rect1.x.to_f32().unwrap().max(rect2.x.to_f32().unwrap());
    let y1 = rect1.y.to_f32().unwrap().max(rect2.y.to_f32().unwrap());

    let x2 = (rect1.x + rect1.w).to_f32().unwrap()
        .min((rect2.x + rect2.w).to_f32().unwrap());

    let y2 = (rect1.y + rect1.h).to_f32().unwrap()
        .min((rect2.y + rect2.h).to_f32().unwrap());

    let intersection_w = (x2 - x1).max(0.0);
    let intersection_h = (y2 - y1).max(0.0);

    let intersection = intersection_w * intersection_h;

    let area1 = rect1.w.to_f32().unwrap() * rect1.h.to_f32().unwrap();
    let area2 = rect2.w.to_f32().unwrap() * rect2.h.to_f32().unwrap();

    let union = area1 + area2 - intersection;

    if union <= f32::EPSILON {
        return 0.0;
    }

    intersection / union
}