use core::fmt;

use crate::tracker::rect::Rect;

#[non_exhaustive]
#[derive(Clone, Copy)]
pub enum AgeCategory {
    Age0to2,
    Age4to6,
    Age8to12,
    Age15to20,
    Age25to32,
    Age38to43,
    Age48to53,
    Age60to100
}

impl fmt::Debug for AgeCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Age0to2 => write!(f, "(0-2)"),
            Self::Age4to6 => write!(f, "(4-6)"),
            Self::Age8to12 => write!(f, "(8-12)"),
            Self::Age15to20 => write!(f, "(15-20)"),
            Self::Age25to32 => write!(f, "(25-32)"),
            Self::Age38to43 => write!(f, "(38-43)"),
            Self::Age48to53 => write!(f, "(48-53)"),
            Self::Age60to100 => write!(f, "(60-100)"),
        }
    }
}

#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum Gender {
    Male,
    Female
}

#[non_exhaustive]
#[derive(Debug, Clone, Default)]
pub struct Data {
    pub face_box: Option<Rect<f32>>,
    pub gender: Option<(Gender, f32)>,
    pub age_category: Option<(AgeCategory, f32)>
}

impl Data {
    pub fn merge_from(&mut self, other: &Self) {
        if other.face_box.is_some() {
            self.face_box = other.face_box.clone();
        }
        if other.gender.is_some() {
            self.gender = other.gender;
        }
        if other.age_category.is_some() {
            self.age_category = other.age_category;
        }
    }
}

#[derive(Debug, Clone)]
pub struct Object {
    pub rect: Rect<f32>,
    pub label: i32,
    pub prob: f32,
    pub data: Data
}