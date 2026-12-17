use std::collections::{VecDeque};
use std::hash::Hash;
use std::collections::vec_deque::Iter;

#[derive(Debug, Clone)]
pub struct BoundedVec<T> {
    buf: VecDeque<T>,
    max: usize
}

impl<T> BoundedVec<T> {
    pub fn new(max: usize) -> Self {
        Self {buf: VecDeque::new(), max}
    }

    pub fn push(&mut self, item: T) {
        if self.max == 0 {
            return;
        }

        if self.buf.len() == self.max {
            self.buf.pop_front();
        }

        self.buf.push_back(item);
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn iter(&self) -> Iter<'_, T> {
        self.buf.iter()
    }

    pub fn extend_from_slice(&mut self, slice: &[T]) 
    where
        T: Clone
    {
        let start = slice.len().saturating_sub(self.max);
        for item in &slice[start..] {
            self.push(item.clone());
        }
    }
}

impl<T: Clone> BoundedVec<T> {
    pub fn extend_from_self(&mut self, other: &Self) {
        for item in other.iter() {
            self.push(item.clone());
        }
    }
}

impl<T: PartialEq + Clone> BoundedVec<T> {
    pub fn mode(&self) -> Option<T> {
        self.iter()
            .max_by_key(|a| self.iter().filter(|b| *b == *a).count()).cloned()
    }
}

impl<'a, T: Hash + Eq + Clone> IntoIterator for &'a BoundedVec<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T> Default for BoundedVec<T> {
    fn default() -> Self {
        Self {buf: VecDeque::new(), max: 50usize}
    }
}