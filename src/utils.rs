use std::collections::{HashMap, VecDeque};
use std::hash::Hash;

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

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.buf.iter()
    }
}

impl<T> Default for BoundedVec<T> {
    fn default() -> Self {
        Self {buf: VecDeque::new(), max: 50usize}
    }
}

const NIL: usize = usize::MAX;

#[derive(Clone, Debug)]
struct Node<K, V> {
    key: K,
    value: V,
    prev: usize,
    next: usize
}

pub struct Iter<'a, K, V> {
    nodes: &'a [Node<K, V>],
    front: usize,
    back: usize,
    remaining: usize
}

#[derive(Clone, Debug)]
pub struct LRUCache<K, V> {
    map: HashMap<K, usize>,
    nodes: Vec<Node<K, V>>,
    head: usize,
    tail: usize,
    cap: usize
}

impl<K: Hash + Eq + Clone, V> LRUCache<K, V> {
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            nodes: Vec::with_capacity(cap),
            head: NIL,
            tail: NIL,
            cap
        }
    }

    fn unlink(&mut self, i: usize) {
        let (p, n) = (self.nodes[i].prev, self.nodes[i].next);
        if p != NIL { self.nodes[p].next = n; } else { self.head = n; }
        if n != NIL { self.nodes[n].prev = p; } else { self.tail = p; }
    }

    fn push_back(&mut self, i: usize) {
        self.nodes[i].prev = self.tail;
        self.nodes[i].next = NIL;
        if self.tail != NIL { self.nodes[self.tail].next = i; } else { self.head = i; }
        self.tail = i;
    }

    fn move_to_back(&mut self, i: usize) {
        if self.tail != i {
            self.unlink(i);
            self.push_back(i);
        }
    }

    pub fn put(&mut self, key: K, value: V) {
        if self.cap == 0 {
            return;
        }
        if let Some(&i) = self.map.get(&key) {
            self.nodes[i].value = value;
            self.move_to_back(i);
            return;
        }
        let i = if self.nodes.len() < self.cap {
            self.nodes.push(Node { key: key.clone(), value, prev: NIL, next: NIL });
            self.nodes.len() - 1
        } else {
            // Full reuse the least-recent slot
            let i = self.head;
            self.unlink(i);
            let old = std::mem::replace(&mut self.nodes[i], Node { key: key.clone(), value, prev: NIL, next: NIL });
            self.map.remove(&old.key);
            i
        };
        self.push_back(i);
        self.map.insert(key, i);
    }

    pub fn get(&mut self, key: K) -> Option<&V> {
        let i = *self.map.get(&key)?;
        self.move_to_back(i);
        Some(&self.nodes[i].value)
    }

    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            nodes: &self.nodes,
            front: self.head,
            back: self.tail,
            remaining: self.map.len()
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let node = &self.nodes[self.front];
        self.front = node.next;
        self.remaining -= 1;
        Some((&node.key, &node.value))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl <'a, K, V> DoubleEndedIterator for Iter<'a, K, V> {
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        let node = &self.nodes[self.back];
        self.back = node.prev;
        self.remaining -= 1;
        Some((&node.key, &node.value))
    }
}

impl<'a, K, V> ExactSizeIterator for Iter<'a, K, V> {}

impl<'a, K: Hash + Eq + Clone, V> IntoIterator for &'a LRUCache<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}