pub struct Lru<K, V> { map: HashMap<K, V>, order: VecDeque<K>, cap: usize }
impl<K: Eq + Hash + Clone, V> Lru<K, V> {
    pub fn insert(&mut self, k: K, v: V) {
        if self.map.len() == self.cap { if let Some(old) = self.order.pop_back() { self.map.remove(&old); } }
        self.map.insert(k.clone(), v);
        self.order.push_front(k);
    }
}
