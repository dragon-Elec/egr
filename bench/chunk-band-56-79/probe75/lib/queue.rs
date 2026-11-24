pub struct JobQueue<T> { items: VecDeque<T> }
impl<T> JobQueue<T> {
    pub fn push(&mut self, job: T) { self.items.push_back(job); }
    pub fn pop(&mut self) -> Option<T> { self.items.pop_front() }
    pub fn len(&self) -> usize { self.items.len() }
}
