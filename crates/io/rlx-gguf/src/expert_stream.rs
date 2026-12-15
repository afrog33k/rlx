// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
//
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Clean-room asynchronous SSD/storage expert streaming (`io_uring` + `pread` fallback),
//! strict priority I/O scheduler (`Demand > Prefetch > Background`), and decayed-frequency
//! tail-scan LRU expert cache.

use std::collections::{HashMap, VecDeque};
use std::io;
use std::os::fd::RawFd;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::sync::atomic::{AtomicU32, Ordering};

/// One scattered file read request targeting caller-owned storage.
#[derive(Debug)]
pub struct ReadReq<'a> {
    pub offset: u64,
    pub dst: &'a mut [u8],
}

/// Abstract batch file reader (`IoUringReader` on Linux x86_64 or `PreadReader` fallback).
pub trait BatchReader {
    fn is_io_uring(&self) -> bool;
    fn read_batch(&mut self, fd: RawFd, reqs: &mut [ReadReq<'_>]) -> io::Result<usize>;
}

/// Portable synchronous `libc::pread` batch reader.
#[derive(Debug, Default, Clone, Copy)]
pub struct PreadReader;

impl BatchReader for PreadReader {
    fn is_io_uring(&self) -> bool {
        false
    }

    fn read_batch(&mut self, fd: RawFd, reqs: &mut [ReadReq<'_>]) -> io::Result<usize> {
        let mut total_bytes = 0usize;
        for req in reqs.iter_mut() {
            let mut done = 0usize;
            while done < req.dst.len() {
                let n = unsafe {
                    libc::pread(
                        fd,
                        req.dst[done..].as_mut_ptr() as *mut libc::c_void,
                        req.dst.len() - done,
                        (req.offset + done as u64) as libc::off_t,
                    )
                };
                if n < 0 {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    return Err(err);
                }
                if n == 0 {
                    return Err(io::Error::new(
                        io::ErrorKind::UnexpectedEof,
                        "pread hit unexpected EOF",
                    ));
                }
                done += n as usize;
            }
            total_bytes += done;
        }
        Ok(total_bytes)
    }
}

/// Linux `x86_64` direct-syscall `io_uring` batch reader (zero external crates).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub struct IoUringReader {
    ring_fd: RawFd,
    sq_ptr: *mut u8,
    sq_map_len: usize,
    cq_ptr: *mut u8,
    cq_map_len: usize,
    single_mmap: bool,
    sqes_ptr: *mut IoUringSqe,
    sqes_map_len: usize,
    sq_entries: u32,
    sq_head_off: usize,
    sq_tail_off: usize,
    sq_mask: u32,
    sq_array_off: usize,
    cq_head_off: usize,
    cq_tail_off: usize,
    cq_mask: u32,
    cqes_off: usize,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod uapi {
    pub const SYS_IO_URING_SETUP: libc::c_long = 425;
    pub const SYS_IO_URING_ENTER: libc::c_long = 426;
    pub const IORING_OP_READ: u8 = 22;
    pub const IORING_ENTER_GETEVENTS: libc::c_uint = 1;
    pub const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;
    pub const IORING_OFF_SQ_RING: libc::off_t = 0;
    pub const IORING_OFF_CQ_RING: libc::off_t = 0x0800_0000;
    pub const IORING_OFF_SQES: libc::off_t = 0x1000_0000;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IoSqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub flags: u32,
        pub dropped: u32,
        pub array: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IoCqringOffsets {
        pub head: u32,
        pub tail: u32,
        pub ring_mask: u32,
        pub ring_entries: u32,
        pub overflow: u32,
        pub cqes: u32,
        pub flags: u32,
        pub resv1: u32,
        pub user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IoUringParams {
        pub sq_entries: u32,
        pub cq_entries: u32,
        pub flags: u32,
        pub sq_thread_cpu: u32,
        pub sq_thread_idle: u32,
        pub features: u32,
        pub wq_fd: u32,
        pub resv: [u32; 3],
        pub sq_off: IoSqringOffsets,
        pub cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IoUringSqe {
        pub opcode: u8,
        pub flags: u8,
        pub ioprio: u16,
        pub fd: i32,
        pub off: u64,
        pub addr: u64,
        pub len: u32,
        pub rw_flags: u32,
        pub user_data: u64,
        pub buf_index: u16,
        pub personality: u16,
        pub splice_fd_in: i32,
        pub addr3: u64,
        pub resv: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct IoUringCqe {
        pub user_data: u64,
        pub res: i32,
        pub flags: u32,
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use uapi::{
    IORING_ENTER_GETEVENTS, IORING_FEAT_SINGLE_MMAP, IORING_OFF_CQ_RING, IORING_OFF_SQ_RING,
    IORING_OFF_SQES, IORING_OP_READ, IoUringCqe, IoUringParams, IoUringSqe, SYS_IO_URING_ENTER,
    SYS_IO_URING_SETUP,
};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl IoUringReader {
    /// Set up a kernel `io_uring` queue with `entries` submission slots.
    pub fn try_new(entries: u32) -> io::Result<Self> {
        let mut params = IoUringParams::default();
        let ring_fd = unsafe {
            libc::syscall(
                SYS_IO_URING_SETUP,
                entries.max(8),
                &mut params as *mut IoUringParams,
            )
        };
        if ring_fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let ring_fd = ring_fd as RawFd;

        let sq_sz = params.sq_off.array as usize
            + (params.sq_entries as usize) * std::mem::size_of::<u32>();
        let cq_sz = params.cq_off.cqes as usize
            + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
        let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
        let sq_map_len = if single_mmap { sq_sz.max(cq_sz) } else { sq_sz };

        let sq_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sq_map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQ_RING,
            )
        };
        if sq_ptr == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe { libc::close(ring_fd) };
            return Err(err);
        }

        let (cq_ptr, cq_map_len) = if single_mmap {
            (sq_ptr, sq_map_len)
        } else {
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    cq_sz,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED | libc::MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_CQ_RING,
                )
            };
            if p == libc::MAP_FAILED {
                let err = io::Error::last_os_error();
                unsafe {
                    libc::munmap(sq_ptr, sq_map_len);
                    libc::close(ring_fd);
                }
                return Err(err);
            }
            (p, cq_sz)
        };

        let sqes_map_len = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
        let sqes_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                sqes_map_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_POPULATE,
                ring_fd,
                IORING_OFF_SQES,
            )
        };
        if sqes_ptr == libc::MAP_FAILED {
            let err = io::Error::last_os_error();
            unsafe {
                libc::munmap(sq_ptr, sq_map_len);
                if !single_mmap {
                    libc::munmap(cq_ptr, cq_map_len);
                }
                libc::close(ring_fd);
            }
            return Err(err);
        }

        let sq_mask = unsafe { *(sq_ptr.add(params.sq_off.ring_mask as usize) as *const u32) };
        let cq_mask =
            unsafe { *(cq_ptr.cast::<u8>().add(params.cq_off.ring_mask as usize) as *const u32) };

        Ok(Self {
            ring_fd,
            sq_ptr: sq_ptr.cast::<u8>(),
            sq_map_len,
            cq_ptr: cq_ptr.cast::<u8>(),
            cq_map_len,
            single_mmap,
            sqes_ptr: sqes_ptr.cast::<IoUringSqe>(),
            sqes_map_len,
            sq_entries: params.sq_entries,
            sq_head_off: params.sq_off.head as usize,
            sq_tail_off: params.sq_off.tail as usize,
            sq_mask,
            sq_array_off: params.sq_off.array as usize,
            cq_head_off: params.cq_off.head as usize,
            cq_tail_off: params.cq_off.tail as usize,
            cq_mask,
            cqes_off: params.cq_off.cqes as usize,
        })
    }

    pub fn ring_entries(&self) -> u32 {
        self.sq_entries
    }

    fn read_chunked_batch(
        &mut self,
        fd: RawFd,
        reqs: &mut [ReadReq<'_>],
        offsets_done: &mut [usize],
    ) -> io::Result<usize> {
        let mut total_bytes = 0usize;
        let max_inflight = self.sq_entries as usize;
        let mut pending: Vec<usize> = (0..reqs.len())
            .filter(|&i| offsets_done[i] < reqs[i].dst.len())
            .collect();

        while !pending.is_empty() {
            let mut next_pending = Vec::new();
            for chunk in pending.chunks(max_inflight) {
                let sq_head = unsafe { &*(self.sq_ptr.add(self.sq_head_off) as *const AtomicU32) };
                let sq_tail = unsafe { &*(self.sq_ptr.add(self.sq_tail_off) as *const AtomicU32) };
                let mut tail = sq_tail.load(Ordering::Relaxed);
                let head = sq_head.load(Ordering::Acquire);
                let avail = self.sq_entries - tail.wrapping_sub(head);
                let to_submit = chunk.len().min(avail as usize);

                for &idx in &chunk[..to_submit] {
                    let slot = (tail & self.sq_mask) as usize;
                    let done = offsets_done[idx];
                    let rem = reqs[idx].dst.len() - done;
                    let sqe = IoUringSqe {
                        opcode: IORING_OP_READ,
                        fd,
                        off: reqs[idx].offset + done as u64,
                        addr: unsafe { reqs[idx].dst.as_mut_ptr().add(done) } as u64,
                        len: rem.min(u32::MAX as usize) as u32,
                        user_data: idx as u64,
                        ..Default::default()
                    };
                    unsafe {
                        std::ptr::write(self.sqes_ptr.add(slot), sqe);
                        let sq_array = self.sq_ptr.add(self.sq_array_off) as *mut u32;
                        std::ptr::write(sq_array.add(slot), slot as u32);
                    }
                    tail = tail.wrapping_add(1);
                }
                for &rem_idx in &chunk[to_submit..] {
                    next_pending.push(rem_idx);
                }
                sq_tail.store(tail, Ordering::Release);

                let mut remaining_cqe = to_submit;
                while remaining_cqe > 0 {
                    let entered = unsafe {
                        libc::syscall(
                            SYS_IO_URING_ENTER,
                            self.ring_fd,
                            if remaining_cqe == to_submit {
                                to_submit as u32
                            } else {
                                0u32
                            },
                            remaining_cqe.min(1) as u32,
                            IORING_ENTER_GETEVENTS,
                            std::ptr::null::<libc::c_void>(),
                            0usize,
                        )
                    };
                    if entered < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }

                    let cq_head =
                        unsafe { &*(self.cq_ptr.add(self.cq_head_off) as *const AtomicU32) };
                    let cq_tail =
                        unsafe { &*(self.cq_ptr.add(self.cq_tail_off) as *const AtomicU32) };
                    let mut c_head = cq_head.load(Ordering::Relaxed);
                    let c_tail = cq_tail.load(Ordering::Acquire);
                    while c_head != c_tail {
                        let cqe = unsafe {
                            let base = self.cq_ptr.add(self.cqes_off) as *const IoUringCqe;
                            std::ptr::read(base.add((c_head & self.cq_mask) as usize))
                        };
                        c_head = c_head.wrapping_add(1);
                        remaining_cqe = remaining_cqe.saturating_sub(1);
                        let req_idx = cqe.user_data as usize;
                        if cqe.res < 0 {
                            cq_head.store(c_head, Ordering::Release);
                            return Err(io::Error::from_raw_os_error(-cqe.res));
                        }
                        if cqe.res == 0 && offsets_done[req_idx] < reqs[req_idx].dst.len() {
                            cq_head.store(c_head, Ordering::Release);
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "io_uring read hit unexpected EOF",
                            ));
                        }
                        offsets_done[req_idx] += cqe.res as usize;
                        total_bytes += cqe.res as usize;
                        if offsets_done[req_idx] < reqs[req_idx].dst.len() {
                            next_pending.push(req_idx);
                        }
                    }
                    cq_head.store(c_head, Ordering::Release);
                }
            }
            pending = next_pending;
        }
        Ok(total_bytes)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl BatchReader for IoUringReader {
    fn is_io_uring(&self) -> bool {
        true
    }

    fn read_batch(&mut self, fd: RawFd, reqs: &mut [ReadReq<'_>]) -> io::Result<usize> {
        let mut offsets_done = vec![0usize; reqs.len()];
        self.read_chunked_batch(fd, reqs, &mut offsets_done)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
impl Drop for IoUringReader {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.sqes_ptr.cast::<libc::c_void>(), self.sqes_map_len);
            libc::munmap(self.sq_ptr.cast::<libc::c_void>(), self.sq_map_len);
            if !self.single_mmap {
                libc::munmap(self.cq_ptr.cast::<libc::c_void>(), self.cq_map_len);
            }
            libc::close(self.ring_fd);
        }
    }
}

/// Construct the fastest supported [`BatchReader`] (`IoUringReader` on Linux x86_64, else `PreadReader`).
pub fn open_best_reader(entries: u32) -> Box<dyn BatchReader> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        if let Ok(ring) = IoUringReader::try_new(entries) {
            return Box::new(ring);
        }
    }
    let _ = entries;
    Box::new(PreadReader)
}

/// Priority classes for expert streaming (strict ordering `Demand > Prefetch > Background`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum IoPriority {
    Demand = 0,
    Prefetch = 1,
    Background = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

#[derive(Debug, Clone)]
pub struct StreamJob {
    pub key: ExpertKey,
    pub offset: u64,
    pub len: usize,
    pub priority: IoPriority,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct IoByteCounters {
    pub demand_bytes: u64,
    pub prefetch_bytes: u64,
    pub background_bytes: u64,
}

/// Strict priority queue + prefetch-to-demand promoter over any [`BatchReader`].
pub struct PriorityExpertStreamer<R: BatchReader = Box<dyn BatchReader>> {
    reader: R,
    queues: [VecDeque<StreamJob>; 3],
    pub counters: IoByteCounters,
}

impl BatchReader for Box<dyn BatchReader> {
    fn is_io_uring(&self) -> bool {
        (**self).is_io_uring()
    }

    fn read_batch(&mut self, fd: RawFd, reqs: &mut [ReadReq<'_>]) -> io::Result<usize> {
        (**self).read_batch(fd, reqs)
    }
}

impl<R: BatchReader> PriorityExpertStreamer<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            counters: IoByteCounters::default(),
        }
    }

    pub fn is_io_uring(&self) -> bool {
        self.reader.is_io_uring()
    }

    pub fn queued_len(&self) -> usize {
        self.queues.iter().map(VecDeque::len).sum()
    }

    pub fn submit(&mut self, key: ExpertKey, offset: u64, len: usize, priority: IoPriority) {
        self.queues[priority as usize].push_back(StreamJob {
            key,
            offset,
            len,
            priority,
        });
    }

    /// Promote an already-queued `Prefetch` or `Background` request to `Demand`.
    pub fn promote(&mut self, key: ExpertKey) -> bool {
        for q_idx in [
            IoPriority::Prefetch as usize,
            IoPriority::Background as usize,
        ] {
            if let Some(pos) = self.queues[q_idx].iter().position(|j| j.key == key) {
                let mut job = self.queues[q_idx].remove(pos).unwrap();
                job.priority = IoPriority::Demand;
                self.queues[IoPriority::Demand as usize].push_back(job);
                return true;
            }
        }
        false
    }

    /// Drain up to `max_batch` queued jobs in strict `Demand -> Prefetch -> Background` order,
    /// reading into caller-provided `buffers` (one per drained job) and returning the executed jobs.
    pub fn drain_step(
        &mut self,
        fd: RawFd,
        max_batch: usize,
        scratch: &mut Vec<Vec<u8>>,
    ) -> io::Result<Vec<StreamJob>> {
        let mut batch = Vec::with_capacity(max_batch);
        for q in &mut self.queues {
            while batch.len() < max_batch {
                match q.pop_front() {
                    Some(job) => batch.push(job),
                    None => break,
                }
            }
            if batch.len() >= max_batch {
                break;
            }
        }
        if batch.is_empty() {
            return Ok(batch);
        }

        scratch.resize_with(batch.len(), Vec::new);
        for (i, job) in batch.iter().enumerate() {
            scratch[i].resize(job.len, 0);
        }
        let mut reqs: Vec<ReadReq<'_>> = batch
            .iter()
            .zip(scratch.iter_mut())
            .map(|(job, buf)| ReadReq {
                offset: job.offset,
                dst: buf.as_mut_slice(),
            })
            .collect();

        self.reader.read_batch(fd, &mut reqs)?;
        for job in &batch {
            let b = job.len as u64;
            match job.priority {
                IoPriority::Demand => self.counters.demand_bytes += b,
                IoPriority::Prefetch => self.counters.prefetch_bytes += b,
                IoPriority::Background => self.counters.background_bytes += b,
            }
        }
        Ok(batch)
    }
}

#[derive(Debug, Clone)]
struct CacheEntry {
    slot: usize,
    freq: f64,
    last_clock: u64,
    pinned: bool,
}

/// Decayed-frequency tail-scan LRU expert slot cache with soft runner-up heat & slot pinning.
#[derive(Debug)]
pub struct DecayedExpertCache {
    cap_slots: usize,
    slot_bytes: usize,
    half_life: f64,
    tail_scan: usize,
    clock: u64,
    lru_order: VecDeque<ExpertKey>,
    entries: HashMap<ExpertKey, CacheEntry>,
    free_slots: Vec<usize>,
}

impl DecayedExpertCache {
    pub fn new(cap_slots: usize, slot_bytes: usize, half_life: f64, tail_scan: usize) -> Self {
        assert!(cap_slots > 0, "DecayedExpertCache requires cap_slots > 0");
        Self {
            cap_slots,
            slot_bytes,
            half_life: half_life.max(1.0),
            tail_scan: tail_scan.max(1),
            clock: 0,
            lru_order: VecDeque::with_capacity(cap_slots),
            entries: HashMap::with_capacity(cap_slots),
            free_slots: (0..cap_slots).rev().collect(),
        }
    }

    pub fn capacity_bytes(&self) -> usize {
        self.cap_slots * self.slot_bytes
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn advance_clock(&mut self, steps: u64) {
        self.clock = self.clock.saturating_add(steps);
    }

    #[inline]
    fn decayed_freq(&self, entry: &CacheEntry) -> f64 {
        let dt = self.clock.saturating_sub(entry.last_clock) as f64;
        entry.freq * 0.5_f64.powf(dt / self.half_life)
    }

    fn touch_lru(&mut self, key: ExpertKey) {
        if let Some(pos) = self.lru_order.iter().position(|&k| k == key) {
            self.lru_order.remove(pos);
        }
        self.lru_order.push_front(key);
    }

    pub fn contains(&self, key: ExpertKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Record a cache hit with weight `weight` (`1.0` for routed experts, `< 1.0` for soft heat).
    pub fn record_hit(&mut self, key: ExpertKey, weight: f64, move_front: bool) -> Option<usize> {
        let slot = {
            let now = self.clock;
            let hl = self.half_life;
            let entry = self.entries.get_mut(&key)?;
            let dt = now.saturating_sub(entry.last_clock) as f64;
            entry.freq = entry.freq * 0.5_f64.powf(dt / hl) + weight.max(0.0);
            entry.last_clock = now;
            entry.slot
        };
        if move_front {
            self.touch_lru(key);
        }
        Some(slot)
    }

    /// Apply soft runner-up heat (`rho^(rank - topk)`) if the expert is cached without disturbing LRU order.
    pub fn soft_heat(&mut self, key: ExpertKey, weight: f64) {
        let _ = self.record_hit(key, weight, false);
    }

    pub fn pin(&mut self, key: ExpertKey) -> bool {
        if let Some(e) = self.entries.get_mut(&key) {
            e.pinned = true;
            true
        } else {
            false
        }
    }

    pub fn unpin(&mut self, key: ExpertKey) -> bool {
        if let Some(e) = self.entries.get_mut(&key) {
            e.pinned = false;
            true
        } else {
            false
        }
    }

    /// Acquire a slot for `key`, evicting the lowest decayed-frequency unpinned entry among
    /// the `tail_scan` least-recently-used candidates when full.
    pub fn insert_or_evict(
        &mut self,
        key: ExpertKey,
        pinned: bool,
    ) -> Option<(usize, Option<ExpertKey>)> {
        if let Some(slot) = self.record_hit(key, 1.0, true) {
            if pinned {
                self.pin(key);
            }
            return Some((slot, None));
        }

        if let Some(slot) = self.free_slots.pop() {
            self.entries.insert(
                key,
                CacheEntry {
                    slot,
                    freq: 1.0,
                    last_clock: self.clock,
                    pinned,
                },
            );
            self.lru_order.push_front(key);
            return Some((slot, None));
        }

        let mut best_victim: Option<(ExpertKey, f64)> = None;
        let mut scanned = 0usize;
        for &cand in self.lru_order.iter().rev() {
            let Some(entry) = self.entries.get(&cand) else {
                continue;
            };
            if entry.pinned {
                continue;
            }
            let score = self.decayed_freq(entry);
            match best_victim {
                Some((_, best_score)) if score >= best_score => {}
                _ => best_victim = Some((cand, score)),
            }
            scanned += 1;
            if scanned >= self.tail_scan {
                break;
            }
        }

        let (victim_key, _) = best_victim?;
        let victim = self.entries.remove(&victim_key)?;
        if let Some(pos) = self.lru_order.iter().position(|&k| k == victim_key) {
            self.lru_order.remove(pos);
        }
        let slot = victim.slot;
        self.entries.insert(
            key,
            CacheEntry {
                slot,
                freq: 1.0,
                last_clock: self.clock,
                pinned,
            },
        );
        self.lru_order.push_front(key);
        Some((slot, Some(victim_key)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use tempfile::NamedTempFile;

    #[test]
    fn io_uring_or_pread_batch_read_matches_file_bytes() {
        let mut f = NamedTempFile::new().expect("tempfile");
        let total_len = 2 * 1024 * 1024usize;
        let data: Vec<u8> = (0..total_len)
            .map(|i| ((i.wrapping_mul(31) ^ (i >> 9)) & 0xff) as u8)
            .collect();
        f.write_all(&data).expect("write");
        f.flush().expect("flush");
        let fd = f.as_file().as_raw_fd();

        let offsets_and_lens = [
            (0u64, 4096usize),
            (65536, 131072),
            (512_000, 65_536),
            (1_048_576, 524_288),
        ];

        let mut reader = open_best_reader(32);
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert!(
            reader.is_io_uring(),
            "expected live io_uring on Linux x86_64"
        );

        let mut bufs: Vec<Vec<u8>> = offsets_and_lens
            .iter()
            .map(|&(_, len)| vec![0u8; len])
            .collect();
        let mut reqs: Vec<ReadReq<'_>> = offsets_and_lens
            .iter()
            .zip(bufs.iter_mut())
            .map(|(&(off, _), buf)| ReadReq {
                offset: off,
                dst: buf.as_mut_slice(),
            })
            .collect();

        let got_bytes = reader.read_batch(fd, &mut reqs).expect("read_batch");
        assert_eq!(
            got_bytes,
            offsets_and_lens.iter().map(|&(_, l)| l).sum::<usize>()
        );
        for (&(off, len), buf) in offsets_and_lens.iter().zip(bufs.iter()) {
            assert_eq!(buf.as_slice(), &data[off as usize..off as usize + len]);
        }
    }

    #[test]
    fn priority_scheduler_serves_demand_before_prefetch_and_promotes() {
        let mut f = NamedTempFile::new().expect("tempfile");
        let data: Vec<u8> = (0..16384).map(|i| (i & 0xff) as u8).collect();
        f.write_all(&data).expect("write");
        f.flush().expect("flush");
        let fd = f.as_file().as_raw_fd();

        let mut streamer = PriorityExpertStreamer::new(PreadReader);
        let k_bg = ExpertKey {
            layer: 0,
            expert: 1,
        };
        let k_pf = ExpertKey {
            layer: 0,
            expert: 2,
        };
        let k_pf_prom = ExpertKey {
            layer: 1,
            expert: 3,
        };
        let k_dem = ExpertKey {
            layer: 2,
            expert: 4,
        };

        streamer.submit(k_bg, 0, 1024, IoPriority::Background);
        streamer.submit(k_pf, 1024, 2048, IoPriority::Prefetch);
        streamer.submit(k_pf_prom, 3072, 512, IoPriority::Prefetch);
        streamer.submit(k_dem, 4096, 4096, IoPriority::Demand);

        assert!(streamer.promote(k_pf_prom));
        assert!(!streamer.promote(k_dem));

        let mut scratch = Vec::new();
        let batch1 = streamer.drain_step(fd, 2, &mut scratch).expect("drain 1");
        assert_eq!(batch1.len(), 2);
        assert_eq!(batch1[0].key, k_dem);
        assert_eq!(batch1[1].key, k_pf_prom);
        assert_eq!(scratch[0], &data[4096..8192]);
        assert_eq!(scratch[1], &data[3072..3584]);

        let batch2 = streamer.drain_step(fd, 4, &mut scratch).expect("drain 2");
        assert_eq!(batch2.len(), 2);
        assert_eq!(batch2[0].key, k_pf);
        assert_eq!(batch2[1].key, k_bg);
        assert_eq!(streamer.counters.demand_bytes, 4608);
        assert_eq!(streamer.counters.prefetch_bytes, 2048);
        assert_eq!(streamer.counters.background_bytes, 1024);
    }

    #[test]
    fn decayed_cache_protects_hot_and_pinned_experts() {
        let mut cache = DecayedExpertCache::new(4, 1024, 8.0, 4);
        let k_cold = ExpertKey {
            layer: 0,
            expert: 0,
        };
        let k_hot = ExpertKey {
            layer: 0,
            expert: 1,
        };
        let k_pin = ExpertKey {
            layer: 0,
            expert: 2,
        };
        let k_soft = ExpertKey {
            layer: 0,
            expert: 3,
        };
        let k_new = ExpertKey {
            layer: 0,
            expert: 4,
        };

        cache.insert_or_evict(k_cold, false).unwrap();
        cache.insert_or_evict(k_hot, false).unwrap();
        for _ in 0..8 {
            cache.record_hit(k_hot, 1.0, false);
        }
        cache.insert_or_evict(k_pin, true).unwrap();
        cache.insert_or_evict(k_soft, false).unwrap();
        cache.soft_heat(k_soft, 2.0);
        cache.advance_clock(4);

        let (_slot, evicted) = cache.insert_or_evict(k_new, false).unwrap();
        assert_eq!(evicted, Some(k_cold));
        assert!(cache.contains(k_hot));
        assert!(cache.contains(k_pin));
        assert!(cache.contains(k_soft));
        assert!(cache.contains(k_new));

        // Pin everything and confirm insert refuses safely rather than evicting a pinned slot.
        cache.pin(k_hot);
        cache.pin(k_soft);
        cache.pin(k_new);
        assert!(
            cache
                .insert_or_evict(
                    ExpertKey {
                        layer: 1,
                        expert: 9
                    },
                    false
                )
                .is_none()
        );
    }
}
