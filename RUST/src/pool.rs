// Threads for single-token generation. Generating one token runs about a hundred small parallel
// loops (one per weight matrix) with a little single-threaded work between them. Rayon puts its
// threads to sleep almost at once when they run out of work, so every loop starts by waking them
// up again, which costs tens of microseconds — a large part of a token for small models.
// These threads instead wait for the next loop for a few milliseconds without sleeping, so it
// starts at once; then they sleep. While they wait they give their CPU to any other thread that
// wants it (`yield_now`), so a background program does not have to push out a thread that is in
// the middle of a loop. Before rayon work (prompt batches) `nap` sends them to sleep at once.
//
// Work is handed out one unit at a time from a shared counter, so a slow or interrupted thread
// never holds up the others: whoever is free takes the next unit, and the caller waits only for
// the units, not for every thread to check in.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// how long an idle thread spins before it goes to sleep
const SPIN: Duration = Duration::from_millis(3);
/// units per job: the low bits of the control word
const IDX_BITS: u32 = 24;
const IDX_MASK: u64 = (1 << IDX_BITS) - 1;

#[repr(align(128))]
struct Pad<T>(T);

/// the job of one generation: n units, and a pointer to the caller's `&dyn Fn(usize)`
struct Slot {
    n: AtomicUsize,
    f: AtomicPtr<()>,
}

struct Pool {
    nt: usize,                      // threads, the caller included
    ctl: Pad<AtomicU64>,            // generation << IDX_BITS | next unit to hand out
    slot: [Pad<Slot>; 2],           // the job of generation g is in slot[g & 1]
    done: Pad<AtomicUsize>,         // units finished in the current generation
    sleepers: Pad<AtomicUsize>,     // threads waiting on cv
    nap: AtomicBool,                // idle threads should sleep now instead of spinning
    caller: Mutex<()>,              // one caller at a time; others use rayon
    lock: Mutex<()>,
    cv: Condvar,
}

type JobRef<'a> = &'a (dyn Fn(usize) + Sync);

static POOL: OnceLock<Option<&'static Pool>> = OnceLock::new();

/// threads to use: FASTGGUF_THREADS, else as many as rayon (RAYON_NUM_THREADS or all CPUs)
fn n_threads() -> usize {
    let n = std::env::var("FASTGGUF_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok());
    n.unwrap_or_else(rayon::current_num_threads).max(1)
}

fn pool() -> Option<&'static Pool> {
    *POOL.get_or_init(|| {
        let nt = n_threads();
        if nt < 2 {
            return None;
        }
        let p: &'static Pool = Box::leak(Box::new(Pool {
            nt,
            ctl: Pad(AtomicU64::new(0)),
            slot: [
                Pad(Slot { n: AtomicUsize::new(0), f: AtomicPtr::new(std::ptr::null_mut()) }),
                Pad(Slot { n: AtomicUsize::new(0), f: AtomicPtr::new(std::ptr::null_mut()) }),
            ],
            done: Pad(AtomicUsize::new(0)),
            sleepers: Pad(AtomicUsize::new(0)),
            nap: AtomicBool::new(false),
            caller: Mutex::new(()),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }));
        for i in 1..nt {
            let ok = std::thread::Builder::new().name(format!("gen-{i}")).spawn(move || worker(p)).is_ok();
            if !ok {
                return None;
            }
        }
        Some(p)
    })
}

/// threads `run` spreads work over (1 = no pool: callers use rayon)
pub fn threads() -> usize {
    pool().map(|p| p.nt).unwrap_or(1)
}

impl Pool {
    /// take the next unit of the current job and run it; false when there is none left
    #[inline]
    fn take_one(&self) -> bool {
        loop {
            let v = self.ctl.0.load(Acquire);
            let (g, i) = (v >> IDX_BITS, (v & IDX_MASK) as usize);
            let s = &self.slot[(g & 1) as usize].0;
            let (n, f) = (s.n.load(Acquire), s.f.load(Acquire));
            if i >= n || f.is_null() {
                return false;
            }
            // the slot may already hold a later job; then ctl has changed and this fails. When it
            // succeeds, generation g is still running, so the slot is g's and its caller still waits
            if self.ctl.0.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_ok() {
                // SAFETY: f points to the caller's JobRef, alive until all n units are done
                let job: JobRef = unsafe { *(f as *const JobRef) };
                job(i);
                self.done.0.fetch_add(1, Release);
                return true;
            }
        }
    }

    fn has_work(&self) -> bool {
        let v = self.ctl.0.load(SeqCst);
        let s = &self.slot[((v >> IDX_BITS) & 1) as usize].0;
        ((v & IDX_MASK) as usize) < s.n.load(SeqCst)
    }
}

fn worker(p: &'static Pool) {
    let mut idle_since = Instant::now();
    let mut spins = 0u32;
    loop {
        if p.take_one() {
            spins = 0;
            continue;
        }
        spins = spins.wrapping_add(1);
        std::hint::spin_loop();
        if spins % 256 != 0 {
            continue;
        }
        if spins == 256 {
            idle_since = Instant::now();
        }
        std::thread::yield_now();
        if !p.nap.load(Relaxed) && idle_since.elapsed() < SPIN {
            continue;
        }
        // sleep until a job comes; the re-check under the lock pairs with `run`, which publishes
        // the job before it looks at `sleepers`
        let mut g = p.lock.lock().unwrap();
        p.sleepers.0.fetch_add(1, SeqCst);
        while !p.has_work() {
            g = p.cv.wait(g).unwrap();
        }
        p.sleepers.0.fetch_sub(1, SeqCst);
        drop(g);
        spins = 0;
    }
}

/// run f(0), f(1), … f(n-1) on the pool, the calling thread included; returns false (and runs
/// nothing) when there is no pool or another thread is using it — the caller then uses rayon
pub fn run(n: usize, f: &(dyn Fn(usize) + Sync)) -> bool {
    let Some(p) = pool() else { return false };
    if n as u64 > IDX_MASK {
        return false;
    }
    let Ok(_busy) = p.caller.try_lock() else { return false };
    if n == 0 {
        return true;
    }
    let jr: JobRef = f;
    let g = (p.ctl.0.load(Relaxed) >> IDX_BITS) + 1;
    let s = &p.slot[(g & 1) as usize].0;
    p.done.0.store(0, Relaxed);
    s.f.store(&jr as *const JobRef as *mut (), Release);
    s.n.store(n, Release);
    p.nap.store(false, Relaxed);
    p.ctl.0.store(g << IDX_BITS, SeqCst);
    if p.sleepers.0.load(SeqCst) > 0 {
        let _g = p.lock.lock().unwrap();
        p.cv.notify_all();
    }
    while p.take_one() {}
    while p.done.0.load(Acquire) < n {
        std::hint::spin_loop();
    }
    true
}

/// f(i) for i in 0..n on the pool, or with rayon when there is no pool or another thread has it
pub fn for_each(n: usize, f: impl Fn(usize) + Sync) {
    if !run(n, &f) {
        use rayon::prelude::*;
        (0..n).into_par_iter().for_each(|i| f(i));
    }
}

/// rayon work is about to start: idle pool threads go to sleep now instead of spinning
pub fn nap() {
    if let Some(Some(p)) = POOL.get() {
        p.nap.store(true, Relaxed);
    }
}

/// a buffer the units of one job write to, each unit to its own part
#[derive(Clone, Copy)]
pub struct SyncPtr<T>(*mut T);
// SAFETY: only used for buffers whose parts are written by one unit each (see `part`)
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    pub fn new(s: &mut [T]) -> Self {
        SyncPtr(s.as_mut_ptr())
    }
    /// elements off..off+len of the buffer
    /// SAFETY: in bounds of the buffer `new` got, which outlives the use, and no other unit
    /// touches these elements while the returned slice is alive
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, off: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
    /// element i of the buffer = v
    /// SAFETY: as for `part`, for the one element
    pub unsafe fn set(&self, i: usize, v: T) {
        self.0.add(i).write(v)
    }
}
