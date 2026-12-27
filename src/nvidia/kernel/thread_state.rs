//! Owned ordinary-thread entries for the recovered 580 map and timeout policy.
//! Dynamic nodes have no fixed thread-capacity limit. The list replaces the
//! intrusive map's storage structure; its unique-PID semantics are preserved.
//! Database publication uses the same OS lock as the map; no OS service executes
//! while it is held. ISR and deferred RM GPU work still need actual providers.
use core::{
    cell::UnsafeCell,
    ffi::c_void,
    marker::PhantomData,
    mem::{align_of, size_of},
    num::NonZeroU32,
    ptr::{self, NonNull},
    sync::atomic::{AtomicU32, AtomicU64, Ordering},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::thread_timeout::{self, Database, Gpu, Lookup, Node, Services};

unsafe extern "C" {
    fn nv_rs_thread_storage_alloc(bytes: usize) -> *mut c_void;
    fn nv_rs_thread_storage_free(allocation: *mut c_void);
    fn nv_rs_thread_lock_create() -> *mut c_void;
    fn nv_rs_thread_lock_destroy(lock: *mut c_void);
    fn nv_rs_thread_lock(lock: *mut c_void) -> usize;
    fn nv_rs_thread_unlock(lock: *mut c_void, flags: usize);
    fn nv_rs_thread_task_get(flags: *mut u32) -> *mut c_void;
    fn nv_rs_thread_task_put(task: *mut c_void);
    fn nv_rs_thread_task_current(task: *mut c_void) -> bool;
    fn nv_rs_thread_process_context() -> bool;
    fn nv_rs_gpu_module_get() -> bool;
    fn nv_rs_gpu_module_put();
    fn nv_rs_is_runtime_kthread() -> bool;
}
const INVALID_STATE: NvStatus = NvStatus(0x40);
const NO_MEMORY: NvStatus = NvStatus(0x51);
const NOT_FOUND: NvStatus = NvStatus(0x57);
const GENERIC: NvStatus = NvStatus(0xffff);
const CALLBACKS_ENABLED: u32 = 0x100;
// These modes require actual diagnostic/assertion services at entry/exit and
// lookup, which this owner does not yet supply. Never discard those effects.
const UNIMPLEMENTED_SETUP: u32 = (1 << 3) | (1 << 5) | (1 << 31);
// Internal callback capabilities must not alias across entries or node-address
// reuse. This is independent of the original wrapping u32 thread sequence.
static NEXT_CALLBACK: AtomicU64 = AtomicU64::new(1);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallbackId(u64);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    pub caller: u64,
    pub flags: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub thread_id: u64,
    pub sequence: u32,
    pub cpu: u32,
    /// Immutable registration-time flags; not a live timeout-state snapshot.
    pub flags: u32,
}
struct StoredNode {
    next: UnsafeCell<Option<NonNull<StoredNode>>>,
    task: NonNull<c_void>,
    snapshot: Snapshot,
    payload: UnsafeCell<Payload>,
}
struct Payload {
    timeout: Node,
    callbacks: Option<NonNull<Callback>>,
    callback_tail: Option<NonNull<Callback>>,
}
#[repr(C)]
struct Callback {
    next: Option<NonNull<Callback>>,
    id: u64,
    run: unsafe fn(NonNull<Callback>, bool),
}
#[repr(C)]
struct CallbackValue<T> {
    header: Callback,
    value: Option<T>,
}
unsafe fn release_callback<T: FnOnce()>(callback: NonNull<Callback>, execute: bool) {
    // SAFETY: `callback` is the `#[repr(C)]` `header` field at offset 0 of a `CallbackValue<T>`
    // allocated via `nv_rs_thread_storage_alloc` in `Entry::on_free`. Callers guarantee exclusive
    // ownership and single release: `cancel_callback` unlinks the node first, while `Entry::drop`
    // holds `&mut Entry` on the owning thread and advances `callbacks` immediately after this call
    // returns so the freed node is never dereferenced again.
    unsafe {
        let value = callback.cast::<CallbackValue<T>>();
        if execute {
            if let Some(function) = (*value.as_ptr()).value.take() {
                function();
            }
        }
        ptr::drop_in_place(value.as_ptr());
        nv_rs_thread_storage_free(value.as_ptr().cast());
    }
}
struct State {
    database: Database,
    head: Option<NonNull<StoredNode>>,
    trace: [Trace; 8],
    trace_index: usize,
}
pub struct Registry {
    lock: NonNull<c_void>,
    state: UnsafeCell<State>,
    sequence: AtomicU32,
    max_cpus: NonZeroU32,
}
// All shared links/trace are protected by the OS lock. Timeout/callback fields
// can only be accessed by the unique !Send Entry on its retained current task.
unsafe impl Sync for Registry {}
unsafe impl Send for Registry {}
struct Locked<'a> {
    registry: &'a Registry,
    flags: usize,
}
impl Drop for Locked<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.registry.lock` is the live OS spinlock acquired in `Registry::lock` with
        // matching saved IRQ `flags`.
        unsafe { nv_rs_thread_unlock(self.registry.lock.as_ptr(), self.flags) }
    }
}
impl Registry {
    /// Values must come from the actual initialized RM configuration; there is
    /// no default timeout database or invented CPU count here.
    pub fn new(database: Database, max_cpus: NonZeroU32) -> Result<Self, NvStatus> {
        if database.setup_flags & UNIMPLEMENTED_SETUP != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        // SAFETY: Allocates a fresh OS lock handle; null is checked immediately via `NonNull::new`.
        let lock = NonNull::new(unsafe { nv_rs_thread_lock_create() }).ok_or(NO_MEMORY)?;
        Ok(Self {
            lock,
            state: UnsafeCell::new(State {
                database,
                head: None,
                trace: [Trace::default(); 8],
                trace_index: 0,
            }),
            sequence: AtomicU32::new(0),
            max_cpus,
        })
    }
    fn lock(&self) -> Locked<'_> {
        Locked {
            registry: self,
            // SAFETY: `self.lock` is the live OS lock owned by `self` until `Registry::drop`.
            flags: unsafe { nv_rs_thread_lock(self.lock.as_ptr()) },
        }
    }
    pub fn timeout_database(&self) -> Database {
        let _lock = self.lock();
        // SAFETY: `_lock` holds the registry spinlock, serializing all reads/writes to `state`.
        unsafe { (*self.state.get()).database }
    }
    /// Publish the actual configuration producer's current database, including
    /// retained partial updates after a failed OS query. This never resets an
    /// existing thread node: the original explicit reset service does that.
    /// The parent RM owner must serialize a read/modify/publish transaction and
    /// its thread operations; this memory lock does not supply GPU-group locks.
    /// Unsupported diagnostics modes leave the existing database unchanged.
    pub fn replace_timeout_database(&self, database: Database) -> Result<(), NvStatus> {
        if database.setup_flags & UNIMPLEMENTED_SETUP != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let _lock = self.lock();
        // SAFETY: `_lock` holds the registry spinlock, giving exclusive access to `state`.
        unsafe { (*self.state.get()).database = database };
        Ok(())
    }
    pub fn trace(&self) -> ([Trace; 8], usize) {
        let _lock = self.lock();
        // SAFETY: `_lock` holds the registry spinlock for the lifetime of this shared borrow.
        let state = unsafe { &*self.state.get() };
        (state.trace, state.trace_index)
    }
    #[cfg(test)]
    pub fn oracle_seed(&self, sequence: u32, trace_index: usize) {
        assert!(trace_index < 8);
        let _lock = self.lock();
        self.sequence.store(sequence, Ordering::Relaxed);
        let state = unsafe { &mut *self.state.get() };
        state.trace = [Trace::default(); 8];
        state.trace_index = trace_index;
    }
    /// # Safety
    /// Caller executes in active module context and must keep the returned
    /// entry on this task in sleepable process context through final Drop.
    /// `caller` is the actual caller's trace address, not a fabricated RM PC.
    pub unsafe fn enter<S: Services>(
        &self,
        flags: u32,
        caller: u64,
        services: &mut S,
    ) -> Result<Option<Entry<'_>>, NvStatus> {
        // SAFETY: Caller upholds `enter`'s `# Safety` contract (active module and sleepable
        // process context on this task through final `Drop`). `StoredNode` is allocated via
        // `nv_rs_thread_storage_alloc` (checked non-null, align <= 8 asserted at bottom),
        // initialized in place via `ptr::write` before any dereference, and published into
        // `state.head` only while holding `self.lock()`.
        unsafe {
            if flags & 15 != 0 {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            let database = self.timeout_database();
            if database.setup_flags & thread_timeout::ENABLED == 0 {
                return Ok(None);
            }
            let pin_module = !nv_rs_is_runtime_kthread();
            if pin_module && !nv_rs_gpu_module_get() {
                return Err(INVALID_STATE);
            }
            let mut process_flags = 0;
            let task = match NonNull::new(nv_rs_thread_task_get(&mut process_flags)) {
                Some(task) => task,
                None => {
                    if pin_module {
                        nv_rs_gpu_module_put();
                    }
                    return Err(INVALID_STATE);
                }
            };
            let pointer = match NonNull::new(nv_rs_thread_storage_alloc(size_of::<StoredNode>())) {
                Some(value) => value.cast::<StoredNode>(),
                None => {
                    nv_rs_thread_task_put(task.as_ptr());
                    if pin_module {
                        nv_rs_gpu_module_put();
                    }
                    return Err(NO_MEMORY);
                }
            };
            let mut entry = Entry {
                registry: self,
                pointer,
                published: false,
                pinned_module: pin_module,
                _task: PhantomData,
            };
            ptr::write(
                pointer.as_ptr(),
                StoredNode {
                    next: UnsafeCell::new(None),
                    task,
                    snapshot: Snapshot {
                        thread_id: 0,
                        sequence: 0,
                        cpu: 0,
                        flags: 0,
                    },
                    payload: UnsafeCell::new(Payload {
                        timeout: Node::default(),
                        callbacks: None,
                        callback_tail: None,
                    }),
                },
            );
            // Original wrapper obtains process flags before common initialization.
            let flags = flags
                | (if process_flags & 1 != 0 { 0x200 } else { 0 })
                | (if process_flags & 2 != 0 { 0x400 } else { 0 });
            let sequence = self
                .sequence
                .fetch_add(1, Ordering::Relaxed)
                .wrapping_add(1);
            let context = super::thread::current().map_err(|_| INVALID_STATE)?;
            // Header is initialized before publication and immutable afterwards.
            (*pointer.as_ptr()).snapshot = Snapshot {
                thread_id: context.thread_id,
                sequence,
                cpu: context.cpu,
                flags,
            };
            let node = entry.payload_mut();
            node.timeout.flags = flags | CALLBACKS_ENABLED;
            // An executed timeout-init failure does not prevent map registration.
            if node.timeout.initialize(services, &database)? == NvStatus::OK {
                node.timeout.flags |= thread_timeout::NODE_TIMEOUT_INITIALIZED;
            }
            (*pointer.as_ptr()).snapshot.flags = node.timeout.flags;
            if context.in_interrupt != 0 || context.cpu >= self.max_cpus.get() {
                return Err(INVALID_STATE);
            }
            {
                let _lock = self.lock();
                let state = &mut *self.state.get();
                let mut cursor = state.head;
                while let Some(existing) = cursor {
                    if existing.as_ref().snapshot.thread_id == context.thread_id {
                        // Original clears the rejected node's thread ID, not the
                        // existing node or map. Sequence/time side effects remain.
                        (*pointer.as_ptr()).snapshot.thread_id = 0;
                        return Err(GENERIC);
                    }
                    cursor = *existing.as_ref().next.get();
                }
                *pointer.as_ref().next.get() = state.head;
                state.head = Some(pointer);
                entry.published = true;
                state.trace[state.trace_index] = Trace {
                    caller,
                    flags: pointer.as_ref().snapshot.flags,
                };
                state.trace_index = (state.trace_index + 1) & 7;
            }
            // Exact selected059466/059467 bodies are ENDBR64;RET; no priority
            // allocation/free service is invented for those empty callbacks.
            Ok(Some(entry))
        }
    }
    pub fn current(&self) -> Result<Snapshot, NvStatus> {
        // SAFETY: Pure execution-context query C helper with no pointer preconditions.
        if !unsafe { nv_rs_thread_process_context() } {
            return Err(INVALID_STATE);
        }
        let context = super::thread::current().map_err(|_| INVALID_STATE)?;
        if self.timeout_database().setup_flags & thread_timeout::ENABLED == 0
            || context.in_interrupt != 0
            || context.cpu >= self.max_cpus.get()
        {
            return Err(INVALID_STATE);
        }
        let _lock = self.lock();
        // SAFETY: `_lock` holds the registry spinlock, protecting `state.head` and list links.
        let mut cursor = unsafe { (*self.state.get()).head };
        while let Some(node) = cursor {
            // SAFETY: Every node reachable from `state.head` stays live until unlinked under
            // `_lock` in `Entry::drop`; `snapshot` and `task` are immutable after publication.
            let node = unsafe { node.as_ref() };
            if node.snapshot.thread_id == context.thread_id {
                // A retained task, rather than numeric PID reuse, owns entry.
                // SAFETY: `node.task` is a retained `task_struct` held until `Entry::drop`.
                if !unsafe { nv_rs_thread_task_current(node.task.as_ptr()) } {
                    return Err(INVALID_STATE);
                }
                return Ok(node.snapshot);
            }
            // SAFETY: `_lock` serializes all mutations to `node.next`.
            cursor = unsafe { *node.next.get() };
        }
        Err(NOT_FOUND)
    }
}
impl Drop for Registry {
    fn drop(&mut self) {
        // Entry's borrow forbids dropping/moving its Registry while live.
        // SAFETY: `self.lock` was created by `nv_rs_thread_lock_create` and no `Entry` borrows it.
        unsafe { nv_rs_thread_lock_destroy(self.lock.as_ptr()) }
    }
}
pub struct Entry<'a> {
    registry: &'a Registry,
    pointer: NonNull<StoredNode>,
    published: bool,
    pinned_module: bool,
    _task: PhantomData<*mut ()>,
}
impl Entry<'_> {
    /// The actual registry which owns this entry. Configuration producers use
    /// this link to publish before resetting the same current thread, rather
    /// than accepting an unrelated registry/entry pair.
    pub fn registry(&self) -> &Registry {
        self.registry
    }
    fn payload_mut(&mut self) -> &mut Payload {
        // SAFETY: `self.pointer` is uniquely owned by this `!Send` `Entry` and only `Entry`
        // accesses `payload`; `&mut self` guarantees exclusive access.
        unsafe { &mut *self.pointer.as_ref().payload.get() }
    }
    fn ensure_current(&self) -> Result<(), NvStatus> {
        // SAFETY: `self.pointer` is live for `&self` and `task` is a retained `task_struct`
        // immutable after `enter`.
        if !unsafe {
            nv_rs_thread_process_context()
                && nv_rs_thread_task_current(self.pointer.as_ref().task.as_ptr())
        } {
            return Err(INVALID_STATE);
        }
        let snapshot = self.registry.current()?;
        // SAFETY: `self.pointer` is live for `&self` and `snapshot` is immutable after `enter`.
        if snapshot.sequence != unsafe { self.pointer.as_ref().snapshot.sequence } {
            return Err(INVALID_STATE);
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Result<Snapshot, NvStatus> {
        self.ensure_current()?;
        // SAFETY: `self.pointer` is live for `&self` and `snapshot` is immutable after `enter`.
        Ok(unsafe { self.pointer.as_ref().snapshot })
    }
    #[cfg(test)]
    pub fn timeout_snapshot(&self) -> Node {
        unsafe { (*self.pointer.as_ref().payload.get()).timeout }
    }
    /// Owned current-thread path for580 `_nv059492rm` / threadStateResetTimeout.
    /// Successful initialization sets NODE_TIMEOUT_INITIALIZED (0x20); this
    /// flag records timeout state, not completion of a framebuffer flush.
    pub fn reset_timeout<S: Services>(&mut self, services: &mut S) -> Result<NvStatus, NvStatus> {
        self.ensure_current()?;
        let db = self.registry.timeout_database();
        // SAFETY: `self.pointer` is exclusively owned by this `Entry` and `&mut self` serializes
        // all access to `payload.timeout`.
        let node = unsafe { &mut (*self.pointer.as_ref().payload.get()).timeout };
        thread_timeout::reset_current(services, &db, || Ok(Lookup::Found(node)))
    }
    pub fn check_timeout<S: Services>(
        &mut self,
        services: &mut S,
        gpu: Option<Gpu>,
        elapsed_us: Option<&mut u64>,
    ) -> Result<NvStatus, NvStatus> {
        self.ensure_current()?;
        let db = self.registry.timeout_database();
        // SAFETY: `self.pointer` is exclusively owned by this `Entry` and `&mut self` serializes
        // all access to `payload.timeout`.
        let node = unsafe { &mut (*self.pointer.as_ref().payload.get()).timeout };
        thread_timeout::check_current(services, &db, gpu, elapsed_us, || Ok(Lookup::Found(node)))
    }
    pub fn yield_cpu<S: Services>(
        &mut self,
        services: &mut S,
        quiet: bool,
    ) -> Result<(), NvStatus> {
        self.ensure_current()?;
        let db = self.registry.timeout_database();
        // SAFETY: `self.pointer` is exclusively owned by this `Entry` and `&mut self` serializes
        // all access to `payload.timeout`.
        let node = unsafe { &mut (*self.pointer.as_ref().payload.get()).timeout };
        thread_timeout::yield_current(services, &db, quiet, || Ok(Lookup::Found(node)))
    }
    /// Rust-owned callback payload; failed registration returns it to caller.
    /// The callback executes once in FIFO order before map removal.
    pub fn on_free<T: FnOnce() + 'static>(
        &mut self,
        callback: T,
    ) -> Result<CallbackId, (NvStatus, T)> {
        if let Err(status) = self.ensure_current() {
            return Err((status, callback));
        }
        if align_of::<CallbackValue<T>>() > 8 {
            return Err((NvStatus::NOT_SUPPORTED, callback));
        }
        let node = self.payload_mut();
        let Ok(id) =
            NEXT_CALLBACK.try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        else {
            return Err((NvStatus::NOT_SUPPORTED, callback));
        };
        let Some(pointer) =
            // SAFETY: Process context was verified by `ensure_current()` and alignment <= 8 above;
            // null is checked immediately by `NonNull::new`.
            NonNull::new(unsafe { nv_rs_thread_storage_alloc(size_of::<CallbackValue<T>>()) })
        else {
            return Err((NO_MEMORY, callback));
        };
        let record = pointer.cast::<CallbackValue<T>>();
        // SAFETY: `record` points to a fresh, properly aligned `CallbackValue<T>` allocation
        // owned exclusively by `node`; `ptr::write` initializes it before linking its `#[repr(C)]`
        // `Callback` header onto the entry's FIFO list.
        unsafe {
            ptr::write(
                record.as_ptr(),
                CallbackValue {
                    header: Callback {
                        next: None,
                        id,
                        run: release_callback::<T>,
                    },
                    value: Some(callback),
                },
            );
            let header = record.cast::<Callback>();
            if let Some(mut tail) = node.callback_tail {
                tail.as_mut().next = Some(header);
            } else {
                node.callbacks = Some(header);
            }
            node.callback_tail = Some(header);
        }
        Ok(CallbackId(id))
    }
    /// Explicitly cancel one queued callback, dropping its owned payload.
    pub fn cancel_callback(&mut self, id: CallbackId) -> Result<bool, NvStatus> {
        self.ensure_current()?;
        let node = self.payload_mut();
        let mut previous: Option<NonNull<Callback>> = None;
        let mut cursor = node.callbacks;
        while let Some(record) = cursor {
            // SAFETY: Every `Callback` in `node.callbacks` is exclusively owned by `self` and was
            // allocated as a `CallbackValue<T>` in `on_free`; on match we unlink `record` before
            // invoking its matching `release_callback::<T>(record, false)` once.
            unsafe {
                let next = record.as_ref().next;
                if record.as_ref().id == id.0 {
                    if let Some(mut prev) = previous {
                        prev.as_mut().next = next;
                    } else {
                        node.callbacks = next;
                    }
                    if node.callback_tail == Some(record) {
                        node.callback_tail = previous;
                    }
                    (record.as_ref().run)(record, false);
                    return Ok(true);
                }
                previous = cursor;
                cursor = next;
            }
        }
        Ok(false)
    }
}
impl Drop for Entry<'_> {
    fn drop(&mut self) {
        // SAFETY: `Entry` is `!Send` and `Registry::enter`'s `# Safety` contract guarantees active
        // module and sleepable process context on the entering task through `Drop`. Because `&mut self`
        // gives exclusive ownership of the entry's callback list on this thread (no other handle can
        // traverse `callbacks` during `Drop`), reading `next` before invoking `run` and advancing
        // `callbacks` to `next` immediately afterward releases each callback at most once with no
        // lock held; `self.pointer` is then unlinked from `registry` under `self.registry.lock()`
        // before being dropped and freed once, and `task` plus any module pin are released.
        unsafe {
            // enter's process/task-context contract covers this Drop and all
            // callbacks. No lock is held while executing arbitrary callbacks.
            while let Some(record) = (*self.pointer.as_ref().payload.get()).callbacks {
                let next = record.as_ref().next;
                (record.as_ref().run)(record, true);
                (*self.pointer.as_ref().payload.get()).callbacks = next;
            }
            if self.published {
                let _lock = self.registry.lock();
                let state = &mut *self.registry.state.get();
                let mut previous: Option<NonNull<StoredNode>> = None;
                let mut cursor = state.head;
                while let Some(record) = cursor {
                    let next = *record.as_ref().next.get();
                    if record == self.pointer {
                        if let Some(prev) = previous {
                            *prev.as_ref().next.get() = next;
                        } else {
                            state.head = next;
                        }
                        break;
                    }
                    previous = cursor;
                    cursor = next;
                }
            }
            let task = self.pointer.as_ref().task;
            ptr::drop_in_place(self.pointer.as_ptr());
            nv_rs_thread_storage_free(self.pointer.as_ptr().cast());
            nv_rs_thread_task_put(task.as_ptr());
            if self.pinned_module {
                nv_rs_gpu_module_put();
            }
        }
    }
}
const _: () = assert!(align_of::<StoredNode>() <= 8);
