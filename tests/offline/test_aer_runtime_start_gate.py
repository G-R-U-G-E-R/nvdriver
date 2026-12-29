#!/usr/bin/env python3
"""Offline C-compile unit test for the AER recovery gate in nv_rs_gpu_owner_runtime_start()."""

from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


def extract_function(rel_path: str, ret_type: str, name: str) -> str:
    source = (ROOT / rel_path).read_text()
    pattern = rf"(?m)^{re.escape(ret_type)} {re.escape(name)}\([^;\n]*\)\n\{{[\s\S]*?\n\}}"
    match = re.search(pattern, source)
    if not match:
        raise AssertionError(f"could not find `{ret_type} {name}` in {rel_path}")
    return match.group()


FIXTURE = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef uint32_t u32;
typedef uint64_t u64;
typedef int atomic_t;

struct nv_rs_pci {
    int dummy;
};

struct task_struct {
    int refs;
};

struct completion {
    bool done;
};

struct wait_queue_head {
    int dummy;
};

typedef struct wait_queue_head wait_queue_head_t;

struct mutex {
    bool locked;
};

struct nv_rs_gpu_owner {
    struct nv_rs_pci *pci;
    void *gpu;
    struct mutex runtime_lock;
    struct completion runtime_ready;
    struct completion runtime_stop;
    struct completion runtime_stopped;
    struct completion runtime_gr_reset_done;
    struct completion runtime_hshub_done;
    wait_queue_head_t runtime_wq;
    wait_queue_head_t runtime_bar1_restore_wq;
    atomic_t runtime_bar1_restoring;
    atomic_t runtime_starting;
    struct task_struct *runtime_task;
    bool runtime_started;
    bool runtime_parked;
    bool runtime_short_wait;
    bool runtime_stop_req;
    bool runtime_stopping;
    bool aer_recovering;
    atomic_t runtime_gr_reset_state;
    int runtime_gr_reset_rc;
    int runtime_error;
};

#define NV_RS_MAX_RUNTIME_OWNERS 8
#define READ_ONCE(x) (x)
#define WRITE_ONCE(x, v) ((x) = (v))
#define smp_load_acquire(p) (*(p))
#define smp_store_release(p, v) (*(p) = (v))
#define smp_mb__after_atomic() do {} while (0)
#define atomic_inc(p) (++(*(p)))
#define atomic_dec(p) (--(*(p)))
#define atomic_dec_and_test(p) (--(*(p)) == 0)
#define atomic_read(p) (*(p))
#define atomic_set(p, v) (*(p) = (v))
#define wait_event(wq, cond) do { \
    (void)(wq); \
    wait_restore_calls++; \
    if (clear_restoring_on_wait && aer_hook_owner) \
        aer_hook_owner->runtime_bar1_restoring = 0; \
    assert(cond); \
} while (0)
#define wake_up_all(wq) do { (void)(wq); wake_restore_calls++; } while (0)
#define IS_ERR(p) ((p) == NULL)
#define PTR_ERR(p) (-ENOMEM)

static bool runtime_engines = true;
static struct mutex runtime_owner_lock;
static struct nv_rs_gpu_owner *nv_rs_runtime_owners[NV_RS_MAX_RUNTIME_OWNERS];
static struct task_struct *nv_rs_runtime_tasks[NV_RS_MAX_RUNTIME_OWNERS];
static struct task_struct fake_task;

static int pci_get_calls;
static int pci_put_calls;
static int power_get_calls;
static int power_put_calls;
static int kthread_create_calls;
static int restore_calls;
static int wait_restore_calls;
static int wake_restore_calls;
static bool clear_restoring_on_wait;
static int userd_ready_pm_gen_calls;
static u64 test_pm_bar1_gen;
static bool bump_pm_gen_on_verify;
static u32 test_gpu_id;
static u64 test_runtime_bar1_seq;
static u32 restore_last_gpu_id;
static u64 restore_last_seq;
static bool restore_saw_lock_held;
static bool restore_saw_started;
static bool set_aer_on_power_get;
static bool set_aer_on_runtime_lock;
static bool set_aer_on_runtime_ready;
static bool pm_lost_latched;
static bool set_aer_on_pm_lost_verify;
static struct nv_rs_gpu_owner *aer_hook_owner;

static void nv_rs_gpu_owner_set_aer_recovering(struct nv_rs_gpu_owner *owner, bool recovering);

static void mutex_lock(struct mutex *m)
{
    assert(!m->locked);
    if (set_aer_on_runtime_lock && aer_hook_owner && m == &aer_hook_owner->runtime_lock) {
        set_aer_on_runtime_lock = false;
        nv_rs_gpu_owner_set_aer_recovering(aer_hook_owner, true);
    }
    m->locked = true;
}

static void mutex_unlock(struct mutex *m)
{
    assert(m->locked);
    m->locked = false;
}

static void init_completion(struct completion *c) { c->done = false; }
static void reinit_completion(struct completion *c) { c->done = false; }
static void init_waitqueue_head(wait_queue_head_t *q) { q->dummy = 0; }

static struct nv_rs_pci *nv_rs_gpu_owner_pci_get(struct nv_rs_gpu_owner *owner)
{
    pci_get_calls++;
    return owner->pci;
}

static void nv_rs_pci_put(struct nv_rs_pci *pci)
{
    assert(pci != NULL);
    pci_put_calls++;
}

static u32 nv_rs_pci_gpu_id(struct nv_rs_pci *pci) { (void)pci; return test_gpu_id; }
static bool nv_rs_rmapi_pm_lost_latched(u32 gpu_id)
{
    (void)gpu_id;
    return pm_lost_latched;
}
static bool nv_rs_gpu_owner_pm_lost_verified(struct nv_rs_gpu_owner *owner, u32 gpu_id)
{
    (void)gpu_id;
    if (set_aer_on_pm_lost_verify) {
        set_aer_on_pm_lost_verify = false;
        nv_rs_gpu_owner_set_aer_recovering(owner, true);
        return true;
    }
    if (bump_pm_gen_on_verify) {
        bump_pm_gen_on_verify = false;
        test_pm_bar1_gen++;
        return true;
    }
    return false;
}
static int nv_rs_gpu_owner_runtime_stop_locked(struct nv_rs_gpu_owner *owner,
                                               unsigned int timeout_ms, bool wait_forever,
                                               unsigned long deadline, bool *out_retired)
{
    (void)owner;
    (void)timeout_ms;
    (void)wait_forever;
    (void)deadline;
    if (out_retired)
        *out_retired = true;
    return 0;
}
static u64 nv_rs_rmapi_pm_bar1_gen(u32 gpu_id)
{
    (void)gpu_id;
    return test_pm_bar1_gen;
}
static bool nv_rs_rmapi_runtime_userd_ready_pm_gen(u32 gpu_id, u64 expected_pm_gen)
{
    (void)gpu_id;
    userd_ready_pm_gen_calls++;
    return expected_pm_gen == test_pm_bar1_gen;
}
static u64 nv_rs_rmapi_runtime_bar1_seq(u32 gpu_id)
{
    (void)gpu_id;
    return test_runtime_bar1_seq;
}
static void nv_rs_rmapi_restore_runtime_bar1_seq(u32 gpu_id, u64 seq)
{
    restore_calls++;
    restore_last_gpu_id = gpu_id;
    restore_last_seq = seq;
    if (aer_hook_owner) {
        restore_saw_lock_held = aer_hook_owner->runtime_lock.locked;
        restore_saw_started = aer_hook_owner->runtime_started;
    }
}

static int nv_rs_pci_power_get(struct nv_rs_pci *pci)
{
    assert(pci != NULL);
    power_get_calls++;
    if (set_aer_on_power_get) {
        set_aer_on_power_get = false;
        nv_rs_gpu_owner_set_aer_recovering(aer_hook_owner, true);
    }
    return 0;
}

static void nv_rs_pci_power_put(struct nv_rs_pci *pci)
{
    assert(pci != NULL);
    power_put_calls++;
}

static bool nv_rs_pci_is_suspended(struct nv_rs_pci *pci) { (void)pci; return false; }
static bool nv_rs_pci_is_pm_resume_caller(struct nv_rs_pci *pci) { (void)pci; return false; }
static bool nv_rs_pci_is_pm_resuming_current(struct nv_rs_pci *pci) { (void)pci; return false; }
static void nv_rs_pci_pm_resume_set_rt_task(struct nv_rs_pci *pci, struct task_struct *t)
{
    (void)pci;
    (void)t;
}
static bool nv_rs_gpu_pm_is_suspended(void *gpu) { (void)gpu; return false; }
static bool nv_rs_gpu_pm_is_runtime_suspended(void *gpu) { (void)gpu; return false; }
static bool nv_rs_gpu_owner_runtime_reclaim_locked(struct nv_rs_gpu_owner *owner)
{
    assert(owner->runtime_lock.locked);
    return true;
}

static int runtime_kthread_fn(void *data) { (void)data; return 0; }

static struct task_struct *kthread_create(int (*fn)(void *), void *data, const char *fmt, int slot)
{
    (void)fn;
    (void)data;
    (void)fmt;
    (void)slot;
    kthread_create_calls++;
    fake_task.refs = 1;
    return &fake_task;
}

static void get_task_struct(struct task_struct *t) { t->refs++; }
static void put_task_struct(struct task_struct *t) { assert(t->refs > 0); t->refs--; }
static void wake_up_process(struct task_struct *t) { (void)t; }
static void wait_for_completion(struct completion *c)
{
    if (set_aer_on_runtime_ready && aer_hook_owner && c == &aer_hook_owner->runtime_ready) {
        set_aer_on_runtime_ready = false;
        nv_rs_gpu_owner_set_aer_recovering(aer_hook_owner, true);
    }
    c->done = true;
}
static int kthread_stop(struct task_struct *t) { (void)t; return 0; }
"""

CHECKS = r"""
static void reset_counters(void)
{
    pci_get_calls = 0;
    pci_put_calls = 0;
    power_get_calls = 0;
    power_put_calls = 0;
    kthread_create_calls = 0;
    restore_calls = 0;
    userd_ready_pm_gen_calls = 0;
    test_pm_bar1_gen = 5u;
    bump_pm_gen_on_verify = false;
    test_gpu_id = 0;
    test_runtime_bar1_seq = 0;
    restore_last_gpu_id = 0;
    restore_last_seq = 0;
    restore_saw_lock_held = true;
    restore_saw_started = false;
    set_aer_on_power_get = false;
    set_aer_on_runtime_lock = false;
    set_aer_on_runtime_ready = false;
    aer_hook_owner = NULL;
    for (int i = 0; i < NV_RS_MAX_RUNTIME_OWNERS; i++) {
        nv_rs_runtime_owners[i] = NULL;
        nv_rs_runtime_tasks[i] = NULL;
    }
}

int main(void)
{
    struct nv_rs_pci pci = { 0 };
    struct nv_rs_gpu_owner owner;

    /* 1. Fast path: aer_recovering already set refuses start with -EAGAIN
     *    before acquiring PCI lease or runtime-PM power reference. */
    reset_counters();
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci };
    nv_rs_gpu_owner_set_aer_recovering(&owner, true);
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(pci_get_calls == 0 && pci_put_calls == 0);
    assert(power_get_calls == 0 && power_put_calls == 0);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);

    /* 2. Race window: aer_recovering becomes true after fast-path check and
     *    before runtime_lock is acquired. The locked check must return -EAGAIN,
     *    release runtime_lock, power ref, and PCI lease, and never spawn a worker. */
    reset_counters();
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci };
    set_aer_on_power_get = true;
    aer_hook_owner = &owner;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);

    /* 3. Lock-boundary race: aer_recovering becomes true right as runtime_lock
     *    is acquired (after any unlocked check before mutex_lock). Moving the
     *    check outside runtime_lock fails this case. */
    reset_counters();
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci };
    set_aer_on_runtime_lock = true;
    aer_hook_owner = &owner;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);

    /* 4. Same lock-boundary race even when runtime_started is still true:
     *    aer_recovering takes precedence under runtime_lock and returns -EAGAIN
     *    instead of 0. */
    reset_counters();
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci, .runtime_started = true };
    set_aer_on_runtime_lock = true;
    aer_hook_owner = &owner;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);

    /* 5. Once AER recovery completes (aer_recovering cleared), start proceeds.
     *    Synchronous BAR1 restore runs only after runtime_started is published
     *    and runtime_lock is released so AER's bounded stop never waits on NVKMS. */
    reset_counters();
    test_gpu_id = 0x42u;
    test_runtime_bar1_seq = 7u;
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci };
    aer_hook_owner = &owner;
    nv_rs_gpu_owner_set_aer_recovering(&owner, true);
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(restore_calls == 0);
    nv_rs_gpu_owner_set_aer_recovering(&owner, false);
    owner.runtime_short_wait = true;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == 0);
    /* The new worker tells only changes of the pace, and begins with the normal one. */
    assert(!owner.runtime_short_wait);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 1);
    assert(owner.runtime_started);
    assert(!owner.runtime_lock.locked);
    assert(restore_calls == 1);
    assert(restore_last_gpu_id == 0x42u);
    assert(restore_last_seq == 7u);
    assert(!restore_saw_lock_held);
    assert(restore_saw_started);
    assert(owner.runtime_bar1_restoring == 0);
    assert(wake_restore_calls == 1);

    /* 5b. Concurrent starter seeing runtime_bar1_restoring > 0 waits outside
     *     runtime_lock until restoration completes before returning success. */
    wait_restore_calls = 0;
    clear_restoring_on_wait = true;
    owner.runtime_bar1_restoring = 1;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == 0);
    assert(wait_restore_calls == 1);
    assert(owner.runtime_bar1_restoring == 0);
    assert(!owner.runtime_lock.locked);
    clear_restoring_on_wait = false;

    /* 7. If AER begins while startup waits for runtime_ready, startup still
     *    publishes runtime_started and unlocks runtime_lock so AER can retire
     *    the worker, while skipping BAR1 restore. */
    reset_counters();
    test_gpu_id = 0x43u;
    test_runtime_bar1_seq = 9u;
    owner = (struct nv_rs_gpu_owner){ .pci = &pci, .gpu = &pci };
    aer_hook_owner = &owner;
    set_aer_on_runtime_ready = true;
    assert(nv_rs_gpu_owner_runtime_start(&owner) == 0);
    assert(owner.runtime_started);
    assert(!owner.runtime_lock.locked);
    assert(restore_calls == 0);

    /* 6. If AER starts during the unlocked PM-lost verification window, startup
     *    rechecks aer_recovering after reacquiring runtime_lock and returns -EAGAIN. */
    reset_counters();
    pm_lost_latched = true;
    set_aer_on_pm_lost_verify = true;
    owner = (struct nv_rs_gpu_owner){
        .pci = &pci,
        .gpu = &pci,
        .runtime_started = true,
        .runtime_task = &fake_task,
    };
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(userd_ready_pm_gen_calls == 0);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);

    /* 8. If PM BAR1 generation advances during PM-lost verification (even before
     *    aer_recovering is observed), generation-checked ready rejects the stale
     *    update and startup returns -EAGAIN without spawning a worker. */
    reset_counters();
    bump_pm_gen_on_verify = true;
    owner = (struct nv_rs_gpu_owner){
        .pci = &pci,
        .gpu = &pci,
        .runtime_started = false,
    };
    assert(nv_rs_gpu_owner_runtime_start(&owner) == -EAGAIN);
    assert(userd_ready_pm_gen_calls == 1);
    assert(pci_get_calls == 1 && pci_put_calls == 1);
    assert(power_get_calls == 1 && power_put_calls == 1);
    assert(kthread_create_calls == 0);
    assert(!owner.runtime_lock.locked);
    pm_lost_latched = false;
    return 0;
}
"""


class AerRuntimeStartGateTests(unittest.TestCase):
    def test_aer_recovering_blocks_runtime_start_fast_and_locked(self) -> None:
        src_text = "\n".join((
            FIXTURE,
            extract_function("kernel-open/nvidia/gpu_owner.c", "void", "nv_rs_gpu_owner_set_aer_recovering"),
            extract_function("kernel-open/nvidia/gpu_owner.c", "int", "nv_rs_gpu_owner_runtime_start"),
            CHECKS,
        ))
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "aer_runtime_start_gate.c"
            binary = Path(tmp) / "aer_runtime_start_gate"
            src.write_text(src_text)
            subprocess.run(
                [os.environ.get("CC", "cc"), "-std=c11", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(binary)],
                check=True,
            )
            subprocess.run([str(binary)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
