"""Exercise the standalone FlipLock ioctl, its Rust registry and DRM commit path together."""

import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

if __package__:
    from .cc_helper import cc_cmd, run_probe
    from .test_drm_wayland_syncobj import extract_function
else:
    from cc_helper import cc_cmd, run_probe
    from test_drm_wayland_syncobj import extract_function

ROOT = Path(__file__).resolve().parents[2]
KMS = ROOT / "kernel-open/nvidia-modeset"

MOCK = r"""
#include <assert.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
typedef uint32_t u32;
typedef uint64_t u64;
typedef uint8_t u8;
#define __user
#define __iomem
#define U64_MAX UINT64_MAX
#define READ_ONCE(v) (v)
#define NV_RS_KMS_MAX_HEADS 4
#define NV_RS_KMS_MAX_GPUS 32
#define NV_RS_KMS_MAX_DEVICES_PER_FILE 3
#define NVDISP_SOR_NONE (~0U)
#define NV_KMS_H_NVDISPLAY 0x80004U
#define NV_RS_KMS_IOCTL_IOWR 0xc0106d00U
#define pr_debug(...) ((void)0)
#define pr_warn(...) ((void)0)
#define DECLARE_BITMAP(name, bits) unsigned long name[(bits) / 32U]
#define test_and_set_bit(nr, map) ((map)[(nr) / 32U] & (1UL << ((nr) % 32U)))
#define ATOMIC_INIT(v) (v)
typedef int atomic_t;
static int atomic_cmpxchg(atomic_t *v, int from, int to) {
    int old = *v;
    if (old == from) *v = to;
    return old;
}
extern u32 nv_rs_nvkms_param_size(u32 cmd, u32 abi);
extern int nv_rs_nvkms_cmd_from_615(u32 cmd);
extern bool nv_rs_nvkms_cmd_size_since_615(u32 cmd, u32 size);
extern int nv_rs_nvkms_perm_grant(u64, u32, u32, u64, u32, const u8 *, u8);
extern int nv_rs_nvkms_perm_acquire(u64, u32, u32, u64, u32 *, u8 *, u64 *);
extern int nv_rs_nvkms_perm_commit(u64, u64);
struct nv_rs_kms_ioctl_params { u32 cmd, size; u64 address; };
struct nv_rs_kms_head_state {
    bool active, hw_active, hw_detach_pending, hw_win_off, hw_win_off_unconfirmed;
    u32 hw_dpy_id, dpy_id, mode, hw_mode, hw_sor, hw_fb_format, flip_seq;
};
struct nv_rs_kms_head_commit { u32 head, dpy_id, mode; bool enable, modeset; };
struct nv_rs_kms_device {
    struct nv_rs_kms_device *next;
    bool removing, rm_open, hw_channels_ready, win_ready[4];
    u32 h_client, gpu_id, refcount, num_heads, win_put[4];
    int commit_lock;
    struct { u32 window_channel_class; } caps;
    struct { void *cpu_va; } win_pb[4];
    struct nv_rs_kms_head_state heads[4];
};
struct nv_rs_kms_device_slot {
    u32 handle, rm_device_id, num_disps, num_heads;
    bool handle_returned, in_use, owner;
    struct nv_rs_kms_device *kms_dev;
};
struct nv_rs_modeset_file {
    int lock, fd_role; u32 abi, abi_replies; bool abi_committed;
    struct nv_rs_kms_device_slot devices[3];
};
struct file { struct nv_rs_modeset_file *private_data; };
static struct nv_rs_kms_device *nv_rs_kms_devices;
static u32 nv_rs_kms_removing_gpus[32], nv_rs_kms_removing_count, nv_rs_kms_creating_gpu;
static bool nv_rs_kms_creating, nv_rs_kms_creating_removed;
#define list_for_each_entry(dev,list,link) for ((dev) = *(list); (dev); (dev) = (dev)->next)
static int nv_rs_modeset_owner_lock, nv_rs_kms_lock, nv_rs_fliplock_gate;
#define lockdep_assert_held(l) assert(*(l))
#define mutex_lock(l) assert(++*(l) == 1)
#define mutex_unlock(l) assert(--*(l) == 0)
#define down_write(g) assert(nv_rs_modeset_owner_lock && !nv_rs_kms_lock && --*(g) == -1)
#define up_write(g) assert(!nv_rs_kms_lock && ++*(g) == 0)
#define down_read(g) assert(!nv_rs_kms_lock && ++*(g) == 1)
#define up_read(g) assert(!nv_rs_kms_lock && --*(g) == 0)
static int copies, fail_in, fail_out, calls, fail_call, commit_rc;
static u32 state[3][4] = {{0}, {1, 1}, {1, 1}};
static u32 trace[64];
static struct nv_rs_modeset_file f;
static struct file file = { &f };
static unsigned long copy_from_user(void *dst, const void *src, unsigned long bytes) {
    assert(!nv_rs_modeset_owner_lock && !nv_rs_kms_lock && !f.lock && !nv_rs_fliplock_gate);
    if (bytes == sizeof(struct nv_rs_kms_ioctl_params)) {
        if (!src) return 1;
        memcpy(dst, src, bytes);
        return 0;
    }
    assert(bytes == 68 || bytes == 324);
    ++copies;
    if (fail_in) return 1;
    memcpy(dst, src, bytes);
    return 0;
}
static unsigned long copy_to_user(void *dst, const void *src, unsigned long bytes) {
    assert(!nv_rs_modeset_owner_lock && !nv_rs_kms_lock && !f.lock && !nv_rs_fliplock_gate);
    assert(bytes == 4 && *(const u32 *)src == 0);
    ++copies;
    if (fail_out) return 1;
    memcpy(dst, src, bytes);
    return 0;
}
static bool nv_rs_modeset_is_owner_locked(struct nv_rs_modeset_file *file, struct nv_rs_kms_device_slot *slot) {
    assert(nv_rs_modeset_owner_lock && file->lock && nv_rs_fliplock_gate == -1);
    return slot->owner;
}
static u32 kms_rm_control(u32 client, u32 object, u32 cmd, void *params, u32 bytes) {
    u32 *p = params;
    assert(!nv_rs_kms_lock && nv_rs_fliplock_gate == -1 && f.lock && nv_rs_modeset_owner_lock);
    assert(object == 0x80004 && bytes == 20 && !p[0] && !p[3] && !p[4]);
    assert((cmd == 0xc3700104U && p[1] == 0xc57e) ||
           (cmd == 0x5070010bU && (p[1] == 0x917c || p[1] == 0x927c)));
    assert(client && client <= 2 && p[2] < 2 && calls < 64);
    trace[calls++] = client * 10 + p[2];
    p[4] = state[client][p[2]];
    return calls == fail_call ? 0x56 : 0;
}
static bool nvdisp_fourcc_is_10bpc(u32 fmt) { return fmt == 10; }
#define kms_dp_adopt_retained_cleanups_locked(dev) ((void)0)
#define kms_virtual_set_period(hs) ((void)0)
#define kms_vblank_sem_start(hs) ((void)0)
#define nvdisp_pb_wait_idle(ctrl, put) ((void)(put), true)
#define nvdisp_win_wait_off(dev, ctrl) true
#define kms_fail(rc, ...) (rc)
static int kms_hw_commit_head(struct nv_rs_kms_device *dev, const struct nv_rs_kms_head_commit *c,
                              void **ctrl, u32 *put) {
    assert(dev->commit_lock && nv_rs_fliplock_gate == 1 && !nv_rs_kms_lock);
    if (commit_rc == 0) {
        dev->heads[c->head].hw_active = c->enable;
        dev->heads[c->head].hw_mode = c->mode;
    }
    return commit_rc;
}
"""

CASES = r"""
static int submit(u32 *req, u32 size) {
    struct nv_rs_kms_ioctl_params p = {f.abi ? 58U : 60U, size, (uintptr_t)req};
    calls = copies = 0;
    int rc = nv_rs_modeset_ioctl(&file, NV_RS_KMS_IOCTL_IOWR, (uintptr_t)&p);
    assert(!nv_rs_kms_lock && !nv_rs_modeset_owner_lock && !f.lock && !nv_rs_fliplock_gate);
    return rc;
}
int main(void) {
    assert(nv_rs_modeset_ioctl(&file, NV_RS_KMS_IOCTL_IOWR ^ (1U << 16), 0) == -ENOTTY);
    assert(nv_rs_modeset_ioctl(&file, NV_RS_KMS_IOCTL_IOWR, 0) == -EFAULT);
    u32 compact[18] = {1,1,1,2,2,[17]=7};
    struct nv_rs_kms_ioctl_params early = {58, 72, (uintptr_t)compact};
    assert(nv_rs_modeset_ioctl(&file, NV_RS_KMS_IOCTL_IOWR, (uintptr_t)&early) == -EPERM);
    assert(!compact[17] && copies == 2 && !calls);
    struct nv_rs_kms_device a = {.gpu_id=1,.h_client=1,.refcount=1,.num_heads=2,.caps={0xc57e},
        .rm_open=true,.hw_channels_ready=true,.win_ready={true,true}};
    for (u32 h = 0; h < 2; h++) {
        a.win_pb[h].cpu_va = &a;
        a.heads[h].active = a.heads[h].hw_active = true;
        a.heads[h].dpy_id = a.heads[h].hw_dpy_id = 1U << h;
    }
    struct nv_rs_kms_device b = a;
    b.gpu_id = b.h_client = 2;
    nv_rs_kms_devices = &a; a.next = &b;
    f.abi_committed = true;
    f.devices[0] = (struct nv_rs_kms_device_slot){1,0,1,2,true,true,true,&a};
    f.devices[1] = (struct nv_rs_kms_device_slot){2,1,1,2,true,true,true,&b};
    f.devices[2] = (struct nv_rs_kms_device_slot){3,0,1,2,true,true,true,&a};
    u32 req[82] = {1,1,1,1,[11]=2,1,2,[81]=0x1234};
    struct nv_rs_kms_head_commit c = {.enable=true,.head=0,.dpy_id=1};
#define RUN() submit(req, sizeof(req))
    assert(submit(req, 324) == -EPERM && !copies && req[81] == 0x1234);
    fail_in = 1; assert(RUN() == -EPERM && copies == 1 && req[81] == 0x1234); fail_in = 0;
    f.devices[1].owner = false;
    assert(RUN() == -EPERM && copies == 2 && req[81] == 0 && !calls);
    f.devices[1].owner = true;
    f.devices[1].handle_returned = false; assert(RUN() == -EPERM); f.devices[1].handle_returned = true;
    req[11] = 3; assert(RUN() == -EPERM && !calls); req[11] = 2;
    b.heads[1].hw_detach_pending = true; assert(RUN() == -EPERM && !calls); b.heads[1].hw_detach_pending = false;
    b.heads[1].active = false; assert(RUN() == -EPERM && !calls); b.heads[1].active = true;
    b.win_ready[0] = false; assert(RUN() == -EPERM); b.win_ready[0] = true;
    fail_call = 4; assert(RUN() == -EPERM && calls == 4); fail_call = 0;
    fail_out = 1; assert(RUN() == -EPERM && calls == 4 && copies == 2); fail_out = 0;
    /* A failed reply copy did not undo the registration. Disabling A
     * must check even the unselected head on B, no longer open on f. */
    req[0] = 0; req[12] = 0; f.devices[1].in_use = false; state[2][0] = 2;
    assert(RUN() == -EPERM && calls == 3 && trace[0] == 10 && trace[1] == 11 && trace[2] == 20);
    assert(kms_commit_head(&a, &c) == 0 && RUN() == -EPERM); /* pure flip */
    c.modeset = true; commit_rc = -EINVAL;
    assert(kms_commit_head(&a, &c) == -EINVAL && RUN() == -EPERM);
    commit_rc = 0;
    assert(kms_commit_head(&a, &c) == 0 && RUN() == 0 && !calls);
    f.devices[1].in_use = true; state[2][0] = 1;
    req[0] = req[12] = 1; assert(RUN() == 0);
    kms_set_gpu_removing(2, true);
    assert(RUN() == -EPERM && !calls);
    req[0] = req[12] = 0; assert(RUN() == 0 && !calls);
    kms_set_gpu_removing(2, false); b.removing = false;
    for (f.abi = 1; f.abi <= 2; f.abi++) {
        assert(RUN() == -EPERM && !copies);
        compact[17] = 7;
        compact[0] = 1;
        assert(!submit(compact, 72) && !compact[17] && calls == 4);
        compact[0] = 0; assert(!submit(compact, 72) && calls == 8);
    }
    f.abi = 2;
    b.caps.window_channel_class = 0x927c; compact[0] = 1;
    state[2][0] = 4; assert(submit(compact, 72) == -EPERM && calls == 3);
    b.caps.window_channel_class = 0x917c;
    state[2][0] = 0x8000; assert(!submit(compact, 72) && calls == 4);
    /* Losing a different head to a failed transfer also retires the group. */
    b.heads[1].hw_sor = NVDISP_SOR_NONE; commit_rc = -EIO;
    assert(kms_commit_head(&b, &c) == -EIO);
    compact[0] = compact[3] = 0;
    assert(!submit(compact, 72) && !calls);
    /* A delegated open of A only covers dpy 2. The same file also holds
     * handle 3 for A: neither that alias nor a pending grant is sufficient. */
    u8 payload[128] = {2};
    u32 kind;
    u64 token;
    f.devices[0].owner = f.devices[2].owner = false;
    assert(!nv_rs_nvkms_perm_grant(10, 4, 0, 20, 3, payload, 0));
    assert(!nv_rs_nvkms_perm_acquire((uintptr_t)&f, 1, 0, 20, &kind, payload, &token) && kind == 3);
    compact[0] = 1; compact[2] = 2;
    assert(submit(compact, 72) == -EPERM && !calls);
    assert(!nv_rs_nvkms_perm_commit(20, token));
    compact[1] = 3; assert(submit(compact, 72) == -EPERM && !calls);
    compact[1] = 1; compact[2] = 1; assert(submit(compact, 72) == -EPERM && !calls);
    compact[2] = 2; assert(!submit(compact, 72) && calls == 2);
    compact[0] = 0; assert(!submit(compact, 72) && calls == 2);
    f.devices[0].owner = true; compact[2] = 1;
    a.gpu_id = 0; a.rm_open = false; a.heads[0].hw_active = false;
    compact[0] = 1; assert(!submit(compact, 72) && !calls);
    compact[0] = 0; assert(!submit(compact, 72) && !calls);
    return 0;
}
"""


def rust_source():
    ffi = (ROOT / 'src/nvidia/kernel/modeset_ffi.rs').read_text(encoding='utf-8')
    core = ROOT / 'src/nvidia/src'
    return '\n'.join((
        'extern crate self as nv_rs_core; use core::{ptr, slice};',
        f'#[allow(dead_code)] #[path="{core.as_posix()}/le.rs"] pub mod le;',
        f'#[path="{core.as_posix()}/nvkms/mod.rs"] pub mod nvkms;',
        ffi[ffi.index('static mut NVKMS_PERMS:'):ffi.index('static mut NVKMS_FIFOS:')],
        ffi[ffi.index('static mut FLIPLOCK:'):ffi.index('/// The EDID that the C code read')],
        ffi[ffi.index('#[unsafe(no_mangle)]\npub unsafe extern "C" fn nv_rs_nvkms_perm_grant('):
            ffi.index('#[unsafe(no_mangle)]\npub unsafe extern "C" fn nv_rs_nvkms_perm_rollback(')],
        '#[unsafe(no_mangle)]',
        ffi[ffi.index('pub extern "C" fn nv_rs_nvkms_param_size('):ffi.index('/// FFI entry point for `nvidia_rs_modeset.ko`: the 580 number of a dpy')],
    ))


def c_source():
    src = (KMS / 'nvidia_rs_modeset.c').read_text(encoding='utf-8')
    abi = (KMS / 'nv_rs_kms_abi.h').read_text(encoding='utf-8')
    decls = abi[abi.index('extern u32 nv_rs_nvkms_fliplock_scope('):abi.index('/* Exact 580.178.04 /dev/')]
    commands = '\n'.join(line for line in src.splitlines() if line.startswith((
        '#define NVC370_CMD_GET_CHANNEL_INFO ', '#define NV5070_CMD_GET_CHANNEL_STATUS ',
        '#define NV_RS_KMS_CMD_', '#define NV_RS_KMS_CLIENT_', '#define NV_RS_FD_ROLE_')))
    ioctl = extract_function(src, 'static long nv_rs_modeset_ioctl(')
    # The kernel's unsigned long is pointer-sized, unlike Windows' LLP64 long.
    if os.name == 'nt':
        ioctl = ioctl.replace('unsigned long arg', 'uintptr_t arg')
    others = set(re.findall(r'return (nv_rs_modeset_\w+)\(', ioctl)) - {'nv_rs_modeset_set_fliplock_group'}
    unrelated = '\n'.join(f'#define {name}(...) (-ENOSYS)' for name in sorted(others))
    fns = [extract_function(src, sig) for sig in (
        'static bool kms_gpu_removing_locked(', 'static bool kms_dev_removing_locked(',
        'static void kms_set_gpu_removing(', 'static bool kms_hw_window_usable(',
        'static int kms_channel_idle(', 'static bool nv_rs_kms_client_since_615(',
        'static struct nv_rs_kms_device_slot *\nnv_rs_modeset_find_device_locked(',
        'static bool kms_fliplock_active(', 'static void kms_fliplock_commit_locked(',
        'static int kms_commit_head(', 'static u64 kms_fliplock_resolve(',
        'static bool kms_fliplock_idle(', 'static long nv_rs_modeset_set_fliplock_group(',
        'static bool nv_rs_kms_cmd_since_615(',
    )]
    return '\n'.join([MOCK, decls, commands, *fns, unrelated, ioctl, CASES])


class FlipLockTests(unittest.TestCase):
    def test_native_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp) / 'libfixture.a'
            probe = Path(tmp) / ('probe.exe' if os.name == 'nt' else 'probe')
            subprocess.run([os.environ.get('RUSTC', 'rustc'), '--edition=2024', '--crate-type=staticlib',
                            '--crate-name=fixture', '-', '-o', lib], input=rust_source(), text=True,
                           check=True, timeout=90)
            libs = (['-lws2_32', '-luserenv', '-lntdll', '-lbcrypt', '-ladvapi32', '-lsynchronization']
                    if os.name == 'nt' else ['-lpthread', '-ldl', '-lm'])
            subprocess.run([*cc_cmd(), '-std=gnu11', '-Wall', '-Werror', '-x', 'c', '-', '-x', 'none',
                            lib, *libs, '-o', probe], input=c_source(), text=True, check=True, timeout=90)
            run_probe(probe, 'nvkms_fliplock', cwd=tmp)


if __name__ == '__main__':
    unittest.main()
