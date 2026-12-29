//! SET_FLIPLOCK_GROUP registers permission to lock flips, even when there is
//! no matching raster lock. See `analysis/closed-driver-580/fliplock.md`.
//! The standalone KAPI exposes a single display per device, with API head h
//! driving hardware head h. Keys name live KMS devices, never user handles.

use super::{ClientRelease, EPERM, MAX_RM_DEVICES};

const DEVICES: usize = 8;
const HEADS: usize = 4;
// Every live request owns at least one head, and no head belongs to two.
const CAPACITY: usize = MAX_RM_DEVICES as usize * HEADS;

#[derive(Clone, Copy, Default)]
pub struct Display {
    key: u64,
    heads: u32,
}

impl Display {
    pub const fn new(key: u64, heads: u32) -> Self {
        Self { key, heads }
    }
}

#[derive(Clone, Copy, Default)]
pub struct Group {
    members: [Display; DEVICES],
    len: usize,
    enable: bool,
}

impl Group {
    const EMPTY: Self = Self {
        members: [Display::new(0, 0); DEVICES],
        len: 0,
        enable: false,
    };

    fn members(&self) -> &[Display] {
        &self.members[..self.len]
    }

    fn heads(&self, key: u64) -> u32 {
        self.members()
            .iter()
            .find(|member| member.key == key)
            .map_or(0, |member| member.heads)
    }

    /// Decode exactly the input part. `resolve` returns the active, authorized
    /// heads of the open device. Ignore the padding after the enable byte and
    /// unused subdevice slots. A failed decode cannot be applied.
    pub fn decode(
        &mut self,
        release: ClientRelease,
        request: &[u32],
        mut resolve: impl FnMut(u32) -> Option<Display>,
    ) -> Result<(), i32> {
        self.len = 0;
        if request.len() != (release.param_size(60) / 4 - 1) as usize {
            return Err(EPERM);
        }
        let legacy = release == ClientRelease::R580;
        let mut count = 0;
        for record in request[1..].chunks_exact(if legacy { 10 } else { 2 }) {
            let handle = record[0];
            // _nv000779kms stops on a zero display mask. The 615+ layout
            // dropped that mask and terminates on a zero device handle.
            let end = if legacy { record[1] } else { handle };
            if end == 0 {
                break;
            }
            let display = resolve(handle).ok_or(EPERM)?;
            let heads = record[if legacy { 2 } else { 1 }];
            if handle == 0
                || display.key == 0
                || self.members[..count].iter().any(|d| d.key == display.key)
                || (legacy && record[1] != 1)
                || heads == 0
                || heads >> HEADS != 0
                || heads & !display.heads != 0
            {
                return Err(EPERM);
            }
            self.members[count] = Display::new(display.key, heads);
            count += 1;
        }
        if count == 0 {
            return Err(EPERM);
        }
        self.enable = request[0] as u8 != 0;
        self.len = count;
        Ok(())
    }

    fn idle(&self, query: &mut impl FnMut(u64) -> bool) -> bool {
        self.members().iter().all(|member| query(member.key))
    }
}

/// Oldest first. Moving only slot indices keeps the kernel link free of
/// memmove and preserves stock's newest-first walk of overlapping groups.
pub struct Requests {
    groups: [Group; CAPACITY],
    order: [u8; CAPACITY],
    len: usize,
}

impl Default for Requests {
    fn default() -> Self {
        Self::new()
    }
}

impl Requests {
    pub const fn new() -> Self {
        Self {
            groups: [Group::EMPTY; CAPACITY],
            order: [0; CAPACITY],
            len: 0,
        }
    }

    /// _nv000074kms: the same displays (in any order), each selecting all
    /// active hardware heads. A single-display match never drives fliplock.
    pub fn matches(&self, raster: &Group) -> bool {
        self.order[..self.len].iter().any(|&i| {
            let group = &self.groups[i as usize];
            group.len == raster.len
                && raster
                    .members()
                    .iter()
                    .all(|m| group.heads(m.key) == m.heads)
        })
    }

    /// A modeset or final teardown of one member dissolves the entire group.
    pub fn remove(&mut self, display: u64, heads: u32) {
        let mut kept = 0;
        for i in 0..self.len {
            let slot = self.order[i];
            let group = &mut self.groups[slot as usize];
            if group.heads(display) & heads != 0 {
                group.len = 0;
            } else {
                self.order[kept] = slot;
                kept += 1;
            }
        }
        self.len = kept;
    }

    /// _nv003241kms: probe the new group first, then walk all old groups
    /// for each selected display. Disable checks only the groups it removes.
    /// Even a late failure leaves every prior membership intact.
    pub fn set(&mut self, request: &Group, mut idle: impl FnMut(u64) -> bool) -> Result<(), i32> {
        if request.len == 0 || (request.enable && !request.idle(&mut idle)) {
            return Err(EPERM);
        }
        let mut slot = self.groups.iter().position(|g| g.len == 0);
        for m in request.members() {
            for &i in self.order[..self.len].iter().rev() {
                let old = &self.groups[i as usize];
                if old.heads(m.key) & m.heads != 0 {
                    if !old.idle(&mut idle) {
                        return Err(EPERM);
                    }
                    slot = Some(i as usize);
                }
            }
        }
        let target = if request.enable {
            Some(slot.ok_or(EPERM)?)
        } else {
            None
        };
        for member in request.members() {
            self.remove(member.key, member.heads);
        }
        if let Some(i) = target {
            let group = &mut self.groups[i];
            for (dst, src) in group.members.iter_mut().zip(request.members()) {
                *dst = *src;
            }
            group.len = request.len;
            group.enable = true;
            self.order[self.len] = i as u8;
            self.len += 1;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use ClientRelease::{R580, R615, R620};

    fn resolve(handle: u32) -> Option<Display> {
        match handle {
            1..=8 => Some(Display::new(handle as u64, 0xf)),
            9 => Some(Display::new(1, 0xf)), // second handle on device one
            10 => Some(Display::new(10, 0b0101)),
            _ => None,
        }
    }

    fn group(members: &[(u32, u32)]) -> Group {
        let mut req = [0; 17];
        req[0] = 1;
        for (pair, &(dev, heads)) in req[1..].as_chunks_mut::<2>().0.iter_mut().zip(members) {
            pair[0] = dev;
            pair[1] = heads;
        }
        let mut g = Group::default();
        g.decode(R620, &req, resolve).unwrap();
        g
    }

    #[test]
    fn wire_layout_terminators_aliases_and_inactive_heads() {
        for release in [R580, R615, R620] {
            let mut req = [0; 81];
            let (len, stride, mask) = if release == R580 {
                (81, 10, 3)
            } else {
                (17, 2, 2)
            };
            let mut g = Group::default();
            assert_eq!(g.decode(release, &req[..len], resolve), Err(EPERM));
            req[0] = 0xff00_0002;
            for i in 0..8 {
                req[1 + stride * i] = 1 + i as u32;
                req[2 + stride * i] = 1;
                req[mask + stride * i] = 8;
            }
            assert_eq!(g.decode(release, &req[..len - 1], resolve), Err(EPERM));
            g.decode(release, &req[..len], resolve).unwrap();
            assert!(g.enable);
            assert_eq!((g.len, g.heads(8)), (8, 8));
            for (handle, heads) in [(9, 1), (10, 2), (1, 1), (2, 0), (2, 16), (99, 1)] {
                req[1 + stride] = handle;
                req[mask + stride] = heads;
                assert_eq!(g.decode(release, &req[..len], resolve), Err(EPERM));
                assert_eq!(g.len, 0);
            }
            if release == R580 {
                req[2] = 2;
                assert_eq!(g.decode(release, &req, resolve), Err(EPERM));
                req[2] = 1;
                req[4] = !0; // subdevice one is absent
                req[12] = 0;
            } else {
                req[3] = 0;
            }
            g.decode(release, &req[..len], resolve).unwrap();
            assert_eq!(g.len, 1);
        }
    }

    #[test]
    fn overlap_checks_are_ordered_and_transactional() {
        let mut saved = Requests::new();
        let first = group(&[(1, 1), (2, 2)]);
        let second = group(&[(1, 2), (3, 4)]);
        let replacement = group(&[(1, 3), (2, 2)]);
        saved.set(&first, |_| true).unwrap();
        saved.set(&second, |_| true).unwrap();
        assert!(saved.matches(&group(&[(2, 2), (1, 1)])));
        assert!(!saved.matches(&group(&[(1, 1)])));
        assert!(!saved.matches(&group(&[(1, 3), (2, 2)])));
        // Candidate, then newest and oldest overlaps on display 1, then
        // the oldest again on display 2. A later query can change its answer.
        let order = [1, 2, 1, 3, 1, 2, 1, 2];
        for fail in 1..=order.len() {
            let mut seen = std::vec::Vec::new();
            let rc = saved.set(&replacement, |d| {
                seen.push(d);
                seen.len() != fail
            });
            assert_eq!(rc, Err(EPERM));
            assert_eq!(seen, order[..fail]);
            assert!(saved.matches(&first) && saved.matches(&second));
        }
        saved.set(&replacement, |_| true).unwrap();
        assert_eq!(saved.len, 1);
        assert!(saved.matches(&replacement));
        saved.remove(2, !0);
        assert_eq!(saved.len, 0);
    }

    #[test]
    fn all_native_heads_can_register_then_replace_at_capacity() {
        let mut saved = Requests::new();
        for i in 0..CAPACITY {
            let mut g = Group::default();
            let mut req = [0; 17];
            req[0] = 1;
            req[1] = (i / HEADS + 1) as u32;
            req[2] = 1 << (i % HEADS);
            g.decode(R615, &req, |h| Some(Display::new(h as u64, 15)))
                .unwrap();
            saved.set(&g, |_| true).unwrap();
        }
        assert_eq!(saved.len, CAPACITY);
        let both = group(&[(1, 1), (2, 1)]);
        saved.set(&both, |_| true).unwrap();
        assert_eq!(saved.len, CAPACITY - 1);
        assert!(saved.matches(&both));
    }
}
