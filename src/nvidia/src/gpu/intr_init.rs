//! GV100 Intr stage bodies: ConstructEngine _nv037522rm, StatePreInitLocked
//! _nv037777rm with the table initialiser _nv037667rm bound at Intr+320,
//! StateInitLocked _nv037772rm and StateInitUnlocked _nv037773rm. StateLoad is
//! the constant-zero body _nv037775rm.
use super::bringup::ExecutedStatus;
use nv_rs_abi::NvStatus;

pub const INVALID_STATE: NvStatus = NvStatus(0x40);
/// Bytes of the interrupt service table at Intr+450.
pub const SERVICE_TABLE_BYTES: usize = 0x10c8;
/// Flags _nv037667rm passes to Intr+310.
pub const TABLE_FLAGS: u32 = 3;
/// Bit set in Intr+1688 by InitLocked when Intr+3f6 is set.
pub const UNBLOCKED_ENGINE: u32 = 2;
/// Intr+1678 unless the registry value RM654663 replaces it.
pub const STUCK_THRESHOLD: u32 = 1000;
pub const REG_DETAILED_LOGS: &str = "RMIntrDetailedLogs";
pub const REG_DISABLE_PER_INTR_DPC_QUEUEING: &str = "RMDisablePerIntrDPCQueueing";
pub const REG_LOCKING_MODE: &str = "RMIntrLockingMode";
pub const REG_STUCK_THRESHOLD: &str = "RM654663";

/// Intr and GPU fields the four bodies write, named by original offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    pub intr_3f0: u8,
    pub intr_3f5: u8,
    pub intr_3f6: u8,
    /// Element count of the vector at Intr+430; read, never written here.
    pub intr_448: u32,
    /// Five allocations; zero is none.
    pub intr_1518: [u64; 5],
    pub intr_1540: [u64; 5],
    pub intr_1608: [u64; 7],
    pub intr_1640: u8,
    pub intr_1668: u64,
    pub intr_1670: u64,
    pub intr_1678: u32,
    pub intr_1684: u32,
    pub intr_1688: [u64; 3],
    pub intr_16b8: u32,
    pub intr_16c8: u32,
    pub intr_16cc: u8,
    pub gpu_dec: u32,
    /// Field 4a0 of the object at GPU+1f90; written only when it exists.
    pub gmmu_4a0: u32,
}

pub trait Diagnostics {
    /// _nv047869rm(module, line << 16 | flags, value).
    fn print(&mut self, line: u32, value: u32);
    /// _nv046747rm(status, line).
    fn assert_failed(&mut self, status: NvStatus, line: u32);
}

pub trait ConstructServices: Diagnostics {
    /// _nv060222rm(Intr+offset, _nv052691rm(), capacity, element_size).
    fn vector_init(
        &mut self,
        offset: u32,
        capacity: u32,
        element_size: u32,
    ) -> Result<ExecutedStatus, NvStatus>;
    /// _nv042695rm(Intr+offset, _nv052691rm(), node_size).
    fn list_init(&mut self, offset: u32, node_size: u32) -> Result<(), NvStatus>;
}

/// _nv037522rm. The executed status is that of the failing vector init.
pub fn construct_engine<S: ConstructServices>(
    services: &mut S,
    state: &mut State,
) -> Result<NvStatus, NvStatus> {
    state.intr_1640 = 0;
    state.intr_1668 = 0;
    state.intr_1670 = 0;
    state.intr_3f5 = 1;
    let status = services.vector_init(0x430, 0, 0x10)?.status();
    if status != NvStatus::OK {
        services.print(0x322, status.0);
        services.assert_failed(status, 0x322);
        return Ok(status);
    }
    services.list_init(0x15c0, 0x28)?;
    let status = services.vector_init(0x15e8, 0, 8)?.status();
    if status != NvStatus::OK {
        services.print(0x32d, status.0);
        services.assert_failed(status, 0x32d);
    }
    Ok(status)
}

pub trait PreInitServices: Diagnostics {
    /// Intr+310, _nv037657rm(GPU, Intr, Intr+430, flags).
    fn build_table_310(&mut self, flags: u32) -> Result<ExecutedStatus, NvStatus>;
    /// _nv052701rm(allocation); the original also passes zero.
    fn free(&mut self, allocation: u64) -> Result<(), NvStatus>;
    /// _nv030645rm(GPU, cursor, 0x2271cc): the slot of the next GPU child
    /// that is an interrupt service.
    fn next_intr_service(&mut self, cursor: &mut u32) -> Result<Option<u32>, NvStatus>;
    /// Method at +18 of the child's table, called as (GPU, child, Intr+450).
    fn register_intr_service(
        &mut self,
        child: u32,
        table: &mut [u8; SERVICE_TABLE_BYTES],
    ) -> Result<(), NvStatus>;
    /// GPU+160(GPU, Intr+450); bound to the empty body _nv031139rm on GV100.
    fn gpu_160(&mut self, table: &mut [u8; SERVICE_TABLE_BYTES]) -> Result<(), NvStatus>;
    /// _nv042691rm(Intr+15c0).
    fn list_clear_15c0(&mut self) -> Result<(), NvStatus>;
}

/// Frees and clears the five Intr+1518 allocations and Intr+1540 counts.
fn release_subtrees<S: PreInitServices>(
    services: &mut S,
    state: &mut State,
) -> Result<(), NvStatus> {
    for index in 0..5 {
        services.free(state.intr_1518[index])?;
        state.intr_1518[index] = 0;
        state.intr_1540[index] = 0;
    }
    Ok(())
}

/// _nv037667rm, bound at Intr+320. The entry count _nv037608rm (Intr+108)
/// reports zero for each of the five indices on GV100, so nothing is
/// allocated and the Intr+1540 counts stay zero.
pub fn init_interrupt_table<S: PreInitServices>(
    services: &mut S,
    state: &mut State,
) -> Result<NvStatus, NvStatus> {
    for index in 0..5 {
        if state.intr_1518[index] != 0 || state.intr_1540[index] != 0 {
            services.print(0x22b, INVALID_STATE.0);
            services.assert_failed(INVALID_STATE, 0x22b);
            release_subtrees(services, state)?;
            services.print(0x252, INVALID_STATE.0);
            services.assert_failed(INVALID_STATE, 0x252);
            return Ok(INVALID_STATE);
        }
    }
    if state.intr_448 != 0 {
        services.print(0x254, INVALID_STATE.0);
        services.assert_failed(INVALID_STATE, 0x254);
        release_subtrees(services, state)?;
        return Ok(INVALID_STATE);
    }
    let status = services.build_table_310(TABLE_FLAGS)?.status();
    if status != NvStatus::OK {
        services.print(0x258, status.0);
        services.assert_failed(status, 0x258);
        release_subtrees(services, state)?;
    }
    Ok(status)
}

/// _nv037777rm. `table` is the interrupt service table at Intr+450.
pub fn pre_init_locked<S: PreInitServices>(
    services: &mut S,
    state: &mut State,
    table: &mut [u8; SERVICE_TABLE_BYTES],
) -> Result<NvStatus, NvStatus> {
    state.intr_1608 = [0; 7];
    let status = init_interrupt_table(services, state)?;
    if status == NvStatus::OK {
        crate::le::idx::zero(table);
        let mut cursor = 0;
        while let Some(child) = services.next_intr_service(&mut cursor)? {
            services.register_intr_service(child, table)?;
        }
        services.gpu_160(table)?;
    } else {
        services.print(0x35f, status.0);
        services.assert_failed(status, 0x35f);
    }
    services.list_clear_15c0()?;
    Ok(status)
}

/// _nv037772rm. `gmmu_present` is whether GPU+1f90 is set. The status is
/// always success and no outside callee is reached.
pub fn init_locked(state: &mut State, gmmu_present: bool) -> NvStatus {
    state.intr_16cc = 1;
    state.intr_16c8 = 1;
    state.intr_16b8 = 1;
    state.intr_1684 = u32::MAX;
    state.gpu_dec = u32::MAX;
    if gmmu_present {
        state.gmmu_4a0 = 0xff;
    }
    if state.intr_3f6 != 0 {
        // _nv017883rm, _nv017897rm and _nv017887rm over 0xb3 bits.
        state.intr_1688 = [1 << UNBLOCKED_ENGINE, 0, 0];
    }
    NvStatus::OK
}

pub trait InitUnlockedServices: Diagnostics {
    /// _nv049786rm(GPU, name): the executed status and, on success, the value.
    fn registry_dword(&mut self, name: &'static str) -> Result<Result<u32, NvStatus>, NvStatus>;
    /// _nv031415rm(GPU).
    fn gpu_mask(&mut self) -> Result<u32, NvStatus>;
    /// _nv031424rm(mask, cursor): the instance of the next GPU.
    fn next_gpu(&mut self, mask: u32, cursor: &mut u32) -> Result<Option<u32>, NvStatus>;
    /// Sets byte 3f5 of the Intr at +2110 of the GPU `next_gpu` returned.
    fn set_gpu_intr_3f5(&mut self, instance: u32) -> Result<(), NvStatus>;
}

/// _nv037773rm. `intr_3f7` is the HAL property byte (1 on GV100) and
/// `gpu_e00` is byte GPU+e00. The executed status is always success.
pub fn init_unlocked<S: InitUnlockedServices>(
    services: &mut S,
    state: &mut State,
    intr_3f7: bool,
    gpu_e00: bool,
) -> Result<NvStatus, NvStatus> {
    if services.registry_dword(REG_DETAILED_LOGS)? == Ok(1) {
        state.intr_3f0 = 1;
    }
    if services
        .registry_dword(REG_DISABLE_PER_INTR_DPC_QUEUEING)?
        .is_ok_and(|value| value != 0)
    {
        let mask = services.gpu_mask()?;
        let mut cursor = 0;
        while let Some(instance) = services.next_gpu(mask, &mut cursor)? {
            services.set_gpu_intr_3f5(instance)?;
        }
    }
    state.intr_3f6 = u8::from(intr_3f7 && !gpu_e00);
    if let Ok(mode) = services.registry_dword(REG_LOCKING_MODE)? {
        services.print(0x406, mode);
        if mode != 1 {
            state.intr_3f6 = 0;
        } else if intr_3f7 {
            state.intr_3f6 = 1;
        }
    }
    state.intr_1678 = STUCK_THRESHOLD;
    if let Ok(value) = services.registry_dword(REG_STUCK_THRESHOLD)? {
        state.intr_1678 = value;
    }
    Ok(NvStatus::OK)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{collections::BTreeMap, format, string::String, vec::Vec};

    const JUNK: State = State {
        intr_3f0: 0x77,
        intr_3f5: 0x77,
        intr_3f6: 0x77,
        intr_448: 0x7777_7777,
        intr_1518: [0x7777_7777_7777_7777; 5],
        intr_1540: [0x7777_7777_7777_7777; 5],
        intr_1608: [0x7777_7777_7777_7777; 7],
        intr_1640: 0x77,
        intr_1668: 0x7777_7777_7777_7777,
        intr_1670: 0x7777_7777_7777_7777,
        intr_1678: 0x7777_7777,
        intr_1684: 0x7777_7777,
        intr_1688: [0x7777_7777_7777_7777; 3],
        intr_16b8: 0x7777_7777,
        intr_16c8: 0x7777_7777,
        intr_16cc: 0x77,
        gpu_dec: 0x7777_7777,
        gmmu_4a0: 0x7777_7777,
    };

    #[derive(Default)]
    struct Model {
        vector: Vec<u32>,
        table: u32,
        children: Vec<u32>,
        registry: BTreeMap<&'static str, Option<u32>>,
        mask: u32,
        peers_set: u32,
        unavailable: bool,
        trace: Vec<String>,
    }
    impl Diagnostics for Model {
        fn print(&mut self, line: u32, value: u32) {
            self.trace.push(format!("p:{line:x}:{value:x}"));
        }
        fn assert_failed(&mut self, status: NvStatus, line: u32) {
            self.trace.push(format!("a:{line:x}:{:x}", status.0));
        }
    }
    impl ConstructServices for Model {
        fn vector_init(
            &mut self,
            offset: u32,
            capacity: u32,
            element_size: u32,
        ) -> Result<ExecutedStatus, NvStatus> {
            self.trace
                .push(format!("vi:{offset:x}:{capacity:x}:{element_size:x}"));
            Ok(ExecutedStatus::completed(NvStatus(self.vector.remove(0))))
        }
        fn list_init(&mut self, offset: u32, node_size: u32) -> Result<(), NvStatus> {
            if self.unavailable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            self.trace.push(format!("li:{offset:x}:{node_size:x}"));
            Ok(())
        }
    }
    impl PreInitServices for Model {
        fn build_table_310(&mut self, flags: u32) -> Result<ExecutedStatus, NvStatus> {
            if self.unavailable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            self.trace.push(format!("t310:{flags:x}"));
            Ok(ExecutedStatus::completed(NvStatus(self.table)))
        }
        fn free(&mut self, allocation: u64) -> Result<(), NvStatus> {
            self.trace.push(format!("f:{allocation:x}"));
            Ok(())
        }
        fn next_intr_service(&mut self, cursor: &mut u32) -> Result<Option<u32>, NvStatus> {
            self.trace.push(format!("n:{cursor:x}"));
            let child = self.children.iter().copied().find(|slot| slot >= cursor);
            *cursor = child.map_or(0xbb, |slot| slot + 1);
            Ok(child)
        }
        fn register_intr_service(
            &mut self,
            child: u32,
            table: &mut [u8; SERVICE_TABLE_BYTES],
        ) -> Result<(), NvStatus> {
            self.trace.push(format!("r:{child:x}"));
            table[child as usize] = child as u8 + 1;
            Ok(())
        }
        fn gpu_160(&mut self, table: &mut [u8; SERVICE_TABLE_BYTES]) -> Result<(), NvStatus> {
            self.trace.push("g160".into());
            table[SERVICE_TABLE_BYTES - 1] = 0xee;
            Ok(())
        }
        fn list_clear_15c0(&mut self) -> Result<(), NvStatus> {
            self.trace.push("lc:15c0".into());
            Ok(())
        }
    }
    impl InitUnlockedServices for Model {
        fn registry_dword(
            &mut self,
            name: &'static str,
        ) -> Result<Result<u32, NvStatus>, NvStatus> {
            if self.unavailable {
                return Err(NvStatus::NOT_SUPPORTED);
            }
            self.trace.push(format!("reg:{name}"));
            Ok(self
                .registry
                .get(name)
                .copied()
                .flatten()
                .ok_or(NvStatus(0x57)))
        }
        fn gpu_mask(&mut self) -> Result<u32, NvStatus> {
            self.trace.push("mask".into());
            Ok(self.mask)
        }
        fn next_gpu(&mut self, mask: u32, cursor: &mut u32) -> Result<Option<u32>, NvStatus> {
            self.trace.push(format!("ng:{mask:x}:{cursor:x}"));
            let bit = (*cursor..32).find(|bit| mask >> bit & 1 != 0);
            *cursor = bit.map_or(0x20, |bit| bit + 1);
            Ok(bit)
        }
        fn set_gpu_intr_3f5(&mut self, instance: u32) -> Result<(), NvStatus> {
            self.peers_set |= 1 << instance;
            Ok(())
        }
    }

    fn dump(status: NvStatus, state: &State) -> Vec<u64> {
        let mut words = std::vec![
            u64::from(status.0),
            u64::from(state.intr_3f0),
            u64::from(state.intr_3f5),
            u64::from(state.intr_3f6),
            u64::from(state.intr_448),
        ];
        words.extend(state.intr_1518);
        words.extend(state.intr_1540);
        words.extend(state.intr_1608);
        words.extend([
            u64::from(state.intr_1640),
            state.intr_1668,
            state.intr_1670,
            u64::from(state.intr_1678),
            u64::from(state.intr_1684),
        ]);
        words.extend(state.intr_1688);
        words.extend([
            u64::from(state.intr_16b8),
            u64::from(state.intr_16c8),
            u64::from(state.intr_16cc),
            u64::from(state.gpu_dec),
            u64::from(state.gmmu_4a0),
        ]);
        words
    }

    #[test]
    fn construct_stops_at_the_first_failed_vector() {
        let mut model = Model {
            vector: std::vec![0x51],
            ..Model::default()
        };
        let mut state = JUNK;
        assert_eq!(construct_engine(&mut model, &mut state), Ok(NvStatus(0x51)));
        assert_eq!(model.trace, ["vi:430:0:10", "p:322:51", "a:322:51"]);
        assert_eq!((state.intr_3f5, state.intr_1640), (1, 0));
    }

    #[test]
    fn unavailable_services_are_not_a_success() {
        let mut model = Model {
            vector: std::vec![0, 0],
            unavailable: true,
            ..Model::default()
        };
        let mut state = JUNK;
        assert_eq!(
            construct_engine(&mut model, &mut state),
            Err(NvStatus::NOT_SUPPORTED)
        );
        state.intr_1518 = [0; 5];
        state.intr_1540 = [0; 5];
        state.intr_448 = 0;
        let mut table = [0x77; SERVICE_TABLE_BYTES];
        assert_eq!(
            pre_init_locked(&mut model, &mut state, &mut table),
            Err(NvStatus::NOT_SUPPORTED)
        );
        assert!(table.iter().all(|byte| *byte == 0x77));
        assert_eq!(
            init_unlocked(&mut model, &mut state, true, false),
            Err(NvStatus::NOT_SUPPORTED)
        );
    }

    #[test]
    fn pre_init_registers_each_service_after_clearing_the_table() {
        let mut model = Model {
            children: std::vec![2, 9],
            ..Model::default()
        };
        let mut state = JUNK;
        state.intr_1518 = [0; 5];
        state.intr_1540 = [0; 5];
        state.intr_448 = 0;
        let mut table = [0x77; SERVICE_TABLE_BYTES];
        assert_eq!(
            pre_init_locked(&mut model, &mut state, &mut table),
            Ok(NvStatus::OK)
        );
        assert_eq!(
            model.trace,
            ["t310:3", "n:0", "r:2", "n:3", "r:9", "n:a", "g160", "lc:15c0"]
        );
        assert_eq!(table.iter().filter(|byte| **byte != 0).count(), 3);
        assert_eq!(state.intr_1608, [0; 7]);
    }

    #[test]
    fn gv100_defaults_enable_mask_locking_and_unblock_engine_two() {
        let mut model = Model::default();
        let mut state = JUNK;
        assert_eq!(
            init_unlocked(&mut model, &mut state, true, false),
            Ok(NvStatus::OK)
        );
        assert_eq!((state.intr_3f6, state.intr_1678), (1, 1000));
        assert_eq!(init_locked(&mut state, false), NvStatus::OK);
        assert_eq!(state.intr_1688, [4, 0, 0]);
        assert_eq!(state.gmmu_4a0, JUNK.gmmu_4a0);
    }

    #[test]
    #[ignore = "requires the hash-pinned original Intr init oracle"]
    fn compare_original_intr_init() {
        let path = std::env::var_os("NV_RS_INTR_INIT_ORACLE").expect("generate the oracle first");
        let fixture = std::fs::read_to_string(path).unwrap();
        let mut counts = BTreeMap::new();
        for line in fixture.lines() {
            let (kind, rest) = line.split_at(1);
            let mut parts = rest.split(';');
            let mut words = || -> Vec<u64> {
                parts
                    .next()
                    .unwrap()
                    .split_whitespace()
                    .map(|word| u64::from_str_radix(word, 16).unwrap())
                    .collect()
            };
            let (inputs, outputs, extra) = (words(), words(), words());
            let expected = parts.next().unwrap();
            let input = |index: usize| inputs[index] as u32;
            let mut model = Model::default();
            let mut state = JUNK;
            let mut observed = Vec::new();
            let status = match kind {
                "C" => {
                    model.vector = std::vec![input(0), input(1)];
                    construct_engine(&mut model, &mut state).unwrap()
                }
                "P" => {
                    for index in 0..5 {
                        let bit = |mask: u64| mask >> index & 1 != 0;
                        state.intr_1518[index] = if bit(inputs[0]) {
                            0xa0 + index as u64
                        } else {
                            0
                        };
                        state.intr_1540[index] = if bit(inputs[1]) { 9 + index as u64 } else { 0 };
                    }
                    state.intr_448 = input(2);
                    model.table = input(3);
                    model.children = inputs[4..].iter().map(|slot| *slot as u32).collect();
                    let mut table = [0x77; SERVICE_TABLE_BYTES];
                    let status = pre_init_locked(&mut model, &mut state, &mut table).unwrap();
                    observed.push(table.iter().filter(|byte| **byte != 0).count() as u64);
                    observed.push(table.iter().map(|byte| u64::from(*byte)).sum());
                    status
                }
                "I" => {
                    state.intr_3f6 = input(0) as u8;
                    init_locked(&mut state, input(1) != 0)
                }
                "U" => {
                    let names = [
                        REG_DETAILED_LOGS,
                        REG_DISABLE_PER_INTR_DPC_QUEUEING,
                        REG_LOCKING_MODE,
                        REG_STUCK_THRESHOLD,
                    ];
                    for (index, name) in names.into_iter().enumerate() {
                        let value = (input(2 * index) != 0).then_some(input(2 * index + 1));
                        model.registry.insert(name, value);
                    }
                    model.mask = input(10);
                    let status =
                        init_unlocked(&mut model, &mut state, input(8) != 0, input(9) != 0)
                            .unwrap();
                    observed.push(u64::from(model.peers_set));
                    status
                }
                _ => panic!("malformed Intr init oracle"),
            };
            assert_eq!(dump(status, &state), outputs, "{line}");
            assert_eq!(observed, extra, "{line}");
            assert_eq!(model.trace.join(" "), expected, "{line}");
            *counts.entry(kind).or_insert(0) += 1;
        }
        assert_eq!(
            counts.into_iter().collect::<Vec<_>>(),
            [("C", 5), ("I", 6), ("P", 450), ("U", 1152)]
        );
    }
}
