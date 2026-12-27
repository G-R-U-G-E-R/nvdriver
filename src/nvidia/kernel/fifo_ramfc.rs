//! Concrete selected RAMFC writes into the actual owned SmallVm instance.
//! Preparation is not GPU activation. BAR2/GR owners remain required at submit.
use crate::{
    fifo_memory::FifoMemory,
    gpu::GpuLease,
    small_vm::{self, Role, SmallVm},
};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    fifo::{self, RamfcParameters},
    mmu::ramin::Word,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ForeignGpu,
    Argument,
    Vm(small_vm::Error),
    Policy(fifo::Error),
    Partial {
        policy: fifo::Error,
        memory: small_vm::Error,
    },
}
/// Actual software-timeslice registration and registered engine/runlist lookup.
/// These are required owner operations, never constant-success defaults.
pub trait Policy {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus>;
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus>;
}
fn commit_image(vm: &mut SmallVm, image: &[u8]) -> Result<(), small_vm::Error> {
    let mut batch = [Word {
        offset: 0,
        value: 0,
    }; 5];
    let mut count = 0;
    // Match028300's512-byte reset and selected mutations, plus only its three
    // extra words. VM200/204/208/20c/21c and all subcontext tables stay untouched.
    for offset in (0..0x200).step_by(4).chain([0x218, 0x220, 0x224]) {
        batch[count] = Word {
            offset: offset as u32,
            value: nv_rs_core::le::idx::u32(image, offset),
        };
        count += 1;
        if count == 5 {
            vm.commit_ramfc(&batch)?;
            count = 0;
        }
    }
    if count != 0 {
        vm.commit_ramfc(&batch[..count])?;
    }
    Ok(())
}
struct Services<'a, P> {
    vm: &'a mut SmallVm,
    policy: &'a mut P,
    memory_error: Option<small_vm::Error>,
    attempted: bool,
}
impl<P: Policy> fifo::RamfcServices for Services<'_, P> {
    fn register_timeslice(&mut self) -> Result<NvStatus, NvStatus> {
        self.policy.register_timeslice()
    }
    fn resolve_copy_engine_runlist(&mut self) -> Result<NvStatus, NvStatus> {
        self.policy.resolve_copy_engine_runlist()
    }
    fn flush_system_memory(&mut self, image: &[u8]) -> Result<NvStatus, NvStatus> {
        self.attempted = true;
        match commit_image(self.vm, image) {
            Ok(()) => Ok(NvStatus::OK),
            Err(error) => {
                self.memory_error = Some(error);
                Err(NvStatus(0x40))
            }
        }
    }
}
/// Construct selected RAMFC bytes and commit them through actual DMA-owned
/// instance transactions. Failure retains VM/instance storage and partial bytes.
/// The GP ring must be the real4K Gpfifo role in this same owner.
pub fn initialize(
    vm: &mut SmallVm,
    gpu: &GpuLease,
    p: RamfcParameters,
    policy: &mut impl Policy,
) -> Result<fifo::RamfcCompletion, Error> {
    if !vm.matches_gpu(gpu) {
        return Err(Error::ForeignGpu);
    }
    if p.gpfifo_va != vm.gpu_va(Role::Gpfifo).map_err(Error::Vm)? || p.gpfifo_entries > 512 {
        return Err(Error::Argument);
    }
    let mut image = [0u8; 0x228];
    vm.read_instance(0, &mut image).map_err(Error::Vm)?;
    let mut services = Services {
        vm,
        policy,
        memory_error: None,
        attempted: false,
    };
    let result = fifo::initialize_ramfc(&mut image, p, &mut services);
    if let Err(policy) = result {
        // The original mutates its actual instance before policy/lookup errors.
        // Preserve these concrete partial bytes; a failed transaction marks the
        // actual VM Failed and both error causes remain observable.
        if !services.attempted {
            services.memory_error = commit_image(services.vm, &image).err();
        }
        return Err(match services.memory_error {
            Some(memory) => Error::Partial { policy, memory },
            None => Error::Policy(policy),
        });
    }
    if let Some(memory) = services.memory_error {
        return Err(Error::Vm(memory));
    }
    result.map_err(Error::Policy)
}
/// Original019368→027749: apply the actual same-GPU USERD descriptor after
/// RAMFC initialization. Runlist USERD fields do not replace these two words.
pub fn bind_userd(vm: &mut SmallVm, gpu: &GpuLease, memory: &FifoMemory) -> Result<(), Error> {
    if !vm.matches_gpu(gpu) || !memory.matches_gpu(gpu) {
        return Err(Error::ForeignGpu);
    }
    let address = memory.userd_address().map_err(|_| Error::Argument)?;
    let words = fifo::userd_words(address, nv_rs_core::mmu::ramin::Aperture::SystemCoherent)
        .map_err(Error::Policy)?;
    vm.commit_ramfc(&[
        Word {
            offset: 8,
            value: words[0],
        },
        Word {
            offset: 12,
            value: words[1],
        },
    ])
    .map_err(Error::Vm)
}
