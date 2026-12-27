//! Original006535/003332/037840 root register-aperture construction for the
//! selected normal-PCI registerAccessConstruct path. CPU ownership/metadata only;
//! every physical register operation still requires the real checked backend.
use core::num::{NonZeroU32, NonZeroU64};
use nv_rs_abi::NvStatus;
pub struct Aperture {
    base: NonZeroU64,
    bytes: [u8; 0x88],
}
/// Validated image plan writes every byte into final CPU storage; no aggregate
/// return or large temporary is needed by the kernel owner.
pub struct PrimaryImage {
    base: NonZeroU64,
    gpu: NonZeroU64,
    mapping: NonZeroU64,
    length: NonZeroU32,
}
impl PrimaryImage {
    pub fn new(
        base: NonZeroU64,
        gpu: NonZeroU64,
        mapping: NonZeroU64,
        length: NonZeroU32,
    ) -> Result<Self, NvStatus> {
        base.get().checked_add(0x88).ok_or(NvStatus(0x40))?;
        Ok(Self {
            base,
            gpu,
            mapping,
            length,
        })
    }
    pub fn write(&self, mut word: impl FnMut(usize, u64)) {
        for offset in (0..0x88).step_by(8) {
            let value = match offset {
                0 => 0x05ec6da0,
                8 => 0x05ec6db8,
                0x10 => self.base.get() + 8,
                0x38 => 0x05ec6dd0,
                0x40 => self.base.get() + 0x38,
                0x48 => self.base.get() + 8,
                0x50 => self.base.get() + 0x38,
                0x58 => self.base.get(),
                0x60 => self.gpu.get(),
                0x70 => self.mapping.get(),
                0x80 => u64::from(self.length.get()),
                _ => 0,
            };
            word(offset, value);
        }
    }
}
impl Aperture {
    pub fn primary(
        base: NonZeroU64,
        gpu: NonZeroU64,
        mapping: NonZeroU64,
        length: NonZeroU32,
    ) -> Result<Self, NvStatus> {
        base.get().checked_add(0x88).ok_or(NvStatus(0x40))?;
        let mut object = Self {
            base,
            bytes: [0; 0x88],
        };
        for (offset, value) in [
            (0, 0x05ec6da0),
            (8, 0x05ec6db8),
            (0x10, base.get() + 8),
            (0x38, 0x05ec6dd0),
            (0x40, base.get() + 0x38),
            (0x48, base.get() + 8),
            (0x50, base.get() + 0x38),
            (0x58, base.get()),
            (0x60, gpu.get()),
            (0x70, mapping.get()),
        ] {
            crate::le::idx::put_u64(&mut object.bytes, offset, value);
        }
        crate::le::idx::put_u32(&mut object.bytes, 0x80, length.get());
        Ok(object)
    }
    pub fn logical_base(&self) -> NonZeroU64 {
        self.base
    }
    pub fn image(&self) -> &[u8; 0x88] {
        &self.bytes
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    include!("register_aperture_original.rs");
    #[test]
    fn actual_original_complete_register_aperture_constructor_matches() {
        let object = Aperture::primary(
            NonZeroU64::new(0x24090000).unwrap(),
            NonZeroU64::new(0x24000000).unwrap(),
            NonZeroU64::new(0x24000e30).unwrap(),
            NonZeroU32::new(0x200000).unwrap(),
        )
        .unwrap();
        assert_eq!(object.image(), &ORIGINAL_APERTURE);
        let plan = PrimaryImage::new(
            NonZeroU64::new(0x24090000).unwrap(),
            NonZeroU64::new(0x24000000).unwrap(),
            NonZeroU64::new(0x24000e30).unwrap(),
            NonZeroU32::new(0x200000).unwrap(),
        )
        .unwrap();
        let mut direct = [0xa5; 0x88];
        plan.write(|offset, value| {
            direct[offset..offset + 8].copy_from_slice(&value.to_le_bytes())
        });
        assert_eq!(direct, ORIGINAL_APERTURE);
    }
}
