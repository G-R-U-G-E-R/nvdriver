//! GV100 instance-block PDB fields. Exact580 GP100 base and GV100 subcontext
//! formats; byte writes here only initialize unpublished CPU-owned memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Alignment,
    Subcontext,
    MissingBaseRoot,
    MissingBaseVaspace,
    BufferTooSmall,
    Pasid,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    SystemCoherent,
    SystemNoncoherent,
}
impl Aperture {
    const fn bits(self) -> u32 {
        match self {
            Self::Video => 0,
            Self::SystemCoherent => 2,
            Self::SystemNoncoherent => 3,
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RootDescriptor {
    pub dma_address: u64,
    pub aperture: Aperture,
    pub volatile: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    Base,
    Subcontext(u8),
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseFeatures {
    pub version2: bool,
    pub big_page_64k: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub offset: u32,
    pub value: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdbWords {
    pub high: Word,
    pub low: Word,
}
/// _GV100 delegates the base case to _GP100, including base format/page-size
/// flags. Subcontexts always force version2 and 64K. NULL is allowed only for
/// subcontext teardown, where both words become TARGET_INVALID (1).
pub fn encode_pdb(
    root: Option<RootDescriptor>,
    target: Target,
    replayable: bool,
    base: BaseFeatures,
) -> Result<PdbWords, Error> {
    let (low_offset, high_offset, version2, big64) = match target {
        Target::Base => (512, 516, base.version2, base.big_page_64k),
        Target::Subcontext(id) if id < 64 => (
            672 + u32::from(id) * 16,
            676 + u32::from(id) * 16,
            true,
            true,
        ),
        _ => return Err(Error::Subcontext),
    };
    let (low, high) = if let Some(root) = root {
        if root.dma_address & 4095 != 0 {
            return Err(Error::Alignment);
        }
        let low = (root.dma_address as u32 & 0xfffff000)
            | root.aperture.bits()
            | (u32::from(root.volatile) * 4)
            | if replayable { 0x30 } else { 0 }
            | (u32::from(version2) * 0x400)
            | (u32::from(big64) * 0x800);
        (low, (root.dma_address >> 32) as u32)
    } else if target == Target::Base {
        return Err(Error::MissingBaseRoot);
    } else {
        (1, 1)
    };
    Ok(PdbWords {
        high: Word {
            offset: high_offset,
            value: high,
        },
        low: Word {
            offset: low_offset,
            value: low,
        },
    })
}
impl PdbWords {
    /// Preserve the original kgmmuInstBlkInit write order: high then low. Does
    /// not synchronize a scheduled channel, publish DMA, invalidate TLB or flush.
    pub fn apply_unpublished(self, bytes: &mut [u8]) -> Result<(), Error> {
        let hi = self.high.offset as usize;
        let lo = self.low.offset as usize;
        if hi.checked_add(4).is_none_or(|end| end > bytes.len())
            || lo.checked_add(4).is_none_or(|end| end > bytes.len())
        {
            return Err(Error::BufferTooSmall);
        }
        crate::le::idx::put_u32(bytes, hi, self.high.value);
        crate::le::idx::put_u32(bytes, lo, self.low.value);
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtsDescriptor {
    pub enabled: bool,
    pub pasid: u32,
}
/// Direct GV100 ATS HAL field encoding, including NULL subcontext teardown.
/// PASID lookup readiness/errors must be resolved before constructing the input.
pub fn encode_ats_field(vaspace: Option<AtsDescriptor>, target: Target) -> Result<Word, Error> {
    let offset = match target {
        Target::Base => 540,
        Target::Subcontext(id) if id < 64 => 680 + u32::from(id) * 16,
        _ => return Err(Error::Subcontext),
    };
    let value = match vaspace {
        Some(ats) => {
            if ats.pasid >= 1 << 20 {
                return Err(Error::Pasid);
            }
            u32::from(ats.enabled) << 31 | ats.pasid
        }
        None if target == Target::Base => return Err(Error::MissingBaseVaspace),
        None => 0,
    };
    Ok(Word { offset, value })
}
/// Both VASpace ATS enablement and a provisioned PASID are required. None
/// represents the original NOT_READY PASID path, which leaves ATS untouched.
pub fn encode_ats(vaspace_ats: bool, pasid: Option<u32>) -> Result<Option<Word>, Error> {
    if !vaspace_ats {
        return Ok(None);
    }
    let Some(pasid) = pasid else { return Ok(None) };
    if pasid >= 1 << 20 {
        return Err(Error::Pasid);
    }
    encode_ats_field(
        Some(AtsDescriptor {
            enabled: true,
            pasid,
        }),
        Target::Base,
    )
    .map(Some)
}
#[cfg(test)]
mod tests {
    use super::*;
    mod oracle {
        include!("ramin_oracle_vectors.rs");
    }
    #[test]
    fn original_c_pdb_hal_vectors() {
        for &(
            dma_address,
            aperture,
            volatile,
            replayable,
            version2,
            big_page_64k,
            target,
            low_offset,
            low_value,
            high_offset,
            high_value,
        ) in oracle::VECTORS
        {
            let aperture = match aperture {
                0 => Aperture::Video,
                2 => Aperture::SystemCoherent,
                _ => Aperture::SystemNoncoherent,
            };
            let target = if target == u32::MAX {
                Target::Base
            } else {
                Target::Subcontext(target as u8)
            };
            let words = encode_pdb(
                Some(RootDescriptor {
                    dma_address,
                    aperture,
                    volatile,
                }),
                target,
                replayable,
                BaseFeatures {
                    version2,
                    big_page_64k,
                },
            )
            .unwrap();
            assert_eq!(
                words,
                PdbWords {
                    low: Word {
                        offset: low_offset,
                        value: low_value
                    },
                    high: Word {
                        offset: high_offset,
                        value: high_value
                    }
                }
            );
        }
    }
    const FEATURES: BaseFeatures = BaseFeatures {
        version2: true,
        big_page_64k: true,
    };
    #[test]
    fn exact_base_and_subcontext_offsets_and_control_bits() {
        let root = Some(RootDescriptor {
            dma_address: 0x12345678000,
            aperture: Aperture::SystemCoherent,
            volatile: true,
        });
        assert_eq!(
            encode_pdb(root, Target::Base, true, FEATURES),
            Ok(PdbWords {
                high: Word {
                    offset: 516,
                    value: 0x123
                },
                low: Word {
                    offset: 512,
                    value: 0x45678c36
                }
            })
        );
        let words = encode_pdb(
            root,
            Target::Subcontext(63),
            true,
            BaseFeatures {
                version2: false,
                big_page_64k: false,
            },
        )
        .unwrap();
        assert_eq!(words.low.offset, 1680);
        assert_eq!(words.high.offset, 1684);
        assert_eq!(words.low.value, 0x45678c36);
        let mut bytes = [0x99; 2048];
        words.apply_unpublished(&mut bytes).unwrap();
        assert_eq!(&bytes[1680..1684], &0x45678c36u32.to_le_bytes());
        assert_eq!(bytes[1679], 0x99);
        assert_eq!(bytes[1688], 0x99);
    }
    #[test]
    fn ats_hal_subcontexts_disable_on_null_and_keep_disabled_pasid() {
        assert_eq!(
            encode_ats_field(None, Target::Base),
            Err(Error::MissingBaseVaspace)
        );
        assert_eq!(
            encode_ats_field(None, Target::Subcontext(63)),
            Ok(Word {
                offset: 1688,
                value: 0
            })
        );
        assert_eq!(
            encode_ats_field(
                Some(AtsDescriptor {
                    enabled: false,
                    pasid: 19
                }),
                Target::Subcontext(0)
            ),
            Ok(Word {
                offset: 680,
                value: 19
            })
        );
        assert_eq!(
            encode_ats_field(
                Some(AtsDescriptor {
                    enabled: true,
                    pasid: 0xfffff
                }),
                Target::Subcontext(0)
            ),
            Ok(Word {
                offset: 680,
                value: 0x800fffff
            })
        );
    }
    #[test]
    fn teardown_bounds_and_ats_do_not_manufacture_valid_roots() {
        assert_eq!(
            encode_pdb(None, Target::Base, false, FEATURES),
            Err(Error::MissingBaseRoot)
        );
        let invalid = encode_pdb(None, Target::Subcontext(0), false, FEATURES).unwrap();
        assert_eq!((invalid.low.value, invalid.high.value), (1, 1));
        assert_eq!(
            encode_pdb(None, Target::Subcontext(64), false, FEATURES),
            Err(Error::Subcontext)
        );
        let mut bytes = [0x99; 675];
        let old = bytes;
        assert_eq!(
            invalid.apply_unpublished(&mut bytes),
            Err(Error::BufferTooSmall)
        );
        assert_eq!(bytes, old);
        assert_eq!(encode_ats(true, None), Ok(None));
        assert_eq!(encode_ats(false, Some(7)), Ok(None));
        assert_eq!(encode_ats(true, Some(1 << 20)), Err(Error::Pasid));
        assert_eq!(
            encode_ats(true, Some(7)),
            Ok(Some(Word {
                offset: 540,
                value: 0x80000007
            }))
        );
    }
}
