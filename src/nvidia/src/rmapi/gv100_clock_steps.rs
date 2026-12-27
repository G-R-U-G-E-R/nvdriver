//! Clock steps of GV100, Tesla P100, and Tesla P40/P4 for control `0x2080901a` (580.178.04
//! `_nv057526rm`, 2052 bytes).
//! `libnvidia-ml` makes the list of `nvidia-smi -q -d SUPPORTED_CLOCKS` from it and cuts it to
//! the range of P0.
//!
//! Byte 0 is the position of the clock domain in `0x20809019`. The reply has the number of steps
//! at 2 (u16) and the steps from 4 (u32, MHz, ascending).
use super::nvml_ctrl::{TeslaDomainSteps, VbiosP0Clocks, VbiosTeslaClocks};
use super::status;
use crate::gpu::gv100_p0_boost::ndiv_to_1x_mhz;
use crate::le::idx::{put_u16, put_u32};
use nv_rs_abi::NvStatus;

const BYTES: usize = 2052;
/// GPC maximum of the VBIOS clock programs (stock divergence SD-158).
const GPC_MAX_MHZ: u16 = 1912;
/// The first step that `_nv020628rm` gives.
const FIRST_NDIV: u16 = 2;

/// Answers for the board whose VBIOS clocks are `clocks`. An error leaves `params` as it is.
pub(super) fn reply(clocks: Option<VbiosP0Clocks>, params: &mut [u8]) -> NvStatus {
    if params.len() < BYTES {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(clocks) = clocks else {
        return status::NOT_SUPPORTED;
    };
    match params[0] {
        0 => put_steps(params, grid(100)), // GPC
        1 => put_steps(params, grid(95)),  // XBAR
        2 if clocks.p0_mclk_khz >= 1000 => put_steps(params, [clocks.p0_mclk_khz / 1000]),
        3 => put_steps(params, grid(93)), // SYS
        4 => put_steps(params, [540]),
        5 => put_steps(params, grid(90)), // NVD
        7 => put_steps(params, [810, 1080, 1325]),
        // No memory clock was read, or a domain without steps (`_nv012518rm`). Only a Titan V has
        // steps at 8, which are not answered (stock divergence SD-158).
        2 | 6 | 8 | 9 => status::NOT_SUPPORTED,
        _ => status::INVALID_ARGUMENT,
    }
}

/// The last GPC2CLK step that stock 580.178.04 gave on two Tesla P100 PCIe 16 GB (10de:15f8).
const P100_GPC2_MAX_MHZ: u32 = 3822;

/// Answers for the Tesla P100 PCIe 16 GB as stock did: GPC2CLK, twice the GPC clock, in steps of
/// 405/16 MHz that are cut to whole MHz. Nobody recorded the other domains, so they get
/// `NOT_SUPPORTED` (stock divergence SD-158). An error leaves `params` as it is.
pub(super) fn reply_p100(params: &mut [u8]) -> NvStatus {
    if params.len() < BYTES {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] != 0 {
        return status::NOT_SUPPORTED;
    }
    put_steps(params, nafll_2x_steps(P100_GPC2_MAX_MHZ))
}

/// Answers for Tesla P40/P4 from VBIOS Clock Programming Table 1.0 (`_nv057526rm` ->
/// `_nv012515rm` -> `_nv020730rm`). Fixed domains return `NOT_SUPPORTED`; out-of-range
/// indices return `INVALID_ARGUMENT`. An error leaves `params` as it is.
#[inline(never)]
pub(super) fn reply_tesla(clocks: &VbiosTeslaClocks, params: &mut [u8]) -> NvStatus {
    if params.len() < BYTES {
        return status::INVALID_PARAM_STRUCT;
    }
    let Some(steps) = clocks.clock_steps.get(usize::from(params[0])) else {
        return status::INVALID_ARGUMENT;
    };
    match steps.kind {
        TeslaDomainSteps::KIND_NAFLL_2X => {
            put_steps(params, nafll_2x_steps(u32::from(steps.value(0))))
        }
        TeslaDomainSteps::KIND_DISCRETE => put_steps(
            params,
            (0..usize::from(steps.len)).map(|i| u32::from(steps.value(i))),
        ),
        _ => status::NOT_SUPPORTED,
    }
}

/// 2x NAFLL clock steps (`_nv014138rm`): `ndiv * 405 / 16` for `ndiv >= 2` up to `max_mhz`.
fn nafll_2x_steps(max_mhz: u32) -> impl Iterator<Item = u32> {
    (u32::from(FIRST_NDIV)..)
        .map(|ndiv| ndiv * 405 / 16)
        .take_while(move |&mhz| mhz <= max_mhz)
}

/// The steps of a domain that runs at up to `percent` of the GPC clock (`_nv012735rm`).
fn grid(percent: u16) -> impl Iterator<Item = u32> {
    let max = u32::from(GPC_MAX_MHZ) * u32::from(percent) / 100;
    (FIRST_NDIV..)
        .map(|ndiv| u32::from(ndiv_to_1x_mhz(ndiv)))
        .take_while(move |&mhz| mhz <= max)
}

fn put_steps(params: &mut [u8], steps: impl IntoIterator<Item = u32>) -> NvStatus {
    let mut count = 0;
    for (at, mhz) in (4..BYTES).step_by(4).zip(steps) {
        put_u32(params, at, mhz);
        count += 1;
    }
    put_u16(params, 2, count);
    status::OK
}
