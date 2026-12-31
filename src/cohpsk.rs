// SPDX-License-Identifier: LGPL-2.1-or-later
// Translation of the FreeDV 700C COHPSK modem from Codec 2
// (<https://github.com/drowe67/codec2>), licensed LGPL-2.1-or-later.
// See THIRD_PARTY_NOTICES.md and LICENSE.LGPL-2.1.

//! FreeDV 700C coherent PSK OFDM modem (COHPSK).
//!
//! This is a self-contained Rust port of the COHPSK modem used by FreeDV
//! 700C (David Rowe's `codec2` implementation, LGPL-2.1).  The modem uses
//! seven carriers with two-fold frequency diversity (14 physical carriers),
//! six symbol rows per 56-bit frame (two pilot rows and four data rows, QPSK)
//! at a 75 Hz symbol rate, 100x oversampling and a 7500 Hz sample rate.
//! Each nominal frame is 600 complex baseband samples (up to 625 when the
//! symbol timing is late).
//!
//! The receive path mirrors `cohpsk_demod`: a four-frame history is searched
//! for pilot correlation to acquire frame sync and carrier frequency offset;
//! after acquisition, symbol-rate frequency tracking, pilot interpolation
//! (linear regression over the four pilot readings around each frame) and
//! diversity combining produce 56 soft bits per frame.  A soft bit is negative
//! for a hard decision of `1` (`bit = soft < 0.0`), matching FreeDV.
//!
//! Notes on the port:
//! * Pure Rust, no external crates.  Only the small DFT used by the timing
//!   estimator is needed; no FFT is used by the COHPSK receive path.
//! * The pilot, root-Nyquist filter and test-bit tables are generated data
//!   constants from the reference (`pilots_coh.h`, `rn_coh.h`,
//!   `test_bits_coh.h`).  The algorithm is a translation of the reference
//!   behaviour, not a verbatim copy; see the licensing note in the module
//!   report.  The reference headers identify codec2 as LGPL-2.1.
//! * A `CohpskDemod::push` call accepts arbitrary-sized chunks (commonly
//!   600-sample frames, at most 625 samples per internal demod step) and
//!   buffers until the internal variable frame size is available.  Each
//!   completed demod step yields one `(56 soft bits, sync_good)` result;
//!   when `sync_good` is false the soft bits are all zero, matching the
//!   reference where `rx_bits` is only defined while synced or acquiring.

use std::f32::consts::PI;

/// Bits per COHPSK frame.
pub const COHPSK_BITS_PER_FRAME: usize = 56;
/// Number of coded carriers (diversity branch count is 2).
pub const COHPSK_NC: usize = 7;
/// Frequency diversity factor (original + one copy).
pub const COHPSK_ND: usize = 2;
/// Nominal number of baseband samples per frame at `COHPSK_FS`.
pub const COHPSK_NOM_SAMPLES_PER_FRAME: usize = 600;
/// Maximum number of baseband samples per frame at `COHPSK_FS`.
pub const COHPSK_MAX_SAMPLES_PER_FRAME: usize = 625;
/// Sample rate of the COHPSK baseband signal (Hz).
pub const COHPSK_FS: f32 = 7500.0;
/// Symbol rate of each carrier (Hz).
pub const COHPSK_RS: f32 = 75.0;
/// Hard clip threshold used by the FreeDV transmit path.
pub const COHPSK_CLIP: f32 = 6.5;
/// Suggested 16-bit scaling used by FreeDV.
pub const COHPSK_SCALE: f32 = 975.0;
/// Number of known test bits (10 frames).
pub const TEST_BITS_COH_LEN: usize = 560;

const NSYMROW: usize = 4; // data symbols per carrier between pilots
const NS: usize = 4;
const _: () = assert!(NS == NSYMROW);
const NPILOTSFRAME: usize = 2;
const NSYMROWPILOT: usize = 6; // pilot rows + data rows per frame
const NCAR: usize = COHPSK_NC * COHPSK_ND; // 14 physical carriers
const NSW: usize = 4; // sync window frames
const M: usize = 100; // oversampling rate per symbol
const NSYM: usize = 6; // tx/rx filter length in symbols
const NFILTER: usize = NSYM * M; // 600
const NT: usize = 5; // symbols used for timing estimation
const P: usize = 4; // timing estimator oversampling
const NCT_SYMB_BUF: usize = 2 * NSYMROWPILOT + 2; // 14
const FDMDV_FCENTRE: f32 = 1500.0;
const TAU: f32 = 2.0 * PI;
const SAMPLING_POINTS: [usize; NPILOTSFRAME + 2] = [0, 1, 6, 7];

const PILOTS_COH: [[f32; COHPSK_NC]; NPILOTSFRAME] = [
    [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0],
    [-1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0],
];

/// Root-Nyquist filter coefficients (`gt_alpha5_root_coh`, 600 taps).
const GT_ALPHA5_ROOT_COH: [f32; NFILTER] = [
    4.05576e-05,
    2.58255e-05,
    1.58964e-05,
    5.78773e-06,
    -3.71244e-06,
    -1.33229e-05,
    -2.2664e-05,
    -3.20611e-05,
    -4.12734e-05,
    -5.04935e-05,
    -5.9545e-05,
    -6.85565e-05,
    -7.73902e-05,
    -8.6137e-05,
    -9.46835e-05,
    -0.000103097,
    -0.000111281,
    -0.000119289,
    -0.000127034,
    -0.000134559,
    -0.000141789,
    -0.000148756,
    -0.000155393,
    -0.000161723,
    -0.000167689,
    -0.000173315,
    -0.00017854,
    -0.000183382,
    -0.000187794,
    -0.000191793,
    -0.000195333,
    -0.000198429,
    -0.000201038,
    -0.000203173,
    -0.000204797,
    -0.000205922,
    -0.000206515,
    -0.00020659,
    -0.000206117,
    -0.000205109,
    -0.000203541,
    -0.000201427,
    -0.000198743,
    -0.000195505,
    -0.000191693,
    -0.000187324,
    -0.000182382,
    -0.000176885,
    -0.000170822,
    -0.00016421,
    -0.000157041,
    -0.000149335,
    -0.000141089,
    -0.000132323,
    -0.000123038,
    -0.000113258,
    -0.000102985,
    -9.22439e-05,
    -8.10442e-05,
    -6.94109e-05,
    -5.73536e-05,
    -4.49012e-05,
    -3.20661e-05,
    -1.88794e-05,
    -5.35615e-06,
    8.47105e-06,
    2.25833e-05,
    3.69472e-05,
    5.15418e-05,
    6.63317e-05,
    8.12934e-05,
    9.63895e-05,
    0.000111594,
    0.000126869,
    0.000142183,
    0.000157497,
    0.000172781,
    0.000187996,
    0.000203111,
    0.000218088,
    0.000232892,
    0.000247474,
    0.000261806,
    0.000275847,
    0.000289559,
    0.000302903,
    0.000315839,
    0.00032833,
    0.000340339,
    0.000351824,
    0.000362751,
    0.00037308,
    0.000382774,
    0.000391795,
    0.000400108,
    0.000407675,
    0.000414464,
    0.000420437,
    0.000425565,
    0.000429812,
    0.000433151,
    0.000435544,
    0.000436975,
    0.000437401,
    0.000436865,
    0.000435237,
    0.00043246,
    0.000428592,
    0.000423608,
    0.000417497,
    0.00041024,
    0.000401823,
    0.000392231,
    0.000381449,
    0.000369471,
    0.000356284,
    0.000341885,
    0.000326267,
    0.00030943,
    0.000291373,
    0.000272099,
    0.000251612,
    0.000229921,
    0.000207034,
    0.000182964,
    0.000157726,
    0.000131338,
    0.000103821,
    7.51956e-05,
    4.54842e-05,
    1.4721e-05,
    -1.7067e-05,
    -4.98479e-05,
    -8.35883e-05,
    -0.000118248,
    -0.00015379,
    -0.000190167,
    -0.000227336,
    -0.000265248,
    -0.000303856,
    -0.000343104,
    -0.000382942,
    -0.00042331,
    -0.000464152,
    -0.000505403,
    -0.000547003,
    -0.000588883,
    -0.000630979,
    -0.000673218,
    -0.000715533,
    -0.000757849,
    -0.000800092,
    -0.000842187,
    -0.000884054,
    -0.000925613,
    -0.000966788,
    -0.00100749,
    -0.00104765,
    -0.00108717,
    -0.00112597,
    -0.00116397,
    -0.00120108,
    -0.0012372,
    -0.00127227,
    -0.00130617,
    -0.00133884,
    -0.00137017,
    -0.00140008,
    -0.00142848,
    -0.00145528,
    -0.0014804,
    -0.00150374,
    -0.00152522,
    -0.00154475,
    -0.00156225,
    -0.00157763,
    -0.00159081,
    -0.00160171,
    -0.00161024,
    -0.00161633,
    -0.0016199,
    -0.00162088,
    -0.00161917,
    -0.00161472,
    -0.00160744,
    -0.00159729,
    -0.00158419,
    -0.00156807,
    -0.00154888,
    -0.00152655,
    -0.00150103,
    -0.00147227,
    -0.00144021,
    -0.00140482,
    -0.00136604,
    -0.00132384,
    -0.00127818,
    -0.00122903,
    -0.00117635,
    -0.00112013,
    -0.00106033,
    -0.000996946,
    -0.000929956,
    -0.000859348,
    -0.000785117,
    -0.000707261,
    -0.000625779,
    -0.00054068,
    -0.000451952,
    -0.000359651,
    -0.000263788,
    -0.00016436,
    -6.13947e-05,
    4.5076e-05,
    0.000155016,
    0.000268384,
    0.000385134,
    0.000505217,
    0.000628582,
    0.000755171,
    0.000884923,
    0.00101777,
    0.00115366,
    0.00129249,
    0.00143421,
    0.00157873,
    0.00172596,
    0.00187583,
    0.00202822,
    0.00218306,
    0.00234023,
    0.00249965,
    0.00266119,
    0.00282475,
    0.00299023,
    0.00315749,
    0.00332643,
    0.00349691,
    0.00366882,
    0.00384202,
    0.00401639,
    0.0041918,
    0.0043681,
    0.00454516,
    0.00472285,
    0.00490101,
    0.00507951,
    0.00525821,
    0.00543695,
    0.0056156,
    0.005794,
    0.00597201,
    0.00614947,
    0.00632623,
    0.00650216,
    0.00667708,
    0.00685086,
    0.00702335,
    0.00719439,
    0.00736383,
    0.00753153,
    0.00769734,
    0.00786111,
    0.00802269,
    0.00818194,
    0.00833872,
    0.00849289,
    0.0086443,
    0.00879283,
    0.00893832,
    0.00908066,
    0.00921971,
    0.00935534,
    0.00948743,
    0.00961585,
    0.00974049,
    0.00986123,
    0.00997795,
    0.0100905,
    0.0101989,
    0.0103029,
    0.0104025,
    0.0104976,
    0.0105881,
    0.0106738,
    0.0107548,
    0.010831,
    0.0109022,
    0.0109684,
    0.0110295,
    0.0110855,
    0.0111364,
    0.011182,
    0.0112224,
    0.0112575,
    0.0112872,
    0.0113115,
    0.0113305,
    0.0113441,
    0.0113522,
    0.0113549,
    0.0113522,
    0.0113441,
    0.0113305,
    0.0113115,
    0.0112872,
    0.0112575,
    0.0112224,
    0.011182,
    0.0111364,
    0.0110855,
    0.0110295,
    0.0109684,
    0.0109022,
    0.010831,
    0.0107548,
    0.0106738,
    0.0105881,
    0.0104976,
    0.0104025,
    0.0103029,
    0.0101989,
    0.0100905,
    0.00997795,
    0.00986123,
    0.00974049,
    0.00961585,
    0.00948743,
    0.00935534,
    0.00921971,
    0.00908066,
    0.00893832,
    0.00879283,
    0.0086443,
    0.00849289,
    0.00833872,
    0.00818194,
    0.00802269,
    0.00786111,
    0.00769734,
    0.00753153,
    0.00736383,
    0.00719439,
    0.00702335,
    0.00685086,
    0.00667708,
    0.00650216,
    0.00632623,
    0.00614947,
    0.00597201,
    0.005794,
    0.0056156,
    0.00543695,
    0.00525821,
    0.00507951,
    0.00490101,
    0.00472285,
    0.00454516,
    0.0043681,
    0.0041918,
    0.00401639,
    0.00384202,
    0.00366882,
    0.00349691,
    0.00332643,
    0.00315749,
    0.00299023,
    0.00282475,
    0.00266119,
    0.00249965,
    0.00234023,
    0.00218306,
    0.00202822,
    0.00187583,
    0.00172596,
    0.00157873,
    0.00143421,
    0.00129249,
    0.00115366,
    0.00101777,
    0.000884923,
    0.000755171,
    0.000628582,
    0.000505217,
    0.000385134,
    0.000268384,
    0.000155016,
    4.5076e-05,
    -6.13947e-05,
    -0.00016436,
    -0.000263788,
    -0.000359651,
    -0.000451952,
    -0.00054068,
    -0.000625779,
    -0.000707261,
    -0.000785117,
    -0.000859348,
    -0.000929956,
    -0.000996946,
    -0.00106033,
    -0.00112013,
    -0.00117635,
    -0.00122903,
    -0.00127818,
    -0.00132384,
    -0.00136604,
    -0.00140482,
    -0.00144021,
    -0.00147227,
    -0.00150103,
    -0.00152655,
    -0.00154888,
    -0.00156807,
    -0.00158419,
    -0.00159729,
    -0.00160744,
    -0.00161472,
    -0.00161917,
    -0.00162088,
    -0.0016199,
    -0.00161633,
    -0.00161024,
    -0.00160171,
    -0.00159081,
    -0.00157763,
    -0.00156225,
    -0.00154475,
    -0.00152522,
    -0.00150374,
    -0.0014804,
    -0.00145528,
    -0.00142848,
    -0.00140008,
    -0.00137017,
    -0.00133884,
    -0.00130617,
    -0.00127227,
    -0.0012372,
    -0.00120108,
    -0.00116397,
    -0.00112597,
    -0.00108717,
    -0.00104765,
    -0.00100749,
    -0.000966788,
    -0.000925613,
    -0.000884054,
    -0.000842187,
    -0.000800092,
    -0.000757849,
    -0.000715533,
    -0.000673218,
    -0.000630979,
    -0.000588883,
    -0.000547003,
    -0.000505403,
    -0.000464152,
    -0.00042331,
    -0.000382942,
    -0.000343104,
    -0.000303856,
    -0.000265248,
    -0.000227336,
    -0.000190167,
    -0.00015379,
    -0.000118248,
    -8.35883e-05,
    -4.98479e-05,
    -1.7067e-05,
    1.4721e-05,
    4.54842e-05,
    7.51956e-05,
    0.000103821,
    0.000131338,
    0.000157726,
    0.000182964,
    0.000207034,
    0.000229921,
    0.000251612,
    0.000272099,
    0.000291373,
    0.00030943,
    0.000326267,
    0.000341885,
    0.000356284,
    0.000369471,
    0.000381449,
    0.000392231,
    0.000401823,
    0.00041024,
    0.000417497,
    0.000423608,
    0.000428592,
    0.00043246,
    0.000435237,
    0.000436865,
    0.000437401,
    0.000436975,
    0.000435544,
    0.000433151,
    0.000429812,
    0.000425565,
    0.000420437,
    0.000414464,
    0.000407675,
    0.000400108,
    0.000391795,
    0.000382774,
    0.00037308,
    0.000362751,
    0.000351824,
    0.000340339,
    0.00032833,
    0.000315839,
    0.000302903,
    0.000289559,
    0.000275847,
    0.000261806,
    0.000247474,
    0.000232892,
    0.000218088,
    0.000203111,
    0.000187996,
    0.000172781,
    0.000157497,
    0.000142183,
    0.000126869,
    0.000111594,
    9.63895e-05,
    8.12934e-05,
    6.63317e-05,
    5.15418e-05,
    3.69472e-05,
    2.25833e-05,
    8.47105e-06,
    -5.35615e-06,
    -1.88794e-05,
    -3.20661e-05,
    -4.49012e-05,
    -5.73536e-05,
    -6.94109e-05,
    -8.10442e-05,
    -9.22439e-05,
    -0.000102985,
    -0.000113258,
    -0.000123038,
    -0.000132323,
    -0.000141089,
    -0.000149335,
    -0.000157041,
    -0.00016421,
    -0.000170822,
    -0.000176885,
    -0.000182382,
    -0.000187324,
    -0.000191693,
    -0.000195505,
    -0.000198743,
    -0.000201427,
    -0.000203541,
    -0.000205109,
    -0.000206117,
    -0.00020659,
    -0.000206515,
    -0.000205922,
    -0.000204797,
    -0.000203173,
    -0.000201038,
    -0.000198429,
    -0.000195333,
    -0.000191793,
    -0.000187794,
    -0.000183382,
    -0.00017854,
    -0.000173315,
    -0.000167689,
    -0.000161723,
    -0.000155393,
    -0.000148756,
    -0.000141789,
    -0.000134559,
    -0.000127034,
    -0.000119289,
    -0.000111281,
    -0.000103097,
    -9.46835e-05,
    -8.6137e-05,
    -7.73902e-05,
    -6.85565e-05,
    -5.9545e-05,
    -5.04935e-05,
    -4.12734e-05,
    -3.20611e-05,
    -2.2664e-05,
    -1.33229e-05,
    -3.71244e-06,
    5.78773e-06,
    1.58964e-05,
    2.58255e-05,
];

/// Known COHPSK test bits (`test_bits_coh`, 560 bits = 10 frames).
pub const TEST_BITS_COH: [u8; TEST_BITS_COH_LEN] = [
    0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1,
    0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1,
    1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0,
    0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1,
    1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0,
    0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1, 0,
    1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1,
    1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0,
    1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1,
    0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 1,
    1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0,
    0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1,
    1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1,
    1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1,
    1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1,
    0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1,
    1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0,
];

#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
struct C {
    re: f32,
    im: f32,
}

impl C {
    const ZERO: C = C { re: 0.0, im: 0.0 };
    const ONE: C = C { re: 1.0, im: 0.0 };

    #[inline]
    fn new(re: f32, im: f32) -> C {
        C { re, im }
    }

    #[inline]
    fn add(self, o: C) -> C {
        C::new(self.re + o.re, self.im + o.im)
    }

    #[inline]
    fn scale(self, a: f32) -> C {
        C::new(a * self.re, a * self.im)
    }

    #[inline]
    fn mul(self, o: C) -> C {
        C::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    #[inline]
    fn conj(self) -> C {
        C::new(self.re, -self.im)
    }

    #[inline]
    fn abs(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }

    #[inline]
    fn normalize(self) -> C {
        let m = self.abs();
        C::new(self.re / m, self.im / m)
    }
}

/// Linear least-squares fit y = m*x + b for complex y and real x.
fn linreg(x: &[f32], y: &[C]) -> (C, C) {
    let n = x.len();
    let mut sumx = 0.0f32;
    let mut sumx2 = 0.0f32;
    let mut sumxy = C::ZERO;
    let mut sumy = C::ZERO;
    let mut sumy2 = C::ZERO;

    for i in 0..n {
        sumx += x[i];
        sumx2 += x[i] * x[i];
        sumxy = sumxy.add(y[i].scale(x[i]));
        sumy = sumy.add(y[i]);
        sumy2 = sumy2.add(y[i].mul(y[i]));
    }

    let denom = (n as f32) * sumx2 - sumx * sumx;
    if denom == 0.0 {
        (C::ZERO, C::ZERO)
    } else {
        let inv = 1.0 / denom;
        let m = sumxy
            .scale(n as f32)
            .add(sumy.scale(sumx).scale(-1.0))
            .scale(inv);
        let b = sumy
            .scale(sumx2)
            .add(sumxy.scale(sumx).scale(-1.0))
            .scale(inv);
        (m, b)
    }
}

fn carrier_freqs() -> ([C; NCAR], [f32; NCAR]) {
    let fsep = COHPSK_RS * (1.0 + 0.5); // COHPSK_EXCESS_BW = 0.5
    let mut freq = [C::ZERO; NCAR];
    let mut freq_pol = [0.0f32; NCAR];
    for c in 0..NCAR {
        // -(COHPSK_NC*COHPSK_ND)/2 - 0.5 + (c+1)^0.98, with C integer division.
        let freq_hz = fsep
            * (-((COHPSK_NC * COHPSK_ND) as i32) as f32 / 2.0 - 0.5 + ((c + 1) as f32).powf(0.98));
        let result = TAU * freq_hz / COHPSK_FS;
        freq[c] = C::new(result.cos(), result.sin());
        freq_pol[c] = result;
    }
    (freq, freq_pol)
}

fn fbb_rect() -> C {
    let result = TAU * FDMDV_FCENTRE / COHPSK_FS;
    C::new(result.cos(), result.sin())
}

fn update_ct_symb_buf(ct: &mut [[C; NCAR]; NCT_SYMB_BUF], ch_symb: &[[C; NCAR]]) {
    for r in 0..NCT_SYMB_BUF - NSYMROWPILOT {
        for c in 0..NCAR {
            ct[r][c] = ct[r + NSYMROWPILOT][c];
        }
    }
    for i in 0..NSYMROWPILOT {
        for c in 0..NCAR {
            ct[NCT_SYMB_BUF - NSYMROWPILOT + i][c] = ch_symb[i][c];
        }
    }
}

fn corr_with_pilots(st: &CohpskState, t: i32, f_fine: f32) -> (f32, f32) {
    let mut f_fine_rect = [C::ZERO; NPILOTSFRAME + 2];
    for p in 0..NPILOTSFRAME + 2 {
        let result = f_fine * TAU * (SAMPLING_POINTS[p] as f32 + 1.0) / COHPSK_RS;
        f_fine_rect[p] = C::new(result.cos(), result.sin());
    }

    let mut corr = 0.0f32;
    let mut mag = 1e-12f32;
    for c in 0..NCAR {
        let mut acorr = C::ZERO;
        let pc = c % COHPSK_NC;
        for p in 0..NPILOTSFRAME + 2 {
            let idx = (t + SAMPLING_POINTS[p] as i32) as usize;
            let f_corr = f_fine_rect[p].mul(st.ct_symb_buf[idx][c]);
            acorr = acorr.add(f_corr.scale(st.pilot2[p][pc]));
            mag += f_corr.abs();
        }
        corr += acorr.abs();
    }
    (corr, mag)
}

fn frame_sync_fine_freq_est(
    st: &mut CohpskState,
    ch_symb: &[[C; NCAR]],
    sync: i32,
    next_sync: &mut i32,
) {
    update_ct_symb_buf(&mut st.ct_symb_buf, ch_symb);

    if sync == 0 {
        let mut max_corr = 0.0f32;
        let mut max_mag = 1e-12f32;
        let mut f_fine = -20.0f32;
        while f_fine <= 20.0 {
            for t in 0..NSYMROWPILOT {
                let (corr, mag) = corr_with_pilots(st, t as i32, f_fine);
                if corr >= max_corr {
                    max_corr = corr;
                    max_mag = mag;
                    st.ct = t as i32;
                    st.f_fine_est = f_fine;
                }
            }
            f_fine += 0.25;
        }

        let result = st.f_fine_est * TAU / COHPSK_RS;
        st.ff_rect = C::new(result.cos(), -result.sin());
        if max_corr / max_mag > 0.9 {
            st.sync_timer = 0;
            *next_sync = 1;
        } else {
            *next_sync = 0;
        }
        st.ratio = max_corr / max_mag;
    }
}

fn sync_state_machine(st: &mut CohpskState, sync: i32, mut next_sync: i32) -> i32 {
    if sync == 1 {
        let (corr, mag) = corr_with_pilots(st, st.ct, st.f_fine_est);
        st.ratio = corr.abs() / mag;
        if corr.abs() / mag < 0.8 {
            st.sync_timer += 1;
        } else {
            st.sync_timer = 0;
        }
        if st.sync_timer == 10 {
            next_sync = 0;
        }
    }
    next_sync
}

fn qpsk_symbols_to_bits(
    st: &mut CohpskState,
    rx_bits: &mut [f32; COHPSK_BITS_PER_FRAME],
    ct_symb_buf: &[[C; NCAR]; NSYMROWPILOT + 2],
) {
    let x = [0.0f32, 1.0, 6.0, 7.0];
    let spi_4 = PI / 4.0;
    let pi_on_4 = C::new(spi_4.cos(), spi_4.sin());
    let mut rx_symb_linear = [C::ZERO; NSYMROW * NCAR];

    for c in 0..NCAR {
        let mut y = [C::ZERO; NPILOTSFRAME + 2];
        let pc = c % COHPSK_NC;
        for p in 0..NPILOTSFRAME + 2 {
            y[p] = ct_symb_buf[SAMPLING_POINTS[p]][c].scale(st.pilot2[p][pc]);
        }
        let (m, b) = linreg(&x, &y);
        for r in 0..NSYMROW {
            let x1 = (r + NPILOTSFRAME) as f32;
            let yfit = m.scale(x1).add(b);
            st.phi_[r][c] = yfit.im.atan2(yfit.re);
        }

        let mut mag = 0.0f32;
        for p in 0..NPILOTSFRAME + 2 {
            mag += ct_symb_buf[SAMPLING_POINTS[p]][c].abs();
        }
        let amp_ = mag / (NPILOTSFRAME + 2) as f32;
        for r in 0..NSYMROW {
            st.amp_[r][c] = amp_;
        }
    }

    for c in 0..NCAR {
        for r in 0..NSYMROW {
            let phi = st.phi_[r][c];
            let phi_rect = C::new(phi.cos(), -phi.sin());
            let sym = ct_symb_buf[NPILOTSFRAME + r][c].mul(phi_rect);
            st.rx_symb[r][c] = sym;
            rx_symb_linear[c * NSYMROW + r] = sym;
        }
    }

    for c in 0..COHPSK_NC {
        for r in 0..NSYMROW {
            let mut div_symb = st.rx_symb[r][c];
            for d in 1..COHPSK_ND {
                div_symb = div_symb.add(st.rx_symb[r][c + COHPSK_NC * d]);
            }
            let rot = div_symb.mul(pi_on_4);
            let i = c * NSYMROW + r;
            rx_bits[2 * i + 1] = rot.re;
            rx_bits[2 * i] = rot.im;

            let rot_lo = st.rx_symb[r][c].mul(pi_on_4);
            st.rx_bits_lower[2 * i + 1] = rot_lo.re;
            st.rx_bits_lower[2 * i] = rot_lo.im;
            let rot_up = st.rx_symb[r][c + COHPSK_NC].mul(pi_on_4);
            st.rx_bits_upper[2 * i + 1] = rot_up.re;
            st.rx_bits_upper[2 * i] = rot_up.im;
        }
    }

    let mut mag = 0.0f32;
    for i in 0..NSYMROW * NCAR {
        mag += rx_symb_linear[i].abs();
    }
    st.sig_rms = mag / (NSYMROW * NCAR) as f32;

    let mut sum_x = 0.0f32;
    let mut sum_xx = 0.0f32;
    let mut n = 0i32;
    for i in 0..NSYMROW * NCAR {
        let s = rx_symb_linear[i];
        if s.re.abs() > st.sig_rms {
            sum_x += s.im;
            sum_xx += s.im * s.im;
            n += 1;
        }
    }
    let mut noise_var = 0.0f32;
    if n > 1 {
        let nf = n as f32;
        noise_var = (nf * sum_xx - sum_x * sum_x) / (nf * (nf - 1.0));
    }
    st.noise_rms = noise_var.sqrt();
}

fn fdmdv_freq_shift_coh(
    out: &mut [C],
    inp: &[C],
    foff: f32,
    fs: f32,
    foff_phase_rect: &mut C,
    nin: usize,
) {
    let result = TAU * foff / fs;
    let foff_rect = C::new(result.cos(), result.sin());
    for i in 0..nin {
        *foff_phase_rect = foff_phase_rect.mul(foff_rect);
        out[i] = inp[i].mul(*foff_phase_rect);
    }
    *foff_phase_rect = foff_phase_rect.normalize();
}

fn fdm_downconvert_coh(
    rx_baseband: &mut [[C; M + M / P]; NCAR],
    rx_fdm: &[C],
    phase_rx: &mut [C; NCAR],
    freq: &[C; NCAR],
    nin: usize,
) {
    for c in 0..NCAR {
        for i in 0..nin {
            phase_rx[c] = phase_rx[c].mul(freq[c]);
            rx_baseband[c][i] = rx_fdm[i].mul(phase_rx[c].conj());
        }
    }
    for c in 0..NCAR {
        phase_rx[c] = phase_rx[c].normalize();
    }
}

/// Coefficients duplicated per interleaved complex lane for the AVX2 FIR.
fn coh_coef_dup() -> &'static [f32; NFILTER * 2] {
    static DUP: std::sync::OnceLock<[f32; NFILTER * 2]> = std::sync::OnceLock::new();
    DUP.get_or_init(|| {
        let mut out = [0.0f32; NFILTER * 2];
        for (k, &a) in GT_ALPHA5_ROOT_COH.iter().enumerate() {
            out[k * 2] = a;
            out[k * 2 + 1] = a;
        }
        out
    })
}

#[inline]
fn fir_dot_coh_scalar(hist: &[C]) -> C {
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    for (k, &h) in hist.iter().enumerate() {
        let a = GT_ALPHA5_ROOT_COH[k];
        re += a * h.re;
        im += a * h.im;
    }
    C::new(re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fir_dot_coh_avx2(hist: &[C]) -> C {
    use std::arch::x86_64::*;
    debug_assert_eq!(hist.len(), NFILTER);
    let hp = hist.as_ptr() as *const f32;
    let cp = coh_coef_dup().as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut k = 0usize;
    unsafe {
        while k + 8 <= NFILTER {
            let h0 = _mm256_loadu_ps(hp.add(k * 2));
            let c0 = _mm256_loadu_ps(cp.add(k * 2));
            let h1 = _mm256_loadu_ps(hp.add((k + 4) * 2));
            let c1 = _mm256_loadu_ps(cp.add((k + 4) * 2));
            acc0 = _mm256_fmadd_ps(h0, c0, acc0);
            acc1 = _mm256_fmadd_ps(h1, c1, acc1);
            k += 8;
        }
        let acc = _mm256_add_ps(acc0, acc1);
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s = _mm_add_ps(lo, hi);
        let sum = _mm_add_ps(s, _mm_shuffle_ps(s, s, 0x4E));
        let mut re = _mm_cvtss_f32(sum);
        let mut im = _mm_cvtss_f32(_mm_shuffle_ps(sum, sum, 1));
        for j in k..NFILTER {
            let a = GT_ALPHA5_ROOT_COH[j];
            re += a * hist[j].re;
            im += a * hist[j].im;
        }
        C::new(re, im)
    }
}

fn rx_filter_coh(
    rx_filt: &mut [[C; P + 1]; NCAR],
    rx_baseband: &[[C; M + M / P]; NCAR],
    rx_filter_memory: &mut [[C; 2 * NFILTER]; NCAR],
    pos: &mut usize,
    nin: usize,
) {
    let n = M / P; // 25
    let avx2 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let mut i = 0usize;
    let mut j = 0usize;
    while i < nin {
        let mut p = *pos;
        let mut slots = [0usize; M / P];
        for k in 0..n {
            slots[k] = p;
            p += 1;
            if p == NFILTER {
                p = 0;
            }
        }
        let new_pos = p;
        for c in 0..NCAR {
            let hist = &mut rx_filter_memory[c];
            for k in 0..n {
                let x = rx_baseband[c][i + k];
                hist[slots[k]] = x;
                hist[slots[k] + NFILTER] = x;
            }
            let y = if avx2 {
                #[cfg(target_arch = "x86_64")]
                {
                    unsafe { fir_dot_coh_avx2(&hist[new_pos..new_pos + NFILTER]) }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    fir_dot_coh_scalar(&hist[new_pos..new_pos + NFILTER])
                }
            } else {
                fir_dot_coh_scalar(&hist[new_pos..new_pos + NFILTER])
            };
            rx_filt[c][j] = y;
        }
        *pos = new_pos;
        i += n;
        j += 1;
    }
}

fn rx_est_timing(
    rx_symbols: &mut [C; NCAR],
    nc: usize, // fdmdv->Nc == 13; loops over Nc+1 == 14 carriers
    rx_filt: &[[C; P + 1]; NCAR],
    rx_filter_mem_timing: &mut [[C; NT * P]; NCAR],
    env: &mut [f32; NT * P],
    nin: usize,
    m: usize,
) -> f32 {
    let p_i = P as i32;
    let nt_i = NT as i32;
    let adjust: i32 = p_i - (nin as i32 * p_i) / (m as i32);

    for c in 0..=nc {
        let mut i = 0i32;
        let mut j = p_i - adjust;
        let limit = (nt_i - 1) * p_i + adjust;
        while i < limit {
            rx_filter_mem_timing[c][i as usize] = rx_filter_mem_timing[c][j as usize];
            i += 1;
            j += 1;
        }
        let mut ii = (nt_i - 1) * p_i + adjust;
        let mut jj = 0usize;
        while ii < nt_i * p_i {
            rx_filter_mem_timing[c][ii as usize] = rx_filt[c][jj];
            ii += 1;
            jj += 1;
        }
    }

    for i in 0..NT * P {
        let mut e = 0.0f32;
        for c in 0..=nc {
            e += rx_filter_mem_timing[c][i].abs();
        }
        env[i] = e;
    }

    let mut x = C::ZERO;
    let freq = C::new((2.0 * PI / P as f32).cos(), (2.0 * PI / P as f32).sin());
    let mut phase = C::ONE;
    for i in 0..NT * P {
        x = x.add(phase.scale(env[i]));
        phase = phase.mul(freq);
    }

    let norm_rx_timing = x.im.atan2(x.re) / (2.0 * PI);
    let mut rx_timing = norm_rx_timing * P as f32 + (P / 4) as f32;
    if rx_timing > P as f32 {
        rx_timing -= P as f32;
    }
    if rx_timing < -(P as f32) {
        rx_timing += P as f32;
    }
    rx_timing += (NT as f32 / 2.0).floor() * P as f32;

    let low_sample = rx_timing.floor() as i32;
    let fract = rx_timing - low_sample as f32;
    let high_sample = rx_timing.ceil() as i32;

    for c in 0..=nc {
        let lo = rx_filter_mem_timing[c][(low_sample - 1) as usize];
        let hi = rx_filter_mem_timing[c][(high_sample - 1) as usize];
        rx_symbols[c] = lo.scale(1.0 - fract).add(hi.scale(fract));
    }

    norm_rx_timing * m as f32
}

fn rate_fs_rx_processing(
    st: &mut CohpskState,
    ch_symb: &mut [[C; NCAR]],
    ch_fdm_frame: &[C],
    f_est_in: f32,
    nsymb: usize,
    nin_arg: usize,
    freq_track: bool,
) -> f32 {
    let mut f_est = f_est_in;
    let mut ch_fdm_frame_index = 0usize;
    let mut rx_timing = 0.0f32;
    let mut nin = nin_arg;

    let mut rx_fdm_frame_bb = [C::ZERO; M + M / P];
    let mut rx_baseband = [[C::ZERO; M + M / P]; NCAR];
    let mut rx_filt = [[C::ZERO; P + 1]; NCAR];
    let mut env = [0.0f32; NT * P];
    let mut rx_onesym = [C::ZERO; NCAR];

    for r in 0..nsymb {
        fdmdv_freq_shift_coh(
            &mut rx_fdm_frame_bb,
            &ch_fdm_frame[ch_fdm_frame_index..],
            -f_est,
            COHPSK_FS,
            &mut st.fbb_phase_rx,
            nin,
        );
        ch_fdm_frame_index += nin;
        fdm_downconvert_coh(
            &mut rx_baseband,
            &rx_fdm_frame_bb,
            &mut st.phase_rx,
            &st.freq,
            nin,
        );
        rx_filter_coh(
            &mut rx_filt,
            &rx_baseband,
            &mut st.rx_filter_memory,
            &mut st.rx_filter_pos,
            nin,
        );
        rx_timing = rx_est_timing(
            &mut rx_onesym,
            st.fdmdv_nc,
            &rx_filt,
            &mut st.rx_filter_mem_timing,
            &mut env,
            nin,
            M,
        );

        for c in 0..NCAR {
            ch_symb[r][c] = rx_onesym[c];
        }

        if freq_track {
            let beta = 0.005f32;
            let g = 0.2f32;
            let mut mod_strip = C::ZERO;
            for c in 0..st.fdmdv_nc + 1 {
                let adiff = rx_onesym[c].mul(st.prev_rx_symbols[c].conj());
                st.prev_rx_symbols[c] = rx_onesym[c];
                let mut amod_strip = adiff.mul(adiff);
                amod_strip = amod_strip.mul(amod_strip);
                amod_strip.re = amod_strip.re.abs();
                mod_strip = mod_strip.add(amod_strip);
            }
            st.foff_filt = (1.0 - beta) * st.foff_filt + beta * mod_strip.im.atan2(mod_strip.re);
            f_est += g * st.foff_filt;
        }

        // We only allow a timing shift on one symbol per frame.
        if nin != M {
            nin = M;
        }
    }

    st.rx_timing = rx_timing;
    f_est
}

#[derive(Clone)]
struct CohpskState {
    pilot2: [[f32; COHPSK_NC]; 2 * NPILOTSFRAME],
    phi_: [[f32; NCAR]; NSYMROWPILOT],
    amp_: [[f32; NCAR]; NSYMROW],
    rx_symb: [[C; NCAR]; NSYMROWPILOT],
    f_est: f32,
    rx_filter_memory: [[C; 2 * NFILTER]; NCAR],
    rx_filter_pos: usize,
    ct_symb_buf: [[C; NCAR]; NCT_SYMB_BUF],
    ct: i32,
    rx_timing: f32,
    nin: usize,
    f_fine_est: f32,
    ff_rect: C,
    ct_symb_ff_buf: [[C; NCAR]; NSYMROWPILOT + 2],
    sync: i32,
    sync_timer: i32,
    ratio: f32,
    sig_rms: f32,
    noise_rms: f32,
    fdmdv_nc: usize,
    rx_filter_mem_timing: [[C; NT * P]; NCAR],
    phase_rx: [C; NCAR],
    freq: [C; NCAR],
    fbb_phase_rx: C,
    foff_filt: f32,
    prev_rx_symbols: [C; NCAR],
    rx_bits_lower: [f32; COHPSK_BITS_PER_FRAME],
    rx_bits_upper: [f32; COHPSK_BITS_PER_FRAME],
}

impl CohpskState {
    fn new() -> CohpskState {
        let (freq, _freq_pol) = carrier_freqs();
        let mut pilot2 = [[0.0f32; COHPSK_NC]; 2 * NPILOTSFRAME];
        for r in 0..2 * NPILOTSFRAME {
            let p = r % NPILOTSFRAME;
            for c in 0..COHPSK_NC {
                pilot2[r][c] = PILOTS_COH[p][c];
            }
        }
        let mut phase_rx = [C::ONE; NCAR];
        for c in 0..NCAR {
            phase_rx[c] = C::ONE;
        }
        let mut prev_rx_symbols = [C::ONE; NCAR];
        for c in 0..NCAR {
            prev_rx_symbols[c] = C::ONE;
        }
        CohpskState {
            pilot2,
            phi_: [[0.0; NCAR]; NSYMROWPILOT],
            amp_: [[0.0; NCAR]; NSYMROW],
            rx_symb: [[C::ZERO; NCAR]; NSYMROWPILOT],
            f_est: 0.0,
            rx_filter_memory: [[C::ZERO; 2 * NFILTER]; NCAR],
            rx_filter_pos: 0,
            ct_symb_buf: [[C::ZERO; NCAR]; NCT_SYMB_BUF],
            ct: 0,
            rx_timing: 0.0,
            nin: M,
            f_fine_est: 0.0,
            ff_rect: C::ZERO,
            ct_symb_ff_buf: [[C::ZERO; NCAR]; NSYMROWPILOT + 2],
            sync: 0,
            sync_timer: 0,
            ratio: 0.0,
            sig_rms: 0.0,
            noise_rms: 0.0,
            fdmdv_nc: NCAR - 1,
            rx_filter_mem_timing: [[C::ZERO; NT * P]; NCAR],
            phase_rx,
            freq,
            fbb_phase_rx: C::ONE,
            foff_filt: 0.0,
            prev_rx_symbols,
            rx_bits_lower: [0.0; COHPSK_BITS_PER_FRAME],
            rx_bits_upper: [0.0; COHPSK_BITS_PER_FRAME],
        }
    }
}

/// COHPSK demodulator (free-running streaming interface).
///
/// Feed complex baseband samples at 7500 Hz via [`CohpskDemod::push`].  The
/// demodulator buffers input internally, runs the reference frame-by-frame
/// acquisition and tracking algorithm when enough samples are available, and
/// returns one result per processed frame:
///
/// ```
/// use wavecore::cohpsk::{CohpskDemod, CohpskMod, COHPSK_BITS_PER_FRAME};
/// let mut tx = CohpskMod::new();
/// let mut rx = CohpskDemod::new();
/// let bits = [0u8; COHPSK_BITS_PER_FRAME];
/// let frame = tx.modulate(&bits);
/// assert_eq!(frame.len(), 600);
/// let _results = rx.push(&frame);
/// ```
#[derive(Clone)]
pub struct CohpskDemod {
    st: CohpskState,
    ch_fdm_frame_buf: Vec<C>,
    nin_frame: usize,
    pending: Vec<C>,
}

impl Default for CohpskDemod {
    fn default() -> Self {
        Self::new()
    }
}

impl CohpskDemod {
    /// Create a new demodulator (out of sync, expecting 600-sample frames).
    pub fn new() -> Self {
        CohpskDemod {
            st: CohpskState::new(),
            ch_fdm_frame_buf: vec![C::ZERO; NSW * NSYMROWPILOT * M],
            nin_frame: COHPSK_NOM_SAMPLES_PER_FRAME,
            pending: Vec::new(),
        }
    }

    /// Number of input samples the next demod step requires.
    pub fn samples_needed(&self) -> usize {
        self.nin_frame
    }

    /// Current sync state.
    pub fn is_sync(&self) -> bool {
        self.st.sync == 1
    }

    /// Current fine carrier frequency estimate in Hz (centre + offset).
    pub fn f_est(&self) -> f32 {
        self.st.f_est
    }

    /// Pilot correlation ratio of the most recent frame.
    pub fn ratio(&self) -> f32 {
        self.st.ratio
    }

    /// RMS signal estimate from the most recent demodulated frame.
    pub fn sig_rms(&self) -> f32 {
        self.st.sig_rms
    }

    /// RMS noise estimate from the most recent demodulated frame.
    pub fn noise_rms(&self) -> f32 {
        self.st.noise_rms
    }

    /// Soft bits from the lower diversity branch before combining (56 floats).
    pub fn rx_bits_lower(&self) -> &[f32; COHPSK_BITS_PER_FRAME] {
        &self.st.rx_bits_lower
    }

    /// Soft bits from the upper diversity branch before combining (56 floats).
    pub fn rx_bits_upper(&self) -> &[f32; COHPSK_BITS_PER_FRAME] {
        &self.st.rx_bits_upper
    }

    /// Push complex baseband samples (up to arbitrary chunk length; typical
    /// input is one 600-sample modulated frame).  Returns every completed
    /// frame as `(56 soft bits, sync_good)`.  When `sync_good` is false the
    /// soft bits are zero (not yet acquired), while a frame that is losing
    /// sync still reports `sync_good = true` for that frame, matching the
    /// reference implementation.
    pub fn push(&mut self, samples: &[(f32, f32)]) -> Vec<(Vec<f32>, bool)> {
        self.pending
            .extend(samples.iter().map(|&(re, im)| C::new(re, im)));
        let mut out = Vec::new();
        while self.pending.len() >= self.nin_frame {
            let n = self.nin_frame;
            let chunk: Vec<C> = self.pending.drain(..n).collect();
            out.push(self.process_frame(&chunk));
        }
        out
    }

    fn process_frame(&mut self, samples: &[C]) -> (Vec<f32>, bool) {
        let input_len = self.nin_frame;
        debug_assert_eq!(samples.len(), input_len);
        debug_assert!(input_len <= COHPSK_MAX_SAMPLES_PER_FRAME);

        let buf_len = NSW * NSYMROWPILOT * M;
        for i in 0..buf_len - input_len {
            self.ch_fdm_frame_buf[i] = self.ch_fdm_frame_buf[i + input_len];
        }
        for j in 0..input_len {
            self.ch_fdm_frame_buf[buf_len - input_len + j] = samples[j];
        }

        let mut ch_symb = [[C::ZERO; NCAR]; NSW * NSYMROWPILOT];
        let mut sync = self.st.sync;
        let mut next_sync = sync;

        if sync == 0 {
            let mut max_ratio = 0.0f32;
            let mut f_est = 0.0f32;
            let mut cand = FDMDV_FCENTRE - 40.0;
            while cand <= FDMDV_FCENTRE + 40.0 {
                self.st.f_est = cand;
                let f_in = self.st.f_est;
                let f_out = rate_fs_rx_processing(
                    &mut self.st,
                    &mut ch_symb,
                    &self.ch_fdm_frame_buf,
                    f_in,
                    NSW * NSYMROWPILOT,
                    M,
                    false,
                );
                self.st.f_est = f_out;

                for i in 0..NSW - 1 {
                    update_ct_symb_buf(
                        &mut self.st.ct_symb_buf,
                        &ch_symb[i * NSYMROWPILOT..(i + 1) * NSYMROWPILOT],
                    );
                }
                let mut anext_sync = 0;
                frame_sync_fine_freq_est(
                    &mut self.st,
                    &ch_symb[(NSW - 1) * NSYMROWPILOT..NSW * NSYMROWPILOT],
                    sync,
                    &mut anext_sync,
                );

                if anext_sync == 1 && self.st.ratio > max_ratio {
                    max_ratio = self.st.ratio;
                    f_est = self.st.f_est - self.st.f_fine_est;
                    next_sync = anext_sync;
                }
                cand += 40.0;
            }

            if next_sync == 1 {
                self.st.f_est = f_est;
                let f_in = self.st.f_est;
                let f_out = rate_fs_rx_processing(
                    &mut self.st,
                    &mut ch_symb,
                    &self.ch_fdm_frame_buf,
                    f_in,
                    NSW * NSYMROWPILOT,
                    M,
                    false,
                );
                self.st.f_est = f_out;

                for i in 0..NSW - 1 {
                    update_ct_symb_buf(
                        &mut self.st.ct_symb_buf,
                        &ch_symb[i * NSYMROWPILOT..(i + 1) * NSYMROWPILOT],
                    );
                }
                frame_sync_fine_freq_est(
                    &mut self.st,
                    &ch_symb[(NSW - 1) * NSYMROWPILOT..NSW * NSYMROWPILOT],
                    sync,
                    &mut next_sync,
                );
                if self.st.f_fine_est.abs() > 2.0 {
                    next_sync = 0;
                }
            }

            if next_sync == 1 {
                let ct = self.st.ct;
                for r in 0..NSYMROWPILOT + 2 {
                    for c in 0..NCAR {
                        self.st.ct_symb_ff_buf[r][c] =
                            self.st.ct_symb_buf[(ct + r as i32) as usize][c];
                    }
                }
            }
        }

        if sync == 1 {
            let f_in = self.st.f_est;
            let nin_in = self.st.nin;
            let f_out = rate_fs_rx_processing(
                &mut self.st,
                &mut ch_symb,
                samples,
                f_in,
                NSYMROWPILOT,
                nin_in,
                true,
            );
            self.st.f_est = f_out;
            frame_sync_fine_freq_est(&mut self.st, &ch_symb[..NSYMROWPILOT], sync, &mut next_sync);

            for r in 0..2 {
                for c in 0..NCAR {
                    self.st.ct_symb_ff_buf[r][c] = self.st.ct_symb_ff_buf[r + NSYMROWPILOT][c];
                }
            }
            let ct = self.st.ct;
            for r in 2..NSYMROWPILOT + 2 {
                for c in 0..NCAR {
                    self.st.ct_symb_ff_buf[r][c] = self.st.ct_symb_buf[(ct + r as i32) as usize][c];
                }
            }
        }

        let mut rx_bits = [0.0f32; COHPSK_BITS_PER_FRAME];
        let mut sync_good = false;
        if next_sync == 1 || sync == 1 {
            let ff = self.st.ct_symb_ff_buf;
            qpsk_symbols_to_bits(&mut self.st, &mut rx_bits, &ff);
            sync_good = true;
        }

        sync = sync_state_machine(&mut self.st, sync, next_sync);
        self.st.sync = sync;

        // Work out how many samples are needed for the next call to account
        // for differences in tx and rx sample clocks.
        let mut nin = M;
        if sync == 1 {
            if self.st.rx_timing > (M / P) as f32 {
                nin = M + M / P;
            }
            if self.st.rx_timing < -((M / P) as f32) {
                nin = M - M / P;
            }
        }
        self.st.nin = nin;
        self.nin_frame = (NSYMROWPILOT - 1) * M + nin;

        (rx_bits.to_vec(), sync_good)
    }
}

/// COHPSK modulator producing 56-bit diversity-mode frames.
#[derive(Clone)]
pub struct CohpskMod {
    tx_filter_memory: [[C; NSYM]; NCAR],
    phase_tx: [C; NCAR],
    freq: [C; NCAR],
    fbb_phase_tx: C,
    fbb_rect: C,
    carrier_ampl: [f32; NCAR],
}

impl Default for CohpskMod {
    fn default() -> Self {
        Self::new()
    }
}

impl CohpskMod {
    /// Create a new modulator.
    pub fn new() -> Self {
        let (freq, _freq_pol) = carrier_freqs();
        let mut phase_tx = [C::ONE; NCAR];
        for c in 0..NCAR {
            phase_tx[c] = C::ONE;
        }
        CohpskMod {
            tx_filter_memory: [[C::ZERO; NSYM]; NCAR],
            phase_tx,
            freq,
            fbb_phase_tx: C::ONE,
            fbb_rect: fbb_rect(),
            carrier_ampl: [1.0; NCAR],
        }
    }

    /// Optional per-carrier amplitude weighting for test/instrumentation.
    pub fn set_carrier_ampl(&mut self, c: usize, ampl: f32) {
        if c < NCAR {
            self.carrier_ampl[c] = ampl;
        }
    }

    /// Modulate one frame of 56 bits (two-fold diversity) into 600 complex
    /// baseband samples at 7500 Hz.  A soft/hard mapping matches the
    /// reference: `qpsk_mod = [(1,0), (0,1), (0,-1), (-1,0)]`.
    pub fn modulate(&mut self, bits: &[u8; COHPSK_BITS_PER_FRAME]) -> Vec<(f32, f32)> {
        let inv_sqrt_nd = 1.0f32 / (COHPSK_ND as f32).sqrt();
        let qpsk_mod = [
            C::new(1.0, 0.0),
            C::new(0.0, 1.0),
            C::new(0.0, -1.0),
            C::new(-1.0, 0.0),
        ];

        let mut tx_symb = [[C::ZERO; NCAR]; NSYMROWPILOT];
        let mut r = 0usize;
        for p_r in 0..2 {
            for c in 0..NCAR {
                tx_symb[r][c] = C::new(PILOTS_COH[p_r][c % COHPSK_NC] * inv_sqrt_nd, 0.0);
            }
            r += 1;
        }
        for data_r in 0..NSYMROW {
            for c in 0..COHPSK_NC {
                let i = c * NSYMROW + data_r;
                let pair = (((bits[2 * i] & 0x1) << 1) | (bits[2 * i + 1] & 0x1)) as usize;
                tx_symb[r][c] = qpsk_mod[pair].scale(inv_sqrt_nd);
            }
            r += 1;
        }
        // Diversity: copy lower carriers to the upper group.
        for r in 0..NSYMROWPILOT {
            for c in 0..COHPSK_NC {
                tx_symb[r][c + COHPSK_NC] = tx_symb[r][c];
            }
        }

        let mut out = vec![(0.0f32, 0.0f32); COHPSK_NOM_SAMPLES_PER_FRAME];
        let mut tx_onesym = [C::ZERO; NCAR];
        for r in 0..NSYMROWPILOT {
            for c in 0..NCAR {
                tx_onesym[c] = tx_symb[r][c].scale(self.carrier_ampl[c]);
            }
            let mut fdm = [C::ZERO; M];
            tx_filter_and_upconvert_coh(
                &mut fdm,
                &tx_onesym,
                &mut self.tx_filter_memory,
                &mut self.phase_tx,
                &self.freq,
                &mut self.fbb_phase_tx,
                self.fbb_rect,
            );
            for i in 0..M {
                out[r * M + i] = (fdm[i].re, fdm[i].im);
            }
        }
        out
    }
}

#[allow(clippy::too_many_arguments)]
fn tx_filter_and_upconvert_coh(
    tx_fdm: &mut [C; M],
    tx_symbols: &[C; NCAR],
    tx_filter_memory: &mut [[C; NSYM]; NCAR],
    phase_tx: &mut [C; NCAR],
    freq: &[C; NCAR],
    fbb_phase: &mut C,
    fbb_rect: C,
) {
    let gain = C::new((2.0f32).sqrt() / 2.0, 0.0);
    let two = C::new(2.0, 0.0);

    for i in 0..M {
        tx_fdm[i] = C::ZERO;
    }
    for c in 0..NCAR {
        tx_filter_memory[c][NSYM - 1] = tx_symbols[c].mul(gain);
    }

    for c in 0..NCAR {
        for i in 0..M {
            let mut acc_re = 0.0f32;
            let mut k = M - i - 1;
            for j in 0..NSYM {
                acc_re += (M as f32) * tx_filter_memory[c][j].re * GT_ALPHA5_ROOT_COH[k];
                k += M;
            }
            let mut acc_im = 0.0f32;
            let mut k = M - i - 1;
            for j in 0..NSYM {
                acc_im += (M as f32) * tx_filter_memory[c][j].im * GT_ALPHA5_ROOT_COH[k];
                k += M;
            }
            let tx_baseband = C::new(acc_re, acc_im);

            phase_tx[c] = phase_tx[c].mul(freq[c]);
            tx_fdm[i] = tx_fdm[i].add(tx_baseband.mul(phase_tx[c]));
        }
    }

    for i in 0..M {
        *fbb_phase = fbb_phase.mul(fbb_rect);
        tx_fdm[i] = tx_fdm[i].mul(*fbb_phase);
    }
    for i in 0..M {
        tx_fdm[i] = two.mul(tx_fdm[i]);
    }
    for c in 0..NCAR {
        phase_tx[c] = phase_tx[c].normalize();
    }
    *fbb_phase = fbb_phase.normalize();

    for i in 0..NSYM - 1 {
        for c in 0..NCAR {
            tx_filter_memory[c][i] = tx_filter_memory[c][i + 1];
        }
    }
    for c in 0..NCAR {
        tx_filter_memory[c][NSYM - 1] = C::ZERO;
    }
}

/// Convenience helper: return `test_bits_coh` frame `n` (wrapping over the
/// 10 known frames).
pub fn test_bits_coh_frame(n: usize) -> [u8; COHPSK_BITS_PER_FRAME] {
    let mut out = [0u8; COHPSK_BITS_PER_FRAME];
    let start = (n % (TEST_BITS_COH_LEN / COHPSK_BITS_PER_FRAME)) * COHPSK_BITS_PER_FRAME;
    out.copy_from_slice(&TEST_BITS_COH[start..start + COHPSK_BITS_PER_FRAME]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hard(soft: &[f32]) -> [u8; COHPSK_BITS_PER_FRAME] {
        let mut b = [0u8; COHPSK_BITS_PER_FRAME];
        for i in 0..COHPSK_BITS_PER_FRAME {
            b[i] = if soft[i] < 0.0 { 1 } else { 0 };
        }
        b
    }

    /// Run `tx_frames` modulated frames through the demod, optionally
    /// applying a carrier frequency offset and amplitude/phase rotation,
    /// returning all results.
    fn run_roundtrip(
        tx_bits: &[[u8; COHPSK_BITS_PER_FRAME]],
        foff_hz: f32,
    ) -> Vec<(Vec<f32>, bool)> {
        let mut tx = CohpskMod::new();
        let mut rx = CohpskDemod::new();
        let mut results = Vec::new();
        let mut sample_idx = 0usize;
        for bits in tx_bits {
            let frame = tx.modulate(bits);
            let mut sig = Vec::with_capacity(frame.len());
            for &(re, im) in &frame {
                let rot = if foff_hz != 0.0 {
                    let phase = (TAU * foff_hz * sample_idx as f32 / COHPSK_FS).rem_euclid(TAU);
                    sample_idx += 1;
                    C::new(re, im).mul(C::new(phase.cos(), phase.sin()))
                } else {
                    sample_idx += 1;
                    C::new(re, im)
                };
                sig.push((rot.re, rot.im));
            }
            results.extend(rx.push(&sig));
        }
        results
    }

    #[test]
    fn test_bits_roundtrip_noiseless() {
        // Enough frames to fill the 4-frame acquisition window and settle.
        let n_tx = 24;
        let tx_frames: Vec<[u8; COHPSK_BITS_PER_FRAME]> =
            (0..n_tx).map(test_bits_coh_frame).collect();
        let results = run_roundtrip(&tx_frames, 0.0);

        let synced: Vec<&Vec<f32>> = results.iter().filter(|(_, s)| *s).map(|(b, _)| b).collect();
        assert!(
            synced.len() >= 12,
            "expected several sync frames, got {}",
            synced.len()
        );

        // Find the first test-frame index that matches the first fully
        // settled synced output frame (the first synced frame may include a
        // filter/pilot transient from the zeroed acquisition buffer).
        let decoded_frames: Vec<[u8; 56]> = synced.iter().map(|s| hard(s)).collect();
        let mut best_total = usize::MAX;
        let mut best_start = 0usize;
        for start in 0..10 {
            let mut total = 0usize;
            for (k, d) in decoded_frames.iter().enumerate() {
                let exp = &tx_frames[(start + k) % 10];
                total += d.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
            }
            if total < best_total {
                best_total = total;
                best_start = start;
            }
        }
        // Allow at most one transient frame's errors (the first synced frame
        // can straddle the zeroed acquisition buffer during filter startup),
        // but require the tail to be completely error-free on a noiseless
        // channel.
        let tail = &decoded_frames[decoded_frames.len() - 8..];
        let mut tail_errors = 0;
        for (k, d) in tail.iter().enumerate() {
            let exp = &tx_frames[(best_start + decoded_frames.len() - 8 + k) % 10];
            tail_errors += d.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
        }
        assert_eq!(
            tail_errors, 0,
            "steady-state decoded bits must match test bits"
        );
        assert!(
            best_total <= 56,
            "too many bit errors overall: {best_total}"
        );
    }

    #[test]
    fn random_bits_roundtrip_and_soft_bits() {
        let mut rng = 0x1234_5678u32;
        let mut next_bit = || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            (rng >> 31) as u8
        };
        let n_tx: usize = 22;
        let mut tx_frames = Vec::new();
        for _ in 0..n_tx {
            let mut f = [0u8; COHPSK_BITS_PER_FRAME];
            for b in f.iter_mut() {
                *b = next_bit();
            }
            tx_frames.push(f);
        }
        let results = run_roundtrip(&tx_frames, 0.0);
        let synced: Vec<(&Vec<f32>, bool)> = results
            .iter()
            .filter(|(_, s)| *s)
            .map(|(b, s)| (b, *s))
            .collect();
        assert!(
            synced.len() >= 8,
            "expected synced frames, got {}",
            synced.len()
        );

        // Align by looking for three consecutive identical frame matches.
        let mut found = None;
        for k in 0..synced.len().saturating_sub(2) {
            for j in 0..n_tx.saturating_sub(2) {
                if hard(synced[k].0) == tx_frames[j]
                    && hard(synced[k + 1].0) == tx_frames[j + 1]
                    && hard(synced[k + 2].0) == tx_frames[j + 2]
                {
                    found = Some((k, j));
                    break;
                }
            }
            if found.is_some() {
                break;
            }
        }
        let (k0, j0) = found.expect("no aligned 3-frame run found");

        // Check every remaining frame's hard and soft decisions.
        let mut checked = 0usize;
        for (off, frame_idx) in (j0..n_tx).enumerate() {
            if k0 + off >= synced.len() {
                break;
            }
            let soft = synced[k0 + off].0;
            let tx = &tx_frames[frame_idx];
            let h = hard(soft);
            assert_eq!(h, *tx, "hard bit mismatch at frame {}", frame_idx);
            for i in 0..COHPSK_BITS_PER_FRAME {
                assert!(soft[i].is_finite(), "non-finite soft bit");
                // Clean channel: soft bit is strong and carries the expected
                // sign (negative for logical 1).
                if tx[i] == 1 {
                    assert!(soft[i] < -0.1, "weak/wrong soft bit {} = {}", i, soft[i]);
                } else {
                    assert!(soft[i] > 0.1, "weak/wrong soft bit {} = {}", i, soft[i]);
                }
            }
            checked += 1;
        }
        assert!(checked >= 4, "only checked {} aligned frames", checked);

        // Re-run while also recording the per-diversity-branch soft bits.
        // The combined soft bit is the linear sum of the lower and upper
        // branch soft bits (both are rotated copies of the phase-corrected
        // symbols before diversity addition); check that identity and that
        // both branches independently decode the transmitted bits on the
        // clean channel.
        let mut tx = CohpskMod::new();
        let mut rx = CohpskDemod::new();
        let mut records: Vec<(Vec<f32>, [f32; 56], [f32; 56])> = Vec::new();
        for bits in &tx_frames {
            let frame = tx.modulate(bits);
            for (soft, s) in rx.push(&frame) {
                if s {
                    records.push((soft, *rx.rx_bits_lower(), *rx.rx_bits_upper()));
                }
            }
        }
        let mut branch_found = None;
        for k in 0..records.len().saturating_sub(2) {
            for j in 0..n_tx.saturating_sub(2) {
                if hard(&records[k].0) == tx_frames[j]
                    && hard(&records[k + 1].0) == tx_frames[j + 1]
                    && hard(&records[k + 2].0) == tx_frames[j + 2]
                {
                    branch_found = Some((k, j));
                    break;
                }
            }
            if branch_found.is_some() {
                break;
            }
        }
        let (bk, bj) = branch_found.expect("no aligned branch frames");
        for (off, frame_idx) in (bj..n_tx).enumerate() {
            if bk + off >= records.len() {
                break;
            }
            let (soft, lo, up) = &records[bk + off];
            let tx = &tx_frames[frame_idx];
            assert_eq!(
                hard(lo),
                *tx,
                "lower branch hard mismatch frame {frame_idx}"
            );
            assert_eq!(
                hard(up),
                *tx,
                "upper branch hard mismatch frame {frame_idx}"
            );
            for i in 0..COHPSK_BITS_PER_FRAME {
                let diff = (soft[i] - (lo[i] + up[i])).abs();
                assert!(
                    diff < 1e-4,
                    "combined soft bit {i} != lower+upper (diff {diff})"
                );
            }
        }
    }

    #[test]
    fn frequency_offset_acquisition() {
        // Fine frequency offset within the +/-20 Hz fine-search range, on a
        // coarse carrier that the initial +/-40 Hz search must also cover.
        let n_tx = 28;
        let tx_frames: Vec<[u8; COHPSK_BITS_PER_FRAME]> =
            (0..n_tx).map(test_bits_coh_frame).collect();
        let results = run_roundtrip(&tx_frames, 12.5);
        let synced: Vec<[u8; 56]> = results
            .iter()
            .filter(|(_, s)| *s)
            .map(|(b, _)| hard(b))
            .collect();
        assert!(
            !synced.is_empty(),
            "did not acquire sync with +12.5 Hz offset"
        );
        let mut best_total = usize::MAX;
        for start in 0..10 {
            let mut total = 0usize;
            for (k, d) in synced.iter().enumerate() {
                let exp = &tx_frames[(start + k) % 10];
                total += d.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
            }
            best_total = best_total.min(total);
        }
        let tail_len = 6.min(synced.len());
        let tail = &synced[synced.len() - tail_len..];
        let mut best_tail = usize::MAX;
        for start in 0..10 {
            let mut errs = 0usize;
            for (k, d) in tail.iter().enumerate() {
                let exp = &tx_frames[(start + synced.len() - tail_len + k) % 10];
                errs += d.iter().zip(exp.iter()).filter(|(a, b)| a != b).count();
            }
            best_tail = best_tail.min(errs);
        }
        assert_eq!(
            best_tail, 0,
            "bits should decode cleanly after offset acquisition"
        );
        let _ = best_total;
    }

    #[test]
    fn chunked_push_matches_frame_push() {
        let frames: Vec<[u8; COHPSK_BITS_PER_FRAME]> = (0..12).map(test_bits_coh_frame).collect();
        let mut tx = CohpskMod::new();
        let mut all = Vec::new();
        for f in &frames {
            for (re, im) in tx.modulate(f) {
                all.push((re, im));
            }
        }
        let mut rx1 = CohpskDemod::new();
        let mut r1 = Vec::new();
        for chunk in all.chunks(600) {
            r1.extend(rx1.push(chunk));
        }
        let mut rx2 = CohpskDemod::new();
        let mut r2 = Vec::new();
        for chunk in all.chunks(137) {
            r2.extend(rx2.push(chunk));
        }
        assert_eq!(r1.len(), r2.len());
        assert!(!r1.is_empty());
        for ((a, sa), (b, sb)) in r1.iter().zip(r2.iter()) {
            assert_eq!(sa, sb);
            if *sa {
                for i in 0..COHPSK_BITS_PER_FRAME {
                    assert!((a[i] - b[i]).abs() < 1e-5);
                }
            }
        }
    }
}
