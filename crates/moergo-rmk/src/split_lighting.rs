//! MoErgo semantic lighting replication over RMK's bounded split channel.
//!
//! The central remains the Rynk/Vial authority. It transfers declarative
//! standard-engine snapshots when engine state changes or the link reconnects,
//! and guarded context deltas otherwise. The peripheral applies a complete
//! staged snapshot atomically and renders every animation frame from its own
//! clock and compositor.

use core::num::NonZeroU32;

use rmk::host::ReplicaDigests;
use rmk::lighting::compositor::{ExtensionLayerState, ExtensionState};
use rmk::lighting::standard::{EXTENSION_PARAM_CHUNK, ExtensionReplicaParams};
use rmk::lighting::{
    ActiveTransport, BackgroundMode, BackgroundState, BatteryCondition, BondedSlotCondition,
    BuiltinEffect, ChargeCondition, ConditionSet, ConnectionCondition, EffectsCondition,
    FRAME_CHUNK_SIZE, IndicatorState, LayerCondition, LayerPolicy, LayerState, LedSlot,
    LightingContext, OutputMode, OverlayBatch, OverlayCell, Rgb8, RuntimeConditionalSceneCell,
    RuntimeConditionalSceneTable, SceneTable, SceneTableCell, StandardMutableState,
    StandardReplicaState,
};
use rmk::split_app::{SPLIT_APP_MSG_MAX, SplitAppData};
use rmk::types::battery::{BatteryStatus, ChargeState};
use rmk::types::ble::BleState;
use rmk::types::protocol::rynk::LIGHTING_REPLICA_DIGEST_SCHEMA_V1;

use crate::lighting::{
    BatteryPair, LEDS_PER_HALF, OVERLAY_CAPACITY, RULE_CAPACITY, SCENE_CAPACITY, TOTAL_LEDS,
};

// Version 11 carries the runtime wake-layer mask in a staged snapshot packet.
// Version 10 widens the conditional-scene extension packet with the effects,
// bonded-slot, and usb-connected predicates, and adds the bonded-slot bitmap
// to the context. A stale half would read those gates as absent, and an absent
// gate means "always matches" -- so both polarities of an indicator would light
// at once rather than the packet being rejected. Version 9 adds the
// conditional-scene connection extension packet (the cell packet itself is
// byte-for-byte full). Version 8 adds the optional second
// extension-effect packet. Version 7 widens the staged Extension packet with
// the active effect's tuning parameters; version 6 added that packet and the
// runtime conditional-scene packets. A stale half rejects the mismatched
// version and simply keeps its previous state until both halves are reflashed
// together.
const VERSION: u8 = 11;
const TAG_BEGIN: u8 = 1;
const TAG_CONTEXT: u8 = 2;
const TAG_CELL: u8 = 3;
const TAG_COMMIT: u8 = 4;
const TAG_ACK: u8 = 5;
const TAG_SCENE_CELL: u8 = 6;
const TAG_EXTENSION: u8 = 7;
const TAG_CONDITIONAL_SCENE_BEGIN: u8 = 8;
const TAG_CONDITIONAL_SCENE_CELL: u8 = 9;
const TAG_EXTENSION_OVERLAY: u8 = 10;
/// Optional transient traffic outside the atomic snapshot transaction. This
/// tag is additive, so it does not require changing the snapshot wire version:
/// an older peripheral simply ignores the unknown message.
const TAG_EFFECT_HIT: u8 = 11;
/// Standalone context traffic outside the atomic snapshot transaction. Like
/// effect hits, this is additive and does not change the snapshot wire version.
const TAG_CONTEXT_UPDATE: u8 = 12;
/// Connection condition for the immediately preceding conditional-scene cell,
/// sent only when that cell carries one. The cell packet is full, so the
/// condition rides in its own packet inside the same staged transaction.
const TAG_CONDITIONAL_SCENE_EXT: u8 = 13;
const TAG_ATTESTATION: u8 = 14;
const TAG_REPLICA_PROBE: u8 = 15;
const TAG_STATUS_REQUEST: u8 = 16;
const TAG_STATUS_REPORT: u8 = 17;
const TAG_FRAME_CHUNK_REQUEST: u8 = 18;
const TAG_FRAME_CHUNK: u8 = 19;
const TAG_WAKE_LAYERS: u8 = 20;
/// Peripheral-to-central transport announcement. Additive like effect hits:
/// an older central ignores the unknown tag.
const TAG_TRANSPORT_STATUS: u8 = 21;
/// Peripheral-to-central relay of the peripheral's persisted boot trace and
/// crash report — the only readout path, since peripherals expose no USB in
/// app mode. Additive like the other side-band tags.
const TAG_DEBUG_TRACE: u8 = 22;
const TAG_DEBUG_PANIC_LOC: u8 = 23;

const BEGIN_LEN: usize = 26;
const WAKE_LAYERS_LEN: usize = 15;
const CONTEXT_LEN: usize = 24;
/// Selection (5 bytes after the header) plus the parameter block: one
/// length byte, the effect the values belong to, and the values themselves.
const EXTENSION_LEN: usize = 14 + EXTENSION_PARAM_CHUNK;
const EXTENSION_OVERLAY_LEN: usize = 11 + EXTENSION_PARAM_CHUNK;
const CELL_LEN: usize = 26;
const SCENE_CELL_LEN: usize = 23;
const CONDITIONAL_SCENE_BEGIN_LEN: usize = 8;
const CONDITIONAL_SCENE_CELL_LEN: usize = 26;
const CONDITIONAL_SCENE_EXT_LEN: usize = 11;
const COMMIT_LEN: usize = 9;
const ACK_LEN: usize = 7;
const EFFECT_HIT_LEN: usize = 3;
const CONTEXT_UPDATE_LEN: usize = 24;
const ATTESTATION_LEN: usize = 24;
const REPLICA_PROBE_LEN: usize = 3;
const STATUS_REQUEST_LEN: usize = 3;
const STATUS_REPORT_LEN: usize = 23;
const FRAME_CHUNK_REQUEST_LEN: usize = 5;
const TRANSPORT_STATUS_LEN: usize = 4;
const DEBUG_TRACE_LEN: usize = 26;
const DEBUG_PANIC_LOC_LEN: usize = 26;
const FRAME_CHUNK_CELLS: usize = 4;
const FRAME_CHUNK_LEN: usize = 25;
const _: () = assert!(CELL_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(EXTENSION_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(EXTENSION_OVERLAY_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(CONDITIONAL_SCENE_CELL_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(CONDITIONAL_SCENE_EXT_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(ATTESTATION_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(STATUS_REPORT_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(FRAME_CHUNK_LEN <= SPLIT_APP_MSG_MAX);
const _: () = assert!(WAKE_LAYERS_LEN <= SPLIT_APP_MSG_MAX);

/// The slowly changing lighting inputs that belong in semantic replication.
/// Layer activity is intentionally absent: RMK's existing dedicated native
/// message carries the effective-layer edge directly to the peripheral.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReplicatedContext {
    pub indicators: IndicatorState,
    pub powered: bool,
    pub bonded_slots: u8,
}

impl From<LightingContext> for ReplicatedContext {
    fn from(context: LightingContext) -> Self {
        Self {
            indicators: context.indicators,
            powered: context.powered,
            bonded_slots: context.bonded_slots,
        }
    }
}

impl ReplicatedContext {
    pub fn apply_to(self, context: &mut LightingContext) {
        context.indicators = self.indicators;
        context.powered = self.powered;
        context.bonded_slots = self.bonded_slots;
    }
}

/// Diagnostics and heartbeats only enter an empty peripheral queue, so a
/// replication Ack always finds room behind them. Emptiness is judged
/// against the queue's actual capacity: this predicate used to hard-code
/// the old two-slot capacity, and when the queue grew to sixteen the test
/// could never hold again — every transport announcement, debug relay,
/// status report, and heartbeat attestation was silently refused.
pub const fn diagnostic_may_enqueue(free_capacity: usize, capacity: usize) -> bool {
    free_capacity == capacity
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Message {
    Begin {
        generation: u8,
        revision: u32,
        cell_count: u8,
        scene_count: u8,
        scene_policy: LayerPolicy,
        sample_time_ms: u64,
        mutable: StandardMutableState,
        output_mode: OutputMode,
    },
    WakeLayers {
        generation: u8,
        revision: u32,
        wake_layers: u64,
    },
    Context {
        generation: u8,
        revision: u32,
        context: ReplicatedContext,
        batteries: BatteryPair,
    },
    ContextUpdate {
        generation: u8,
        revision: u32,
        context: ReplicatedContext,
        batteries: BatteryPair,
    },
    /// Extension-source selection and the active effect's tuning at snapshot
    /// time. Always part of a staged snapshot (the Context packet has no
    /// spare bytes for it); `extension: None` means the authority has no
    /// selectable extension source, and `params: None` means the active
    /// effect exposes no parameters. Both travel together because the
    /// peripheral's effect pack cannot render the authority's Rain or Storm
    /// identically without the tuning that goes with the selection.
    Extension {
        generation: u8,
        revision: u32,
        extension: Option<ExtensionState>,
        params: Option<ExtensionReplicaParams>,
    },
    ExtensionOverlay {
        generation: u8,
        revision: u32,
        overlay: Option<u8>,
        params: Option<ExtensionReplicaParams>,
    },
    Cell {
        generation: u8,
        revision: u32,
        cell: OverlayCell,
    },
    SceneCell {
        generation: u8,
        revision: u32,
        cell: SceneTableCell,
    },
    ConditionalSceneBegin {
        generation: u8,
        revision: u32,
        cell_count: u8,
    },
    ConditionalSceneCell {
        generation: u8,
        revision: u32,
        cell: RuntimeConditionalSceneCell,
    },
    /// Amends the most recently staged conditional-scene cell with its
    /// connection condition; sent immediately after that cell's packet.
    ConditionalSceneExt {
        generation: u8,
        revision: u32,
        connection: Option<ConnectionCondition>,
        effects: Option<EffectsCondition>,
    },
    Commit {
        generation: u8,
        revision: u32,
        cell_count: u8,
        scene_count: u8,
    },
    Ack {
        generation: u8,
        revision: u32,
    },
    /// A central-half key hit mirrored to the peripheral effect engine. The
    /// slot remains board-wide so both engines sample the same geometry.
    EffectHit {
        slot: LedSlot,
    },
    Attestation {
        generation: u8,
        digests: ReplicaDigests,
    },
    ReplicaProbe {
        generation: u8,
    },
    StatusRequest {
        request_id: u8,
    },
    StatusReport {
        request_id: u8,
        applied_revision: Option<u32>,
        engine_revision: u32,
        layers: LayerState,
        powered: bool,
        wake_active: bool,
        effective_output_enabled: bool,
    },
    FrameChunkRequest {
        request_id: u8,
        offset: u16,
    },
    FrameChunk {
        request_id: u8,
        revision: Option<u32>,
        total: u16,
        start: u16,
        len: u8,
        cells: [Rgb8; FRAME_CHUNK_CELLS],
    },
    /// The peripheral's split-transport selection, sent on link-up and on
    /// every cable-detect edge. `auto` is false on boards without an
    /// automatic wired/BLE policy, where `wired` carries no information.
    TransportStatus {
        auto: bool,
        wired: bool,
    },
    /// The peripheral's persisted numeric boot trace, sent once per link-up.
    DebugTrace {
        stage: u32,
        boots: u32,
        rr: [u32; 2],
        cause: [u32; 2],
    },
    /// First 23 bytes of the peripheral's persisted panic location, sent
    /// once per link-up when a report exists.
    DebugPanicLoc {
        len: u8,
        text: [u8; 23],
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecodeError {
    Version,
    Tag,
    Length,
    Value,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttestationDecision {
    Matching,
    Recover,
    Stale,
    Halt,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FrameChunkDecision {
    Accepted,
    Complete,
    Restart,
    Invalid,
}

/// Pure contiguous-page validator used by the asynchronous stop-and-wait
/// transport. A change in revision or total restarts the page instead of
/// returning a torn assembly.
pub struct FramePageAssembly {
    start: u16,
    revision: Option<u32>,
    total: u16,
    initialized: bool,
    len: usize,
    cells: [Rgb8; FRAME_CHUNK_SIZE],
}

impl FramePageAssembly {
    pub const fn new(start: u16) -> Self {
        Self {
            start,
            revision: None,
            total: 0,
            initialized: false,
            len: 0,
            cells: [Rgb8::BLACK; FRAME_CHUNK_SIZE],
        }
    }

    pub fn accept(&mut self, message: Message) -> FrameChunkDecision {
        let Message::FrameChunk {
            revision,
            total,
            start,
            len,
            cells,
            ..
        } = message
        else {
            return FrameChunkDecision::Invalid;
        };
        let expected_start = self.start.saturating_add(self.len as u16);
        if start != expected_start || len as usize > cells.len() {
            return FrameChunkDecision::Invalid;
        }
        if self.initialized && (self.total != total || self.revision != revision) {
            return FrameChunkDecision::Restart;
        }
        self.initialized = true;
        self.total = total;
        self.revision = revision;
        let remaining = total.saturating_sub(start) as usize;
        let wanted = remaining.min(cells.len()).min(FRAME_CHUNK_SIZE - self.len);
        if len as usize != wanted {
            return FrameChunkDecision::Invalid;
        }
        self.cells[self.len..self.len + wanted].copy_from_slice(&cells[..wanted]);
        self.len += wanted;
        if self.len == FRAME_CHUNK_SIZE || start.saturating_add(wanted as u16) >= total {
            FrameChunkDecision::Complete
        } else {
            FrameChunkDecision::Accepted
        }
    }

    pub const fn revision(&self) -> Option<u32> {
        self.revision
    }

    pub const fn total(&self) -> u16 {
        self.total
    }

    pub const fn start(&self) -> u16 {
        self.start
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn cells(&self) -> &[Rgb8; FRAME_CHUNK_SIZE] {
        &self.cells
    }
}

/// Bounded recovery for same-revision digest mismatches.
///
/// The first mismatch schedules one full snapshot. A mismatch observed after
/// that snapshot is acknowledged is terminal; duplicate attestations while a
/// recovery is already pending do not consume another attempt.
pub struct AttestationRecovery {
    target_revision: Option<u32>,
    mismatch_count: u8,
    awaiting_post_resync: bool,
}

impl AttestationRecovery {
    pub const fn new() -> Self {
        Self {
            target_revision: None,
            mismatch_count: 0,
            awaiting_post_resync: false,
        }
    }

    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub const fn mismatch_count(&self) -> u8 {
        self.mismatch_count
    }

    pub fn snapshot_acked(&mut self, revision: u32) {
        self.awaiting_post_resync = self.target_revision == Some(revision);
    }

    pub fn observe(
        &mut self,
        expected: Option<ReplicaDigests>,
        observed: ReplicaDigests,
    ) -> AttestationDecision {
        if expected == Some(observed) {
            self.reset();
            return AttestationDecision::Matching;
        }
        if !expected.is_some_and(|expected| expected.revision == observed.revision) {
            self.reset();
            return AttestationDecision::Stale;
        }
        if self.target_revision != Some(observed.revision) {
            self.target_revision = Some(observed.revision);
            self.mismatch_count = 1;
            self.awaiting_post_resync = false;
            return AttestationDecision::Recover;
        }
        if self.awaiting_post_resync {
            self.awaiting_post_resync = false;
            self.mismatch_count = self.mismatch_count.saturating_add(1);
            if self.mismatch_count >= 2 {
                return AttestationDecision::Halt;
            }
        }
        AttestationDecision::Recover
    }
}

impl Message {
    /// Out-of-line: the en/decode jump tables must not inline into the
    /// replication futures — growing this enum while they were inlined
    /// produced mid-instruction hardfaults on the central.
    #[inline(never)]
    pub fn encode(self) -> SplitAppData {
        let mut out = [0u8; SPLIT_APP_MSG_MAX];
        out[0] = VERSION;
        let len = match self {
            Message::Begin {
                generation,
                revision,
                cell_count,
                scene_count,
                scene_policy,
                sample_time_ms,
                mutable,
                output_mode,
            } => {
                out[1] = TAG_BEGIN;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                out[7] = cell_count;
                put_u64(&mut out, 8, sample_time_ms);
                out[16] = mutable.output_enabled as u8;
                out[17] = mutable.output_brightness;
                out[18] = mutable.background.enabled as u8;
                out[19] = mutable.background.hue;
                out[20] = mutable.background.saturation;
                out[21] = mutable.background.value;
                out[22] = mutable.background.speed;
                // Pack the two-value mode into the high bit of speed's wire
                // byte; speed itself remains lossless in the context packet's
                // spare indicator byte below.
                if mutable.background.mode == BackgroundMode::Breathe {
                    out[18] |= 0x80;
                }
                out[23] = scene_count;
                out[24] = match scene_policy {
                    LayerPolicy::EffectiveOnly => 0,
                    LayerPolicy::ActiveStack => 1,
                };
                out[25] = match output_mode {
                    OutputMode::AlwaysOn => 0,
                    OutputMode::AlwaysOff => 1,
                    OutputMode::PoweredOnly => 2,
                };
                BEGIN_LEN
            }
            Message::WakeLayers {
                generation,
                revision,
                wake_layers,
            } => {
                out[1] = TAG_WAKE_LAYERS;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                put_u64(&mut out, 7, wake_layers);
                WAKE_LAYERS_LEN
            }
            Message::Context {
                generation,
                revision,
                context,
                batteries,
            } => {
                out[1] = TAG_CONTEXT;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                // Bytes 7..17 used to carry layer state. Keep them reserved
                // and zero so version-10 packet lengths and tags remain wire
                // compatible while layer activity leaves this protocol.
                out[17] = indicators(context.indicators);
                put_battery(&mut out, 18, batteries.left);
                put_battery(&mut out, 20, batteries.right);
                out[22] = context.powered as u8;
                out[23] = context.bonded_slots;
                CONTEXT_LEN
            }
            Message::ContextUpdate {
                generation,
                revision,
                context,
                batteries,
            } => {
                out[1] = TAG_CONTEXT_UPDATE;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                // Reserved former layer-state bytes; see `Context` above.
                out[17] = indicators(context.indicators);
                put_battery(&mut out, 18, batteries.left);
                put_battery(&mut out, 20, batteries.right);
                out[22] = context.powered as u8;
                out[23] = context.bonded_slots;
                CONTEXT_UPDATE_LEN
            }
            Message::Extension {
                generation,
                revision,
                extension,
                params,
            } => {
                out[1] = TAG_EXTENSION;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                if let Some(extension) = extension {
                    out[7] = 1;
                    out[8] = extension.effect;
                    out[9] = extension.palette;
                    out[10] = extension.value;
                    out[11] = extension.speed;
                }
                // A zero length means "no parameters"; the values array is
                // fixed-size so the packet length never varies.
                if let Some(params) = params {
                    let values = params.values();
                    out[12] = values.len() as u8;
                    out[13] = params.effect;
                    out[14..14 + values.len()].copy_from_slice(values);
                }
                EXTENSION_LEN
            }
            Message::ExtensionOverlay {
                generation,
                revision,
                overlay,
                params,
            } => {
                out[1] = TAG_EXTENSION_OVERLAY;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                if let Some(effect) = overlay {
                    out[7] = 1;
                    out[8] = effect;
                }
                if let Some(params) = params {
                    let values = params.values();
                    out[9] = values.len() as u8;
                    out[10] = params.effect;
                    out[11..11 + values.len()].copy_from_slice(values);
                }
                EXTENSION_OVERLAY_LEN
            }
            Message::Cell {
                generation,
                revision,
                cell,
            } => {
                out[1] = TAG_CELL;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                out[7] = cell.slot.0 as u8;
                let (kind, color, period_ms, phase_ms, auxiliary) = match cell.effect {
                    BuiltinEffect::Solid { color } => (0, color, 0, 0, 0),
                    BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty,
                    } => (1, color, period_ms, phase_ms, duty as u16),
                    BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms,
                    } => (2, color, period_ms, phase_ms, step_ms),
                };
                out[8] = kind;
                out[9..12].copy_from_slice(&[color.r, color.g, color.b]);
                put_u32(&mut out, 12, period_ms);
                put_u32(&mut out, 16, phase_ms);
                put_u16(&mut out, 20, auxiliary);
                put_u32(&mut out, 22, cell.ttl_ms.map(NonZeroU32::get).unwrap_or(0));
                CELL_LEN
            }
            Message::SceneCell {
                generation,
                revision,
                cell,
            } => {
                out[1] = TAG_SCENE_CELL;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                out[7] = cell.layer;
                out[8] = cell.slot.0 as u8;
                let (kind, color, period_ms, phase_ms, auxiliary) = match cell.effect {
                    BuiltinEffect::Solid { color } => (0, color, 0, 0, 0),
                    BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty,
                    } => (1, color, period_ms, phase_ms, duty as u16),
                    BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms,
                    } => (2, color, period_ms, phase_ms, step_ms),
                };
                out[9] = kind;
                out[10..13].copy_from_slice(&[color.r, color.g, color.b]);
                put_u32(&mut out, 13, period_ms);
                put_u32(&mut out, 17, phase_ms);
                put_u16(&mut out, 21, auxiliary);
                SCENE_CELL_LEN
            }
            Message::ConditionalSceneBegin {
                generation,
                revision,
                cell_count,
            } => {
                out[1] = TAG_CONDITIONAL_SCENE_BEGIN;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                out[7] = cell_count;
                CONDITIONAL_SCENE_BEGIN_LEN
            }
            Message::ConditionalSceneCell {
                generation,
                revision,
                cell,
            } => {
                out[1] = TAG_CONDITIONAL_SCENE_CELL;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                let (kind, color, period_ms, phase_ms, auxiliary) = match cell.effect {
                    BuiltinEffect::Solid { color } => (0, color, 0, 0, 0),
                    BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty,
                    } => (1, color, period_ms, phase_ms, duty as u16),
                    BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms,
                    } => (2, color, period_ms, phase_ms, step_ms),
                };
                out[7] = cell.slot.0 as u8 | (kind & 1) << 7;
                out[8] = cell
                    .conditions
                    .layer
                    .map(|condition| condition.layer & 0x3f | (condition.active as u8) << 6)
                    .unwrap_or(0x3f)
                    | (kind & 2) << 6;
                if let Some(condition) = cell.conditions.battery {
                    let charge = match condition.charge {
                        ChargeCondition::Any => 0,
                        ChargeCondition::Charging => 1,
                        ChargeCondition::Discharging => 2,
                        ChargeCondition::Unknown => 3,
                    };
                    out[9] = condition.node & 0x3f | charge << 6;
                    out[10] = condition.min_level.unwrap_or(u8::MAX);
                    out[11] = condition.max_level.unwrap_or(u8::MAX);
                } else {
                    out[9..12].fill(u8::MAX);
                }
                out[12..15].copy_from_slice(&[color.r, color.g, color.b]);
                put_u32(&mut out, 15, period_ms);
                put_u32(&mut out, 19, phase_ms);
                put_u16(&mut out, 23, auxiliary);
                // A rule gated on the output mode has to carry that gate across
                // the link. Without it the peripheral would see no condition,
                // which reads as "always matches" -- so every mode's rule would
                // fire at once and the last one written would win.
                out[25] = match cell.conditions.output_mode {
                    None => u8::MAX,
                    Some(OutputMode::AlwaysOn) => 0,
                    Some(OutputMode::AlwaysOff) => 1,
                    Some(OutputMode::PoweredOnly) => 2,
                };
                CONDITIONAL_SCENE_CELL_LEN
            }
            Message::ConditionalSceneExt {
                generation,
                revision,
                connection,
                effects,
            } => {
                out[1] = TAG_CONDITIONAL_SCENE_EXT;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                let mut gates = 0u8;
                let connection = connection.unwrap_or_default();
                if let Some(transport) = connection.transport {
                    gates |= 0x80
                        | match transport {
                            ActiveTransport::Usb => 0,
                            ActiveTransport::Ble => 1,
                            ActiveTransport::NoneActive => 2,
                        };
                }
                if let Some(state) = connection.ble_state {
                    gates |= 0x40
                        | (match state {
                            BleState::Advertising => 0,
                            BleState::Connected => 1,
                            BleState::Inactive => 2,
                        } << 2);
                }
                // The two bits this byte had left over. An effects gate that
                // did not cross the link would reach the peripheral as no
                // condition at all, which reads as "always matches" -- both
                // polarities of an effects indicator would light at once.
                if let Some(effects) = effects {
                    gates |= 0x20 | (effects.enabled as u8) << 4;
                }
                out[7] = gates;
                out[8] = connection
                    .profile
                    .map(|profile| 0x80 | (profile & 0x7f))
                    .unwrap_or(0);
                out[9] = connection
                    .bonded
                    .map(|bonded| 0x80 | (bonded.bonded as u8) << 6 | (bonded.slot & 0x3f))
                    .unwrap_or(0);
                out[10] = match connection.usb_connected {
                    None => u8::MAX,
                    Some(connected) => connected as u8,
                };
                CONDITIONAL_SCENE_EXT_LEN
            }
            Message::Commit {
                generation,
                revision,
                cell_count,
                scene_count,
            } => {
                out[1] = TAG_COMMIT;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                out[7] = cell_count;
                out[8] = scene_count;
                COMMIT_LEN
            }
            Message::Ack {
                generation,
                revision,
            } => {
                out[1] = TAG_ACK;
                out[2] = generation;
                put_u32(&mut out, 3, revision);
                ACK_LEN
            }
            Message::EffectHit { slot } => {
                out[1] = TAG_EFFECT_HIT;
                out[2] = slot.0 as u8;
                EFFECT_HIT_LEN
            }
            Message::Attestation {
                generation,
                digests,
            } => {
                out[1] = TAG_ATTESTATION;
                out[2] = generation;
                out[3] = digests.schema;
                put_u32(&mut out, 4, digests.revision);
                put_u32(&mut out, 8, digests.settings);
                put_u32(&mut out, 12, digests.overlay);
                put_u32(&mut out, 16, digests.scenes);
                put_u32(&mut out, 20, digests.conditional_scenes);
                ATTESTATION_LEN
            }
            Message::ReplicaProbe { generation } => {
                out[1] = TAG_REPLICA_PROBE;
                out[2] = generation;
                REPLICA_PROBE_LEN
            }
            Message::StatusRequest { request_id } => {
                out[1] = TAG_STATUS_REQUEST;
                out[2] = request_id;
                STATUS_REQUEST_LEN
            }
            Message::StatusReport {
                request_id,
                applied_revision,
                engine_revision,
                layers,
                powered,
                wake_active,
                effective_output_enabled,
            } => {
                out[1] = TAG_STATUS_REPORT;
                out[2] = request_id;
                out[3] = applied_revision.is_some() as u8;
                put_u32(&mut out, 4, applied_revision.unwrap_or(0));
                put_u32(&mut out, 8, engine_revision);
                out[12] = layers.effective;
                out[13] = layers.default;
                put_u64(&mut out, 14, layers.active_bits());
                out[22] = powered as u8
                    | (wake_active as u8) << 1
                    | (effective_output_enabled as u8) << 2;
                STATUS_REPORT_LEN
            }
            Message::FrameChunkRequest { request_id, offset } => {
                out[1] = TAG_FRAME_CHUNK_REQUEST;
                out[2] = request_id;
                put_u16(&mut out, 3, offset);
                FRAME_CHUNK_REQUEST_LEN
            }
            Message::FrameChunk {
                request_id,
                revision,
                total,
                start,
                len,
                cells,
            } => {
                out[1] = TAG_FRAME_CHUNK;
                out[2] = request_id;
                out[3] = revision.is_some() as u8;
                put_u32(&mut out, 4, revision.unwrap_or(0));
                put_u16(&mut out, 8, total);
                put_u16(&mut out, 10, start);
                out[12] = len;
                for (index, cell) in cells.iter().enumerate() {
                    let at = 13 + index * 3;
                    out[at..at + 3].copy_from_slice(&[cell.r, cell.g, cell.b]);
                }
                FRAME_CHUNK_LEN
            }
            Message::TransportStatus { auto, wired } => {
                out[1] = TAG_TRANSPORT_STATUS;
                out[2] = auto as u8;
                out[3] = wired as u8;
                TRANSPORT_STATUS_LEN
            }
            Message::DebugTrace {
                stage,
                boots,
                rr,
                cause,
            } => {
                out[1] = TAG_DEBUG_TRACE;
                put_u32(&mut out, 2, stage);
                put_u32(&mut out, 6, boots);
                put_u32(&mut out, 10, rr[0]);
                put_u32(&mut out, 14, rr[1]);
                put_u32(&mut out, 18, cause[0]);
                put_u32(&mut out, 22, cause[1]);
                DEBUG_TRACE_LEN
            }
            Message::DebugPanicLoc { len, text } => {
                out[1] = TAG_DEBUG_PANIC_LOC;
                out[2] = len.min(23);
                out[3..26].copy_from_slice(&text);
                DEBUG_PANIC_LOC_LEN
            }
        };
        SplitAppData::new(&out[..len]).expect("semantic lighting packet is bounded")
    }

    #[inline(never)]
    pub fn decode(data: SplitAppData) -> Result<Self, DecodeError> {
        let bytes = data.payload();
        if bytes.first() != Some(&VERSION) {
            return Err(DecodeError::Version);
        }
        let tag = *bytes.get(1).ok_or(DecodeError::Length)?;
        match tag {
            TAG_BEGIN if bytes.len() == BEGIN_LEN => {
                let enabled_and_mode = bytes[18];
                Ok(Message::Begin {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    cell_count: bytes[7],
                    scene_count: bytes[23],
                    scene_policy: match bytes[24] {
                        0 => LayerPolicy::EffectiveOnly,
                        1 => LayerPolicy::ActiveStack,
                        _ => return Err(DecodeError::Value),
                    },
                    sample_time_ms: get_u64(bytes, 8),
                    mutable: StandardMutableState {
                        output_enabled: flag(bytes[16])?,
                        output_brightness: bytes[17],
                        background: BackgroundState {
                            enabled: enabled_and_mode & 0x7f != 0,
                            hue: bytes[19],
                            saturation: bytes[20],
                            value: bytes[21],
                            speed: bytes[22],
                            mode: if enabled_and_mode & 0x80 == 0 {
                                BackgroundMode::Solid
                            } else {
                                BackgroundMode::Breathe
                            },
                        },
                    },
                    output_mode: match bytes[25] {
                        0 => OutputMode::AlwaysOn,
                        1 => OutputMode::AlwaysOff,
                        2 => OutputMode::PoweredOnly,
                        _ => return Err(DecodeError::Value),
                    },
                })
            }
            TAG_WAKE_LAYERS if bytes.len() == WAKE_LAYERS_LEN => Ok(Message::WakeLayers {
                generation: bytes[2],
                revision: get_u32(bytes, 3),
                wake_layers: get_u64(bytes, 7),
            }),
            TAG_CONTEXT if bytes.len() == CONTEXT_LEN => Ok(Message::Context {
                generation: bytes[2],
                revision: get_u32(bytes, 3),
                context: ReplicatedContext {
                    indicators: get_indicators(bytes[17]),
                    powered: flag(bytes[22])?,
                    // Only the central holds bonds, so unlike `connection`
                    // the peripheral cannot read this from its own state.
                    bonded_slots: bytes[23],
                },
                batteries: BatteryPair {
                    left: get_battery(bytes, 18)?,
                    right: get_battery(bytes, 20)?,
                },
            }),
            TAG_CONTEXT_UPDATE if bytes.len() == CONTEXT_UPDATE_LEN => Ok(Message::ContextUpdate {
                generation: bytes[2],
                revision: get_u32(bytes, 3),
                context: ReplicatedContext {
                    indicators: get_indicators(bytes[17]),
                    powered: flag(bytes[22])?,
                    // Only the central holds bonds, so unlike `connection`
                    // the peripheral cannot read this from its own state.
                    bonded_slots: bytes[23],
                },
                batteries: BatteryPair {
                    left: get_battery(bytes, 18)?,
                    right: get_battery(bytes, 20)?,
                },
            }),
            TAG_EXTENSION if bytes.len() == EXTENSION_LEN => {
                let param_len = bytes[12] as usize;
                if param_len > EXTENSION_PARAM_CHUNK {
                    return Err(DecodeError::Value);
                }
                let mut values = [0u8; EXTENSION_PARAM_CHUNK];
                values[..param_len].copy_from_slice(&bytes[14..14 + param_len]);
                Ok(Message::Extension {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    extension: if flag(bytes[7])? {
                        Some(ExtensionState {
                            effect: bytes[8],
                            palette: bytes[9],
                            value: bytes[10],
                            speed: bytes[11],
                        })
                    } else {
                        None
                    },
                    params: (param_len != 0).then_some(ExtensionReplicaParams {
                        effect: bytes[13],
                        len: param_len as u8,
                        values,
                    }),
                })
            }
            TAG_EXTENSION_OVERLAY if bytes.len() == EXTENSION_OVERLAY_LEN => {
                let param_len = bytes[9] as usize;
                if param_len > EXTENSION_PARAM_CHUNK {
                    return Err(DecodeError::Value);
                }
                let mut values = [0u8; EXTENSION_PARAM_CHUNK];
                values[..param_len].copy_from_slice(&bytes[11..11 + param_len]);
                Ok(Message::ExtensionOverlay {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    overlay: flag(bytes[7])?.then_some(bytes[8]),
                    params: (param_len != 0).then_some(ExtensionReplicaParams {
                        effect: bytes[10],
                        len: param_len as u8,
                        values,
                    }),
                })
            }
            TAG_CELL if bytes.len() == CELL_LEN => {
                let slot = bytes[7] as usize;
                if !(LEDS_PER_HALF..TOTAL_LEDS).contains(&slot) {
                    return Err(DecodeError::Value);
                }
                let color = Rgb8::new(bytes[9], bytes[10], bytes[11]);
                let period_ms = get_u32(bytes, 12);
                let phase_ms = get_u32(bytes, 16);
                let auxiliary = get_u16(bytes, 20);
                let effect = match bytes[8] {
                    0 => BuiltinEffect::Solid { color },
                    1 if auxiliary <= 100 => BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty: auxiliary as u8,
                    },
                    2 => BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms: auxiliary,
                    },
                    _ => return Err(DecodeError::Value),
                };
                Ok(Message::Cell {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    cell: OverlayCell {
                        slot: LedSlot(slot as u16),
                        effect,
                        ttl_ms: NonZeroU32::new(get_u32(bytes, 22)),
                    },
                })
            }
            TAG_SCENE_CELL if bytes.len() == SCENE_CELL_LEN => {
                let slot = bytes[8] as usize;
                if !(LEDS_PER_HALF..TOTAL_LEDS).contains(&slot) {
                    return Err(DecodeError::Value);
                }
                let color = Rgb8::new(bytes[10], bytes[11], bytes[12]);
                let period_ms = get_u32(bytes, 13);
                let phase_ms = get_u32(bytes, 17);
                let auxiliary = get_u16(bytes, 21);
                let effect = match bytes[9] {
                    0 => BuiltinEffect::Solid { color },
                    1 if auxiliary <= 100 => BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty: auxiliary as u8,
                    },
                    2 => BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms: auxiliary,
                    },
                    _ => return Err(DecodeError::Value),
                };
                Ok(Message::SceneCell {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    cell: SceneTableCell {
                        layer: bytes[7],
                        slot: LedSlot(slot as u16),
                        effect,
                    },
                })
            }
            TAG_CONDITIONAL_SCENE_BEGIN if bytes.len() == CONDITIONAL_SCENE_BEGIN_LEN => {
                Ok(Message::ConditionalSceneBegin {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    cell_count: bytes[7],
                })
            }
            TAG_CONDITIONAL_SCENE_CELL if bytes.len() == CONDITIONAL_SCENE_CELL_LEN => {
                let slot = (bytes[7] & 0x7f) as usize;
                if !(LEDS_PER_HALF..TOTAL_LEDS).contains(&slot) {
                    return Err(DecodeError::Value);
                }
                let layer_id = bytes[8] & 0x3f;
                let layer = if layer_id == 0x3f {
                    None
                } else {
                    Some(LayerCondition {
                        layer: layer_id,
                        active: bytes[8] & 0x40 != 0,
                    })
                };
                let battery = if bytes[9] == u8::MAX {
                    None
                } else {
                    Some(BatteryCondition {
                        node: bytes[9] & 0x3f,
                        min_level: (bytes[10] != u8::MAX).then_some(bytes[10]),
                        max_level: (bytes[11] != u8::MAX).then_some(bytes[11]),
                        charge: match bytes[9] >> 6 {
                            0 => ChargeCondition::Any,
                            1 => ChargeCondition::Charging,
                            2 => ChargeCondition::Discharging,
                            3 => ChargeCondition::Unknown,
                            _ => return Err(DecodeError::Value),
                        },
                    })
                };
                let color = Rgb8::new(bytes[12], bytes[13], bytes[14]);
                let period_ms = get_u32(bytes, 15);
                let phase_ms = get_u32(bytes, 19);
                let auxiliary = get_u16(bytes, 23);
                let kind = bytes[7] >> 7 | (bytes[8] >> 7) << 1;
                let effect = match kind {
                    0 => BuiltinEffect::Solid { color },
                    1 if auxiliary <= 100 => BuiltinEffect::Blink {
                        color,
                        period_ms,
                        phase_ms,
                        duty: auxiliary as u8,
                    },
                    2 => BuiltinEffect::Breathe {
                        color,
                        period_ms,
                        phase_ms,
                        step_ms: auxiliary,
                    },
                    _ => return Err(DecodeError::Value),
                };
                Ok(Message::ConditionalSceneCell {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    cell: RuntimeConditionalSceneCell {
                        conditions: ConditionSet {
                            layer,
                            battery,
                            // The split conditional-cell wire form predates
                            // these predicates and carries neither.
                            layers: None,
                            indicators: None,
                            maintenance: None,
                            split_transport: None,
                            output_mode: match bytes[25] {
                                0 => Some(OutputMode::AlwaysOn),
                                1 => Some(OutputMode::AlwaysOff),
                                2 => Some(OutputMode::PoweredOnly),
                                u8::MAX => None,
                                _ => return Err(DecodeError::Value),
                            },
                            // Both arrive in the trailing ConditionalSceneExt
                            // packet, which is sent when either is present.
                            connection: None,
                            effects: None,
                        },
                        slot: LedSlot(slot as u16),
                        effect,
                    },
                })
            }
            TAG_CONDITIONAL_SCENE_EXT if bytes.len() == CONDITIONAL_SCENE_EXT_LEN => {
                let gates = bytes[7];
                let transport = if gates & 0x80 != 0 {
                    Some(match gates & 0x03 {
                        0 => ActiveTransport::Usb,
                        1 => ActiveTransport::Ble,
                        2 => ActiveTransport::NoneActive,
                        _ => return Err(DecodeError::Value),
                    })
                } else {
                    None
                };
                let ble_state = if gates & 0x40 != 0 {
                    Some(match (gates >> 2) & 0x03 {
                        0 => BleState::Advertising,
                        1 => BleState::Connected,
                        2 => BleState::Inactive,
                        _ => return Err(DecodeError::Value),
                    })
                } else {
                    None
                };
                let profile = if bytes[8] & 0x80 != 0 {
                    Some(bytes[8] & 0x7f)
                } else {
                    None
                };
                let bonded = (bytes[9] & 0x80 != 0).then(|| BondedSlotCondition {
                    slot: bytes[9] & 0x3f,
                    bonded: bytes[9] & 0x40 != 0,
                });
                let usb_connected = match bytes[10] {
                    0 => Some(false),
                    1 => Some(true),
                    u8::MAX => None,
                    _ => return Err(DecodeError::Value),
                };
                let connection = (transport.is_some()
                    || profile.is_some()
                    || ble_state.is_some()
                    || bonded.is_some()
                    || usb_connected.is_some())
                .then_some(ConnectionCondition {
                    transport,
                    profile,
                    ble_state,
                    bonded,
                    usb_connected,
                });
                Ok(Message::ConditionalSceneExt {
                    generation: bytes[2],
                    revision: get_u32(bytes, 3),
                    connection,
                    effects: (gates & 0x20 != 0).then_some(EffectsCondition {
                        enabled: gates & 0x10 != 0,
                    }),
                })
            }
            TAG_COMMIT if bytes.len() == COMMIT_LEN => Ok(Message::Commit {
                generation: bytes[2],
                revision: get_u32(bytes, 3),
                cell_count: bytes[7],
                scene_count: bytes[8],
            }),
            TAG_ACK if bytes.len() == ACK_LEN => Ok(Message::Ack {
                generation: bytes[2],
                revision: get_u32(bytes, 3),
            }),
            TAG_EFFECT_HIT if bytes.len() == EFFECT_HIT_LEN && bytes[2] < TOTAL_LEDS as u8 => {
                Ok(Message::EffectHit {
                    slot: LedSlot(bytes[2] as u16),
                })
            }
            TAG_ATTESTATION if bytes.len() == ATTESTATION_LEN => Ok(Message::Attestation {
                generation: bytes[2],
                digests: ReplicaDigests {
                    schema: bytes[3],
                    revision: get_u32(bytes, 4),
                    settings: get_u32(bytes, 8),
                    overlay: get_u32(bytes, 12),
                    scenes: get_u32(bytes, 16),
                    conditional_scenes: get_u32(bytes, 20),
                },
            }),
            TAG_REPLICA_PROBE if bytes.len() == REPLICA_PROBE_LEN => Ok(Message::ReplicaProbe {
                generation: bytes[2],
            }),
            TAG_STATUS_REQUEST if bytes.len() == STATUS_REQUEST_LEN => Ok(Message::StatusRequest {
                request_id: bytes[2],
            }),
            TAG_STATUS_REPORT if bytes.len() == STATUS_REPORT_LEN => {
                let has_revision = flag(bytes[3])?;
                if bytes[22] & !0x07 != 0 {
                    return Err(DecodeError::Value);
                }
                Ok(Message::StatusReport {
                    request_id: bytes[2],
                    applied_revision: has_revision.then(|| get_u32(bytes, 4)),
                    engine_revision: get_u32(bytes, 8),
                    layers: LayerState::new(bytes[12], bytes[13], get_u64(bytes, 14)),
                    powered: bytes[22] & 1 != 0,
                    wake_active: bytes[22] & 2 != 0,
                    effective_output_enabled: bytes[22] & 4 != 0,
                })
            }
            TAG_FRAME_CHUNK_REQUEST if bytes.len() == FRAME_CHUNK_REQUEST_LEN => {
                Ok(Message::FrameChunkRequest {
                    request_id: bytes[2],
                    offset: get_u16(bytes, 3),
                })
            }
            TAG_FRAME_CHUNK if bytes.len() == FRAME_CHUNK_LEN => {
                let has_revision = flag(bytes[3])?;
                let len = bytes[12];
                if len as usize > FRAME_CHUNK_CELLS {
                    return Err(DecodeError::Value);
                }
                let mut cells = [Rgb8::BLACK; FRAME_CHUNK_CELLS];
                for (index, cell) in cells.iter_mut().enumerate() {
                    let at = 13 + index * 3;
                    *cell = Rgb8::new(bytes[at], bytes[at + 1], bytes[at + 2]);
                }
                Ok(Message::FrameChunk {
                    request_id: bytes[2],
                    revision: has_revision.then(|| get_u32(bytes, 4)),
                    total: get_u16(bytes, 8),
                    start: get_u16(bytes, 10),
                    len,
                    cells,
                })
            }
            TAG_TRANSPORT_STATUS if bytes.len() == TRANSPORT_STATUS_LEN => {
                Ok(Message::TransportStatus {
                    auto: flag(bytes[2])?,
                    wired: flag(bytes[3])?,
                })
            }
            TAG_DEBUG_TRACE if bytes.len() == DEBUG_TRACE_LEN => Ok(Message::DebugTrace {
                stage: get_u32(bytes, 2),
                boots: get_u32(bytes, 6),
                rr: [get_u32(bytes, 10), get_u32(bytes, 14)],
                cause: [get_u32(bytes, 18), get_u32(bytes, 22)],
            }),
            TAG_DEBUG_PANIC_LOC if bytes.len() == DEBUG_PANIC_LOC_LEN => {
                let mut text = [0u8; 23];
                text.copy_from_slice(&bytes[3..26]);
                Ok(Message::DebugPanicLoc {
                    len: bytes[2].min(23),
                    text,
                })
            }
            TAG_BEGIN
            | TAG_CONTEXT
            | TAG_CELL
            | TAG_COMMIT
            | TAG_ACK
            | TAG_SCENE_CELL
            | TAG_EXTENSION
            | TAG_EXTENSION_OVERLAY
            | TAG_CONDITIONAL_SCENE_BEGIN
            | TAG_CONDITIONAL_SCENE_CELL
            | TAG_CONDITIONAL_SCENE_EXT
            | TAG_EFFECT_HIT
            | TAG_CONTEXT_UPDATE
            | TAG_ATTESTATION
            | TAG_REPLICA_PROBE
            | TAG_STATUS_REQUEST
            | TAG_STATUS_REPORT
            | TAG_FRAME_CHUNK_REQUEST
            | TAG_FRAME_CHUNK
            | TAG_TRANSPORT_STATUS
            | TAG_DEBUG_TRACE
            | TAG_DEBUG_PANIC_LOC => Err(DecodeError::Length),
            _ => Err(DecodeError::Tag),
        }
    }
}

/// Best-effort delivery for a central-half key hit. Effect hits are ephemeral:
/// dropping one while the split queue is saturated is preferable to delaying
/// matrix-event processing or an atomic lighting snapshot.
///
/// Nothing drains the outbound queue while there is no peripheral session, so
/// hits are refused outright when the link is down. Without that gate every
/// left-half keystroke typed while the right half is disconnected consumes a
/// slot permanently, and a hundred-odd of them leave no room for the snapshot
/// the reconnect immediately asks for.
pub fn try_queue_effect_hit(slot: LedSlot) -> bool {
    // Reading the watch directly rather than through a receiver: both of the
    // two receiver slots already belong to the halves' replication tasks.
    rmk::split_app::SPLIT_APP_LINK.try_get() == Some(true)
        && slot.index() < LEDS_PER_HALF
        && rmk::split_app::SPLIT_APP_TX
            .try_send(Message::EffectHit { slot }.encode())
            .is_ok()
}

struct Fnv32(u32);

impl Fnv32 {
    const OFFSET: u32 = 0x811c_9dc5;
    const PRIME: u32 = 0x0100_0193;

    fn domain(domain: u8) -> Self {
        let mut hash = Self(Self::OFFSET);
        hash.byte(LIGHTING_REPLICA_DIGEST_SCHEMA_V1);
        hash.byte(domain);
        hash
    }

    fn byte(&mut self, value: u8) {
        self.0 ^= value as u32;
        self.0 = self.0.wrapping_mul(Self::PRIME);
    }

    fn bytes(&mut self, values: &[u8]) {
        for value in values {
            self.byte(*value);
        }
    }

    fn u16(&mut self, value: u16) {
        self.bytes(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }
}

fn hash_effect(hash: &mut Fnv32, effect: BuiltinEffect) {
    let (kind, color, period_ms, phase_ms, auxiliary) = match effect {
        BuiltinEffect::Solid { color } => (0, color, 0, 0, 0),
        BuiltinEffect::Blink {
            color,
            period_ms,
            phase_ms,
            duty,
        } => (1, color, period_ms, phase_ms, duty as u16),
        BuiltinEffect::Breathe {
            color,
            period_ms,
            phase_ms,
            step_ms,
        } => (2, color, period_ms, phase_ms, step_ms),
    };
    hash.byte(kind);
    hash.bytes(&[color.r, color.g, color.b]);
    hash.u32(period_ms);
    hash.u32(phase_ms);
    hash.u16(auxiliary);
}

fn hash_params(hash: &mut Fnv32, params: Option<ExtensionReplicaParams>) {
    hash.byte(params.is_some() as u8);
    if let Some(params) = params {
        hash.byte(params.effect);
        hash.byte(params.values().len() as u8);
        hash.bytes(params.values());
    }
}

fn hash_conditions(hash: &mut Fnv32, conditions: ConditionSet) {
    hash.byte(conditions.layer.is_some() as u8);
    if let Some(layer) = conditions.layer {
        hash.bytes(&[layer.layer, layer.active as u8]);
    }
    hash.byte(conditions.battery.is_some() as u8);
    if let Some(battery) = conditions.battery {
        hash.bytes(&[
            battery.node,
            battery.min_level.is_some() as u8,
            battery.min_level.unwrap_or(0),
            battery.max_level.is_some() as u8,
            battery.max_level.unwrap_or(0),
            match battery.charge {
                ChargeCondition::Any => 0,
                ChargeCondition::Charging => 1,
                ChargeCondition::Discharging => 2,
                ChargeCondition::Unknown => 3,
            },
        ]);
    }
    hash.byte(conditions.connection.is_some() as u8);
    if let Some(connection) = conditions.connection {
        hash.byte(connection.transport.is_some() as u8);
        if let Some(transport) = connection.transport {
            hash.byte(match transport {
                ActiveTransport::Usb => 0,
                ActiveTransport::Ble => 1,
                ActiveTransport::NoneActive => 2,
            });
        }
        hash.byte(connection.profile.is_some() as u8);
        hash.byte(connection.profile.unwrap_or(0));
        hash.byte(connection.ble_state.is_some() as u8);
        if let Some(state) = connection.ble_state {
            hash.byte(match state {
                BleState::Advertising => 0,
                BleState::Connected => 1,
                BleState::Inactive => 2,
            });
        }
        hash.byte(connection.bonded.is_some() as u8);
        if let Some(bonded) = connection.bonded {
            hash.bytes(&[bonded.slot, bonded.bonded as u8]);
        }
        hash.byte(connection.usb_connected.is_some() as u8);
        hash.byte(connection.usb_connected.unwrap_or(false) as u8);
    }
    hash.byte(conditions.output_mode.is_some() as u8);
    if let Some(mode) = conditions.output_mode {
        hash.byte(match mode {
            OutputMode::AlwaysOn => 0,
            OutputMode::AlwaysOff => 1,
            OutputMode::PoweredOnly => 2,
        });
    }
    hash.byte(conditions.effects.is_some() as u8);
    if let Some(effects) = conditions.effects {
        hash.byte(effects.enabled as u8);
    }
}

/// Canonical FNV-1a-32 digests of the durable right-half projection.
/// Overlay TTL lifetime, context, clocks, and transport generation are fast
/// state and deliberately excluded.
pub fn replica_digests(
    snapshot: &StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
) -> ReplicaDigests {
    let mut settings = Fnv32::domain(1);
    settings.bytes(&[
        snapshot.mutable.output_enabled as u8,
        snapshot.mutable.output_brightness,
        snapshot.mutable.background.enabled as u8,
        snapshot.mutable.background.hue,
        snapshot.mutable.background.saturation,
        snapshot.mutable.background.value,
        snapshot.mutable.background.speed,
        match snapshot.mutable.background.mode {
            BackgroundMode::Solid => 0,
            BackgroundMode::Breathe => 1,
        },
        match snapshot.output_mode {
            OutputMode::AlwaysOn => 0,
            OutputMode::AlwaysOff => 1,
            OutputMode::PoweredOnly => 2,
        },
        match snapshot.scenes.policy() {
            LayerPolicy::EffectiveOnly => 0,
            LayerPolicy::ActiveStack => 1,
        },
    ]);
    settings.byte(snapshot.extension.is_some() as u8);
    if let Some(extension) = snapshot.extension {
        settings.bytes(&[
            extension.effect,
            extension.palette,
            extension.value,
            extension.speed,
        ]);
    }
    settings.byte(snapshot.extension_layers.is_some() as u8);
    if let Some(layers) = snapshot.extension_layers {
        settings.byte(layers.overlay.is_some() as u8);
        settings.byte(layers.overlay.unwrap_or(0));
    }
    hash_params(&mut settings, snapshot.extension_params);
    hash_params(&mut settings, snapshot.extension_overlay_params);

    let overlay_cells = snapshot
        .overlay
        .as_slice()
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
        .count();
    let mut overlay = Fnv32::domain(2);
    overlay.u16(overlay_cells as u16);
    for slot in LEDS_PER_HALF..TOTAL_LEDS {
        if let Some(cell) = snapshot
            .overlay
            .as_slice()
            .iter()
            .find(|cell| cell.slot.index() == slot)
        {
            overlay.u16(cell.slot.0);
            hash_effect(&mut overlay, cell.effect);
        }
    }

    let scene_cells = snapshot
        .scenes
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
        .count();
    let mut scenes = Fnv32::domain(3);
    scenes.u16(scene_cells as u16);
    for layer in 0..LayerState::CAPACITY {
        for slot in LEDS_PER_HALF..TOTAL_LEDS {
            if let Some(cell) = snapshot
                .scenes
                .iter()
                .find(|cell| cell.layer == layer && cell.slot.index() == slot)
            {
                scenes.bytes(&[cell.layer]);
                scenes.u16(cell.slot.0);
                hash_effect(&mut scenes, cell.effect);
            }
        }
    }

    let conditional_cells = snapshot
        .runtime_conditional_scenes
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
        .count();
    let mut conditional_scenes = Fnv32::domain(4);
    conditional_scenes.u16(conditional_cells as u16);
    for cell in snapshot
        .runtime_conditional_scenes
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
    {
        conditional_scenes.u16(cell.slot.0);
        hash_conditions(&mut conditional_scenes, cell.conditions);
        hash_effect(&mut conditional_scenes, cell.effect);
    }

    ReplicaDigests {
        schema: LIGHTING_REPLICA_DIGEST_SCHEMA_V1,
        revision: snapshot.revision,
        settings: settings.0,
        overlay: overlay.0,
        scenes: scenes.0,
        conditional_scenes: conditional_scenes.0,
    }
}

/// Right-half packet counts for one snapshot transaction.
struct SnapshotCounts {
    overlay_cells: usize,
    scene_cells: usize,
    conditional_scene_cells: usize,
}

fn snapshot_counts(
    snapshot: &StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
) -> SnapshotCounts {
    SnapshotCounts {
        overlay_cells: snapshot
            .overlay
            .as_slice()
            .iter()
            .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
            .count(),
        scene_cells: snapshot
            .scenes
            .iter()
            .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
            .count(),
        conditional_scene_cells: snapshot
            .runtime_conditional_scenes
            .iter()
            .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
            .count(),
    }
}

/// Walk one snapshot transaction's packets in wire order, handing each to
/// `sink`, and stop at the first packet `sink` refuses.
///
/// Reserving space and transmitting share this one walk, so the reservation
/// can never disagree with what the sender goes on to enqueue.
fn walk_snapshot(
    generation: u8,
    snapshot: &StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
    batteries: BatteryPair,
    counts: &SnapshotCounts,
    mut sink: impl FnMut(Message) -> bool,
) -> bool {
    if !sink(Message::Begin {
        generation,
        revision: snapshot.revision,
        cell_count: counts.overlay_cells as u8,
        scene_count: counts.scene_cells as u8,
        scene_policy: snapshot.scenes.policy(),
        sample_time_ms: snapshot.sample_time_ms,
        mutable: snapshot.mutable,
        output_mode: snapshot.output_mode,
    }) || !sink(Message::WakeLayers {
        generation,
        revision: snapshot.revision,
        wake_layers: snapshot.wake_layers,
    }) || !sink(Message::Context {
        generation,
        revision: snapshot.revision,
        context: snapshot.context.into(),
        batteries,
    }) || !sink(Message::Extension {
        generation,
        revision: snapshot.revision,
        extension: snapshot.extension,
        params: snapshot.extension_params,
    }) || !sink(Message::ExtensionOverlay {
        generation,
        revision: snapshot.revision,
        overlay: snapshot.extension_layers.and_then(|state| state.overlay),
        params: snapshot.extension_overlay_params,
    }) {
        return false;
    }
    for &cell in snapshot
        .overlay
        .as_slice()
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
    {
        if !sink(Message::Cell {
            generation,
            revision: snapshot.revision,
            cell,
        }) {
            return false;
        }
    }
    for cell in snapshot
        .scenes
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
    {
        if !sink(Message::SceneCell {
            generation,
            revision: snapshot.revision,
            cell,
        }) {
            return false;
        }
    }
    // These packets are part of the versioned replica snapshot. Both halves
    // must run the same protocol version before the transaction is accepted.
    if !sink(Message::ConditionalSceneBegin {
        generation,
        revision: snapshot.revision,
        cell_count: counts.conditional_scene_cells as u8,
    }) {
        return false;
    }
    for cell in snapshot
        .runtime_conditional_scenes
        .iter()
        .filter(|cell| cell.slot.index() >= LEDS_PER_HALF)
    {
        if !sink(Message::ConditionalSceneCell {
            generation,
            revision: snapshot.revision,
            cell,
        }) {
            return false;
        }
        let conditions = cell.conditions;
        if (conditions.connection.is_some() || conditions.effects.is_some())
            && !sink(Message::ConditionalSceneExt {
                generation,
                revision: snapshot.revision,
                connection: conditions.connection,
                effects: conditions.effects,
            })
        {
            return false;
        }
    }
    sink(Message::Commit {
        generation,
        revision: snapshot.revision,
        cell_count: counts.overlay_cells as u8,
        scene_count: counts.scene_cells as u8,
    })
}

/// How many packets one snapshot transaction takes, or `None` when the
/// peripheral could not stage it at all.
pub fn snapshot_packets(
    snapshot: &StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
    batteries: BatteryPair,
) -> Option<usize> {
    let counts = snapshot_counts(snapshot);
    if counts.overlay_cells > LEDS_PER_HALF
        || counts.scene_cells > SCENE_CAPACITY
        || counts.conditional_scene_cells > RULE_CAPACITY
    {
        return None;
    }
    let mut packets = 0usize;
    walk_snapshot(0, snapshot, batteries, &counts, |_| {
        packets += 1;
        true
    });
    Some(packets)
}

/// Hand packets `from..` of one snapshot transaction to `send`, at most
/// `room` of them, and return the index of the first packet not sent: the
/// transaction's length once the commit has gone.
///
/// A transaction is sent in waves rather than all at once. Its length grows
/// with the right half's lit keys and rules (up to `SCENE_CAPACITY` scene
/// cells and twice `RULE_CAPACITY` rule packets), which can be far more than
/// the split queue holds; reserving the whole transaction up front meant one
/// that did not fit was refused forever, and the peripheral kept its old
/// lights. The packets are the same and in the same order, so the
/// peripheral's staging (which shows nothing until the commit, ignores other
/// traffic and has no deadline) is unchanged. Each wave continues where the
/// last stopped; a refusal by `send` ends a wave, never the transaction, so a
/// full queue cannot leave a partial fill to be retried from the start.
pub fn snapshot_wave(
    generation: u8,
    snapshot: &StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
    batteries: BatteryPair,
    from: usize,
    room: usize,
    mut send: impl FnMut(Message) -> bool,
) -> usize {
    let counts = snapshot_counts(snapshot);
    let mut next = 0usize;
    walk_snapshot(generation, snapshot, batteries, &counts, |message| {
        if next < from {
            next += 1;
            return true;
        }
        if next - from >= room || !send(message) {
            return false;
        }
        next += 1;
        true
    });
    next
}

struct Stage {
    generation: u8,
    snapshot: StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
    expected_overlay_cells: usize,
    expected_scene_cells: usize,
    expected_conditional_scene_cells: Option<usize>,
    wake_layers_received: bool,
    context_received: bool,
    extension_received: bool,
    extension_overlay_received: bool,
    batteries: BatteryPair,
}

/// Why the last staged snapshot died, for the debug relay: site of the
/// abort in the high byte, then abort/complete/begin counts. Assembly loss
/// on the wire and a decode/ordering defect look identical without it.
pub static STAGE_DEBUG: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn stage_note(shift: u32) {
    use core::sync::atomic::Ordering;
    let v = STAGE_DEBUG.load(Ordering::Relaxed);
    let field = ((v >> shift) & 0xff).wrapping_add(1) & 0xff;
    STAGE_DEBUG.store((v & !(0xff << shift)) | (field << shift), Ordering::Relaxed);
}

/// Debug-session probe: bump the byte at `shift` from outside this module.
pub fn stage_note_pub(shift: u32) {
    stage_note(shift);
}

fn stage_abort(site: u32) {
    use core::sync::atomic::Ordering;
    let v = STAGE_DEBUG.load(Ordering::Relaxed);
    let aborts = ((v >> 16) & 0xff).wrapping_add(1) & 0xff;
    STAGE_DEBUG.store(
        (v & 0x0000_ffff) | (site << 24) | (aborts << 16),
        Ordering::Relaxed,
    );
}

pub struct SnapshotStage {
    stage: Option<Stage>,
}

impl SnapshotStage {
    pub const fn new() -> Self {
        Self { stage: None }
    }

    pub fn apply(
        &mut self,
        message: Message,
    ) -> Option<(
        u8,
        StandardReplicaState<OVERLAY_CAPACITY, SCENE_CAPACITY, RULE_CAPACITY>,
        BatteryPair,
    )> {
        match message {
            Message::Begin {
                generation,
                revision,
                cell_count,
                scene_count,
                scene_policy,
                sample_time_ms,
                mutable,
                output_mode,
            } if cell_count as usize <= LEDS_PER_HALF && scene_count as usize <= SCENE_CAPACITY => {
                let mut scenes = SceneTable::new();
                scenes.set_policy(scene_policy);
                self.stage = Some(Stage {
                    generation,
                    snapshot: StandardReplicaState {
                        revision,
                        mutable,
                        output_mode,
                        wake_layers: 0,
                        overlay: OverlayBatch::new(),
                        scenes,
                        runtime_conditional_scenes: RuntimeConditionalSceneTable::new(),
                        context: LightingContext::default(),
                        sample_time_ms,
                        extension: None,
                        extension_layers: None,
                        extension_params: None,
                        extension_overlay_params: None,
                    },
                    expected_overlay_cells: cell_count as usize,
                    expected_scene_cells: scene_count as usize,
                    expected_conditional_scene_cells: None,
                    wake_layers_received: false,
                    context_received: false,
                    extension_received: false,
                    extension_overlay_received: false,
                    batteries: BatteryPair::UNAVAILABLE,
                });
                stage_note(0);
                None
            }
            Message::WakeLayers {
                generation,
                revision,
                wake_layers,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation || stage.snapshot.revision != revision {
                    stage_abort(1);
                    self.stage = None;
                } else {
                    stage.snapshot.wake_layers = wake_layers;
                    stage.wake_layers_received = true;
                }
                None
            }
            Message::Context {
                generation,
                revision,
                context,
                batteries,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation || stage.snapshot.revision != revision {
                    stage_abort(2);
                    self.stage = None;
                    return None;
                }
                context.apply_to(&mut stage.snapshot.context);
                stage.batteries = batteries;
                stage.context_received = true;
                None
            }
            Message::Extension {
                generation,
                revision,
                extension,
                params,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation || stage.snapshot.revision != revision {
                    stage_abort(3);
                    self.stage = None;
                    return None;
                }
                stage.snapshot.extension = extension;
                stage.snapshot.extension_params = params;
                stage.extension_received = true;
                None
            }
            Message::ExtensionOverlay {
                generation,
                revision,
                overlay,
                params,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation || stage.snapshot.revision != revision {
                    stage_abort(4);
                    self.stage = None;
                    return None;
                }
                stage.snapshot.extension_layers = Some(ExtensionLayerState { overlay });
                stage.snapshot.extension_overlay_params = params;
                stage.extension_overlay_received = true;
                None
            }
            Message::Cell {
                generation,
                revision,
                cell,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation
                    || stage.snapshot.revision != revision
                    || stage.snapshot.overlay.as_slice().len() >= stage.expected_overlay_cells
                    || stage
                        .snapshot
                        .overlay
                        .as_slice()
                        .iter()
                        .any(|existing| existing.slot == cell.slot)
                    || stage.snapshot.overlay.push(cell).is_err()
                {
                    stage_abort(5);
                    self.stage = None;
                }
                None
            }
            Message::SceneCell {
                generation,
                revision,
                cell,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation
                    || stage.snapshot.revision != revision
                    || stage.snapshot.scenes.len() >= stage.expected_scene_cells
                    || stage
                        .snapshot
                        .scenes
                        .iter()
                        .any(|existing| existing.layer == cell.layer && existing.slot == cell.slot)
                    || stage.snapshot.scenes.set(cell).is_err()
                {
                    stage_abort(6);
                    self.stage = None;
                }
                None
            }
            Message::ConditionalSceneBegin {
                generation,
                revision,
                cell_count,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation
                    || stage.snapshot.revision != revision
                    || cell_count as usize > RULE_CAPACITY
                {
                    stage_abort(7);
                    self.stage = None;
                } else {
                    stage.expected_conditional_scene_cells = Some(cell_count as usize);
                    stage.snapshot.runtime_conditional_scenes.clear();
                }
                None
            }
            Message::ConditionalSceneCell {
                generation,
                revision,
                cell,
            } => {
                let stage = self.stage.as_mut()?;
                if stage.generation != generation
                    || stage.snapshot.revision != revision
                    || stage
                        .expected_conditional_scene_cells
                        .is_none_or(|expected| {
                            stage.snapshot.runtime_conditional_scenes.len() >= expected
                        })
                    || stage
                        .snapshot
                        .runtime_conditional_scenes
                        .push(cell)
                        .is_err()
                {
                    stage_abort(8);
                    self.stage = None;
                }
                None
            }
            Message::ConditionalSceneExt {
                generation,
                revision,
                connection,
                effects,
            } => {
                let stage = self.stage.as_mut()?;
                let amended = stage.generation == generation
                    && stage.snapshot.revision == revision
                    && stage
                        .snapshot
                        .runtime_conditional_scenes
                        .amend_last_conditions(|conditions| {
                            conditions.connection = connection;
                            conditions.effects = effects;
                        })
                        .is_ok();
                if !amended {
                    stage_abort(9);
                    self.stage = None;
                }
                None
            }
            Message::Commit {
                generation,
                revision,
                cell_count,
                scene_count,
            } => {
                let valid = self.stage.as_ref().is_some_and(|stage| {
                    stage.generation == generation
                        && stage.snapshot.revision == revision
                        && stage.wake_layers_received
                        && stage.context_received
                        && stage.extension_received
                        && stage.extension_overlay_received
                        && stage.expected_overlay_cells == cell_count as usize
                        && stage.expected_scene_cells == scene_count as usize
                        && stage.snapshot.overlay.as_slice().len() == stage.expected_overlay_cells
                        && stage.snapshot.scenes.len() == stage.expected_scene_cells
                        && stage
                            .expected_conditional_scene_cells
                            .is_none_or(|expected| {
                                stage.snapshot.runtime_conditional_scenes.len() == expected
                            })
                });
                if valid {
                    self.stage
                        .take()
                        .map(|stage| (stage.generation, stage.snapshot, stage.batteries))
                } else {
                    stage_abort(12);
                    self.stage = None;
                    None
                }
            }
            Message::Ack { .. }
            | Message::EffectHit { .. }
            | Message::Attestation { .. }
            | Message::ReplicaProbe { .. }
            | Message::StatusRequest { .. }
            | Message::StatusReport { .. }
            | Message::FrameChunkRequest { .. }
            | Message::FrameChunk { .. }
            | Message::TransportStatus { .. }
            | Message::DebugTrace { .. }
            | Message::DebugPanicLoc { .. }
            | Message::ContextUpdate { .. } => None,
            Message::Begin { .. } => {
                stage_note(8);
                None
            }
        }
    }

    pub fn reset(&mut self) {
        self.stage = None;
    }
}

fn flag(value: u8) -> Result<bool, DecodeError> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(DecodeError::Value),
    }
}

fn indicators(value: IndicatorState) -> u8 {
    value.num_lock as u8
        | (value.caps_lock as u8) << 1
        | (value.scroll_lock as u8) << 2
        | (value.compose as u8) << 3
        | (value.kana as u8) << 4
}

fn get_indicators(value: u8) -> IndicatorState {
    IndicatorState {
        num_lock: value & 1 != 0,
        caps_lock: value & 2 != 0,
        scroll_lock: value & 4 != 0,
        compose: value & 8 != 0,
        kana: value & 16 != 0,
    }
}

fn put_battery(out: &mut [u8], at: usize, status: BatteryStatus) {
    let (state, level) = match status {
        BatteryStatus::Unavailable => (0, None),
        BatteryStatus::Available {
            charge_state: ChargeState::Charging,
            level,
        } => (1, level),
        BatteryStatus::Available {
            charge_state: ChargeState::Discharging,
            level,
        } => (2, level),
        BatteryStatus::Available {
            charge_state: ChargeState::Unknown,
            level,
        } => (3, level),
    };
    out[at] = state;
    out[at + 1] = level.unwrap_or(u8::MAX);
}

fn get_battery(bytes: &[u8], at: usize) -> Result<BatteryStatus, DecodeError> {
    let level = match bytes[at + 1] {
        u8::MAX => None,
        level if level <= 100 => Some(level),
        _ => return Err(DecodeError::Value),
    };
    Ok(match bytes[at] {
        0 if level.is_none() => BatteryStatus::Unavailable,
        1 => BatteryStatus::Available {
            charge_state: ChargeState::Charging,
            level,
        },
        2 => BatteryStatus::Available {
            charge_state: ChargeState::Discharging,
            level,
        },
        3 => BatteryStatus::Available {
            charge_state: ChargeState::Unknown,
            level,
        },
        _ => return Err(DecodeError::Value),
    })
}

fn put_u16(out: &mut [u8], at: usize, value: u16) {
    out[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn get_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn get_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn put_u64(out: &mut [u8], at: usize, value: u64) {
    out[at..at + 8].copy_from_slice(&value.to_le_bytes());
}

fn get_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}
