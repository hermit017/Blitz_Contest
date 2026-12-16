use crate::types::{PlayerId, SlotRoll};
use serde::{Deserialize, Serialize};

/// Reserved cheap-talk / negotiation signal packet for future multi-agent experiments.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SignalPacket {
    pub sender: PlayerId,
    pub token: u16,
    pub payload: Option<String>,
}

/// Extension hook executed after a turn's slot roll and before simultaneous move commitment.
///
/// Disabled by default in v1 (`GameConfig::enable_communication = false`).
pub trait CommunicationHook {
    fn on_pre_move(&mut self, turn: u32, slot: SlotRoll) -> Vec<SignalPacket>;
}

/// Default zero-overhead communication hook used in v1.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoOpCommunication;

impl CommunicationHook for NoOpCommunication {
    #[inline]
    fn on_pre_move(&mut self, _turn: u32, _slot: SlotRoll) -> Vec<SignalPacket> {
        Vec::new()
    }
}
