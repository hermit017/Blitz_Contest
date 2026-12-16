use crate::types::{Action, GameConfig, GameResult, PlayerId, SlotRoll};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

pub const REPLAY_FORMAT_VERSION: u32 = 1;

/// Tagged JSONL record enabling streaming deterministic replay storage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "record_type", rename_all = "snake_case")]
pub enum ReplayRecord {
    Header(ReplayHeader),
    Turn(ReplayTurn),
    Footer(ReplayFooter),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayHeader {
    pub format_version: u32,
    pub seed: u64,
    pub config: GameConfig,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayTurn {
    pub turn: u32,
    pub slot: SlotRoll,
    pub actions: [(PlayerId, Action); 2],
    pub eliminated: Vec<PlayerId>,
    pub state_hash: u64,
    pub result: Option<GameResult>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayFooter {
    pub result: Option<GameResult>,
    pub elimination_order: Vec<Vec<PlayerId>>,
    pub rankings: Vec<PlayerId>,
    pub total_turns: u32,
    pub final_state_hash: u64,
}

/// Complete deterministic replay log for a Blitz Contest match.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReplayLog {
    pub header: ReplayHeader,
    pub turns: Vec<ReplayTurn>,
    pub footer: Option<ReplayFooter>,
}

impl ReplayLog {
    pub fn new(seed: u64, config: GameConfig) -> Self {
        Self {
            header: ReplayHeader {
                format_version: REPLAY_FORMAT_VERSION,
                seed,
                config,
            },
            turns: Vec::new(),
            footer: None,
        }
    }

    pub fn push_turn(&mut self, turn: ReplayTurn) {
        self.turns.push(turn);
    }

    pub fn finalize(&mut self, footer: ReplayFooter) {
        self.footer = Some(footer);
    }

    /// Serialize the replay as newline-delimited JSON (JSONL).
    pub fn to_jsonl(&self) -> Result<String, serde_json::Error> {
        let mut out = String::new();
        out.push_str(&serde_json::to_string(&ReplayRecord::Header(
            self.header.clone(),
        ))?);
        out.push('\n');
        for turn in &self.turns {
            out.push_str(&serde_json::to_string(&ReplayRecord::Turn(turn.clone()))?);
            out.push('\n');
        }
        if let Some(footer) = &self.footer {
            out.push_str(&serde_json::to_string(&ReplayRecord::Footer(
                footer.clone(),
            ))?);
            out.push('\n');
        }
        Ok(out)
    }

    /// Parse a replay from newline-delimited JSON (JSONL).
    pub fn from_jsonl(data: &str) -> Result<Self, String> {
        let mut header: Option<ReplayHeader> = None;
        let mut turns = Vec::new();
        let mut footer: Option<ReplayFooter> = None;

        for (line_no, raw_line) in data.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() {
                continue;
            }
            let rec: ReplayRecord = serde_json::from_str(line)
                .map_err(|e| format!("invalid JSONL on line {}: {}", line_no + 1, e))?;
            match rec {
                ReplayRecord::Header(h) => {
                    if header.is_some() {
                        return Err(format!("duplicate header on line {}", line_no + 1));
                    }
                    header = Some(h);
                }
                ReplayRecord::Turn(t) => turns.push(t),
                ReplayRecord::Footer(f) => footer = Some(f),
            }
        }

        let header = header.ok_or_else(|| "missing replay header".to_string())?;
        Ok(Self {
            header,
            turns,
            footer,
        })
    }

    pub fn write_jsonl<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let jsonl = self.to_jsonl().map_err(|e| e.to_string())?;
        let file = File::create(path).map_err(|e| e.to_string())?;
        let mut writer = BufWriter::new(file);
        writer
            .write_all(jsonl.as_bytes())
            .map_err(|e| e.to_string())?;
        writer.flush().map_err(|e| e.to_string())
    }

    pub fn read_jsonl<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| e.to_string())?;
        let reader = BufReader::new(file);
        let mut buf = String::new();
        for line in reader.lines() {
            buf.push_str(&line.map_err(|e| e.to_string())?);
            buf.push('\n');
        }
        Self::from_jsonl(&buf)
    }
}
