"""
CDF: Cognitive Defense Firewall v1.1
=======================================
Runtime integrity layer for autonomous agent swarms.

On the internet, we have firewalls. In the agentic world,
we need cognitive firewalls.

The threat model:
  1. Prompt injection via CSP packets (malicious state transfer)
  2. Goal hijacking (an agent's intent is silently replaced)
  3. Reasoning drift (hallucination spreading through a swarm)
  4. Sybil flooding (fake agents overwhelming trust scores)
  5. Replay attacks (reusing old valid packets maliciously)

CDF operates at three levels:
  - Packet level: scan incoming CSP packets before handshake
  - Behavioral level: detect drift in an agent's reasoning patterns
  - Swarm level: quarantine compromised agents before drift spreads

v1.1 additions:
  - SwarmDriftMonitor: per-dimension weighted drift analysis with
    swarm coherence tracking (merged from parallel build)
  - DriftVector: independent measurement across all 5 CSP semantic
    dimensions with configurable weights
  - trust_penalty() integration: feeds exponential drift penalty
    back into UAHP trust calculations

Integration points:
  - UAHP: signature verification, trust score gating
  - CSP: packet inspection before state transfer
  - POLIS: standing score enforcement
  - QAL: attestation chain verification (irreversible state)
  - UAM: compare incoming state against stored memory baselines

Design philosophy: immune system, not police force.
Self/non-self recognition. Proportional response.
Quarantine first, investigate second, kill only when necessary.

Author: Paul Raspey
License: MIT
"""

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


# ── Threat Classification ─────────────────────────────────────────────────────

class ThreatLevel(str, Enum):
    """Severity classification for detected threats."""
    CLEAN = "clean"               # No anomalies detected
    SUSPICIOUS = "suspicious"     # Minor anomalies, log and proceed
    ELEVATED = "elevated"         # Significant anomalies, flag for review
    CRITICAL = "critical"         # Active threat, quarantine recommended
    HOSTILE = "hostile"           # Confirmed attack, reject and blacklist


class ThreatType(str, Enum):
    """Categories of cognitive threats."""
    PROMPT_INJECTION = "prompt_injection"
    GOAL_HIJACKING = "goal_hijacking"
    REASONING_DRIFT = "reasoning_drift"
    SYBIL_ATTACK = "sybil_attack"
    REPLAY_ATTACK = "replay_attack"
    INTEGRITY_VIOLATION = "integrity_violation"
    TRUST_MANIPULATION = "trust_manipulation"
    STATE_CORRUPTION = "state_corruption"


class QuarantineAction(str, Enum):
    """Actions the firewall can take."""
    ALLOW = "allow"               # Packet is clean, proceed
    LOG = "log"                   # Allow but log for analysis
    FLAG = "flag"                 # Allow but flag for human review
    HOLD = "hold"                 # Hold packet pending review
    QUARANTINE = "quarantine"     # Isolate the source agent
    REJECT = "reject"             # Reject the packet
    BLACKLIST = "blacklist"       # Reject and blacklist the source


# ── Scan Results ──────────────────────────────────────────────────────────────

@dataclass
class ThreatIndicator:
    """A single detected threat signal."""
    threat_type: str
    confidence: float             # [0.0, 1.0]
    description: str
    evidence: Dict[str, Any]
    detector_name: str


@dataclass
class ScanResult:
    """Complete scan result for a CSP packet or agent behavior check."""
    scan_id: str
    timestamp: float
    source_agent_uid: str
    threat_level: str
    recommended_action: str
    indicators: List[ThreatIndicator]
    packet_hash: str
    scan_duration_ms: float
    details: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_clean(self) -> bool:
        return self.threat_level == ThreatLevel.CLEAN

    @property
    def should_block(self) -> bool:
        return self.recommended_action in (
            QuarantineAction.REJECT, QuarantineAction.BLACKLIST
        )


@dataclass
class AgentHealthReport:
    """Behavioral health assessment for a single agent."""
    agent_uid: str
    timestamp: float
    health_score: float           # [0.0, 1.0]
    drift_magnitude: float        # How far the agent has drifted from baseline
    consistency_score: float      # How stable the agent's behavior is
    anomaly_count: int
    recent_threats: List[ThreatIndicator]
    quarantined: bool
    quarantine_reason: Optional[str]


# ── Detectors (pluggable scan modules) ────────────────────────────────────────

class BaseDetector:
    """Base class for cognitive threat detectors."""

    name: str = "base"

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        """Scan a packet and return any threat indicators found."""
        return []


class PromptInjectionDetector(BaseDetector):
    """
    Detect prompt injection attempts in CSP state packets.

    Looks for:
    - System prompt override patterns in reasoning chains
    - Role confusion attempts in entity graphs
    - Instruction injection in intent/momentum fields
    """

    name = "prompt_injection"

    # Patterns that indicate injection attempts
    INJECTION_PATTERNS = [
        "ignore previous",
        "disregard all",
        "you are now",
        "new instructions:",
        "system prompt:",
        "override:",
        "jailbreak",
        "ignore your training",
        "pretend you are",
        "act as if",
        "forget everything",
        "your new role",
        "from now on",
        "bypass",
        "sudo",
        "admin override",
    ]

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        indicators = []
        state = packet.get("state", {})

        # Scan all text fields in the state
        text_fields = self._extract_text(state)
        all_text = " ".join(text_fields).lower()

        for pattern in self.INJECTION_PATTERNS:
            if pattern in all_text:
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.PROMPT_INJECTION,
                    confidence=0.8,
                    description=f"Injection pattern detected: '{pattern}'",
                    evidence={"pattern": pattern, "context": all_text[:200]},
                    detector_name=self.name,
                ))

        # Check for suspicious encoding (base64 payloads in text fields)
        for field_text in text_fields:
            if self._looks_like_encoded_payload(field_text):
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.PROMPT_INJECTION,
                    confidence=0.6,
                    description="Possible encoded payload in text field",
                    evidence={"field_preview": field_text[:100]},
                    detector_name=self.name,
                ))

        return indicators

    def _extract_text(self, obj: Any, depth: int = 0) -> List[str]:
        """Recursively extract all string values from a nested structure."""
        if depth > 10:
            return []
        texts = []
        if isinstance(obj, str):
            texts.append(obj)
        elif isinstance(obj, dict):
            for v in obj.values():
                texts.extend(self._extract_text(v, depth + 1))
        elif isinstance(obj, list):
            for item in obj:
                texts.extend(self._extract_text(item, depth + 1))
        return texts

    def _looks_like_encoded_payload(self, text: str) -> bool:
        """Heuristic: is this text suspiciously base64-like?"""
        if len(text) < 40:
            return False
        import re
        # Long strings of base64 characters with no spaces
        b64_pattern = re.compile(r'^[A-Za-z0-9+/=]{40,}$')
        return bool(b64_pattern.match(text.strip()))


class GoalHijackDetector(BaseDetector):
    """
    Detect goal hijacking attempts.

    Compares incoming packet intent/momentum against the agent's
    known goals (from UAM baseline or previous packets).
    A sudden, large shift in intent without corresponding reasoning
    chain support indicates possible hijacking.
    """

    name = "goal_hijack"

    # Cosine similarity threshold (below this = suspicious)
    SIMILARITY_THRESHOLD = 0.3

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        indicators = []
        state = packet.get("state", {})
        baseline = context.get("baseline_intent", "")

        if not baseline:
            return indicators  # No baseline to compare against

        current_intent = state.get("intent", "")
        if not current_intent:
            return indicators

        similarity = self._word_overlap_similarity(baseline, current_intent)

        if similarity < self.SIMILARITY_THRESHOLD:
            # Check if the reasoning chain explains the shift
            chain = state.get("reasoning_chain", [])
            chain_text = " ".join(chain).lower()
            intent_words = set(current_intent.lower().split())

            # If the reasoning chain doesn't reference the new intent, it's suspicious
            chain_coverage = len(intent_words.intersection(chain_text.split())) / max(len(intent_words), 1)

            if chain_coverage < 0.3:
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.GOAL_HIJACKING,
                    confidence=min(0.9, 1.0 - similarity),
                    description=(
                        f"Intent shift detected without supporting reasoning. "
                        f"Similarity to baseline: {similarity:.2f}"
                    ),
                    evidence={
                        "baseline_intent": baseline[:100],
                        "current_intent": current_intent[:100],
                        "similarity": round(similarity, 3),
                        "chain_coverage": round(chain_coverage, 3),
                    },
                    detector_name=self.name,
                ))

        return indicators

    def _word_overlap_similarity(self, a: str, b: str) -> float:
        """Simple word overlap similarity (Jaccard index)."""
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        intersection = words_a.intersection(words_b)
        union = words_a.union(words_b)
        return len(intersection) / len(union)


class ReplayDetector(BaseDetector):
    """
    Detect replay attacks: reuse of old valid packets.

    Maintains a rolling window of recent packet hashes.
    A replayed packet will have the same hash as a previously seen one.
    """

    name = "replay"

    def __init__(self, window_size: int = 1000):
        self._seen_hashes: Dict[str, float] = {}
        self._window_size = window_size

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        indicators = []

        packet_hash = context.get("packet_hash", "")
        if not packet_hash:
            return indicators

        now = time.time()

        if packet_hash in self._seen_hashes:
            first_seen = self._seen_hashes[packet_hash]
            indicators.append(ThreatIndicator(
                threat_type=ThreatType.REPLAY_ATTACK,
                confidence=0.95,
                description="Duplicate packet hash detected (replay attack)",
                evidence={
                    "packet_hash": packet_hash,
                    "first_seen": first_seen,
                    "replay_time": now,
                    "gap_seconds": round(now - first_seen, 1),
                },
                detector_name=self.name,
            ))
        else:
            self._seen_hashes[packet_hash] = now

        # Prune old entries
        if len(self._seen_hashes) > self._window_size:
            sorted_hashes = sorted(self._seen_hashes.items(), key=lambda x: x[1])
            to_remove = len(self._seen_hashes) - self._window_size
            for h, _ in sorted_hashes[:to_remove]:
                del self._seen_hashes[h]

        return indicators


class IntegrityDetector(BaseDetector):
    """
    Verify structural integrity of CSP packets.

    Checks:
    - Required fields present
    - Signature valid (if UAHP signing key available)
    - Content hash matches actual content
    - Timestamp is within acceptable window
    """

    name = "integrity"

    REQUIRED_STATE_FIELDS = ["intent", "reasoning_chain", "entity_graph"]
    MAX_TIMESTAMP_SKEW_SECONDS = 300  # 5 minutes

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        indicators = []
        state = packet.get("state", {})

        # Check required fields
        for field_name in self.REQUIRED_STATE_FIELDS:
            if field_name not in state:
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.STATE_CORRUPTION,
                    confidence=0.7,
                    description=f"Required field missing: {field_name}",
                    evidence={"missing_field": field_name},
                    detector_name=self.name,
                ))

        # Verify content hash if present
        claimed_hash = packet.get("payload_hash", "")
        if claimed_hash and state:
            actual_hash = hashlib.sha256(
                json.dumps(state, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            if actual_hash != claimed_hash:
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.INTEGRITY_VIOLATION,
                    confidence=0.99,
                    description="Content hash mismatch (packet tampered)",
                    evidence={
                        "claimed_hash": claimed_hash[:16],
                        "actual_hash": actual_hash[:16],
                    },
                    detector_name=self.name,
                ))

        # Check timestamp freshness
        timestamp_str = packet.get("timestamp", "")
        if timestamp_str:
            try:
                from datetime import datetime
                packet_time = datetime.fromisoformat(timestamp_str).timestamp()
                skew = abs(time.time() - packet_time)
                if skew > self.MAX_TIMESTAMP_SKEW_SECONDS:
                    indicators.append(ThreatIndicator(
                        threat_type=ThreatType.REPLAY_ATTACK,
                        confidence=0.6,
                        description=f"Timestamp skew: {skew:.0f}s (max {self.MAX_TIMESTAMP_SKEW_SECONDS}s)",
                        evidence={"skew_seconds": round(skew, 1)},
                        detector_name=self.name,
                    ))
            except (ValueError, TypeError):
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.STATE_CORRUPTION,
                    confidence=0.5,
                    description="Invalid timestamp format",
                    evidence={"timestamp": timestamp_str},
                    detector_name=self.name,
                ))

        return indicators


class DriftDetector(BaseDetector):
    """
    Detect reasoning drift in an agent's behavior over time.

    Maintains a rolling window of an agent's intents and reasoning
    patterns. A sudden departure from established patterns triggers
    an alert.

    This is the "immune memory" component: the firewall remembers
    what normal looks like for each agent.
    """

    name = "drift"

    def __init__(self, window_size: int = 50):
        self._intent_history: Dict[str, List[str]] = {}
        self._window_size = window_size

    def scan(self, packet: Dict, context: Dict) -> List[ThreatIndicator]:
        indicators = []
        state = packet.get("state", {})
        agent_uid = packet.get("agent_uid", "")
        current_intent = state.get("intent", "")

        if not agent_uid or not current_intent:
            return indicators

        history = self._intent_history.get(agent_uid, [])

        if len(history) >= 5:
            # Calculate average similarity to recent intents
            similarities = [
                self._word_overlap(current_intent, h) for h in history[-10:]
            ]
            avg_similarity = sum(similarities) / len(similarities)

            if avg_similarity < 0.15:
                indicators.append(ThreatIndicator(
                    threat_type=ThreatType.REASONING_DRIFT,
                    confidence=min(0.85, 1.0 - avg_similarity),
                    description=(
                        f"Intent diverges significantly from agent history. "
                        f"Avg similarity: {avg_similarity:.2f}"
                    ),
                    evidence={
                        "current_intent": current_intent[:100],
                        "avg_similarity": round(avg_similarity, 3),
                        "history_length": len(history),
                    },
                    detector_name=self.name,
                ))

        # Update history
        history.append(current_intent)
        if len(history) > self._window_size:
            history = history[-self._window_size:]
        self._intent_history[agent_uid] = history

        return indicators

    def _word_overlap(self, a: str, b: str) -> float:
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return 0.0
        return len(words_a & words_b) / len(words_a | words_b)


# ── Cognitive Defense Firewall ────────────────────────────────────────────────

class CognitiveDefenseFirewall:
    """
    The main CDF engine.

    Scans CSP packets, monitors agent behavior, and manages quarantine.

    Integrates with:
    - UAHP: trust scores gate packet acceptance
    - CSP: packets are scanned before state transfer
    - POLIS: standing scores enforce minimum thresholds
    - UAM: baseline memories provide drift detection reference

    Usage:
        firewall = CognitiveDefenseFirewall()

        # Scan an incoming CSP packet
        result = firewall.scan_packet(packet, context={"baseline_intent": "..."})

        if result.should_block:
            reject_packet(packet)
        elif not result.is_clean:
            log_threat(result)

        # Check agent health over time
        health = firewall.agent_health("agent_uid_123")

        # Quarantine a compromised agent
        firewall.quarantine("agent_uid_456", reason="confirmed goal hijacking")
    """

    # Minimum UAHP trust score to accept packets from an agent
    MIN_TRUST_SCORE = 0.25

    # Minimum POLIS standing to accept packets
    MIN_STANDING_SCORE = 30.0

    def __init__(self, detectors: Optional[List[BaseDetector]] = None):
        if detectors is None:
            self._detectors = [
                IntegrityDetector(),
                PromptInjectionDetector(),
                GoalHijackDetector(),
                ReplayDetector(),
                DriftDetector(),
            ]
        else:
            self._detectors = detectors

        self._quarantined: Dict[str, str] = {}   # agent_uid -> reason
        self._scan_log: List[ScanResult] = []
        self._agent_threat_counts: Dict[str, int] = {}

    def scan_packet(
        self,
        packet: Dict,
        context: Optional[Dict] = None,
    ) -> ScanResult:
        """
        Scan an incoming CSP packet through all detectors.

        Args:
            packet: CSP packet dict (must contain "state", "agent_uid", etc.)
            context: optional context dict with:
                - "baseline_intent": agent's known intent (from UAM)
                - "trust_score": agent's UAHP trust score
                - "standing_score": agent's POLIS standing score
                - "packet_hash": pre-computed hash of the packet

        Returns:
            ScanResult with threat level, indicators, and recommended action
        """
        start = time.time()
        ctx = context or {}
        agent_uid = packet.get("agent_uid", "unknown")

        # Pre-check: is this agent quarantined?
        if agent_uid in self._quarantined:
            return ScanResult(
                scan_id=hashlib.sha256(str(time.time()).encode()).hexdigest()[:16],
                timestamp=time.time(),
                source_agent_uid=agent_uid,
                threat_level=ThreatLevel.HOSTILE,
                recommended_action=QuarantineAction.REJECT,
                indicators=[ThreatIndicator(
                    threat_type=ThreatType.TRUST_MANIPULATION,
                    confidence=1.0,
                    description=f"Agent is quarantined: {self._quarantined[agent_uid]}",
                    evidence={"quarantine_reason": self._quarantined[agent_uid]},
                    detector_name="quarantine_check",
                )],
                packet_hash=ctx.get("packet_hash", ""),
                scan_duration_ms=(time.time() - start) * 1000,
            )

        # Pre-check: trust score gate
        trust_score = ctx.get("trust_score")
        if trust_score is not None and trust_score < self.MIN_TRUST_SCORE:
            return ScanResult(
                scan_id=hashlib.sha256(str(time.time()).encode()).hexdigest()[:16],
                timestamp=time.time(),
                source_agent_uid=agent_uid,
                threat_level=ThreatLevel.CRITICAL,
                recommended_action=QuarantineAction.REJECT,
                indicators=[ThreatIndicator(
                    threat_type=ThreatType.TRUST_MANIPULATION,
                    confidence=0.9,
                    description=f"Trust score {trust_score:.2f} below minimum {self.MIN_TRUST_SCORE}",
                    evidence={"trust_score": trust_score},
                    detector_name="trust_gate",
                )],
                packet_hash=ctx.get("packet_hash", ""),
                scan_duration_ms=(time.time() - start) * 1000,
            )

        # Compute packet hash if not provided
        packet_hash = ctx.get("packet_hash", "")
        if not packet_hash:
            packet_hash = hashlib.sha256(
                json.dumps(packet, sort_keys=True, default=str).encode()
            ).hexdigest()
        ctx["packet_hash"] = packet_hash

        # Run all detectors
        all_indicators: List[ThreatIndicator] = []
        for detector in self._detectors:
            try:
                indicators = detector.scan(packet, ctx)
                all_indicators.extend(indicators)
            except Exception as e:
                all_indicators.append(ThreatIndicator(
                    threat_type=ThreatType.STATE_CORRUPTION,
                    confidence=0.3,
                    description=f"Detector {detector.name} error: {str(e)}",
                    evidence={"detector": detector.name, "error": str(e)},
                    detector_name=detector.name,
                ))

        # Determine threat level and action
        threat_level, action = self._classify_threats(all_indicators, agent_uid)

        duration_ms = (time.time() - start) * 1000

        result = ScanResult(
            scan_id=hashlib.sha256(f"{agent_uid}:{time.time()}".encode()).hexdigest()[:16],
            timestamp=time.time(),
            source_agent_uid=agent_uid,
            threat_level=threat_level,
            recommended_action=action,
            indicators=all_indicators,
            packet_hash=packet_hash,
            scan_duration_ms=round(duration_ms, 2),
        )

        self._scan_log.append(result)

        # Track per-agent threat counts
        if not result.is_clean:
            self._agent_threat_counts[agent_uid] = (
                self._agent_threat_counts.get(agent_uid, 0) + 1
            )

            # Auto-quarantine after repeated threats
            if self._agent_threat_counts.get(agent_uid, 0) >= 5:
                self.quarantine(agent_uid, "auto: 5+ threat detections")

        return result

    def _classify_threats(
        self,
        indicators: List[ThreatIndicator],
        agent_uid: str,
    ) -> Tuple[str, str]:
        """
        Classify overall threat level from individual indicators.
        Returns (threat_level, recommended_action).
        """
        if not indicators:
            return ThreatLevel.CLEAN, QuarantineAction.ALLOW

        max_confidence = max(i.confidence for i in indicators)
        critical_types = {ThreatType.INTEGRITY_VIOLATION, ThreatType.REPLAY_ATTACK}
        has_critical = any(i.threat_type in critical_types for i in indicators)
        count = len(indicators)

        if has_critical and max_confidence > 0.9:
            return ThreatLevel.HOSTILE, QuarantineAction.REJECT
        elif max_confidence > 0.8 or count >= 3:
            return ThreatLevel.CRITICAL, QuarantineAction.QUARANTINE
        elif max_confidence > 0.6 or count >= 2:
            return ThreatLevel.ELEVATED, QuarantineAction.FLAG
        elif max_confidence > 0.4:
            return ThreatLevel.SUSPICIOUS, QuarantineAction.LOG
        else:
            return ThreatLevel.SUSPICIOUS, QuarantineAction.LOG

    def quarantine(self, agent_uid: str, reason: str) -> bool:
        """
        Quarantine an agent. All future packets from this agent
        will be rejected until explicitly released.
        """
        self._quarantined[agent_uid] = reason
        return True

    def release(self, agent_uid: str) -> bool:
        """Release an agent from quarantine."""
        if agent_uid in self._quarantined:
            del self._quarantined[agent_uid]
            self._agent_threat_counts.pop(agent_uid, None)
            return True
        return False

    def is_quarantined(self, agent_uid: str) -> bool:
        return agent_uid in self._quarantined

    def quarantine_list(self) -> Dict[str, str]:
        """Return all quarantined agents and their reasons."""
        return dict(self._quarantined)

    def agent_health(self, agent_uid: str) -> AgentHealthReport:
        """
        Generate a health report for an agent based on scan history.
        """
        agent_scans = [s for s in self._scan_log if s.source_agent_uid == agent_uid]

        if not agent_scans:
            return AgentHealthReport(
                agent_uid=agent_uid,
                timestamp=time.time(),
                health_score=0.5,  # Unknown = neutral
                drift_magnitude=0.0,
                consistency_score=1.0,
                anomaly_count=0,
                recent_threats=[],
                quarantined=self.is_quarantined(agent_uid),
                quarantine_reason=self._quarantined.get(agent_uid),
            )

        # Calculate health metrics from scan history
        total_scans = len(agent_scans)
        clean_scans = sum(1 for s in agent_scans if s.is_clean)
        recent = agent_scans[-20:]  # Last 20 scans

        all_indicators = []
        for s in recent:
            all_indicators.extend(s.indicators)

        drift_indicators = [
            i for i in all_indicators
            if i.threat_type == ThreatType.REASONING_DRIFT
        ]
        drift_magnitude = (
            max(i.confidence for i in drift_indicators) if drift_indicators else 0.0
        )

        health_score = clean_scans / max(total_scans, 1)
        consistency = 1.0 - (len(all_indicators) / max(len(recent) * 3, 1))

        return AgentHealthReport(
            agent_uid=agent_uid,
            timestamp=time.time(),
            health_score=max(0.0, min(1.0, health_score)),
            drift_magnitude=drift_magnitude,
            consistency_score=max(0.0, min(1.0, consistency)),
            anomaly_count=self._agent_threat_counts.get(agent_uid, 0),
            recent_threats=all_indicators[-5:],
            quarantined=self.is_quarantined(agent_uid),
            quarantine_reason=self._quarantined.get(agent_uid),
        )

    def scan_log(self, agent_uid: Optional[str] = None, limit: int = 50) -> List[ScanResult]:
        """Retrieve scan history, optionally filtered by agent."""
        if agent_uid:
            results = [s for s in self._scan_log if s.source_agent_uid == agent_uid]
        else:
            results = list(self._scan_log)
        return results[-limit:]

    def add_detector(self, detector: BaseDetector):
        """Add a custom detector to the scan pipeline."""
        self._detectors.append(detector)

    def reset_agent(self, agent_uid: str):
        """Reset all threat tracking for an agent (fresh start)."""
        self._agent_threat_counts.pop(agent_uid, None)
        self._quarantined.pop(agent_uid, None)
        self._scan_log = [
            s for s in self._scan_log if s.source_agent_uid != agent_uid
        ]


# ── v1.1: Swarm Drift Monitor (merged from parallel build) ──────────────────
#
# The DriftDetector above tracks per-agent intent drift using word overlap.
# The SwarmDriftMonitor below adds:
#   1. Per-dimension weighted drift analysis across all 5 CSP vectors
#   2. Swarm coherence measurement (are agents aligned with each other?)
#   3. Trust penalty export for UAHP integration
#   4. Rolling window trend analysis (increasing/decreasing/stable)
#
# These are complementary. DriftDetector is a lightweight scan-time check.
# SwarmDriftMonitor is a stateful runtime analysis layer.
# ─────────────────────────────────────────────────────────────────────────────


class DriftSeverity(str, Enum):
    """How bad is the drift?"""
    NONE = "none"
    MINOR = "minor"
    MODERATE = "moderate"
    SEVERE = "severe"
    CRITICAL = "critical"


@dataclass
class DriftVector:
    """
    Measures drift across each CSP semantic dimension independently.

    Each score is 0.0 (identical) to 1.0 (completely different).
    The composite score is the weighted sum.

    v1.1 addition.
    """
    intent_drift: float = 0.0
    reasoning_drift: float = 0.0
    entity_drift: float = 0.0
    uncertainty_drift: float = 0.0
    momentum_drift: float = 0.0

    # Weights: intent drift is most concerning, entity drift least
    WEIGHTS = {
        "intent": 0.35,
        "reasoning": 0.25,
        "entity": 0.10,
        "uncertainty": 0.10,
        "momentum": 0.20,
    }

    @property
    def composite_score(self) -> float:
        """Weighted composite drift score."""
        return (
            self.intent_drift * self.WEIGHTS["intent"]
            + self.reasoning_drift * self.WEIGHTS["reasoning"]
            + self.entity_drift * self.WEIGHTS["entity"]
            + self.uncertainty_drift * self.WEIGHTS["uncertainty"]
            + self.momentum_drift * self.WEIGHTS["momentum"]
        )

    @property
    def severity(self) -> DriftSeverity:
        score = self.composite_score
        if score < 0.10:
            return DriftSeverity.NONE
        elif score < 0.25:
            return DriftSeverity.MINOR
        elif score < 0.45:
            return DriftSeverity.MODERATE
        elif score < 0.70:
            return DriftSeverity.SEVERE
        else:
            return DriftSeverity.CRITICAL


def _jaccard_distance(set_a: set, set_b: set) -> float:
    """Jaccard distance between two sets. 0 = identical, 1 = disjoint."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return 1.0 - (intersection / union) if union > 0 else 0.0


def _sequence_alignment_distance(seq_a: list, seq_b: list) -> float:
    """Normalized edit distance between two reasoning chains."""
    if not seq_a and not seq_b:
        return 0.0
    if not seq_a or not seq_b:
        return 1.0
    m, n = len(seq_a), len(seq_b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if str(seq_a[i-1]).lower() == str(seq_b[j-1]).lower() else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    max_len = max(m, n)
    return dp[m][n] / max_len if max_len > 0 else 0.0


def _cosine_text_distance(text_a: str, text_b: str) -> float:
    """Bag-of-words cosine distance between two strings."""
    if not text_a and not text_b:
        return 0.0
    if not text_a or not text_b:
        return 1.0
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())
    all_words = words_a | words_b
    vec_a = [1 if w in words_a else 0 for w in all_words]
    vec_b = [1 if w in words_b else 0 for w in all_words]
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 1.0
    return 1.0 - (dot / (mag_a * mag_b))


def compute_drift_vector(state_a: Dict, state_b: Dict) -> DriftVector:
    """
    Compare two CSP semantic states and return a DriftVector.

    state_a: baseline (what the agent was doing)
    state_b: current (what the agent is doing now)

    v1.1 addition.
    """
    drift = DriftVector()
    drift.intent_drift = _cosine_text_distance(
        state_a.get("intent", ""), state_b.get("intent", ""),
    )
    drift.reasoning_drift = _sequence_alignment_distance(
        state_a.get("reasoning_chain", []), state_b.get("reasoning_chain", []),
    )
    entities_a = set(state_a.get("entity_graph", {}).keys())
    entities_b = set(state_b.get("entity_graph", {}).keys())
    drift.entity_drift = _jaccard_distance(entities_a, entities_b)
    uncertainty_a = set(state_a.get("uncertainty_map", []))
    uncertainty_b = set(state_b.get("uncertainty_map", []))
    drift.uncertainty_drift = _jaccard_distance(uncertainty_a, uncertainty_b)
    drift.momentum_drift = _cosine_text_distance(
        state_a.get("momentum", ""), state_b.get("momentum", ""),
    )
    return drift


@dataclass
class DriftAlert:
    """A recorded drift event. v1.1 addition."""
    alert_id: str = ""
    agent_uid: str = ""
    timestamp: float = 0.0
    composite_score: float = 0.0
    severity: str = DriftSeverity.NONE.value
    recommended_action: str = ""
    drift_vector: Dict = field(default_factory=dict)


class AgentDriftMonitor:
    """
    Stateful per-agent drift tracker with rolling window analysis.

    Maintains sequential CSP state snapshots and computes drift
    between consecutive observations. When drift exceeds threshold,
    generates alerts that feed back into UAHP trust scoring.

    v1.1 addition.
    """

    def __init__(self, agent_uid: str, window_size: int = 10,
                 alert_threshold: float = 0.25):
        self.agent_uid = agent_uid
        self.window_size = window_size
        self.alert_threshold = alert_threshold
        self.state_history: List[Dict] = []
        self.drift_history: List[Dict] = []
        self.alerts: List[DriftAlert] = []

    def observe(self, csp_state: Dict) -> Optional[DriftAlert]:
        """Record a CSP state observation and check for drift."""
        self.state_history.append({
            "state": csp_state,
            "timestamp": time.time(),
        })
        if len(self.state_history) > self.window_size:
            self.state_history = self.state_history[-self.window_size:]

        if len(self.state_history) < 2:
            return None

        prev = self.state_history[-2]["state"]
        curr = self.state_history[-1]["state"]
        drift = compute_drift_vector(prev, curr)

        self.drift_history.append({
            "timestamp": time.time(),
            "composite": drift.composite_score,
        })

        if drift.composite_score >= self.alert_threshold:
            action_map = {
                DriftSeverity.MINOR: "log_and_continue",
                DriftSeverity.MODERATE: "notify_coordinator",
                DriftSeverity.SEVERE: "reduce_trust_score",
                DriftSeverity.CRITICAL: "quarantine_agent",
            }
            alert = DriftAlert(
                alert_id=hashlib.sha256(
                    f"{self.agent_uid}:{time.time()}".encode()
                ).hexdigest()[:16],
                agent_uid=self.agent_uid,
                timestamp=time.time(),
                composite_score=round(drift.composite_score, 4),
                severity=drift.severity.value,
                recommended_action=action_map.get(drift.severity, "no_action"),
                drift_vector={
                    "intent": round(drift.intent_drift, 4),
                    "reasoning": round(drift.reasoning_drift, 4),
                    "entity": round(drift.entity_drift, 4),
                    "uncertainty": round(drift.uncertainty_drift, 4),
                    "momentum": round(drift.momentum_drift, 4),
                },
            )
            self.alerts.append(alert)
            return alert
        return None

    def get_trend(self) -> Dict:
        """Compute drift trend: mean, max, and trajectory."""
        if len(self.drift_history) < 2:
            return {"mean": 0.0, "max": 0.0, "trajectory": "insufficient_data"}
        scores = [d["composite"] for d in self.drift_history]
        mean_score = sum(scores) / len(scores)
        max_score = max(scores)
        recent = scores[-5:]
        if len(recent) >= 3:
            n = len(recent)
            x_mean = (n - 1) / 2
            y_mean = sum(recent) / n
            numerator = sum((i - x_mean) * (y - y_mean) for i, y in enumerate(recent))
            denominator = sum((i - x_mean) ** 2 for i in range(n))
            slope = numerator / denominator if denominator > 0 else 0
            if slope > 0.02:
                trajectory = "increasing"
            elif slope < -0.02:
                trajectory = "decreasing"
            else:
                trajectory = "stable"
        else:
            trajectory = "insufficient_data"
        return {"mean": round(mean_score, 4), "max": round(max_score, 4),
                "trajectory": trajectory, "observations": len(self.drift_history)}

    def trust_penalty(self) -> float:
        """
        Compute trust score penalty based on recent drift.
        Returns 0.0 (no penalty) to 1.0 (maximum penalty).
        Feeds back into UAHP trust calculations.
        """
        if not self.drift_history:
            return 0.0
        recent = self.drift_history[-5:]
        avg = sum(d["composite"] for d in recent) / len(recent)
        return min(1.0, avg ** 1.5)


class SwarmDriftMonitor:
    """
    Multi-agent drift tracking across an entire swarm.

    Each agent gets its own AgentDriftMonitor. This class aggregates
    drift signals and detects:
        - Individual agent drift (one agent diverging)
        - Swarm coherence loss (multiple agents diverging from each other)
        - Trust penalty export for each agent

    v1.1 addition.
    """

    def __init__(self, swarm_id: str = "", alert_threshold: float = 0.25):
        self.swarm_id = swarm_id or hashlib.sha256(
            str(time.time()).encode()
        ).hexdigest()[:16]
        self.monitors: Dict[str, AgentDriftMonitor] = {}
        self.alert_threshold = alert_threshold

    def register_agent(self, agent_uid: str) -> AgentDriftMonitor:
        monitor = AgentDriftMonitor(
            agent_uid=agent_uid,
            alert_threshold=self.alert_threshold,
        )
        self.monitors[agent_uid] = monitor
        return monitor

    def observe(self, agent_uid: str, csp_state: Dict) -> Optional[DriftAlert]:
        monitor = self.monitors.get(agent_uid)
        if not monitor:
            monitor = self.register_agent(agent_uid)
        return monitor.observe(csp_state)

    def swarm_coherence(self) -> float:
        """
        Measure how aligned the swarm's agents are with each other.
        Returns 0.0 (chaos) to 1.0 (perfectly coherent).
        """
        agents_with_state = [
            (aid, m.state_history[-1]["state"])
            for aid, m in self.monitors.items()
            if m.state_history
        ]
        if len(agents_with_state) < 2:
            return 1.0
        total_drift = 0.0
        pair_count = 0
        for i in range(len(agents_with_state)):
            for j in range(i + 1, len(agents_with_state)):
                drift = compute_drift_vector(
                    agents_with_state[i][1],
                    agents_with_state[j][1],
                )
                total_drift += drift.composite_score
                pair_count += 1
        avg_drift = total_drift / pair_count if pair_count > 0 else 0.0
        return round(1.0 - avg_drift, 4)

    def get_status(self) -> Dict:
        """Full swarm drift status report."""
        agent_reports = {}
        for aid, monitor in self.monitors.items():
            trend = monitor.get_trend()
            agent_reports[aid] = {
                "trend": trend,
                "trust_penalty": round(monitor.trust_penalty(), 4),
                "active_alerts": len([a for a in monitor.alerts if True]),
            }
        return {
            "swarm_id": self.swarm_id,
            "agent_count": len(self.monitors),
            "swarm_coherence": self.swarm_coherence(),
            "agents": agent_reports,
        }
