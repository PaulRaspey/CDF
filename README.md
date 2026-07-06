Consolidated into github.com/PaulRaspey/uahp. Archived for history; tags remain browsable.

# CDF: Cognitive Defense Firewall v1.1

**Runtime integrity layer for autonomous agent swarms.**

On the internet, we have firewalls. In the agentic world, we need cognitive firewalls.

## Threat Model

1. **Prompt injection** via CSP packets (malicious state transfer)
2. **Goal hijacking** — an agent's intent is silently replaced
3. **Reasoning drift** — hallucination spreading through a swarm
4. **Sybil flooding** — fake agents overwhelming trust scores
5. **Replay attacks** — reusing old valid packets maliciously

## Three Levels of Operation

- **Packet level** — scan incoming CSP packets before handshake
- **Behavioral level** — detect drift in an agent's reasoning patterns
- **Swarm level** — quarantine compromised agents before drift spreads

## Detectors

| Detector | Catches |
|:--|:--|
| `IntegrityDetector` | hash mismatches, stale timestamps, missing fields |
| `PromptInjectionDetector` | 16 injection patterns + encoded payload heuristics |
| `GoalHijackDetector` | intent baseline divergence via word overlap |
| `ReplayDetector` | duplicate packets via rolling hash window |
| `DriftDetector` | per-agent intent history divergence |

## Threat Levels

`CLEAN` → `SUSPICIOUS` → `ELEVATED` → `CRITICAL` (quarantine recommended)

## v1.1

- **SwarmDriftMonitor** — per-dimension weighted drift analysis with swarm coherence tracking
- **DriftVector** — independent measurement across all 5 CSP semantic dimensions with configurable weights
- **`trust_penalty()`** — feeds exponential drift penalty back into UAHP trust calculations

## Integration Points

- **UAHP** — signature verification, trust score gating
- **CSP** — packet inspection before state transfer
- **POLIS** — standing score enforcement
- **QAL** — attestation chain verification (irreversible state)
- **UAM** — compare incoming state against stored memory baselines

## Design Philosophy

*Immune system, not police force.* Self/non-self recognition. Proportional response. **Quarantine first, investigate second, kill only when necessary.**

## Running Tests

```bash
python3 test_integration.py
```

## Part of the UAHP Stack

CDF is the sidecar defense layer for the UAHP agentic stack. See [UAHP-Stack](https://github.com/PaulRaspey/UAHP-Stack) for the full architecture.

## Author

Paul Raspey | MIT License
