
# --- config.py ---

# ================= BETTING CONFIG (optimized for profitability) =================
EV_USE_NORMALIZED_IMPLIED = True      # Normalize implied probabilities to remove overround

# PROFITABILITY IMPROVEMENTS:
# 1. PHASE 1 OPTIMIZATION: Outcome-specific thresholds based on profitability analysis
OPTIMIZED_THRESHOLDS = {
'H': {
'min_prob': 0.48,      # Higher bar for home bets
'ev_margin': 0.12,     # Stricter EV requirement
'kelly_cap': 0.10,     # More conservative cap
'min_odds': 2.0,       # Avoid heavy favorites
'prob_edge': 0.08,     # Require substantial edge
'max_odds': 25.0       # NEW: Cap extreme longshots
},
'D': {
'min_prob': 0.25,      # Accessible but selective
'ev_margin': 0.08,     # Moderate requirement
'kelly_cap': 0.15,     # Allow larger stakes
'min_odds': 3.0,       # Target value draws
'prob_edge': 0.04,     # Modest edge acceptable
'max_odds': 25.0       # NEW: Cap extreme longshots
},
'A': {
'min_prob': 0.45,      # Similar to home
'ev_margin': 0.10,     # Moderate requirement
'kelly_cap': 0.12,     # Standard stakes
'min_odds': 2.2,       # Slightly higher than home
'prob_edge': 0.06,     # Standard edge
'max_odds': 25.0       # NEW: Cap extreme longshots
}
}

# 2. Dynamic Kelly with performance tracking
MAX_BET_PERCENTAGE = 0.18             # Slightly increased for draw opportunities
BASE_KELLY_MULTIPLIER = 0.5          # Base Kelly multiplier

# 3. PHASE 1: Enhanced market efficiency filters
OVERROUND_THRESHOLD = 1.12            # PHASE 1: Tighter threshold (was 1.15)

# 4. Confidence-based betting (enhanced for Phase 1)
HIGH_CONFIDENCE_MULTIPLIER = 1.5      # Increase stakes for high-confidence bets
LOW_CONFIDENCE_THRESHOLD = 0.6        # Reduce stakes for uncertain predictions

# Legacy constants (kept for compatibility or reference)
EV_MARGIN_THRESHOLD = 0.05
EV_PROB_EDGE_THRESHOLD = 0.03
MIN_PROBABILITY_THRESHOLD = 0.35