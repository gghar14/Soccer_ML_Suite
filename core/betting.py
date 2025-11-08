# --- core/betting.py ---

import numpy as np
import math
from config import OPTIMIZED_THRESHOLDS, MAX_BET_PERCENTAGE, BASE_KELLY_MULTIPLIER

class BettingEvaluator:
    """Enhanced betting evaluation with Kelly criterion and profitability optimizations"""

    def __init__(self):
        self.recent_bets = []
        self.recent_roi_window = 20
        self.performance_history = {'wins': 0, 'losses': 0, 'total_roi': 0.0}
        self.adaptive_multiplier = BASE_KELLY_MULTIPLIER
        self.bets_history = []

    def track_betting_metrics(self):
        """Track additional risk metrics for better risk management"""
        if len(self.bets_history) < 10:
            return {'max_drawdown': 0, 'max_losing_streak': 0, 'volatility': 0, 'risk_adjusted_return': 0}
        
        returns = [bet['return'] for bet in self.bets_history[-50:]]
        cumulative = np.cumsum(returns)
        peak = np.maximum.accumulate(cumulative)
        drawdown = (peak - cumulative) / (peak + 1)
        max_drawdown = float(np.max(drawdown))

        losses = [1 if r < 0 else 0 for r in returns]
        current_streak = max_losing_streak = 0
        for loss in losses:
            if loss:
                current_streak += 1
                max_losing_streak = max(max_losing_streak, current_streak)
            else:
                current_streak = 0
        
        volatility = float(np.std(returns))
        risk_adjusted_return = np.mean(returns) / (volatility + 1e-6)

        return {
            'max_drawdown': max_drawdown,
            'max_losing_streak': max_losing_streak,
            'volatility': volatility,
            'risk_adjusted_return': risk_adjusted_return
        }

    def update_performance(self, bet_result, roi, stake=1.0):
        """Enhanced performance tracking with stake weighting"""
        self.recent_bets.append({'roi': roi, 'stake': stake, 'result': bet_result})
        self.bets_history.append({'roi': roi, 'stake': stake, 'result': bet_result, 'return': roi * stake})

        if len(self.recent_bets) > self.recent_roi_window:
            self.recent_bets.pop(0)

        if roi > 0: self.performance_history['wins'] += 1
        else: self.performance_history['losses'] += 1
        self.performance_history['total_roi'] += roi

    def get_adaptive_kelly_multiplier(self):
        """Enhanced Kelly multiplier with better risk adjustment"""
        if len(self.recent_bets) < 5: return BASE_KELLY_MULTIPLIER

        weights = np.exp(np.linspace(-1, 0, len(self.recent_bets)))
        weighted_roi = float(np.average([b['roi'] for b in self.recent_bets], weights=weights))
        recent_roi = sum(b['roi'] for b in self.recent_bets) / len(self.recent_bets)
        win_rate = sum(1 for b in self.recent_bets if b['roi'] > 0) / len(self.recent_bets)
        risk_metrics = self.track_betting_metrics()
        max_drawdown = risk_metrics.get('max_drawdown', 0)
        losing_streak = risk_metrics.get('max_losing_streak', 0)

        if recent_roi > 0.15 and win_rate > 0.6 and max_drawdown < 0.15: multiplier = min(0.7, BASE_KELLY_MULTIPLIER * 1.3)
        elif recent_roi > 0.05 and win_rate > 0.5 and max_drawdown < 0.20: multiplier = min(0.6, BASE_KELLY_MULTIPLIER * 1.1)
        elif recent_roi < -0.15 or win_rate < 0.3 or losing_streak >= 5: multiplier = max(0.15, BASE_KELLY_MULTIPLIER * 0.4)
        elif recent_roi < -0.05 or win_rate < 0.4 or losing_streak >= 3: multiplier = max(0.25, BASE_KELLY_MULTIPLIER * 0.7)
        else: multiplier = BASE_KELLY_MULTIPLIER
        
        return multiplier

    def detect_market_inefficiencies(self, odds_dict, prediction_probs):
        """Enhanced market inefficiency detection with multiple metrics"""
        inefficiencies = {}
        for outcome in ['H', 'D', 'A']:
            if outcome not in odds_dict or outcome not in prediction_probs:
                inefficiencies[outcome] = 0; continue

            market_prob = 1.0 / odds_dict[outcome] if odds_dict[outcome] > 0 else 0
            model_prob = prediction_probs[outcome]

            if market_prob <= 0 or model_prob <= 0:
                inefficiencies[outcome] = 0; continue

            prob_diff = model_prob - market_prob
            if prob_diff <= 0:
                inefficiencies[outcome] = 0; continue
            
            relative_edge = prob_diff / market_prob
            absolute_score = prob_diff * (1 - math.exp(-prob_diff * 5))
            b = odds_dict[outcome] - 1
            kelly_edge = (b * model_prob - (1 - model_prob)) / b if b > 0 else 0
            
            inefficiency_score = (0.4 * absolute_score + 0.3 * relative_edge + 0.3 * max(0, kelly_edge))
            if 2.5 <= odds_dict[outcome] <= 6.0:
                inefficiency_score *= 1.15

            inefficiencies[outcome] = max(0, inefficiency_score)
        return inefficiencies

    def kelly_criterion(self, probability, odds, outcome_type='H', confidence=1.0, market_inefficiency=0):
        """Enhanced Kelly criterion with better risk management"""
        if probability <= 0 or odds <= 1: return 0.0
        
        thresholds = OPTIMIZED_THRESHOLDS[outcome_type]
        if (probability - (1.0 / odds)) < thresholds['prob_edge']: return 0.0
        if odds < thresholds['min_odds'] or odds > thresholds['max_odds']: return 0.0
            
        b = odds - 1
        q = 1 - probability
        if b * probability - q <= 0: return 0.0
            
        kelly_fraction = (b * probability - q) / b
        uncertainty_penalty = 1.0 - abs(probability - 0.5) * 0.3
        kelly_fraction *= uncertainty_penalty
        kelly_fraction *= self.get_adaptive_kelly_multiplier()

        if market_inefficiency > 0.1: kelly_fraction *= min(1.2, 1 + (market_inefficiency * 0.3))
        if confidence >= 0.85: kelly_fraction *= 1.15
        elif confidence >= 0.7: kelly_fraction *= 1.05
        elif confidence < 0.4: kelly_fraction *= 0.5
        
        max_bet = min(thresholds['kelly_cap'], MAX_BET_PERCENTAGE)
        return max(0.0, min(kelly_fraction, max_bet))

    @staticmethod
    def calculate_roi(bets, odds, outcomes, stakes=None):
        if stakes is None: stakes = np.ones(len(bets))
        total_staked = np.sum(stakes)
        if total_staked == 0: return 0.0
        
        winnings = sum(stake * odds_val for bet, outcome, odds_val, stake in zip(bets, outcomes, odds, stakes) if bet == outcome)
        return (winnings - total_staked) / total_staked

    @staticmethod
    def calculate_sharpe_ratio(returns, risk_free_rate=0.0):
        if len(returns) < 2: return 0.0
        excess_returns = np.array(returns) - risk_free_rate
        if np.std(excess_returns) == 0: return 0.0
        return np.mean(excess_returns) / np.std(excess_returns)

    @staticmethod
    def calculate_max_drawdown(cumulative_returns):
        peak = np.maximum.accumulate(cumulative_returns)
        drawdown = (peak - cumulative_returns) / peak
        return np.max(drawdown) if len(drawdown) > 0 else 0.0