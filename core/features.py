# --- core/features.py (FINAL SIMPLIFIED VERSION) ---

import pandas as pd

def add_rest_days(df, *args, **kwargs):
    """Placeholder. Returns df unchanged."""
    return df

class FeatureEngineer:
    """
    A simplified feature engineer that ONLY creates odds-based features from a single row.
    It does not perform any complex rolling calculations.
    """
        
    def add_odds_features(self, df):
        """Add odds-based features if the required odds columns exist."""
        required_odds = ['Home_Odds', 'Draw_Odds', 'Away_Odds']
        if not all(col in df.columns for col in required_odds):
            print("INFO: Skipping odds features - one or more odds columns are missing.")
            return df
        
        try:
            # Implied probabilities
            df['Home_Implied_Prob'] = 1.0 / df['Home_Odds']
            df['Draw_Implied_Prob'] = 1.0 / df['Draw_Odds']
            df['Away_Implied_Prob'] = 1.0 / df['Away_Odds']
            
            # Market overround
            df['Market_Overround'] = df['Home_Implied_Prob'] + df['Draw_Implied_Prob'] + df['Away_Implied_Prob']
            
            # Normalized probabilities (removing overround)
            overround_safe = df['Market_Overround'].replace(0, 1) # Avoid division by zero
            df['Home_True_Prob'] = df['Home_Implied_Prob'] / overround_safe
            df['Draw_True_Prob'] = df['Draw_Implied_Prob'] / overround_safe
            df['Away_True_Prob'] = df['Away_Implied_Prob'] / overround_safe
            
            # Odds ratios and relationships
            df['Home_vs_Away_Odds_Ratio'] = df['Home_Odds'] / df['Away_Odds'].replace(0, 1)
            df['Favorite_Odds'] = df[['Home_Odds', 'Away_Odds']].min(axis=1)
            df['Underdog_Odds'] = df[['Home_Odds', 'Away_Odds']].max(axis=1)
            df['Odds_Spread'] = df['Underdog_Odds'] - df['Favorite_Odds']
            
            print("INFO: Successfully added odds-based features.")
        except Exception as e:
            print(f"WARNING: Error adding odds features: {e}")
        
        return df