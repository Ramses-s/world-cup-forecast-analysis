"""Replay the scoring stage with rounded parameters from the archived report."""
import prediccion_maxima_v11_backtesting_auto_colab as model

def replay(gap=-454.8):
    scores = model.score_matrix(0.63, 2.73, rho=-0.079)
    initial = model.outcome_probs(scores)
    target = model.elo_result_target_probs(gap, initial["draw"])
    return model.blend_scores_with_market(scores, target, market_weight=0.38)

if __name__ == "__main__":
    table = replay()
    print(model.outcome_probs(table))
    print(table.head().to_string(index=False))
