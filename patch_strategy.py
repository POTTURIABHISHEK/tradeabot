with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\strategy.py', 'r', encoding='utf-8') as f:
    code = f.read()

target = '''        elif variant.adaptive_regime:
            cur_strat = str(active_strat[i])
            if cur_strat == "CASH_PRESERVE":
                reason = "Market Regime: High Volatility (Cash Preserved)"
            elif cur_strat == "BREAKOUT_LONG" and (s != 1 or trig_name[i] != "BREAKOUT"):
                reason = f"Market Regime is Trending Bull: only Long Breakouts active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "BREAKDOWN_SHORT" and (s != -1 or trig_name[i] != "BREAKDOWN"):
                reason = f"Market Regime is Trending Bear: only Short Breakdowns active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "MEAN_REVERSION" and trig_name[i] not in ("PULLBACK_BUY", "V14"):
                reason = f"Market Regime is Range-Bound: only Mean Reversion active (got {trig_name[i]})"
        elif config.use_htf_gate and not _htf_ok(variant.htf_mode, s, day_state[i], tf2h[i], tf30[i]):
            reason = {"2h_30m": "2H/30m not strongly aligned", "daily_2h": "Daily/2H not strongly aligned",
                      "daily_2h_30m": "Daily/2H/30m not strongly aligned"}[variant.htf_mode]
        elif config.use_sector and np.isfinite(sec[i]) and sec[i] == -s:
            reason = "Sector against trade"
        elif score[i] < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"'''

replacement = '''        if reason == "OK" and variant.adaptive_regime:
            cur_strat = str(active_strat[i])
            if cur_strat == "CASH_PRESERVE":
                reason = "Market Regime: High Volatility (Cash Preserved)"
            elif cur_strat == "BREAKOUT_LONG" and (s != 1 or trig_name[i] not in ("BREAKOUT", "PULLBACK_BUY", "V14")):
                reason = f"Market Regime is Trending Bull: only Bull setups active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "BREAKDOWN_SHORT" and (s != -1 or trig_name[i] not in ("BREAKDOWN", "V14")):
                reason = f"Market Regime is Trending Bear: only Bear setups active (got {trig_name[i]} {side[i]})"
            elif cur_strat == "MEAN_REVERSION" and trig_name[i] not in ("PULLBACK_BUY", "V14"):
                reason = f"Market Regime is Range-Bound: only Mean Reversion active (got {trig_name[i]})"
        if reason == "OK" and config.use_htf_gate and not _htf_ok(variant.htf_mode, s, day_state[i], tf2h[i], tf30[i]):
            reason = {"2h_30m": "2H/30m not strongly aligned", "daily_2h": "Daily/2H not strongly aligned",
                      "daily_2h_30m": "Daily/2H/30m not strongly aligned"}[variant.htf_mode]
        if reason == "OK" and config.use_sector and np.isfinite(sec[i]) and sec[i] == -s:
            reason = "Sector against trade"
        if reason == "OK" and score[i] < config.half_size_score:
            reason = f"Score below {config.half_size_score:.0f} (log only)"'''

if target in code:
    code = code.replace(target, replacement)
    with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\strategy.py', 'w', encoding='utf-8') as f:
        f.write(code)
    print('Replaced successfully!')
else:
    print('Target not found in strategy.py, please check exact text.')
