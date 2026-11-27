with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\config.py', 'r', encoding='utf-8') as f:
    code = f.read()

target = "costs: CostModel = field(default_factory=CostModel)"
replacement = "costs: CostModel = field(default_factory=lambda: CostModel(brokerage_flat=0.0, brokerage_pct=0.0))"

if target in code:
    code = code.replace(target, replacement)
    with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\config.py', 'w', encoding='utf-8') as f:
        f.write(code)
    print("Updated config.py with Kotak Neo zero-brokerage model!")
else:
    print("Target not found in config.py")
