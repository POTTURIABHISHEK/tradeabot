with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\strategy.py', 'r', encoding='utf-8') as f:
    code = f.read()

code = code.replace("longs_only: bool = False", "longs_only: bool = True")

with open(r'C:\Users\User\Desktop\Abhi-Trading\nse_agent\strategy.py', 'w', encoding='utf-8') as f:
    f.write(code)

print("Updated strategy.py with longs_only = True successfully!")
