import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import grangercausalitytests
 
# 1. Generate synthetic time series
np.random.seed(42)
n = 200
 
# Series X: white noise
x = np.random.normal(size=n)
 
# Series Y: influenced by lagged X
y = np.zeros_like(x)
for t in range(2, n):
    y[t] = 0.5 * y[t-1] + 0.3 * x[t-2] + np.random.normal()
 
# Combine into DataFrame
df = pd.DataFrame({'x': x, 'y': y})
 
# 2. Plot the time series
plt.figure(figsize=(10, 4))
plt.plot(df['x'], label='X (Cause)')
plt.plot(df['y'], label='Y (Effect)')
plt.title("Synthetic Time Series for Granger Causality")
plt.legend()
plt.grid(True)
plt.show()
 
# 3. Perform Granger causality test
# Null Hypothesis: X does NOT Granger-cause Y
print("\nGranger Causality Test: Does X → Y?")
grangercausalitytests(df[['y', 'x']], maxlag=5, verbose=True)