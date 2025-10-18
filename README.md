# Machine Learning HW3 - Random Data Generation & Bayesian Linear Regression

**Student ID**: 313553058
**Name**: IanTsai
**Semester**: Fall 2025

---

## Project Overview

This project implements three main components:
1. Random data generators (Univariate Gaussian, Polynomial Linear Model)
2. Sequential estimator using Welford's algorithm
3. Bayesian linear regression with online learning

---

## Environment Setup

### Requirements
- Python 3.7 or higher
- NumPy
- Matplotlib

### Installation

#### Method 1: Using pip
```bash
pip install numpy matplotlib
```

#### Method 2: Using conda
```bash
conda install numpy matplotlib
```

#### Method 3: Using requirements file
If a `requirements.txt` is provided:
```bash
pip install -r requirements.txt
```

---

## File Structure

```
HW3_Dday/
├── HW3_1Random_dataGen.py              # Random data generators
├── HW3_2Sequential_Estimator.py        # Sequential estimator
├── HW3_3Bayesian_LinearRegression.py   # Bayesian linear regression
├── ML-HW3_313553058_TsaiIan/
│   └── main.tex                         # Mathematical derivations (LaTeX)
├── README.md                            # This file
└── current.md                           # Project memory card
```

---

## How to Run

### Task 1: Random Data Generators

**File**: `HW3_1Random_dataGen.py`

**Run**:
```bash
python HW3_1Random_dataGen.py
```

**Expected Output**:
- Generates samples from Univariate Gaussian distribution N(0, 1)
- Generates data points from Polynomial Linear Model

**Example**:
```
=== Testing Univariate Gaussian Data Generator ===
Univariate Gaussian Data Point (mean=0, var=1): -0.5234567890123456

=== Testing Polynomial Basis Linear Model Data Generator ===
Polynomial Basis Linear Model Data Point (n=4, a=1, w=[1,2,3,4]):
(-0.1234567890123456, 1.9876543210987654)
```

---

### Task 2: Sequential Estimator

**File**: `HW3_2Sequential_Estimator.py`

**Run**:
```bash
python HW3_2Sequential_Estimator.py
```

**Expected Output**:
- Incrementally estimates mean and variance from data stream
- Mean converges to approximately 3.0
- Variance converges to approximately 5.0

**Example**:
```
=== Testing Sequential Estimation ===
Data point source function: N(3.0, 5.0)

Add data point: 1.220492527761238
Mean = 1.220492527761238 Variance = 0.0
Delta_mean = inf, Delta_var = inf

Add data point: 3.6967805272943366
Mean = 2.458636527527787 Variance = 1.53300056415791
Delta_mean = 1.238144, Delta_var = 1.533001

...

Add data point: 1.125210345431449
Mean = 2.960890354955524 Variance = 5.042255747918937
Delta_mean = 0.000993, Delta_var = 0.000904
Total iterations: 1234
```

---

### Task 3: Bayesian Linear Regression

**File**: `HW3_3Bayesian_LinearRegression.py`

**Run**:
```bash
python HW3_3Bayesian_LinearRegression.py
```

**Test Cases**:

#### Case 1: b=1, n=4, a=1, w=[1,2,3,4]
Default configuration in the script.

#### Case 2: b=100, n=4, a=1, w=[1,2,3,4]
Uncomment lines 240-245 in the script, or run:
```bash
python -c "from HW3_3Bayesian_LinearRegression import bayes_linear_regression; bayes_linear_regression(100, 4, 1, [1,2,3,4])"
```

#### Case 3: b=1, n=3, a=3, w=[1,2,3]
Uncomment lines 248-253 in the script, or run:
```bash
python -c "from HW3_3Bayesian_LinearRegression import bayes_linear_regression; bayes_linear_regression(1, 3, 3, [1,2,3])"
```

**Expected Output**:
- Console output showing posterior mean, posterior variance, and predictive distribution for each iteration
- Visualization window with 2x2 subplots:
  - Top-left: Ground truth function
  - Top-right: Final prediction result
  - Bottom-left: Prediction after 10 data points
  - Bottom-right: Prediction after 50 data points

**Example Console Output**:
```
Add data point (-0.64152, 0.19039):

Posterior mean:
    0.0718294547
    -0.0460797888
    0.0295609502
    -0.0189638408

Posterior variance:
    0.6227289276, 0.2420256620, -0.1552634839, 0.0996041049
    0.2420256620, 0.8447365161, 0.0996041049, -0.0638976884
    -0.1552634839, 0.0996041049, 0.9361023116, 0.0409914289
    0.0996041049, -0.0638976884, 0.0409914289, 0.9737033172

Predictive distribution ~ N(0.00000, 2.65061)

...
```

**Visualization**:
- Black line: Mean prediction
- Red lines: Uncertainty bounds (mean ± 1 standard deviation)
- Blue dots: Observed data points
- As more data is collected, red lines converge closer to the black line (uncertainty decreases)

---

## Results Interpretation

### Task 1: Random Data Generators
- Demonstrates correct implementation of Box-Muller Transform
- Polynomial model generates data following y = w^T φ(x) + noise

### Task 2: Sequential Estimator
- Uses Welford's algorithm for online mean and variance estimation
- Requires O(1) memory regardless of data size
- Numerically stable compared to naive methods

### Task 3: Bayesian Linear Regression
- Implements online Bayesian learning
- Shows how uncertainty decreases with more observations
- Three test cases demonstrate effect of different prior strengths (b) and noise levels (a)

**Key observations**:
- Higher b (prior precision) → stronger prior belief, needs more data to converge
- Higher a (noise variance) → less reliable data, wider uncertainty bounds
- As data accumulates, posterior converges to true parameters

---

## Mathematical Derivations

The complete mathematical derivations are provided in `ML-HW3_313553058_TsaiIan/main.tex`.

**Topics covered**:
1. Box-Muller Transform (polar coordinates method)
2. Welford's Algorithm (recursive mean and variance)
3. Bayesian Posterior Update (complete the square technique)
4. Predictive Distribution (observation noise + model uncertainty)

**To compile LaTeX**:
```bash
cd ML-HW3_313553058_TsaiIan
pdflatex main.tex
pdflatex main.tex  # Run twice for correct references
```

Or upload `main.tex` to Overleaf for online compilation.

---

## Troubleshooting

### Issue: ModuleNotFoundError
**Solution**: Install required packages
```bash
pip install numpy matplotlib
```

### Issue: Graph window doesn't appear
**Solution**:
- Check if you have a display environment
- Try running with `MPLBACKEND=TkAgg python HW3_3Bayesian_LinearRegression.py`
- Or save figure instead of showing: add `plt.savefig('result.png')` before `plt.show()`

### Issue: Sequential estimator takes too long
**Solution**: Adjust convergence threshold
```python
sequential_estimation(3.0, 5.0, threshold=1e-2)  # Faster but less precise
```

---

## Testing

To verify all implementations work correctly:

```bash
# Test all three tasks sequentially
python HW3_1Random_dataGen.py && \
python HW3_2Sequential_Estimator.py && \
python HW3_3Bayesian_LinearRegression.py
```

---

## Notes

- All random number generation uses NumPy's built-in uniform distribution
- Box-Muller Transform is implemented from scratch (no direct call to `numpy.random.normal`)
- Bayesian regression uses precision matrix formulation for numerical stability
- Convergence criteria can be adjusted in each script if needed

---

## References

- Box-Muller Transform: Converting uniform to normal distribution
- Welford's Algorithm: Online variance computation
- Bishop PRML Chapter 3: Bayesian Linear Regression
