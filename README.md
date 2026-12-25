# Remaining Useful Life (RUL) Prediction – NASA C-MAPSS

## Overview

This project explores how sensor data from aircraft engines can be used to estimate their Remaining Useful Life (RUL), or the number of operational cycles an engine has left before failure.

I used the FD001 subset of the NASA C-MAPSS dataset to build a Multi-Layer Perceptron (MLP) neural network from scratch with NumPy. The project covers the process from exploring and preparing the data to training, evaluating, and saving the final model.

I also implemented the main components of the neural network myself, including forward propagation, backpropagation, and the Adam optimizer, to better understand how the training process works without relying on deep learning frameworks.

## Dataset

The project uses the **FD001 subset of the NASA C-MAPSS dataset**, which contains simulated run-to-failure data from turbofan engines.

The FD001 dataset includes:

- 100 training engines
- 100 test engines
- 3 operational settings
- 21 sensor measurements
- One operating condition and one fault mode

The dataset consists of three files:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

These files should be placed in the `data` directory in the project root.

## Project Structure

```text
NASA-CMAPSS-RUL-Prediction/
│
├── data/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   └── RUL_FD001.txt
│
├── NASA-CMAPSS-RUL-Prediction.ipynb
└── README.md
```

The model files and prediction results are generated when the relevant notebook sections are executed.

## Tools and Libraries

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Joblib

## Workflow

### 1. Data Exploration

After loading the dataset, I examined its structure and checked for missing values, constant features, and unusual distributions.

The exploratory analysis included descriptive statistics, sensor variance, feature distributions, operational settings, and correlation analysis.

### 2. Feature Engineering

For each training observation, RUL was calculated by subtracting the current operating cycle from the maximum cycle of the corresponding engine.

I explored three ways of preparing the target variable:

- **Model 1 – Capped RUL:** RUL values were capped at 125 cycles.
- **Model 2 – Original RUL:** The original RUL values were used without capping.
- **Model 3 – Standardized RUL:** The original RUL values were standardized before training.

For the test dataset, RUL values were calculated using the provided `RUL_FD001.txt` file and each engine's last observed cycle.

### 3. Data Preprocessing

Constant features were removed, while `time_cycles` was retained as an input feature. Engine IDs were excluded from the model inputs.

I used `GroupShuffleSplit` to divide the training data into training and validation sets based on engine IDs. This prevented observations from the same engine from appearing in both sets.

The split resulted in:

- 80 engines for training
- 20 engines for validation

Feature scaling was performed using `StandardScaler`, fitted only on the training data. The same scaler was then applied to the validation and test sets.

### 4. Neural Network Implementation

I implemented a feedforward MLP using NumPy, without relying on deep learning frameworks such as TensorFlow or PyTorch.

The network has the following architecture:

```text
Input Layer:       18 neurons
Hidden Layer 1:    64 neurons (ReLU)
Hidden Layer 2:    32 neurons (ReLU)
Output Layer:       1 neuron  (Linear)
```

The implementation covers the main steps involved in training a neural network:

- Weight and bias initialization
- Activation functions
- Forward propagation
- Mean Squared Error (MSE) loss
- Backpropagation
- Gradient shape validation
- Adam optimization
- Mini-batch training
- Validation-based model checkpointing

#### Training Configuration

| Parameter | Value |
|---|---:|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 128 |
| Maximum Epochs | 100 |
| Hidden Layers | 2 |
| Hidden Layer Sizes | 64, 32 |
| Activation Function | ReLU |
| Output Activation | Linear |
| Loss Function | MSE |

### 5. Model Comparison and Selection

To see how target preparation affects prediction performance, I trained three versions of the same network using capped, original, and standardized RUL values.

The models were evaluated using RMSE, MAE, and R² on the validation set.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Model 1 – Capped RUL | 42.2132 | 29.0328 | 0.5866 |
| **Model 2 – Original RUL** | **28.8491** | **22.4580** | **0.8069** |
| Model 3 – Standardized RUL | 29.2757 | 22.5489 | 0.8012 |

Model 2 achieved the best validation results, so I selected it as the final model.

The selection was based on validation performance rather than test results, keeping the test set separate from the model selection process.

### 6. Final Test Evaluation

For the final test evaluation, I followed the C-MAPSS evaluation protocol, using only the last observation from each of the 100 test engines.

The selected Model 2 achieved the following results:

| Metric | Result |
|---|---:|
| RMSE | 29.3922 |
| MAE | 23.1923 |
| R² | 0.4997 |

Model 1 actually performed better than Model 2 on the canonical test set. However, I retained Model 2 because it achieved the best validation performance, which was the basis for the final model selection.

The validation and test results should be interpreted with care. Validation metrics were calculated across all observations from 20 engines, whereas the canonical test evaluation used only the final observation from each of the 100 test engines.

### 7. Prediction Error Analysis

I also examined the prediction errors to see whether the selected model tended to overestimate or underestimate RUL.

| Analysis | Result |
|---|---:|
| Overestimations | 69 |
| Underestimations | 31 |
| Exact Predictions | 0 |
| Mean Signed Prediction Error | +11.4641 |
| Correlation Between Actual RUL and Prediction Error | -0.0863 |

The positive mean error indicates that the model tends to overestimate RUL. This is worth considering because overestimating an engine's remaining life could affect maintenance planning.

### 8. Saving the Model and Making Predictions

After selecting Model 2, I saved its parameters along with the feature configuration, network architecture, and preprocessing scaler.

I saved the complete pipeline using Joblib and then loaded it again to check that it worked as expected.

To verify the saved pipeline, I compared its predictions with those produced by the original model. The results matched exactly:

```text
Predictions match: True
Maximum absolute difference: 0.0
```

The final test predictions were also exported to:

`fd001_final_test_predictions.csv`

The exported file contains the engine ID, actual RUL, predicted RUL, and absolute prediction error.

## Limitations

There are a few limitations to this approach:

- **Dataset scope:** The project uses only FD001, so the model has not been tested under different operating conditions or fault modes.
- **Temporal information:** The MLP processes individual observations rather than complete sequences of sensor readings. It does not explicitly capture how engine degradation develops over time.
- **Prediction bias:** The error analysis shows a tendency to overestimate RUL.
- **Generalization:** The difference between validation and test performance suggests that the model could be improved when making predictions for unseen engines.
- **Prediction uncertainty:** The model produces a single RUL estimate and does not provide confidence intervals or uncertainty estimates.

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/ShabnamFatahi/NASA-CMAPSS-RUL-Prediction.git
cd NASA-CMAPSS-RUL-Prediction
```

### 2. Install the Required Libraries

```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy joblib jupyterlab
```

### 3. Prepare the Dataset

Make sure the three FD001 files are placed inside the `data` directory:

```text
data/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

### 4. Run the Notebook

Start JupyterLab:

```bash
jupyter lab
```

Open `NASA-CMAPSS-RUL-Prediction.ipynb` and run the cells in order.

## Conclusion

This project gave me the opportunity to implement a neural network from scratch and work through the main stages of an RUL prediction task.

The experiments showed that using the original RUL values produced the best validation performance among the three target configurations. I then saved the selected model together with its preprocessing components and tested the complete pipeline through an end-to-end inference process.

The results also showed some limitations, particularly the tendency to overestimate RUL and the lack of explicit temporal modeling. Addressing these issues would be useful directions for further development.
