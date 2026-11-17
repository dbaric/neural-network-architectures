# Vježba 5: Zadatak za samostalan rad (Exercise 5: independent work task), Drazen Baric

Source: `exercises/05-regression/DrazenBaric_Vj05.ipynb` (12 cells: 6 markdown, 6 code; no image outputs)

## Cell 00 [markdown]

```
# Vježba 5: *Zadatak za samostalan rad*


> Drazen Baric
```

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
```

Output: none.

## Cell 02 [markdown]

```
#### Priprema
> podaci
```

## Cell 03 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.boston_housing.load_data()
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

Output (stream, download progress bar, ANSI colour codes removed):

```
Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/boston_housing.npz
    0/57026 ━━━━━━━━━━━━━━━━━━━━ 0s 0s/step
16384/57026 ━━━━━━━━━━━━━━━━━━━━ 0s 4us/step
57026/57026 ━━━━━━━━━━━━━━━━━━━━ 0s 2us/step
```

Note: the scaler is fitted on `X_train` only and then applied to `X_test` (no test-set leakage at this stage).

## Cell 04 [markdown]

```
#### Rješenje 1.
> `konstruiraj_model` s brojem neurona kao parametrima
```

Translation: "Solution 1. `konstruiraj_model` (build_model) with the number of neurons as parameters."

## Cell 05 [code]

```python
def konstruiraj_model(n1=64, n2=64):
    model = tf.keras.models.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(n1, activation='relu'),
        tf.keras.layers.Dense(n2, activation='relu'),
        tf.keras.layers.Dense(1)
    ])
    model.compile(loss='mse', optimizer='rmsprop', metrics=['mae'])
    return model
```

Output: none (function definition).

## Cell 06 [markdown]

```
#### Rješenje 2.
> K-struka unakrsna validacija (K=5)
```

Translation: "Solution 2. K-fold cross-validation (K=5)."

## Cell 07 [code]

```python
kf = KFold(n_splits=5)
arhitekture = [(64, 64), (64, 32)]
batch_sizes = [8, 16, 32, 64]
rezultati = {}

for arh in arhitekture:
    for bs in batch_sizes:
        tf.keras.utils.set_random_seed(7)
        maes = []
        for train, val in kf.split(X_train):
            tf.keras.backend.clear_session()
            model = konstruiraj_model(*arh)
            model.fit(X_train[train], y_train[train], epochs=50, batch_size=bs, verbose=0)
            maes.append(model.evaluate(X_train[val], y_train[val], verbose=0)[1])
        rezultati[(arh, bs)] = np.mean(maes)
        print('arhitektura {}, batch_size {}: MAE = {:.4f}'.format(arh, bs, rezultati[(arh, bs)]))

najbolja_arh, najbolji_bs = min(rezultati, key=rezultati.get)
print('\nnajbolja kombinacija: arhitektura {}, batch_size {}'.format(najbolja_arh, najbolji_bs))
```

Output (stream, 8 printed lines, in order):

```
arhitektura (64, 64), batch_size 8: MAE = 2.6783
arhitektura (64, 64), batch_size 16: MAE = 2.7102
arhitektura (64, 64), batch_size 32: MAE = 2.7435
arhitektura (64, 64), batch_size 64: MAE = 2.8571
arhitektura (64, 32), batch_size 8: MAE = 2.5932
arhitektura (64, 32), batch_size 16: MAE = 2.6139
arhitektura (64, 32), batch_size 32: MAE = 2.6861
arhitektura (64, 32), batch_size 64: MAE = 2.9903

najbolja kombinacija: arhitektura (64, 32), batch_size 8
```

Translation of the final line: "best combination: architecture (64, 32), batch_size 8." Output is complete, not truncated.

## Cell 08 [markdown]

```
#### Rješenje 3.
> treniranje na cijelom skupu za treniranje s najboljom kombinacijom
```

Translation: "Solution 3. Training on the full training set with the best combination."

## Cell 09 [code]

```python
tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(7)
model = konstruiraj_model(*najbolja_arh)
model.fit(X_train, y_train, epochs=50, batch_size=najbolji_bs, verbose=0)
```

Output (execute_result, text only):

```
<keras.src.callbacks.history.History at 0x11e4b2cf0>
```

The returned value is the Keras `History` object (the trained model is held in `model`). No metrics are printed.

## Cell 10 [markdown]

```
#### Rješenje 4.
> evaluacija na skupu za testiranje i usporedba s fiksnim hiperparametrima (64, 64, `batch_size`=16)
```

Translation: "Solution 4. Evaluation on the test set and comparison with fixed hyperparameters (64, 64, `batch_size`=16)."

## Cell 11 [code]

```python
test_mse, test_mae = model.evaluate(X_test, y_test, verbose=0)
print('odabrani hiperparametri: MSE = {:.4f}, MAE = {:.4f}'.format(test_mse, test_mae))

tf.keras.backend.clear_session()
tf.keras.utils.set_random_seed(7)
baseline = konstruiraj_model(64, 64)
baseline.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
b_mse, b_mae = baseline.evaluate(X_test, y_test, verbose=0)
print('fiksni hiperparametri:   MSE = {:.4f}, MAE = {:.4f}'.format(b_mse, b_mae))
```

Output (stream, two printed lines):

```
odabrani hiperparametri: MSE = 20.8466, MAE = 2.7818
fiksni hiperparametri:   MSE = 23.3355, MAE = 3.0337
```

Translation: "selected hyperparameters" (line 1) and "fixed hyperparameters" (line 2). Output is complete, not truncated.

## Key takeaways

**Task (from the markdown cells, in Croatian):**
1. Write `konstruiraj_model` that builds the network with the number of neurons passed as parameters.
2. Use 5-fold cross-validation to choose the architecture and `batch_size`.
3. Train on the full training set with the best combination.
4. Evaluate on the test set and compare with fixed hyperparameters (64, 64, batch_size=16).

**Data:**
- Boston housing dataset (regression), loaded via `tf.keras.datasets.boston_housing`.
- Features standardized with `StandardScaler`, fitted on the training set and applied to the test set.

**Model (`konstruiraj_model`):**
- Sequential: Input(13 features as `X_train.shape[1]`), Dense(n1, ReLU), Dense(n2, ReLU), Dense(1, linear output).
- Loss `mse`, optimizer `rmsprop`, metric `mae`.
- Default n1 = n2 = 64.

**Hyperparameters and search space:**
- Architectures: (64, 64) and (64, 32).
- Batch sizes: 8, 16, 32, 64.
- Epochs: 50 (fixed, no early stopping). Seed fixed to 7 before each configuration.
- Cross-validation: `KFold(n_splits=5)`, no shuffling; metric = validation MAE, averaged over folds.

**Results:**

| Architecture | batch_size | CV mean MAE |
|---|---|---|
| (64, 64) | 8 | 2.6783 |
| (64, 64) | 16 | 2.7102 |
| (64, 64) | 32 | 2.7435 |
| (64, 64) | 64 | 2.8571 |
| (64, 32) | 8 | **2.5932 (best)** |
| (64, 32) | 16 | 2.6139 |
| (64, 32) | 32 | 2.6861 |
| (64, 32) | 64 | 2.9903 |

- In both architectures the CV MAE rises as batch size grows (smaller batches did better in this setup).
- Architecture (64, 32) beat (64, 64) at batch sizes 8, 16 and 32 only; at batch size 64 it was worse (2.9903 vs 2.8571).
- Selected: architecture (64, 32), batch_size 8.

**Test set results (single run, seed 7):**

| Model | Test MSE | Test MAE |
|---|---|---|
| Selected (64, 32), batch_size 8 | 20.8466 | 2.7818 |
| Fixed baseline (64, 64), batch_size 16 | 23.3355 | 3.0337 |

The selected configuration is better on both metrics (about 0.25 lower MAE, about 2.5 lower MSE).

**Author's answers vs. task:**
- The markdown cells contain only the task statements. The student wrote no prose answers. All answers are the code and printed outputs above.
- All four tasks were implemented as stated: the parameterized function, 5-fold CV over architecture and batch size, full-training-set retraining, and test comparison against the fixed baseline (64, 64, batch_size=16).
- The notebook prints results but gives no written conclusion.

**Observations on the method (from the code, not stated by the author):**
- The `StandardScaler` is fitted on the full training set before the K-fold split. Validation folds therefore share statistics with training folds, a mild form of data leakage in the CV estimate. Fitting the scaler inside each fold would avoid this.
- Each configuration is a single seed (7) and a single test evaluation. The 0.25 MAE gap between the selected model and the baseline is not checked for variance across seeds.
- Test set is used once for the final comparison, and the selection itself used only CV, which is correct.
- Cell 09's output is only the object repr, so the final model's training loss is not shown.
