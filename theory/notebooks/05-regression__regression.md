# Vježba 5: Neuronske mreže za predviđanje kontinuiranih vrijednosti

Source: `exercises/05-regression/regression.ipynb` (51 cells: 0 to 50)

## Cell 00 [markdown]

<center>

## ARHITEKTURE NEURONSKIH MREŽA
## Vježba 5 <br> **Neuronske mreže za predviđanje kontinuiranih vrijednosti**
<br>

</center>

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```

Output: none.

## Cell 02 [markdown]

Osim za predviđanje diskretnih labela, neuronske mreže se mogu koristiti i za predviđanje kontinuiranih/numeričkih vrijednosti; za **regresijske** probleme.

## Cell 03 [markdown]

<h3> KLASIFIKACIJA vs. REGRESIJA </h3>

<br>

<img src="https://www.springboard.com/blog/wp-content/uploads/2021/10/regression-vs.-classification.png" alt="primjer.png" width=600px>

[Figure: external image (hosted link, alt "primjer.png", titled "KLASIFIKACIJA vs. REGRESIJA"). It is not saved in the notebook output and was not inspected. Its content is presumed to contrast classification with regression.]

## Cell 04 [markdown]

## Skup podataka

U ovim vježbama koristit ćemo **The Boston Housing Price** skup podataka.

> Želimo predvidjeti ***medijalnu cijenu*** nekretnina u danom predgrađu Bostona sredimo 1970-ih godina na temelju podataka o predgrađu koje imamo na raspolaganju poput:
- *stope kriminala*,
- *stope poreza na imovinu*,
- *odnos (omjer) broja učenika i učitelja*
- ...

Više o značajkama koje se uzimaju u obzir prilikom predviđanja možete pronaći na [linku](https://lib.stat.cmu.edu/datasets/boston).

## Cell 05 [markdown]

##### Učitavanje podataka

## Cell 06 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.boston_housing.load_data()
```

Output (stream):

```
Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/boston_housing.npz
57026/57026 0s 0us/step
```

## Cell 07 [code]

```python
print(f'shape train: {X_train.shape}')
print(f'shape test: {X_test.shape}')
```

Output (stream):

```
shape train: (404, 13)
shape test: (102, 13)
```

## Cell 08 [markdown]

Na raspolaganju imamo jako malo podataka, ukupno 506 primjera od čega je njih 404 u skupu za treniranja, a preostala 102 primjera su ostavljena za testiranje modela.

## Cell 09 [code]

```python
X_train[:3]           # prva tri primjera podataka iz skupa za treniranje
```

Output:

```
array([[1.23247e+00, 0.00000e+00, 8.14000e+00, 0.00000e+00, 5.38000e-01,
        6.14200e+00, 9.17000e+01, 3.97690e+00, 4.00000e+00, 3.07000e+02,
        2.10000e+01, 3.96900e+02, 1.87200e+01],
       [2.17700e-02, 8.25000e+01, 2.03000e+00, 0.00000e+00, 4.15000e-01,
        7.61000e+00, 1.57000e+01, 6.27000e+00, 2.00000e+00, 3.48000e+02,
        1.47000e+01, 3.95380e+02, 3.11000e+00],
       [4.89822e+00, 0.00000e+00, 1.81000e+01, 0.00000e+00, 6.31000e-01,
        4.97000e+00, 1.00000e+02, 1.33250e+00, 2.40000e+01, 6.66000e+02,
        2.02000e+01, 3.75520e+02, 3.26000e+00]])
```

Output is not truncated. Shape is (3, 13). The 13 features are the standard Boston Housing features (not named in the notebook).

## Cell 10 [code]

```python
y_train[:3]           # odgovarajuće labele za te primjere
```

Output:

```
array([15.2, 42.3, 50. ])
```

## Cell 11 [markdown]

- **labele**: medijalna cijena nekretnina u predgrađu (x 1000\$).

Cijene su obično između 5 000\$ i 50 000\$ (ako izgleda "jeftino", prisjetite se da se radi o cijenama nekretnina sredinom 1970-ih).

## Cell 12 [code]

```python
print("Medijalne cijene nekretnina iz skupa za treniranje...")
print("Min:", y_train.min())
print("Max:", y_train.max())
print("Medijan:", np.median(y_train))
plt.figure(figsize=(5,2))
sns.boxplot(x=y_train)
plt.show()
```

Output (stream):

```
Medijalne cijene nekretnina iz skupa za treniranje...
Min: 5.0
Max: 50.0
Medijan: 20.75
```

Output is not truncated.

[Figure: horizontal box plot of y_train (median house price, x 1000$), figsize 5x2. X-axis runs from about 5 to 50, with ticks at 10, 20, 30, 40, 50. The box spans roughly 16.7 to 25 (IQR about 8). The median line sits near 20.75. The lower whisker reaches about 5. The upper whisker ends near 37. Many outliers appear above the whisker, from about 37 to 50, clustered between 37 and 46 and again near 48 to 50.]

## Cell 13 [markdown]

##### Priprema podataka za treniranje mreže

## Cell 14 [markdown]

Zbog numeričke stabilnosti i lakšeg/bržeg učenja mreže skaliramo podatke da budu "*na istoj skali*" koristeći *standardizaciju* po značajkama: $$z = \frac{x-\mu}{\sigma}.$$


> "*If the input variables are combined linearly, as in an MLP [Multilayer Perceptron], then it is rarely strictly necessary to standardize the inputs, at least in theory. […] However, there are a variety of practical reasons why standardizing the inputs can make training faster and reduce the chances of getting stuck in local optima.*"
> - [Should I normalize/standardize/rescale the data? Neural Nets FAQ](http://www.faqs.org/faqs/ai-faq/neural-nets/part2/)

## Cell 15 [code]

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

Output: none.

## Cell 16 [code]

```python
print(scaler.mean_)
print(scaler.scale_)
```

Output (stream):

```
[3.74511057e+00 1.14801980e+01 1.11044307e+01 6.18811881e-02
 5.57355941e-01 6.26708168e+00 6.90106436e+01 3.74027079e+00
 9.44059406e+00 4.05898515e+02 1.84759901e+01 3.54783168e+02
 1.27408168e+01]
[9.22929073e+00 2.37382770e+01 6.80287253e+00 2.40939633e-01
 1.17147847e-01 7.08908627e-01 2.79060634e+01 2.02770050e+00
 8.68758849e+00 1.66168506e+02 2.19765689e+00 9.39946015e+01
 7.24556085e+00]
```

Output is not truncated. These are the 13 per-feature means (`mean_`) and standard deviations (`scale_`) fitted on the training set.

## Cell 17 [markdown]

**Napomena**: Za standardizaciju podataka iz skupa za testiranje koriste se $\mu$ i $\sigma$ izračunati na **skupu za treniranje**.

## Cell 18 [code]

```python
# ### 2. način
# mu = X_train.mean(axis=0)
# std = X_train.std(axis=0)
# X_train -= mu
# X_train /= std
# X_test -= mu
# X_test /= std
```

Output: none. This cell is entirely commented out. It is an alternative (manual) standardization method, with the same logic as the scaler: stats from train are applied to test.

## Cell 19 [code]

```python
# print(mu)
# print(std)
```

Output: none. Also fully commented out.

## Cell 20 [markdown]

## Neuronska mreža

## Cell 21 [markdown]

##### Arhitektura mreže

## Cell 22 [code]

```python
def konstruiraj_model():
    model = tf.keras.models.Sequential([
        tf.keras.Input(shape=(X_train.shape[1],)),  # novi ulazni sloj
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1)  # izlazni sloj bez aktivacije
    ])

    model.compile(loss='mse', optimizer='rmsprop', metrics=['mae'])
    return model
```

Output: none.

## Cell 23 [markdown]

Kada se radi o problemu regresije, neuronska mreža za vrijeme treniranja obično minimizira `mse` (*Mean Squared Error*), odnosno **srednju kvadratnu pogrešku**

$$MSE = \frac{1}{n} \sum\limits_{i=1}^n (y_i - \hat{y_i})^2,$$

pri čemu je
- *n* - broj primjera
- $y_i$ - točna vrijednost izlaza
- $\hat{y}_i$ - predviđena vrijednost.

<br>

U našem primjeru, za vrijeme treniranja također pratimo i vrijednosti `mae` (*Mean Absolute Error*), tj. **srednje apsolutne pogreške**:

$$MAE=\frac{1}{n} \sum\limits_{i=1}^n |y_i - \hat{y_i}|.$$

## Cell 24 [code]

```python
model = konstruiraj_model()
```

Output: none.

## Cell 25 [code]

```python
model.summary()
```

Output:

```
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ dense (Dense)                   │ (None, 64)             │           896 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (Dense)                 │ (None, 64)             │         4,160 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_2 (Dense)                 │ (None, 1)              │            65 │
└─────────────────────────────────┴────────────────────────┴───────────────┘
 Total params: 5,121 (20.00 KB)
 Trainable params: 5,121 (20.00 KB)
 Non-trainable params: 0 (0.00 B)
```

Output is not truncated.

## Cell 26 [code]

```python
tf.keras.utils.plot_model(
    model,
    show_shapes=True,         # prikazuje dimenzije svakog sloja
    show_layer_names=True,    # prikazuje imena slojeva
    show_dtype=False,         # po želji — možeš staviti True
    dpi=75
)
```

Output: image (model diagram).

[Figure: Keras plot_model diagram, top to bottom. Block 1 "dense (Dense)": Input shape (None, 13), Output shape (None, 64). Block 2 "dense_1 (Dense)": Input shape (None, 64), Output shape (None, 64). Block 3 "dense_2 (Dense)": Input shape (None, 64), Output shape (None, 1). Arrows connect the blocks in sequence. Layer names and shapes are shown, dtype is not.]

## Cell 27 [markdown]

##### Treniranje

## Cell 28 [code]

```python
povijest = model.fit(X_train, y_train, verbose=1, epochs=50, batch_size=16)
```

Output (stream). Model is trained on the full training set (404 samples, batch_size 16, so 26 steps per epoch). All 50 epochs are listed below (loss and mae). Per-epoch timings are omitted from the table.

| Epoch | loss | mae |
|---|---|---|
| 1 | 475.1039 | 19.9702 |
| 2 | 277.3668 | 14.5859 |
| 3 | 132.9380 | 9.1092 |
| 4 | 68.0754 | 6.2835 |
| 5 | 39.3555 | 4.5811 |
| 6 | 26.0034 | 3.6019 |
| 7 | 21.1576 | 3.1783 |
| 8 | 18.4597 | 2.9611 |
| 9 | 16.5804 | 2.7831 |
| 10 | 15.3415 | 2.7109 |
| 11 | 14.4064 | 2.6369 |
| 12 | 13.2560 | 2.5621 |
| 13 | 12.6111 | 2.4685 |
| 14 | 11.7445 | 2.4305 |
| 15 | 11.5468 | 2.4136 |
| 16 | 11.0574 | 2.3960 |
| 17 | 10.6969 | 2.2984 |
| 18 | 10.4071 | 2.3474 |
| 19 | 10.2869 | 2.2987 |
| 20 | 9.9432 | 2.2418 |
| 21 | 9.8076 | 2.2273 |
| 22 | 9.5812 | 2.1859 |
| 23 | 9.3356 | 2.1668 |
| 24 | 9.5608 | 2.1790 |
| 25 | 9.1220 | 2.1584 |
| 26 | 9.0142 | 2.1374 |
| 27 | 8.9461 | 2.1198 |
| 28 | 8.6379 | 2.0863 |
| 29 | 8.6289 | 2.1275 |
| 30 | 8.5860 | 2.0555 |
| 31 | 8.3533 | 2.0826 |
| 32 | 7.9455 | 1.9731 |
| 33 | 8.2654 | 2.0423 |
| 34 | 8.0165 | 2.0347 |
| 35 | 7.7549 | 1.9701 |
| 36 | 7.9355 | 1.9889 |
| 37 | 7.8950 | 1.9787 |
| 38 | 7.6552 | 1.9473 |
| 39 | 7.8010 | 1.9991 |
| 40 | 7.5610 | 1.9172 |
| 41 | 7.5930 | 1.9142 |
| 42 | 7.2638 | 1.9062 |
| 43 | 7.3900 | 1.9405 |
| 44 | 7.1734 | 1.8630 |
| 45 | 7.1983 | 1.8931 |
| 46 | 7.1197 | 1.8624 |
| 47 | 7.0002 | 1.8840 |
| 48 | 7.0265 | 1.8929 |
| 49 | 6.9230 | 1.8534 |
| 50 | 6.8097 | 1.8352 |

Each epoch took about 2s for epoch 1 and 3 to 5 ms afterwards. Output is not truncated in the notebook.

## Cell 29 [markdown]

##### Evaluacija

## Cell 30 [code]

```python
model.predict(X_test[:5])               # predviđanja mreže trenirane 25 epoha na podacima iz skupa za testiranje
```

Output (stream): `1/1 0s 44ms/step`

Output:

```
array([[ 8.521614],
       [19.229258],
       [22.91494 ],
       [33.252632],
       [26.265486]], dtype=float32)
```

Note: the comment in the code says "trenirane 25 epoha" (trained 25 epochs), but the model in Cell 28 was trained for 50 epochs.

## Cell 31 [code]

```python
y_test[:5]                              # točne vrijednosti
```

Output:

```
array([ 7.2, 18.8, 19. , 27. , 22.2])
```

## Cell 32 [code]

```python
test_mse, test_mae = model.evaluate(X_test, y_test, verbose = 0)
print('MSE na skupu za testiranje: {:.4f}'.format(test_mse))
print('MAE na skupu za testiranje: {:.4f}'.format(test_mae))
```

Output (stream):

```
MSE na skupu za testiranje: 19.7004
MAE na skupu za testiranje: 2.7506
```

## Cell 33 [markdown]

Interpretacija (MAE) <br>
> Primjerice, MAE = 3.2045$\implies$ predviđanja se u prosjeku za 3204.5\$ razlikuju od točnih vrijednosti.

## Cell 34 [code]

```python
plt.figure(figsize=(10,5))
plt.scatter(y_test, model.predict(X_test))
plt.plot(range(5,55), range(5,55))
plt.xlabel('Točna vrijednost')
plt.ylabel('Predviđena vrijednost')
plt.show()
```

Output (stream): `4/4 0s 35ms/step`

[Figure: scatter plot, 10x5 in. X-axis "Točna vrijednost" (true value), range about 5 to 50. Y-axis "Predviđena vrijednost" (predicted value), range about 5 to 52. There are 102 blue points (one per test sample). Most points lie close to the diagonal reference line y = x drawn from (5,5) to (54,54). Points are dense in the 15 to 30 range. Predictions for true values 5 to 15 fall roughly between 7 and 17. Overall the spread is moderate, with a few clear misses. The clearest outlier is at true ~22 with predicted ~52. Two others are at true ~27 to 28 with predicted ~15 to 18. Some high-value samples (true 43 to 50) are predicted at 38 to 49, with one at true 50 predicted near 43 and another near 47 to 49. The points for the highest true values (~50) are underestimated.]

## Cell 35 [markdown]

## Odabir "boljih" vrijednosti hiperparametara

> *Koju veličinu mini-grupe odabrati? Koliko neurona po pojedinom sloju mreže? Koliko  dugo trenirati neuronsku mrežu, koliko epoha?*

## Cell 36 [markdown]

Odabrane vrijednosti nekih **hiperparametara** neuronske mreže *(veličina mini grupe tj. batch-size, broja neurona po sloju, broj slojeva mreže, broj epoha koji treniramo mrežu, itd.)* mogu značajno utjecati na konačnu generalizacijsku sposobnost modela, stoga bi željeli odabrati "dobre" vrijednosti za te parametre.

- Za evaluaciju mreže **dok prilagođavamo vrijednosti hiperparametara** (ili dok se ona trenira) koristi se **skup podataka za validaciju**.

**Najčešće se za validaciju "uzme" manji dio podataka iz skupa za treniranje.**

## Cell 37 [code]

```python
print(X_train.shape[0])
print(round(X_train.shape[0]*0.2))            # kada bi za validaciju "uzeli" 20% podataka iz skupa za treniranje
```

Output (stream):

```
404
81
```

## Cell 38 [markdown]

Na raspolaganju imamo jako malo podataka pa bi u našem skupu za validaciju bilo cca 100 primjera ili manje.

> **Procjena pogreške neće biti dobra**; rezultati se mogu značajno mijenjati ovisno o tome koje su točke odabrane u skup za validaciju $\implies$ **K-struka unakrsna validacija**.

## Cell 39 [markdown]

### K-struka unakrsna validacija (engl. *K-fold Cross-Validation*)

- dijelimo podatke iz skupa za treniranje na *K* "preklopa"
- instanciramo *K* identičnih modela/mreža
- svaki treniramo koristeći *K*-1 preklop za učenje, a preostali 1 za evaluaciju
- rezultat validacije **srednja vrijednost** *K* dobivenih rezultata validacije.

## Cell 40 [markdown]

Primjer za *K=5*
<br> <br> <br>
<img alt='cross_validation' src='https://scikit-learn.org/stable/_images/grid_search_cross_validation.png' width='55%'>

[Figure: external image (scikit-learn grid_search_cross_validation illustration, alt "cross_validation", width 55%), showing K=5 cross-validation. It is not saved in the notebook output and was not inspected.]

## Cell 41 [code]

```python
from sklearn.model_selection import KFold
```

Output: none.

## Cell 42 [code]

```python
k = 5
kf = KFold(n_splits = k)
```

Output: none.

## Cell 43 [code]

```python
split_no = 1
for train, val in kf.split(X_train):
    print(f'\nSPLIT {split_no}\n')
    print(f'Train: {train}\n')
    print(f'Val: {val}\n')
    print('-'*100)
    split_no += 1
```

Output (stream). Full index arrays are printed by the notebook. Summary of the five folds (404 samples, no shuffle, so folds are contiguous blocks):

- SPLIT 1: Val = indices 0 to 80 (81 samples). Train = indices 81 to 403 (323 samples).
- SPLIT 2: Val = indices 81 to 161 (81 samples). Train = 0 to 80 and 162 to 403 (323 samples).
- SPLIT 3: Val = indices 162 to 242 (81 samples). Train = 0 to 161 and 243 to 403 (323 samples).
- SPLIT 4: Val = indices 243 to 323 (81 samples). Train = 0 to 242 and 324 to 403 (323 samples).
- SPLIT 5: Val = indices 324 to 403 (80 samples). Train = 0 to 323 (324 samples).

Each split is followed by a line of 100 dashes. The index arrays are reproduced in the notebook output and are summarized here as contiguous ranges.

## Cell 44 [code]

```python
br_epoha = 50
mae_per_split = []
split_no = 1

for train, val in kf.split(X_train):
  tf.keras.backend.clear_session()
  print(f'\nprocessing SPLIT #{split_no}')

  data_train = X_train[train]
  labels_train = y_train[train]
  data_val = X_train[val]
  labels_val = y_train[val]

  model = konstruiraj_model()
  model.fit(data_train, labels_train,
            epochs=br_epoha,
            batch_size=16,
            verbose=1,
            validation_data=(data_val, labels_val))

  _, val_mae = model.evaluate(data_val, labels_val, verbose=0)
  mae_per_split.append(val_mae)

  split_no += 1
```

Output (stream). Each split trains a new model for 50 epochs (batch_size 16, 21 steps per epoch, since fold training size is 323). All 50 epochs of each split are listed below (loss, mae, val_loss, val_mae; per-epoch timings are omitted). Epoch 50 is the last line of each split.

processing SPLIT #1

Split 1 (loss, mae | val_loss, val_mae):

| Epoch | loss | mae | val_loss | val_mae |
|---|---|---|---|---|
| 1 | 562.0942 | 21.9100 | 381.5189 | 17.7966 |
| 2 | 447.3982 | 19.2135 | 277.7978 | 14.7297 |
| 3 | 310.8526 | 15.4950 | 164.2789 | 10.7333 |
| 4 | 176.7676 | 10.9768 | 79.1044 | 6.6341 |
| 5 | 89.4260 | 7.1766 | 45.0404 | 4.6066 |
| 6 | 51.5567 | 5.3815 | 34.1547 | 4.0397 |
| 7 | 35.9267 | 4.4228 | 27.8387 | 3.4577 |
| 8 | 28.4573 | 3.9391 | 23.9009 | 3.0204 |
| 9 | 23.8339 | 3.5357 | 21.7995 | 2.8536 |
| 10 | 21.3698 | 3.2973 | 20.0874 | 2.9565 |
| 11 | 19.8174 | 3.1901 | 18.5571 | 2.7450 |
| 12 | 18.5335 | 3.0771 | 17.9141 | 2.7137 |
| 13 | 17.7592 | 2.9599 | 16.6388 | 2.6144 |
| 14 | 16.6937 | 2.8779 | 15.6098 | 2.4796 |
| 15 | 16.0035 | 2.7831 | 15.0422 | 2.4128 |
| 16 | 15.1841 | 2.7370 | 14.3035 | 2.5888 |
| 17 | 14.4607 | 2.6532 | 13.2960 | 2.2975 |
| 18 | 14.0672 | 2.5909 | 12.7715 | 2.3679 |
| 19 | 13.4887 | 2.5918 | 12.2202 | 2.3055 |
| 20 | 12.8460 | 2.5343 | 12.7282 | 2.1780 |
| 21 | 12.6564 | 2.4952 | 12.5556 | 2.5384 |
| 22 | 12.4903 | 2.4621 | 11.2864 | 2.2863 |
| 23 | 12.2062 | 2.4634 | 10.8290 | 2.2621 |
| 24 | 11.9187 | 2.4263 | 10.5507 | 2.2109 |
| 25 | 11.6429 | 2.4269 | 10.4949 | 2.1833 |
| 26 | 11.3931 | 2.4473 | 10.1530 | 2.0466 |
| 27 | 11.1938 | 2.3785 | 10.4092 | 1.9853 |
| 28 | 11.2344 | 2.3435 | 9.9906 | 2.0985 |
| 29 | 10.9409 | 2.3440 | 9.7818 | 1.9547 |
| 30 | 10.8003 | 2.2967 | 9.2645 | 2.0327 |
| 31 | 10.6812 | 2.3086 | 8.9840 | 2.0202 |
| 32 | 10.3670 | 2.3026 | 9.5572 | 2.0179 |
| 33 | 10.2338 | 2.2918 | 9.1095 | 1.9060 |
| 34 | 10.2473 | 2.2689 | 8.9224 | 1.9181 |
| 35 | 10.1781 | 2.2543 | 8.9077 | 2.0944 |
| 36 | 9.7535 | 2.1778 | 9.1392 | 1.9977 |
| 37 | 10.0972 | 2.2595 | 9.1328 | 1.9215 |
| 38 | 9.8891 | 2.2043 | 8.8423 | 2.0999 |
| 39 | 9.8493 | 2.2360 | 8.5431 | 1.9325 |
| 40 | 9.5594 | 2.1877 | 8.4043 | 2.0186 |
| 41 | 9.6671 | 2.2059 | 8.3288 | 1.8436 |
| 42 | 9.4517 | 2.1861 | 8.6109 | 2.0915 |
| 43 | 9.6343 | 2.2115 | 8.1392 | 1.8587 |
| 44 | 9.3565 | 2.1699 | 8.2689 | 1.8838 |
| 45 | 9.2237 | 2.1265 | 8.0617 | 1.8592 |
| 46 | 9.2414 | 2.1632 | 8.1102 | 1.9214 |
| 47 | 9.1289 | 2.1430 | 8.1661 | 1.9979 |
| 48 | 9.1819 | 2.1278 | 8.1318 | 1.9098 |
| 49 | 8.9854 | 2.1162 | 7.8075 | 1.8676 |
| 50 | 9.0653 | 2.1266 | 8.0555 | 1.7762 |

processing SPLIT #2

Split 2:

| Epoch | loss | mae | val_loss | val_mae |
|---|---|---|---|---|
| 1 | 530.3933 | 21.2073 | 565.2386 | 21.5021 |
| 2 | 416.5990 | 18.3394 | 418.0428 | 18.1123 |
| 3 | 281.1819 | 14.5175 | 257.4006 | 13.8139 |
| 4 | 155.8743 | 10.1874 | 118.6325 | 8.8894 |
| 5 | 71.9506 | 6.4150 | 50.1265 | 5.5017 |
| 6 | 43.8156 | 4.7046 | 34.1176 | 4.6836 |
| 7 | 32.9881 | 4.0022 | 28.9682 | 4.3249 |
| 8 | 27.5051 | 3.6877 | 25.5794 | 4.0548 |
| 9 | 23.9345 | 3.3883 | 25.5446 | 3.9216 |
| 10 | 21.2011 | 3.1639 | 23.3756 | 3.7588 |
| 11 | 19.1039 | 3.0498 | 22.1831 | 3.6675 |
| 12 | 17.9901 | 2.9350 | 21.9230 | 3.5941 |
| 13 | 16.8696 | 2.8680 | 20.9278 | 3.5000 |
| 14 | 15.8535 | 2.7164 | 19.4098 | 3.4218 |
| 15 | 14.9005 | 2.6411 | 19.5452 | 3.4001 |
| 16 | 13.9307 | 2.5734 | 19.5914 | 3.4475 |
| 17 | 13.6866 | 2.5933 | 18.1142 | 3.3176 |
| 18 | 12.9378 | 2.4966 | 18.2500 | 3.3215 |
| 19 | 12.3127 | 2.4218 | 16.3256 | 3.1980 |
| 20 | 12.0140 | 2.3663 | 17.2311 | 3.2485 |
| 21 | 11.4938 | 2.3501 | 17.5940 | 3.2431 |
| 22 | 11.3131 | 2.3513 | 15.4251 | 3.1003 |
| 23 | 10.8615 | 2.3119 | 15.5244 | 3.0917 |
| 24 | 10.6875 | 2.2997 | 14.9218 | 3.0632 |
| 25 | 10.6032 | 2.2610 | 14.9611 | 3.0911 |
| 26 | 10.0775 | 2.1972 | 16.9737 | 3.2702 |
| 27 | 9.9782 | 2.2471 | 15.3158 | 3.1202 |
| 28 | 9.7881 | 2.2317 | 15.4136 | 3.1200 |
| 29 | 9.7876 | 2.1871 | 16.0549 | 3.1721 |
| 30 | 9.4850 | 2.1670 | 16.4220 | 3.1923 |
| 31 | 9.5497 | 2.1794 | 14.6193 | 3.0379 |
| 32 | 9.2356 | 2.1135 | 14.7424 | 3.0634 |
| 33 | 8.9637 | 2.1074 | 14.0418 | 2.9952 |
| 34 | 8.9917 | 2.0724 | 15.5651 | 3.1171 |
| 35 | 8.7949 | 2.0768 | 13.8144 | 2.9711 |
| 36 | 8.5205 | 2.0773 | 13.8894 | 2.9560 |
| 37 | 8.4285 | 2.0414 | 14.4002 | 3.0379 |
| 38 | 8.4619 | 2.0108 | 15.4202 | 3.1513 |
| 39 | 8.4549 | 2.0334 | 14.2076 | 2.9947 |
| 40 | 8.0812 | 2.0179 | 15.7045 | 3.1273 |
| 41 | 8.1216 | 2.0398 | 15.0608 | 3.1008 |
| 42 | 7.9169 | 1.9692 | 14.3907 | 2.9189 |
| 43 | 8.0798 | 1.9979 | 12.9174 | 2.7789 |
| 44 | 7.9887 | 1.9466 | 14.5623 | 3.0087 |
| 45 | 7.8140 | 1.9591 | 13.3776 | 2.8789 |
| 46 | 7.7839 | 1.9700 | 13.5897 | 2.9210 |
| 47 | 7.7066 | 1.9752 | 13.3811 | 2.8843 |
| 48 | 7.7317 | 1.9345 | 12.9766 | 2.8325 |
| 49 | 7.4211 | 1.8982 | 13.8384 | 2.9163 |
| 50 | 7.5709 | 1.9184 | 13.5531 | 2.8784 |

processing SPLIT #3

Split 3:

| Epoch | loss | mae | val_loss | val_mae |
|---|---|---|---|---|
| 1 | 571.1016 | 21.8392 | 449.6026 | 19.8591 |
| 2 | 454.4328 | 19.0154 | 337.6357 | 16.8448 |
| 3 | 319.3785 | 15.3901 | 211.9577 | 12.7987 |
| 4 | 190.8243 | 11.2375 | 113.7908 | 8.9826 |
| 5 | 104.4066 | 7.8683 | 61.0753 | 6.6220 |
| 6 | 66.2104 | 6.1460 | 34.9878 | 4.9084 |
| 7 | 45.6441 | 4.9647 | 23.8448 | 3.9970 |
| 8 | 34.5272 | 4.2381 | 17.7630 | 3.4305 |
| 9 | 27.8085 | 3.6759 | 14.6569 | 3.0685 |
| 10 | 24.1379 | 3.4286 | 13.1042 | 2.8408 |
| 11 | 22.1932 | 3.2679 | 12.2535 | 2.7171 |
| 12 | 20.2640 | 3.1044 | 12.1262 | 2.6899 |
| 13 | 18.5426 | 3.0369 | 10.9425 | 2.4782 |
| 14 | 17.4867 | 2.9107 | 10.7765 | 2.5142 |
| 15 | 16.3611 | 2.8145 | 10.9826 | 2.5522 |
| 16 | 15.3962 | 2.7638 | 10.2531 | 2.3646 |
| 17 | 14.5234 | 2.6414 | 9.8619 | 2.3527 |
| 18 | 14.1540 | 2.6287 | 9.7404 | 2.3627 |
| 19 | 13.6204 | 2.6263 | 9.5957 | 2.3213 |
| 20 | 12.6772 | 2.5240 | 12.4913 | 2.8112 |
| 21 | 12.6136 | 2.5592 | 9.3418 | 2.3315 |
| 22 | 12.0535 | 2.4895 | 9.5300 | 2.3345 |
| 23 | 11.6906 | 2.4025 | 10.0293 | 2.4427 |
| 24 | 11.7056 | 2.4395 | 9.5428 | 2.4045 |
| 25 | 11.2777 | 2.3986 | 9.4708 | 2.4112 |
| 26 | 11.0907 | 2.3766 | 9.4787 | 2.3863 |
| 27 | 10.7308 | 2.3151 | 10.7270 | 2.6009 |
| 28 | 10.4502 | 2.3159 | 10.4018 | 2.5757 |
| 29 | 10.5160 | 2.3425 | 9.7145 | 2.4881 |
| 30 | 10.3402 | 2.2777 | 9.2508 | 2.4241 |
| 31 | 9.9486 | 2.2450 | 8.5249 | 2.2930 |
| 32 | 9.9422 | 2.2149 | 10.7532 | 2.6356 |
| 33 | 9.8989 | 2.2400 | 8.8897 | 2.3683 |
| 34 | 9.4120 | 2.1915 | 9.1296 | 2.4128 |
| 35 | 9.6066 | 2.1840 | 8.6786 | 2.3198 |
| 36 | 9.4194 | 2.1711 | 8.9066 | 2.3850 |
| 37 | 9.2321 | 2.1606 | 10.1870 | 2.4976 |
| 38 | 9.2621 | 2.1394 | 9.9233 | 2.4745 |
| 39 | 8.9461 | 2.0979 | 8.9515 | 2.3784 |
| 40 | 8.9127 | 2.0940 | 9.1341 | 2.4136 |
| 41 | 8.7071 | 2.0935 | 9.0329 | 2.3153 |
| 42 | 8.7705 | 2.0946 | 8.8093 | 2.3197 |
| 43 | 8.5925 | 2.0413 | 8.5828 | 2.3373 |
| 44 | 8.4779 | 2.0273 | 10.0691 | 2.5451 |
| 45 | 8.2744 | 2.0492 | 8.6145 | 2.3435 |
| 46 | 8.3092 | 2.0152 | 9.0824 | 2.4113 |
| 47 | 8.3474 | 2.0509 | 8.4379 | 2.2579 |
| 48 | 8.1160 | 1.9691 | 8.5874 | 2.3405 |
| 49 | 8.1777 | 1.9631 | 10.4585 | 2.6395 |
| 50 | 7.7810 | 1.9511 | 8.5377 | 2.3440 |

processing SPLIT #4

Split 4:

| Epoch | loss | mae | val_loss | val_mae |
|---|---|---|---|---|
| 1 | 496.2241 | 20.4205 | 442.7721 | 18.7190 |
| 2 | 342.2467 | 16.5744 | 275.5884 | 14.1363 |
| 3 | 189.8043 | 11.6484 | 143.1828 | 9.2936 |
| 4 | 89.4596 | 7.3721 | 78.6377 | 6.5102 |
| 5 | 48.7421 | 5.2715 | 59.7855 | 5.3931 |
| 6 | 35.0861 | 4.3574 | 45.2819 | 4.4080 |
| 7 | 27.2447 | 3.9144 | 38.7866 | 3.8980 |
| 8 | 23.2045 | 3.6184 | 36.1580 | 3.6674 |
| 9 | 20.3701 | 3.3456 | 32.6075 | 3.4275 |
| 10 | 18.5449 | 3.2002 | 31.2591 | 3.3550 |
| 11 | 16.7693 | 3.0350 | 28.9612 | 3.2374 |
| 12 | 14.9211 | 2.8357 | 28.3476 | 3.1106 |
| 13 | 13.7648 | 2.7205 | 26.7433 | 3.0189 |
| 14 | 12.6122 | 2.6234 | 25.5322 | 2.9627 |
| 15 | 11.7438 | 2.5324 | 24.3519 | 2.8707 |
| 16 | 11.0702 | 2.4333 | 25.2269 | 2.9020 |
| 17 | 10.5005 | 2.3839 | 23.1297 | 2.7608 |
| 18 | 9.8410 | 2.3391 | 23.1778 | 2.7320 |
| 19 | 9.6476 | 2.2919 | 23.2004 | 2.7797 |
| 20 | 9.1928 | 2.2810 | 25.0243 | 2.8097 |
| 21 | 9.1598 | 2.2362 | 22.6599 | 2.7429 |
| 22 | 8.6932 | 2.1910 | 22.5527 | 2.8082 |
| 23 | 8.4763 | 2.1552 | 21.7860 | 2.6996 |
| 24 | 8.4194 | 2.2001 | 21.0035 | 2.6740 |
| 25 | 8.0877 | 2.1289 | 20.1301 | 2.6799 |
| 26 | 7.8169 | 2.1083 | 22.7876 | 2.8757 |
| 27 | 7.9369 | 2.1269 | 21.0456 | 2.6775 |
| 28 | 7.5270 | 2.0883 | 24.8743 | 2.9907 |
| 29 | 7.6023 | 2.0825 | 20.7527 | 2.6522 |
| 30 | 7.5607 | 2.0841 | 21.4403 | 2.7958 |
| 31 | 7.4281 | 2.0455 | 20.7013 | 2.6513 |
| 32 | 7.1895 | 2.0232 | 23.3917 | 2.8597 |
| 33 | 7.1495 | 2.0369 | 21.1953 | 2.7035 |
| 34 | 7.1832 | 2.0323 | 22.1178 | 2.8583 |
| 35 | 6.8444 | 1.9692 | 20.1808 | 2.5955 |
| 36 | 6.9726 | 1.9841 | 20.7898 | 2.6523 |
| 37 | 6.7704 | 1.9417 | 19.3685 | 2.5699 |
| 38 | 6.7536 | 1.9608 | 20.3870 | 2.6282 |
| 39 | 6.6064 | 1.9510 | 22.2462 | 2.7849 |
| 40 | 6.5351 | 1.9444 | 20.3339 | 2.5623 |
| 41 | 6.4819 | 1.9003 | 19.9586 | 2.6033 |
| 42 | 6.3906 | 1.9025 | 18.9063 | 2.5292 |
| 43 | 6.4646 | 1.8915 | 20.9525 | 2.6147 |
| 44 | 6.1516 | 1.8703 | 19.2823 | 2.5700 |
| 45 | 6.1527 | 1.8722 | 18.8785 | 2.6018 |
| 46 | 6.1566 | 1.8767 | 20.9708 | 2.6389 |
| 47 | 5.8099 | 1.8254 | 21.0595 | 2.6408 |
| 48 | 5.8865 | 1.8050 | 20.4631 | 2.6170 |
| 49 | 5.9103 | 1.7975 | 19.4819 | 2.6964 |
| 50 | 5.7911 | 1.8199 | 21.5685 | 2.7377 |

processing SPLIT #5

Split 5:

| Epoch | loss | mae | val_loss | val_mae |
|---|---|---|---|---|
| 1 | 497.6399 | 20.2943 | 489.7699 | 20.0980 |
| 2 | 347.9119 | 16.3738 | 315.6392 | 15.4045 |
| 3 | 193.1694 | 11.3739 | 171.6246 | 10.1725 |
| 4 | 96.0373 | 7.5166 | 92.1323 | 7.3598 |
| 5 | 54.7396 | 5.5190 | 56.9995 | 5.8224 |
| 6 | 38.0934 | 4.4631 | 42.2062 | 4.9602 |
| 7 | 29.7242 | 3.8587 | 33.7257 | 4.4332 |
| 8 | 25.1296 | 3.4544 | 28.0527 | 4.1488 |
| 9 | 22.3946 | 3.2500 | 25.5244 | 3.8897 |
| 10 | 20.4497 | 3.0472 | 22.2189 | 3.6997 |
| 11 | 18.6130 | 2.9387 | 21.3437 | 3.5969 |
| 12 | 17.6363 | 2.8776 | 19.3718 | 3.4369 |
| 13 | 16.5468 | 2.7365 | 18.6095 | 3.3449 |
| 14 | 15.4768 | 2.6909 | 17.9206 | 3.3048 |
| 15 | 14.7948 | 2.6232 | 17.2685 | 3.1697 |
| 16 | 13.7047 | 2.4924 | 16.5870 | 3.1374 |
| 17 | 13.4708 | 2.4962 | 16.2033 | 2.9997 |
| 18 | 12.7644 | 2.4067 | 15.7524 | 3.0562 |
| 19 | 11.9132 | 2.3850 | 17.3378 | 3.0353 |
| 20 | 11.9314 | 2.3701 | 15.6179 | 2.9081 |
| 21 | 11.5811 | 2.3870 | 15.4737 | 3.0369 |
| 22 | 11.3839 | 2.2677 | 15.2381 | 2.9567 |
| 23 | 10.5666 | 2.2245 | 15.6822 | 2.9460 |
| 24 | 10.6722 | 2.2533 | 16.1119 | 2.8426 |
| 25 | 10.5862 | 2.2672 | 16.5856 | 2.8874 |
| 26 | 9.9438 | 2.2481 | 16.0562 | 2.9040 |
| 27 | 9.8402 | 2.1792 | 16.0844 | 2.9169 |
| 28 | 9.8571 | 2.1675 | 15.9834 | 2.7944 |
| 29 | 9.7361 | 2.1340 | 16.0041 | 2.7820 |
| 30 | 9.3179 | 2.1204 | 15.5921 | 2.8217 |
| 31 | 9.2288 | 2.1001 | 16.1357 | 2.8130 |
| 32 | 9.1995 | 2.1099 | 15.7099 | 2.8345 |
| 33 | 8.7899 | 2.0602 | 18.1744 | 2.9089 |
| 34 | 8.8572 | 2.1293 | 17.0222 | 3.0305 |
| 35 | 8.7579 | 2.0582 | 16.3662 | 2.7088 |
| 36 | 8.6346 | 2.0572 | 16.3817 | 2.6999 |
| 37 | 8.5272 | 2.0218 | 17.7849 | 2.9819 |
| 38 | 8.3817 | 2.0142 | 16.6382 | 2.8697 |
| 39 | 8.4231 | 1.9953 | 17.3663 | 2.8322 |
| 40 | 8.2553 | 2.0021 | 16.6214 | 2.7416 |
| 41 | 8.0744 | 1.9663 | 17.4896 | 2.9318 |
| 42 | 8.3278 | 1.9909 | 16.9031 | 2.7368 |
| 43 | 7.9928 | 1.9708 | 18.8201 | 3.0305 |
| 44 | 7.8965 | 1.9419 | 17.4614 | 2.7295 |
| 45 | 7.7531 | 1.9174 | 16.9713 | 2.7955 |
| 46 | 7.6799 | 1.9622 | 17.1328 | 2.7010 |
| 47 | 7.8456 | 1.9373 | 16.4415 | 2.7974 |
| 48 | 7.4132 | 1.8788 | 17.9281 | 2.7480 |
| 49 | 7.6472 | 1.8959 | 17.9020 | 2.7012 |
| 50 | 7.3320 | 1.8830 | 17.4535 | 2.6961 |

## Cell 45 [code]

```python
# 3. ispišite vrijednost MAE za svaki split/MODEL (njih 5)
print('MAE\n' + '-'*20)
for i in range(len(mae_per_split)):
  print('Split {}: {:.4f}'.format(i+1, mae_per_split[i]))

# 4. ispišite aritmetičku sredinu za MAE koju ste dobili pomoću tih 5 različitih modela
print('\nSrednja vrijednost: {:.4f}'.format(np.mean(mae_per_split)))
```

Output (stream):

```
MAE
--------------------
Split 1: 1.9783
Split 2: 2.9408
Split 3: 2.3881
Split 4: 2.7245
Split 5: 2.7063

Srednja vrijednost: 2.5476
```

Output is not truncated. The comments "3." and "4." refer to numbered items of the assignment, which are the printing and averaging steps.

## Cell 46 [markdown]

# Zadaci za samostalan rad

> Riješite u bilježnici `ImePrezime_Vj05.ipynb`

## Cell 47 [markdown]

### Zadatak 1.

Modificirajte metodu `konstruiraj_model` tako da kao ulazni parametar/parametre prima brojeve neurona koji će se koristiti u **skrivenim** slojevima mreže.

## Cell 48 [markdown]

### Zadatak 2.


Koristeći metodu K-struke unakrsne validacije odaberite "najbolju" kombinaciju vrijednosti hiperparametara:
1. broj neurona u skrivenim slojevima mreže
  - usporedite barem dvije proizvoljne arhitekture mreže (npr. ona koja ima 64 neurona u oba skrivena sloja i one koja ima 64 neurona u prvom skrivenom sloju i 32 neurona u drugom skrivenom sloju)
2. veličina mini-grupe tj. `batch_size`
  - usporedite vrijednosti `batch_size` $\in \{8, 16, 32, 64\}$.


> **Napomena:** <br>
> iskoristite modificiranu metodu `konstruiraj_model` iz Zadatka 1.

## Cell 49 [markdown]

### Zadatak 3

Trenirajte neuronsku mrežu "otpočetka" (50 epoha) na cijelom originalnom skupu za treniranje s najpovoljnijom kombinacijom hiperparametara iz *Zadatka 2*.

## Cell 50 [markdown]

### Zadatak 4

Evaluirajte dobiveni model na skupu za testiranje.
> Usporedite rezultate s onima dobivenim na vježbama s "fiksnom" vrijednosti hiperparametara.

## Key takeaways

**Task and data**
- Regression on the Boston Housing dataset (Keras `boston_housing`). Target: median home value in thousands of USD (y ranges 5.0 to 50.0, median 20.75 in the training set). Input: 13 features (crime rate, property tax rate, pupil-teacher ratio, etc.).
- Split: 404 train, 102 test. Only ~400 samples, so validation estimates are unstable, which motivates K-fold cross-validation.

**Preprocessing**
- Per-feature standardization z = (x - mu) / sigma with `StandardScaler`, fit on the training set only. The test set is transformed with the training mu and sigma.
- A manual alternative (mean and std on train, applied to both) is written in Cell 18 but fully commented out.

**Architecture and training (fixed hyperparameters)**
- `konstruiraj_model()`: Sequential, Input(13), Dense(64, relu), Dense(64, relu), Dense(1, linear). Total 5,121 parameters.
- Loss `mse`, optimizer `rmsprop`, metric `mae`.
- Single-model training: 50 epochs, batch_size 16 (Cell 28).

**Metrics and formulas**
- MSE = (1/n) sum (y_i - yhat_i)^2 (training loss).
- MAE = (1/n) sum |y_i - yhat_i| (reported metric).
- Interpretation given by the author: target units are thousands of USD, so MAE of 3.2045 means about 3204.5 USD average error.

**Results**
- Single model, full train set, 50 epochs: final train loss 6.8097, train MAE 1.8352 (Cell 28 final epoch).
- Single model on test set (Cell 32): MSE 19.7004, MAE 2.7506. This corresponds to an average error of about 2,750 USD.
- Sample predictions on the first 5 test points (Cell 30) vs. true values (Cell 31): 8.52 vs 7.2, 19.23 vs 18.8, 22.91 vs 19.0, 33.25 vs 27.0, 26.27 vs 22.2. All five overpredict.
- Predicted vs. true scatter (Cell 34) is close to the diagonal overall, with notable misses for high-value houses (predicted below true at the 50 cap) and a single large outlier (true ~22, predicted ~52).

**K-fold cross-validation (Cells 39 to 45)**
- KFold(n_splits=5), no shuffle. Each fold has 81 validation samples (80 in the last fold) and 323 training samples (324 in the last).
- Per-fold validation MAE after 50 epochs (batch 16): 1.9783, 2.9408, 2.3881, 2.7245, 2.7063. Mean 2.5476.
- The per-fold `val_mae` printed in the last epoch of each fold (1.7762, 2.8784, 2.3440, 2.7377, 2.6961) differs slightly from the value from `model.evaluate` after training (1.9783, 2.9408, 2.3881, 2.7245, 2.7063). This difference is observed in the output and is not explained in the notebook.
- Fold-to-fold spread (about 1.0 MAE between best and worst fold) supports the author's point that the estimate depends strongly on which points land in validation.
- Cell 44 calls `tf.keras.backend.clear_session()` before building each new model.

**Hyperparameter questions raised by the notebook (Markdown, Cells 35 to 38)**
- Questions the author poses: mini-batch size, neurons per layer, number of layers, number of epochs.
- Practical rule stated: the validation set is usually a small part of the train set. A 20% split of 404 would be 81 samples, which the author considers too small for a reliable estimate.

**Notes on the author's work and the assignment**
- No student-written prose answers are present in the notebook. Markdown cells are the assignment text and the lecture material.
- The student's code covers the fixed-hyperparameter baseline (Cells 22 to 34) and a K-fold run of that same fixed architecture (Cells 41 to 45). The K-fold run includes the printing of the 5 MAEs and their mean, which the comments label as steps 3 and 4 of the assignment.
- Cell 30 comment says the model was "trained 25 epochs". The code in Cell 28 trains for 50 epochs. This is an inconsistency in the comment.
- Cell 33 contains a worked example of interpreting MAE: MAE 3.2045 corresponds to about 3204.5 USD.
- The `ImePrezime_Vj05.ipynb` assignment tasks (Cells 46 to 50) are not solved in this notebook. Task 1 (parameterize hidden layer sizes), Task 2 (compare architectures such as 64-64 vs 64-32 and batch sizes 8, 16, 32, 64 via K-fold), Task 3 (train on full training set with the best combination for 50 epochs) and Task 4 (evaluate on test set and compare with the fixed-hyperparameter run) have no corresponding code or output cells here. The work is expected in a separate student notebook.
