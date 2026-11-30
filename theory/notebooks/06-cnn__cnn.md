# Vježba 6: Konvolucijske neuronske mreže (source: exercises/06-cnn/cnn.ipynb)

Cell count covered: 39 (cells 00-38, in notebook order).

## Cell 00 [markdown]

<center>

## ARHITEKTURE NEURONSKIH MREŽA
## Vježba 6 <br> **Konvolucijske neruonske mreže**

</center>

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
```

(no output)

## Cell 02 [markdown]

### Skup podataka

> koristit ćemo **MNIST** skup podataka

<img src="https://miro.medium.com/v2/resize:fit:1200/1*v6Nn_zj8W0qsnk9Cc6Di_g.png" width=40%>

## Cell 03 [code]

```python
# Učitavanja podataka
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
```

Output (stream):

```
Downloading data from https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz
11490434/11490434 ━━━━━━━━━━━━━━━━━━━━ 0s 0us/step
```

(Download of the MNIST dataset, 11,490,434 bytes. Progress-bar ANSI codes stripped.)

## Cell 04 [markdown]

# Konvolucijske neuronske mreže

> Arhitektura neuronskih mreža prikaldna za rad s podacima koji imaju formu višedimenzionalnih nizova (**slike**).

Pokazala se iznimno uspješnom na različitim zadacima iz područja ***računalnog vida.***

## Cell 05 [markdown]

## Slojevi konvolucijske mreže

## Cell 06 [markdown]

### 1. **Konvolucijski slojevi**

## Cell 07 [markdown]

Osnova je operacija **konvolucije**:

> Konvolucija 5x5 ulaza  $\begin{bmatrix} 3 & 3 & 2 & 1 & 0 \\ 0 & 0 & 1 & 3 & 1 \\  3 & 1 & 2 & 2 & 3 \\  2 & 0 & 0 & 2 & 2 \\ 2 & 0 &0 & 0&1 \end{bmatrix}$ i 3x3 filtera $\begin{bmatrix}
  0 & 1 & 2 \\
  2 & 2 & 0 \\
  0 & 1 & 2
  \end{bmatrix}$: <br> <br>
> <img alt='konvolucija.png' src='https://miro.medium.com/max/535/1*Zx-ZMLKab7VOCQTxdZ1OAw.gif' width='50%'> <br><br>
 > - rezultat konvolucije = **mapa značajki** (engl. *feature map*) tj. **aktivacijska mapa**

## Cell 08 [markdown]

- Različiti filteri detektiraju različite značajke na slici.
- Vrijednosti (**težine**) filtera se uče za vrijeme treniranja mreže.
- Neuroni povezani samo **s dijelom ulaza**.
- Neuroni **dijele težine** $\implies$ reducira se broj parametara koji se uče.

## Cell 09 [markdown]

[**Konvolucijski sloj** u `tf.keras`-u](](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Conv2D)) prima kao parametar *broj filtera*, *dimenzije filtera* i *korak* (engl. *stride*):

<br>

<img src='https://drive.google.com/uc?id=1oQbRv7tu-pYejDxRRrqMain-N_QLdQFA' width=40%>

## Cell 10 [markdown]

### 2. **Pooling slojevi** (slojevi sažimanja)

-  reduciraju visinu i širinu ulaza
-  implementiraju invarijantnost na male translacije ulaza

## Cell 11 [markdown]

<img alt='pool.png' src='https://www.researchgate.net/profile/Alla_Eddine_Guissous/publication/337336341/figure/fig15/AS:855841334898691@1581059883782/Example-for-the-max-pooling-and-the-average-pooling-with-a-filter-size-of-22-and-a.jpg' width='80%'>

> `tf.keras` dokumentacija:
- [*Max-Pooling*](https://www.tensorflow.org/api_docs/python/tf/keras/layers/MaxPooling2D) sloj
- [*Average-pooling*](https://www.tensorflow.org/api_docs/python/tf/keras/layers/AveragePooling2D) sloj

## Cell 12 [markdown]

### 3. **Potpuno povezani slojevi**

> najčešće na kraju mreže

## Cell 13 [markdown]

## Priprema podataka

Za početak, pripremimo podatke za treniranje neuronske mreže.

> Podaci iz skupa za treniranje pohranjeni su u array oblika $(60000, 28, 28)$ i tipa `uint8` s vrijednostima u $[0,255]$.
>- Podatke transformiramo u `flaot32` array oblika $(60000, 28, 28, 1)$ s vrijednostima u $[0,1]$.

## Cell 14 [code]

```python
X_train = X_train.reshape((60000, 28, 28, 1))
X_train = X_train.astype('float32') / 255.
```

(no output)

## Cell 15 [markdown]

Analgno napravimo i sa skupom za testiranje

## Cell 16 [code]

```python
X_test = X_test.reshape((10000, 28, 28, 1))
X_test = X_test.astype('float32') / 255.
```

(no output)

## Cell 17 [markdown]

# Napravimo svoju prvu konvolucijsku mrežu

## Cell 18 [markdown]

<img src='https://drive.google.com/uc?id=1jQFP8HTOVwiG49FQwcAoxxCXq6K47cAq' width = '60%'>

## Cell 19 [markdown]

**Prvom** (*ulaznom*) **konvolucijskom sloju** šaljemo parametar `input_shape = (img_height, img_width, img_channels)`.

## Cell 20 [code]

```python
model = tf.keras.models.Sequential()

model.add(tf.keras.Input(shape=(28, 28, 1)))
model.add(tf.keras.layers.Conv2D(32, kernel_size=(5, 5), activation='relu'))                # kernel_size - dimenzije filtera, po defaultu strides=(1,1)
model.add(tf.keras.layers.MaxPool2D(pool_size=(2, 2)))                                      # pool_size - dimenzija pooling okvira, po defaultu strides=pool_size
model.add(tf.keras.layers.Conv2D(64, kernel_size=(5, 5), activation='relu'))
model.add(tf.keras.layers.MaxPool2D(pool_size=(2, 2)))

model.add(tf.keras.layers.Flatten())

model.add(tf.keras.layers.Dense(16, activation = 'relu'))
model.add(tf.keras.layers.Dense(10, activation ='softmax'))                                  # višeklasna klasifikacija s 10 mogućih klasa

model.compile(
    loss='sparse_categorical_crossentropy',                                                 # koristimo sparse_categorical_crossentropy funkciju gubitka koja NE trazi one-hot labele
    optimizer='adam',
    metrics=['accuracy']
)
```

(no output)

## Cell 21 [code]

```python
model.summary()
```

Output (Keras model summary, ANSI codes stripped):

```
Model: "sequential"

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ conv2d (Conv2D)                 │ (None, 24, 24, 32)     │           832 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d (MaxPooling2D)    │ (None, 12, 12, 32)     │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ conv2d_1 (Conv2D)               │ (None, 8, 8, 64)       │        51,264 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ max_pooling2d_1 (MaxPooling2D)  │ (None, 4, 4, 64)       │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ flatten (Flatten)               │ (None, 1024)           │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense (Dense)                   │ (None, 16)             │        16,400 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_1 (Dense)                 │ (None, 10)             │           170 │
└─────────────────────────────────┴────────────────────────┴───────────────┘

 Total params: 68,666 (268.23 KB)

 Trainable params: 68,666 (268.23 KB)

 Non-trainable params: 0 (0.00 B)
```

## Cell 22 [code]

```python
print(f"Postoji {5*5*32+32} parametara za učenje u prvom sloju")
```

Output (stream):

```
Postoji 832 parametara za učenje u prvom sloju
```

(Translation: "There are 832 learnable parameters in the first layer.")

## Cell 23 [code]

```python
povijest = model.fit(X_train, y_train, epochs=15, batch_size=64, validation_split=0.2)
```

Output (stream), 15 epochs, 750 steps/epoch (48,000 training / 64 batch size), per-epoch progress line with 4-decimal values. Not truncated.

| Epoch | Time/step | accuracy (train) | loss (train) | val_accuracy | val_loss |
|------:|----------:|-----------------:|-------------:|-------------:|---------:|
| 1  | 8s, 5ms | 0.7672 | 0.7011 | 0.9738 | 0.0893 |
| 2  | 3s, 4ms | 0.9739 | 0.0874 | 0.9735 | 0.0877 |
| 3  | 3s, 4ms | 0.9827 | 0.0572 | 0.9842 | 0.0549 |
| 4  | 3s, 4ms | 0.9883 | 0.0366 | 0.9867 | 0.0472 |
| 5  | 3s, 4ms | 0.9907 | 0.0293 | 0.9868 | 0.0446 |
| 6  | 3s, 4ms | 0.9923 | 0.0226 | 0.9879 | 0.0444 |
| 7  | 3s, 4ms | 0.9934 | 0.0206 | 0.9891 | 0.0402 |
| 8  | 3s, 4ms | 0.9940 | 0.0159 | 0.9881 | 0.0435 |
| 9  | 3s, 4ms | 0.9961 | 0.0134 | 0.9887 | 0.0406 |
| 10 | 3s, 4ms | 0.9959 | 0.0124 | 0.9895 | 0.0373 |
| 11 | 3s, 4ms | 0.9969 | 0.0096 | 0.9890 | 0.0421 |
| 12 | 3s, 4ms | 0.9964 | 0.0097 | 0.9887 | 0.0467 |
| 13 | 3s, 4ms | 0.9974 | 0.0075 | 0.9902 | 0.0393 |
| 14 | 3s, 4ms | 0.9983 | 0.0055 | 0.9907 | 0.0374 |
| 15 | 3s, 4ms | 0.9986 | 0.0043 | 0.9910 | 0.0424 |

## Cell 24 [code]

```python
_, test_acc = model.evaluate(X_test, y_test, verbose=0)
print("Tocnost na skupu za testiranje: {:.2f}%".format(test_acc*100))
```

Output (stream):

```
Tocnost na skupu za testiranje: 99.13%
```

(Translation: "Accuracy on the test set: 99.13%.")

## Cell 25 [code]

```python
br_pogresnih = int((1-test_acc)*X_test.shape[0])
print('Pogrešno razvrstanih slika: {}/{}'.format(br_pogresnih, X_test.shape[0]))
```

Output (stream):

```
Pogrešno razvrstanih slika: 87/10000
```

(Translation: "Incorrectly classified images: 87/10000.")

## Cell 26 [code]

```python
y_hat = model.predict(X_test)                                 # predviđanja modela na skupu za testiranje
```

Output (stream): progress line `313/313 1s 3ms/step`. No printed values.

## Cell 27 [code]

```python
y_hat[0]
```

Output:

```
array([1.7546580e-17, 5.4190707e-11, 3.0682041e-14, 2.1326469e-12,
       4.7727367e-22, 1.8771299e-18, 7.4406805e-29, 1.0000000e+00,
       3.2784435e-18, 4.7700961e-15], dtype=float32)
```

(Softmax vector for the first test image. Largest value is index 7 with 1.0000000; all other entries are below 1e-10; the largest of them is 5.4e-11 at index 1. The argmax is class 7.)

## Cell 28 [markdown]

#### Pogledajmo primjere nekih pogrešno razvrstanih slika...

## Cell 29 [code]

```python
import random
```

(no output)

## Cell 30 [code]

```python
pogresni = [(i, np.argmax(pred), labela, y_hat[i]) for i, (pred, labela) in enumerate(zip(y_hat, y_test)) if np.argmax(pred) != labela]
```

(no output; builds a list of tuples (test index, predicted class, true label, softmax vector) for every misclassified test image. Its length is 87 according to Cell 25, though the length is not printed.)

## Cell 31 [code]

```python
fig = plt.figure(figsize = (20,10))
xs = np.arange(10)
cnt = 0

for i, pred, tocno, pred_vjerojatnosti in random.sample(pogresni, 25):
  cnt += 1
  ax1 = fig.add_subplot(5, 10, cnt)
  plt.title("predviđeno: {}\n(točno: {})".format(pred, tocno))
  plt.imshow(X_test[i].reshape(28,28), cmap="binary")
  plt.xticks([]), plt.yticks([])

  cnt += 1
  ax2 = fig.add_subplot(5, 10, cnt)
  sigurnost = pred_vjerojatnosti[pred] * 100
  plt.title("\"sigurnost\" {:.2f}%".format(sigurnost))
  plt.bar(xs, pred_vjerojatnosti, color="red", alpha=0.5)
  plt.xticks(xs), plt.yticks([])
  plt.ylim([0,1])
  plt.tight_layout()
```

Output (image): one figure, 2000x1000 px, 5 rows by 10 columns of axes (25 samples, each a pair of axes: image plus probability bar chart).

[Figure: 25 randomly sampled misclassified MNIST test images in a 5x10 grid of pairs. Each pair has, on the left, a 28x28 grayscale digit (binary colormap, no ticks) titled "predviđeno: P (točno: T)" (predicted P, true T). On the right, a bar chart of the 10 softmax probabilities for classes 0-9 (red bars, alpha 0.5, y-limit 0 to 1, no y-ticks), titled "sigurnost X%", where X is the confidence assigned to the predicted class. Values read from the figure, row by row, left to right (predicted / true / confidence): 3/8/99.03%; 4/9/96.57%; 4/9/97.51%; 5/8/91.58%; 0/5/72.14%; 0/3/48.25%; 0/6/78.65%; 2/8/66.90%; 7/5/92.90%; 1/7/96.29%; 7/0/92.68%; 0/5/61.88%; 2/7/93.09%; 6/1/90.13%; 9/5/98.51%; 2/1/91.86%; 0/1/65.44%; 3/8/90.84%; 4/9/60.24%; 0/6/85.03%; 4/6/100.00%; 3/5/73.79%; 9/8/57.65%; 6/0/95.33%; 6/8/57.61%. The bar distributions show most errors are confident (48-100%), with some second-choice mass visible (e.g. 3/8 at 99% and 0/3 with secondary mass on classes 2 and 3). The sample is random (no seed), so the selection differs between runs.]

## Cell 32 [markdown]

# Usporedimo rezultate konvolucijske i FC mreže

(koja ima približno jednak broj parametara)

(Translation: "Let us compare the results of the convolutional and the fully connected network (which has approximately the same number of parameters).")

## Cell 33 [code]

```python
model_FC = tf.keras.models.Sequential()
model_FC.add(tf.keras.Input(shape=(28, 28)))
model_FC.add(tf.keras.layers.Flatten())
model_FC.add(tf.keras.layers.Dense(64, activation='relu'))
model_FC.add(tf.keras.layers.Dense(128, activation='relu'))
model_FC.add(tf.keras.layers.Dense(64, activation='relu'))
model_FC.add(tf.keras.layers.Dense(32, activation='relu'))
model_FC.add(tf.keras.layers.Dense(10, activation='softmax'))

model_FC.compile(
    loss='sparse_categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
```

(no output)

## Cell 34 [code]

```python
model_FC.summary()
```

Output (Keras model summary, ANSI codes stripped):

```
Model: "sequential_1"

┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━┓
┃ Layer (type)                    ┃ Output Shape           ┃       Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━┩
│ flatten_1 (Flatten)             │ (None, 784)            │             0 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_2 (Dense)                 │ (None, 64)             │        50,240 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_3 (Dense)                 │ (None, 128)            │         8,320 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_4 (Dense)                 │ (None, 64)             │         8,256 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_5 (Dense)                 │ (None, 32)             │         2,080 │
├─────────────────────────────────┼────────────────────────┼───────────────┤
│ dense_6 (Dense)                 │ (None, 10)             │           330 │
└─────────────────────────────────┴────────────────────────┴───────────────┘

 Total params: 69,226 (270.41 KB)

 Trainable params: 69,226 (270.41 KB)

 Non-trainable params: 0 (0.00 B)
```

## Cell 35 [code]

```python
povijest_FC = model_FC.fit(X_train, y_train, epochs=15, batch_size=64, validation_split=0.2)
```

Output (stream), 15 epochs, 750 steps/epoch. Not truncated.

| Epoch | Time/step | accuracy (train) | loss (train) | val_accuracy | val_loss |
|------:|----------:|-----------------:|-------------:|-------------:|---------:|
| 1  | 6s, 5ms | 0.7954 | 0.6550 | 0.9480 | 0.1730 |
| 2  | 2s, 3ms | 0.9564 | 0.1458 | 0.9647 | 0.1192 |
| 3  | 2s, 3ms | 0.9690 | 0.0990 | 0.9660 | 0.1157 |
| 4  | 2s, 3ms | 0.9768 | 0.0742 | 0.9682 | 0.1075 |
| 5  | 3s, 3ms | 0.9811 | 0.0595 | 0.9688 | 0.1116 |
| 6  | 3s, 3ms | 0.9842 | 0.0484 | 0.9703 | 0.1066 |
| 7  | 2s, 3ms | 0.9873 | 0.0427 | 0.9695 | 0.1135 |
| 8  | 2s, 3ms | 0.9880 | 0.0368 | 0.9687 | 0.1246 |
| 9  | 2s, 3ms | 0.9893 | 0.0317 | 0.9708 | 0.1204 |
| 10 | 2s, 3ms | 0.9912 | 0.0266 | 0.9698 | 0.1230 |
| 11 | 3s, 4ms | 0.9921 | 0.0256 | 0.9710 | 0.1233 |
| 12 | 4s, 3ms | 0.9930 | 0.0215 | 0.9731 | 0.1238 |
| 13 | 2s, 3ms | 0.9933 | 0.0193 | 0.9732 | 0.1148 |
| 14 | 2s, 3ms | 0.9950 | 0.0161 | 0.9714 | 0.1299 |
| 15 | 3s, 4ms | 0.9929 | 0.0227 | 0.9700 | 0.1329 |

## Cell 36 [code]

```python
_, test_acc = model_FC.evaluate(X_test, y_test, verbose=0)
print("Tocnost na skupu za testiranje: {:.2f}%".format(test_acc*100))
```

Output (stream):

```
Tocnost na skupu za testiranje: 97.11%
```

(Translation: "Accuracy on the test set: 97.11%.")

## Cell 37 [code]

```python
def plot_history(hist_baseline, br_epoha, hist_FC=None):

    fig = plt.figure(figsize = (17,5))
    metrics = ["loss", "accuracy"]

    for i in range(len(metrics)):
        metric = metrics[i]
        plt.subplot(1, 2, i+1)
        plt.title(metric.capitalize())
        plt.xlabel("epoha")
        plt.ylabel(metric)
        plt.plot(range(1, br_epoha + 1), hist_baseline.history[metric],
                 label="train CNN", color="tab:blue")
        plt.plot(range(1, br_epoha + 1), hist_baseline.history["val_" + metric],
                 label="val CNN", color="tab:orange")

        if hist_FC:
            plt.plot(range(1, br_epoha + 1), hist_FC.history[metric],
                 label="train FC", color="tab:blue", linestyle='--', alpha=0.5)
            plt.plot(range(1, br_epoha + 1), hist_FC.history["val_" + metric],
                 label="val FC", color="tab:orange", linestyle='--', alpha=0.5)
        plt.legend()
```

(no output; defines the plotting helper)

## Cell 38 [code]

```python
plot_history(povijest, 15, povijest_FC)
```

Output (image): figure 1700x500 px with 2 axes.

[Figure: two side-by-side line plots over epochs 1-15 (x-axis label "epoha"). Left, titled "Loss" (y-label "loss", range about 0 to 0.35): solid blue "train CNN" falls from about 0.33 at epoch 1 to about 0.08 at epoch 2, about 0.05 at epoch 3 and about 0.007 at epoch 15; solid orange "val CNN" starts near 0.09, dips to about 0.037-0.04 around epochs 10-14 and ends near 0.042; dashed blue "train FC" falls from about 0.35 to about 0.025 at epoch 15; dashed orange "val FC" starts near 0.17, drops to about 0.12 by epoch 2, then plateaus around 0.11-0.13 from epoch 4 onward (ends near 0.133). Right, titled "Accuracy" (y-label "accuracy", range about 0.89 to 1.00): solid blue "train CNN" rises from about 0.90 to about 0.998; solid orange "val CNN" starts near 0.974, rises to about 0.99 by epoch 9 and ends near 0.991; dashed blue "train FC" rises from about 0.895 to about 0.994 at epoch 14 and about 0.99 at epoch 15; dashed orange "val FC" starts near 0.948, reaches about 0.97 by epoch 4 and stays flat at about 0.968-0.973 through epoch 15. The CNN curves sit above the FC curves for validation accuracy throughout, and the FC validation loss shows a clear rise-and-plateau while its training loss keeps falling (overfitting). Note: the plotted epoch-1 training values (CNN loss about 0.33, accuracy about 0.90; FC loss about 0.35, accuracy about 0.90) differ from the epoch-1 values printed in the training logs of Cells 23 and 35 (CNN loss 0.7011, accuracy 0.7672; FC loss 0.6550, accuracy 0.7954). From epoch 2 onward the plot and the logs agree.]

## Key takeaways

**Concepts covered (from the author's markdown):**
- CNNs are suited to data with grid/array structure (images) and are successful in computer vision.
- Convolution: a filter (kernel) slides over the input; the result is a feature map (activation map). Different filters detect different features.
- Filter weights are learned during training. Neurons connect only to a local part of the input (local receptive field), and neurons share weights, which reduces the number of learnable parameters.
- Pooling layers reduce height and width of the input and give (approximate) invariance to small translations. The notebook references MaxPooling2D and AveragePooling2D.
- Typical CNN structure: convolutional layers, pooling layers, then fully connected layers (usually at the end of the network).
- Data preparation: MNIST images, uint8 in [0,255], reshaped to (N, 28, 28, 1) and cast to float32 scaled to [0,1]. Training set 60000 images, test set 10000.

**Formulas and parameter counts (as stated or checked against the summaries):**
- Conv layer parameters: kernel_h x kernel_w x C_in x C_out + C_out (bias). First layer: 5*5*1*32 + 32 = 832 (the notebook's own printed formula in Cell 22 is 5*5*32+32, which gives the same number since C_in = 1).
- Conv output size (valid padding, stride 1): 28 -> 24 (28-5+1), pool 2x2 -> 12, conv 5x5 -> 8, pool -> 4. Flatten gives 4*4*64 = 1024.
- Dense parameters: inputs*outputs + outputs.
- Total CNN: 68,666 parameters (832 + 51,264 + 16,400 + 170). Total FC: 69,226 parameters (50,240 + 8,320 + 8,256 + 2,080 + 330). The two models have approximately equal parameter counts, as the author intended.
- Loss: sparse_categorical_crossentropy, which takes integer labels and does not need one-hot encoding. Output layer: softmax over 10 classes.

**Hyperparameters used:**
- CNN: Conv2D(32, 5x5, relu) -> MaxPool2D(2x2) -> Conv2D(64, 5x5, relu) -> MaxPool2D(2x2) -> Flatten -> Dense(16, relu) -> Dense(10, softmax). Default strides (1,1) for conv; pool stride defaults to pool size.
- FC baseline: Flatten -> Dense(64, relu) -> Dense(128, relu) -> Dense(64, relu) -> Dense(32, relu) -> Dense(10, softmax).
- Both: optimizer Adam (default settings), metric accuracy, epochs=15, batch_size=64, validation_split=0.2 (48,000 train / 12,000 validation, 750 steps per epoch).

**Results and metrics:**
- CNN: test accuracy 99.13%, 87 of 10,000 test images misclassified. Final epoch 15: train acc 0.9986, train loss 0.0043, val acc 0.9910, val loss 0.0424. Best validation accuracy at epoch 15 (0.9910); lowest validation loss at epoch 10 (0.0373).
- FC: test accuracy 97.11%. Final epoch 15: train acc 0.9929, train loss 0.0227, val acc 0.9700, val loss 0.1329. Validation loss is lowest around epoch 6 (0.1066) and then rises; the plot shows this as overfitting.
- The CNN outperforms the parameter-matched FC network on test accuracy (99.13% vs 97.11%) and on validation loss and accuracy.
- Softmax example: the first test image has probability 1.0 for class 7 (other classes near 0).
- Misclassification analysis: 25 random misclassified test images are shown with predicted class, true class and the model's confidence. Many errors are made with high confidence (48% to 100%).

**Author's written answers vs. the task:**
- The notebook is a lab exercise with instructional markdown and code; it contains no separate student-written answers or answer cells in the digest.
- The only prose from the author is the lecture-style explanation of convolution, pooling and fully connected layers, the data-preparation description, and comments in code (kernel_size and pool_size defaults, the sparse_categorical_crossentropy note, and the 10-class softmax comment).
- Tasks implied by the markdown and code, and whether they were carried out: (1) prepare data (done, Cells 13-16); (2) build the first CNN and inspect its summary and first-layer parameter count (done, Cells 19-22); (3) train and evaluate it (done, Cells 23-26); (4) inspect misclassified examples (done, Cells 28-31); (5) compare against a FC network of similar size (done, Cells 32-38).
- The author's own comparison question is answered by the outputs: the CNN wins on both test accuracy and generalisation gap. The text "(koja ima približno jednak broj parametara)" is confirmed by the summaries (68,666 vs 69,226).
