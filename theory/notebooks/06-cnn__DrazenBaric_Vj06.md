# Vježba 6: Zadatak za samostalan rad (CNN, CIFAR-10)

Source: `exercises/06-cnn/DrazenBaric_Vj06.ipynb`. Cells are listed in notebook order.

## Cell 00 [markdown]

# Vježba 6: *Zadatak za samostalan rad*


> Drazen Baric

## Cell 01 [code]

```python
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
```

Output (stream, TRUNCATED: 6099 chars total, last part shown in digest):

- NumPy version warning: "A module that was compiled using NumPy 1.x cannot be run in NumPy 2.2.6 as it may crash." Suggests `numpy<2` or upgrading the affected module (`pybind11>=2.12`).
- Full Python traceback from `ipykernel_launcher` (asyncio/IPython internals), ending in:
  `AttributeError: _ARRAY_API not found`
- The digest does not show a successful import line for this cell. Later cells that use `tf`, `np` and `plt` ran without error.

## Cell 02 [markdown]

# Zadatak 1

Istražite skup podataka **CIFAR-10** (imate ga u `tensorflow.keras.datasets`).

1. učitajte podatke
2. prikažite uzorak od 20 slučajno odabranih primjera (slika) iz skupa za treniranje zajedno s odgovarajućim labelama

#### Rješenje 1.
> učitavanje podataka i prikaz 20 slučajnih slika

## Cell 03 [code]

```python
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
y_train, y_test = y_train.ravel(), y_test.ravel()
X_train = X_train.astype('float32') / 255.
X_test = X_test.astype('float32') / 255.

klase = ['avion', 'auto', 'ptica', 'mačka', 'jelen', 'pas', 'žaba', 'konj', 'brod', 'kamion']

tf.keras.utils.set_random_seed(7)
plt.figure(figsize=(15, 8))
for k, i in enumerate(np.random.choice(len(X_train), 20, replace=False)):
    plt.subplot(4, 5, k + 1)
    plt.imshow(X_train[i])
    plt.title(klase[y_train[i]])
    plt.axis('off')
plt.show()
```

Output:

- "Downloading data from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
- Keras download progress bars (170,498,071 bytes total; early frames show 46:00 remaining at 16 us/step, and the final progress frame shows 1236 s at 7 us/step). TRUNCATED: 15792 output blocks, 2,661,713 chars of progress-bar output. Only the start and end of the progress bar are shown.
- [Figure: 20 random CIFAR-10 training images in a 4x5 grid, each with a title giving its Croatian class name. Images are 32x32 RGB. Sample titles read left to right, top to bottom: row 1: auto, ptica, brod, ptica, ptica; row 2: mačka, avion, pas, auto, jelen; row 3: kamion, ptica, pas, auto, kamion; row 4: ptica, konj, avion, pas, avion. Axes are off. The sample covers 9 of the 10 classes (žaba/frog is absent), with several birds, cars and dogs.]

## Cell 04 [markdown]

# Zadatak 2

Implementirajte **LeNet** konvolucijsku neuronsku mrežu koja će klasificirati slike iz **CIFAR-10** skupa podataka.

![Le-Net](https://www.philschmid.de/static/blog/getting-started-with-cnn-by-calculating-lenet-layer-manually/lenet-5.svg)

> - **s** = `strides`<br>
> - dokumentacija za slojeve: [tf.keras.layers module](https://www.tensorflow.org/api_docs/python/tf/keras/layers)

#### Rješenje 2.
> LeNet-5 (ulaz 32x32x3, konvolucije 5x5 bez paddinga, average pooling 2x2)

## Cell 05 [code]

```python
model = tf.keras.models.Sequential([
    tf.keras.Input(shape=(32, 32, 3)),
    tf.keras.layers.Conv2D(6, kernel_size=(5, 5), activation='relu'),
    tf.keras.layers.AveragePooling2D(pool_size=(2, 2)),
    tf.keras.layers.Conv2D(16, kernel_size=(5, 5), activation='relu'),
    tf.keras.layers.AveragePooling2D(pool_size=(2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(120, activation='relu'),
    tf.keras.layers.Dense(84, activation='relu'),
    tf.keras.layers.Dense(10, activation='softmax')
])
model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.summary()

tf.keras.utils.set_random_seed(7)
povijest = model.fit(X_train, y_train, epochs=15, batch_size=64, validation_split=0.2, verbose=2)
```

Output:

Model summary: "sequential"

| Layer (type) | Output Shape | Param # |
|---|---|---|
| conv2d (Conv2D) | (None, 28, 28, 6) | 456 |
| average_pooling2d (AveragePooling2D) | (None, 14, 14, 6) | 0 |
| conv2d_1 (Conv2D) | (None, 10, 10, 16) | 2,416 |
| average_pooling2d_1 (AveragePooling2D) | (None, 5, 5, 16) | 0 |
| flatten (Flatten) | (None, 400) | 0 |
| dense (Dense) | (None, 120) | 48,120 |
| dense_1 (Dense) | (None, 84) | 10,164 |
| dense_2 (Dense) | (None, 10) | 850 |

- Total params: 62,006 (242.21 KB)
- Trainable params: 62,006 (242.21 KB)
- Non-trainable params: 0 (0.00 B)

Training log (verbose=2, 625 steps per epoch, 15 epochs, batch size 64, 20% validation split):

| Epoch | accuracy | loss | val_accuracy | val_loss |
|---|---|---|---|---|
| 1 | 0.3443 | 1.7993 | 0.4150 | 1.6270 |
| 2 | 0.4521 | 1.5163 | 0.4659 | 1.4886 |
| 3 | 0.5009 | 1.3939 | 0.5052 | 1.3829 |
| 4 | 0.5354 | 1.3057 | 0.5288 | 1.3223 |
| 5 | 0.5614 | 1.2408 | 0.5490 | 1.2802 |
| 6 | 0.5791 | 1.1871 | 0.5583 | 1.2541 |
| 7 | 0.5966 | 1.1411 | 0.5673 | 1.2266 |
| 8 | 0.6100 | 1.1004 | 0.5677 | 1.2223 |
| 9 | 0.6228 | 1.0630 | 0.5698 | 1.2178 |
| 10 | 0.6365 | 1.0280 | 0.5701 | 1.2126 |
| 11 | 0.6478 | 0.9988 | 0.5721 | 1.2144 |
| 12 | 0.6569 | 0.9726 | 0.5738 | 1.2149 |
| 13 | 0.6665 | 0.9482 | 0.5716 | 1.2249 |
| 14 | 0.6732 | 0.9277 | 0.5755 | 1.2355 |
| 15 | 0.6836 | 0.9019 | 0.5769 | 1.2520 |

Per-epoch time was 3 to 4 s (5 to 6 ms/step).

## Cell 06 [markdown]

# Zadatak 3

##### 3.1. Evaluirajte naučenu mrežu na skupu za *testiranje*.
> Rješenje 3.1.

## Cell 07 [code]

```python
_, test_acc = model.evaluate(X_test, y_test, verbose=0)
print('Točnost na skupu za testiranje: {:.2f}%'.format(test_acc * 100))
```

Output:

```
Točnost na skupu za testiranje: 57.04%
```

## Cell 08 [markdown]

3.2. Prikažite slučajan uzorak od 20 pogrešno klasificiranih primjera
> Rješenje 3.2.

## Cell 09 [code]

```python
y_hat = model.predict(X_test, verbose=0).argmax(axis=1)
pogresni = np.where(y_hat != y_test)[0]
print('Pogrešno razvrstanih slika: {}/{}'.format(len(pogresni), len(y_test)))

plt.figure(figsize=(15, 8))
for k, i in enumerate(np.random.choice(pogresni, 20, replace=False)):
    plt.subplot(4, 5, k + 1)
    plt.imshow(X_test[i])
    plt.title('predviđeno: {}\n(točno: {})'.format(klase[y_hat[i]], klase[y_test[i]]))
    plt.axis('off')
plt.tight_layout()
plt.show()
```

Output:

```
Pogrešno razvrstanih slika: 4296/10000
```

- [Figure: 20 randomly chosen misclassified CIFAR-10 test images in a 4x5 grid. Each title has two lines: "predviđeno: X" (predicted) and "(točno: Y)" (true). Examples, row by row: (avion / kamion), (mačka / kamion), (ptica / pas), (brod / auto), (ptica / pas); (ptica / jelen), (avion / žaba), (ptica / konj), (žaba / pas), (auto / kamion); (konj / mačka), (ptica / žaba), (kamion / ptica), (mačka / pas), (jelen / konj); (brod / auto), (ptica / kamion), (mačka / jelen), (auto / ptica), (kamion / auto). Many errors involve visually similar classes (cat/dog, deer/horse, truck/car, bird/airplane) or small and low-contrast objects. Images are shown at 32x32 resolution.]

## Key takeaways

**Concepts and architecture**
- Dataset: CIFAR-10, 10 classes, 32x32x3 RGB images. Loaded with `tf.keras.datasets.cifar10.load_data()`. Pixels are scaled to [0, 1] by dividing by 255. Labels are flattened with `.ravel()`.
- Class names (Croatian): avion (airplane), auto (car), ptica (bird), mačka (cat), jelen (deer), pas (dog), žaba (frog), konj (horse), brod (ship), kamion (truck).
- Architecture is a LeNet-5 variant: Conv(6, 5x5) → AvgPool(2x2) → Conv(16, 5x5) → AvgPool(2x2) → Flatten → Dense(120) → Dense(84) → Dense(10, softmax). The original LeNet used grayscale 32x32 input and tanh/sigmoid activations. This version uses a 3-channel input and ReLU. Convolutions have no padding, so the spatial size shrinks 32 → 28 → 14 → 10 → 5.
- Parameter count check: Conv1 = 5·5·3·6 + 6 = 456. Conv2 = 5·5·6·16 + 16 = 2,416. Dense1 = 400·120 + 120 = 48,120. Dense2 = 120·84 + 84 = 10,164. Dense3 = 84·10 + 10 = 850. Total = 62,006.
- The exercise statement defines **s = strides**, which is relevant for the layer-size formula. Strides were not changed here (default 1). Pooling uses the default stride equal to pool size.

**Hyperparameters**
- Optimizer: Adam (default settings). Loss: `sparse_categorical_crossentropy` (integer labels, so no one-hot encoding). Metric: accuracy.
- Epochs: 15. Batch size: 64. Validation split: 20% of the training set (40,000 train / 10,000 validation). Seed: `tf.keras.utils.set_random_seed(7)`.

**Results and metrics**
- Final epoch 15: train accuracy 0.6836 (68.4%), val accuracy 0.5769 (57.7%), train loss 0.9019, val loss 1.2520.
- Validation loss reached its minimum at epoch 10 (1.2126). After that it rose while training loss kept falling. The model is overfitting: in epoch 1 validation accuracy was about 0.07 above training accuracy (0.4150 vs 0.3443), and by epoch 15 training accuracy led validation by about 0.11 (0.6836 vs 0.5769). Stopping near epoch 10 (early stopping) or adding regularization or augmentation would likely help. The notebook does not do this.
- Test accuracy: 57.04%. The 4,296 misclassified images out of 10,000 match this (100 − 57.04 = 42.96%).

**Author's answers versus the task**
- Task 1 asks for loading the data and showing 20 random training images with labels. The author did both, and the code uses a seed for the random sample. The class labels are shown with Croatian names.
- Task 2 asks for a LeNet CNN for CIFAR-10. The author implemented LeNet-5 with the layer sizes above, a 3-channel input, ReLU activations and a softmax output. The `Rješenje 2.` note is a single-line description and does not discuss the choices.
- Task 3.1 asks for evaluation on the test set. The author reports 57.04%.
- Task 3.2 asks for a random sample of 20 misclassified test images. The author showed them with predicted and true labels. No written analysis of the errors is included. The `Rješenje` notes are short headings only.
- The author did not write any conclusions or comments in the notebook. Only the task statements and the one-line solution headers are in Croatian text.
- Cell 01 shows a NumPy 1.x/2.x compatibility error in the output. The later cells ran, so the environment worked in practice, but the error should be fixed (for example by pinning `numpy<2`).
